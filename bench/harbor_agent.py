"""Run baby-agent inside a Terminal-Bench task container."""

import json
import shlex
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from typing import Any, override

from harbor.agents.installed.base import BaseInstalledAgent
from harbor.agents.utils import get_api_key_var_names_from_model_name
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

REPO_ROOT = Path(__file__).resolve().parent.parent

# Install baby-agent in its own virtualenv on a uv-managed interpreter rather than the task's Python.
# Some task images ship no Python at all and those that do set up their own environment, so we do
# do not want to install our dependencies into them to prevent perturbations.
VENV = "/opt/baby-agent"
VENV_PYTHON = f"{VENV}/bin/python"
UV_INSTALLER = "https://astral.sh/uv/0.7.13/install.sh"

# /logs/agent is mounted from the trial directory, so anything written here is
# synced back to the host.
LOGS_DIR = "/logs/agent"
DB_NAME = "baby-agent.db"


def build_wheel(out_dir: Path) -> Path:
    """Build a wheel from the working tree."""
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out_dir)],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    wheels = list(out_dir.glob("baby_agent-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(
            f"expected exactly one wheel in {out_dir}, found {len(wheels)}"
        )

    return wheels[0]


def source_revision() -> str:
    """Record which version of the agent produced a benchmark run.

    This is done by recording the current Git commit hash and appending "dirty" if
    there are uncommitted changes, since the benchmark wheel is built from the working
    tree and may therefore differ from the committed source."""

    def git(*args: str) -> str:
        # Run a Git command from the repo root and return its stdout.
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()

    # Get the abbreviated hash of the currently checked-out commit; fall back to "unknown".
    revision = git("rev-parse", "--short", "HEAD") or "unknown"

    # `git status --porcelain` produces output when the working tree has changes.
    # Mark these runs as dirty because the source differs from the commit above.
    return f"{revision}-dirty" if git("status", "--porcelain") else revision


def read_usage(database: Path) -> dict[str, float] | None:
    """Total one run's token and cost counters from the llm_call events it traced.

    Returns None when the database is absent."""
    if not database.exists():
        return None

    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT data_json FROM events WHERE event = 'llm_call'"
        ).fetchall()
    finally:
        connection.close()

    usage = dict.fromkeys(
        ("prompt_tokens", "cached_tokens", "completion_tokens", "cost_usd"), 0.0
    )
    for (data_json,) in rows:
        call: dict[str, Any] = json.loads(data_json or "{}")
        for field in usage:
            usage[field] += call.get(field) or 0

    return usage | {"n_llm_calls": float(len(rows))}


class BabyAgent(BaseInstalledAgent):
    """Run baby-agent in the task container.

    Harbor provides an isolated task environment (the container) for each trial.
    This adapter installs the current baby-agent working tree into that environment,
    then runs baby-agent there on Harbor's task instruction.

    `install()` prepares the container by building and uploading a wheel, creating
    an isolated virtual environment, and installing baby-agent into it. `run()` then
    launches the installed agent with the required model, API keys, and logging
    configuration.

    Commands that must execute inside the task container are run through
    `exec_as_root()`, while `environment` provides access to the container itself,
    such as uploading the wheel before it is installed."""

    @staticmethod
    @override
    def name() -> str:
        """The name Harbor records on every trial and groups results by."""
        return "baby-agent"

    @override
    def get_version_command(self) -> str | None:
        """Report the installed package version, which Harbor stores as package info."""
        return f"{VENV_PYTHON} -c 'import baby_agent; print(\"0.1.0\")'"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """Install the current baby-agent source into an isolated venv in the task container."""
        with tempfile.TemporaryDirectory() as tmp:
            # Build current working tree into a .whl package inside a temp host-side directory
            wheel = build_wheel(Path(tmp))

            # Copy the wheel from our machine into the benchmark task container
            await environment.upload_file(wheel, f"/tmp/{wheel.name}")

            wheel_name = wheel.name

        # Make sure curl and TLS certificates exist in the task container.
        # uv's installer is downloaded with curl below.
        await self.exec_as_root(
            environment,
            command=(
                "if command -v apt-get >/dev/null 2>&1; then"
                "  apt-get update -qq && apt-get install -y -qq curl ca-certificates;"
                " elif command -v apk >/dev/null 2>&1; then"
                "  apk add --no-cache curl ca-certificates;"
                " fi"
            ),
            env={"DEBIAN_FRONTEND": "noninteractive"},
        )

        # Install baby-agent: bootstrap uv if necessary, create an isolated Python venv, install our
        # uploaded wheel into it, then verify baby_agent can be imported.
        await self.exec_as_root(
            environment,
            command=(
                "set -eu; "
                "if ! command -v uv >/dev/null 2>&1; then"
                f"  curl -LsSf {UV_INSTALLER} | sh >/dev/null;"
                " fi; "
                'export PATH="$HOME/.local/bin:$PATH"; '
                f"uv venv {VENV} --python 3.13 >/dev/null; "
                f"uv pip install --python {VENV_PYTHON} --quiet /tmp/{wheel_name}; "
                f"{VENV_PYTHON} -c 'import baby_agent'"
            ),
        )

    @override
    async def run(
        self, instruction: str, environment: BaseEnvironment, context: AgentContext
    ) -> None:
        """Run baby-agent on one benchmark task inside the task container."""
        # Configure baby-agent for unattended execution inside Harbor's container.
        # Store its persistent session database/logs on Harbor's mounted logs directory
        # so they can still be read after the agent process finishes.
        env = {
            "AGENT_SANDBOX": "contained",
            "AGENT_AUTO_APPROVE": "1",
            "AGENT_DB_PATH": f"{LOGS_DIR}/{DB_NAME}",
            "AGENT_SESSIONS_DIR": LOGS_DIR,
        }

        if not self.model_name:
            raise ValueError("baby-agent needs a model, e.g. -m openai/gpt-5-nano")

        # Determine which API key environment variable(s) the selected model needs,
        # then forward any available keys into the task container.
        for variable in get_api_key_var_names_from_model_name(self.model_name):
            value = self._get_env(variable)
            if value is not None:
                env[variable] = value

        # Harbor model names include the provider, e.g. "openai/gpt-5-nano",
        # whereas baby-agent expects just the provider-specific model name.
        env["OPENAI_MODEL"] = self.model_name.split("/", maxsplit=1)[-1]

        # Run baby-agent from its isolated venv on Harbor's task instruction.
        # Merge stderr into stdout and simultaneously show + save all output.
        await self.exec_as_root(
            environment,
            command=(
                f"{VENV_PYTHON} -m baby_agent {shlex.quote(instruction)}"
                f" 2>&1 | tee {LOGS_DIR}/baby-agent.txt"
            ),
            env=env,
        )

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        """Report usage from the run's database on the mount."""
        usage = read_usage(self.logs_dir / DB_NAME)
        if usage is None:
            self.logger.debug(f"No baby-agent database at {self.logs_dir / DB_NAME}")
            return

        # Harbor treats n_input_tokens as including the cached subset, which is
        # also how the API reports it, so prompt_tokens maps across directly.
        context.n_input_tokens = int(usage["prompt_tokens"])
        context.n_cache_tokens = int(usage["cached_tokens"])
        context.n_output_tokens = int(usage["completion_tokens"])
        context.cost_usd = usage["cost_usd"] or None
        context.metadata = {
            "source_revision": source_revision(),
            "n_llm_calls": int(usage["n_llm_calls"]),
        }
