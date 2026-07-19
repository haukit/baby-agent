"""Run shell commands inside a disposable Docker container.

The container is the security boundary that the local allowlist only
approximates: the working directory is mounted read-write at /workspace,
everything else on the host is invisible, the network is off by default, and
the process inherits none of the agent's environment, so the API key never
crosses. Because containment does the guarding, sandboxed commands may use
full shell syntax and need no human approval.
"""

import subprocess
import uuid

from baby_agent import config
from baby_agent.errors import ToolError


def docker_args(command: str, name: str) -> list[str]:
    """Build the docker run invocation for one sandboxed command."""
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        config.SANDBOX_NETWORK,
        "--memory",
        config.SANDBOX_MEMORY,
        "--cpus",
        config.SANDBOX_CPUS,
        "--pids-limit",
        "256",
        "--mount",
        f"type=bind,source={config.WORKDIR},target=/workspace",
        "--workdir",
        "/workspace",
        config.SANDBOX_IMAGE,
        "/bin/sh",
        "-c",
        command,
    ]


def run(command: str) -> subprocess.CompletedProcess[str]:
    """Run one command in a fresh container, enforcing the shared timeout."""
    name = f"baby-agent-{uuid.uuid4().hex[:12]}"
    try:
        result = subprocess.run(
            docker_args(command, name),
            capture_output=True,
            text=True,
            timeout=config.COMMAND_TIMEOUT_SECONDS,
        )
    except FileNotFoundError:
        raise ToolError(
            "Docker is not installed, so the sandbox cannot run. "
            "Ask the user to install Docker or set AGENT_SANDBOX=off."
        ) from None
    except subprocess.TimeoutExpired:
        # Killing the docker client leaves the container running; kill that too.
        subprocess.run(["docker", "kill", name], capture_output=True)
        raise ToolError(
            f"Command timed out after {config.COMMAND_TIMEOUT_SECONDS} seconds."
        ) from None

    # Exit code 125 is docker itself failing (daemon down, unknown image, bad
    # flag), as is "Cannot connect": the model cannot fix those, the user can.
    if (
        result.returncode == 125
        or "Cannot connect to the Docker daemon" in result.stderr
    ):
        raise ToolError(f"The sandbox could not start: {result.stderr.strip()[:500]}")

    return result
