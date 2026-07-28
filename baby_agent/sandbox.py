"""Filesystem and shell execution boundaries for every sandbox mode."""

import shlex
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path

from baby_agent import config
from baby_agent.errors import ToolError

LOCAL_ALLOWED_COMMANDS = (
    "ls",
    "cat",
    "head",
    "tail",
    "wc",
    "grep",
    "diff",
    "echo",
    "python3",
    "uv",
)
LOCAL_COMMANDS_REQUIRING_APPROVAL = ("python3", "uv")
SHELL_OPERATORS = {";", "|", "&", "&&", "||", ">", ">>", "<", "<<", "2>&1"}

RequestApproval = Callable[[str], bool]


def shell_description() -> str:
    """Describe the shell syntax and boundary provided by the configured mode."""
    if config.SANDBOX == "contained":
        return (
            "Run a shell command in the working directory. Full shell syntax is "
            "available: pipes, redirection, &&, and any installed program. Commands "
            "run in a disposable container, so system-wide changes are in scope and "
            f"will be discarded afterwards. Times out after {config.COMMAND_TIMEOUT_SECONDS} seconds."
        )
    if config.SANDBOX == "docker":
        return (
            "Run a shell command inside an isolated Docker container with the working "
            "directory mounted read-write at /workspace (the current directory). Full "
            "shell syntax is available: pipes, redirection, &&, and any installed "
            "program. Files outside the working directory are not visible."
            + (
                " There is no network access."
                if config.SANDBOX_NETWORK == "none"
                else ""
            )
            + f" Times out after {config.COMMAND_TIMEOUT_SECONDS} seconds."
        )
    return (
        "Run a single command in the working directory. Shell features are not "
        "available: no pipes, redirection, globbing, ;, or &&. To save a command's "
        "output to a file, read it from this result and use write_file, or have "
        "the script write the file itself. "
        f"Allowed commands: {', '.join(LOCAL_ALLOWED_COMMANDS)}. "
        f"Times out after {config.COMMAND_TIMEOUT_SECONDS} seconds."
    )


def resolve_path(path: str) -> Path:
    """Resolve a path inside WORKDIR unless an outer container is the boundary."""
    resolved = (config.WORKDIR / path).resolve()
    if config.SANDBOX != "contained" and not resolved.is_relative_to(config.WORKDIR):
        raise ToolError(
            f"{path!r} is outside the working directory. "
            f"Use a path relative to {config.WORKDIR}."
        )
    return resolved


def run(
    command: str, request_approval: RequestApproval
) -> subprocess.CompletedProcess[str]:
    """Run a command under the configured sandbox policy."""
    if not command.strip():
        raise ToolError("Empty command.")

    if config.SANDBOX == "docker":
        return _run_docker(command)
    if config.SANDBOX == "contained":
        return _run_contained(command)
    return _run_local(command, request_approval)


def _run_contained(command: str) -> subprocess.CompletedProcess[str]:
    """Run full shell syntax inside an externally-owned container."""
    try:
        return subprocess.run(
            command,
            shell=True,
            cwd=config.WORKDIR,
            capture_output=True,
            text=True,
            timeout=config.COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise ToolError(
            f"Command timed out after {config.COMMAND_TIMEOUT_SECONDS} seconds."
        ) from None


def _run_local(
    command: str, request_approval: RequestApproval
) -> subprocess.CompletedProcess[str]:
    """Run one allowlisted command without shell features on the host."""
    try:
        args = shlex.split(command)
    except ValueError as e:
        raise ToolError(f"Could not parse command: {e}") from None

    if not args:
        raise ToolError("Empty command.")

    operators = [
        arg
        for arg in args
        if arg in SHELL_OPERATORS or arg.endswith(";") or arg.startswith(">")
    ]
    if operators:
        raise ToolError(
            f"Shell operators are not supported (found: {' '.join(operators)}). "
            "Run a single plain command. To save a command's output to a file, "
            "read the output from this result and use write_file, or have the "
            "script write the file itself."
        )

    if args[0] not in LOCAL_ALLOWED_COMMANDS:
        raise ToolError(
            f"{args[0]!r} is not an allowed command. "
            f"Allowed: {', '.join(LOCAL_ALLOWED_COMMANDS)}"
        )

    if args[0] in LOCAL_COMMANDS_REQUIRING_APPROVAL and not request_approval(
        f"run_shell: {command}"
    ):
        raise ToolError(
            "The user declined this command. "
            "Ask for guidance or try a different approach."
        )

    try:
        return subprocess.run(
            args,
            cwd=config.WORKDIR,
            capture_output=True,
            text=True,
            timeout=config.COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        raise ToolError(
            f"Command timed out after {config.COMMAND_TIMEOUT_SECONDS} seconds."
        ) from None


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


def _run_docker(command: str) -> subprocess.CompletedProcess[str]:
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
