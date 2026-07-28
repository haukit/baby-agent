"""The Docker sandbox: containment flags, routing, failures, and real containers."""

import shutil
import subprocess
from pathlib import Path
from subprocess import CompletedProcess
from typing import Any

import pytest

from baby_agent import config, sandbox, tools


def _docker_available() -> bool:
    """True when the docker CLI exists and its daemon answers."""
    if shutil.which("docker") is None:
        return False
    try:
        probe = subprocess.run(["docker", "info"], capture_output=True, timeout=5)
    except subprocess.TimeoutExpired:
        return False
    return probe.returncode == 0


HAVE_DOCKER = _docker_available()

needs_docker = pytest.mark.skipif(not HAVE_DOCKER, reason="docker daemon not available")


def ok_result(stdout: str = "ok") -> CompletedProcess[str]:
    """A successful completed process in the shape sandbox execution returns."""
    return CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


def test_resolve_path_accepts_paths_inside_the_workdir() -> None:
    """A relative path resolves to a location under WORKDIR."""
    assert sandbox.resolve_path("sub/file.txt") == config.WORKDIR / "sub/file.txt"


@pytest.mark.parametrize("escape", ["../outside.txt", "/etc/passwd", "a/../../b"])
def test_resolve_path_rejects_escapes(escape: str) -> None:
    """Paths that resolve outside WORKDIR are refused."""
    with pytest.raises(sandbox.ToolError, match="outside the working directory"):
        sandbox.resolve_path(escape)


def test_resolve_path_rejects_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symlink inside the jail that points outside it is still refused."""
    monkeypatch.setattr(config, "WORKDIR", tmp_path)
    (tmp_path / "link").symlink_to(tmp_path.parent)

    with pytest.raises(sandbox.ToolError, match="outside the working directory"):
        sandbox.resolve_path("link/secret.txt")


def test_docker_args_pin_down_the_containment_flags() -> None:
    """The container gets no network, resource caps, and only the workdir mount."""
    args = sandbox.docker_args("echo hi", "box-1")

    assert args[:3] == ["docker", "run", "--rm"]
    assert args[args.index("--network") + 1] == config.SANDBOX_NETWORK
    assert args[args.index("--memory") + 1] == config.SANDBOX_MEMORY
    assert args[args.index("--pids-limit") + 1] == "256"
    mount = args[args.index("--mount") + 1]
    assert mount == f"type=bind,source={config.WORKDIR},target=/workspace"
    assert args[args.index("--workdir") + 1] == "/workspace"
    assert args[-4:] == [config.SANDBOX_IMAGE, "/bin/sh", "-c", "echo hi"]


def test_sandboxed_run_shell_skips_allowlist_and_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the sandbox on, containment replaces the local gates entirely."""
    monkeypatch.setattr(config, "SANDBOX", "docker")
    monkeypatch.setattr(sandbox, "_run_docker", lambda command: ok_result("piped"))

    def fail_if_asked(description: str) -> bool:
        raise AssertionError("approval must not be requested in sandbox mode")

    monkeypatch.setattr(tools, "request_approval", fail_if_asked)

    # Operators and non-allowlisted programs, rejected locally, pass through here.
    result = tools.run_shell("cat data.txt | sort | uniq -c && rm tmp.txt")

    assert "exit code: 0" in result and "piped" in result


def test_sandboxed_run_shell_still_rejects_an_empty_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A blank command is refused before any container is started."""
    monkeypatch.setattr(config, "SANDBOX", "docker")
    monkeypatch.setattr(
        sandbox, "_run_docker", lambda command: pytest.fail("must not reach docker")
    )

    with pytest.raises(tools.ToolError, match="Empty command"):
        tools.run_shell("   ")


def test_timeout_kills_the_container_before_reporting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung command kills the named container, not just the docker client."""
    killed: list[str] = []

    def fake_run(args: list[str], **_kwargs: Any) -> CompletedProcess[str]:
        if args[:2] == ["docker", "kill"]:
            killed.append(args[2])
            return ok_result()
        raise subprocess.TimeoutExpired(cmd=args, timeout=1)

    monkeypatch.setattr(sandbox.subprocess, "run", fake_run)

    with pytest.raises(sandbox.ToolError, match="timed out"):
        sandbox._run_docker("sleep 999")

    assert len(killed) == 1 and killed[0].startswith("baby-agent-")


def test_missing_docker_is_a_corrective_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No docker binary becomes a ToolError telling the model to involve the user."""

    def no_docker(*_args: Any, **_kwargs: Any) -> CompletedProcess[str]:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(sandbox.subprocess, "run", no_docker)

    with pytest.raises(sandbox.ToolError, match="not installed"):
        sandbox._run_docker("echo hi")


def test_docker_daemon_failure_is_a_corrective_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """docker's own failures (exit 125) surface as a sandbox error, not exit code."""
    broken = CompletedProcess(
        args=[], returncode=125, stdout="", stderr="docker: no such image"
    )
    monkeypatch.setattr(sandbox.subprocess, "run", lambda *a, **k: broken)

    with pytest.raises(sandbox.ToolError, match="could not start"):
        sandbox._run_docker("echo hi")


@pytest.fixture()
def docker_sandbox(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point run_shell at a real container over a temp workdir, on a small image."""
    monkeypatch.setattr(config, "SANDBOX", "docker")
    monkeypatch.setattr(config, "SANDBOX_IMAGE", "alpine:3")
    monkeypatch.setattr(config, "WORKDIR", tmp_path)
    return tmp_path


@needs_docker
def test_docker_runs_shell_features_end_to_end(docker_sandbox: Path) -> None:
    """Pipes work inside the container and the output comes back framed."""
    result = tools.run_shell("echo hello | tr a-z A-Z")

    assert "exit code: 0" in result and "HELLO" in result


@needs_docker
def test_docker_sees_the_mounted_workdir(docker_sandbox: Path) -> None:
    """The host working directory is visible read-write at /workspace."""
    (docker_sandbox / "marker.txt").write_text("from the host\n")

    read_back = tools.run_shell("cat marker.txt")
    assert "from the host" in read_back

    tools.run_shell("echo from-the-container > out.txt")
    assert (docker_sandbox / "out.txt").read_text().strip() == "from-the-container"


@needs_docker
def test_docker_does_not_leak_the_agent_environment(
    docker_sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Secrets in the agent's environment never appear inside the container."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret")

    assert "sk-super-secret" not in tools.run_shell("env")


@needs_docker
def test_docker_blocks_the_network(docker_sandbox: Path) -> None:
    """With SANDBOX_NETWORK=none, outbound connections fail inside the container."""
    result = tools.run_shell("wget -T 2 -q -O- http://example.com")

    assert "exit code: 0" not in result


@needs_docker
def test_docker_timeout_kills_the_real_container(
    docker_sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuinely hung container is killed and reported within the timeout."""
    monkeypatch.setattr(config, "COMMAND_TIMEOUT_SECONDS", 5)

    with pytest.raises(tools.ToolError, match="timed out"):
        tools.run_shell("sleep 60")

    survivors = subprocess.run(
        ["docker", "ps", "--filter", "name=baby-agent-", "-q"],
        capture_output=True,
        text=True,
    )
    assert survivors.stdout.strip() == ""  # nothing left running
