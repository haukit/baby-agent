"""The contained shell mode."""

import subprocess
import sys
from pathlib import Path

import pytest

from baby_agent import config, tools
from baby_agent.errors import ToolError


@pytest.fixture(autouse=True)
def contained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every case in this module as if inside an externally-owned container."""
    monkeypatch.setattr(config, "SANDBOX", "contained")
    monkeypatch.setattr(config, "WORKDIR", tmp_path)


def test_shell_operators_are_allowed() -> None:
    """Pipes and redirection should work in contained mode."""
    result = tools.run_shell("echo one two three | wc -w")

    assert "exit code: 0" in result
    assert "3" in result


def test_redirection_writes_a_file(tmp_path: Path) -> None:
    """Redirection must actually reach the filesystem."""
    tools.run_shell("echo hello > greeting.txt")

    assert (tmp_path / "greeting.txt").read_text().strip() == "hello"


def test_commands_outside_the_allowlist_run() -> None:
    """The allowlist is host-only so does not apply here."""
    result = tools.run_shell("env")

    assert "exit code: 0" in result


def test_no_approval_is_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    """Approval gates arbitrary code on the host; should not trigger when contained."""
    monkeypatch.setattr(
        tools, "approve", lambda _: pytest.fail("approval must not be requested")
    )

    assert "exit code: 0" in tools.run_shell("python3 -c 'print(1)'")


def test_commands_run_in_the_working_directory(tmp_path: Path) -> None:
    """Relative work lands in the task directory, not wherever the process started."""
    (tmp_path / "marker.txt").write_text("here\n")

    assert "marker.txt" in tools.run_shell("ls")


def test_a_failing_command_reports_its_exit_code() -> None:
    """A non-zero exit is a result the model can read, not an exception."""
    result = tools.run_shell("exit 3")

    assert "exit code: 3" in result


def test_stderr_is_captured() -> None:
    """Error output has to reach the model or it cannot self-correct."""
    assert "nope" in tools.run_shell("echo nope >&2")


def test_a_hanging_command_still_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dropping the allowlist must not drop the timeout so that the loop stays bounded."""
    monkeypatch.setattr(config, "COMMAND_TIMEOUT_SECONDS", 1)

    with pytest.raises(ToolError, match="timed out"):
        tools.run_shell("sleep 5")


def test_an_empty_command_is_refused() -> None:
    """The empty-command guard is shared by every mode."""
    with pytest.raises(ToolError, match="Empty command"):
        tools.run_shell("   ")


def test_the_docker_sandbox_is_not_nested(monkeypatch: pytest.MonkeyPatch) -> None:
    """Contained mode must never spawn a container, otherwise the task is not there."""
    monkeypatch.setattr(
        tools.sandbox, "run", lambda _: pytest.fail("must not start a container")
    )

    assert "exit code: 0" in tools.run_shell("echo hi")


def test_the_advertised_contract_matches_the_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale description would make the model avoid syntax it is allowed to use."""
    monkeypatch.setenv("AGENT_SANDBOX", "contained")

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from baby_agent import tools; print(tools._RUN_SHELL_DESCRIPTION)",
        ],
        capture_output=True,
        text=True,
    )

    assert "Full shell syntax" in proc.stdout
    assert "Allowed commands" not in proc.stdout


def test_an_unknown_sandbox_mode_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo must not silently fall back to the restrictive host path."""
    monkeypatch.setenv("AGENT_SANDBOX", "containd")

    proc = subprocess.run(
        [sys.executable, "-c", "import baby_agent.config"],
        capture_output=True,
        text=True,
    )

    assert proc.returncode != 0
    assert "AGENT_SANDBOX" in proc.stderr


def test_the_file_tools_reach_outside_the_working_directory(tmp_path: Path) -> None:
    """Tasks legitimately edit system paths, which run_shell can already write."""
    outside = tmp_path.parent / "outside.conf"

    tools.write_file(str(outside), "listen 8080;\n")

    assert "listen 8080;" in tools.read_file(str(outside))


def test_editing_a_file_outside_the_working_directory(tmp_path: Path) -> None:
    """edit_file has to reach the same paths write_file does."""
    outside = tmp_path.parent / "editable.conf"
    outside.write_text("listen 80;\n")

    tools.edit_file(str(outside), "80", "8080")

    assert outside.read_text() == "listen 8080;\n"


def test_relative_paths_still_resolve_inside_the_working_directory() -> None:
    """Relaxing the jail must not change where an ordinary relative path lands."""
    assert tools.resolve_path("sub/file.txt") == config.WORKDIR / "sub/file.txt"


@pytest.mark.parametrize("mode", ["off", "docker"])
def test_other_modes_keep_the_jail(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Host and per-command sandbox still apply the path jail."""
    monkeypatch.setattr(config, "SANDBOX", mode)

    with pytest.raises(ToolError, match="outside the working directory"):
        tools.resolve_path("/etc/passwd")


@pytest.mark.parametrize("mode", ["off", "docker"])
def test_other_modes_keep_rejecting_symlink_escapes(
    mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Path jail should hold for symlinks."""
    monkeypatch.setattr(config, "SANDBOX", mode)
    (tmp_path / "link").symlink_to(tmp_path.parent)

    with pytest.raises(ToolError, match="outside the working directory"):
        tools.resolve_path("link/secret.txt")
