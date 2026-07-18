import subprocess
import sys

import pytest

from baby_agent import cli


def test_module_entrypoint_actually_invokes_main() -> None:
    """`python -m baby_agent` runs the CLI (regression: __main__ must call main)."""
    result = subprocess.run(
        [sys.executable, "-m", "baby_agent"],
        capture_output=True,
        text=True,
    )
    # No task and no --resume: argparse rejects it, which proves main() executed
    # rather than the module importing and silently exiting.
    assert result.returncode != 0
    assert "usage" in result.stderr.lower()


def test_a_bare_task_is_a_new_run() -> None:
    """A positional argument starts a new run with no resume or redirect."""
    args = cli.parse_args(["build the thing"])

    assert args.task == "build the thing"
    assert args.resume is None and args.message is None


def test_resume_by_id() -> None:
    """--resume names a saved run and implies no new task."""
    args = cli.parse_args(["--resume", "20260101-120000"])

    assert args.resume == "20260101-120000"
    assert args.task is None and args.message is None


def test_resume_with_a_redirect_message() -> None:
    """--resume with -m carries a new instruction to inject."""
    args = cli.parse_args(["--resume", "run-1", "-m", "do Y instead"])

    assert args.resume == "run-1" and args.message == "do Y instead"


@pytest.mark.parametrize(
    "argv",
    [
        [],  # neither task nor resume (the group is required)
        ["a task", "--resume", "r"],  # task and resume are mutually exclusive
        ["-m", "orphan message"],  # --message without --resume
    ],
)
def test_invalid_combinations_are_rejected(argv: list[str]) -> None:
    """argparse exits on missing, conflicting, or misused arguments."""
    with pytest.raises(SystemExit):
        cli.parse_args(argv)
