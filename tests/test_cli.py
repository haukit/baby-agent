import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from baby_agent import agent, cli, config, store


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


def test_a_bare_task_is_a_new_session() -> None:
    """A positional argument starts a new session with no resume or redirect."""
    args = cli.parse_args(["build the thing"])

    assert args.task == "build the thing"
    assert args.resume is None and args.message is None


def test_resume_by_id() -> None:
    """--resume names a saved session and implies no new task."""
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
        ["-m", "orphan message"],  # --message with neither task nor resume
        ["a task", "-m", "msg"],  # --message alongside a task, not a resume
    ],
)
def test_invalid_combinations_are_rejected(argv: list[str]) -> None:
    """argparse exits on missing, conflicting, or misused arguments."""
    with pytest.raises(SystemExit):
        cli.parse_args(argv)


@pytest.fixture()
def cli_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A runnable CLI environment: temp workdir, an API key, no real model calls."""
    monkeypatch.setattr(config, "WORKDIR", tmp_path)
    monkeypatch.setattr(config, "SESSIONS_DIR", tmp_path / ".agent-sessions")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    return tmp_path


@pytest.fixture()
def ran(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the agent loop, recording what main handed it."""
    calls: list[dict[str, Any]] = []

    def fake_run_agent(
        messages: Any, session_id: str, meta: Any = None, active_store: Any = None
    ) -> str:
        calls.append(
            {
                "messages": messages,
                "session_id": session_id,
                "meta": meta,
                "store": active_store,
            }
        )
        return "stub answer"

    monkeypatch.setattr(agent, "run_agent", fake_run_agent)
    return calls


def invoke(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    """Run cli.main() with the given command line."""
    monkeypatch.setattr(sys, "argv", ["baby_agent", *argv])
    cli.main()


def trace_events(runs_dir: Path) -> list[dict[str, Any]]:
    """Read every event from the single trace file a session produced."""
    (path,) = runs_dir.glob("*.trace.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_main_starts_a_new_session_seeded_with_project_memory(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """A new session seeds [system, task], folds in memory, and starts from zero counters."""
    store.FileStore().remember("the user prefers tabs", config.PROJECT, "earlier-run")

    invoke(monkeypatch, "do the thing")

    (call,) = ran
    messages = call["messages"]
    assert len(messages) == 2
    assert messages[1] == {"role": "user", "content": "do the thing"}
    assert "the user prefers tabs" in str(messages[0]["content"])
    assert call["meta"] == store.SessionMeta()  # a fresh session starts unmetered
    assert isinstance(call["store"], store.FileStore)


def test_main_resumes_a_saved_session_with_its_lifetime_counters(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """Resuming reloads the transcript and continues the session's counters."""
    saved = store.FileStore()
    transcript = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "original task"},
    ]
    saved.save_run("run-x", config.PROJECT, transcript)  # type: ignore[arg-type]
    saved.save_meta(
        "run-x", store.SessionMeta(tokens_used=500, cost_usd=0.02, iterations=4)
    )

    invoke(monkeypatch, "--resume", "run-x")

    (call,) = ran
    assert call["session_id"] == "run-x"
    assert call["messages"] == transcript
    assert call["meta"].tokens_used == 500 and call["meta"].iterations == 4


def test_main_appends_a_redirect_when_resuming_with_a_message(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """-m on a resume appends the new instruction to the reloaded transcript."""
    saved = store.FileStore()
    saved.save_run(
        "run-x",
        config.PROJECT,
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "original task"},
        ],  # type: ignore[arg-type]
    )

    invoke(monkeypatch, "--resume", "run-x", "-m", "do Y instead")

    (call,) = ran
    assert "do Y instead" in str(call["messages"][-1]["content"])


def test_main_exits_cleanly_when_the_session_does_not_exist(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """An unknown session id is a friendly exit, not a LookupError traceback."""
    with pytest.raises(SystemExit) as exit_info:
        invoke(monkeypatch, "--resume", "never-saved")

    assert "never-saved" in str(exit_info.value)
    assert ran == []  # the agent never started


def test_main_exits_when_the_api_key_is_missing(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """Without credentials the run stops before any work or trace file."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(SystemExit) as exit_info:
        invoke(monkeypatch, "do the thing")

    assert "OPENAI_API_KEY" in str(exit_info.value)
    assert ran == []


def test_main_survives_a_trace_directory_outside_the_workdir(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """Printing the trace path must not assume it sits inside the workdir."""
    outside = cli_env.parent / "harbor-logs"
    monkeypatch.setattr(config, "SESSIONS_DIR", outside)

    invoke(monkeypatch, "do the thing")

    assert trace_events(outside)[0]["event"] == "run_start"


def test_main_writes_a_trace_file_opening_with_run_start(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """Every session leaves a JSONL trace whose first event describes the run."""
    invoke(monkeypatch, "do the thing")

    first = trace_events(config.SESSIONS_DIR)[0]
    assert first["event"] == "run_start"
    assert first["task"] == "do the thing"
    assert first["resumed"] is False
    # The run records its own configuration, so a trace is self-describing.
    assert first["sandbox"] == "off"
    assert first["store_backend"] == "file"


def test_run_start_records_the_sandbox_mode_in_use(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """A sandboxed run is labelled as such, so runs can be compared after the fact."""
    monkeypatch.setattr(config, "SANDBOX", "docker")

    invoke(monkeypatch, "do the thing")

    assert trace_events(config.SESSIONS_DIR)[0]["sandbox"] == "docker"


def test_main_mirrors_events_into_sqlite_when_that_backend_is_active(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """The SQLite backend adds a second sink, so events also land in the database."""
    monkeypatch.setattr(config, "STORE_BACKEND", "sqlite")
    monkeypatch.setattr(config, "DB_PATH", cli_env / "agent.db")

    invoke(monkeypatch, "do the thing")

    (call,) = ran
    events = store.SqliteStore(cli_env / "agent.db").session_events(call["session_id"])
    assert [e["event"] for e in events] == ["run_start"]


def test_main_records_an_interrupted_run_without_crashing(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path
) -> None:
    """Ctrl-C ends the run through the interrupted path, leaving a resumable trace."""

    def interrupt(*_args: Any, **_kwargs: Any) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(agent, "run_agent", interrupt)

    invoke(monkeypatch, "do the thing")  # must not propagate

    end = trace_events(config.SESSIONS_DIR)[-1]
    assert end["event"] == "run_end" and end["outcome"] == "interrupted"


def test_main_records_a_crash_and_reraises_it(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path
) -> None:
    """An unexpected failure is traced as crashed and still surfaces to the user."""

    def explode(*_args: Any, **_kwargs: Any) -> str:
        raise RuntimeError("the wheels came off")

    monkeypatch.setattr(agent, "run_agent", explode)

    with pytest.raises(RuntimeError, match="wheels came off"):
        invoke(monkeypatch, "do the thing")

    end = trace_events(config.SESSIONS_DIR)[-1]
    assert end["event"] == "run_end" and end["outcome"] == "crashed"
    assert "wheels came off" in end["error"]
