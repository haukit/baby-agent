import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from baby_agent import agent, cli, config, session, store


def test_module_entrypoint_actually_invokes_main() -> None:
    """`python -m baby_agent` runs the CLI (regression: __main__ must call main)."""
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    result = subprocess.run(
        [sys.executable, "-m", "baby_agent"],
        capture_output=True,
        text=True,
        env=env,
    )
    # Without credentials main() exits with its own message, which proves it
    # executed rather than the module importing and silently doing nothing.
    assert result.returncode != 0
    assert "OPENAI_API_KEY" in result.stderr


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


def test_resume_with_a_fork_point() -> None:
    """--resume with --at names the entry to fork from."""
    args = cli.parse_args(["--resume", "run-1", "--at", "abc123"])

    assert args.resume == "run-1" and args.at == "abc123"


def test_log_mode_names_a_session() -> None:
    """--log asks for a session's tree and implies no task or resume."""
    args = cli.parse_args(["--log", "run-1"])

    assert args.log == "run-1"
    assert args.task is None and args.message is None


def test_bare_invocation_parses_as_the_repl() -> None:
    """No task, resume, or log: every mode field is None, selecting the REPL."""
    args = cli.parse_args([])

    assert args.task is None and args.resume is None and args.log is None


@pytest.mark.parametrize(
    "argv",
    [
        ["a task", "--resume", "r"],  # task and resume are mutually exclusive
        ["-m", "orphan message"],  # --message with neither task nor resume
        ["a task", "-m", "msg"],  # --message alongside a task, not a resume
        ["a task", "--at", "e1"],  # --at alongside a task, not a resume
        ["a task", "--log", "r"],  # log is exclusive with a task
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

    def fake_run_agent(run_session: Any, meta: Any = None) -> str:
        calls.append({"session": run_session, "meta": meta})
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
    messages = call["session"].messages()
    assert len(messages) == 2
    assert messages[1] == {"role": "user", "content": "do the thing"}
    assert "the user prefers tabs" in str(messages[0]["content"])
    assert call["meta"] == store.SessionMeta()  # a fresh session starts unmetered
    assert isinstance(call["session"].store, store.FileStore)


def test_main_resumes_a_saved_session_with_its_lifetime_counters(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """A one-shot resume reloads the session and continues it counters."""
    saved = store.FileStore()
    transcript: list[Any] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "original task"},
    ]
    session.Session.begin("run-x", saved, transcript)
    saved.save_meta(
        "run-x", store.SessionMeta(tokens_used=500, cost_usd=0.02, iterations=4)
    )

    invoke(monkeypatch, "--resume", "run-x", "-m", "carry on")

    (call,) = ran
    assert call["session"].id == "run-x"
    assert call["session"].messages()[:2] == transcript
    assert call["meta"].tokens_used == 500 and call["meta"].iterations == 4


def test_main_without_arguments_launches_the_repl(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """Bare baby-agent opens the REPL with no session instead of erroring."""
    opened: list[Any] = []
    monkeypatch.setattr(
        cli.repl, "repl", lambda active_store, sess=None: opened.append(sess)
    )

    invoke(monkeypatch)

    assert opened == [None]
    assert ran == []  # no one-shot run happened


def test_main_resume_without_message_opens_the_repl_in_that_session(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """--resume alone reopens the session interactively rather than running it."""
    session.Session.begin(
        "run-x",
        store.FileStore(),
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "original task"},
        ],
    )
    opened: list[Any] = []
    monkeypatch.setattr(
        cli.repl, "repl", lambda active_store, sess: opened.append(sess)
    )

    invoke(monkeypatch, "--resume", "run-x")

    assert len(opened) == 1 and opened[0].id == "run-x"
    assert ran == []


def test_main_appends_a_redirect_when_resuming_with_a_message(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """-m on a resume appends the new instruction to the reloaded transcript."""
    session.Session.begin(
        "run-x",
        store.FileStore(),
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "original task"},
        ],
    )

    invoke(monkeypatch, "--resume", "run-x", "-m", "do Y instead")

    (call,) = ran
    assert "do Y instead" in str(call["session"].messages()[-1]["content"])


def forked_fixture_run(session_id: str) -> tuple[session.Session, str]:
    """Seed a session with two answered tool rounds; return it and the mid-point id."""
    h = session.Session.begin(
        session_id,
        store.FileStore(),
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "original task"},
        ],
    )

    mid_point: str | None = None
    for call_id in ("c1", "c2"):
        h.append_message(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            }
        )
        h.append_message({"role": "tool", "tool_call_id": call_id, "content": "out"})
        if call_id == "c1":
            mid_point = h.leaf_id

    assert mid_point is not None
    return h, mid_point


def test_main_forks_at_an_earlier_entry(
    monkeypatch: pytest.MonkeyPatch,
    cli_env: Path,
    ran: list[dict[str, Any]],
) -> None:
    """--at moves the leaf, so the agent resumes from the forked content."""
    _, mid_point = forked_fixture_run("run-x")

    invoke(monkeypatch, "--resume", "run-x", "--at", mid_point, "-m", "try B")

    (call,) = ran
    messages = call["session"].messages()
    assert all("c2" not in str(m) for m in messages)  # the second round is off-path
    assert "try B" in str(messages[-1]["content"])
    assert trace_events(config.SESSIONS_DIR)[0]["forked_at"] == mid_point


def test_main_exits_when_the_fork_point_is_unknown(
    monkeypatch: pytest.MonkeyPatch, cli_env: Path, ran: list[dict[str, Any]]
) -> None:
    """A bad --at is a friendly exit before any model call."""
    forked_fixture_run("run-x")

    with pytest.raises(SystemExit) as exit_info:
        invoke(monkeypatch, "--resume", "run-x", "--at", "no-such-entry")

    assert "no-such-entry" in str(exit_info.value)
    assert ran == []


def test_log_prints_the_history_tree_with_ids(
    monkeypatch: pytest.MonkeyPatch,
    cli_env: Path,
    ran: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--log lists every entry with its id, marking the leaf."""
    h, mid_point = forked_fixture_run("run-x")
    h.move_to(mid_point)
    h.append_message({"role": "user", "content": "branch B"})

    invoke(monkeypatch, "--log", "run-x")

    out = capsys.readouterr().out
    assert mid_point in out
    assert "branch B" in out
    assert "<- leaf" in out
    assert ran == []  # the agent never started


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
    events = store.SqliteStore(cli_env / "agent.db").session_events(call["session"].id)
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
