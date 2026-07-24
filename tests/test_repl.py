import builtins
from collections.abc import Callable
from typing import Any, cast

import pytest
from helpers import ScriptedClient, make_message, make_tool_call

from baby_agent import agent, config, repl, session, store

FeedItem = str | Callable[[], str]


def feed_input(monkeypatch: pytest.MonkeyPatch, items: list[FeedItem]) -> None:
    """Serve scripted REPL input; exhaustion raises EOFError like Ctrl-D."""
    iterator = iter(items)

    def fake_input(_prompt: str = "") -> str:
        try:
            item = next(iterator)
        except StopIteration:
            raise EOFError from None
        return item() if callable(item) else item

    monkeypatch.setattr(builtins, "input", fake_input)


def install(monkeypatch: pytest.MonkeyPatch, client: object) -> None:
    """Make run_agent construct the given scripted client instead of OpenAI."""
    monkeypatch.setattr(agent, "OpenAI", lambda **kwargs: client)


def finish(call_id: str, summary: str) -> Any:
    """A scripted assistant message that ends a run with the given summary."""
    return make_message(
        tool_calls=[make_tool_call(call_id, "finish", f'{{"summary": "{summary}"}}')]
    )


def only_session(active_store: store.FileStore) -> session.Session:
    """Load the single session the REPL created during a test."""
    (path,) = config.SESSIONS_DIR.glob("*.entries.jsonl")
    return session.Session.load(path.name.removesuffix(".entries.jsonl"), active_store)


def test_first_message_creates_a_session_and_runs_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[[str]]
) -> None:
    """The first prompt seeds [system, task] and drives one run to finish."""
    install(monkeypatch, ScriptedClient([finish("c1", "did it")]))
    feed_input(monkeypatch, ["add a flag"])

    repl.repl(store.FileStore(), None)

    out = capsys.readouterr().out
    assert "did it" in out
    assert "[session cost:" in out

    sess = only_session(store.FileStore())
    messages = sess.messages()
    assert messages[1] == {"role": "user", "content": "add a flag"}


def test_follow_up_messages_continue_the_same_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second prompt appends to the session instead of starting a new one."""
    install(
        monkeypatch,
        ScriptedClient([finish("c1", "first done"), finish("c2", "second done")]),
    )
    feed_input(monkeypatch, ["first task", "also do this"])

    repl.repl(store.FileStore(), None)

    assert len(list(config.SESSIONS_DIR.glob("*.entries.jsonl"))) == 1
    contents = [
        str(m.get("content", "")) for m in only_session(store.FileStore()).messages()
    ]
    assert "also do this" in contents


def test_slash_commands_without_a_session_are_friendly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[[str]]
) -> None:
    """/log before any message explains itself instead of crashing."""
    feed_input(monkeypatch, ["/log", "/quit"])

    repl.repl(store.FileStore(), None)

    assert "[no session yet" in capsys.readouterr().out


def test_unknown_slash_command_points_at_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A typo'd command names itself and points at /help."""
    feed_input(monkeypatch, ["/frok abc", "/quit"])

    repl.repl(store.FileStore(), None)

    assert "[unknown command /frok" in capsys.readouterr().out


def test_slash_fork_moves_the_leaf_and_grows_a_sibling(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """/fork rewinds to an entry; the next message forks the session there."""
    install(
        monkeypatch,
        ScriptedClient([finish("c1", "branch A done"), finish("c2", "branch B done")]),
    )

    def fork_command() -> str:
        """Fork back to the task entry, computed after the first run persisted."""
        task_entry = only_session(store.FileStore()).entries[1]
        return f"/fork {task_entry.id}"

    feed_input(monkeypatch, ["the task", fork_command, "try B instead"])

    repl.repl(store.FileStore(), None)

    assert "[leaf moved to" in capsys.readouterr().out
    messages = only_session(store.FileStore()).messages()
    contents = [str(m.get("content", "")) for m in messages]
    assert "try B instead" in contents
    assert all("branch A done" not in c for c in contents)  # branch A is off-path


def test_slash_fork_with_a_bad_id_reports_the_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bad fork target prints the failure and keeps the REPL alive."""
    install(monkeypatch, ScriptedClient([finish("c1", "done")]))
    feed_input(monkeypatch, ["the task", "/fork nope", "/quit"])

    repl.repl(store.FileStore(), None)

    assert "[cannot fork:" in capsys.readouterr().out


def test_ctrl_c_mid_run_returns_to_the_prompt(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Interrupting a run cancels it, records the outcome, and keeps the REPL."""

    class InterruptedClient:
        """A model client whose first call raises KeyboardInterrupt."""

        def __init__(self) -> None:
            """Wire the chat.completions.create attribute chain"""
            self.chat = cast(Any, self)
            self.completions = self

        def create(self, **kwargs: Any) -> Any:
            """Simulate Ctrl-C arriving during the model call."""
            raise KeyboardInterrupt

    install(monkeypatch, InterruptedClient())
    feed_input(monkeypatch, ["the task", "/quit"])

    repl.repl(store.FileStore(), None)

    out = capsys.readouterr().out
    assert "[run interrupted]" in out
    assert "resume with" in out  # the exit line still names the session

    (trace,) = config.SESSIONS_DIR.glob("*.trace.jsonl")
    assert '"outcome": "interrupted"' in trace.read_text()


def test_resumed_session_is_reused_not_recreated(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """repl() with a loaded session appends to it from the first prompt."""
    active_store = store.FileStore()
    sess = session.Session.begin(
        "sess-1",
        active_store,
        cast(
            Any,
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "original task"},
            ],
        ),
    )
    install(monkeypatch, ScriptedClient([finish("c1", "continued")]))
    feed_input(monkeypatch, ["keep going"])

    repl.repl(active_store, sess)

    assert "session sess-1" in capsys.readouterr().out
    contents = [str(m.get("content", "")) for m in sess.messages()]
    assert "keep going" in contents
