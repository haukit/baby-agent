import builtins
from collections.abc import Callable
from typing import Any, cast

import pytest
from helpers import ScriptedClient, make_message, make_tool_call

from baby_agent import agent, config, repl, session, store, tools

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


def only_session(active_store: store.Store) -> session.Session:
    """Load the single session the REPL created during a test."""
    (path,) = (config.DATA_DIR / "sessions").glob("*/*.entries.jsonl")
    return session.Session.load(path.name.removesuffix(".entries.jsonl"), active_store)


def test_first_message_creates_a_session_and_runs_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first prompt seeds [system, task] and drives one run to finish."""
    install(monkeypatch, ScriptedClient([finish("c1", "did it")]))
    feed_input(monkeypatch, ["add a flag"])

    repl.repl(store.Store(), None)

    out = capsys.readouterr().out
    assert "did it" in out
    assert "[session cost:" in out

    sess = only_session(store.Store())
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

    repl.repl(store.Store(), None)

    assert len(list((config.DATA_DIR / "sessions").glob("*/*.entries.jsonl"))) == 1
    contents = [
        str(m.get("content", "")) for m in only_session(store.Store()).messages()
    ]
    assert "also do this" in contents


def test_slash_commands_without_a_session_are_friendly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """/log before any message explains itself instead of crashing."""
    feed_input(monkeypatch, ["/log", "/quit"])

    repl.repl(store.Store(), None)

    assert "[no session yet" in capsys.readouterr().out


def test_unknown_slash_command_points_at_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A typo'd command names itself and points at /help."""
    feed_input(monkeypatch, ["/frok abc", "/quit"])

    repl.repl(store.Store(), None)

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
        """Fork at the finish reply, computed after the first run persisted."""
        finish_reply = only_session(store.Store()).entries[2]
        return f"/fork {finish_reply.id}"

    feed_input(monkeypatch, ["the task", fork_command, "try B instead"])

    repl.repl(store.Store(), None)

    assert "[leaf moved to" in capsys.readouterr().out
    messages = only_session(store.Store()).messages()
    contents = [str(m.get("content", "")) for m in messages]
    assert "try B instead" in contents
    assert all("branch A done" not in c for c in contents)  # branch A is off-path


def test_slash_fork_with_a_bad_id_reports_the_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bad fork target prints the failure and keeps the REPL alive."""
    install(monkeypatch, ScriptedClient([finish("c1", "done")]))
    feed_input(monkeypatch, ["the task", "/fork nope", "/quit"])

    repl.repl(store.Store(), None)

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

    repl.repl(store.Store(), None)

    out = capsys.readouterr().out
    assert "[run interrupted]" in out
    assert "resume with" in out  # the exit line still names the session

    (trace,) = (config.DATA_DIR / "sessions").glob("*/*.trace.jsonl")
    assert '"outcome": "interrupted"' in trace.read_text()


def test_resumed_session_is_reused_not_recreated(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """repl() with a loaded session appends to it from the first prompt."""
    active_store = store.Store()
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


def seeded_tree() -> session.Session:
    """A session with a task, a three-call tool stretch, and a finish."""
    sess = session.Session.begin(
        "sess-log",
        store.Store(),
        cast(
            Any,
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "the task"},
            ],
        ),
    )
    calls = [
        {
            "id": f"c{i}",
            "type": "function",
            "function": {"name": name, "arguments": "{}"},
        }
        for i, name in enumerate(["read_file", "read_file", "run_shell"])
    ]
    sess.append_message(cast(Any, {"role": "assistant", "tool_calls": calls}))
    for call in calls:
        content = tools.wrap_untrusted("read_file", f"output of {call['id']}")
        sess.append_message(
            cast(Any, {"role": "tool", "tool_call_id": call["id"], "content": content})
        )
    sess.append_message(cast(Any, {"role": "assistant", "content": "all done"}))
    return sess


def test_render_log_collapses_tool_stretches_by_default() -> None:
    """The condensed view folds a tool-use stretch into one line with its last id."""
    sess = seeded_tree()

    rendered = repl.render_log(store.Store(), sess.id)

    assert "· 3 tool calls (read_file x2, run_shell)" in rendered
    assert f"..{sess.entries[-2].id}" in rendered  # the stretch keeps its last id
    assert "the task" in rendered and "all done" in rendered
    assert "assistant -> read_file" not in rendered


def test_render_log_full_shows_every_entry() -> None:
    """/log full prints the whole stretch, one entry per line."""
    sess = seeded_tree()

    rendered = repl.render_log(store.Store(), sess.id, full=True)

    assert "assistant -> read_file, read_file, run_shell" in rendered
    assert "·" not in rendered  # nothing is collapsed


def test_render_log_previews_the_payload_not_the_frame() -> None:
    """Tool result previews show the data, not the untrusted-data declaration."""
    sess = seeded_tree()

    rendered = repl.render_log(store.Store(), sess.id, full=True)

    assert "output of c0" in rendered
    assert "Content returned by" not in rendered
    for line in rendered.splitlines():
        assert "\n" not in line  # multi-line payloads flatten to one preview line


def test_render_log_nests_only_at_branch_points() -> None:
    """A linear session stays in one column; siblings indent under their fork."""
    sess = seeded_tree()
    fork_point = sess.entries[-2].id  # last tool reply of the stretch
    sess.move_to(fork_point)
    sess.append_message(cast(Any, {"role": "user", "content": "branch B"}))

    rendered = repl.render_log(store.Store(), sess.id, full=True)
    lines = rendered.splitlines()

    assert all(
        not line.startswith("  ") or "branch" in line or "all done" in line
        for line in lines[:4]
    )  # the linear head is unindented
    indented = [line for line in lines if line.startswith("  ")]
    assert len(indented) == 2  # exactly the two siblings under the fork point


def test_slash_tangent_answers_on_the_side(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """/tangent prints the explanation and leaves the task context untouched."""
    install(monkeypatch, ScriptedClient([finish("c1", "done via X")]))
    tangent_client = ScriptedClient([make_message(content="- X: a thing")])
    monkeypatch.setattr(repl, "OpenAI", lambda **kwargs: tangent_client)
    feed_input(monkeypatch, ["the task", "/tangent what is X, and Y?", "/quit"])

    repl.repl(store.Store(), None)

    out = capsys.readouterr().out
    assert "- X: a thing" in out
    assert "context unchanged" in out

    messages = only_session(store.Store()).messages()
    assert all("what is X, and Y?" not in str(m) for m in messages)
    # the question reached the model with its spacing and commas intact
    sent = str(tangent_client.calls[0]["messages"][-1]["content"])
    assert "what is X, and Y?" in sent


def test_slash_tangent_without_a_question_prints_usage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """/tangent with no text explains its usage instead of calling the model."""
    install(monkeypatch, ScriptedClient([finish("c1", "done")]))
    feed_input(monkeypatch, ["the task", "/tangent", "/quit"])

    repl.repl(store.Store(), None)

    assert "[usage: /tangent QUESTION]" in capsys.readouterr().out


def test_slash_tangent_before_a_session_is_friendly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """/tangent and /tangents before any message explain themselves."""
    feed_input(monkeypatch, ["/tangent what is X?", "/tangents", "/quit"])

    repl.repl(store.Store(), None)

    assert capsys.readouterr().out.count("[no session yet") == 2


def test_slash_tangents_prints_the_review(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """/tangents shows the session's saved Q&As with their full answers."""
    install(monkeypatch, ScriptedClient([finish("c1", "done via X")]))
    tangent_client = ScriptedClient([make_message(content="- X: a thing")])
    monkeypatch.setattr(repl, "OpenAI", lambda **kwargs: tangent_client)
    feed_input(monkeypatch, ["the task", "/tangent what is X?", "/tangents", "/quit"])

    repl.repl(store.Store(), None)

    out = capsys.readouterr().out
    assert "~ what is X?" in out


def test_render_log_sets_tangents_beside_the_branch() -> None:
    """A tangent renders as an indented ~ line and marks its entry with †."""
    sess = seeded_tree()
    sess.append_tangent("what is X?", "- X: a thing")

    rendered = repl.render_log(store.Store(), sess.id)
    lines = rendered.splitlines()

    (marked,) = [line for line in lines if "†" in line]
    assert "all done" in marked and "<- leaf" in marked
    (tangent_line,) = [line for line in lines if "~" in line]
    assert tangent_line.startswith("  ~ ")
    assert "tangent: what is X?" in tangent_line
    assert "- X: a thing" not in rendered  # answers stay out of the condensed view


def test_render_log_full_shows_tangent_answers() -> None:
    """/log full adds the answer preview under each tangent line."""
    sess = seeded_tree()
    sess.append_tangent("what is X?", "- X: a thing")

    rendered = repl.render_log(store.Store(), sess.id, full=True)

    assert "tangent: what is X?" in rendered
    assert "- X: a thing" in rendered


def test_render_log_splits_a_stretch_at_a_tangent() -> None:
    """A tangent asked mid-stretch surfaces its entry instead of hiding it."""
    sess = session.Session.begin(
        "sess-mid",
        store.Store(),
        cast(
            Any,
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "the task"},
            ],
        ),
    )
    call = {
        "id": "c0",
        "type": "function",
        "function": {"name": "read_file", "arguments": "{}"},
    }
    sess.append_message(cast(Any, {"role": "assistant", "tool_calls": [call]}))
    sess.append_message(
        cast(Any, {"role": "tool", "tool_call_id": "c0", "content": "out"})
    )
    sess.append_tangent("what is X?", "- X: a thing")
    sess.append_message(cast(Any, {"role": "assistant", "content": "all done"}))

    rendered = repl.render_log(store.Store(), sess.id)

    assert "· 1 tool call (read_file)" in rendered  # the head still collapses
    assert "tool: out †" in rendered  # the annotated entry surfaces
    assert "~" in rendered


def test_render_tangents_groups_by_entry_with_full_answers() -> None:
    """/tangents lists every Q&A under the entry it annotates, answers unabridged."""
    sess = seeded_tree()
    parent = sess.leaf_id
    sess.append_tangent("what is X?", "- X: a thing\n- also: more detail")
    sess.append_tangent("and Y?", "- Y: another")

    rendered = repl.render_tangents(store.Store(), sess.id)

    assert f"{parent} assistant: all done" in rendered
    assert "  ~ what is X?" in rendered
    assert "    - X: a thing" in rendered
    assert "    - also: more detail" in rendered  # multi-line answers survive whole
    assert "  ~ and Y?" in rendered
    assert "    - Y: another" in rendered


def test_render_tangents_reports_an_empty_session() -> None:
    """Without tangents, /tangents says so instead of printing blankness."""
    sess = seeded_tree()

    assert "[no tangents in this session]" in repl.render_tangents(
        store.Store(), sess.id
    )


def test_display_prints_plainly_when_not_a_tty(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without a terminal the pager is not invoked."""
    repl._display("one line\n")

    assert capsys.readouterr().out == "one line\n"


def test_display_pages_tall_output_on_a_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tall output on a tty goes through $PAGER instead of scrolling past."""
    from types import SimpleNamespace

    paged: dict[str, Any] = {}
    monkeypatch.setattr(
        repl, "sys", SimpleNamespace(stdout=SimpleNamespace(isatty=lambda: True))
    )
    monkeypatch.setattr(
        repl,
        "shutil",
        SimpleNamespace(get_terminal_size=lambda: SimpleNamespace(lines=5)),
    )
    monkeypatch.setattr(
        repl,
        "subprocess",
        SimpleNamespace(run=lambda argv, input: paged.update(argv=argv, text=input)),
    )
    monkeypatch.setenv("PAGER", "less -RFX")

    repl._display("x\n" * 10)

    assert paged["argv"] == ["less", "-RFX"]
    assert paged["text"] == b"x\n" * 10


def test_slash_memory_needs_no_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """/memory is project-scoped: it works before any session exists."""
    active_store = store.Store()
    active_store.remember("prefers tabs")
    feed_input(monkeypatch, ["/memory", "/quit"])

    repl.repl(active_store, None)

    out = capsys.readouterr().out
    assert "[memory file: /" in out  # an absolute path
    assert str(active_store.memory_path()) in out
    assert "- prefers tabs" in out


def test_slash_memory_reports_an_empty_file(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With nothing saved, /memory says so instead of printing blankness."""
    feed_input(monkeypatch, ["/memory", "/quit"])

    repl.repl(store.Store(), None)

    assert "[no notes saved for this project]" in capsys.readouterr().out
