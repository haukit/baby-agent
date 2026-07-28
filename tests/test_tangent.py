"""Tangents: side questions answered beside the branch, leaving its context untouched."""

from typing import Any, cast

import pytest
from helpers import ScriptedClient, make_message, make_usage

from baby_agent import context, llm, store
from baby_agent.session import EntryKind, Session


def build_session(session_id: str = "run-t") -> Session:
    """A [system, task] session with one assistant reply to ask tangents about."""
    session = Session.create(
        session_id,
        store.Store(),
        cast(
            Any,
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "task"},
            ],
        ),
    )
    session.append_message(cast(Any, {"role": "assistant", "content": "done via X"}))
    return session


def explainer(answer: str = "- X: a thing") -> ScriptedClient:
    """A client whose one canned response is the tangent answer."""
    return ScriptedClient(
        [make_message(content=answer)],
        usage=make_usage(prompt=10, completion=5, total=15),
    )


def install(monkeypatch: pytest.MonkeyPatch, client: object) -> None:
    """Serve the given scripted client to every model-calling code path."""
    monkeypatch.setattr(llm, "make_client", lambda: client)


def test_tangent_answers_without_entering_the_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Q&A is persisted beside the branch; the context stays byte-identical."""
    install(monkeypatch, explainer())
    session = build_session()
    leaf_before = session.active_leaf_id
    messages_before = list(session.messages())

    answer = context.tangent(session, "what is X?")

    assert answer == "- X: a thing"
    assert session.active_leaf_id == leaf_before
    assert session.messages() == messages_before

    entry = session.entry_log[-1]
    assert entry.kind == EntryKind.TANGENT
    assert entry.parent_entry_id == leaf_before
    assert entry.payload == {"question": "what is X?", "answer": "- X: a thing"}
    assert entry.model_usage is not None
    assert entry.model_usage["total_tokens"] == 15


def test_tangent_survives_a_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    """A replayed log recovers the same leaf, context, and tangent entry."""
    install(monkeypatch, explainer())
    session = build_session()
    context.tangent(session, "what is X?")

    reloaded = Session.load("run-t", store.Store())

    assert reloaded.active_leaf_id == session.active_leaf_id
    assert reloaded.messages() == session.messages()
    assert reloaded.entry_log[-1].payload["question"] == "what is X?"


def test_tangent_extends_the_branch_prefix_without_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one model call reuses the branch context verbatim and offers no tools."""
    session = build_session()
    messages_before = list(session.messages())
    client = explainer()
    install(monkeypatch, client)

    context.tangent(session, "what is X?")

    (call,) = client.calls
    assert "tools" not in call
    assert call["messages"][:-1] == messages_before
    last = call["messages"][-1]
    assert last["role"] == "user"
    assert "what is X?" in str(last["content"])
    assert "side question" in str(last["content"])


def test_a_failed_tangent_persists_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """When the model call raises, the session is left byte-identical."""

    class ExplodingClient:
        """A model client whose every call raises."""

        def __init__(self) -> None:
            """Wire the chat.completions.create attribute chain."""
            self.chat = cast(Any, self)
            self.completions = self

        def create(self, **kwargs: Any) -> Any:
            """Fail the call outright, before any response exists."""
            raise RuntimeError("model unavailable")

    install(monkeypatch, ExplodingClient())
    session = build_session()
    entries_before = len(session.entry_log)

    with pytest.raises(RuntimeError, match="model unavailable"):
        context.tangent(session, "what is X?")

    assert len(session.entry_log) == entries_before
    assert len(Session.load("run-t", store.Store()).entry_log) == entries_before


def test_repeated_tangents_hang_off_the_same_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asking twice at the same position makes sibling tangents under one parent."""
    session = build_session()
    parent = session.active_leaf_id

    install(monkeypatch, explainer())
    context.tangent(session, "what is X?")
    install(monkeypatch, explainer("- Y: another"))
    context.tangent(session, "and Y?")

    tangents = [e for e in session.entry_log if e.kind == EntryKind.TANGENT]
    assert [t.parent_entry_id for t in tangents] == [parent, parent]


def test_a_tangent_leaves_the_next_turn_on_the_main_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A message appended after a tangent continues the branch, not the tangent."""
    install(monkeypatch, explainer())
    session = build_session()
    leaf_before = session.active_leaf_id

    context.tangent(session, "what is X?")
    follow_up = session.append_message(
        cast(Any, {"role": "user", "content": "carry on"})
    )

    assert follow_up.parent_entry_id == leaf_before
    assert "what is X?" not in str(session.messages())
