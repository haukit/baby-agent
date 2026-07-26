"""Tangents: side questions answered beside the branch, leaving its context untouched."""

from typing import Any, cast

import pytest
from helpers import ScriptedClient, make_message, make_usage

from baby_agent import context, store
from baby_agent.session import TANGENT, Session


def build_session(session_id: str = "run-t") -> Session:
    """A [system, task] session with one assistant reply to ask tangents about."""
    session = Session.begin(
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


def test_tangent_answers_without_entering_the_context() -> None:
    """The Q&A is persisted beside the branch; the context stays byte-identical."""
    session = build_session()
    leaf_before = session.leaf_id
    messages_before = list(session.messages())

    answer = context.tangent(cast(Any, explainer()), session, "what is X?")

    assert answer == "- X: a thing"
    assert session.leaf_id == leaf_before
    assert session.messages() == messages_before

    entry = session.entries[-1]
    assert entry.type == TANGENT
    assert entry.parent_id == leaf_before
    assert entry.data == {"question": "what is X?", "answer": "- X: a thing"}
    assert entry.usage is not None and entry.usage["total_tokens"] == 15


def test_tangent_survives_a_reload() -> None:
    """A replayed log recovers the same leaf, context, and tangent entry."""
    session = build_session()
    context.tangent(cast(Any, explainer()), session, "what is X?")

    reloaded = Session.load("run-t", store.Store())

    assert reloaded.leaf_id == session.leaf_id
    assert reloaded.messages() == session.messages()
    assert reloaded.entries[-1].data["question"] == "what is X?"


def test_tangent_extends_the_branch_prefix_without_tools() -> None:
    """The one model call reuses the branch context verbatim and offers no tools."""
    session = build_session()
    messages_before = list(session.messages())
    client = explainer()

    context.tangent(cast(Any, client), session, "what is X?")

    (call,) = client.calls
    assert "tools" not in call
    assert call["messages"][:-1] == messages_before
    last = call["messages"][-1]
    assert last["role"] == "user"
    assert "what is X?" in str(last["content"])
    assert "side question" in str(last["content"])


def test_a_failed_tangent_persists_nothing() -> None:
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

    session = build_session()
    entries_before = len(session.entries)

    with pytest.raises(RuntimeError, match="model unavailable"):
        context.tangent(cast(Any, ExplodingClient()), session, "what is X?")

    assert len(session.entries) == entries_before
    assert len(Session.load("run-t", store.Store()).entries) == entries_before


def test_repeated_tangents_hang_off_the_same_entry() -> None:
    """Asking twice at the same position makes sibling tangents under one parent."""
    session = build_session()
    parent = session.leaf_id

    context.tangent(cast(Any, explainer()), session, "what is X?")
    context.tangent(cast(Any, explainer("- Y: another")), session, "and Y?")

    tangents = [e for e in session.entries if e.type == TANGENT]
    assert [t.parent_id for t in tangents] == [parent, parent]


def test_a_tangent_leaves_the_next_turn_on_the_main_line() -> None:
    """A message appended after a tangent continues the branch, not the tangent."""
    session = build_session()
    leaf_before = session.leaf_id

    context.tangent(cast(Any, explainer()), session, "what is X?")
    follow_up = session.append_message(
        cast(Any, {"role": "user", "content": "carry on"})
    )

    assert follow_up.parent_id == leaf_before
    assert "what is X?" not in str(session.messages())
