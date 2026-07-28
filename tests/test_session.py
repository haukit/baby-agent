from typing import Any, cast

import pytest

from baby_agent import store
from baby_agent.session import (
    Entry,
    EntryKind,
    Session,
    branch_of,
    build_context,
    leaf_of,
    snap,
)
from tests.helpers import assert_protocol_valid

SEEDS: list[Any] = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "task"},
]


def fresh_session(session_id: str = "run-h") -> Session:
    """A new session over the file store, seeded with [system, task]"""
    return Session.begin(session_id, store.Store(), cast(Any, list(SEEDS)))


def append_tool_round(session: Session, call_id: str, result: str = "out") -> None:
    """Append one answered tool-call unit (assistant plus its tool reply)."""
    session.append_message(
        cast(
            Any,
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
        )
    )
    session.append_message(
        cast(Any, {"role": "tool", "tool_call_id": call_id, "content": result})
    )


def test_entry_records_use_self_describing_fields() -> None:
    """Entry serialization names identifiers, payload, kind, and model usage."""
    entry = Entry(
        entry_id="e1",
        parent_entry_id=None,
        kind=EntryKind.MESSAGE,
        payload={"role": "assistant", "content": "done"},
        model_usage={"total_tokens": 10},
    )

    record = entry.to_record()

    assert record == {
        "entry_id": "e1",
        "parent_entry_id": None,
        "kind": "message",
        "payload": {"role": "assistant", "content": "done"},
        "model_usage": {"total_tokens": 10},
    }
    assert Entry.from_record(record) == entry


def test_entry_records_reject_unknown_kinds() -> None:
    """Deserialization validates the persisted kind against EntryKind."""
    record = {
        "entry_id": "e1",
        "parent_entry_id": None,
        "kind": "unknown",
        "payload": {},
    }

    with pytest.raises(ValueError, match="unknown"):
        Entry.from_record(record)


def test_begin_seeds_system_and_task() -> None:
    """A fresh session builds exactly its seed messages."""
    session = fresh_session()

    assert session.messages() == SEEDS
    assert len(session.entries) == 2


def test_appends_reload_identically() -> None:
    """A replayed log recovers the same leaf and the same context."""
    session = fresh_session()
    append_tool_round(session, "c1")
    session.append_message(cast(Any, {"role": "assistant", "content": "done"}))

    reloaded = Session.load("run-h", store.Store())

    assert reloaded.messages() == session.messages()
    assert reloaded.leaf_id == session.leaf_id


def test_load_raises_for_an_unknown_session() -> None:
    """Loading a session that was never saved is a LookupError."""
    with pytest.raises(LookupError):
        Session.load("nope", store.Store())


def test_move_to_rewinds_the_context() -> None:
    """Moving the leaf to an earlier entry drops later messages from view."""
    session = fresh_session()
    append_tool_round(session, "c1")
    keep_until = session.leaf_id
    assert keep_until is not None

    append_tool_round(session, "c2")
    session.move_to(keep_until)

    assert len(session.messages()) == 4  # sys, task, assistant(c1), tool(c1)
    assert_protocol_valid(session.messages())


def test_appending_after_a_move_grows_a_new_branch() -> None:
    """A fork leaves the old branch in the log and grows a sibling beside it."""
    session = fresh_session()
    append_tool_round(session, "c1")
    fork_point = session.leaf_id
    assert fork_point is not None

    append_tool_round(session, "c2")
    entries_before = len(session.entries)

    session.move_to(fork_point)
    session.append_message(cast(Any, {"role": "user", "content": "try B instead"}))

    # The old branch's entries survive; the new message should be a sibling, not a rewrite.
    assert len(session.entries) == entries_before + 2  # the leaf move and the message

    assert session.messages()[-1].get("content") == "try B instead"
    assert all("c2" not in str(m) for m in session.messages())


def test_a_fork_survives_a_reload() -> None:
    """The persisted leaf move should be the same on replay."""
    session = fresh_session()
    append_tool_round(session, "c1")
    fork_point = session.leaf_id
    assert fork_point is not None

    append_tool_round(session, "c2")
    session.move_to(fork_point)
    session.append_message(cast(Any, {"role": "user", "content": "branch B"}))

    reloaded = Session.load("run-h", store.Store())

    assert reloaded.messages() == session.messages()
    assert all("c2" not in str(m) for m in reloaded.messages())


def test_move_to_snaps_out_of_a_tool_call_unit() -> None:
    """Targeting a tool reply whose siblings lie off-branch lands before the unit."""
    session = fresh_session()
    session.append_message(
        cast(
            Any,
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                    for i in (1, 2)
                ],
            },
        )
    )
    first_reply = session.append_message(
        cast(Any, {"role": "tool", "tool_call_id": "c1", "content": "out"})
    )
    session.append_message(
        cast(Any, {"role": "tool", "tool_call_id": "c2", "content": "out"})
    )

    landed = session.move_to(first_reply.entry_id)

    # The branch to tool(c1) would leave c2 unanswered, so the whole unit is trimmed.
    assert landed == session.entries[1].entry_id  # back at the task
    assert_protocol_valid(session.messages())


def test_move_to_refuses_the_system_entry_and_unknown_ids() -> None:
    """The leaf can never rise above the task, and unknown targets are errors."""
    session = fresh_session()
    append_tool_round(session, "c1")

    with pytest.raises(ValueError):
        session.move_to(session.entries[0].entry_id)  # the system prompt

    with pytest.raises(LookupError):
        session.move_to("no-such-entry")


def test_a_dangling_unit_is_trimmed_on_load() -> None:
    """A crash mid-batch leaves entries behind, but the context stays valid."""
    session = fresh_session()
    append_tool_round(session, "c1")

    # Simulate a crash after the assistant message but before its tool replies.
    session.append_message(
        cast(
            Any,
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "c9",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            },
        )
    )

    reloaded = Session.load("run-h", store.Store())

    assert_protocol_valid(reloaded.messages())
    assert all("c9" not in str(m) for m in reloaded.messages())
    assert len(reloaded.entries) == len(session.entries)  # nothing was deleted


def test_compaction_collapses_the_middle_and_keeps_the_tail() -> None:
    """A compaction entry projects as [system, task, summary, kept tail]."""
    session = fresh_session()
    for i in range(4):
        append_tool_round(session, f"c{i}")

    kept = session.entries[-2]  # the last round's assistant message

    session.append_compaction("SUMMARY", first_retained_entry_id=kept.entry_id)

    assert session.messages()[0] == SEEDS[0]
    assert session.messages()[1] == SEEDS[1]
    assert "SUMMARY" in str(session.messages()[2].get("content"))
    assert session.messages()[3:] == [e.payload for e in (kept, session.entries[-2])]
    assert_protocol_valid(session.messages())


def test_the_leaf_can_move_back_past_a_compaction() -> None:
    """Forking before a compaction restores the original uncompacted view."""
    session = fresh_session()
    for i in range(3):
        append_tool_round(session, f"c{i}")

    before_compaction = session.leaf_id
    assert before_compaction is not None

    session.append_compaction(
        "SUMMARY", first_retained_entry_id=session.entries[2].entry_id
    )
    assert any("SUMMARY" in str(m.get("content", "")) for m in session.messages())

    session.move_to(before_compaction)

    assert not any("SUMMARY" in str(m.get("content", "")) for m in session.messages())

    assert len(session.messages()) == 2 + 3 * 2  # every round is visible again


def test_helpers_recover_leaf_and_branch_from_a_raw_log() -> None:
    """leaf_of and branch_of reconstruct the active line from replayed entries."""
    session = fresh_session()
    append_tool_round(session, "c1")
    fork_point = session.leaf_id
    assert fork_point is not None

    append_tool_round(session, "c2")
    session.move_to(fork_point)

    entries = session.entries
    assert leaf_of(entries) == fork_point

    branch = snap(branch_of(entries, leaf_of(entries)))
    assert (
        [e.entry_id for e in branch]
        == [e.entry_id for e, _ in build_context(branch)]
        == [e.entry_id for e, _ in session.context()]
    )


def _usage(total: int = 10, cost: float = 0.001) -> dict[str, Any]:
    """A minimal usage record for an entry."""
    return {
        "prompt_tokens": total - 5,
        "completion_tokens": 5,
        "total_tokens": total,
        "cost_usd": cost,
    }


def test_usage_rides_the_entry_and_stays_out_of_the_context() -> None:
    """Usage round-trips through the store without touching the message data."""
    session = fresh_session()
    session.append_message(
        cast(Any, {"role": "assistant", "content": "hi"}), model_usage=_usage()
    )

    reloaded = Session.load("run-h", store.Store())

    assert reloaded.entries[-1].model_usage == _usage()
    assert all("model_usage" not in m for m in reloaded.messages())


def test_stats_fold_every_branch_and_compaction() -> None:
    """Lifetime totals include abandoned branches and compaction summaries."""
    session = fresh_session()
    session.append_message(
        cast(Any, {"role": "assistant", "content": "branch A"}),
        model_usage=_usage(total=10),
    )
    session.move_to(session.entries[-1].entry_id)  # abandon branch A at the task
    session.append_message(
        cast(Any, {"role": "assistant", "content": "branch B"}),
        model_usage=_usage(total=20),
    )
    session.append_compaction(
        "SUMMARY",
        first_retained_entry_id=None,
        model_usage=_usage(total=30),
    )

    stats = session.stats()

    assert stats.tokens_used == 60  # both branches and the compaction count
    assert stats.iterations == 2  # model replies only, not the compaction
    assert stats.cost_usd == pytest.approx(0.003)


def test_append_tangent_leaves_the_leaf_and_context_untouched() -> None:
    """A tangent entry rides beside the branch without becoming part of it."""
    session = fresh_session()
    append_tool_round(session, "c1")
    leaf_before = session.leaf_id
    messages_before = session.messages()

    entry = session.append_tangent("what is X?", "- X: a thing", model_usage=_usage())

    assert entry.parent_entry_id == leaf_before
    assert session.leaf_id == leaf_before
    assert session.messages() == messages_before

    reloaded = Session.load("run-h", store.Store())
    assert reloaded.leaf_id == leaf_before
    assert reloaded.messages() == messages_before
    assert reloaded.entries[-1].payload == {
        "question": "what is X?",
        "answer": "- X: a thing",
    }
    assert_protocol_valid(reloaded.messages())


def test_leaf_recovery_skips_trailing_tangents_after_a_move() -> None:
    """leaf_of ignores tangent entries even when they follow a leaf move."""
    session = fresh_session()
    append_tool_round(session, "c1")
    fork_point = session.leaf_id
    assert fork_point is not None

    append_tool_round(session, "c2")
    session.move_to(fork_point)
    session.append_tangent("what is X?", "- X: a thing")

    assert leaf_of(session.entries) == fork_point
    assert Session.load("run-h", store.Store()).leaf_id == fork_point


def test_move_to_refuses_a_tangent_entry() -> None:
    """A tangent is an annotation, not a position the leaf can occupy."""
    session = fresh_session()
    append_tool_round(session, "c1")
    entry = session.append_tangent("what is X?", "- X: a thing")

    with pytest.raises(ValueError, match="tangent"):
        session.move_to(entry.entry_id)


def test_stats_count_tangent_cost_but_not_iterations() -> None:
    """Tangent usage adds tokens and cost, like a compaction, not an iteration."""
    session = fresh_session()
    session.append_message(
        cast(Any, {"role": "assistant", "content": "done"}),
        model_usage=_usage(total=10),
    )
    session.append_tangent("what is X?", "- X: a thing", model_usage=_usage(total=20))

    stats = session.stats()

    assert stats.tokens_used == 30
    assert stats.iterations == 1


def test_forking_to_an_instruction_replaces_it() -> None:
    """Targeting a user message lands on its parent, so a new message is a sibling."""
    session = fresh_session()
    append_tool_round(session, "c1")
    follow_up = session.append_message(
        cast(Any, {"role": "user", "content": "follow_up A"})
    )
    append_tool_round(session, "c2")

    landed = session.move_to(follow_up.entry_id)

    assert landed == follow_up.parent_entry_id  # just before the instruction
    session.append_message(cast(Any, {"role": "user", "content": "follow_up B"}))
    contents = [str(m.get("content", "")) for m in session.messages()]
    assert "follow_up B" in contents
    assert "follow_up A" not in contents  # replaced, not stacked under


def test_forking_at_the_task_is_refused() -> None:
    """Replacing the task would climb above it; that needs a new session instead."""
    session = fresh_session()
    append_tool_round(session, "c1")

    with pytest.raises(ValueError, match="above the task"):
        session.move_to(session.entries[1].entry_id)
