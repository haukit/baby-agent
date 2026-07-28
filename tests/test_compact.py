"""Compaction: context shape, the tool-call protocol invariant, truncation."""

from typing import Any, cast

import pytest
from helpers import ScriptedClient, assert_protocol_valid, make_message, make_usage

from baby_agent import config, context, llm, store, tools
from baby_agent.session import Session


def build_session(session_id: str, rounds: int, tools_per_round: int = 1) -> Session:
    """Build a [system, task] session plus N rounds of answered tool calls."""
    session = Session.begin(
        session_id,
        store.Store(),
        cast(
            Any,
            [{"role": "system", "content": "sys"}, {"role": "task", "content": "task"}],
        ),
    )

    for r in range(rounds):
        calls = [
            {
                "id": f"call_{r}_{i}",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{}"},
            }
            for i in range(tools_per_round)
        ]
        session.append_message(cast(Any, {"role": "assistant", "tool_calls": calls}))
        for i in range(tools_per_round):
            session.append_message(
                {"role": "tool", "tool_call_id": f"call_{r}_{i}", "content": "out"}
            )

    return session


def summariser() -> ScriptedClient:
    """A client whose one canned response is the compaction summary"""
    return ScriptedClient([make_message(content="SUMMARY-TEXT")])


def install(monkeypatch: pytest.MonkeyPatch, client: ScriptedClient) -> None:
    """Serve the given scripted client to every model-calling code path."""
    monkeypatch.setattr(llm, "make_client", lambda: client)


def test_compact_never_orphans_a_tool_message(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tail must not start mid-group, across many session shapes."""
    monkeypatch.setattr(llm, "make_client", summariser)
    for rounds in range(1, 12):
        for per_round in (1, 2, 3):
            session = build_session(f"run-{rounds}-{per_round}", rounds, per_round)
            context.compact(session)
            assert_protocol_valid(session.messages())


def test_compact_keeps_system_and_task_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first two messages survive compaction."""
    install(monkeypatch, summariser())
    session = build_session("run-verbatim", rounds=11)
    before = list(session.messages())

    context.compact(session)

    result = session.messages()
    assert result[0] == before[0]
    assert result[1] == before[1]
    assert len(result) < len(before)
    assert result[2]["role"] == "user"
    assert "SUMMARY-TEXT" in str(result[2]["content"])


def test_compact_is_a_noop_when_there_is_nothing_to_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A short session is left unchanged, without calling the summariser."""
    client = summariser()
    install(monkeypatch, client)
    session = build_session("run-short", rounds=1)
    before = list(session.messages())

    context.compact(session)

    assert session.messages() == before
    assert client.calls == []


def test_a_second_compaction_folds_in_the_first_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compacting again summarizes over the earlier summary, leaving one of them."""
    install(monkeypatch, summariser())
    session = build_session("run-twice", rounds=11)
    context.compact(session)

    for r in range(20, 31):  # grow a new long tail past the first compaction
        session.append_message(
            cast(
                Any,
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"late_{r}",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{}"},
                        }
                    ],
                },
            ),
        )
        session.append_message(
            cast(Any, {"role": "tool", "tool_call_id": f"late_{r}", "content": "out"}),
        )

    second = ScriptedClient([make_message(content="SECOND-SUMMARY")])
    install(monkeypatch, second)
    context.compact(session)

    result = session.messages()

    assert_protocol_valid(result)
    summaries = [m for m in result if "compacted" in str(m.get("content", ""))]
    assert len(summaries) == 1
    assert "SECOND-SUMMARY" in str(summaries[0].get("content"))

    # The first summary was part of the middle the second compaction absorbed.
    payload = str(second.calls[0]["messages"][1]["content"])
    assert "SUMMARY-TEXT" in payload


def test_compaction_usage_is_priced_with_the_summary_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compaction entry's cost uses the summary model's pricing."""
    monkeypatch.setattr(config, "SUMMARY_MODEL", "gpt-5-nano")
    install(
        monkeypatch,
        ScriptedClient(
            [make_message(content="SUMMARY-TEXT")],
            usage=make_usage(prompt=1000000, completion=0, total=1000000),
        ),
    )
    session = build_session("run-cost", rounds=11)

    context.compact(session)

    compaction = session.entries[-1]
    assert compaction.usage is not None
    # gpt-5-nano input rate: 0.05 USD / 1M tokens
    assert compaction.usage["cost_usd"] == pytest.approx(0.05)


def test_truncate_keeps_head_and_tail_and_reports_the_gap() -> None:
    """Long text is capped around a marker naming the dropped character count."""
    result = tools.truncate("a" * 100, 10)

    assert result.startswith("aaaaa")
    assert result.endswith("aaaaa")
    assert "truncated 90" in result


def test_truncate_passes_short_text_through() -> None:
    """Text within the limit is returned identically."""
    assert tools.truncate("short", 10) == "short"
