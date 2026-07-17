"""Compaction: transcript shape, the tool-call protocol invariant, truncation."""

from typing import Any

from helpers import ScriptedClient, assert_protocol_valid, make_message

from baby_agent import context, tools


def build_transcript(rounds: int, tools_per_round: int = 1) -> list[dict[str, Any]]:
    """Build a [system, task] transcript plus N rounds of answered tool calls."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]

    for r in range(rounds):
        calls = [
            {
                "id": f"call_{r}_{i}",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{}"},
            }
            for i in range(tools_per_round)
        ]
        messages.append({"role": "assistant", "tool_calls": calls})
        for i in range(tools_per_round):
            messages.append(
                {"role": "tool", "tool_call_id": f"call_{r}_{i}", "content": "out"}
            )

    return messages


def summariser() -> ScriptedClient:
    """A client whose one canned response is the compaction summary"""
    return ScriptedClient([make_message(content="SUMMARY-TEXT")])


def test_compact_never_orphans_a_tool_message() -> None:
    """The tail must not start mid-group, across many transcript shapes."""
    for rounds in range(1, 12):
        for per_round in (1, 2, 3):
            original = build_transcript(rounds, per_round)
            result = context.compact(summariser(), original)  # type: ignore[arg-type]
            assert_protocol_valid(result)


def test_compact_keeps_system_and_task_verbatim() -> None:
    """messages[0:2] survive compaction; the middle becomes a summary message."""
    original = build_transcript(rounds=11)
    result = context.compact(summariser(), original)  # type: ignore[arg-type]

    assert result[0] == original[0]
    assert result[1] == original[1]
    assert len(result) < len(original)
    assert result[2]["role"] == "user"
    assert "SUMMARY-TEXT" in str(result[2]["content"])


def test_compact_is_a_noop_when_there_is_nothing_to_drop() -> None:
    """A short transcript is returned unchanged, without calling the summariser."""
    client = summariser()
    short = build_transcript(rounds=1)

    assert context.compact(client, short) == short  # type: ignore[arg-type]
    assert client.calls == []


def test_truncate_keeps_head_and_tail_and_reports_the_gap() -> None:
    """Long text is capped around a marker naming the dropped character count."""
    result = tools.truncate("a" * 100, 10)

    assert result.startswith("aaaaa")
    assert result.endswith("aaaaa")
    assert "truncated 90" in result


def test_truncate_passes_short_text_through() -> None:
    """Text within the limit is returned identically."""
    assert tools.truncate("short", 10) == "short"
