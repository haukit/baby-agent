"""Tracing: the observer model and its sinks."""

import json
from pathlib import Path

import pytest

from baby_agent import tracing


def test_jsonl_sink_writes_one_json_line_per_event(tmp_path: Path) -> None:
    """Each record written to the sink becomes one JSON line in the trace file."""
    sink = tracing.JsonlSink(tmp_path / "run.trace.jsonl")
    sink.write({"ts": "t0", "event": "llm_call", "tokens": 42})
    sink.write({"ts": "t1", "event": "run_end", "outcome": "finished"})

    lines = sink.path.read_text().splitlines()

    assert len(lines) == 2
    assert json.loads(lines[0]) == {"ts": "t0", "event": "llm_call", "tokens": 42}
    assert json.loads(lines[1])["outcome"] == "finished"


def test_recorder_timestamps_each_event_and_fans_out_to_every_sink() -> None:
    """A recorder stamps the event with a time and hands it to all of its sinks."""
    seen: list[dict[str, object]] = []
    recorder = tracing.Recorder([_CaptureSink(seen)])

    recorder.emit("tool_call", name="read_file")

    assert len(seen) == 1
    assert seen[0]["event"] == "tool_call" and seen[0]["name"] == "read_file"
    assert "ts" in seen[0]  # the recorder, not the caller, stamps the time


def test_emit_is_a_noop_when_no_recorder_is_active() -> None:
    """With no active recorder, emit() does nothing and never raises."""
    tracing.active_recorder = None
    tracing.emit("anything", value=1)  # must not raise


def test_emit_routes_through_the_active_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """emit() forwards events to the currently active recorder."""
    seen: list[dict[str, object]] = []
    monkeypatch.setattr(
        tracing, "active_recorder", tracing.Recorder([_CaptureSink(seen)])
    )

    tracing.emit("llm_call", cost_usd=0.01)

    assert seen[0]["event"] == "llm_call"


class _CaptureSink:
    """A test sink that records every event it is handed, in order."""

    def __init__(self, seen: list[dict[str, object]]) -> None:
        """Capture into the caller's list so assertions can read it back."""
        self.seen = seen

    def write(self, record: dict[str, object]) -> None:
        """Remember one event."""
        self.seen.append(record)
