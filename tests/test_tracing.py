"""Tracing: the observer model and its sinks."""

import json
from pathlib import Path

import pytest

from baby_agent import tracing


def test_jsonl_sink_writes_one_json_line_per_event(tmp_path: Path) -> None:
    """Each record the sink handles becomes a single JSON line in the trace file."""
    sink = tracing.JsonlSink(tmp_path / "run.trace.jsonl")
    sink.handle({"ts": "t0", "event": "llm_call", "tokens": 42})
    sink.handle({"ts": "t1", "event": "run_end", "outcome": "finished"})

    lines = sink.path.read_text().splitlines()

    assert len(lines) == 2
    assert json.loads(lines[0]) == {"ts": "t0", "event": "llm_call", "tokens": 42}
    assert json.loads(lines[1])["outcome"] == "finished"


def test_cost_aggregator_sums_only_llm_call_spend() -> None:
    """The aggregator adds up llm_call costs and ignores every other event."""
    cost = tracing.CostAggregator()
    cost.handle({"event": "llm_call", "cost_usd": 0.002})
    cost.handle({"event": "tool_call", "cost_usd": 999})  # not an llm_call: ignored
    cost.handle({"event": "llm_call", "cost_usd": 0.0005})

    assert cost.total_cost_usd == pytest.approx(0.0025)


def test_recorder_timestamps_each_event_and_fans_out_to_every_sink() -> None:
    """A recorder stamps the event with a time and hands it to all of its sinks."""
    seen: list[dict[str, object]] = []
    recorder = tracing.Recorder([_CaptureSink(seen)])

    recorder.emit("tool_call", name="read_file")

    assert len(seen) == 1
    assert seen[0]["event"] == "tool_call" and seen[0]["name"] == "read_file"
    assert "ts" in seen[0]  # the recorder, not the caller, stamps the time


def test_emit_is_a_noop_when_no_recorder_is_installed() -> None:
    """With no recorder installed, emit() does nothing and never raises."""
    tracing.recorder = None
    tracing.emit("anything", value=1)  # must not raise


def test_emit_routes_through_the_installed_recorder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """emit() forwards events to whichever recorder is currently installed."""
    seen: list[dict[str, object]] = []
    monkeypatch.setattr(tracing, "recorder", tracing.Recorder([_CaptureSink(seen)]))

    tracing.emit("llm_call", cost_usd=0.01)

    assert seen[0]["event"] == "llm_call"


def test_session_cost_reports_the_recorders_running_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """session_cost() reflects the recorder's aggregated spend, and None when off."""
    monkeypatch.setattr(tracing, "recorder", None)
    assert tracing.session_cost() is None

    recorder = tracing.Recorder([])
    recorder.emit("llm_call", cost_usd=0.0025)
    monkeypatch.setattr(tracing, "recorder", recorder)

    assert tracing.session_cost() == pytest.approx(0.0025)


class _CaptureSink:
    """A test sink that records every event it is handed, in order."""

    def __init__(self, seen: list[dict[str, object]]) -> None:
        """Capture into the caller's list so assertions can read it back."""
        self.seen = seen

    def handle(self, record: dict[str, object]) -> None:
        """Remember one event."""
        self.seen.append(record)
