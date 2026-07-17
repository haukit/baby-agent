"""Tracing: JSONL event records, and the no-op when tracing is off."""

import json

import pytest

from baby_agent import tracing


def test_trace_is_a_noop_when_no_tracer_is_active() -> None:
    """With no tracer installed, trace() does nothing and never raises."""
    tracing.tracer = None
    tracing.trace("anything", value=1)  # must not raise


def test_tracer_writes_one_timestamped_json_line_per_event() -> None:
    """Each event is a single JSON line carrying a timestamp and event name."""
    tracer = tracing.Tracer("run-1")
    tracer.emit("llm_call", tokens=42)
    tracer.emit("run_end", outcome="finished")

    lines = tracer.path.read_text().splitlines()

    assert len(lines) == 2

    first = json.loads(lines[0])

    assert first["event"] == "llm_call" and first["tokens"] == 42 and "ts" in first
    assert json.loads(lines[1])["outcome"] == "finished"


def test_trace_emits_through_the_installed_tracer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """trace() routes events to whichever tracer is currently installed."""
    tracer = tracing.Tracer("run-2")
    monkeypatch.setattr(tracing, "tracer", tracer)

    tracing.trace("tool_call", name="read_file")

    event = json.loads(tracer.path.read_text().splitlines()[0])

    assert event["event"] == "tool_call" and event["name"] == "read_file"


def test_run_cost_reports_the_tracer_total(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_cost() reflects the active tracer's accumulated spend, else None."""
    monkeypatch.setattr(tracing, "tracer", None)
    assert tracing.run_cost() is None

    tracer = tracing.Tracer("run-3")
    tracer.total_cost_usd = 0.0025
    monkeypatch.setattr(tracing, "tracer", tracer)
    assert tracing.run_cost() == pytest.approx(0.0025)
