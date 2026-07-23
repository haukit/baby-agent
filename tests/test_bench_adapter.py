"""Test Harbor's post-run usage readback from baby-agent's SQLite event database.

A real baby-agent run records one row per traced event, including individual LLM
calls. These tests create small fake run databases and verify that `read_usage()`
extracts only the LLM-call events and aggregates their usage into the totals that
Harbor records for a trial.
"""

import json
import sqlite3
from pathlib import Path

from bench.harbor_agent import read_usage


def write_run_database(path: Path, calls: list[dict[str, object]]) -> None:
    """Create a minimal SQLite database with the same event shape as a real run."""
    connection = sqlite3.connect(path)

    # `read_usage()` expects baby-agent's events table, so reproduce the relevant
    # schema here rather than needing to run the actual agent in every unit test.
    connection.execute(
        "CREATE TABLE events (id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "session_id TEXT, project TEXT, ts TEXT, event TEXT, data_json TEXT)"
    )

    for call in calls:
        # Tests can specify another event type such as `tool_call` or `run_start`.
        # Otherwise treat the row as an LLM call, which is what most tests need.
        event = call.pop("event", "llm_call")

        # A real trace stores the event-specific fields, including token counts
        # and cost, as JSON in the `data_json` column.
        connection.execute(
            "INSERT INTO events (event, data_json) VALUES (?, ?)",
            (event, json.dumps(call)),
        )

    # Persist the inserted rows before closing the fake run database.
    connection.commit()
    connection.close()


def test_a_missing_database_reports_no_usage(tmp_path: Path) -> None:
    """Return None when no run database exists, rather than inventing zero usage."""
    assert read_usage(tmp_path / "absent.db") is None


def test_usage_totals_every_call(tmp_path: Path) -> None:
    """Sum usage from every LLM call into the per-trial totals Harbor expects."""
    database = tmp_path / "run.db"

    # Simulate a run that made two LLM calls with different token usage and cost.
    write_run_database(
        database,
        [
            {
                "prompt_tokens": 1000,
                "cached_tokens": 0,
                "completion_tokens": 50,
                "cost_usd": 0.001,
            },
            {
                "prompt_tokens": 2000,
                "cached_tokens": 1024,
                "completion_tokens": 80,
                "cost_usd": 0.002,
            },
        ],
    )

    usage = read_usage(database)

    # Harbor records aggregate usage for the whole trial, not one record per call.
    assert usage is not None
    assert usage["prompt_tokens"] == 3000
    assert usage["cached_tokens"] == 1024
    assert usage["completion_tokens"] == 130
    assert round(usage["cost_usd"], 6) == 0.003
    assert usage["n_llm_calls"] == 2


def test_only_llm_calls_are_counted(tmp_path: Path) -> None:
    """Ignore non-LLM trace events when calculating usage."""
    database = tmp_path / "run.db"

    # A normal run also records lifecycle and tool events. They should remain in
    # the trace but must not be mistaken for model calls when calculating usage.
    write_run_database(
        database,
        [
            {"event": "run_start", "task": "something"},
            {"event": "tool_call", "name": "run_shell"},
            {
                "event": "llm_call",
                "prompt_tokens": 500,
                "cached_tokens": 0,
                "completion_tokens": 10,
                "cost_usd": 0.0005,
            },
        ],
    )

    usage = read_usage(database)

    assert usage is not None
    assert usage["n_llm_calls"] == 1
    assert usage["prompt_tokens"] == 500


def test_a_run_with_no_calls_totals_zero(tmp_path: Path) -> None:
    """Report zero usage when a real run exists but made no LLM calls."""
    database = tmp_path / "run.db"

    # The database proves that a run started, but there are no `llm_call` rows.
    write_run_database(database, [{"event": "run_start", "task": "something"}])

    usage = read_usage(database)

    # This differs from a missing database: the run exists and genuinely used
    # zero LLM calls, so `read_usage()` should return counters rather than None.
    assert usage is not None
    assert usage["n_llm_calls"] == 0
    assert usage["cost_usd"] == 0


def test_missing_counters_are_treated_as_zero(tmp_path: Path) -> None:
    """Treat absent or null usage fields as zero when aggregating LLM calls."""
    database = tmp_path / "run.db"

    # Older traces may predate some counters, while APIs can occasionally return
    # null usage fields. Neither case should prevent the remaining usage from
    # being summed.
    write_run_database(
        database,
        [{"prompt_tokens": 100}, {"prompt_tokens": None, "cost_usd": 0.5}],
    )

    usage = read_usage(database)

    assert usage is not None
    assert usage["prompt_tokens"] == 100
    assert usage["cached_tokens"] == 0
    assert usage["cost_usd"] == 0.5
