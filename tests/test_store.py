"""The Store over the central data directory: entry logs, meta, memory, reads."""

import json
from pathlib import Path
from typing import Any

import pytest

from baby_agent import config, store

ENTRIES: list[dict[str, Any]] = [
    {
        "entry_id": "e1",
        "parent_entry_id": None,
        "kind": "message",
        "payload": {"role": "system", "content": "sys"},
    },
    {
        "entry_id": "e2",
        "parent_entry_id": "e1",
        "kind": "message",
        "payload": {"role": "user", "content": "the task"},
    },
]


def seed_session(s: store.Store, session_id: str) -> None:
    """Register a session by appending its seed entries through the store."""
    for entry in ENTRIES:
        s.append_entry_record(session_id, entry)


def write_trace(s: store.Store, session_id: str, events: list[dict[str, Any]]) -> None:
    """Write a trace file the way JsonlSink would, one event per line."""
    path = s.session_trace_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events))


def test_entries_round_trip_in_order() -> None:
    """Appended entries replay unchanged, oldest first."""
    s = store.Store()
    seed_session(s, "run-1")

    assert s.load_entry_records("run-1") == ENTRIES


def test_load_entry_records_raises_for_an_unknown_session() -> None:
    """Loading a session that was never saved is a LookupError, not a silent empty."""
    with pytest.raises(LookupError):
        store.Store().load_entry_records("nope")


def test_sessions_live_under_the_project_slug() -> None:
    """Files land under the current project's slug in the central directory."""
    s = store.Store()
    seed_session(s, "run-1")

    slug_dir = config.DATA_DIR / "sessions" / store.slugify_project(config.PROJECT)
    assert (slug_dir / "run-1.entries.jsonl").is_file()
    assert not list(Path.cwd().glob(".agent-sessions"))  # nothing beside the project


def test_sessions_of_different_projects_stay_apart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two projects with the same session id never collide or leak."""
    s = store.Store()
    monkeypatch.setattr(config, "PROJECT", "/work/proj-a")
    s.append_entry_record("run-1", ENTRIES[0])
    monkeypatch.setattr(config, "PROJECT", "/work/proj-b")

    with pytest.raises(LookupError):  # proj-b has no run-1 of its own
        s.load_entry_records("run-1")


def test_memory_round_trips_and_dedupes() -> None:
    """A note is saved once per project, returned by load_memory, not duplicated."""
    s = store.Store()

    assert "Saved to memory" in s.remember("prefers tabs")
    assert "- prefers tabs" in s.load_memory()

    before = s.load_memory()
    assert "Already in memory" in s.remember("prefers tabs")
    assert s.load_memory() == before


def test_remember_strips_surrounding_whitespace() -> None:
    """Memory stores the normalized note rather than its surrounding whitespace."""
    s = store.Store()

    s.remember("   tabs over spaces   ")

    assert s.load_memory() == "- tabs over spaces"


def test_memory_is_separated_by_project(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each project's notes live in their own file under memory/."""
    s = store.Store()
    monkeypatch.setattr(config, "PROJECT", "/work/proj-a")
    s.remember("fact A")
    monkeypatch.setattr(config, "PROJECT", "/work/proj-b")
    s.remember("fact B")

    assert s.load_memory() == "- fact B"

    monkeypatch.setattr(config, "PROJECT", "/work/proj-a")
    assert s.load_memory() == "- fact A"


def test_remember_rejects_an_empty_note() -> None:
    """An empty or whitespace-only note is a ToolError, not a blank entry."""
    with pytest.raises(store.ToolError, match="empty"):
        store.Store().remember("   ")


def test_list_project_slugs_returns_each_slug_once() -> None:
    """Project slugs with sessions are returned once, in sorted order."""
    s = store.Store()
    seed_session(s, "run-1")

    assert s.list_project_slugs() == [store.slugify_project(config.PROJECT)]


def test_list_session_summaries_folds_task_meta_and_outcome() -> None:
    """The listing derives task, counters, creation time, and outcome from files."""
    s = store.Store()
    seed_session(s, "20260101-000001")
    s.append_entry_record(
        "20260101-000001",
        {
            "entry_id": "e3",
            "parent_entry_id": "e2",
            "kind": "message",
            "payload": {"role": "assistant", "content": "hi"},
            "model_usage": {"total_tokens": 100, "cost_usd": 0.02},
        },
    )
    write_trace(
        s, "20260101-000001", [{"ts": "t0", "event": "run_end", "outcome": "finished"}]
    )
    seed_session(s, "20260101-000002")  # no run_end yet

    sessions = s.list_session_summaries()

    assert [x["session_id"] for x in sessions] == ["20260101-000002", "20260101-000001"]
    finished = sessions[1]
    assert finished["task"] == "the task"
    assert finished["outcome"] == "finished" and finished["cost_usd"] == 0.02
    assert finished["tokens_used"] == 100 and finished["iterations"] == 1
    assert finished["created_at"] == "2026-01-01T00:00:01"
    assert sessions[0]["outcome"] is None  # no run_end event to derive from


def test_list_session_summaries_filters_by_project_and_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The slug and date filters narrow the listing."""
    s = store.Store()
    monkeypatch.setattr(config, "PROJECT", "/work/proj-a")
    seed_session(s, "20260101-000001")
    monkeypatch.setattr(config, "PROJECT", "/work/proj-b")
    seed_session(s, "20260102-000001")

    only_b = s.list_session_summaries(
        project_slug=store.slugify_project("/work/proj-b")
    )
    assert [x["session_id"] for x in only_b] == ["20260102-000001"]

    jan_first = s.list_session_summaries(since="2026-01-01", until="2026-01-01")
    assert [x["session_id"] for x in jan_first] == ["20260101-000001"]


def test_load_trace_events_parses_the_trace() -> None:
    """Events come back oldest-first with their payload split out."""
    s = store.Store()
    write_trace(
        s,
        "run-1",
        [
            {"ts": "t0", "event": "run_start", "task": "do x"},
            {"ts": "t1", "event": "llm_call", "cost_usd": 0.01},
        ],
    )

    events = s.load_trace_events(store.slugify_project(config.PROJECT), "run-1")

    assert [e["event"] for e in events] == ["run_start", "llm_call"]
    assert events[1]["data"]["cost_usd"] == 0.01


def test_prefix_stability_reports_a_stable_session() -> None:
    """Growing digests that agree at shared depth are reported as a stable prefix."""
    events = [
        {"ts": "t", "event": "llm_call", "data": {"prefix_shas": s, "cached_tokens": c}}
        for s, c in [
            (["a", "b"], 0),
            (["a", "b", "c"], 128),
            (["a", "b", "c", "d"], 256),
        ]
    ]

    report = store.prefix_stability(events)

    assert [r["prefix_stable"] for r in report] == [None, True, True]
    assert [r["messages"] for r in report] == [2, 3, 4]
    assert report[2]["cached_tokens"] == 256


def test_prefix_stability_catches_a_mutated_context() -> None:
    """A rewritten earlier message diverges the cumulative digests and is flagged."""
    events = [
        {"ts": "t", "event": "llm_call", "data": {"prefix_shas": ["a", "b"]}},
        # Message 0 was mutated, so every digest from that point differs.
        {"ts": "t", "event": "llm_call", "data": {"prefix_shas": ["Z", "Y", "X"]}},
    ]

    assert [r["prefix_stable"] for r in store.prefix_stability(events)] == [None, False]


def test_prefix_stability_is_unknown_for_untraced_calls() -> None:
    """Calls recorded before prefix_shas existed report None rather than failing."""
    events = [
        {"ts": "t", "event": "llm_call", "data": {"prompt_tokens": 100}},
        {"ts": "t", "event": "llm_call", "data": {"prompt_tokens": 200}},
    ]

    assert [r["prefix_stable"] for r in store.prefix_stability(events)] == [None, None]
