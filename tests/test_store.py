"""The Store contract, exercised identically against both backends."""

import concurrent.futures
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from openai.types.chat import ChatCompletionMessageParam

from baby_agent import config, store, tracing

TRANSCRIPT: list[ChatCompletionMessageParam] = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "the task"},
]


def make_store(name: str, tmp_path: Path) -> store.Store:
    """Build the named backend pointed at temp state."""
    if name == "file":
        return store.FileStore()
    return store.SqliteStore(tmp_path / "agent.db")


ENTRIES: list[dict[str, Any]] = [
    {
        "id": "e1",
        "parent_id": None,
        "type": "message",
        "data": {"role": "system", "content": "sys"},
    },
    {
        "id": "e2",
        "parent_id": "e1",
        "type": "message",
        "data": {"role": "user", "content": "the task"},
    },
]


def seed_session(s: store.Store, session_id: str, project: str) -> None:
    """Register a session by appending its seed entries through the store."""
    for entry in ENTRIES:
        s.append_entry(session_id, project, entry)


BACKENDS = ["file", "sqlite"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_entries_round_trip_in_order(backend: str, tmp_path: Path) -> None:
    """Appended entries replay unchanged, oldest first."""
    s = make_store(backend, tmp_path)
    seed_session(s, "run-1", config.PROJECT)

    assert s.load_entries("run-1") == ENTRIES


@pytest.mark.parametrize("backend", BACKENDS)
def test_load_entries_raises_for_an_unknown_session(
    backend: str, tmp_path: Path
) -> None:
    """Loading a session that was never saved is a LookupError, not a silent empty."""
    s = make_store(backend, tmp_path)

    with pytest.raises(LookupError):
        s.load_entries("nope")


@pytest.mark.parametrize("backend", BACKENDS)
def test_entries_and_meta_are_saved_independently(backend: str, tmp_path: Path) -> None:
    """Saving meta does not clobber the entry log , and vice versa."""
    s = make_store(backend, tmp_path)
    seed_session(s, "run-1", config.PROJECT)
    s.save_meta("run-1", store.SessionMeta(tokens_used=99, iterations=3))

    assert s.load_entries("run-1") == ENTRIES
    assert s.load_meta("run-1").tokens_used == 99


def test_sqlite_derives_the_task_from_the_first_user_message(tmp_path: Path) -> None:
    """The sessions listing shows the task, set once by the first user entry."""
    s = store.SqliteStore(tmp_path / "agent.db")
    seed_session(s, "run-1", "/proj")
    s.append_entry(
        "run-1",
        "/proj",
        {
            "id": "e3",
            "parent_id": "e2",
            "type": "message",
            "data": {"role": "user", "content": "a later redirect"},
        },
    )

    (run,) = s.list_sessions()
    assert run["task"] == "the task"


@pytest.mark.parametrize("backend", BACKENDS)
def test_transcript_round_trips(backend: str, tmp_path: Path) -> None:
    """A saved transcript loads back unchanged."""
    s = make_store(backend, tmp_path)
    s.save_run("run-1", config.PROJECT, TRANSCRIPT)

    assert s.load_run("run-1") == TRANSCRIPT


@pytest.mark.parametrize("backend", BACKENDS)
def test_load_run_raises_for_an_unknown_session(backend: str, tmp_path: Path) -> None:
    """Loading a session that was never saved is a LookupError, not a silent empty."""
    s = make_store(backend, tmp_path)

    with pytest.raises(LookupError):
        s.load_run("nope")


@pytest.mark.parametrize("backend", BACKENDS)
def test_meta_round_trips_and_defaults_to_zeros(backend: str, tmp_path: Path) -> None:
    """Counters persist, and an unmetered session reads back as zeros."""
    s = make_store(backend, tmp_path)
    assert s.load_meta("run-1") == store.SessionMeta()

    s.save_meta(
        "run-1", store.SessionMeta(tokens_used=120, cost_usd=0.0034, iterations=5)
    )

    assert s.load_meta("run-1") == store.SessionMeta(
        tokens_used=120, cost_usd=0.0034, iterations=5
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_transcript_and_meta_are_saved_independently(
    backend: str, tmp_path: Path
) -> None:
    """Saving meta does not clobber the transcript, and vice versa."""
    s = make_store(backend, tmp_path)
    s.save_run("run-1", config.PROJECT, TRANSCRIPT)
    s.save_meta("run-1", store.SessionMeta(tokens_used=99, iterations=3))

    assert s.load_run("run-1") == TRANSCRIPT
    assert s.load_meta("run-1").tokens_used == 99


@pytest.mark.parametrize("backend", BACKENDS)
def test_remember_saves_dedupes_and_loads_back(backend: str, tmp_path: Path) -> None:
    """A note is saved once, returned by load_memory, and not duplicated."""
    s = make_store(backend, tmp_path)

    assert "Saved to memory" in s.remember("prefers tabs", config.PROJECT, "run-1")
    assert "- prefers tabs" in s.load_memory(config.PROJECT)

    before = s.load_memory(config.PROJECT)
    assert "Already in memory" in s.remember("prefers tabs", config.PROJECT, "run-1")
    assert s.load_memory(config.PROJECT) == before


@pytest.mark.parametrize("backend", BACKENDS)
def test_remember_rejects_an_empty_note(backend: str, tmp_path: Path) -> None:
    """An empty or whitespace-only note is a ToolError, not a blank entry."""
    s = make_store(backend, tmp_path)

    with pytest.raises(store.ToolError, match="empty"):
        s.remember("   ", config.PROJECT, "run-1")


def test_sqlite_separates_memory_by_project(tmp_path: Path) -> None:
    """The central store keeps each project's notes apart via the project tag."""
    s = store.SqliteStore(tmp_path / "agent.db")
    s.remember("fact A", "/work/proj-a", "run-a")
    s.remember("fact B", "/work/proj-b", "run-b")

    assert s.load_memory("/work/proj-a") == "- fact A"
    assert s.load_memory("/work/proj-b") == "- fact B"


def test_get_store_honours_the_configured_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """config.STORE_BACKEND selects which implementation get_store builds."""
    monkeypatch.setattr(config, "STORE_BACKEND", "file")
    assert isinstance(store.get_store(), store.FileStore)

    monkeypatch.setattr(config, "STORE_BACKEND", "sqlite")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "agent.db")
    assert isinstance(store.get_store(), store.SqliteStore)


def test_save_event_splits_columns_from_payload(tmp_path: Path) -> None:
    """An event's run/project/ts/event are columns; the rest becomes JSON."""
    s = store.SqliteStore(tmp_path / "agent.db")
    s.save_event(
        "run-1",
        "/proj",
        {"ts": "t0", "event": "llm_call", "cost_usd": 0.01, "model": "m"},
    )

    row = s._conn.execute(
        "SELECT session_id, project, ts, event, data_json FROM events"
    ).fetchone()

    assert row[:4] == ("run-1", "/proj", "t0", "llm_call")
    assert json.loads(row[4]) == {"cost_usd": 0.01, "model": "m"}


def test_sqlite_sink_persists_recorder_events(tmp_path: Path) -> None:
    """A SqliteSink on the recorder lands each emitted event in the events table."""
    s = store.SqliteStore(tmp_path / "agent.db")
    recorder = tracing.Recorder([store.SqliteSink(s, "run-1", "/proj")])

    recorder.emit("tool_call", name="read_file")

    row = s._conn.execute(
        "SELECT event, data_json, ts FROM events WHERE session_id = 'run-1'"
    ).fetchone()

    assert row[0] == "tool_call"
    assert json.loads(row[1])["name"] == "read_file"
    assert row[2] is not None  # the recorder stamped a timestamp the sink stored


def test_save_event_is_safe_from_parallel_tool_threads(tmp_path: Path) -> None:
    """Concurrent writers (as parallel tool calls emit) all land, none are lost."""
    s = store.SqliteStore(tmp_path / "agent.db")
    sink = store.SqliteSink(s, "run-1", "/proj")
    barrier = threading.Barrier(4)

    def emit_many(worker: int) -> None:
        barrier.wait()  # release all writers at once to force contention
        for seq in range(25):
            sink.handle({"ts": "t", "event": "tool_call", "worker": worker, "seq": seq})

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(emit_many, range(4)))

    count = s._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    assert count == 100  # 4 workers x 25 events, nothing dropped or errored


def test_list_sessions_derives_outcome_and_orders_newest_first(tmp_path: Path) -> None:
    """Sessions come back newest-first, with outcome pulled from their run_end event."""
    s = store.SqliteStore(tmp_path / "agent.db")
    s.save_run("20260101-000001", "/proj-a", TRANSCRIPT)
    s.save_meta("20260101-000001", store.SessionMeta(cost_usd=0.02, tokens_used=100))
    s.save_event(
        "20260101-000001", "/proj-a", {"event": "run_end", "outcome": "finished"}
    )
    s.save_run("20260101-000002", "/proj-b", TRANSCRIPT)  # no run_end yet

    runs = s.list_sessions()

    assert [r["session_id"] for r in runs] == ["20260101-000002", "20260101-000001"]
    finished = next(r for r in runs if r["session_id"] == "20260101-000001")
    assert finished["outcome"] == "finished" and finished["cost_usd"] == 0.02
    unfinished = next(r for r in runs if r["session_id"] == "20260101-000002")
    assert unfinished["outcome"] is None  # no run_end event to derive from


def test_list_sessions_filters_by_project(tmp_path: Path) -> None:
    """The project filter narrows the listing to one project."""
    s = store.SqliteStore(tmp_path / "agent.db")
    s.save_run("r1", "/proj-a", TRANSCRIPT)
    s.save_run("r2", "/proj-b", TRANSCRIPT)

    assert [r["session_id"] for r in s.list_sessions(project="/proj-b")] == ["r2"]


def test_projects_lists_each_distinct_project_once(tmp_path: Path) -> None:
    """projects() returns each project a session touched, sorted, without duplicates."""
    s = store.SqliteStore(tmp_path / "agent.db")
    s.save_run("r1", "/proj-a", TRANSCRIPT)
    s.save_run("r2", "/proj-a", TRANSCRIPT)
    s.save_run("r3", "/proj-b", TRANSCRIPT)

    assert s.projects() == ["/proj-a", "/proj-b"]


def test_run_events_returns_parsed_payloads_in_order(tmp_path: Path) -> None:
    """Events come back oldest-first with their JSON payload parsed into a dict."""
    s = store.SqliteStore(tmp_path / "agent.db")
    s.save_event("r1", "/proj", {"ts": "t0", "event": "run_start", "task": "do x"})
    s.save_event("r1", "/proj", {"ts": "t1", "event": "llm_call", "cost_usd": 0.01})

    events = s.session_events("r1")

    assert [e["event"] for e in events] == ["run_start", "llm_call"]
    assert events[1]["data"]["cost_usd"] == 0.01


def test_prefix_stability_reports_a_stable_session(tmp_path: Path) -> None:
    """Growing digests that agree at shared depth are reported as a stable prefix."""
    s = store.SqliteStore(tmp_path / "agent.db")
    for shas, cached in [
        (["a", "b"], 0),
        (["a", "b", "c"], 128),
        (["a", "b", "c", "d"], 256),
    ]:
        s.save_event(
            "r1",
            "/proj",
            {"event": "llm_call", "prefix_shas": shas, "cached_tokens": cached},
        )

    report = s.prefix_stability("r1")

    assert [r["prefix_stable"] for r in report] == [None, True, True]
    assert [r["messages"] for r in report] == [2, 3, 4]
    assert report[2]["cached_tokens"] == 256


def test_prefix_stability_catches_a_mutated_transcript(tmp_path: Path) -> None:
    """A rewritten earlier message diverges the cumulative digests and is flagged."""
    s = store.SqliteStore(tmp_path / "agent.db")
    s.save_event("r1", "/proj", {"event": "llm_call", "prefix_shas": ["a", "b"]})
    # Message 0 was mutated, so every digest from that point differs.
    s.save_event("r1", "/proj", {"event": "llm_call", "prefix_shas": ["Z", "Y", "X"]})

    report = s.prefix_stability("r1")

    assert [r["prefix_stable"] for r in report] == [None, False]


def test_prefix_stability_is_unknown_for_untraced_calls(tmp_path: Path) -> None:
    """Calls recorded before prefix_shas existed report None rather than failing."""
    s = store.SqliteStore(tmp_path / "agent.db")
    s.save_event("r1", "/proj", {"event": "llm_call", "prompt_tokens": 100})
    s.save_event("r1", "/proj", {"event": "llm_call", "prompt_tokens": 200})

    assert [r["prefix_stable"] for r in s.prefix_stability("r1")] == [None, None]
