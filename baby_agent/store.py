"""Durable state for run transcripts, metadata, and memory."""

import json
import sqlite3
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from openai.types.chat import ChatCompletionMessageParam

from baby_agent import config
from baby_agent.errors import ToolError


@dataclass
class RunMeta:
    """Lifetime counters for a run, carried across resumes alongside its transcript."""

    tokens_used: int = 0
    cost_usd: float = 0.0
    iterations: int = 0


class Store(Protocol):
    """Persistence for a run's transcript, its lifetime counters, and memory."""

    def save_run(
        self, run_id: str, project: str, messages: list[ChatCompletionMessageParam]
    ) -> None: ...

    def load_run(self, run_id: str) -> list[ChatCompletionMessageParam]: ...

    def save_meta(self, run_id: str, meta: RunMeta) -> None: ...

    def load_meta(self, run_id: str) -> RunMeta: ...

    def load_memory(self, project: str) -> str: ...

    def remember(self, note: str, project: str, run_id: str) -> str: ...


def _task_of(messages: list[ChatCompletionMessageParam]) -> str:
    """Pull the run's task (the first user message) for the runs listing."""
    if len(messages) < 2:
        return ""
    return str(cast(dict[str, Any], messages[1]).get("content", ""))[:500]


class FileStore:
    """Per-workdir persistence: JSON transcripts under RUNS_DIR, memory in a file."""

    def save_run(
        self, run_id: str, project: str, messages: list[ChatCompletionMessageParam]
    ) -> None:
        """Snapshot the transcript so a crashed or interrupted run can be resumed."""
        config.RUNS_DIR.mkdir(exist_ok=True)
        (config.RUNS_DIR / f"{run_id}.json").write_text(json.dumps(messages, indent=2))

    def load_run(self, run_id: str) -> list[ChatCompletionMessageParam]:
        """Load a saved transcript, raising LookupError if there is none."""
        path = config.RUNS_DIR / f"{run_id}.json"
        if not path.is_file():
            raise LookupError(run_id)
        return json.loads(path.read_text())

    def save_meta(self, run_id: str, meta: RunMeta) -> None:
        """Snapshot the run's lifetime counters so a resume can continue them."""
        config.RUNS_DIR.mkdir(exist_ok=True)
        (config.RUNS_DIR / f"{run_id}.meta.json").write_text(json.dumps(asdict(meta)))

    def load_meta(self, run_id: str) -> RunMeta:
        """Load a run's counters, or zeros for a run saved before metadata existed."""
        path = config.RUNS_DIR / f"{run_id}.meta.json"
        if not path.is_file():
            return RunMeta()
        return RunMeta(**json.loads(path.read_text()))

    def load_memory(self, project: str) -> str:
        """Return this workdir's saved memory (project is implicit in the file path)."""
        if not config.MEMORY_FILE.is_file():
            return ""
        return config.MEMORY_FILE.read_text().strip()

    def remember(self, note: str, project: str, run_id: str) -> str:
        """Append a durable note, skipping exact duplicates already saved."""
        note = note.strip()
        if not note:
            raise ToolError("Cannot remember an empty note.")

        existing = {
            line[2:].strip()
            for line in self.load_memory(project).splitlines()
            if line.startswith("- ")
        }
        if note in existing:
            return f"Already in memory: {note}"

        with config.MEMORY_FILE.open("a") as f:
            f.write(f"- {note}\n")
        return f"Saved to memory: {note}"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    project         TEXT,
    task            TEXT,
    created_at      TEXT DEFAULT CURRENT_TIMESTAMP,
    cost_usd        REAL DEFAULT 0,
    tokens          INTEGER DEFAULT 0,
    iterations      INTEGER DEFAULT 0,
    transcript_json TEXT
);
CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id    TEXT,
    project   TEXT,
    ts        TEXT,
    event     TEXT,
    data_json TEXT
);
CREATE TABLE IF NOT EXISTS memory (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    scope      TEXT DEFAULT 'project',
    project    TEXT,
    note       TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
    source_run TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
CREATE INDEX IF NOT EXISTS idx_memory_project ON memory(project);
"""


class SqliteStore:
    """Central persistence: every run, event, and note in one WAL-mode database."""

    def __init__(self, db_path: Path) -> None:
        """Open (creating if needed) the database and ensure its schema exists."""
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: tool-call events are written from worker threads;
        # a lock serialises writes, and WAL lets readers run alongside them.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def save_run(
        self, run_id: str, project: str, messages: list[ChatCompletionMessageParam]
    ) -> None:
        """Upsert the run's identity and transcript, leaving its counters untouched."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (run_id, project, task, transcript_json) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "project=excluded.project, task=excluded.task, "
                "transcript_json=excluded.transcript_json",
                (run_id, project, _task_of(messages), json.dumps(messages)),
            )
            self._conn.commit()

    def load_run(self, run_id: str) -> list[ChatCompletionMessageParam]:
        """Load a saved transcript, raising LookupError if there is none."""
        row = self._conn.execute(
            "SELECT transcript_json FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None or row[0] is None:
            raise LookupError(run_id)
        return json.loads(row[0])

    def save_meta(self, run_id: str, meta: RunMeta) -> None:
        """Upsert the run's counters, leaving its transcript untouched."""
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (run_id, cost_usd, tokens, iterations) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "cost_usd=excluded.cost_usd, tokens=excluded.tokens, "
                "iterations=excluded.iterations",
                (run_id, meta.cost_usd, meta.tokens_used, meta.iterations),
            )
            self._conn.commit()

    def load_meta(self, run_id: str) -> RunMeta:
        """Load a run's counters, or zeros for an unknown or not-yet-metered run."""
        row = self._conn.execute(
            "SELECT cost_usd, tokens, iterations FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return RunMeta()
        return RunMeta(cost_usd=row[0], tokens_used=row[1], iterations=row[2])

    def load_memory(self, project: str) -> str:
        """Return this project's saved notes as a bulleted list, oldest first."""
        rows = self._conn.execute(
            "SELECT note FROM memory WHERE project = ? ORDER BY id", (project,)
        ).fetchall()
        return "\n".join(f"- {note}" for (note,) in rows)

    def remember(self, note: str, project: str, run_id: str) -> str:
        """Save a durable note for this project, skipping exact duplicates."""
        note = note.strip()
        if not note:
            raise ToolError("Cannot remember an empty note.")

        duplicate = self._conn.execute(
            "SELECT 1 FROM memory WHERE project = ? AND note = ?", (project, note)
        ).fetchone()
        if duplicate:
            return f"Already in memory: {note}"

        with self._lock:
            self._conn.execute(
                "INSERT INTO memory (scope, project, note, source_run) "
                "VALUES ('project', ?, ?, ?)",
                (project, note, run_id),
            )
            self._conn.commit()
        return f"Saved to memory: {note}"

    def save_event(self, run_id: str, project: str, record: dict[str, Any]) -> None:
        """Record one trace event, splitting its fixed columns from the JSON payload."""
        payload = {k: v for k, v in record.items() if k not in ("ts", "event")}

        with self._lock:
            self._conn.execute(
                "INSERT INTO events (run_id, project, ts, event, data_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    run_id,
                    project,
                    record.get("ts"),
                    record.get("event"),
                    json.dumps(payload),
                ),
            )
            self._conn.commit()

    # --- read side: queries for the dashboard ---

    def projects(self) -> list[str]:
        """Every distinct project that has runs, for the dashboard's project filter."""
        rows = self._conn.execute(
            "SELECT DISTINCT project FROM runs WHERE project IS NOT NULL ORDER BY project"
        ).fetchall()
        return [project for (project,) in rows]

    def list_runs(
        self,
        project: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[dict[str, Any]]:
        """Runs matching the filters, newest first, each with its terminal outcome.

        `since`/`until` are inclusive YYYY-MM-DD dates compared against created_at.
        Outcome is read from the run's last run_end event rather than stored on the row.
        """
        clauses = ["1 = 1"]
        params: list[str] = []
        if project:
            clauses.append("r.project = ?")
            params.append(project)
        if since:
            clauses.append("date(r.created_at) >= ?")
            params.append(since)
        if until:
            clauses.append("date(r.created_at) <= ?")
            params.append(until)

        columns = [
            "run_id",
            "project",
            "task",
            "created_at",
            "cost_usd",
            "tokens",
            "iterations",
            "outcome",
        ]
        rows = self._conn.execute(
            f"""
            SELECT r.run_id, r.project, r.task, r.created_at,
                   r.cost_usd, r.tokens, r.iterations,
                   (SELECT json_extract(e.data_json, '$.outcome')
                    FROM events e
                    WHERE e.run_id = r.run_id AND e.event = 'run_end'
                    ORDER BY e.id DESC LIMIT 1) AS outcome
            FROM runs r
            WHERE {" AND ".join(clauses)}
            ORDER BY r.run_id DESC
            """,
            params,
        ).fetchall()
        return [dict(zip(columns, row)) for row in rows]

    def prefix_stability(self, run_id: str) -> list[dict[str, Any]]:
        """Per model call, whether its transcript prefix survived from the call before.

        Providers only discount a byte-identical prefix, so an unstable result
        explains a zero cache hit rate that would otherwise look like a provider
        problem. `prefix_stable` is None for the first call, which has nothing to
        compare against, and for calls traced before prefix_shas was emitted.
        """
        rows = self._conn.execute(
            "SELECT data_json FROM events "
            "WHERE run_id = ? AND event = 'llm_call' ORDER BY id",
            (run_id,),
        ).fetchall()

        report: list[dict[str, Any]] = []
        previous: list[str] = []
        for index, (data_json,) in enumerate(rows, start=1):
            call = json.loads(data_json or "{}")
            shas = call.get("prefix_shas") or []

            stable = None
            if previous and shas:
                # The earlier transcript must reappear unchanged at the same depth.
                stable = (
                    len(shas) >= len(previous)
                    and shas[len(previous) - 1] == previous[-1]
                )

            report.append(
                {
                    "call": index,
                    "messages": len(shas),
                    "prompt_tokens": call.get("prompt_tokens"),
                    "cached_tokens": call.get("cached_tokens"),
                    "prefix_stable": stable,
                }
            )
            previous = shas or previous

        return report

    def run_events(self, run_id: str) -> list[dict[str, Any]]:
        """Every event for a run, oldest first, with its JSON payload parsed."""
        rows = self._conn.execute(
            "SELECT ts, event, data_json FROM events WHERE run_id = ? ORDER BY id",
            (run_id,),
        ).fetchall()
        return [
            {"ts": ts, "event": event, "data": json.loads(data or "{}")}
            for ts, event, data in rows
        ]


class SqliteSink:
    """A tracing sink that records each event in a SqliteStore's events table."""

    def __init__(self, store: SqliteStore, run_id: str, project: str) -> None:
        """Bind the sink to one run so every event is tagged with it."""
        self._store = store
        self._run_id = run_id
        self._project = project

    def handle(self, record: dict[str, Any]) -> None:
        """Persist one event through the store."""
        self._store.save_event(self._run_id, self._project, record)


def get_store() -> Store:
    """Build the store selected by config.STORE_BACKEND."""
    if config.STORE_BACKEND == "file":
        return FileStore()
    return SqliteStore(config.DB_PATH)
