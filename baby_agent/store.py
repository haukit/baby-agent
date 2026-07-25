"""Durable state: every session's files in one central directory, plus memory.

Layout under config.DATA_DIR:
    sessions/<project-slug>/<session-id>.entries.jsonl
    sessions/<project-slug>/<session-id>.trace.jsonl
    memory/<project-slug>.md

Writes and loads are scoped to the current project: a session can only be
resumed from the workdir its tools are confined to.

The read side (list_sessions, session_events) scans across projects for the dashboard."""

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from baby_agent import config
from baby_agent.errors import ToolError


@dataclass
class SessionMeta:
    """Lifetime counters for a session, accumulated across its runs."""

    tokens_used: int = 0
    cost_usd: float = 0.0
    iterations: int = 0


def slug_of(project: str) -> str:
    """Flatten a project path into a single directory name."""
    return project.replace("/", "-")


def _created_at(session_id: str) -> str | None:
    """Recover a session's creation time from its timestamp id."""
    try:
        return datetime.strptime(session_id, "%Y%m%d-%H%M%S").isoformat()
    except ValueError:
        return None


def prefix_stability(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per model call, whether its context prefix survived from the call before."""
    calls = [e["data"] for e in events if e["event"] == "llm_call"]

    report: list[dict[str, Any]] = []
    previous: list[str] = []
    for index, call in enumerate(calls):
        shas = call.get("prefix_shas") or []
        stable = None
        if previous and shas:
            # The earlier context must reappear unchanged at the same depth.
            stable = (
                len(shas) >= len(previous) and shas[len(previous) - 1] == previous[-1]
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


class Store:
    """Reads and writes the central data directory for the current project."""

    def _sessions_dir(self, slug: str | None = None) -> Path:
        """One project's session directory."""
        return config.DATA_DIR / "sessions" / (slug or slug_of(config.PROJECT))

    def _memory_path(self) -> Path:
        """The current project's memory file."""
        return config.DATA_DIR / "memory" / f"{slug_of(config.PROJECT)}.md"

    def trace_path(self, session_id: str) -> Path:
        """Where a session's trace file lives, beside its entry log."""
        return self._sessions_dir() / f"{session_id}.trace.jsonl"

    def append_entry(self, session_id: str, entry: dict[str, Any]) -> None:
        """Append one session entry to its log."""
        directory = self._sessions_dir()
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f"{session_id}.entries.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")

    def load_entries(self, session_id: str) -> list[dict[str, Any]]:
        """Replay a session's entry log, raising LookupError if there is none."""
        path = self._sessions_dir() / f"{session_id}.entries.jsonl"
        if not path.is_file():
            raise LookupError(session_id)

        return [json.loads(line) for line in path.read_text().splitlines() if line]

    def save_meta(self, session_id: str, meta: SessionMeta) -> None:
        """Snapshot the session's lifetime counters so the next run continues them."""
        directory = self._sessions_dir()
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{session_id}.meta.json").write_text(json.dumps(asdict(meta)))

    def load_meta(self, session_id: str) -> SessionMeta:
        """Load a session's counters, or zeros for one saved before metadata existed."""
        path = self._sessions_dir() / f"{session_id}.meta.json"
        if not path.is_file():
            return SessionMeta()
        return SessionMeta(**json.loads(path.read_text()))

    def load_memory(self) -> str:
        """Return the current project's saved memory notes."""
        path = self._memory_path()
        if not path.is_file():
            return ""
        return path.read_text().strip()

    def remember(self, note: str) -> str:
        """Append a durable note for this project, skipping exact duplicates."""
        note = note.strip()
        if not note:
            raise ToolError("Cannot remember an empty note.")

        existing = {
            line[2:].strip()
            for line in self.load_memory().splitlines()
            if line.startswith("- ")
        }
        if note in existing:
            return f"Already in memory: {note}"

        path = self._memory_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(f"- {note}\n")
        return f"Saved to memory: {note}"

    # --- read side: folds over the files, for the dashboard ---

    def projects(self) -> list[str]:
        """Every project slug that has sessions, for the dashboard's filter."""
        root = config.DATA_DIR / "sessions"
        if not root.is_dir():
            return []
        return sorted(d.name for d in root.iterdir() if d.is_dir())

    def session_events(self, slug: str, session_id: str) -> list[dict[str, Any]]:
        """Every trace event of one session, oldest first, payloads split out."""
        path = self._sessions_dir(slug) / f"{session_id}.trace.jsonl"
        if not path.is_file():
            return []

        events = []
        for line in path.read_text().splitlines():
            record = json.loads(line)
            ts, event = record.pop("ts", None), record.pop("event", None)
            events.append({"ts": ts, "event": event, "data": record})
        return events

    def list_sessions(
        self,
        project: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[dict[str, Any]]:
        """Sessions newest-first with task, counters, and terminal outcome.

        `project` is a slug from projects(); `since`/`until` are inclusive
        YYYY-MM-DD dates compared against the id-derived creation time."""
        sessions = []
        for slug in [project] if project else self.projects():
            for path in self._sessions_dir(slug).glob("*.entries.jsonl"):
                session_id = path.name.removesuffix(".entries.jsonl")
                created_at = _created_at(session_id)
                day = (created_at or "")[:10]
                if since and (not day or day < since):
                    continue
                if until and (not day or day > until):
                    continue

                entries = [json.loads(line) for line in path.read_text().splitlines()]
                task = next(
                    (
                        str(e["data"].get("content", ""))[:500]
                        for e in entries
                        if e["type"] == "message" and e["data"].get("role") == "user"
                    ),
                    "",
                )
                ends = [
                    e
                    for e in self.session_events(slug, session_id)
                    if e["event"] == "run_end"
                ]
                meta = (
                    json.loads(
                        (
                            self._sessions_dir(slug) / f"{session_id}.meta.json"
                        ).read_text()
                    )
                    if (self._sessions_dir(slug) / f"{session_id}.meta.json").is_file()
                    else {}
                )

                sessions.append(
                    {
                        "session_id": session_id,
                        "project": slug,
                        "task": task,
                        "created_at": created_at,
                        "cost_usd": meta.get("cost_usd", 0.0),
                        "tokens": meta.get("tokens_used", 0),
                        "iterations": meta.get("iterations", 0),
                        "outcome": ends[-1]["data"].get("outcome") if ends else None,
                    }
                )

        return sorted(sessions, key=lambda s: s["session_id"], reverse=True)
