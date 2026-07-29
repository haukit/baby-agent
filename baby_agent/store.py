"""Durable state: every session's files in one central directory, plus memory.

Layout under config.DATA_DIR:
    sessions/<project-slug>/<session-id>.entries.jsonl
    sessions/<project-slug>/<session-id>.trace.jsonl
    memory/<project-slug>.md

Writes and loads are scoped to the current project: a session can only be
resumed from the workdir its tools are confined to.

The dashboard read side scans across projects without changing the current
project used for writes."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from baby_agent import config
from baby_agent.errors import ToolError

_ENTRY_LOG_SUFFIX = ".entries.jsonl"


def slugify_project(project: str) -> str:
    """Flatten a project path into a single directory name."""
    return project.replace("/", "-")


def _session_created_at(session_id: str) -> str | None:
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

    def _project_sessions_dir(self, project_slug: str | None = None) -> Path:
        """One project's session directory."""
        return (
            config.DATA_DIR
            / "sessions"
            / (project_slug or slugify_project(config.PROJECT))
        )

    def memory_path(self) -> Path:
        """The current project's memory file."""
        return config.DATA_DIR / "memory" / f"{slugify_project(config.PROJECT)}.md"

    def session_trace_path(self, session_id: str) -> Path:
        """Where a session's trace file lives, beside its entry log."""
        return self._project_sessions_dir() / f"{session_id}.trace.jsonl"

    def _entry_log_path(self, session_id: str, project_slug: str | None = None) -> Path:
        """The entry log for one session in the selected project."""
        return (
            self._project_sessions_dir(project_slug)
            / f"{session_id}{_ENTRY_LOG_SUFFIX}"
        )

    def append_entry_record(self, session_id: str, record: dict[str, Any]) -> None:
        """Append one serialized entry record to a session's log."""
        path = self._entry_log_path(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    def load_entry_records(self, session_id: str) -> list[dict[str, Any]]:
        """Load a session's raw entry records, raising LookupError if there is none.

        Replaying them into a live session tree is Session.load's job."""
        path = self._entry_log_path(session_id)
        if not path.is_file():
            raise LookupError(session_id)

        return [json.loads(line) for line in path.read_text().splitlines() if line]

    def load_memory(self) -> str:
        """Return the current project's saved memory notes."""
        path = self.memory_path()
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

        path = self.memory_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write(f"- {note}\n")
        return f"Saved to memory: {note}"

    # --- read side: folds over the files, for the dashboard ---

    def list_project_slugs(self) -> list[str]:
        """Every project slug that has sessions, for the dashboard's filter."""
        root = config.DATA_DIR / "sessions"
        if not root.is_dir():
            return []
        return sorted(d.name for d in root.iterdir() if d.is_dir())

    def load_trace_events(
        self, project_slug: str, session_id: str
    ) -> list[dict[str, Any]]:
        """Every trace event of one session, oldest first, payloads split out."""
        path = self._project_sessions_dir(project_slug) / f"{session_id}.trace.jsonl"
        if not path.is_file():
            return []

        events = []
        for line in path.read_text().splitlines():
            record = json.loads(line)
            ts, event = record.pop("ts", None), record.pop("event", None)
            events.append({"ts": ts, "event": event, "data": record})
        return events

    def list_session_summaries(
        self,
        project_slug: str | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[dict[str, Any]]:
        """Sessions newest-first with task, counters, and terminal outcome.

        `project_slug` is a value from list_project_slugs(); `since` and `until`
        are inclusive YYYY-MM-DD dates compared against the ID-derived creation time."""
        summaries = []
        project_slugs = [project_slug] if project_slug else self.list_project_slugs()
        for current_project_slug in project_slugs:
            for path in self._project_sessions_dir(current_project_slug).glob(
                f"*{_ENTRY_LOG_SUFFIX}"
            ):
                session_id = path.name.removesuffix(_ENTRY_LOG_SUFFIX)
                created_at = _session_created_at(session_id)
                day = (created_at or "")[:10]
                if since and (not day or day < since):
                    continue
                if until and (not day or day > until):
                    continue

                entries = [json.loads(line) for line in path.read_text().splitlines()]
                task = next(
                    (
                        str(e["payload"].get("content", ""))[:500]
                        for e in entries
                        if e["kind"] == "message" and e["payload"].get("role") == "user"
                    ),
                    "",
                )
                run_end_events = [
                    e
                    for e in self.load_trace_events(current_project_slug, session_id)
                    if e["event"] == "run_end"
                ]
                model_usages = [e.get("model_usage") or {} for e in entries]

                summaries.append(
                    {
                        "session_id": session_id,
                        "project_slug": current_project_slug,
                        "task": task,
                        "created_at": created_at,
                        "cost_usd": round(
                            sum(
                                float(usage.get("cost_usd", 0.0))
                                for usage in model_usages
                            ),
                            6,
                        ),
                        "tokens_used": sum(
                            int(usage.get("total_tokens", 0)) for usage in model_usages
                        ),
                        "iterations": sum(
                            1
                            for e in entries
                            if e["kind"] == "message" and e.get("model_usage")
                        ),
                        "outcome": (
                            run_end_events[-1]["data"].get("outcome")
                            if run_end_events
                            else None
                        ),
                    }
                )

        return sorted(
            summaries, key=lambda summary: summary["session_id"], reverse=True
        )
