"""Trace recording for the synchronous agent runtime."""

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol


class Sink(Protocol):
    """A consumer of trace events; each event is a timestamped record."""

    def write(self, record: dict[str, Any]) -> None: ...


class JsonlSink:
    """Append each event as one JSONL line to a session's trace file."""

    def __init__(self, path: Path) -> None:
        """Prepare the trace file's directory and guard writes across threads."""
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # tool calls may emit from parallel threads

    def write(self, record: dict[str, Any]) -> None:
        """Append one event as a single JSONL line."""
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")


class Recorder:
    """Fan trace events out to its sinks, timestamping each."""

    def __init__(self, sinks: list[Sink]) -> None:
        """Bind the recorder to its sinks."""
        self._sinks: list[Sink] = list(sinks)

    def emit(self, event: str, **fields: object) -> None:
        """Stamp one event with the time and hand it to every sink."""
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "event": event,
            **fields,
        }
        for sink in self._sinks:
            sink.write(record)


# Entry points install this process-wide recorder so lower layers can emit
# without carrying it through every interface.
active_recorder: Recorder | None = None


def record_to(path: Path) -> None:
    """Route all trace events to a JSONL file at path."""
    global active_recorder
    active_recorder = Recorder([JsonlSink(path)])


def emit(event: str, **fields: object) -> None:
    """Emit a trace event to the active recorder, if tracing is enabled."""
    if active_recorder is not None:
        active_recorder.emit(event, **fields)
