"""Tracing: an observer that fans trace events out to pluggable sinks."""

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol


class Sink(Protocol):
    """A consumer of trace events; each event is a timestamped record."""

    def handle(self, record: dict[str, Any]) -> None: ...


class JsonlSink:
    """Append each event as one JSONL line to a session's trace file."""

    def __init__(self, path: Path) -> None:
        """Prepare the trace file's directory and guard writes across threads."""
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()  # tool calls may emit from parallel threads

    def handle(self, record: dict[str, Any]) -> None:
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
            sink.handle(record)


# Installed by the entry points; module-level so any layer can emit without
# threading it through.
recorder: Recorder | None = None


def record_to(path: Path) -> None:
    """Route all trace events to a JSONL file at path."""
    global recorder
    recorder = Recorder([JsonlSink(path)])


def emit(event: str, **fields: object) -> None:
    """Emit a trace event to the installed recorder, if tracing is active."""
    if recorder is not None:
        recorder.emit(event, **fields)
