"""Run tracing: an-append only JSONL event log plus running cost accounting."""

import json
import threading
from datetime import datetime

from baby_agent import config


class Tracer:
    """Append-only JSONL event log for one run."""

    def __init__(self, run_id: str) -> None:
        config.RUNS_DIR.mkdir(exist_ok=True)
        self.path = config.RUNS_DIR / f"{run_id}.trace.jsonl"
        self.total_cost_usd = 0.0
        self._lock = threading.Lock()  # tool calls may emit from parallel threads

    def emit(self, event: str, **fields: object) -> None:
        """Append one timestamped event as a single JSONL line."""
        record = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "event": event,
            **fields,
        }
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")


tracer: Tracer | None = None  # set by main; module-level so any layer can trace


def trace(event: str, **fields: object) -> None:
    """Emit a trace event if tracing is active."""
    if tracer is not None:
        tracer.emit(event, **fields)


def run_cost() -> float | None:
    """Total USD spent so far this run, or None if tracing is off."""
    return round(tracer.total_cost_usd, 6) if tracer is not None else None
