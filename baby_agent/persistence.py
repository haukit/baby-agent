"""Persist and reload run transcripts so a crashed or interrupted run can resume."""

import json
import sys
from dataclasses import asdict, dataclass

from openai.types.chat import ChatCompletionMessageParam

from baby_agent import config


@dataclass
class RunMeta:
    """Lifetime counters for a run, carried across resumes alongside its transcript."""

    tokens_used: int = 0
    cost_usd: float = 0.0
    iterations: int = 0


def save_meta(run_id: str, meta: RunMeta) -> None:
    """Snapshot the run's lifetime counters so a resume can continue them."""
    config.RUNS_DIR.mkdir(exist_ok=True)
    (config.RUNS_DIR / f"{run_id}.meta.json").write_text(json.dumps(asdict(meta)))


def load_meta(run_id: str) -> RunMeta:
    """Load a run's lifetime counters."""
    path = config.RUNS_DIR / f"{run_id}.meta.json"
    if not path.is_file():
        return RunMeta()

    return RunMeta(**json.loads(path.read_text()))


def save_run(run_id: str, messages: list[ChatCompletionMessageParam]) -> None:
    """Snapshot the transcript so a crashed or interrupted run can be resumed."""
    config.RUNS_DIR.mkdir(exist_ok=True)
    (config.RUNS_DIR / f"{run_id}.json").write_text(json.dumps(messages, indent=2))


def load_run(run_id: str) -> list[ChatCompletionMessageParam]:
    """Load the saved transcript of an earlier run."""
    path = config.RUNS_DIR / f"{run_id}.json"
    if not path.is_file():
        sys.exit(f"No saved run {run_id!r} in {config.RUNS_DIR}")

    return json.loads(path.read_text())
