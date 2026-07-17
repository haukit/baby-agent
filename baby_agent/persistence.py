"""Persist and reload run transcripts so a crashed or interrupted run can resume."""

import json
import sys

from openai.types.chat import ChatCompletionMessageParam

from baby_agent import config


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
