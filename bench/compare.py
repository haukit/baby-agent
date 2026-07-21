"""Aggregate Harbor job results into a comparison table across agents.

Harbor writes per-trial results under jobs/<job>/<task>__<id>/result.json.
This reads those files and prints two tables: which agent solved which task
along with the cost, tokens, and wall time.
"""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Trial:
    """One agent's attempt at one task, flattened from Harbor's nested result."""

    agent: str
    model: str
    task: str
    solved: bool
    cost_usd: float
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    agent_seconds: float
    setup_seconds: float
    exception: str | None


def _seconds(phase: dict[str, Any] | None) -> float:
    """Measure one timing phase, treating an unfinished phase as zero elapsed."""
    if not phase or not phase.get("started_at") or not phase.get("finished_at"):
        return 0.0

    started = datetime.fromisoformat(phase["started_at"].replace("Z", "+00:00"))
    finished = datetime.fromisoformat(phase["finished_at"].replace("Z", "+00:00"))
    return (finished - started).total_seconds()


def read_trial(result_path: Path) -> Trial:
    """Flatten one trial result."""
    result = json.loads(result_path.read_text())
    agent_info = result.get("agent_info") or {}
    usage = result.get("agent_result") or {}
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    model = (agent_info.get("model_info") or {}).get("name") or "unknown"

    return Trial(
        agent=agent_info.get("name") or "unknown",
        model=model,
        task=result.get("task_name") or result_path.parent.name,
        # Terminal-Bench rewards the whole task or nothing, so anything short of
        # a full pass is a failure however many assertions it satisfied.
        solved=rewards.get("reward") == 1.0,
        cost_usd=usage.get("cost_usd") or 0.0,
        input_tokens=usage.get("n_input_tokens") or 0,
        cached_tokens=usage.get("n_cache_tokens") or 0,
        output_tokens=usage.get("n_output_tokens") or 0,
        agent_seconds=_seconds(result.get("agent_execution")),
        setup_seconds=_seconds(result.get("agent_setup")),
        exception=(result.get("exception_info") or {}).get("exception_type"),
    )


def load_trials(jobs_dir: Path, jobs: list[str] | None = None) -> list[Trial]:
    """Read every trial under the given jobs, or under all of them by default."""
    directories = (
        [jobs_dir / job for job in jobs]
        if jobs
        else sorted(p for p in jobs_dir.iterdir() if p.is_dir())
    )
    return [
        read_trial(path)
        for directory in directories
        for path in sorted(directory.glob("*/result.json"))
    ]


def pass_matrix(trials: list[Trial]) -> str:
    """Render solved counts per task and agent, the table the report is built on."""
    agents = sorted({t.agent for t in trials})
    tasks = sorted({t.task for t in trials})
    attempts = {
        (agent, task): [t for t in trials if t.agent == agent and t.task == task]
        for agent in agents
        for task in tasks
    }

    width = max([len(t) for t in tasks] + [4])
    lines = [
        "| " + "Task".ljust(width) + " | " + " | ".join(agents) + " |",
        "|"
        + "-" * (width + 2)
        + "|"
        + "|".join("-" * (len(a) + 2) for a in agents)
        + "|",
    ]
    for task in tasks:
        cells = []
        for agent in agents:
            runs = attempts[(agent, task)]
            solved = sum(1 for r in runs if r.solved)
            cells.append(
                f"{solved}/{len(runs)}".center(len(agent)) if runs else " " * len(agent)
            )
        lines.append("| " + task.ljust(width) + " | " + " | ".join(cells) + " |")

    return "\n".join(lines)


def totals(trials: list[Trial]) -> str:
    """Render per-agent totals."""
    agents = sorted({t.agent for t in trials})
    header = (
        "| Agent | Solved | Cost | Input tokens | Cached | Output tokens "
        "| Agent time | Setup | Timeouts |"
    )
    lines = [header, "|" + "---|" * 9]
    for agent in agents:
        runs = [t for t in trials if t.agent == agent]
        inputs = sum(t.input_tokens for t in runs)
        cached = sum(t.cached_tokens for t in runs) / inputs if inputs else 0.0
        lines.append(
            f"| {agent} | {sum(1 for t in runs if t.solved)}/{len(runs)} "
            f"| ${sum(t.cost_usd for t in runs):.4f} | {inputs:,} | {cached:.1%} "
            f"| {sum(t.output_tokens for t in runs):,} "
            f"| {sum(t.agent_seconds for t in runs):.0f}s "
            f"| {sum(t.setup_seconds for t in runs):.0f}s "
            f"| {sum(1 for t in runs if t.exception)} |"
        )

    return "\n".join(lines)


def main() -> None:
    """Print the pass matrix and totals table for the requested jobs."""
    parser = argparse.ArgumentParser(prog="compare")
    parser.add_argument("jobs", nargs="*", help="job names under --jobs-dir")
    parser.add_argument("--jobs-dir", type=Path, default=Path("jobs"))
    args = parser.parse_args()

    trials = load_trials(args.jobs_dir, args.jobs or None)
    if not trials:
        raise SystemExit(f"No trials found under {args.jobs_dir}")

    models = sorted({t.model for t in trials})
    print(f"{len(trials)} trials | model: {', '.join(models)}\n")
    print(pass_matrix(trials))
    print()
    print(totals(trials))


if __name__ == "__main__":
    main()
