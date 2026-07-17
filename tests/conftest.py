import builtins
from collections.abc import Iterator
from pathlib import Path

import pytest

from baby_agent import agent

# Module-level attributes individual tests reassign directly;
# snapshot + restore so a patch in one test never leaks into the next.
_MUTATED_ATTRS = (
    "OpenAI",
    "TOOL_FUNCTIONS",
    "MAX_ITERATIONS",
    "COMMAND_TIMEOUT_SECONDS",
    "UNTRUSTED_TOOLS",
    "approve",
)


@pytest.fixture(autouse=True)
def isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point file-backed state at a temp dir and revert any global mutations."""
    monkeypatch.setattr(agent, "RUNS_DIR", tmp_path / ".agent-runs")
    monkeypatch.setattr(agent, "MEMORY_FILE", tmp_path / ".agent-memory.md")
    monkeypatch.setattr(agent, "tracer", None)

    saved = {name: getattr(agent, name) for name in _MUTATED_ATTRS}
    saved_input = builtins.input
    saved_sleep = agent.time.sleep

    yield

    for name, value in saved.items():
        setattr(agent, name, value)

    builtins.input = saved_input
    agent.time.sleep = saved_sleep
