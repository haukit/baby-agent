"""Shared fixtures: isolate each test from real repo state and the recorder."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from baby_agent import config, tools, tracing


@pytest.fixture(autouse=True)
def isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point file-backed state at a temp dir and revert any global mutations."""
    monkeypatch.setattr(config, "SESSIONS_DIR", tmp_path / ".agent-sessions")
    monkeypatch.setattr(config, "MEMORY_FILE", tmp_path / ".agent-memory.md")
    # Keep tests off the real central DB: the file backend uses the temp dirs above.
    monkeypatch.setattr(config, "STORE_BACKEND", "file")
    monkeypatch.setattr(config, "SANDBOX", "off")  # host path unless a test opts in
    monkeypatch.setattr(tracing, "recorder", None)
    monkeypatch.setattr(tools, "_store", None)  # clear any run's memory binding

    yield
