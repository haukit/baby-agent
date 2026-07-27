"""Shared fixtures: isolate each test from real repo state and the recorder."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from baby_agent import config, mcp, tools, tracing


@pytest.fixture(autouse=True)
def isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point file-backed state at a temp dir and revert any global mutations."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "agent-data")
    monkeypatch.setattr(config, "WORKDIR", tmp_path)  # tool writes stay out of the repo
    monkeypatch.setattr(config, "SANDBOX", "off")  # host path unless a test opts in
    monkeypatch.setattr(tracing, "recorder", None)
    monkeypatch.setattr(tools, "_store", None)  # clear any run's memory binding
    monkeypatch.setattr(mcp, "registry", None)  # clear any process's MCP binding

    yield
