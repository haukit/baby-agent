"""The remember tool: delegating to the active store, and the run binding."""

from pathlib import Path

import pytest

from baby_agent import config, store, tools


def test_remember_saves_a_note_via_the_active_store() -> None:
    """With no run bound, remember falls back to the configured (file) store."""
    result = tools.remember("the project targets Python 3.13")

    assert "Saved to memory" in result
    assert "- the project targets Python 3.13" in store.FileStore().load_memory(
        config.PROJECT
    )


def test_remember_strips_surrounding_whitespace() -> None:
    """Notes are trimmed before they are saved."""
    tools.remember("   tabs over spaces   ")

    saved = store.FileStore().load_memory(config.PROJECT)
    assert "- tabs over spaces" in saved
    assert "  tabs" not in saved  # leading whitespace was removed


def test_remember_rejects_an_empty_note() -> None:
    """An empty or whitespace-only note is a ToolError, not a blank entry."""
    with pytest.raises(tools.ToolError, match="empty"):
        tools.remember("   ")


def test_remember_skips_exact_duplicates() -> None:
    """Re-saving a known fact reports it as already present."""
    tools.remember("prefers tabs")

    result = tools.remember("prefers tabs")
    assert "Already in memory" in result


def test_use_store_routes_remember_to_the_bound_run_store(tmp_path: Path) -> None:
    """After use_store, remember writes to that store, tagged with the run id."""
    bound = store.SqliteStore(tmp_path / "agent.db")
    tools.use_store(bound, "run-42")

    tools.remember("a bound note")

    assert "- a bound note" in bound.load_memory(config.PROJECT)
    source_session = bound._conn.execute(
        "SELECT source_session FROM memory WHERE note = 'a bound note'"
    ).fetchone()[0]
    assert source_session == "run-42"  # provenance came from the bound session
