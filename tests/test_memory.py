"""The remember tool: delegating to the active store, and the run binding."""

from pathlib import Path

import pytest

from baby_agent import store, tools


def test_remember_saves_a_note_via_the_active_store() -> None:
    """With no run bound, remember falls back to a fresh store."""
    result = tools.remember("the project targets Python 3.13")

    assert "Saved to memory" in result
    assert "- the project targets Python 3.13" in store.Store().load_memory()


def test_remember_strips_surrounding_whitespace() -> None:
    """Notes are trimmed before they are saved."""
    tools.remember("   tabs over spaces   ")

    saved = store.Store().load_memory()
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


def test_use_store_routes_remember_to_the_bound_store(tmp_path: Path) -> None:
    """After use_store, remember writes through the bound store."""

    class RecordingStore(store.Store):
        """A store that records what remember() was asked to save."""

        def __init__(self) -> None:
            """Start with nothing recorded."""
            self.notes: list[str] = []

        def remember(self, note: str) -> str:
            """Record the note instead of writing it."""
            self.notes.append(note)
            return "Saved to memory: recorded"

    bound = RecordingStore()
    tools.use_store(bound)

    tools.remember("a bound note")

    assert bound.notes == ["a bound note"]
