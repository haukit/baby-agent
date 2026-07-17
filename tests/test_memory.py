"""Long-term memory: saving durable notes, dedup, and loading them back."""

from baby_agent import agent


def test_load_memory_is_empty_when_no_file_exists() -> None:
    """A workspace with no memory file loads as the empty string."""
    assert agent.load_memory() == ""


def test_remember_appends_a_bullet_that_load_reads_back() -> None:
    """A saved note is persisted as a bullet and returned by load_memory."""
    result = agent.remember("the project targets Python 3.13")
    assert "Saved to memory" in result
    assert "- the project targets Python 3.13" in agent.load_memory()


def test_remember_strips_surrounding_whitespace() -> None:
    """Notes are trimmed so the file stays tidy."""
    agent.remember("   tabs over spaces   ")
    assert "- tabs over spaces" in agent.load_memory()
    assert "  tabs" not in agent.load_memory()  # leading whitespace was removed


def test_remember_rejects_an_empty_note() -> None:
    """An empty or whitespace-only note is a ToolError, not a blank bullet."""
    import pytest

    with pytest.raises(agent.ToolError, match="empty"):
        agent.remember("   ")


def test_remember_skips_exact_duplicates() -> None:
    """Re-saving a known fact does not add a second identical bullet."""
    agent.remember("prefers tabs")
    before = agent.load_memory()

    result = agent.remember("prefers tabs")
    assert "Already in memory" in result
    assert agent.load_memory() == before  # file unchanged
