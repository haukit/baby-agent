"""Human-in-the-loop: clarifying questions and approval of arbitrary code."""

import builtins

import pytest

from baby_agent import tools


def test_ask_user_returns_the_stripped_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The human's typed answer comes back trimmed of whitespace."""
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "  postgres  ")

    assert tools.ask_user("which database?") == "postgres"


def test_ask_user_proceeds_when_no_human_is_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A headless run (EOF) gets a proceed-anyway message instead of hanging."""

    def eof(_prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr(builtins, "input", eof)

    answer = tools.ask_user("which database?")

    assert "No human is available" in answer


def test_ask_user_treats_a_blank_answer_as_no_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty reply is handled like an absent human, not an empty instruction."""
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "   ")

    assert "No human is available" in tools.ask_user("which database?")


def test_request_approval_auto_approves_when_the_env_flag_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AGENT_AUTO_APPROVE=1 grants without prompting (for headless eval runs)."""
    monkeypatch.setenv("AGENT_AUTO_APPROVE", "1")

    assert tools.request_approval("run_shell: python3 x.py") is True


def test_request_approval_grants_on_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 'y' at the prompt grants the action."""
    monkeypatch.delenv("AGENT_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "y")

    assert tools.request_approval("run_shell: python3 x.py") is True


def test_request_approval_fails_closed_without_a_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No terminal to answer (EOF) denies rather than silently allowing."""
    monkeypatch.delenv("AGENT_AUTO_APPROVE", raising=False)

    def eof(_prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr(builtins, "input", eof)

    assert tools.request_approval("run_shell: python3 x.py") is False


def test_request_approval_denies_on_anything_but_yes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Any answer other than 'y' is treated as a denial."""
    monkeypatch.delenv("AGENT_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "n")

    assert tools.request_approval("run_shell: python3 x.py") is False
