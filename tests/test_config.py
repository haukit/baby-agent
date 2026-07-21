"""Environment overrides."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from baby_agent import config


def reimport_config() -> ModuleType:
    """Execute config.py again under the current environment, as a separate module.

    A plain importlib.reload would mutate the config every other module holds a
    reference to, including the attributes the autouse isolate fixture patches."""
    assert config.__file__ is not None

    spec = importlib.util.spec_from_file_location("config_probe", config.__file__)
    assert spec is not None and spec.loader is not None

    probe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probe)
    return probe


def test_db_path_defaults_to_platform_data_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without the override the central DB stays where every existing run lives."""
    monkeypatch.delenv("AGENT_DB_PATH", raising=False)

    db_path = reimport_config().DB_PATH

    assert db_path.name == "agent.db"
    assert "baby-agent" in str(db_path)


def test_agent_db_path_overrides_the_central_db(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AGENT_DB_PATH points runs at another database, keeping bench runs separate."""
    override = tmp_path / "bench" / "bench.db"
    monkeypatch.setenv("AGENT_DB_PATH", str(override))

    assert reimport_config().DB_PATH == override


def test_blank_agent_db_path_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty override is treated as unset rather than as the current directory."""
    monkeypatch.setenv("AGENT_DB_PATH", "")

    assert reimport_config().DB_PATH.name == "agent.db"


def test_token_budget_defaults_to_the_interactive_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the override the budget stays where interactive runs expect it."""
    monkeypatch.delenv("AGENT_TOKEN_BUDGET", raising=False)

    assert reimport_config().TOKEN_BUDGET == 200000


def test_agent_token_budget_caps_a_single_invocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AGENT_TOKEN_BUDGET is the per-task cost guardrail that benchmark sweeps rely on."""
    monkeypatch.setenv("AGENT_TOKEN_BUDGET", "5000")

    assert reimport_config().TOKEN_BUDGET == 5000


def test_blank_token_budget_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty override is treated as unset rather than as a zero budget."""
    monkeypatch.setenv("AGENT_TOKEN_BUDGET", "")

    assert reimport_config().TOKEN_BUDGET == 200000


def test_a_malformed_token_budget_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """A typo raises at import instead of silently running on the wrong budget."""
    monkeypatch.setenv("AGENT_TOKEN_BUDGET", "lots")

    with pytest.raises(ValueError):
        reimport_config()
