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


def test_agent_data_dir_defaults_to_platform_data_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the override every session lands in the per-user data directory."""
    monkeypatch.delenv("AGENT_DATA_DIR", raising=False)

    assert "baby-agent" in str(reimport_config().DATA_DIR)


def test_agent_data_dir_overrides_the_data_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """AGENT_DATA_DIR redirects everything, keeping bench runs out of history."""
    override = tmp_path / "bench-data"
    monkeypatch.setenv("AGENT_DATA_DIR", str(override))

    assert reimport_config().DATA_DIR == override


def test_blank_agent_data_dir_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty override is treated as unset rather than as the current directory."""
    monkeypatch.setenv("AGENT_DATA_DIR", "")

    assert "baby-agent" in str(reimport_config().DATA_DIR)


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


LOOP_LIMITS = [
    ("AGENT_COMMAND_TIMEOUT_SECONDS", "COMMAND_TIMEOUT_SECONDS", 30, 900),
    ("AGENT_MAX_ITERATIONS", "MAX_ITERATIONS", 30, 60),
]


@pytest.mark.parametrize(("variable", "attribute", "default", "override"), LOOP_LIMITS)
def test_a_loop_limit_defaults_to_the_interactive_value(
    variable: str,
    attribute: str,
    default: str,
    override: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """Without the override the limits should stay at their interactive run defaults."""
    monkeypatch.delenv(variable, raising=False)

    assert getattr(reimport_config(), attribute) == default


@pytest.mark.parametrize(("variable", "attribute", "default", "override"), LOOP_LIMITS)
def test_a_loop_limit_can_be_raised_for_benchmark_runs(
    variable: str,
    attribute: str,
    default: int,
    override: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Benchmark tasks build projects and run long, so the overrides must land."""
    monkeypatch.setenv(variable, str(override))

    assert getattr(reimport_config(), attribute) == override


@pytest.mark.parametrize(("variable", "attribute", "default", "override"), LOOP_LIMITS)
def test_a_blank_loop_limit_falls_back_to_the_default(
    variable: str,
    attribute: str,
    default: int,
    override: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty override is treated as unset rather than as a zero limit."""
    monkeypatch.setenv(variable, "")

    assert getattr(reimport_config(), attribute) == default


@pytest.mark.parametrize(("variable", "attribute", "default", "override"), LOOP_LIMITS)
def test_a_malformed_loop_limit_fails_fast(
    variable: str,
    attribute: str,
    default: int,
    override: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo raises at import instead of silently running on the wrong limit."""
    monkeypatch.setenv(variable, "plenty")

    with pytest.raises(ValueError):
        reimport_config()
