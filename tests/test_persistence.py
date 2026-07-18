"""Run metadata: the lifetime counters that survive a resume."""

from baby_agent import persistence


def test_meta_round_trips_through_save_and_load() -> None:
    """Saved counters load back exactly, so a resume can continue them."""
    meta = persistence.RunMeta(tokens_used=120, cost_usd=0.0034, iterations=5)
    persistence.save_meta("run-meta", meta)

    assert persistence.load_meta("run-meta") == meta


def test_load_meta_is_zeros_for_a_run_saved_before_metadata() -> None:
    """A run with no metadata file loads as fresh zeros rather than failing."""
    assert persistence.load_meta("never-saved") == persistence.RunMeta()
