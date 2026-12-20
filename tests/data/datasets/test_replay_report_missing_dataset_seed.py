"""replay_report must not certify a bed for a record that carries no dataset_seed."""

from mlframe.data.datasets.replay import replay_report


def test_record_without_seed_is_unverified() -> None:
    """A record with no dataset_seed is listed as unverified rather than rebuilt at seed 0."""
    lines = replay_report([{"scenario": "some_scenario", "spec_hash": "abc"}])
    row = next(line for line in lines if line.startswith("some_scenario"))
    assert "unverified" in row
