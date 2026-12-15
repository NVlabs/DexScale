"""Dashboard reward is the latest completed-episode observation, including zero."""

import json
from pathlib import Path

import pytest

from dex_scale.utils.metrics_utils import write_metrics_file


def _read(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "run" / "metrics.json").read_text())


@pytest.mark.parametrize("key", ["episode_reward", "Env/ep_rew_mean"])
def test_reward_remains_visible_between_episode_completions(tmp_path: Path, key: str) -> None:
    write_metrics_file(str(tmp_path), "run", 4, 100, {key: 7.5})
    observed = _read(tmp_path)
    write_metrics_file(str(tmp_path), "run", 5, 100, {})
    latest = _read(tmp_path)
    assert latest["reward"] == 7.5
    assert latest["reward_iteration"] == 4
    assert latest["reward_timestamp"] == observed["reward_timestamp"]
    write_metrics_file(str(tmp_path), "run", 6, 100, {key: 0.0})
    assert _read(tmp_path)["reward"] == 0.0
    assert _read(tmp_path)["reward_iteration"] == 6


def test_reward_stays_unknown_before_completion_and_after_fresh_start(tmp_path: Path) -> None:
    write_metrics_file(str(tmp_path), "run", 0, 100, {})
    assert _read(tmp_path)["reward"] is None
    assert _read(tmp_path)["reward_iteration"] is None
    write_metrics_file(str(tmp_path), "run", 10, 100, {"episode_reward": 2.0})
    write_metrics_file(str(tmp_path), "run", 0, 100, {})
    assert _read(tmp_path)["reward"] is None


def test_raw_zero_takes_precedence_over_other_reward_spelling(tmp_path: Path) -> None:
    write_metrics_file(str(tmp_path), "run", 0, 1, {"episode_reward": 0.0, "Env/ep_rew_mean": 3.0})
    assert _read(tmp_path)["reward"] == 0.0


@pytest.mark.parametrize("invalid", [None, True, "7.5"])
def test_invalid_reward_is_not_reported_as_a_current_or_retained_observation(tmp_path: Path, invalid) -> None:
    write_metrics_file(str(tmp_path), "run", 1, 10, {"episode_reward": 7.5})
    write_metrics_file(str(tmp_path), "run", 2, 10, {"episode_reward": invalid})
    assert _read(tmp_path)["reward"] is None
    assert _read(tmp_path)["reward_iteration"] is None


def test_reward_writing_does_not_read_a_device_scalar(tmp_path: Path) -> None:
    class DeviceValue:
        def __float__(self):
            raise AssertionError("must not synchronize a device value")

    write_metrics_file(str(tmp_path), "run", 1, 10, {"episode_reward": DeviceValue()})
    assert _read(tmp_path)["reward"] is None


@pytest.mark.parametrize('key', ['episode_reward', 'Env/ep_rew_mean'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_reward_remains_explicit_until_a_new_observation(tmp_path, key, value):
    write_metrics_file(str(tmp_path), 'run', 1, 10, {key: 7.5})
    write_metrics_file(str(tmp_path), 'run', 2, 10, {key: value})
    failed = _read(tmp_path)
    assert failed['reward'] is None
    assert failed['reward_nonfinite'] is True
    assert failed['reward_iteration'] == 2
    write_metrics_file(str(tmp_path), 'run', 3, 10, {})
    absent = _read(tmp_path)
    assert absent['reward_nonfinite'] is True
    assert absent['reward_timestamp'] == failed['reward_timestamp']
    write_metrics_file(str(tmp_path), 'run', 4, 10, {key: 0.0})
    assert _read(tmp_path)['reward_nonfinite'] is False
    assert _read(tmp_path)['reward'] == 0.0
