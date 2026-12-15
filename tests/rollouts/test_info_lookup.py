"""Flattened diagnostic names preserve literal slashes in either dictionary key."""

from types import SimpleNamespace

import pytest
import torch

from dex_scale.rollouts.base import Rollout, _info_value


def _rollout(num_envs: int) -> Rollout:
    stub = type(
        "_InfoRollout",
        (Rollout,),
        {name: (lambda self, *args, **kwargs: None) for name in Rollout.__abstractmethods__},
    )
    rollout = stub.__new__(stub)
    rollout.config = {"envs_per_rollout": num_envs}
    rollout.device = "cpu"
    rollout.worker_id = 0
    return rollout


@pytest.mark.parametrize("num_envs", [1, 2])
@pytest.mark.parametrize("kind", ["python", "scalar", "vector"])
@pytest.mark.parametrize("layout", ["flat", "child_slash", "parent_slash", "both_slash"])
def test_discovery_and_runtime_preserve_slash_keys(num_envs: int, kind: str, layout: str) -> None:
    if kind == "python":
        value = 3.0
    elif kind == "scalar":
        value = torch.tensor(3.0)
    else:
        value = torch.arange(num_envs, dtype=torch.float32)
    if layout == "flat":
        key, infos = "metrics/task/reward", {"metrics/task/reward": value}
    elif layout == "child_slash":
        key, infos = "metrics/task/reward", {"metrics": {"task/reward": value}}
    elif layout == "parent_slash":
        key, infos = "metrics/task/reward", {"metrics/task": {"reward": value}}
    else:
        key, infos = "metrics/task/reward/raw", {"metrics/task": {"reward/raw": value}}
    env = SimpleNamespace(reset=lambda: None, step=lambda actions: (None, None, None, infos))
    rollout = _rollout(num_envs)
    specs = rollout._discover_info_tensor_specs(env, SimpleNamespace(shape=(2,)))
    assert specs == {
        key: {
            "shape": (),
            "dtype": "float32",
            "is_scalar_aggregate": kind != "vector",
        }
    }
    stored = rollout._extract_info_for_buffer(infos, specs)
    expected = torch.as_tensor(value).expand(num_envs)
    assert set(stored) == {f"info_{key}"}
    torch.testing.assert_close(stored[f"info_{key}"], expected)


def test_flat_value_takes_precedence_over_ambiguous_nested_paths() -> None:
    flat = torch.tensor([3.0, 4.0])
    infos = {
        "metrics/task/reward": flat,
        "metrics": {"task/reward": torch.tensor([1.0, 2.0])},
        "metrics/task": {"reward": torch.tensor([5.0, 6.0])},
    }
    assert _info_value(infos, "metrics/task/reward") is flat
    specs = {"metrics/task/reward": {"is_scalar_aggregate": False}}
    assert _rollout(2)._extract_info_for_buffer(infos, specs)["info_metrics/task/reward"] is flat


def test_nested_lookup_continues_past_parent_without_matching_child() -> None:
    expected = torch.tensor([1.0, 2.0])
    infos = {"metrics": {"other": 0.0}, "metrics/task": {"reward": expected}}
    assert _info_value(infos, "metrics/task/reward") is expected


def test_missing_nested_key_stays_absent() -> None:
    infos = {"metrics": {"other": 0.0}, "metrics/task": {"reward": 1.0}}
    assert _info_value(infos, "metrics/task/missing") is None
    specs = {"metrics/task/missing": {"is_scalar_aggregate": True}}
    assert _rollout(2)._extract_info_for_buffer(infos, specs) == {}
