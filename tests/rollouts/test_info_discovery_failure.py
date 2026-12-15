"""A collector whose discovery reset or step raises must not publish a partial env-info schema."""

import pytest
import torch

from dex_scale.rollouts.base import Rollout


class _RaisingEnv:
    def __init__(self, fail_on: str):
        self.fail_on = fail_on

    def reset(self):
        if self.fail_on == "reset":
            raise ValueError("Robot reset range cannot provide table clearance")

    def step(self, actions):
        if self.fail_on == "step":
            raise RuntimeError("step failed")
        return None, None, None, None, {"adr_num_increments": torch.zeros(1)}


class _ActionSpace:
    shape = (3,)


def _bare_rollout() -> Rollout:
    # Rollout is abstract; the discovery helper needs only config/device/worker_id.
    stub = type(
        "_StubRollout", (Rollout,), {name: (lambda self, *a, **k: None) for name in Rollout.__abstractmethods__}
    )
    rollout = stub.__new__(stub)
    rollout.config = {"envs_per_rollout": 2}
    rollout.device = "cpu"
    rollout.worker_id = 0
    return rollout


@pytest.mark.parametrize("fail_on", ["reset", "step"])
def test_discovery_failure_propagates(fail_on):
    rollout = _bare_rollout()
    with pytest.raises((ValueError, RuntimeError)):
        rollout._discover_info_tensor_specs(_RaisingEnv(fail_on), _ActionSpace())


def test_discovery_success_keeps_scalar_aggregates():
    rollout = _bare_rollout()
    specs = rollout._discover_info_tensor_specs(_RaisingEnv("none"), _ActionSpace())
    assert specs["adr_num_increments"]["is_scalar_aggregate"] is True
