"""Pending tail copies must finish before rollout tensor storage is cleared."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from dex_scale.rollouts.base import Rollout
from dex_scale.rollouts.dex_rl import DexRLRollout

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("copy_failure", [False, True])
def test_tail_cleanup_precedes_tensor_release_and_always_closes_host(copy_failure):
    events = []

    class TailRollout(DexRLRollout):
        def __init__(self):
            super().__init__({"task": "stub", "device": "cpu"})
            self.current_obs = torch.ones(2)
            self.rollout_policy = SimpleNamespace(networks=lambda: {"actor": object()})
            self.storage = SimpleNamespace(close=lambda: events.append("disconnect"))

        def _discard_pending_rollouts(self):
            assert self.current_obs is not None
            events.append("flush")
            if copy_failure:
                raise RuntimeError("copy failed")

    with (
        patch("dex_scale.utils.memory.release_module_tensors", side_effect=lambda _: events.append("release")),
        patch("dex_scale.utils.memory.zero_tensors_in"),
        patch("torch.cuda.is_available", return_value=False),
        patch.object(Rollout, "on_shutdown", side_effect=lambda: events.append("close")),
    ):
        TailRollout().on_shutdown()
    assert events == (["flush", "disconnect", "close"] if copy_failure
                      else ["flush", "disconnect", "release", "close"])


def test_rollout_tensor_cleanup_does_not_walk_into_environment_or_application():
    rollout = DexRLRollout({"task": "stub", "device": "cpu"})
    sim_tensor, app_tensor = torch.ones(3), torch.ones(4)
    sim = SimpleNamespace(visualizers=[SimpleNamespace(origin=sim_tensor)])
    rollout.env = SimpleNamespace(env=SimpleNamespace(sim=sim))
    rollout.simulation_app = SimpleNamespace(renderer=SimpleNamespace(state=app_tensor))
    owned = torch.ones(2)
    rollout.local_scalar_aggregates = {"reward": owned}
    with (
        patch.object(Rollout, "on_shutdown"),
        patch("torch.cuda.is_available", return_value=False),
    ):
        rollout.on_shutdown()
    assert sim_tensor.shape == (3,)
    assert app_tensor.shape == (4,)
    assert owned.shape == (2,)
    assert rollout.local_scalar_aggregates == {}
