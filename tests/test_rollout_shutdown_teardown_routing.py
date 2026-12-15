"""Persistent workers release environments without destroying their idle scene."""
from unittest.mock import patch

import pytest

from dex_scale.rollouts.base import Rollout


class _Rollout(Rollout):
    def __init__(self, tmp_path, config, preserve_simulation=False):
        self.config = config
        self.env = object()
        self.storage = None
        self.policy_manager = None
        self.slot_start = None
        self._shutdown_complete = False
        self.worker_id = 0
        self.heartbeat_file = tmp_path / "hb"
        self.policy = None
        self.local_scalar_aggregates = {}
        self.simulation_app = None
        self.preserve_simulation = preserve_simulation

    def create_environment(self):
        raise AssertionError("not under test")

    def create_policy_wrapper(self):
        raise AssertionError("not under test")

    def fill_buffer(self, slot_start, slot_count):
        raise AssertionError("not under test")


@pytest.mark.parametrize("config", [{"reuse_sim": True}, {"reuse_sim": False}, {}])
@pytest.mark.parametrize("persistent_worker", [False, True])
def test_shutdown_preserves_worker_simulation_regardless_of_incoming_mode(tmp_path, config, persistent_worker):
    agent = _Rollout(tmp_path, dict(config), preserve_simulation=persistent_worker)
    env = agent.env
    with (
        patch("dex_scale.utils.isaaclab_cleanup.force_clear_isaaclab_env", return_value={}) as fresh,
        patch("dex_scale.utils.sim_lifecycle.release_environment", create=True) as release,
        patch("dex_scale.utils.sim_lifecycle.clear_process_caches") as caches,
    ):
        agent.on_shutdown()

    if persistent_worker:
        release.assert_called_once_with(env)
        caches.assert_called_once_with()
        assert not fresh.called
    else:
        fresh.assert_called_once_with(env)
        assert not release.called and not caches.called
    assert agent.env is None
    assert agent._shutdown_complete


def test_environment_release_failure_does_not_claim_success_and_still_cleans_policy(tmp_path):
    agent = _Rollout(tmp_path, {"reuse_sim": False}, preserve_simulation=True)
    agent.local_scalar_aggregates["remaining"] = object()
    with patch("dex_scale.utils.sim_lifecycle.release_environment", create=True,
               side_effect=RuntimeError("release failed")):
        with pytest.raises(RuntimeError, match="release failed"):
            agent.on_shutdown()
    assert not agent._shutdown_complete
    assert agent.env is not None
    assert not agent.local_scalar_aggregates
