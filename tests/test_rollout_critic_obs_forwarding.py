"""A Q critic needs privileged observations even without a rollout value critic."""

from types import SimpleNamespace

import pytest
import torch
from dex_rl.core.rollout_policy import RolloutPolicy

from dex_scale.rollouts.dex_rl import DexRLRollout

pytestmark = pytest.mark.replay_buffer


class ActReached(Exception):
    """Stop before touching a simulator or replay allocation."""


class ActorOnly(RolloutPolicy):
    action_chunk_size = 1
    decision_horizon = 1
    decision_seq_length = 1
    decision_snapshot_stride = 1
    discount = None
    critic = None

    def __init__(self, expected: torch.Tensor) -> None:
        self.expected = expected
        self.aux_target_shapes = {}
        self.policy = SimpleNamespace(
            predict_bus_specs={"action": SimpleNamespace(shape=(1, 2))},
            is_recurrent=False,
        )

    def snapshot_rnn_state(self) -> None:
        pass

    def capture_rnn_state(self) -> dict[str, torch.Tensor]:
        return {}

    def observe_step(self, info: dict | None) -> None:
        pass

    def act(self, obs: dict[str, torch.Tensor], critic_obs: torch.Tensor | None) -> None:
        assert critic_obs is self.expected
        raise ActReached


class RolloutProbe(DexRLRollout):
    def __init__(self, privileged: torch.Tensor) -> None:
        self.storage = SimpleNamespace(
            config=SimpleNamespace(timesteps=1),
            is_dict_obs=False,
            extra_tensor_names=lambda: [],
            is_shutdown_requested=lambda: False,
        )
        self._chunk_executor = None
        self.current_obs = {"obs": torch.ones(2, 3)}
        self.env = SimpleNamespace(critic_obs=privileged)
        self.rollout_policy = ActorOnly(privileged)
        self._exp = SimpleNamespace(
            policy={"obs_keys": ["obs"]},
            algo_cfg={},
            rollout_horizon=1,
        )
        self._rnn_state_keys = set()
        self._rnn_history = {}
        self._last_info = None


def test_actor_only_rollout_forwards_privileged_observations() -> None:
    rollout = RolloutProbe(torch.ones(2, 7))
    with pytest.raises(ActReached):
        rollout.fill_buffer(0, 2)


def test_deferred_peer_copy_owns_critic_input_before_environment_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage

    storage = SharedGPUStorage.__new__(SharedGPUStorage)
    storage.config = SimpleNamespace(timesteps=1)
    critic = torch.full((2, 7), 5.0)
    destinations = {"observations": torch.zeros(1, 2, 3), "dones": torch.zeros(1, 2, dtype=torch.bool)}
    queued = {}
    peer = SimpleNamespace(submit_copy=lambda *args: queued.update(args[-1]))
    monkeypatch.setattr(storage, "_claim_still_held", lambda *_: True)
    monkeypatch.setattr(storage, "_touch_if_due", lambda *_: None)
    monkeypatch.setattr(storage, "_shard_segments", lambda *_: [(0, 0, 2)])
    monkeypatch.setattr(storage, "_route_via_p2p", lambda *_: True)
    monkeypatch.setattr(storage, "_get_or_create_p2p", lambda *_: peer)
    monkeypatch.setattr(storage, "_get_shard_core_tensor", lambda _, name: destinations[name])
    monkeypatch.setattr(storage, "_get_shard_extra_tensor", lambda *_: torch.zeros(1, 2, 7))
    monkeypatch.setattr(storage, "extra_tensor_names", lambda: ["critic_obs"])

    storage.add_pre_step(
        0,
        2,
        0,
        torch.zeros(2, dtype=torch.bool),
        observations=torch.ones(2, 3),
        critic_obs=critic,
    )
    critic.fill_(99)
    torch.testing.assert_close(queued["critic_obs"], torch.full((2, 7), 5.0))
