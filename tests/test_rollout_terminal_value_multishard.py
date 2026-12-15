"""The rollout's terminal_value guard asks the shard-aware storage, not the writer's local store.

A writer spanning several learner shards keeps every payload handle in
``SharedGPUStorage.shard_tensors``; its own ``TensorStore`` is never attached and
lists no tensors. Gating the horizon-end ``terminal_value`` write on that store
skipped the write whenever ``num_shards >= 2``, so every learner rank bootstrapped
GAE from zeros (Ant 1r2l: reward 1487 vs 6599 at update 300).
"""
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from dex_rl.core.rollout_policy import RolloutPolicy

from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.replay_buffers.config import SharedStorageConfig
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
from dex_scale.replay_buffers.tensor_store import StorageTensorSpec, TensorStore

pytestmark = pytest.mark.replay_buffer

T, N, SHARDS = 3, 8, 2  # 4 slots per shard; one claim of N slots spans both
BOOTSTRAP = 0.5
EXTRAS = [
    StorageTensorSpec("log_prob", ()), StorageTensorSpec("value", ()), StorageTensorSpec("truncated", ()),
    StorageTensorSpec("terminated", (), dtype="bool"),
    StorageTensorSpec("terminal_value", (), per_timestep=False),
]


def _multishard_writer() -> SharedGPUStorage:
    """A writer over two CPU shards, laid out the way SharedGPUStorage attaches one:
    per-shard tensors in ``shard_tensors``, its own TensorStore left unattached."""
    cfg = SharedStorageConfig(
        timesteps=T,
        max_num_slots=N,
        input_shape=(2,),
        output_shape=(1,),
        device="cpu",
        extra_tensors=EXTRAS,
        use_separate_process=False,
        num_shards=SHARDS,
        shard_index=0,
    )
    storage = object.__new__(SharedGPUStorage)
    storage.config, storage.role, storage.verbose = cfg, "writer", False
    storage.device = torch.device("cpu")
    storage.num_shards, storage.shard_index = SHARDS, 0
    storage.total_slots, storage.slots_per_shard = N, N // SHARDS
    storage.shard_devices = ["cpu"] * SHARDS
    storage.tensor_store = TensorStore(cfg.buffer_name, T, N // SHARDS, device="cpu", create=False)
    storage.shard_tensors = []
    for shard in range(SHARDS):
        store = TensorStore(f"{cfg.buffer_name}_shard{shard}", T, N // SHARDS, device="cpu", create=True)
        store.create_core_tensors(cfg.input_shape, cfg.output_shape)
        store.create_extra_tensors(EXTRAS)
        storage.shard_tensors.append(store.get_all_tensors())
    storage.slot_manager = SimpleNamespace(touch_slots=lambda *_: None)
    storage.metadata = SimpleNamespace(is_shutdown_requested=lambda: False)
    storage.obs_shape_metadata, storage.is_dict_obs = None, False
    storage.p2p_processes, storage._logged_local_direct = {}, False
    storage.writer_slot_start = storage.writer_worker_id = storage.writer_claim = None
    storage._claim_lost_logged, storage._last_slot_touch, storage._closed = False, float("inf"), False
    return storage


class _Policy(RolloutPolicy):
    action_chunk_size = 1
    decision_horizon = T
    decision_seq_length = 1
    decision_snapshot_stride = 1
    discount = None
    critic = None
    reward_statistics = None

    def __init__(self) -> None:
        self._last_obs = {}
        self.aux_target_shapes = {}
        self.policy = SimpleNamespace(
            predict_bus_specs={"action": SimpleNamespace(shape=(1,))},
            is_recurrent=False,
        )

    def snapshot_rnn_state(self) -> None:
        pass

    def capture_rnn_state(self) -> dict:
        return {}

    def observe_step(self, info) -> None:
        pass

    def transform_obs(self, obs):
        return obs

    def act(self, obs, critic_obs=None):
        self._last_obs = obs
        return SimpleNamespace(action=torch.ones(N, 1), log_prob=torch.zeros(N), value=torch.ones(N), extras={})

    def reset(self, dones) -> None:
        pass

    def estimate_value(self, obs, critic_obs):
        return torch.full((N,), BOOTSTRAP)


class _Env:
    critic_obs = None

    def step(self, action):
        done = torch.zeros(N, dtype=torch.bool)
        return {"obs": torch.ones(N, 2)}, torch.ones(N), done, done.clone(), {}


def _rollout(storage: SharedGPUStorage) -> DexRLRollout:
    rollout = object.__new__(DexRLRollout)
    rollout._chunk_executor = None
    rollout._collection_info = {}
    rollout.storage, rollout.device = storage, torch.device("cpu")
    rollout.env, rollout.rollout_policy = _Env(), _Policy()
    rollout._exp = SimpleNamespace(
        policy={"obs_keys": ["obs"]},
        algo_cfg={"seq_length": T},
        rollout_horizon=T,
    )
    rollout.current_obs = {"obs": torch.zeros(N, 2)}
    rollout.dones = torch.ones(N, dtype=torch.bool)
    rollout._prev_dones = rollout.dones.clone()
    rollout._ep_return, rollout._ep_steps = torch.zeros(N), torch.zeros(N)
    rollout._rnn_state_keys, rollout._rnn_history, rollout._last_info = set(), {}, None
    rollout._pending_rollouts, rollout.info_tensor_specs = [], {}
    rollout.local_scalar_aggregates = defaultdict(lambda: torch.zeros(T))
    return rollout


def test_multishard_writer_lists_extras_only_through_the_shard_aware_query() -> None:
    storage = _multishard_writer()
    assert "terminal_value" in storage.extra_tensor_names()
    # The writer's own store is unattached; it refuses to answer instead of listing nothing.
    with pytest.raises(RuntimeError, match="not attached"):
        storage.tensor_store.get_extra_tensor_names()


def test_horizon_end_writes_terminal_value_into_every_shard() -> None:
    storage = _multishard_writer()
    _rollout(storage).fill_buffer(0, N)
    for shard, tensors in enumerate(storage.shard_tensors):
        assert torch.equal(tensors["terminal_value"], torch.full((N // SHARDS,), BOOTSTRAP)), \
            f"shard {shard} terminal_value = {tensors['terminal_value'].tolist()}"
        assert torch.equal(tensors["value"], torch.ones(T, N // SHARDS)), "per-step extras still land"
        assert torch.equal(tensors["last_obs"], torch.ones(N // SHARDS, 2)), "the boundary obs still lands"
