"""Target-policy likelihoods retain sample identity across local and shared reads.

Payloads and CUDA completion are represented on CPU; the shared metadata, slot
selection, storage layout, Batch views, recurrent policy and PPO update are real.
"""

import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import torch
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.core.buffer import Batch
from dex_rl.core.step_runner import Step
from dex_rl.core.types import TensorSpec, is_rnn_state_key

from dex_scale.replay_buffers import BufferConfig, SharedSlotBuffer, SharedStorageConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.tensor_store import StorageTensorSpec, TensorStore

sys.path.insert(0, str(Path(__file__).parent))
from _graph_fixtures import make_lstm_policy  # noqa: E402

pytestmark = pytest.mark.replay_buffer


@pytest.mark.parametrize("read_mode", ["zero_copy", "copy_out"])
def test_one_epoch_shared_batch_updates_action_head(read_mode: str) -> None:
    """A single on-policy minibatch still updates the actor through shared reads."""
    torch.manual_seed(29)
    local = SlotBuffer(T, ENVS, capacity_slots=ENVS * ROUNDS, batch_slots=ENVS * ROUNDS)
    policy = make_lstm_policy(OBS, ACTIONS, num_envs=ENVS, lstm_units=8)
    algo = PPO(policy, local, {
        "obs_shape": (OBS,), "action_shape": (ACTIONS,), "num_envs": ENVS,
        "device": "cpu", "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "minibatch_size": T * ENVS * ROUNDS, "num_epochs": 1, "seq_length": T,
        "policy_surrogate": "ppo",
        "normalization": {"obs": {"enabled": False}, "value": {"enabled": False},
                          "advantage": {"enabled": True, "scope": "minibatch"}},
    })
    _collect(algo, local)
    before = [parameter.detach().clone() for parameter in policy.action_head.parameters()]
    try:
        with local.acquire() as source:
            with _shared_batch(source, algo.tensor_specs("default"), read_mode) as (batch, _):
                algo.train_on(batch)
        assert any(not torch.equal(old, new) for old, new in zip(before, policy.action_head.parameters(), strict=True))
    finally:
        local.close()

T, ENVS, ROUNDS, OBS, ACTIONS = 6, 4, 3, 5, 2


@pytest.fixture(autouse=True)
def cpu_completion(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    # CPU copies have completed before a lease is released.
    monkeypatch.setattr(torch.cuda, "Event", lambda: Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Mock())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    # This harness creates CPU tensors, so teardown has no CUDA IPC tickets.
    monkeypatch.setattr(torch.cuda, "ipc_collect", lambda: None)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _collect(algo: PPO, buffer: SlotBuffer) -> None:
    rollout = algo.rollout_policy
    # Distinct nonzero starting states make missing/permuted initials observable.
    for _ in range(3):
        rollout.act({"obs": torch.randn(ENVS, OBS)})
    done = torch.zeros(ENVS, dtype=torch.bool)
    for round_index in range(ROUNDS):
        handle = buffer.begin_rollout(policy_version=round_index)
        for step in range(T):
            if step % algo.seq_length == 0:
                rollout.snapshot_rnn_state()
                for name, state in rollout.capture_rnn_state().items():
                    buffer.add_state_snapshot(handle, name, state)
            observation = torch.randn(ENVS, OBS) + round_index
            record = rollout.act({"obs": observation})
            fields = {
                "obs": observation,
                "action": record.action,
                "log_prob": record.log_prob,
                "value": record.value,
                "reward": torch.randn(ENVS),
                "done": done,
                "truncated": torch.zeros(ENVS),
                **{key: value for key, value in record.extras.items() if not is_rnn_state_key(key)},
            }
            buffer.add_timestep(handle, **fields)
            done = torch.zeros(ENVS, dtype=torch.bool)
            done[(step + round_index) % ENVS] = step == 2
            algo.policy.reset(done)
        buffer.set_batch_tensor(handle, "terminal_value", torch.zeros(ENVS))
        buffer.set_batch_tensor(handle, "terminal_done", torch.zeros(ENVS, dtype=torch.bool))
        buffer.end_rollout(handle)


@contextmanager
def _shared_batch(source: Batch, specs: list[TensorSpec], read_mode: str) -> Iterator[tuple[Batch, SlotManager]]:
    # Read rank 1 to exercise global-to-shard addressing. copy_out additionally
    # selects three blocks separated by an unavailable block.
    per_shard = ENVS * 4
    local_blocks = [1, 2, 3] if read_mode == "zero_copy" else [0, 2, 3]
    local_slots = np.concatenate([np.arange(block * ENVS, (block + 1) * ENVS) for block in local_blocks])
    global_slots = local_slots + per_shard
    replay = BufferConfig(learner_read=read_mode, round_slots=ENVS)
    name = f"ppo_target_cpu_{uuid4().hex}"
    wire_names = {
        "obs": "observations",
        "action": "actions",
        "reward": "rewards",
        "done": "dones",
        "terminal_done": "last_dones",
    }
    extras = []
    for spec in specs:
        if spec.name in wire_names:
            continue
        extras.append(
            StorageTensorSpec(
                spec.name,
                shape=(spec.time_steps, *spec.shape) if spec.time_steps else spec.shape,
                dtype=spec.dtype,
                per_timestep=spec.per_timestep and not spec.time_steps,
            )
        )
    config = SharedStorageConfig(
        buffer_name=name,
        device="cpu",
        timesteps=T,
        max_num_slots=per_shard * 2,
        shard_index=1,
        num_shards=2,
        input_shape=(OBS,),
        output_shape=(ACTIONS,),
        replay_buffer=replay,
        extra_tensors=extras,
    )
    metadata = SharedMetadata(name, config.max_num_slots)
    manager = SlotManager(metadata, replay_buffer=replay, timesteps=T, num_shards=2, slots_per_shard=per_shard)
    store = TensorStore(name, T, per_shard, device="cpu")
    store.create_core_tensors((OBS,), (ACTIONS,))
    store.create_extra_tensors(extras)
    for spec in specs:
        destination = store.get_all_tensors()[wire_names.get(spec.name, spec.name)]
        value = source.data[spec.name]
        if spec.time_steps:
            destination[local_slots] = value.transpose(0, 1)
        elif spec.per_timestep:
            destination[:, local_slots] = value
        else:
            destination[local_slots] = value
    storage = SimpleNamespace(
        role="owner",
        config=config,
        device=torch.device("cpu"),
        shard_index=1,
        num_shards=2,
        slots_per_shard=per_shard,
        is_dict_obs=False,
        metadata=metadata,
        slot_manager=manager,
        tensor_store=store,
        scalar_contributions=lambda shard_idx=0: 0,
    )
    reader = SharedSlotBuffer(storage, slots=source.N, block=ENVS, specs=specs, obs_keys=["obs"], info_specs={})
    reader.create_from_specs(specs)
    with metadata:
        for block in local_blocks:
            slots = np.arange(block * ENVS, (block + 1) * ENVS) + per_shard
            manager.table.claim(slots, policy_version=0)
            manager.table.complete(slots)
    try:
        with reader.acquire() as batch:
            np.testing.assert_array_equal(batch.slots, global_slots)
            if read_mode == "zero_copy":
                assert manager.table.lease[global_slots].sum() == source.N
            else:
                assert manager.table.lease[global_slots].sum() == 0
            yield batch, manager
    finally:
        reader.close()
        store.close()
        metadata.close()
        metadata.unlink()


@pytest.mark.parametrize("read_mode", ["local", "zero_copy", "copy_out"])
@pytest.mark.parametrize("seq_length,shuffle", [(1, False), (1, True), (2, True), (6, True)])
@pytest.mark.parametrize(
    "surrogate,tau",
    [("ppo_with_target", 1.0), ("ppo_with_target", 0.95), ("decoupled", 1.0), ("decoupled", 0.9)],
)
def test_target_equals_behavior_for_every_shared_sample(
    monkeypatch: pytest.MonkeyPatch,
    read_mode: str,
    seq_length: int,
    shuffle: bool,
    surrogate: str,
    tau: float,
) -> None:
    torch.manual_seed(29)
    local = SlotBuffer(T, ENVS, capacity_slots=ENVS * ROUNDS, batch_slots=ENVS * ROUNDS)
    policy = make_lstm_policy(OBS, ACTIONS, num_envs=ENVS, lstm_units=8)
    algo = PPO(
        policy,
        local,
        {
            "obs_shape": (OBS,),
            "action_shape": (ACTIONS,),
            "num_envs": ENVS,
            "device": "cpu",
            "optimizer": {"type": "torch.optim.Adam", "lr": 0.0},
            "minibatch_size": 12,
            "num_epochs": 3,
            "seq_length": seq_length,
            "shuffle_data": shuffle,
            "normalization": {
                "obs": {"enabled": False},
                "value": {"enabled": False},
                "advantage": {"enabled": False},
            },
            "policy_surrogate": surrogate,
            "target_tau": tau,
            "target_update_freq": 1,
            "surrogate_clip": "standard",
            "target_ratio_clip": 1.0,
            "behave_weight_threshold": 2.0,
        },
    )
    _collect(algo, local)
    original = algo.build_loss_context
    original_before_step = algo._before_policy_step
    current_epoch = None

    def record_schedule(
        run: Callable[[Step, dict[str, torch.Tensor]], dict[str, torch.Tensor]],
        idx: torch.Tensor,
        epoch: int,
        inputs: dict[str, torch.Tensor],
    ) -> None:
        nonlocal current_epoch
        current_epoch = epoch
        original_before_step(run, idx, epoch, inputs)

    monkeypatch.setattr(algo, "_before_policy_step", record_schedule)
    checked = []

    def inspect_context(batch: dict, bus: dict) -> dict:
        assert current_epoch is not None
        context = original(batch, bus)
        torch.testing.assert_close(context["log_prob_target"], context["log_prob_behavior"], atol=3e-6, rtol=3e-6)
        checked.append((current_epoch, context["log_prob_target"].numel()))
        return context

    monkeypatch.setattr(algo, "build_loss_context", inspect_context)
    try:
        with local.acquire() as source:
            assert source.data["_rnn_actor_0"].abs().max() > 0
            if read_mode == "local":
                algo.train_on(source)
            else:
                with _shared_batch(source, algo.tensor_specs("default"), read_mode) as (batch, manager):
                    for spec in algo.tensor_specs("default"):
                        torch.testing.assert_close(batch.data[spec.name], source.data[spec.name])
                    algo.train_on(batch)
                    if read_mode == "zero_copy":
                        assert manager.table.lease.sum() == source.N
        for epoch in range(3):
            assert sum(count for ep, count in checked if ep == epoch) == T * ENVS * ROUNDS
    finally:
        local.close()
