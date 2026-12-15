"""PPO target snapshots keep each shared-buffer sample's recurrent identity."""

from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import torch
from dex_rl.algos.ppo import PPO
from dex_rl.buffers import SlotBuffer
from dex_rl.collectors.local import LocalCollector
from dex_rl.core.step_runner import Step

from dex_scale.replay_buffers import BufferConfig, SharedSlotBuffer, SharedStorageConfig, StorageTensorSpec
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager
from tests._graph_fixtures import make_lstm_policy

pytestmark = pytest.mark.replay_buffer


class ObservationSequence:
    """Distinct rows with episode resets inside sequence windows."""

    def __init__(self) -> None:
        self.step_index = 0

    def observation(self) -> dict[str, torch.Tensor]:
        rows = torch.arange(18).reshape(3, 6)
        return {"obs": torch.sin(rows.float() * 0.37 + self.step_index * 0.61)}

    def reset(self) -> tuple[dict[str, torch.Tensor], dict]:
        self.step_index = 0
        return self.observation(), {}

    def step(self, action: torch.Tensor) -> tuple:
        self.step_index += 1
        done = (torch.arange(3) + self.step_index) % 5 == 0
        return self.observation(), -action.square().sum(-1), done, torch.zeros_like(done), {}


@pytest.mark.parametrize("seq_length", [1, 4])
@pytest.mark.parametrize("target_tau", [1.0, 0.5])
@pytest.mark.parametrize("surrogate", ["ppo_with_target", "decoupled"])
@pytest.mark.parametrize("learner_read", ["zero_copy", "copy_out"])
@pytest.mark.parametrize("shard,noncontiguous,shuffle", [(0, False, False), (1, True, True)])
def test_shared_target_matches_behavior_per_sample(
    monkeypatch: pytest.MonkeyPatch,
    seq_length: int,
    target_tau: float,
    surrogate: str,
    learner_read: str,
    shard: int,
    noncontiguous: bool,
    shuffle: bool,
) -> None:
    # Only replace CUDA completion: the allocator, leases, Batch transformations,
    # planner, recurrent policy and target snapshot machinery all remain real.
    monkeypatch.setattr(torch.cuda, "Event", lambda: Mock())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Mock())
    torch.manual_seed(721)
    horizon, environments, slots_per_shard = 8, 3, 12
    policy = make_lstm_policy(6, 3, num_envs=environments, lstm_units=8)
    cfg = {
        "num_envs": environments,
        "device": "cpu",
        "optimizer": {"type": "torch.optim.Adam", "lr": 0.0},
        "minibatch_size": 8,
        "num_epochs": 3,
        "seq_length": seq_length,
        "shuffle_data": shuffle,
        "policy_surrogate": surrogate,
        "target_tau": target_tau,
        "target_update_freq": 1,
        "surrogate_clip": "standard",
        "normalization": {
            "obs": {"enabled": False},
            "value": {"enabled": False},
            "advantage": {"enabled": False},
        },
    }
    if surrogate == "ppo_with_target":
        cfg["target_ratio_clip"] = 1.0
    else:
        cfg["behave_weight_threshold"] = 2.0
    algo = PPO(policy, None, cfg, rollout_horizon=horizon)
    specs = algo.tensor_specs()
    local = SlotBuffer(horizon, environments, device="cpu")
    local.create_from_specs(specs)
    collector = iter(
        LocalCollector(
            ObservationSequence(),
            algo.rollout_policy,
            local,
            rollout_horizon=horizon,
            num_envs=environments,
            seq_length=seq_length,
        )
    )

    names = {
        "obs": "observations",
        "action": "actions",
        "reward": "rewards",
        "done": "dones",
        "terminal_obs": "last_obs",
        "terminal_done": "last_dones",
    }
    payloads = [
        {"last_obs": torch.zeros(slots_per_shard, 6), "last_dones": torch.zeros(slots_per_shard, dtype=torch.bool)}
        for _ in range(2)
    ]
    extra_specs = []
    for spec in specs:
        name = names.get(spec.name, spec.name)
        if spec.time_steps:
            shape = (slots_per_shard, spec.time_steps, *spec.shape)
        elif spec.per_timestep:
            shape = (horizon, slots_per_shard, *spec.shape)
        else:
            shape = (slots_per_shard, *spec.shape)
        for payload in payloads:
            payload[name] = torch.zeros(shape, dtype=getattr(torch, spec.dtype))
        if name not in names.values():
            extra_specs.append(
                StorageTensorSpec(
                    name,
                    shape=(spec.time_steps, *spec.shape) if spec.time_steps else spec.shape,
                    dtype=spec.dtype,
                    per_timestep=spec.per_timestep and not spec.time_steps,
                )
            )

    replay = BufferConfig(learner_read=learner_read, round_slots=environments)
    config = SharedStorageConfig(
        buffer_name=f"target_identity_{uuid4().hex}",
        device="cpu",
        timesteps=horizon,
        max_num_slots=2 * slots_per_shard,
        input_shape=(6,),
        output_shape=(3,),
        extra_tensors=extra_specs,
        replay_buffer=replay,
        num_shards=2,
    )
    metadata = SharedMetadata(config.buffer_name, config.max_num_slots)
    manager = SlotManager(metadata, replay_buffer=replay, timesteps=horizon, num_shards=2)
    payload = payloads[shard]
    storage = SimpleNamespace(
        role="owner",
        config=config,
        device=torch.device("cpu"),
        shard_index=shard,
        num_shards=2,
        slots_per_shard=slots_per_shard,
        is_dict_obs=False,
        metadata=metadata,
        slot_manager=manager,
        scalar_contributions=lambda *args: 0,
        tensor_store=SimpleNamespace(
            get_all_tensors=lambda: payload,
            get_core_tensor=payload.__getitem__,
            get_extra_tensor=payload.__getitem__,
            get_extra_tensor_names=lambda: [spec.name for spec in extra_specs],
        ),
    )
    reader = SharedSlotBuffer(
        storage,
        slots=2 * environments,
        block=environments,
        specs=specs,
        obs_keys=["obs"],
        info_specs={},
    )
    try:
        algo.bind_buffer(reader)
        for claim in range(8):
            next(collector)
            start, count = manager.claim_slots(claim, environments, block=False)
            assert count == environments
            destination = payloads[start // slots_per_shard]
            columns = slice(start % slots_per_shard, start % slots_per_shard + count)
            with local.acquire() as batch:
                for spec in specs:
                    value = batch.data[spec.name]
                    tensor = destination[names.get(spec.name, spec.name)]
                    if spec.time_steps:
                        tensor[columns] = value.transpose(0, 1)
                    elif spec.per_timestep:
                        tensor[:, columns] = value
                    else:
                        tensor[columns] = value
            ready = claim % 2 == 0 if noncontiguous else claim % 4 < 2
            if ready:
                assert manager.mark_complete(start, count, worker_id=claim)

        observed = [0, 0, 0]
        original_context = algo.build_loss_context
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

        def check_context(batch: dict, bus: dict) -> dict:
            assert current_epoch is not None
            context = original_context(batch, bus)
            behavior = batch["log_prob"].reshape(-1)
            for key in ("log_prob_target", "log_prob_new"):
                torch.testing.assert_close(context[key].reshape(-1), behavior, atol=2e-6, rtol=2e-6)
            observed[current_epoch] += behavior.numel()
            return context

        monkeypatch.setattr(algo, "build_loss_context", check_context)
        with reader.acquire() as batch:
            assert batch.report.slot_indices.min() >= shard * slots_per_shard
            result = algo.train_on(batch)
        assert observed == [2 * environments * horizon] * 3
        assert result["clip_frac"] == pytest.approx(0.0)
        assert abs(result["approx_kl"]) < 1e-6
        assert not manager.table.lease.any()
    finally:
        collector.close()
        local.close()
        reader.close()
        metadata.close()
        metadata.unlink()
