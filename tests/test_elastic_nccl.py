"""Real NCCL membership changes, PPO updates and persistent replay ownership.

Run with DEX_SCALE_TEST_NCCL pointing to NCCL >= 2.29 and two available GPUs.
The parent supervises every process with a deadline; a collective hang fails the
test and reaps its children instead of leaving a background learner running.
"""

from __future__ import annotations

import gc
import io
import multiprocessing as mp
import os
import traceback
import weakref
from datetime import timedelta
from multiprocessing.connection import Connection
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock, patch
from uuid import uuid4

import psutil
import pytest
import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from dex_scale.elastic.membership import LearnerMembership
    from dex_scale.elastic.topology import ResizePlan


def _apply_membership(membership: LearnerMembership, plan: ResizePlan) -> bool:
    """Assert persistence against actual DDP rebuilds and checkpoint restoration."""
    from dex_rl.utils.distributed import unwrap_ddp

    algo = membership.algorithm
    wrapped_policy = algo.policy
    old_wrapper = (
        weakref.ref(wrapped_policy) if isinstance(wrapped_policy, torch.nn.parallel.DistributedDataParallel) else None
    )
    policy = unwrap_ddp(wrapped_policy)
    optimizers = algo.optimizers()
    parameters = [
        (p, p.data_ptr()) for opt in optimizers.values() for group in opt.param_groups for p in group["params"]
    ]
    state_tensors = [
        (value, value.data_ptr())
        for opt in optimizers.values()
        for state in opt.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    ]
    joining = bool(plan.before.learners) and any(p.worker_id == membership.collectives.worker_id for p in plan.joining)
    with patch.object(algo, "restore_checkpoint", wraps=algo.restore_checkpoint) as restore:
        admitted = membership.apply(plan)
    if joining:
        restore.assert_called_once()
    else:
        restore.assert_not_called()
    assert unwrap_ddp(algo.policy) is policy
    current_optimizers = algo.optimizers()
    assert current_optimizers.keys() == optimizers.keys()
    assert all(current_optimizers[name] is opt for name, opt in optimizers.items())
    current_parameters = [
        p for opt in current_optimizers.values() for group in opt.param_groups for p in group["params"]
    ]
    assert [(id(p), p.data_ptr()) for p in current_parameters] == [(id(p), pointer) for p, pointer in parameters]
    if not joining:
        current_state = [
            value
            for opt in current_optimizers.values()
            for state in opt.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        ]
        assert [(id(value), value.data_ptr()) for value in current_state] == [
            (id(value), pointer) for value, pointer in state_tensors
        ]
    if admitted and len(plan.after.learners) > 1:
        assert isinstance(algo.policy, torch.nn.parallel.DistributedDataParallel)
        assert algo.policy is not wrapped_policy
    if admitted and old_wrapper is not None:
        del wrapped_policy
        gc.collect()
        assert old_wrapper() is None, "A previous DDP wrapper survived membership replacement"
    return admitted


def _policy_config() -> dict:
    return {
        "obs_keys": ["obs"],
        "obs_specs": {"obs": {"shape": [4], "dtype": "float32"}},
        "graph": {
            "encoder": {
                "type": "MLPEncoderBlock",
                "interlayer_norm": False,
                "first_activation": None,
                "inputs": ["obs"],
                "outputs": {"embedding": "emb"},
                "input_dim": 4,
                "hidden_dims": [8],
                "activation": "elu",
            },
            "action_head": {
                "type": "GaussianActionHeadBlock",
                "inputs": {"emb": "emb", "action": "action"},
                "outputs": {"loc": "loc", "scale": "scale", "log_prob": "log_prob", "entropy": "entropy"},
                "predict_inputs": {"emb": "emb"},
                "predict_outputs": {
                    "loc": "loc",
                    "scale": "scale",
                    "action": "action",
                    "log_prob": "log_prob",
                    "entropy": "entropy",
                },
                "input_dim": 8,
                "action_dim": 2,
                "log_std_init": 0.0,
                "mean_activation": "none",
                "sigma_mode": "free",
                "log_std_bounds": [float("-inf"), float("inf")],
                "squash": "none",
                "sampling_mode": "icdf",
            },
            "value_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "emb"},
                "outputs": {"value": "value"},
                "input_dim": 8,
            },
        },
    }


def _build_ppo(device: str):
    import dex_rl.nn  # noqa: F401
    from dex_rl.algos.ppo import PPO
    from dex_rl.buffers import SlotBuffer
    from dex_rl.models.policies.composed import ComposedPolicy
    from dex_rl.utils.distributed import DistributedContext
    from dex_rl.utils.running_norm import RunningNorm

    torch.manual_seed(13)
    policy = ComposedPolicy(_policy_config(), num_envs=8).to(device)
    buffer = SlotBuffer(horizon=2, slots_per_round=8, device=device)
    ctx = DistributedContext(device=device)
    algo = PPO(
        policy,
        buffer,
        {
            "obs_shape": (4,),
            "action_shape": (2,),
            "num_envs": 8,
            "device": device,
            "minibatch_size": 16,
            "num_epochs": 1,
            "shuffle_data": False,
            "optimizer": {"type": "torch.optim.Adam", "lr": 3e-4},
            "lr_scheduler": {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler", "num_updates": 20},
            "normalization": {
                "obs": {"enabled": False},
                "value": {"enabled": False},
                "reward": {"enabled": False},
                "advantage": {"enabled": True, "scope": "rollout", "cross_rank": True},
            },
        },
        rollout_horizon=2,
        dist_ctx=ctx,
    )
    # Keep the parity objective independent of per-minibatch whitening while
    # exercising Algorithm's real checkpoint/merge/rebase ownership of norms.
    algo.policy.add_module("membership_stats", RunningNorm(4).to(device))
    return algo


def _off_policy_config(objective: str) -> tuple[dict, dict, dict]:
    policy_cfg = _policy_config()
    del policy_cfg["graph"]["value_head"]
    head = policy_cfg["graph"]["action_head"]
    head["predict_outputs"]["mode"] = "mode"
    head.update({"log_std_bounds": [-5.0, 2.0], "action_bounds": [-1.0, 1.0]})
    if objective == "sac":
        head.update({"sigma_mode": "predicted_diagonal", "squash": "tanh"})
    elif objective == "td3":
        head.update({"sigma_mode": "fixed", "fixed_sigma": 0.1, "squash": "truncated", "tanh_loc": True})
    else:
        raise ValueError(objective)
    optimizer = {"type": "torch.optim.Adam", "lr": 3e-4}
    schedule = {"type": "dex_rl.utils.lr_scheduler.LinearLRScheduler", "num_updates": 20}
    replay = {"retention": "RecycleOldest", "min_complete_slots": 1}
    cfg = {
        "policy_loss": objective,
        "actor_q_reduction": "min" if objective == "sac" else "first",
        "obs_shape": (4,),
        "action_shape": (2,),
        "num_envs": 4,
        "n_step": 1,
        "batch_size": 16,
        "gradient_steps": 2,
        "policy_delay": 1 if objective == "sac" else 2,
        "optimizer": optimizer,
        "lr_scheduler": schedule,
        "replay": replay,
        "target": {
            "tau": 0.05,
            "update_freq": 1,
            "reduction": "min",
            "policy_source": "live" if objective == "sac" else "lagged",
            "action_noise": None if objective == "sac" else {"std": 0.2, "clip": 0.5},
        },
        "entropy": {
            "enabled": True,
            "tune": True,
            "init_alpha": 0.2,
            "target_entropy": None,
            "n_step_correction": "none",
            "alpha_max": None,
            "optimizer": optimizer,
        }
        if objective == "sac"
        else {"enabled": False},
        "normalization": {"obs": {"enabled": True, "clip": 5.0}, "reward": {"enabled": False}},
    }
    if objective == "td3":
        cfg["actor_action"] = "mode"
    q_critic_cfg = {
        "num_critics": 2,
        "optimizer": optimizer,
        "lr_scheduler": schedule,
        "shared_trunk": {"block": "encoder", "output": "emb", "detach": True},
        "graph": {
            "fuse": {"type": "ConcatBlock", "inputs": ["emb", "action"], "outputs": ["q_in"]},
            "encoder": {
                "type": "MLPEncoderBlock",
                "interlayer_norm": False,
                "first_activation": None,
                "inputs": ["q_in"],
                "outputs": {"embedding": "q_emb"},
                "input_dim": 10,
                "hidden_dims": [8],
                "activation": "elu",
            },
            "q_head": {
                "type": "LinearValueHeadBlock",
                "inputs": {"emb": "q_emb"},
                "outputs": {"value": "value"},
                "input_dim": 8,
            },
        },
    }
    return policy_cfg, cfg, q_critic_cfg


def _build_off_policy(device: str, objective: str):
    import dex_rl.nn  # noqa: F401
    from dex_rl.algos.off_policy import OffPolicy
    from dex_rl.buffers import ReplayRules, SlotBuffer
    from dex_rl.models.policies.composed import ComposedPolicy
    from dex_rl.utils.distributed import DistributedContext

    torch.manual_seed(13)
    policy_cfg, cfg, q_critic_cfg = _off_policy_config(objective)
    cfg["device"] = device
    policy = ComposedPolicy(policy_cfg, num_envs=4).to(device)
    buffer = SlotBuffer(
        horizon=4,
        slots_per_round=4,
        capacity_slots=64,
        device=device,
        min_complete_slots=cfg["replay"]["min_complete_slots"],
        replay_rules=ReplayRules.from_config(cfg["replay"]),
    )
    algo = OffPolicy(policy, buffer, cfg, q_critic_cfg=q_critic_cfg, dist_ctx=DistributedContext(device=device))
    for version in range(3):
        handle = buffer.begin_rollout(policy_version=version)
        for _ in range(4):
            buffer.add_timestep(
                handle,
                obs=torch.randn(4, 4, device=device),
                action=torch.randn(4, 2, device=device).clamp(-1, 1),
                reward=torch.randn(4, device=device),
                done=torch.zeros(4, device=device, dtype=torch.bool),
                terminated=torch.zeros(4, device=device, dtype=torch.bool),
                truncated=torch.zeros(4, device=device, dtype=torch.bool),
            )
        buffer.end_rollout(handle)
    return algo


def _batch(step: int, device: str, rank: int, size: int):
    from dex_rl.core.buffer import Batch

    rng = torch.Generator().manual_seed(1024 + step)
    data = {
        "obs": torch.randn(2, 8, 4, generator=rng),
        "action": torch.randn(2, 8, 2, generator=rng),
        "reward": torch.randn(2, 8, generator=rng),
        "value": torch.zeros(2, 8),
        "log_prob": torch.zeros(2, 8),
        "done": torch.zeros(2, 8, dtype=torch.bool),
        "terminal_value": torch.zeros(8),
        "terminal_done": torch.zeros(8, dtype=torch.bool),
        "loc": torch.zeros(2, 8, 2),
        "scale": torch.ones(2, 8, 2),
    }
    start, stop = rank * 8 // size, (rank + 1) * 8 // size
    local = {k: (v[start:stop] if k.startswith("terminal_") else v[:, start:stop]).to(device) for k, v in data.items()}
    return Batch(
        local,
        2,
        8 // size,
        device,
        {k: {} for k in ("flat", "flat_rnn", "seq", "seq_rnn")},
        torch.arange(8 // size, device=device),
    )


def _snapshot(algo) -> bytes:
    stream = io.BytesIO()
    torch.save(algo.checkpoint_state(), stream)
    return stream.getvalue()


def _writer(name: str, device: str, pipe: Connection) -> None:
    from dex_scale.policy_sharing import SharedPolicy
    from dex_scale.replay_buffers import SharedGPUStorage

    torch.cuda.set_device(device)
    writer = policy = None
    try:
        writer = SharedGPUStorage(SharedGPUStorage.load_config(name), role="writer", verbose=False)
        model = _build_ppo(device).policy
        policy = SharedPolicy(
            name + "_policy",
            {"model": model},
            torch.device(device),
            is_owner=False,
            force_sync_strategy="copy",
            inference_policy="frozen",
        )
        pointers = [shard["observations"].data_ptr() for shard in writer.shard_tensors]
        pipe.send({"pid": os.getpid()})
        while (message := pipe.recv()) is not None:
            step, snapshot = message
            policy.load_policy(force=True)
            expected = torch.load(io.BytesIO(snapshot), map_location=device, weights_only=True)["policy"]
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, expected[key], rtol=0, atol=0)
            start, count = writer.claim_slots(os.getpid(), 2)
            for timestep in range(2):
                writer.write_timestep(
                    start, count, timestep, observations=torch.full((count, 4), float(step), device=device)
                )
            assert writer.mark_complete(start, count)
            assert [shard["observations"].data_ptr() for shard in writer.shard_tensors] == pointers
            pipe.send({"pid": os.getpid(), "start": start, "count": count})
    except Exception:
        pipe.send({"error": traceback.format_exc()})
    finally:
        if writer is not None:
            writer.close()
        if policy is not None:
            policy.close()
        pipe.close()


def _worker(
    index: int,
    rendezvous: str | tuple[str, int],
    library: str,
    pipe: Connection,
    worker_id: str | None = None,
) -> None:
    from dex_scale.elastic.collectives import ElasticCollectives
    from dex_scale.elastic.membership import LearnerMembership
    from dex_scale.elastic.topology import Placement, ResizePlan, Topology
    from dex_scale.policy_sharing import SharedPolicy
    from dex_scale.replay_buffers import BufferConfig, SharedGPUStorage, SharedSlotBuffer, SharedStorageConfig

    torch.set_num_threads(1)
    device = f"cuda:{index}"
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    group = storage = reader = writer_process = writer_pipe = policy = None
    try:
        if isinstance(rendezvous, str):
            store = dist.FileStore(rendezvous, -1)
        else:
            address, port = rendezvous
            store = dist.TCPStore(address, port, is_master=False, timeout=timedelta(seconds=30))
        group = ElasticCollectives(
            store=store,
            run_id="test",
            worker_id=str(index) if worker_id is None else worker_id,
            device=device,
            library=library,
            timeout=timedelta(seconds=30),
        )
        algo = _build_ppo(device)
        membership = LearnerMembership(algo, group, configuration_digest="elastic-ppo-test-config")
        norm = algo.policy.membership_stats
        storage = SharedGPUStorage(
            SharedStorageConfig(
                buffer_name=f"elastic_test_{uuid4().hex}",
                device=device,
                timesteps=2,
                max_num_slots=128,
                input_shape=(4,),
                output_shape=(2,),
                use_separate_process=False,
                replay_buffer=BufferConfig(retention={"type": "KeepKUses", "k": 1000}, learner_read="zero_copy"),
            ),
            verbose=False,
        )
        reader = SharedSlotBuffer(storage, slots=2)
        policy = SharedPolicy(
            storage.config.buffer_name + "_policy",
            {"model": algo.policy},
            torch.device(device),
            inference_policy="frozen",
            frozen_publish="blocking",
        )
        algo.add_post_rewrap_hook(lambda attr, iteration: policy.recheck_alignment())
        writer_pipe, child = mp.get_context("spawn").Pipe()
        writer_process = mp.get_context("spawn").Process(
            target=_writer, args=(storage.config.buffer_name, device, child)
        )
        writer_process.start()
        child.close()
        writer_pid = _receive(writer_pipe)["pid"]
        replay_ptr = storage.tensor_store.get_core_tensor("observations").data_ptr()
        publications = 0
        retained = {}
        pipe.send({"ready": True, "pid": os.getpid()})
        while True:
            command = pipe.recv()
            if command["op"] == "close":
                break
            if command["op"] == "transition":

                def topology(members, generation):
                    return Topology(
                        generation,
                        (),
                        tuple(Placement(member, "learner", f"node-{member}", f"cuda:{member}") for member in members),
                    )

                if "plan" in command:
                    plan = command["plan"]
                else:
                    plan = ResizePlan(
                        topology(command["before"], command["generation"]),
                        topology(command["after"], command["generation"] + 1),
                    )
                admitted = _apply_membership(membership, plan)
                assert replay_ptr == storage.tensor_store.get_core_tensor("observations").data_ptr()
                assert reader.complete_slots == publications * 2
                if publications:
                    audit = SharedSlotBuffer(storage, slots=2 * publications, block=2)
                    try:
                        with audit.acquire_horizons(timeout=10) as batch:
                            values = batch["observations"]
                            expected = values.new_tensor([retained[int(slot)] for slot in batch["slot_indices"]])
                            torch.testing.assert_close(values, expected[None, :, None].expand_as(values))
                    finally:
                        audit.close()
                pipe.send({"admitted": admitted, "pid": os.getpid()})
            elif command["op"] == "train":
                step = command["step"]
                algo.minibatch_size = 16 // group.size
                batch = _batch(step, device, group.rank, group.size)
                norm.update(batch.data["obs"].flatten(0, 1))
                algo.train_on(batch)
                # CPU votes must use the same generation as gradient reductions.
                vote = torch.tensor([group.rank + 1], dtype=torch.int32)
                algo.dist.all_reduce(vote)
                assert int(vote) == group.size * (group.size + 1) // 2
                assert algo.dist.union_strings([str(group.rank)]) == [str(rank) for rank in range(group.size)]
                assert algo.dist.broadcast_bool(group.rank == 0)
                assert algo.dist.any_bool(group.rank == group.size - 1)
                assert algo.dist.max_int(group.rank) == group.size - 1
                assert algo.dist.broadcast_object({"source": group.rank}) == {"source": 0}
                gathered = algo.dist.gather_object(group.rank)
                assert gathered == (list(range(group.size)) if group.rank == 0 else None)
                assert algo.dist.all_gather_object(group.rank) == list(range(group.size))
                policy.publish()
                snapshot = _snapshot(algo)
                writer_pipe.send((step, snapshot))
                written = _receive(writer_pipe)
                assert written["pid"] == writer_pid
                for slot in range(written["start"], written["start"] + written["count"]):
                    assert slot not in retained
                    retained[slot] = float(step)
                publications += 1
                assert reader.complete_slots == publications * 2
                assert storage.metadata.get_active_writer_connections() == 1
                torch.cuda.synchronize(device)
                pipe.send({"checkpoint": snapshot, "count": float(norm.count), "pid": os.getpid()})
            else:
                raise ValueError(command)
    except Exception:
        pipe.send({"error": traceback.format_exc()})
    finally:
        if writer_process is not None:
            if writer_process.is_alive():
                writer_pipe.send(None)
                writer_process.join(10)
            if writer_process.is_alive():
                writer_process.kill()
                writer_process.join(5)
            writer_pipe.close()
            assert writer_process.exitcode == 0
        if reader is not None:
            reader.close()
        if storage is not None:
            storage.request_shutdown()
            assert storage.wait_for_all_connections_closed(timeout=10)
            storage.close()
            storage.unlink()
        if policy is not None:
            assert policy.wait_for_all_connections_closed(timeout=10)
            policy.close()
            policy.unlink()
        if group is not None:
            group.close()
        pipe.close()


def _receive(pipe: Connection) -> dict:
    assert pipe.poll(60), "Learner failed to respond within 60 seconds"
    result = pipe.recv()
    assert "error" not in result, result.get("error")
    return result


def _join_workers(processes) -> None:
    """Reap the test's writers too if a native collective strands its owner."""
    for process in processes:
        process.join(10)
    for process in processes:
        if not process.is_alive():
            continue
        try:
            children = psutil.Process(process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        process.kill()
        process.join(5)
        for child in children:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(children, timeout=5)


def _stop_workers(pipes: list[Connection], processes: list[mp.Process]) -> None:
    for pipe, process in zip(pipes, processes, strict=True):
        if process.is_alive():
            try:
                pipe.send({"op": "close"})
            except (BrokenPipeError, ConnectionResetError):
                # A failed worker may already have closed its control endpoint.
                pass
    _join_workers(processes)
    for pipe in pipes:
        pipe.close()


def _check_ppo_update(reference, step: int, pipes: list[Connection]) -> None:
    batch = _batch(step, "cpu", 0, 1)
    reference.policy.membership_stats.update(batch.data["obs"].flatten(0, 1))
    reference.train_on(batch)
    for pipe in pipes:
        pipe.send({"op": "train", "step": step})
    expected_state = reference.checkpoint_state()
    for pipe in pipes:
        result = _receive(pipe)
        actual = torch.load(io.BytesIO(result["checkpoint"]), map_location="cpu", weights_only=True)
        for key, expected in expected_state["policy"].items():
            torch.testing.assert_close(actual["policy"][key], expected, rtol=3e-4, atol=3e-6)
        assert actual["update_count"] == expected_state["update_count"]
        # Distributed LR broadcast uses float32; the CPU reference retains
        # the Python float's precision.
        assert actual["lr_scheduler"] == pytest.approx(expected_state["lr_scheduler"], rel=1e-6)
        for index, state in expected_state["optimizer"]["state"].items():
            for key, expected in state.items():
                torch.testing.assert_close(actual["optimizer"]["state"][index][key], expected, rtol=3e-4, atol=3e-6)
        assert result["count"] == (step + 1) * 16


def _off_policy_worker(index: int, store_path: str, library: str, objective: str, pipe: Connection) -> None:
    from dex_scale.elastic.collectives import ElasticCollectives
    from dex_scale.elastic.membership import LearnerMembership

    torch.set_num_threads(1)
    device = f"cuda:{index}"
    torch.cuda.set_device(device)
    group = None
    try:
        algo = _build_off_policy(device, objective)
        replay = algo.buffer
        retained = replay.num_transitions
        group = ElasticCollectives(
            store=dist.FileStore(store_path, -1),
            run_id="off-policy",
            worker_id=str(index),
            device=device,
            library=library,
            timeout=timedelta(seconds=30),
        )
        membership = LearnerMembership(algo, group, configuration_digest=f"off-policy-{objective}")
        pipe.send({"ready": True})
        while True:
            command = pipe.recv()
            if command["op"] == "close":
                break
            if command["op"] == "transition":
                _apply_membership(membership, command["plan"])
                assert algo.buffer is replay and replay.num_transitions == retained
            elif command["op"] == "train":
                metrics = algo.update()
                assert "warming_up" not in metrics
                assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
            else:
                raise ValueError(command)
            pipe.send({"checkpoint": _snapshot(algo)})
    except Exception:
        if group is not None:
            group.fence()
        pipe.send({"error": traceback.format_exc()})
    finally:
        if group is not None:
            group.close()
        pipe.close()


class _ReorderedBranches(torch.nn.Module):
    """Equivalent objectives whose gradient readiness order differs by rank."""

    def __init__(self, unused: bool = False) -> None:
        super().__init__()
        torch.manual_seed(42)
        self.branches = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(4)])
        self.unused = unused

    def forward(self, value, rank):
        order = range(4) if rank == 0 else reversed(range(3 if self.unused else 4))
        return sum(self.branches[index](value).square().mean() for index in order)


def _bucket_worker(index: int, store_path: str, library: str, mode: str, pipe: Connection) -> None:
    from dex_rl.utils.distributed import DistributedContext

    from dex_scale.elastic.collectives import ElasticCollectives

    device = f"cuda:{index}"
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    group = None
    try:
        group = ElasticCollectives(
            store=dist.FileStore(store_path, -1),
            run_id="buckets",
            worker_id=str(index),
            device=device,
            library=library,
            timeout=timedelta(seconds=30),
        )
        group.transition(before=(), after=("0", "1"), generation=0)
        context = DistributedContext(device=device, backend=group)
        model = _ReorderedBranches(unused=mode != "eager").to(device)
        wrapped = context.wrap_ddp(
            model,
            bucket_cap_mb=80 / 1024**2,
            find_unused_parameters=mode == "unused",
            static_graph=mode == "static",
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9)
        for step in range(4):
            value = torch.randn(8, 4, generator=torch.Generator().manual_seed(100 + 2 * step + index)).to(device)
            optimizer.zero_grad(set_to_none=True)
            wrapped(value, index).backward()
            optimizer.step()
        snapshot = io.BytesIO()
        torch.save(model.state_dict(), snapshot)
        pipe.send({"model": snapshot.getvalue()})
    except Exception:
        pipe.send({"error": traceback.format_exc()})
    finally:
        if group is not None:
            group.close()
        pipe.close()


def _gradient_stream_worker(index: int, store_path: str, library: str, single_bucket: bool, pipe: Connection) -> None:
    from dex_rl.utils.collectives import gradient_hook

    from dex_scale.elastic.collectives import ElasticCollectives
    from dex_scale.elastic.nccl import NCCLCommunicator

    device = torch.device(f"cuda:{index}")
    torch.cuda.set_device(device)
    group = None
    try:
        group = ElasticCollectives(
            store=dist.FileStore(store_path, -1),
            run_id="gradient-stream",
            worker_id=str(index),
            device=str(device),
            library=library,
            timeout=timedelta(seconds=30),
        )
        group.transition(before=(), after=("0", "1"), generation=0)
        producer, consumer = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
        streams = []
        reduce = NCCLCommunicator.all_reduce

        def record_stream(owner: NCCLCommunicator, tensor: torch.Tensor, op: dist.ReduceOp.RedOpType) -> None:
            streams.append(torch.cuda.current_stream(device))
            reduce(owner, tensor, op)

        with patch.object(NCCLCommunicator, "all_reduce", record_stream):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                with torch.cuda.stream(producer):
                    value = torch.full((1024 * 1024,), float(index + 1), device=device, dtype=dtype)
                    with (
                        patch.object(torch.cuda, "synchronize", side_effect=AssertionError("host wait")),
                        patch.object(torch.Tensor, "div_", side_effect=AssertionError("separate gradient division")),
                    ):
                        future = gradient_hook(
                            group,
                            Mock(
                                buffer=Mock(return_value=value),
                                index=Mock(return_value=0),
                                is_last=Mock(return_value=single_bucket),
                            ),
                        )
                with torch.cuda.stream(consumer):
                    result = future.wait().square()
                    torch.testing.assert_close(result, torch.full_like(result, 2.25), rtol=0, atol=0)
        assert all((stream == producer) == single_bucket for stream in streams)
        assert len(set(streams)) == 1, "A learner must reuse its communication stream"
        pipe.send({"passed": True})
    except Exception:
        pipe.send({"error": traceback.format_exc()})
    finally:
        if group is not None:
            group.close()
        pipe.close()


@pytest.mark.integration
@pytest.mark.parametrize("single_bucket", [False, True])
def test_gradient_stream_selection_fences_consumers(tmp_path: Path, single_bucket: bool) -> None:
    library = os.environ.get("DEX_SCALE_TEST_NCCL")
    if library is None or torch.cuda.device_count() < 2:
        pytest.skip("Set DEX_SCALE_TEST_NCCL to NCCL >= 2.29 and provide two GPUs")
    context = mp.get_context("spawn")
    pipes, processes = [], []
    try:
        for index in range(2):
            parent, child = context.Pipe()
            process = context.Process(
                target=_gradient_stream_worker, args=(index, str(tmp_path / "store"), library, single_bucket, child)
            )
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        for pipe in pipes:
            assert _receive(pipe)["passed"]
    finally:
        _join_workers(processes)
        for pipe in pipes:
            pipe.close()
    assert all(process.exitcode == 0 for process in processes)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["eager", "unused", "static"])
def test_ddp_bucket_rebuild_agrees_across_ranks(tmp_path: Path, mode: str) -> None:
    library = os.environ.get("DEX_SCALE_TEST_NCCL")
    if library is None or torch.cuda.device_count() < 2:
        pytest.skip("Set DEX_SCALE_TEST_NCCL to NCCL >= 2.29 and provide two GPUs")
    context = mp.get_context("spawn")
    pipes, processes = [], []
    try:
        for index in range(2):
            parent, child = context.Pipe()
            process = context.Process(
                target=_bucket_worker, args=(index, str(tmp_path / "store"), library, mode, child)
            )
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        reference = _ReorderedBranches(unused=mode != "eager")
        optimizer = torch.optim.SGD(reference.parameters(), lr=0.03, momentum=0.9)
        for step in range(4):
            optimizer.zero_grad(set_to_none=True)
            for rank in range(2):
                value = torch.randn(8, 4, generator=torch.Generator().manual_seed(100 + 2 * step + rank))
                (reference(value, rank) / 2).backward()
            optimizer.step()
        for pipe in pipes:
            actual = torch.load(io.BytesIO(_receive(pipe)["model"]), map_location="cpu", weights_only=True)
            for key, expected in reference.state_dict().items():
                torch.testing.assert_close(actual[key], expected, rtol=1e-5, atol=1e-6)
    finally:
        _join_workers(processes)
        for pipe in pipes:
            pipe.close()
    assert all(process.exitcode == 0 for process in processes)


@pytest.mark.integration
@pytest.mark.parametrize("rotate_survivor", [False, True])
def test_native_growth_shrink_trains_ppo_and_keeps_replay(tmp_path: Path, rotate_survivor: bool) -> None:
    library = os.environ.get("DEX_SCALE_TEST_NCCL")
    if library is None or torch.cuda.device_count() < 2:
        pytest.skip("Set DEX_SCALE_TEST_NCCL to NCCL >= 2.29 and provide two GPUs")
    context = mp.get_context("spawn")
    pipes, processes = [], []
    try:
        for index in range(2):
            parent, child = context.Pipe()
            process = context.Process(target=_worker, args=(index, str(tmp_path / "store"), library, child))
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        pids = [_receive(pipe)["pid"] for pipe in pipes]
        reference = _build_ppo("cpu")
        previous = ()
        step = 0
        first, second = ("1", "0") if rotate_survivor else ("0", "1")
        memberships = [("0",), ("0", "1"), (first,), (first, second), (first,)]
        for generation, members in enumerate(memberships):
            participants = tuple(dict.fromkeys((*previous, *members)))
            for worker in participants:
                command = {"op": "transition", "before": previous, "after": members, "generation": generation}
                pipes[int(worker)].send(command)
            for worker in participants:
                assert _receive(pipes[int(worker)])["pid"] == pids[int(worker)]
            for _ in range(3):
                _check_ppo_update(reference, step, [pipes[int(worker)] for worker in members])
                step += 1
            previous = members
    finally:
        _stop_workers(pipes, processes)
    assert all(process.exitcode == 0 for process in processes)


@pytest.mark.integration
@pytest.mark.parametrize("joining_node", ["node-a", "node-b"], ids=["same-node", "new-logical-node"])
def test_tcp_rendezvous_accepts_late_process_and_outlives_original_learner(joining_node: str) -> None:
    from dex_scale.elastic import Placement, ResizePlan, Topology

    library = os.environ.get("DEX_SCALE_TEST_NCCL")
    if library is None or torch.cuda.device_count() < 2:
        pytest.skip("Set DEX_SCALE_TEST_NCCL to NCCL >= 2.29 and provide two GPUs")
    # The run's supervisor owns rendezvous, never a learner that can leave.
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    context = mp.get_context("spawn")
    pipes, processes, pids = {}, {}, {}
    current = Topology(0, (), ())
    reference = _build_ppo("cpu")
    step = 0

    def start(placement: Placement) -> None:
        parent, child = context.Pipe()
        process = context.Process(
            target=_worker,
            args=(int(placement.slot.split(":")[1]), ("127.0.0.1", store.port), library, child, placement.worker_id),
        )
        process.start()
        child.close()
        pipes[placement.worker_id] = parent
        processes[placement.worker_id] = process

    def ready(worker: str) -> None:
        pids[worker] = _receive(pipes[worker])["pid"]

    def resize(*placements: Placement) -> None:
        nonlocal current
        plan = ResizePlan(current, Topology(current.generation + 1, (), placements))
        participants = tuple(dict.fromkeys(p.worker_id for p in (*current.learners, *placements)))
        for worker in participants:
            pipes[worker].send({"op": "transition", "plan": plan})
        for worker in participants:
            result = _receive(pipes[worker])
            assert result["pid"] == pids[worker]
            assert result["admitted"] == any(p.worker_id == worker for p in placements)
        current = plan.after

    def train(updates: int) -> None:
        nonlocal step
        for _ in range(updates):
            _check_ppo_update(reference, step, [pipes[p.worker_id] for p in current.learners])
            step += 1

    first = Placement("first", "learner", "node-a", "cuda:0")
    second = Placement("second", "learner", joining_node, "cuda:1")
    replacement = Placement("replacement", "learner", "node-a", "cuda:0")
    try:
        start(first)
        ready(first.worker_id)
        resize(first)
        train(3)
        start(second)
        train(1)  # Existing training continues while the new process boots.
        ready(second.worker_id)
        resize(first, second)
        train(3)
        resize(second)
        pipes[first.worker_id].send({"op": "close"})
        _join_workers([processes[first.worker_id]])
        assert processes[first.worker_id].exitcode == 0
        train(2)
        start(replacement)
        train(1)
        ready(replacement.worker_id)
        assert pids[replacement.worker_id] != pids[first.worker_id]
        resize(second, replacement)
        train(3)
    finally:
        _stop_workers(list(pipes.values()), list(processes.values()))
    assert all(process.exitcode == 0 for process in processes.values())


@pytest.mark.integration
@pytest.mark.parametrize("objective", ["sac", "td3"])
def test_off_policy_targets_optimizers_and_replay_survive_resize(tmp_path: Path, objective: str) -> None:
    from dex_scale.elastic import Placement, ResizePlan, Topology

    library = os.environ.get("DEX_SCALE_TEST_NCCL")
    if library is None or torch.cuda.device_count() < 2:
        pytest.skip("Set DEX_SCALE_TEST_NCCL to NCCL >= 2.29 and provide two GPUs")
    context = mp.get_context("spawn")
    pipes, processes = [], []
    current = Topology(0, (), ())
    updates = 0
    try:
        for index in range(2):
            parent, child = context.Pipe()
            process = context.Process(
                target=_off_policy_worker, args=(index, str(tmp_path / "store"), library, objective, child)
            )
            process.start()
            child.close()
            pipes.append(parent)
            processes.append(process)
        for pipe in pipes:
            _receive(pipe)
        for members in [("0",), ("0", "1"), ("1",), ("1", "0")]:
            after = Topology(
                current.generation + 1,
                (),
                tuple(Placement(worker, "learner", "node", f"cuda:{worker}") for worker in members),
            )
            plan = ResizePlan(current, after)
            participants = tuple(dict.fromkeys(p.worker_id for p in (*current.learners, *after.learners)))
            for worker in participants:
                pipes[int(worker)].send({"op": "transition", "plan": plan})
            transferred = {}
            for worker in participants:
                transferred[worker] = torch.load(
                    io.BytesIO(_receive(pipes[int(worker)])["checkpoint"]), map_location="cpu", weights_only=True
                )
            for worker in members[1:]:
                torch.testing.assert_close(transferred[worker], transferred[members[0]], rtol=1e-5, atol=1e-6)
            for _ in range(3):
                for worker in members:
                    pipes[int(worker)].send({"op": "train"})
                states = [
                    torch.load(
                        io.BytesIO(_receive(pipes[int(worker)])["checkpoint"]), map_location="cpu", weights_only=True
                    )
                    for worker in members
                ]
                updates += 1
                assert all(state["update_count"] == updates and state["grad_steps"] == updates * 2 for state in states)
                for state in states[1:]:
                    torch.testing.assert_close(state, states[0], rtol=1e-5, atol=1e-6)
            current = after
    finally:
        _stop_workers(pipes, processes)
    assert all(process.exitcode == 0 for process in processes)
