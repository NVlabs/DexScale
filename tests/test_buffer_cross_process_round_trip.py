"""Cross-process round-trip test: rollout writes → learner reads.

The dex_scale single-learner *and* multi-learner regression survives even
with a clean policy IPC path (verified by tests/test_priv_critic_ipc_e2e.py
and tests/test_lstm_policy_inference_round_trip.py). The next surface that
is dex_scale-specific is the cross-process buffer layer:

  rollout proc → SharedGPUStorage (writer role) → CUDA IPC → owner proc
              → acquire_horizons → SharedSlotBuffer._build_data
              → dict the PPO algorithm reads in update().

If anything in that path silently corrupts a tensor — wrong shape view,
wrong slot slice, wrong T/N orientation, wrong dtype, missing name
remap — PPO sees garbage advantages/returns/values and learning stalls.

This test does NOT use any real network or env. The writer process fills
each tensor with a deterministic sentinel pattern:

    obs[t, env, d]     = (t + 1) * 10000 + (env + 1) * 100 + (d + 1)
    actions[t, env, d] = -1 * (above)               # distinct sign
    rewards[t, env]    = (t + 1) * 1.0 + (env + 1) * 0.001
    dones[t, env]      = ((t + env) % 2 == 0)
    value[t, env]      = (t + 1) * 100.0 + (env + 1)
    log_prob[t, env]   = -((t + 1) * 100.0 + (env + 1))
    critic_obs[t, env, d]      = (t + 1) * 1000 + (env + 1) * 10 + (d + 1)
    last_obs[env, d]           = 50000 + (env + 1) * 100 + (d + 1)
    last_critic_obs[env, d]    = 60000 + (env + 1) * 10  + (d + 1)
    last_dones[env]            = (env % 2 == 1)
    terminal_value[env]        = 7000 + (env + 1)
    _rnn_actor_0[env, h]       = 8000 + (env + 1) * 10 + (h + 1)

Integer-valued floats stay byte-exact in fp32 (sentinel max ≈ 60_000;
fp32 mantissa is 24 bits ≈ 16M). The owner side reads the horizon, runs
``SharedSlotBuffer._build_data``, and we assert each tensor in the
resulting dict matches its sentinel exactly.

If THIS test passes, the bug is somewhere else (e.g. how the rollout
PRODUCES the data, or in PPO's consumption of the dex_rl dict). If it
FAILS, the corruption is inside the buffer layer or the adapter's name
mapping — and the failing assertion pinpoints which tensor.
"""
from __future__ import annotations

import os
import time
from typing import Dict

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

pytestmark = [pytest.mark.replay_buffer]


CUDA_AVAILABLE = torch.cuda.is_available()


# ──────────────────────────────────────────────────────────────────────────
# Sentinel functions (writer + asserter share these so the contract is one
# place; if the formula changes, both sides change together).
# ──────────────────────────────────────────────────────────────────────────

T = 4         # horizon
N = 8         # envs / slots
OBS_DIM = 4
ACT_DIM = 2
CRITIC_DIM = 5
RNN_HIDDEN = 3


def _sent_obs(t: int, env: int, d: int) -> float:
    return float((t + 1) * 10_000 + (env + 1) * 100 + (d + 1))


def _sent_action(t: int, env: int, d: int) -> float:
    return -1.0 * _sent_obs(t, env, d)


def _sent_reward(t: int, env: int) -> float:
    return float((t + 1)) + float(env + 1) * 0.001  # exact in fp32


def _sent_done(t: int, env: int) -> bool:
    return ((t + env) % 2) == 0


def _sent_value(t: int, env: int) -> float:
    return float((t + 1) * 100 + (env + 1))


def _sent_logprob(t: int, env: int) -> float:
    return -_sent_value(t, env)


def _sent_critic_obs(t: int, env: int, d: int) -> float:
    return float((t + 1) * 1000 + (env + 1) * 10 + (d + 1))


def _sent_last_obs(env: int, d: int) -> float:
    return float(50_000 + (env + 1) * 100 + (d + 1))


def _sent_last_critic_obs(env: int, d: int) -> float:
    return float(60_000 + (env + 1) * 10 + (d + 1))


def _sent_last_done(env: int) -> bool:
    return (env % 2) == 1


def _sent_terminal_value(env: int) -> float:
    return float(7_000 + (env + 1))


def _sent_rnn_actor_0(env: int, h: int) -> float:
    return float(8_000 + (env + 1) * 10 + (h + 1))


def _make_expected_obs(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((T, N, OBS_DIM), dtype=torch.float32, device=device)
    for t in range(T):
        for env in range(N):
            for d in range(OBS_DIM):
                out[t, env, d] = _sent_obs(t, env, d)
    return out


def _make_expected_action(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((T, N, ACT_DIM), dtype=torch.float32, device=device)
    for t in range(T):
        for env in range(N):
            for d in range(ACT_DIM):
                out[t, env, d] = _sent_action(t, env, d)
    return out


def _make_expected_reward(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((T, N), dtype=torch.float32, device=device)
    for t in range(T):
        for env in range(N):
            out[t, env] = _sent_reward(t, env)
    return out


def _make_expected_done(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((T, N), dtype=torch.bool, device=device)
    for t in range(T):
        for env in range(N):
            out[t, env] = _sent_done(t, env)
    return out


def _make_expected_value(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((T, N), dtype=torch.float32, device=device)
    for t in range(T):
        for env in range(N):
            out[t, env] = _sent_value(t, env)
    return out


def _make_expected_logprob(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((T, N), dtype=torch.float32, device=device)
    for t in range(T):
        for env in range(N):
            out[t, env] = _sent_logprob(t, env)
    return out


def _make_expected_critic_obs(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((T, N, CRITIC_DIM), dtype=torch.float32, device=device)
    for t in range(T):
        for env in range(N):
            for d in range(CRITIC_DIM):
                out[t, env, d] = _sent_critic_obs(t, env, d)
    return out


def _make_expected_last_obs(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((N, OBS_DIM), dtype=torch.float32, device=device)
    for env in range(N):
        for d in range(OBS_DIM):
            out[env, d] = _sent_last_obs(env, d)
    return out


def _make_expected_last_critic_obs(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((N, CRITIC_DIM), dtype=torch.float32, device=device)
    for env in range(N):
        for d in range(CRITIC_DIM):
            out[env, d] = _sent_last_critic_obs(env, d)
    return out


def _make_expected_last_done(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((N,), dtype=torch.bool, device=device)
    for env in range(N):
        out[env] = _sent_last_done(env)
    return out


def _make_expected_terminal_value(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((N,), dtype=torch.float32, device=device)
    for env in range(N):
        out[env] = _sent_terminal_value(env)
    return out


def _make_expected_rnn_actor_0(device: str = "cpu") -> torch.Tensor:
    out = torch.zeros((N, RNN_HIDDEN), dtype=torch.float32, device=device)
    for env in range(N):
        for h in range(RNN_HIDDEN):
            out[env, h] = _sent_rnn_actor_0(env, h)
    return out


# ──────────────────────────────────────────────────────────────────────────
# Owner worker — creates buffer, waits for horizon, reads via adapter,
# serializes each tensor as a numpy array onto the queue.
# ──────────────────────────────────────────────────────────────────────────


def _owner_worker(buffer_name: str, device: str,
                  ready_event, writer_done_event, result_queue):
    try:
        from dex_scale.replay_buffers.tensor_store import StorageTensorSpec
        from dex_scale.replay_buffers.config import SharedStorageConfig
        from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
        from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

        extra_specs = [
            # Per-timestep extras the rollout writes after every env.step.
            StorageTensorSpec(name="value",      shape=(),           dtype="float32", per_timestep=True),
            StorageTensorSpec(name="log_prob",   shape=(),           dtype="float32", per_timestep=True),
            StorageTensorSpec(name="critic_obs", shape=(CRITIC_DIM,), dtype="float32", per_timestep=True),
            # Per-batch extras the rollout writes once at end-of-horizon.
            StorageTensorSpec(name="last_critic_obs", shape=(CRITIC_DIM,), dtype="float32", per_timestep=False),
            StorageTensorSpec(name="terminal_value",  shape=(),            dtype="float32", per_timestep=False),
            StorageTensorSpec(name="_rnn_actor_0",    shape=(RNN_HIDDEN,), dtype="float32", per_timestep=False),
        ]

        config = SharedStorageConfig(
            timesteps=T,
            max_num_slots=N,
            input_shape=(OBS_DIM,),
            output_shape=(ACT_DIM,),
            device=device,
            input_dtype="float32",
            output_dtype="float32",
            buffer_name=buffer_name,
            extra_tensors=extra_specs,
            use_separate_process=False,  # synchronous direct path
            num_shards=1,
        )

        buf = SharedGPUStorage(config=config, role="owner", verbose=False)
        ready_event.set()

        # Wait for the writer to finish before reading.  The writer signals
        # ``writer_done_event`` after mark_complete returns.
        if not writer_done_event.wait(timeout=30.0):
            raise RuntimeError("owner: writer never signaled done")

        # Read the horizon back the way the production learner does.
        reader = SharedSlotBuffer(buf, slots=N)
        with reader.acquire_horizons(timeout=10.0) as horizon:
            # The dex_rl adapter sees a single env obs key ("obs" by default for
            # Box observations).  This mirrors what Learner passes in.
            data = SharedSlotBuffer._build_data(horizon, obs_keys=["obs"])

            # Ship every tensor back as a numpy array — mp.Queue + shared-fd
            # CUDA tensors break when the sender exits before the receiver
            # deserializes, so we move everything to CPU first.
            serialized: Dict[str, np.ndarray] = {}
            for k, v in data.items():
                if isinstance(v, torch.Tensor):
                    serialized[k] = v.detach().cpu().numpy().copy()
            serialized["__keys__"] = np.array(sorted(data.keys()), dtype=object)
            result_queue.put({"role": "owner", "data": serialized})

            # Tear down cleanly.
        buf.close() if hasattr(buf, "close") else None
    except Exception as e:
        import traceback
        result_queue.put({"role": "owner",
                          "error": f"{e}\n{traceback.format_exc()}"})


# ──────────────────────────────────────────────────────────────────────────
# Writer worker — attaches as writer, fills T timesteps + end-of-horizon
# tensors with sentinels, marks complete.
# ──────────────────────────────────────────────────────────────────────────


def _writer_worker(buffer_name: str, device: str,
                   ready_event, writer_done_event, result_queue):
    try:
        from dex_scale.replay_buffers.tensor_store import StorageTensorSpec
        from dex_scale.replay_buffers.config import SharedStorageConfig
        from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage

        # Writer must declare the SAME spec list as the owner so attach_via_ipc
        # picks up the matching IPC handles.
        extra_specs = [
            StorageTensorSpec(name="value",      shape=(),           dtype="float32", per_timestep=True),
            StorageTensorSpec(name="log_prob",   shape=(),           dtype="float32", per_timestep=True),
            StorageTensorSpec(name="critic_obs", shape=(CRITIC_DIM,), dtype="float32", per_timestep=True),
            StorageTensorSpec(name="last_critic_obs", shape=(CRITIC_DIM,), dtype="float32", per_timestep=False),
            StorageTensorSpec(name="terminal_value",  shape=(),            dtype="float32", per_timestep=False),
            StorageTensorSpec(name="_rnn_actor_0",    shape=(RNN_HIDDEN,), dtype="float32", per_timestep=False),
        ]

        config = SharedStorageConfig(
            timesteps=T,
            max_num_slots=N,
            input_shape=(OBS_DIM,),
            output_shape=(ACT_DIM,),
            device=device,
            input_dtype="float32",
            output_dtype="float32",
            buffer_name=buffer_name,
            extra_tensors=extra_specs,
            use_separate_process=False,
            num_shards=1,
        )

        # Wait for owner to set up shared memory + IPC handles file before attach.
        if not ready_event.wait(timeout=20.0):
            raise RuntimeError("writer: owner never signaled ready")

        # Brief retry: handles file is written inside enable_cuda_ipc which is
        # called near the end of the owner's __init__; the ready_event fires
        # immediately after, so the file should be present, but allow a tick.
        buf = None
        for _ in range(50):
            try:
                buf = SharedGPUStorage(config=config, role="writer", verbose=False)
                break
            except Exception:
                time.sleep(0.05)
        if buf is None:
            raise RuntimeError("writer: failed to attach after retries")

        # Build sentinel tensors on the writer's GPU.
        dev = torch.device(device)
        obs        = _make_expected_obs(dev)         # [T, N, OBS_DIM]
        action     = _make_expected_action(dev)
        reward     = _make_expected_reward(dev)
        done       = _make_expected_done(dev)
        value      = _make_expected_value(dev)
        log_prob   = _make_expected_logprob(dev)
        critic_obs = _make_expected_critic_obs(dev)
        last_obs        = _make_expected_last_obs(dev)
        last_critic_obs = _make_expected_last_critic_obs(dev)
        last_done       = _make_expected_last_done(dev)
        terminal_value  = _make_expected_terminal_value(dev)
        rnn_actor_0     = _make_expected_rnn_actor_0(dev)

        # Claim the only slot range.  claim_slots is contiguous-first-fit;
        # with N empty slots the writer gets [0, N).
        slot_start, slot_count = buf.claim_slots(
            worker_id=0, num_slots=N, block=True, timeout=10.0,
        )
        assert slot_count == N, f"expected {N} slots, got {slot_count}"

        # Per-timestep writes.  Production rollouts call add_pre_step BEFORE
        # the policy forward (obs + dones available) and add_post_step AFTER
        # env.step (actions + rewards + value/log_prob available).
        for t in range(T):
            buf.add_pre_step(
                slot_start=slot_start,
                slot_count=slot_count,
                timestep=t,
                dones=done[t],
                observations=obs[t],
                critic_obs=critic_obs[t],  # passed through to extra tensor
            )
            buf.add_post_step(
                slot_start=slot_start,
                slot_count=slot_count,
                timestep=t,
                actions=action[t],
                rewards=reward[t],
                value=value[t],
                log_prob=log_prob[t],
            )

        # End-of-horizon batch tensors.
        buf.set_batch_tensor("last_obs",        slot_start, slot_count, last_obs)
        buf.set_batch_tensor("last_dones",      slot_start, slot_count, last_done)
        buf.set_batch_tensor("last_critic_obs", slot_start, slot_count, last_critic_obs)
        buf.set_batch_tensor("terminal_value",  slot_start, slot_count, terminal_value)
        buf.set_batch_tensor("_rnn_actor_0",    slot_start, slot_count, rnn_actor_0)

        # Flush + mark complete + signal owner.
        torch.cuda.synchronize(device=dev)
        buf.mark_complete(slot_start, slot_count)
        writer_done_event.set()

        result_queue.put({"role": "writer", "ok": True})
    except Exception as e:
        import traceback
        result_queue.put({"role": "writer",
                          "error": f"{e}\n{traceback.format_exc()}"})
        writer_done_event.set()


# ──────────────────────────────────────────────────────────────────────────
# Driver + assertions.
# ──────────────────────────────────────────────────────────────────────────


def _run_two_proc(buffer_name: str, owner_dev: str, writer_dev: str):
    mp.set_start_method("spawn", force=True)
    ready = mp.Event()
    writer_done = mp.Event()
    q = mp.Queue()

    o = mp.Process(target=_owner_worker, args=(
        buffer_name, owner_dev, ready, writer_done, q))
    w = mp.Process(target=_writer_worker, args=(
        buffer_name, writer_dev, ready, writer_done, q))

    o.start()
    w.start()
    # Drain before joining: a child cannot exit until its queued payload
    # is read, so joining first stalls for the full timeout.
    results = [q.get(timeout=60) for _ in range(2)]
    w.join(timeout=30)
    o.join(timeout=30)
    by_role = {r["role"]: r for r in results}
    return by_role


def _assert_tensor_matches(data: Dict[str, np.ndarray],
                           key: str, expected: torch.Tensor):
    assert key in data, (
        f"adapter output missing key {key!r}; available keys: "
        f"{sorted(data.keys())}"
    )
    got_np = data[key]
    exp_np = expected.detach().cpu().numpy()
    assert got_np.shape == exp_np.shape, (
        f"{key}: shape mismatch — got {got_np.shape}, expected {exp_np.shape}"
    )
    if exp_np.dtype == np.bool_:
        assert np.array_equal(got_np, exp_np), (
            f"{key}: bool mismatch — first diff at "
            f"{np.argwhere(got_np != exp_np)[:3].tolist()}"
        )
    else:
        # Sentinels are integer-valued floats; demand exact equality.
        if not np.array_equal(got_np, exp_np):
            diff = np.abs(got_np.astype(np.float64) - exp_np.astype(np.float64))
            where = np.unravel_index(np.argmax(diff), diff.shape)
            raise AssertionError(
                f"{key}: tensor differs from sentinel.\n"
                f"  shape={got_np.shape}\n"
                f"  max_abs_diff={float(diff.max())}\n"
                f"  at index {where}: got={got_np[where]} expected={exp_np[where]}"
            )


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="Requires CUDA")
def test_buffer_round_trip_single_shard_same_gpu():
    """Writer + owner on the same GPU, single shard.

    This is the minimum surface that mirrors what dex_scale does for a
    single-learner deployment: the rollout writes a horizon's worth of
    data, the learner consumes via acquire_horizons →
    SharedSlotBuffer._build_data.  Each tensor must round-trip exactly.
    """
    buffer_name = f"test_buf_rt_{os.getpid()}"
    device = "cuda:0"

    by_role = _run_two_proc(buffer_name, device, device)

    assert "error" not in by_role.get("writer", {}), by_role["writer"]["error"]
    assert "error" not in by_role.get("owner", {}),  by_role["owner"]["error"]

    data = by_role["owner"]["data"]

    # Core tensors — note name remapping done by SharedSlotBuffer._build_data:
    #   SharedGPUStorage name  →  dex_rl name (what the algorithm sees)
    #   "actions"             →  "action"
    #   "rewards"             →  "reward"
    #   "dones"               →  "done"
    #   "observations" (Box)  →  "obs"   (the obs_keys[0] passed in)
    #   "last_obs"            →  "terminal_obs"
    #   "last_dones"          →  "terminal_done"
    _assert_tensor_matches(data, "obs",         _make_expected_obs())
    _assert_tensor_matches(data, "action",      _make_expected_action())
    _assert_tensor_matches(data, "reward",      _make_expected_reward())
    _assert_tensor_matches(data, "done",        _make_expected_done())
    _assert_tensor_matches(data, "terminal_obs",        _make_expected_last_obs())
    _assert_tensor_matches(data, "terminal_done",       _make_expected_last_done())
    _assert_tensor_matches(data, "last_critic_obs",     _make_expected_last_critic_obs())

    # Per-timestep extras — pass through unchanged.
    _assert_tensor_matches(data, "value",      _make_expected_value())
    _assert_tensor_matches(data, "log_prob",   _make_expected_logprob())
    _assert_tensor_matches(data, "critic_obs", _make_expected_critic_obs())

    # Per-batch extras — pass through unchanged.
    _assert_tensor_matches(data, "terminal_value", _make_expected_terminal_value())
    _assert_tensor_matches(data, "_rnn_actor_0",   _make_expected_rnn_actor_0())


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="Requires 2 GPUs for cross-GPU round-trip")
def test_buffer_round_trip_single_shard_cross_gpu():
    """Writer on cuda:0, owner on cuda:1.

    Mirrors the dex_scale config the user ran on May 21 (rollout_gpus=cuda:0,
    learner_gpus=cuda:1).  Even with use_separate_process=False, the writer's
    add_pre_step / add_post_step / set_batch_tensor still issue cross-device
    .to(non_blocking=True) into the owner's GPU.  If anything in that path
    is broken, this test catches it.
    """
    buffer_name = f"test_buf_rt_xgpu_{os.getpid()}"

    by_role = _run_two_proc(buffer_name, owner_dev="cuda:1", writer_dev="cuda:0")

    assert "error" not in by_role.get("writer", {}), by_role["writer"]["error"]
    assert "error" not in by_role.get("owner", {}),  by_role["owner"]["error"]

    data = by_role["owner"]["data"]

    _assert_tensor_matches(data, "obs",                  _make_expected_obs())
    _assert_tensor_matches(data, "action",               _make_expected_action())
    _assert_tensor_matches(data, "reward",               _make_expected_reward())
    _assert_tensor_matches(data, "done",                 _make_expected_done())
    _assert_tensor_matches(data, "terminal_obs",         _make_expected_last_obs())
    _assert_tensor_matches(data, "terminal_done",        _make_expected_last_done())
    _assert_tensor_matches(data, "last_critic_obs",      _make_expected_last_critic_obs())
    _assert_tensor_matches(data, "value",                _make_expected_value())
    _assert_tensor_matches(data, "log_prob",             _make_expected_logprob())
    _assert_tensor_matches(data, "critic_obs",           _make_expected_critic_obs())
    _assert_tensor_matches(data, "terminal_value",       _make_expected_terminal_value())
    _assert_tensor_matches(data, "_rnn_actor_0",         _make_expected_rnn_actor_0())
