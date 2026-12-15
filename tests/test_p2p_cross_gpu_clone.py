"""Cross-GPU P2P round-trip — pins that ``submit_copy`` enqueues
standalone storage, not slice views aliased to caller memory.

Why this regression class exists
================================
``SharedGPUStorage.add_pre_step`` / ``add_post_step`` / ``set_batch_tensor``
slice the caller's tensors per shard and forward the slices to a peer
process via a multiprocessing queue. A slice shares storage with the
caller; if the caller drops its reference before the asynchronous peer
copy completes, the CUDA caching allocator can reclaim the storage and
invalidate the IPC handle held by the P2P queue.

Same-GPU survives this because PyTorch's stream-tracked retain keeps the
allocation alive through the queued same-device copy. Cross-GPU uses
``cudaMemcpyPeerAsync`` and has no such producer-side retain — a slice
queued for peer copy can be reclaimed mid-flight, producing
``CUDA error: an illegal memory access was encountered``.

The fix in ``shared_gpu_storage.py`` calls ``.clone()`` on every sliced
tensor before submit_copy so the queue owns standalone storage. This
test pins that cross-GPU + P2P writes round-trip byte-exact end-to-end —
if the fix regresses, the writer crashes within the first horizon and
the test fails with a non-zero ``writer exitcode``.
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

T = 4
N = 8
OBS_DIM = 4
ACT_DIM = 2


def _sent_obs(t: int, env: int, d: int) -> float:
    """Integer-valued sentinel; fp32 round-trip is exact below ~2^24."""
    return float((t + 1) * 10_000 + (env + 1) * 100 + (d + 1))


def _sent_action(t: int, env: int, d: int) -> float:
    return -_sent_obs(t, env, d)


def _sent_reward(t: int, env: int) -> float:
    return float((t + 1)) + float(env + 1) * 0.001


def _sent_done(t: int, env: int) -> bool:
    return ((t + env) % 2) == 0


def _make_obs(device) -> torch.Tensor:
    out = torch.empty((T, N, OBS_DIM), dtype=torch.float32, device=device)
    for t in range(T):
        for env in range(N):
            for d in range(OBS_DIM):
                out[t, env, d] = _sent_obs(t, env, d)
    return out


def _make_action(device) -> torch.Tensor:
    out = torch.empty((T, N, ACT_DIM), dtype=torch.float32, device=device)
    for t in range(T):
        for env in range(N):
            for d in range(ACT_DIM):
                out[t, env, d] = _sent_action(t, env, d)
    return out


def _make_reward(device) -> torch.Tensor:
    out = torch.empty((T, N), dtype=torch.float32, device=device)
    for t in range(T):
        for env in range(N):
            out[t, env] = _sent_reward(t, env)
    return out


def _make_done(device) -> torch.Tensor:
    out = torch.empty((T, N), dtype=torch.bool, device=device)
    for t in range(T):
        for env in range(N):
            out[t, env] = _sent_done(t, env)
    return out


def _owner_worker(buffer_name, device, ready, writer_done, q):
    try:
        from dex_scale.replay_buffers.config import SharedStorageConfig
        from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
        cfg = SharedStorageConfig(
            timesteps=T, max_num_slots=N,
            input_shape=(OBS_DIM,), output_shape=(ACT_DIM,),
            device=device, input_dtype="float32", output_dtype="float32",
            buffer_name=buffer_name, extra_tensors=[],
            use_separate_process=True,  # P2P path — what this test pins
            num_shards=1,
        )
        buf = SharedGPUStorage(config=cfg, role="owner", verbose=False)
        ready.set()
        if not writer_done.wait(timeout=60.0):
            raise RuntimeError("owner: writer never signaled done")
        reader = SharedSlotBuffer(buf, slots=N)
        with reader.acquire_horizons(timeout=15.0) as h:
            data = {
                "observations": h["observations"].detach().cpu().numpy().copy(),
                "actions":      h["actions"].detach().cpu().numpy().copy(),
                "rewards":      h["rewards"].detach().cpu().numpy().copy(),
                "dones":        h["dones"].detach().cpu().numpy().copy(),
            }
        q.put({"role": "owner", "data": data})
        buf.close()
    except Exception as e:
        import traceback
        q.put({"role": "owner", "error": f"{e}\n{traceback.format_exc()}"})


def _writer_worker(buffer_name, device, ready, writer_done, q):
    try:
        from dex_scale.replay_buffers.config import SharedStorageConfig
        from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
        cfg = SharedStorageConfig(
            timesteps=T, max_num_slots=N,
            input_shape=(OBS_DIM,), output_shape=(ACT_DIM,),
            device=device, input_dtype="float32", output_dtype="float32",
            buffer_name=buffer_name, extra_tensors=[],
            use_separate_process=True,
            num_shards=1,
        )
        if not ready.wait(timeout=20.0):
            raise RuntimeError("writer: owner never signaled ready")
        buf = None
        for _ in range(50):
            try:
                buf = SharedGPUStorage(config=cfg, role="writer", verbose=False)
                break
            except Exception:
                time.sleep(0.05)
        assert buf is not None, "writer: failed to attach"
        dev = torch.device(device)
        slot_start, slot_count = buf.claim_slots(
            worker_id=0, num_slots=N, block=True, timeout=10.0)
        obs = _make_obs(dev); action = _make_action(dev)
        reward = _make_reward(dev); done = _make_done(dev)
        for t in range(T):
            buf.add_pre_step(slot_start=slot_start, slot_count=slot_count,
                             timestep=t, dones=done[t], observations=obs[t])
            buf.add_post_step(slot_start=slot_start, slot_count=slot_count,
                              timestep=t, actions=action[t], rewards=reward[t])
        torch.cuda.synchronize(device=dev)
        buf.mark_complete(slot_start, slot_count)
        writer_done.set()
        q.put({"role": "writer", "ok": True})
        # Close sends STOP to the P2P helper subprocess. Without it the
        # writer hangs at process exit on the orphaned P2P child.
        buf.close()
    except Exception as e:
        import traceback
        q.put({"role": "writer", "error": f"{e}\n{traceback.format_exc()}"})
        writer_done.set()


def _run_two_proc(buffer_name, owner_dev, writer_dev):
    mp.set_start_method("spawn", force=True)
    ready = mp.Event(); writer_done = mp.Event(); q = mp.Queue()
    o = mp.Process(target=_owner_worker, args=(
        buffer_name, owner_dev, ready, writer_done, q))
    w = mp.Process(target=_writer_worker, args=(
        buffer_name, writer_dev, ready, writer_done, q))
    o.start(); w.start()
    # Drain before joining: a child cannot exit until its queued payload
    # is read, so joining first stalls for the full timeout.
    results = []
    for _ in range(2):
        try:
            results.append(q.get(timeout=90))
        except Exception:
            pass
    w.join(timeout=30); o.join(timeout=30)
    if w.exitcode is None:
        w.terminate(); w.join(timeout=5)
    if o.exitcode is None:
        o.terminate(); o.join(timeout=5)
    assert w.exitcode == 0, f"writer exit={w.exitcode} (None=hang, non-zero=crash)"
    assert o.exitcode == 0, f"owner exit={o.exitcode} (None=hang, non-zero=crash)"
    return {r["role"]: r for r in results}


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="Requires 2 GPUs for cross-GPU P2P round-trip")
def test_p2p_cross_gpu_round_trip():
    """Writer on cuda:0, owner on cuda:1, ``use_separate_process=True``.

    Pre-fix (slice-view enqueue): the writer's process crashes with
    ``CUDA error: an illegal memory access was encountered`` during the
    cross-device peer copy — the writer's exit code is non-zero and the
    test fails with the actual signal in the assertion message.

    Post-fix (clone-before-enqueue): submit_copy owns standalone
    allocations independent of the caller's view lifetime; the cross-GPU
    peer copy completes cleanly and every tensor round-trips byte-exact.
    """
    buffer_name = f"test_p2p_xgpu_{os.getpid()}"
    by_role = _run_two_proc(buffer_name, owner_dev="cuda:1", writer_dev="cuda:0")

    assert "writer" in by_role, "writer never enqueued a result"
    assert "owner"  in by_role, "owner never enqueued a result"
    assert "error" not in by_role["writer"], by_role["writer"].get("error")
    assert "error" not in by_role["owner"],  by_role["owner"].get("error")

    got = by_role["owner"]["data"]
    cpu = torch.device("cpu")
    expected = {
        "observations": _make_obs(cpu).numpy(),
        "actions":      _make_action(cpu).numpy(),
        "rewards":      _make_reward(cpu).numpy(),
        "dones":        _make_done(cpu).numpy(),
    }
    for k in ("observations", "actions", "rewards", "dones"):
        assert got[k].shape == expected[k].shape, (
            f"{k}: shape {got[k].shape} vs expected {expected[k].shape}")
        if expected[k].dtype == np.bool_:
            assert np.array_equal(got[k], expected[k]), f"{k}: bool mismatch"
        else:
            if not np.array_equal(got[k], expected[k]):
                diff = np.abs(got[k].astype(np.float64) - expected[k].astype(np.float64))
                where = np.unravel_index(np.argmax(diff), diff.shape)
                raise AssertionError(
                    f"{k}: max_abs_diff={float(diff.max())} at {where}: "
                    f"got={got[k][where]} expected={expected[k][where]}"
                )
