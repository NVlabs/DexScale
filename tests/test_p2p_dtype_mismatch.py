"""Cross-GPU P2P write with a dtype-mismatched extra tensor.

Regression: an off-policy learner declares ``truncated`` as ``bool``
(``dex_rl.algos.off_policy.algo.algo_tensor_specs``) while the rollout writes it
as ``float`` (``truncated_f``). The single-GPU direct path tolerates that — a
same-device ``copy_`` casts — but the P2P path does a *cross-device* ``copy_``,
and a mismatched peer copy is a ``CUDA error: illegal memory access`` that kills
the copy process. The writer then hangs at ``mark_complete`` waiting for a flush
ack that never comes (``Timed out waiting for P2P copy process flush ...``).

The fix casts each sliced source to the buffer tensor's dtype on the source
device before ``submit_copy``, so the peer copy is always same-dtype — parity
with the direct path. This test writes a bool-declared field as float across
GPUs and pins that the copy process survives and the value round-trips.
"""
from __future__ import annotations

import os
import time
import traceback

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

T, N, OBS, ACT = 8, 512, 6, 2


def _specs():
    from dex_scale.replay_buffers import StorageTensorSpec
    # 'truncated' declared bool, exactly as the off-policy algo declares it.
    return [StorageTensorSpec("truncated", shape=(), dtype="bool", per_timestep=True)]


def _cfg(name, dev):
    from dex_scale.replay_buffers.config import SharedStorageConfig
    return SharedStorageConfig(
        timesteps=T, max_num_slots=N, input_shape=(OBS,), output_shape=(ACT,),
        device=dev, input_dtype="float32", output_dtype="float32",
        buffer_name=name, extra_tensors=_specs(), use_separate_process=True, num_shards=1)


def _owner(name, dev, ready, wdone, q):
    try:
        from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
        buf = SharedGPUStorage(config=_cfg(name, dev), role="owner", verbose=False)
        ready.set()
        if not wdone.wait(timeout=60):
            raise RuntimeError("owner: writer never signaled done")
        reader = SharedSlotBuffer(buf, slots=N)
        with reader.acquire_horizons(timeout=20) as h:
            q.put({"role": "owner",
                   "trunc": h["truncated"].detach().cpu().numpy().copy(),
                   "trunc_dtype": str(h["truncated"].dtype)})
        buf.close()
    except Exception as e:
        q.put({"role": "owner", "error": f"{e}\n{traceback.format_exc()}"})


def _writer(name, dev, ready, wdone, q):
    try:
        from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
        if not ready.wait(timeout=30):
            raise RuntimeError("writer: owner never signaled ready")
        buf = None
        for _ in range(80):
            try:
                buf = SharedGPUStorage(config=_cfg(name, dev), role="writer", verbose=False)
                break
            except Exception:
                time.sleep(0.05)
        assert buf is not None, "writer: failed to attach"
        d = torch.device(dev)
        s, c = buf.claim_slots(worker_id=0, num_slots=N, block=True, timeout=15)
        for t in range(T):
            buf.add_pre_step(slot_start=s, slot_count=c, timestep=t,
                             dones=torch.zeros(N, dtype=torch.bool, device=d),
                             observations=torch.randn(N, OBS, device=d))
            # truncated buffer is bool; write it as FLOAT (what the rollout does),
            # alternating 1.0/0.0 so the cast is observable.
            trunc_f = (torch.arange(N, device=d) % 2).float()
            buf.add_post_step(slot_start=s, slot_count=c, timestep=t,
                              actions=torch.randn(N, ACT, device=d),
                              rewards=torch.randn(N, device=d),
                              truncated=trunc_f)
        buf.set_last_dones(s, c, torch.zeros(N, dtype=torch.bool, device=d))
        # flush_pending_copies here — hangs if the copy process died.
        buf.mark_complete(s, c)
        wdone.set()
        q.put({"role": "writer", "ok": True})
        buf.close()
    except Exception as e:
        q.put({"role": "writer", "error": f"{e}\n{traceback.format_exc()}"})
        wdone.set()


@pytest.mark.skipif(torch.cuda.device_count() < 2,
                    reason="Requires 2 GPUs for cross-GPU P2P")
def test_p2p_dtype_mismatch_does_not_kill_copy_process():
    mp.set_start_method("spawn", force=True)
    name = f"test_p2p_dtype_{os.getpid()}"
    ready, wdone, q = mp.Event(), mp.Event(), mp.Queue()
    o = mp.Process(target=_owner, args=(name, "cuda:1", ready, wdone, q))
    w = mp.Process(target=_writer, args=(name, "cuda:0", ready, wdone, q))
    o.start(); w.start()
    res = []
    for _ in range(2):
        try:
            res.append(q.get(timeout=120))
        except Exception:
            pass
    w.join(timeout=30); o.join(timeout=30)
    if w.exitcode is None:
        w.terminate(); w.join(timeout=5)
    if o.exitcode is None:
        o.terminate(); o.join(timeout=5)
    by = {r["role"]: r for r in res}
    # Writer must not hang at mark_complete (the pre-fix failure mode).
    assert w.exitcode == 0, f"writer exit={w.exitcode} (None=hung on flush ack)"
    assert "writer" in by and "error" not in by["writer"], by.get("writer")
    assert "owner" in by and "error" not in by["owner"], by.get("owner")
    # Value round-trips, cast to the declared bool dtype.
    assert by["owner"]["trunc_dtype"] == "torch.bool", by["owner"]["trunc_dtype"]
    trunc = by["owner"]["trunc"]                    # [T, N] bool
    expected = (np.arange(N) % 2).astype(bool)
    for t in range(T):
        assert np.array_equal(trunc[t], expected), f"t={t}: {trunc[t][:8]} vs {expected[:8]}"
