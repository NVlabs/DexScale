"""Hardening pins for the GPU backing's per-draw path: a bad PER priority
fails loud, the per-draw report is one atomic snapshot, close() ends an
in-flight draw's leases, and the leases outlive the gather's CUDA work.
"""
import gc
import uuid

import numpy as np
import pytest
import torch
from dex_rl.buffers.sampling import UniformWindows
from dex_rl.core.types import TensorSpec

from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from dex_scale.replay_buffers import SharedStorageConfig, SharedGPUStorage, BufferConfig
from dex_scale.replay_buffers.tensor_store import StorageTensorSpec as HostSpec

pytestmark = [pytest.mark.replay_buffer, pytest.mark.gpu,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

T, N, ROUNDS, OBS, ACT = 8, 16, 4, 2, 1
INFO_SPECS = {"ep_return": {"shape": (), "dtype": "float32", "is_scalar_aggregate": True}}


def _pool(with_info: bool = False):
    extra = [HostSpec("info_ep_return", (), per_timestep=True, is_scalar_aggregate=True)] if with_info else []
    cfg = SharedStorageConfig(
        buffer_name=f"hard_{uuid.uuid4().hex[:8]}", device="cuda:0", timesteps=T, max_num_slots=N * ROUNDS,
        input_shape=(OBS,), output_shape=(ACT,), use_separate_process=False, extra_tensors=extra,
        replay_buffer=BufferConfig(retention="RecycleOldest", flow_control=None, learner_read="zero_copy",
                                         min_complete_slots=N, round_slots=N, seed=0))
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    backing = SharedSlotBuffer(gpu, specs=[TensorSpec("obs", (OBS,)), TensorSpec("action", (ACT,)), TensorSpec("reward", ()),
                               TensorSpec("done", (), dtype="bool")], obs_keys=["obs"], slots=N, block=N, info_specs=INFO_SPECS if with_info else {})
    backing.check_composition(UniformWindows(), "window", min_draw_span=2)
    for v in range(ROUNDS):
        start, count = gpu.slot_manager.claim_slots(worker_id=1, num_slots=N, block=False)
        assert count == N
        gpu.slot_manager.mark_complete(start, N, policy_version=v, worker_id=1)
    return gpu, backing


def _close(gpu, backing):
    backing.close()
    gpu.close()
    gpu.unlink()


def test_a_bad_priority_is_refused_at_the_write():
    gpu, backing = _pool()
    try:
        backing.write_priorities(np.arange(N), np.full(N, 2.0))            # a good write lands
        assert (gpu.slot_manager.metadata.slot_priority[:N] == 2.0).all()
        with pytest.raises(ValueError, match="priority value"):
            backing.write_priorities(np.arange(N), np.ones(N - 1))
        with pytest.raises(ValueError, match="finite"):
            backing.write_priorities(np.arange(N), np.full(N, np.nan))
        with pytest.raises(ValueError, match=">= 0"):
            backing.write_priorities(np.arange(N), np.full(N, -1.0))
        with pytest.raises(IndexError, match="out of range"):
            backing.write_priorities(np.array([N * ROUNDS]), np.ones(1))
        assert (gpu.slot_manager.metadata.slot_priority[:N] == 2.0).all(), "a refused write must not partially land"
    finally:
        _close(gpu, backing)


def test_draw_report_reads_and_resets_the_aggregates_in_one_snapshot():
    gpu, backing = _pool(with_info=True)
    try:
        vals = torch.full((T,), 3.0, device=gpu.device)
        md = gpu.slot_manager.metadata
        for _ in range(2):                                                   # two writer flushes, as commit_scalar_aggregates does
            md.acquire_lock()
            try:
                gpu.tensor_store.extra_tensors["info_ep_return"] += vals
                md.increment_shard_contributions(gpu.shard_index)
            finally:
                md.release_lock()
        report = backing.draw_report()
        assert report.contributions == 2
        assert torch.equal(report.info["info_ep_return"], vals * 2)
        assert report.complete_slots == N * ROUNDS and report.inserted_transitions == N * ROUNDS * T
        again = backing.draw_report()                                        # the take reset both together
        assert again.contributions == 0 and float(again.info["info_ep_return"].sum()) == 0.0
    finally:
        _close(gpu, backing)


def test_close_ends_an_in_flight_draw_and_leaks_nothing_over_cycles():
    """A learner torn down mid-draw must not leave leases (a leased slot can
    never be recycled); N attach/draw/close cycles hold GPU memory flat."""
    gpu, backing = _pool()
    table = gpu.slot_manager.table
    try:
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        for cycle in range(12):
            b = SharedSlotBuffer(gpu, specs=[TensorSpec("obs", (OBS,)), TensorSpec("action", (ACT,)), TensorSpec("reward", ()),
                                 TensorSpec("done", (), dtype="bool")], obs_keys=["obs"], slots=N, block=N, info_specs={})
            b.check_composition(UniformWindows(), "window", min_draw_span=2)
            rows, cols = b.draw_anchors(UniformWindows(), 8, span=2)
            b.gather(rows, cols, ["reward"])
            assert (table.lease > 0).any(), "the draw leased its anchors"
            b.close()                                                        # no _end_draw: close must release
            assert (table.lease == 0).all(), f"cycle {cycle}: leases survived close()"
            del b, rows, cols
            gc.collect()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() <= baseline + 1 << 20, f"cycle {cycle}: GPU memory grew"
    finally:
        _close(gpu, backing)


def test_leases_end_only_after_the_gathers_cuda_work_completed():
    """finish_window_draw must synchronize the gather's event BEFORE releasing:
    a reordering would let a writer refill the slot under a still-running
    gather (torn read). Pinned with a long kernel queued behind the gather."""
    gpu, backing = _pool()
    sm = gpu.slot_manager
    try:
        rows, cols = backing.draw_anchors(UniformWindows(), 8, span=2)
        backing.gather(rows, cols, ["reward"])
        marker = torch.cuda.Event()
        torch.cuda._sleep(200_000_000)                                       # ~0.1 s of GPU time behind the gather
        marker.record()
        original = sm.account_window_draw
        seen = {}

        def _account(anchors, window):
            seen["kernel_done_at_release"] = marker.query()                  # the release must see the work finished
            original(anchors, window)

        sm.account_window_draw = _account
        assert not marker.query(), "the sleep kernel already finished: the pin has nothing to order"
        backing.end_draw()
        assert seen["kernel_done_at_release"] is True
        assert (sm.table.lease == 0).all()
    finally:
        _close(gpu, backing)
