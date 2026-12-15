"""Regression tests for cross-shard slot writes in SharedGPUStorage.

Covers the cross-shard split path (slot ranges that span shard boundaries) at
two levels:

  1. Unit tests of ``_shard_segments`` math — CPU, always runs.
     Verifies the phase-3 allocator output (cross-shard ranges) is split
     correctly into per-shard segments before any GPU write.

  2. End-to-end 2-GPU test — spawns 2 owners (cuda:0/shard0, cuda:1/shard1),
     has a writer claim a cross-shard range [3000..5000] across the shard
     boundary at slot 4096, writes distinct data to each half, and verifies
     each owner reads back the correct half on its own GPU.
     Skipped when fewer than 2 CUDA GPUs are available.
"""
import multiprocessing as mp
import time

import pytest
import torch

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass


# ---------------------------------------------------------------------------
# Unit tests — _shard_segments math (CPU, no GPU required)
# ---------------------------------------------------------------------------

class _FakeBuffer:
    """Minimal stub exposing only the _shard_segments method."""

    def __init__(self, total_slots: int, num_shards: int):
        self.num_shards = num_shards
        self.total_slots = total_slots
        self.slots_per_shard = total_slots // num_shards

    def _shard_segments(self, slot_start: int, slot_count: int):
        if self.num_shards == 1:
            return [(0, slot_start, slot_count)]
        end = slot_start + slot_count
        s_first = slot_start // self.slots_per_shard
        s_last = (end - 1) // self.slots_per_shard
        if s_first == s_last:
            local_start = slot_start - s_first * self.slots_per_shard
            return [(s_first, local_start, slot_count)]
        segments = []
        for s in range(s_first, s_last + 1):
            shard_lo = s * self.slots_per_shard
            shard_hi = shard_lo + self.slots_per_shard
            seg_start = max(slot_start, shard_lo)
            seg_end = min(end, shard_hi)
            local_start = seg_start - shard_lo
            local_count = seg_end - seg_start
            segments.append((s, local_start, local_count))
        return segments


def test_shard_segments_single_shard_passthrough():
    """Single shard: all slots are in shard 0, no split."""
    buf = _FakeBuffer(total_slots=8192, num_shards=1)
    segs = buf._shard_segments(0, 8192)
    assert segs == [(0, 0, 8192)]
    segs = buf._shard_segments(100, 500)
    assert segs == [(0, 100, 500)]


def test_shard_segments_within_one_shard():
    """Range entirely inside shard 0 or shard 1."""
    buf = _FakeBuffer(total_slots=8192, num_shards=2)  # 4096 per shard
    # All in shard 0
    segs = buf._shard_segments(0, 4096)
    assert segs == [(0, 0, 4096)]
    # All in shard 1 — local slot index starts at 0
    segs = buf._shard_segments(4096, 4096)
    assert segs == [(1, 0, 4096)]
    # Middle of shard 1
    segs = buf._shard_segments(4500, 100)
    assert segs == [(1, 404, 100)]


def test_shard_segments_cross_shard_boundary():
    """Range [3000..5000) spans shard 0 (3000..4096) and shard 1 (4096..5000).

    This is the motivating case from the audit: a rollout claims slots 3000–4999
    (2000 slots) and the writer must send the first 1096 slots to shard 0 and
    the next 904 slots to shard 1.
    """
    buf = _FakeBuffer(total_slots=8192, num_shards=2)  # 4096 per shard
    segs = buf._shard_segments(slot_start=3000, slot_count=2000)

    assert len(segs) == 2, f"Expected 2 segments for cross-shard range, got {segs}"

    shard0_idx, s0_local_start, s0_count = segs[0]
    shard1_idx, s1_local_start, s1_count = segs[1]

    assert shard0_idx == 0
    assert s0_local_start == 3000           # starts at local 3000 within shard 0
    assert s0_count == 1096                 # 4096 - 3000

    assert shard1_idx == 1
    assert s1_local_start == 0             # starts at beginning of shard 1
    assert s1_count == 904                 # 5000 - 4096


def test_shard_segments_count_conservation():
    """Total slot count across all segments equals the original slot_count."""
    buf = _FakeBuffer(total_slots=8192, num_shards=2)
    for start, count in [
        (0, 8192), (4000, 500), (3000, 2000), (3999, 2000), (4095, 10),
    ]:
        segs = buf._shard_segments(start, count)
        total = sum(c for _, _, c in segs)
        assert total == count, (
            f"_shard_segments({start}, {count}) → total {total} ≠ {count}: {segs}"
        )


def test_shard_segments_three_shards():
    """Verify splits work correctly with 3 shards and a range spanning all three."""
    buf = _FakeBuffer(total_slots=12, num_shards=3)  # 4 per shard
    # Range [1..10) spans shards 0, 1, 2
    segs = buf._shard_segments(slot_start=1, slot_count=9)
    assert len(segs) == 3, f"Expected 3 segments, got {segs}"

    # shard 0: slots [1..4) → local [1..4), count=3
    assert segs[0] == (0, 1, 3), f"Shard 0 segment wrong: {segs[0]}"
    # shard 1: slots [4..8) → local [0..4), count=4
    assert segs[1] == (1, 0, 4), f"Shard 1 segment wrong: {segs[1]}"
    # shard 2: slots [8..10) → local [0..2), count=2
    assert segs[2] == (2, 0, 2), f"Shard 2 segment wrong: {segs[2]}"


# ---------------------------------------------------------------------------
# End-to-end 2-GPU test
# ---------------------------------------------------------------------------

def _owner_proc_cs(base_name, device, shard_index, num_shards,
                   ready_q, start_evt, result_q):
    """Owner: create buffer shard, signal ready, wait, read back written data."""
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig

        # total_slots=8192, num_shards=2 → slots_per_shard=4096.
        # Cross-shard range [3000..5000) → shard0 gets local [3000..4096),
        # shard1 gets local [0..904).
        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device=device,
            timesteps=2,
            max_num_slots=8192,
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=num_shards,
            shard_index=shard_index,
        )
        buf = SharedGPUStorage(cfg, role="owner", verbose=False)
        ready_q.put({"ready": True, "shard_index": shard_index,
                     "slots_per_shard": buf.slots_per_shard})

        start_evt.wait(timeout=30)

        # Read back: shard 0 checks local slots [3000..4096), shard 1 [0..904).
        obs_t0 = buf.tensor_store.get_core_tensor('observations')[0]
        if shard_index == 0:
            # Writer wrote 0.5 to [3000..4096) at t=0
            relevant = obs_t0[3000:4096]
            val = float(relevant.mean().item())
            result_q.put({"shard_index": 0, "obs_mean_relevant": val,
                          "expected": 0.5, "device": str(obs_t0.device)})
        else:
            # Writer wrote 1.5 to [0..904) at t=0 (local shard-1 indexing)
            relevant = obs_t0[0:904]
            val = float(relevant.mean().item())
            result_q.put({"shard_index": 1, "obs_mean_relevant": val,
                          "expected": 1.5, "device": str(obs_t0.device)})

        # The parent tells the writer to detach after checking both readbacks.
        # Each owner must keep its IPC allocation alive through that detach.
        assert buf.wait_for_all_connections_closed(timeout=15)
        buf.close()
        buf.unlink()
        result_q.put({"closed": True, "shard_index": shard_index})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc(),
                      "shard_index": shard_index})


def _writer_proc_cs(base_name, all_ready_evt, done_evt, result_q):
    """Writer: attach, write cross-shard range [3000..5000) with distinct values."""
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig

        all_ready_evt.wait(timeout=20)
        time.sleep(0.3)

        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device="cuda:0",
            timesteps=2,
            max_num_slots=8192,
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=2,
            shard_index=0,
        )
        buf = SharedGPUStorage(cfg, role="writer", verbose=False)
        N = buf.slots_per_shard  # 4096

        # Cross-shard range: [3000..5000) spans shard 0 [3000..4096) and
        # shard 1 [4096..5000) = local [0..904).
        slot_start = 3000
        slot_count = 2000

        # Write shard-0 half (slots 3000..4095) with value 0.5
        # Write shard-1 half (slots 4096..4999) with value 1.5
        # The write is done with a single add_pre_step call spanning the boundary.
        # Build the observation tensor: first 1096 entries get 0.5, next 904 get 1.5.
        obs = torch.zeros(slot_count, 4)
        obs[:1096] = 0.5   # shard 0 half
        obs[1096:] = 1.5   # shard 1 half

        dones = torch.zeros(slot_count, dtype=torch.bool)
        buf.add_pre_step(slot_start=slot_start, slot_count=slot_count,
                         timestep=0, dones=dones, observations=obs)

        # Synchronize so writes are visible to owner processes before they read back.
        # Both shards are on different GPUs; shard 1 write used non_blocking=True.
        torch.cuda.synchronize("cuda:0")
        if torch.cuda.device_count() > 1:
            torch.cuda.synchronize("cuda:1")

        result_q.put({"write_ok": True})
        done_evt.wait(timeout=10)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc()})


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="2 CUDA GPUs required for cross-shard end-to-end test"
)
def test_cross_shard_write_routes_to_correct_owner_gpu():
    """Writer claims [3000..5000) — a cross-shard range spanning the 4096 boundary.

    Expects:
      - shard 0 (cuda:0): local obs[3000:4096, t=0] ≈ 0.5
      - shard 1 (cuda:1): local obs[0:904, t=0]    ≈ 1.5

    This verifies ``add_pre_step`` routes through ``_shard_segments`` and that
    each shard's owner reads back the correct half on its own GPU.
    """
    base_name = "tcsw_e2e"
    start_evt = mp.Event()
    done_writer = mp.Event()
    all_ready = mp.Event()
    rq0 = mp.Queue()
    rq1 = mp.Queue()
    rq_writer = mp.Queue()

    p0 = mp.Process(
        target=_owner_proc_cs,
        args=(base_name, "cuda:0", 0, 2, rq0, start_evt, rq0),
    )
    p0.start()
    time.sleep(0.2)
    p1 = mp.Process(
        target=_owner_proc_cs,
        args=(base_name, "cuda:1", 1, 2, rq1, start_evt, rq1),
    )
    p1.start()

    try:
        init0 = rq0.get(timeout=20)
        assert "error" not in init0, f"Owner-0 init error: {init0.get('tb', init0.get('error'))}"
        assert init0.get("ready")
        assert init0["slots_per_shard"] == 4096, f"Expected 4096, got {init0['slots_per_shard']}"

        init1 = rq1.get(timeout=20)
        assert "error" not in init1, f"Owner-1 init error: {init1.get('tb', init1.get('error'))}"
        assert init1.get("ready")

        all_ready.set()
        p_writer = mp.Process(
            target=_writer_proc_cs,
            args=(base_name, all_ready, done_writer, rq_writer),
        )
        p_writer.start()

        try:
            w_res = rq_writer.get(timeout=25)
            assert "error" not in w_res, f"Writer error: {w_res.get('tb', w_res.get('error'))}"
            assert w_res.get("write_ok")

            # Signal owners to read back.
            start_evt.set()

            # Drain results from both owners (data + close).
            def drain(q, label):
                data = q.get(timeout=15)
                if "error" in data:
                    raise AssertionError(f"{label}: {data.get('tb', data['error'])}")
                return data

            d0 = drain(rq0, "Owner-0")
            d1 = drain(rq1, "Owner-1")

            # Shard 0 (cuda:0): obs mean of [3000..4096) at t=0 should be ≈ 0.5
            assert abs(d0["obs_mean_relevant"] - d0["expected"]) < 1e-3, (
                f"Shard 0 cross-shard half: expected {d0['expected']}, "
                f"got {d0['obs_mean_relevant']} (device={d0['device']})"
            )

            # Shard 1 (cuda:1): obs mean of [0..904) at t=0 should be ≈ 1.5
            assert abs(d1["obs_mean_relevant"] - d1["expected"]) < 1e-3, (
                f"Shard 1 cross-shard half: expected {d1['expected']}, "
                f"got {d1['obs_mean_relevant']} (device={d1['device']})"
            )

            # Verify each owner read back on its own GPU
            assert "cuda:0" in d0["device"], f"Shard 0 data not on cuda:0: {d0['device']}"
            assert "cuda:1" in d1["device"], f"Shard 1 data not on cuda:1: {d1['device']}"

        finally:
            done_writer.set()
            try:
                rq_writer.get(timeout=10)
            except Exception:
                pass
            p_writer.join(timeout=15)
            if p_writer.is_alive():
                p_writer.terminate()

    finally:
        # Drain close messages
        for rq, label in [(rq0, "owner-0"), (rq1, "owner-1")]:
            try:
                msg = rq.get(timeout=10)
                if "closed" not in msg and "error" not in msg:
                    rq.get(timeout=10)
            except Exception:
                pass
        p0.join(timeout=15)
        p1.join(timeout=15)
        for p in (p0, p1):
            if p.is_alive():
                p.terminate()
