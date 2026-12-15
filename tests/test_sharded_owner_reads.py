"""Regression tests for owner-side read / consume path with sharded buffers.

Covers the three bugs fixed in acquire_horizons + context release:

  Bug 1 — expected_slots ignored num_shards:
    Learner waited for num_envs (total) complete slots, but each owner only
    has slots_per_shard. acquire_horizons either timed out or
    returned slot indices spanning shards the owner doesn't have storage for.

  Bug 2 — acquire_horizons sliced with global indices:
    tensor_store is sized to slots_per_shard; slicing with global indices
    [4096:8192] against a tensor of size 4096 returns an empty view for any
    owner whose shard is not at global offset 0.

  Bug 3 — context release was rank-0-only:
    Only rank 0 consumed its slot indices, leaving rank 1's slots permanently
    in COMPLETE state so SlotManager ran out of empties after one iteration.

Each test spawns two owner processes (cuda:0 / shard 0, cuda:1 / shard 1)
plus one writer process, exercises acquire_horizons independently
on each owner, and verifies:
  - num_slots == slots_per_shard (not total)
  - slot_indices are the correct GLOBAL values for the respective shard
  - observations tensor has shape (T, slots_per_shard, *input_shape)
  - slot_status returns to EMPTY after context release on each rank

Requires 2 CUDA-capable GPUs; skipped otherwise.
"""
import multiprocessing as mp
import time

import numpy as np
import pytest
import torch

from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass


# ---------------------------------------------------------------------------
# Owner subprocess
# ---------------------------------------------------------------------------

def _owner_read_proc(base_name, device, shard_index, num_shards,
                     ready_q, start_evt, result_q):
    """Owner: create buffer, signal ready, wait for start, call acquire_horizons,
    call context release, report results."""
    try:
        from dex_scale.replay_buffers import BufferConfig, SharedStorageConfig, SharedGPUStorage

        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device=device,
            timesteps=4,
            max_num_slots=16,   # TOTAL; slots_per_shard = 8 with num_shards=2
            input_shape=(3,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=num_shards,
            shard_index=shard_index,
            replay_buffer=BufferConfig(claim_locality="prefer"),   # one cuda:0 writer fills both shards
        )
        buf = SharedGPUStorage(cfg, role="owner", verbose=False)

        slots_per_shard = buf.slots_per_shard  # 8
        ready_q.put({"ready": True, "shard_index": shard_index,
                     "slots_per_shard": slots_per_shard})

        # Wait until writer signals all slots are complete.
        start_evt.wait(timeout=30)

        # Each owner waits for exactly its own shard's worth of slots.
        reader = SharedSlotBuffer(buf, slots=slots_per_shard)
        with reader.acquire_horizons(timeout=15) as data:

            # Report shape and index info BEFORE consume so the test can check them.
            obs = data["observations"]
            slot_idx = np.asarray(data["slot_indices"]).tolist()  # CPU numpy (release indexes CPU metadata)
            result_q.put({
                "shard_index": shard_index,
                "num_slots": data["num_slots"],
                "obs_shape": list(obs.shape),
                "slot_indices": slot_idx,
                "obs_mean": float(obs.float().mean().item()),
            })

            # Consume (release) the slots.

        # After consume, all slot_status in [shard_lo, shard_hi) should be EMPTY.
        from dex_scale.replay_buffers.shared_metadata import STATUS_EMPTY
        shard_lo = shard_index * slots_per_shard
        shard_hi = shard_lo + slots_per_shard
        statuses = buf.slot_manager.metadata.slot_status[shard_lo:shard_hi].tolist()
        all_empty = all(s == STATUS_EMPTY for s in statuses)
        result_q.put({"shard_index": shard_index, "all_empty_after_consume": all_empty,
                      "statuses": statuses})

        buf.close()
        buf.unlink()
        result_q.put({"closed": True, "shard_index": shard_index})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc(),
                      "shard_index": shard_index})


# ---------------------------------------------------------------------------
# Writer subprocess
# ---------------------------------------------------------------------------

def _writer_read_proc(base_name, all_ready_evt, start_evt, done_evt, result_q):
    """Writer: attach, claim slots for both shards, write distinguishable
    observation data, mark all slots COMPLETE, then signal owners to read."""
    try:
        from dex_scale.replay_buffers import BufferConfig, SharedStorageConfig, SharedGPUStorage

        all_ready_evt.wait(timeout=20)
        time.sleep(0.3)  # let IPC handles flush

        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device="cuda:0",
            timesteps=4,
            max_num_slots=16,
            input_shape=(3,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=2,
            shard_index=0,
            replay_buffer=BufferConfig(claim_locality="prefer"),   # this one writer stands in for a writer per shard
        )
        buf = SharedGPUStorage(cfg, role="writer", verbose=False)
        N = buf.slots_per_shard  # 8

        # Claim shard-0 slots — sequential first-fit starts at global 0
        s0_start, s0_count = buf.claim_slots(worker_id=1, num_slots=N)
        assert s0_start == 0 and s0_count == N, \
            f"first claim: expected (0, {N}), got ({s0_start}, {s0_count})"

        # Claim shard-1 slots — sequential first-fit starts at global N (next empty run)
        s1_start, s1_count = buf.claim_slots(worker_id=2, num_slots=N)
        assert s1_start == N and s1_count == N, \
            f"second claim: expected ({N}, {N}), got ({s1_start}, {s1_count})"

        # Write distinguishable observations: shard 0 → 1.0, shard 1 → 2.0
        for t in range(4):
            obs0 = torch.full((N, 3), 1.0)
            buf.add_pre_step(slot_start=s0_start, slot_count=N, timestep=t,
                             dones=torch.zeros(N, dtype=torch.bool), observations=obs0)
            obs1 = torch.full((N, 3), 2.0)
            buf.add_pre_step(slot_start=s1_start, slot_count=N, timestep=t,
                             dones=torch.zeros(N, dtype=torch.bool), observations=obs1)
            act = torch.zeros(N, 2)
            rew = torch.zeros(N)
            buf.add_post_step(slot_start=s0_start, slot_count=N, timestep=t,
                              actions=act, rewards=rew)
            buf.add_post_step(slot_start=s1_start, slot_count=N, timestep=t,
                              actions=act, rewards=rew)

        last_obs0 = torch.full((N, 3), 0.0)
        buf.set_last_obs(slot_start=s0_start, slot_count=N, last_obs=last_obs0)
        buf.set_last_dones(slot_start=s0_start, slot_count=N,
                           last_dones=torch.zeros(N, dtype=torch.bool))
        buf.set_last_obs(slot_start=s1_start, slot_count=N, last_obs=last_obs0.clone())
        buf.set_last_dones(slot_start=s1_start, slot_count=N,
                           last_dones=torch.zeros(N, dtype=torch.bool))

        # Mark both ranges COMPLETE (transitions FILLING → COMPLETE)
        buf.slot_manager.mark_complete(s0_start, N)
        buf.slot_manager.mark_complete(s1_start, N)

        result_q.put({"write_ok": True, "s0_start": s0_start, "s1_start": s1_start})

        # Signal owners to start reading
        start_evt.set()

        done_evt.wait(timeout=30)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc()})
        start_evt.set()  # unblock owners even on error


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="2 CUDA GPUs required"
)
def test_owner_reads_own_shard():
    """Each owner's acquire_horizons returns only its own shard's
    slots, with tensor shape (T, slots_per_shard, *) and correct observations.
    context release on each owner frees its own shard's slots.

    Verifies fixes for three bugs:
      Bug 1: expected_slots should be slots_per_shard, not num_envs.
      Bug 2: tensor slicing must use local (shard-relative) indices.
      Bug 3: context release must run on every rank (not rank-0-only).
    """
    base_name = "tsor_owner_reads"
    all_ready = mp.Event()
    start_evt = mp.Event()
    done_writer = mp.Event()
    rq0 = mp.Queue()
    rq1 = mp.Queue()
    rq_writer = mp.Queue()

    p0 = mp.Process(
        target=_owner_read_proc,
        args=(base_name, "cuda:0", 0, 2, rq0, start_evt, rq0),
    )
    p0.start()
    time.sleep(0.2)
    p1 = mp.Process(
        target=_owner_read_proc,
        args=(base_name, "cuda:1", 1, 2, rq1, start_evt, rq1),
    )
    p1.start()

    try:
        # Wait for both owners to signal ready
        init0 = rq0.get(timeout=20)
        assert "error" not in init0, f"Owner-0 init error: {init0.get('tb', init0.get('error'))}"
        assert init0.get("ready"), f"Owner-0 not ready: {init0}"
        slots_per_shard = init0["slots_per_shard"]  # should be 8

        init1 = rq1.get(timeout=20)
        assert "error" not in init1, f"Owner-1 init error: {init1.get('tb', init1.get('error'))}"
        assert init1.get("ready"), f"Owner-1 not ready: {init1}"

        assert slots_per_shard == 8, f"Expected slots_per_shard=8, got {slots_per_shard}"

        # Start writer
        all_ready.set()
        p_writer = mp.Process(
            target=_writer_read_proc,
            args=(base_name, all_ready, start_evt, done_writer, rq_writer),
        )
        p_writer.start()

        try:
            # Writer confirms data written + slots marked complete
            w_res = rq_writer.get(timeout=25)
            assert "error" not in w_res, \
                f"Writer error: {w_res.get('tb', w_res.get('error'))}"
            assert w_res.get("write_ok"), f"Writer not ok: {w_res}"

            # Both owners should now return from acquire_horizons.
            # Collect read results (two per owner: data dict + consume-verify).
            # Use a 15 s timeout per message.

            def drain(q, label):
                data_msg = q.get(timeout=15)
                if "error" in data_msg:
                    raise AssertionError(
                        f"{label} read error: {data_msg.get('tb', data_msg['error'])}"
                    )
                consume_msg = q.get(timeout=15)
                if "error" in consume_msg:
                    raise AssertionError(
                        f"{label} consume error: {consume_msg.get('tb', consume_msg['error'])}"
                    )
                return data_msg, consume_msg

            d0, c0 = drain(rq0, "Owner-0")
            d1, c1 = drain(rq1, "Owner-1")

            # --- Bug 2 regression: num_slots == slots_per_shard (8), not 16 ---
            assert d0["num_slots"] == slots_per_shard, (
                f"Owner-0 num_slots: expected {slots_per_shard}, got {d0['num_slots']}"
            )
            assert d1["num_slots"] == slots_per_shard, (
                f"Owner-1 num_slots: expected {slots_per_shard}, got {d1['num_slots']}"
            )

            # --- Bug 2 regression: obs shape is (T, slots_per_shard, input_shape) ---
            assert d0["obs_shape"] == [4, slots_per_shard, 3], (
                f"Owner-0 obs shape: expected [4, {slots_per_shard}, 3], got {d0['obs_shape']}"
            )
            assert d1["obs_shape"] == [4, slots_per_shard, 3], (
                f"Owner-1 obs shape: expected [4, {slots_per_shard}, 3], got {d1['obs_shape']}"
            )

            # --- Observations are non-zero (shard 0 → 1.0, shard 1 → 2.0) ---
            assert abs(d0["obs_mean"] - 1.0) < 1e-4, (
                f"Owner-0 obs mean: expected 1.0, got {d0['obs_mean']}"
            )
            assert abs(d1["obs_mean"] - 2.0) < 1e-4, (
                f"Owner-1 obs mean: expected 2.0, got {d1['obs_mean']}"
            )

            # --- slot_indices: owner 0 gets global [0..7], owner 1 gets [8..15] ---
            assert d0["slot_indices"] == list(range(0, slots_per_shard)), (
                f"Owner-0 slot_indices: expected {list(range(0, slots_per_shard))}, "
                f"got {d0['slot_indices']}"
            )
            assert d1["slot_indices"] == list(range(slots_per_shard, 2 * slots_per_shard)), (
                f"Owner-1 slot_indices: expected "
                f"{list(range(slots_per_shard, 2 * slots_per_shard))}, "
                f"got {d1['slot_indices']}"
            )

            # --- Bug 3 regression: after context release slots return to EMPTY ---
            assert c0["all_empty_after_consume"], (
                f"Owner-0 slots not empty after consume: {c0['statuses']}"
            )
            assert c1["all_empty_after_consume"], (
                f"Owner-1 slots not empty after consume: {c1['statuses']}"
            )

        finally:
            done_writer.set()
            try:
                rq_writer.get(timeout=10)  # closed msg
            except Exception:
                pass
            p_writer.join(timeout=15)
            if p_writer.is_alive():
                p_writer.terminate()

    finally:
        # Drain close messages from owners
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
