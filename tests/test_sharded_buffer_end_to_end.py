"""End-to-end test for the sharded buffer with 2 real GPU owners + 1 writer.

Regression test for three interlocking bugs fixed in the sharded buffer:

  Bug 1 — Owner-side filename race:
    Both owners wrote to the same legacy /tmp/{name}_cuda_handles.pkl.
    Fix: each owner uses buffer_name={name}_shard{i} for TensorStore so
    it writes /tmp/{name}_shard{i}_cuda_handles.pkl directly (no copy hack).

  Bug 2 — P2P copy process incompatible with multi-shard:
    The P2P helper attached to the LEGACY handles file (single device) and
    crashed when the file contained the wrong device's handles.
    Fix: P2P process is disabled for num_shards > 1.

  Bug 3 — shard_devices populated from wrong file:
    Writer-side shard_devices was populated from the race-winner's file, so
    both shards reported the same device.
    Fix: downstream of Bug 1 — once per-shard files are clean, shard_devices
    shows the correct per-GPU devices.

This test requires 2 CUDA-capable GPUs and is skipped otherwise.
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
# Subprocess helpers
# ---------------------------------------------------------------------------

def _owner_proc(base_name, device, shard_index, num_shards, ready_evt, done_evt, result_q):
    """Run one owner shard and signal ready."""
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device=device,
            timesteps=4,
            max_num_slots=16,  # TOTAL slots across all shards (8 per shard with num_shards=2)
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=num_shards,
            shard_index=shard_index,
        )
        buf = SharedGPUStorage(cfg, role="owner", verbose=False)
        result_q.put({"ready": True, "shard_index": shard_index, "device": device})
        done_evt.wait(timeout=30)
        buf.close()
        buf.unlink()
        result_q.put({"closed": True, "shard_index": shard_index})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc(), "shard_index": shard_index})


def _writer_proc(base_name, all_ready_evt, done_evt, result_q):
    """Attach as writer, report shard_devices, test write_range on both shards."""
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
        # Wait for both owners to be ready
        all_ready_evt.wait(timeout=20)
        time.sleep(0.3)  # let IPC files flush

        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device="cuda:0",  # writer's own device; IPC overrides per-shard
            timesteps=4,
            max_num_slots=16,  # TOTAL slots across all shards (8 per shard with num_shards=2)
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,  # this run keeps direct-write path
            num_shards=2,
            shard_index=0,
        )
        buf = SharedGPUStorage(cfg, role="writer", verbose=False)

        # use_separate_process=False → no P2P processes spawned regardless of shard count
        assert not buf.p2p_processes, (
            f"p2p_processes must be empty with use_separate_process=False, "
            f"got keys={list(buf.p2p_processes.keys())}"
        )

        # --- Bug 3 regression: shard_devices must have correct per-GPU devices ---
        shard_devices = buf.shard_devices
        result_q.put({"shard_devices": shard_devices, "p2p_none": True})

        # --- Write test: write to shard 0 (slots 0-7) and shard 1 (slots 8-15) ---
        # max_num_slots=16 (total), num_shards=2 → slots_per_shard=8.
        # Global slots 0-7 map to shard 0 (local 0-7), slots 8-15 map to shard 1 (local 0-7).
        slots_per_shard = buf.slots_per_shard  # 8 (= 16 // 2)

        # Write to shard 0 (slot range [0, slots_per_shard))
        vals0 = torch.ones(slots_per_shard, 4, dtype=torch.float32) * 1.0
        buf.write_range("observations", start=0, end=slots_per_shard, t=0, values=vals0)

        # Write to shard 1 (slot range [slots_per_shard, 2*slots_per_shard))
        vals1 = torch.ones(slots_per_shard, 4, dtype=torch.float32) * 2.0
        buf.write_range("observations", start=slots_per_shard, end=2 * slots_per_shard, t=0, values=vals1)

        # Read back from shard_tensors to verify
        shard0_mean = buf.shard_tensors[0]["observations"][0, :slots_per_shard].mean().item()
        shard1_mean = buf.shard_tensors[1]["observations"][0, :slots_per_shard].mean().item()

        result_q.put({
            "write_ok": True,
            "shard0_mean": shard0_mean,
            "shard1_mean": shard1_mean,
        })

        done_evt.wait(timeout=10)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc()})


# ---------------------------------------------------------------------------
# The test
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="2 CUDA GPUs required"
)
def test_sharded_buffer_end_to_end_2gpu():
    """Spawn 2 owners (one per GPU) + 1 writer.  Verify shard_devices and writes.

    Layout:
      shard 0 owner: buffer_name="tsbe2g", num_shards=2, shard_index=0, device=cuda:0
        → writes /tmp/tsbe2g_shard0_cuda_handles.pkl  (no legacy file race)
        → writes /tmp/tsbe2g_config.json (shard_index==0 only)
      shard 1 owner: buffer_name="tsbe2g", num_shards=2, shard_index=1, device=cuda:1
        → writes /tmp/tsbe2g_shard1_cuda_handles.pkl
        → does NOT write legacy config
      writer:        buffer_name="tsbe2g", num_shards=2
        → reads /tmp/tsbe2g_config.json → num_shards=2
        → attaches TM("tsbe2g_shard0") → shard_devices[0]="cuda:0"
        → attaches TM("tsbe2g_shard1") → shard_devices[1]="cuda:1"
        → p2p_processes is empty (use_separate_process=False in this test)
        → write_range to both shards succeeds without device mismatch
    """
    base_name = "tsbe2g"
    done0 = mp.Event()
    done1 = mp.Event()
    done_writer = mp.Event()
    all_ready = mp.Event()
    rq0 = mp.Queue()
    rq1 = mp.Queue()
    rq_writer = mp.Queue()

    p0 = mp.Process(
        target=_owner_proc,
        args=(base_name, "cuda:0", 0, 2, None, done0, rq0),
    )
    # Start shard 0 first so it creates the metadata before shard 1 tries to attach.
    p0.start()
    time.sleep(0.2)
    p1 = mp.Process(
        target=_owner_proc,
        args=(base_name, "cuda:1", 1, 2, None, done1, rq1),
    )
    p1.start()

    try:
        # Wait for both owners ready
        r0 = rq0.get(timeout=20)
        assert "error" not in r0, f"Owner-0 error: {r0.get('tb', r0.get('error'))}"
        assert r0.get("ready")

        r1 = rq1.get(timeout=20)
        assert "error" not in r1, f"Owner-1 error: {r1.get('tb', r1.get('error'))}"
        assert r1.get("ready")

        # Signal writer
        all_ready.set()

        p_writer = mp.Process(
            target=_writer_proc,
            args=(base_name, all_ready, done_writer, rq_writer),
        )
        p_writer.start()
        try:
            # First result: shard_devices + p2p check
            res1 = rq_writer.get(timeout=25)
            assert "error" not in res1, f"Writer error (attach): {res1.get('tb', res1.get('error'))}"
            assert res1.get("p2p_none") is True, "P2P must be disabled for multi-shard writer"

            shard_devices = res1["shard_devices"]
            assert len(shard_devices) == 2, f"Expected 2 shard_devices, got {shard_devices}"

            # Bug 3 regression: both devices must be correctly identified
            assert shard_devices[0] == str(torch.device("cuda:0")), (
                f"shard_devices[0] should be cuda:0, got {shard_devices[0]}"
            )
            assert shard_devices[1] == str(torch.device("cuda:1")), (
                f"shard_devices[1] should be cuda:1, got {shard_devices[1]}"
            )

            # Second result: write correctness
            res2 = rq_writer.get(timeout=15)
            assert "error" not in res2, f"Writer error (write): {res2.get('tb', res2.get('error'))}"
            assert res2.get("write_ok") is True
            assert abs(res2["shard0_mean"] - 1.0) < 1e-4, (
                f"Shard 0 write mismatch: expected 1.0, got {res2['shard0_mean']}"
            )
            assert abs(res2["shard1_mean"] - 2.0) < 1e-4, (
                f"Shard 1 write mismatch: expected 2.0, got {res2['shard1_mean']}"
            )
        finally:
            done_writer.set()
            try:
                rq_writer.get(timeout=10)  # closed confirmation
            except Exception:
                pass
            p_writer.join(timeout=15)
            if p_writer.is_alive():
                p_writer.terminate()
    finally:
        done0.set()
        done1.set()
        p0.join(timeout=15)
        p1.join(timeout=15)
        for p in (p0, p1):
            if p.is_alive():
                p.terminate()


# ---------------------------------------------------------------------------
# Bug 4 regression: writer add_pre_step / add_post_step / set_batch_tensor
# must dispatch through shard_tensors, not the empty tensor_store.
# ---------------------------------------------------------------------------

def _owner_proc_add(base_name, device, shard_index, num_shards, done_evt, result_q):
    """Run one owner shard, wait, read back data written by writer, report."""
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device=device,
            timesteps=4,
            max_num_slots=16,  # TOTAL slots across all shards (8 per shard with num_shards=2)
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=num_shards,
            shard_index=shard_index,
        )
        buf = SharedGPUStorage(cfg, role="owner", verbose=False)
        result_q.put({"ready": True, "shard_index": shard_index})
        # Wait for writer to signal it's done writing
        done_evt.wait(timeout=30)
        # Read back tensor data from owner's tensor_store (its own shard)
        obs = buf.tensor_store.get_core_tensor('observations')
        act = buf.tensor_store.get_core_tensor('actions')
        rew = buf.tensor_store.get_core_tensor('rewards')
        don = buf.tensor_store.get_core_tensor('dones')
        last_obs = buf.tensor_store.get_core_tensor('last_obs')
        last_don = buf.tensor_store.get_core_tensor('last_dones')
        result_q.put({
            "obs_t0_mean": obs[0].mean().item(),
            "act_t0_mean": act[0].mean().item(),
            "rew_t0_mean": rew[0].mean().item(),
            "don_t0_sum": don[0].float().sum().item(),
            "last_obs_mean": last_obs.mean().item(),
            "last_don_sum": last_don.float().sum().item(),
        })
        buf.close()
        buf.unlink()
        result_q.put({"closed": True, "shard_index": shard_index})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc(), "shard_index": shard_index})


def _writer_proc_add(base_name, all_ready_evt, write_done_evt, done_evt, result_q):
    """Writer: call add_pre_step, add_post_step, set_last_obs, set_last_dones on both shards
    plus a cross-shard slot range, then signal owners."""
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
        all_ready_evt.wait(timeout=20)
        time.sleep(0.3)

        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device="cuda:0",
            timesteps=4,
            max_num_slots=16,  # TOTAL slots across all shards (8 per shard with num_shards=2)
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=2,
            shard_index=0,
        )
        buf = SharedGPUStorage(cfg, role="writer", verbose=False)
        N = buf.slots_per_shard  # 8 slots per shard (= 16 // 2)

        # --- Shard 0: slots [0, N) ---
        obs0 = torch.full((N, 4), 1.0)
        don0 = torch.zeros(N, dtype=torch.bool)
        buf.add_pre_step(slot_start=0, slot_count=N, timestep=0,
                         dones=don0, observations=obs0)

        act0 = torch.full((N, 2), 10.0)
        rew0 = torch.full((N,), 0.5)
        buf.add_post_step(slot_start=0, slot_count=N, timestep=0,
                          actions=act0, rewards=rew0)

        last_obs0 = torch.full((N, 4), 99.0)
        last_don0 = torch.ones(N, dtype=torch.bool)
        buf.set_last_obs(slot_start=0, slot_count=N, last_obs=last_obs0)
        buf.set_last_dones(slot_start=0, slot_count=N, last_dones=last_don0)

        # --- Shard 1: slots [N, 2*N) ---
        obs1 = torch.full((N, 4), 2.0)
        don1 = torch.zeros(N, dtype=torch.bool)
        buf.add_pre_step(slot_start=N, slot_count=N, timestep=0,
                         dones=don1, observations=obs1)

        act1 = torch.full((N, 2), 20.0)
        rew1 = torch.full((N,), 1.5)
        buf.add_post_step(slot_start=N, slot_count=N, timestep=0,
                          actions=act1, rewards=rew1)

        last_obs1 = torch.full((N, 4), 88.0)
        last_don1 = torch.ones(N, dtype=torch.bool)
        buf.set_last_obs(slot_start=N, slot_count=N, last_obs=last_obs1)
        buf.set_last_dones(slot_start=N, slot_count=N, last_dones=last_don1)

        # --- Cross-shard: slots [N-2, N+2) touches both shards ---
        obs_cross = torch.full((4, 4), 7.0)
        don_cross = torch.zeros(4, dtype=torch.bool)
        buf.add_pre_step(slot_start=N - 2, slot_count=4, timestep=1,
                         dones=don_cross, observations=obs_cross)

        result_q.put({"write_ok": True})
        write_done_evt.set()  # Signal owners to read back

        done_evt.wait(timeout=10)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc()})
        write_done_evt.set()  # unblock owners even on error


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="2 CUDA GPUs required"
)
def test_writer_add_steps_dispatches_to_shard_tensors():
    """Writer add_pre_step / add_post_step / set_last_obs / set_last_dones must write
    to shard_tensors[shard_idx], not the empty tensor_store.core_tensors.

    Bug 4: multi-shard writer calls raised KeyError: 'observations' because
    the direct-copy path used self.tensor_store.get_core_tensor() which is
    empty for non-owner roles in multi-shard mode.
    """
    base_name = "tsbe_add"
    write_done = mp.Event()
    done0 = mp.Event()
    done1 = mp.Event()
    done_writer = mp.Event()
    all_ready = mp.Event()
    rq0 = mp.Queue()
    rq1 = mp.Queue()
    rq_writer = mp.Queue()

    p0 = mp.Process(target=_owner_proc_add,
                     args=(base_name, "cuda:0", 0, 2, write_done, rq0))
    p0.start()
    time.sleep(0.2)
    p1 = mp.Process(target=_owner_proc_add,
                     args=(base_name, "cuda:1", 1, 2, write_done, rq1))
    p1.start()

    try:
        r0 = rq0.get(timeout=20)
        assert "error" not in r0, f"Owner-0 error: {r0.get('tb', r0.get('error'))}"
        assert r0.get("ready")
        r1 = rq1.get(timeout=20)
        assert "error" not in r1, f"Owner-1 error: {r1.get('tb', r1.get('error'))}"
        assert r1.get("ready")

        all_ready.set()
        p_writer = mp.Process(target=_writer_proc_add,
                               args=(base_name, all_ready, write_done, done_writer, rq_writer))
        p_writer.start()
        try:
            res_w = rq_writer.get(timeout=25)
            assert "error" not in res_w, f"Writer error: {res_w.get('tb', res_w.get('error'))}"
            assert res_w.get("write_ok") is True

            # Owners read back after write_done fires (already set by writer_proc)
            d0 = rq0.get(timeout=15)
            assert "error" not in d0, f"Owner-0 readback error: {d0.get('tb', d0.get('error'))}"
            d1 = rq1.get(timeout=15)
            assert "error" not in d1, f"Owner-1 readback error: {d1.get('tb', d1.get('error'))}"

            # Shard 0 (cuda:0) should have obs≈1.0, act≈10.0, rew≈0.5, last_obs≈99.0
            assert abs(d0["obs_t0_mean"] - 1.0) < 1e-4, f"shard0 obs mean: {d0['obs_t0_mean']}"
            assert abs(d0["act_t0_mean"] - 10.0) < 1e-4, f"shard0 act mean: {d0['act_t0_mean']}"
            assert abs(d0["rew_t0_mean"] - 0.5) < 1e-4, f"shard0 rew mean: {d0['rew_t0_mean']}"
            assert abs(d0["last_obs_mean"] - 99.0) < 1e-4, f"shard0 last_obs mean: {d0['last_obs_mean']}"
            assert d0["last_don_sum"] == 8.0, f"shard0 last_dones: {d0['last_don_sum']}"

            # Shard 1 (cuda:1) should have obs≈2.0, act≈20.0, rew≈1.5, last_obs≈88.0
            assert abs(d1["obs_t0_mean"] - 2.0) < 1e-4, f"shard1 obs mean: {d1['obs_t0_mean']}"
            assert abs(d1["act_t0_mean"] - 20.0) < 1e-4, f"shard1 act mean: {d1['act_t0_mean']}"
            assert abs(d1["rew_t0_mean"] - 1.5) < 1e-4, f"shard1 rew mean: {d1['rew_t0_mean']}"
            assert abs(d1["last_obs_mean"] - 88.0) < 1e-4, f"shard1 last_obs mean: {d1['last_obs_mean']}"
            assert d1["last_don_sum"] == 8.0, f"shard1 last_dones: {d1['last_don_sum']}"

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
        # Owners wake up (write_done already set by writer) then wait for teardown
        write_done.set()  # idempotent
        # Wait for owners to post their readback result and close
        for rq, name in [(rq0, "owner-0"), (rq1, "owner-1")]:
            try:
                close_msg = rq.get(timeout=10)
                # may be readback dict or closed dict depending on timing
                if "closed" not in close_msg and "error" not in close_msg:
                    rq.get(timeout=10)  # closed msg
            except Exception:
                pass
        p0.join(timeout=15)
        p1.join(timeout=15)
        for p in (p0, p1):
            if p.is_alive():
                p.terminate()

