"""Tests for SharedGPUStorage 3-role enum and two-counter shutdown.

CUDA IPC handles can only be attached in a *different* process from the one
that created them.  Tests that need writer/reader roles therefore run the
attaching side in a spawned subprocess coordinated via multiprocessing
primitives.  Tests that only need the owner process can stay in-process.
"""
import multiprocessing as mp
import time

import pytest
import torch

from dex_scale.replay_buffers import SharedStorageConfig, SharedGPUStorage
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

_CHILD_WAIT_S = 60  # pods spawn children 3-5x slower than a dev box (cold torch import, CUDA init); 15 s flaked CI

pytestmark = [pytest.mark.replay_buffer]

# Required for CUDA in subprocesses
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config(name="test_role_buf", device="cuda:0", use_p2p=False):
    return SharedStorageConfig(
        buffer_name=name,
        device=device,
        timesteps=4,
        max_num_slots=8,
        input_shape=(4,),
        output_shape=(2,),
        extra_tensors=[],
        use_separate_process=use_p2p,
    )


# ---------------------------------------------------------------------------
# Subprocess targets
# ---------------------------------------------------------------------------

def _attach_as_writer(buffer_name, ready_evt, done_evt, result_q):
    """Subprocess: attach as writer, report counter, then close."""
    try:
        ready_evt.wait(timeout=10)
        time.sleep(0.2)  # let CUDA IPC handles flush to disk
        cfg = _make_config(name=buffer_name)
        buf = SharedGPUStorage(cfg, role="writer")
        result_q.put({"writer_count": buf.metadata.get_active_writer_connections()})
        done_evt.wait(timeout=10)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        result_q.put({"error": str(exc)})


def _attach_as_reader(buffer_name, ready_evt, done_evt, result_q):
    """Subprocess: attach as reader, report counters, then close."""
    try:
        ready_evt.wait(timeout=10)
        time.sleep(0.2)
        cfg = _make_config(name=buffer_name)
        buf = SharedGPUStorage(cfg, role="reader")
        result_q.put({
            "writer_count": buf.metadata.get_active_writer_connections(),
            "reader_count": buf.metadata.get_active_reader_connections(),
            "p2p_none": not buf.p2p_processes,
        })
        done_evt.wait(timeout=10)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        result_q.put({"error": str(exc)})


def _attach_as_reader_no_p2p(buffer_name, ready_evt, done_evt, result_q):
    """Subprocess: attach as reader with use_separate_process=True config; p2p must stay None."""
    try:
        ready_evt.wait(timeout=10)
        time.sleep(0.2)
        cfg = _make_config(name=buffer_name, use_p2p=True)
        buf = SharedGPUStorage(cfg, role="reader")
        result_q.put({"p2p_none": not buf.p2p_processes})
        done_evt.wait(timeout=10)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        result_q.put({"error": str(exc)})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSlotResolver:
    """Phase A: verify the _resolve helper is correct and vectorized.

    Tests bypass __init__ via __new__ to avoid needing CUDA — _resolve is
    pure integer arithmetic and has no CUDA dependency.
    """

    def _make_minimal_buffer(self, num_shards, slots_per_shard):
        """Build a SharedGPUStorage instance with only the fields _resolve needs."""
        from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
        buf = SharedGPUStorage.__new__(SharedGPUStorage)
        buf.num_shards = num_shards
        buf.slots_per_shard = slots_per_shard
        buf.total_slots = num_shards * slots_per_shard
        return buf

    def test_scalar_resolve(self):
        buf = self._make_minimal_buffer(num_shards=2, slots_per_shard=100)
        assert buf._resolve(0) == (0, 0)
        assert buf._resolve(99) == (0, 99)
        assert buf._resolve(100) == (1, 0)
        assert buf._resolve(199) == (1, 99)

    def test_tensor_resolve_vectorized(self):
        buf = self._make_minimal_buffer(num_shards=2, slots_per_shard=100)
        slots = torch.tensor([0, 50, 99, 100, 150, 199])
        shard_idx, local_slot = buf._resolve(slots)
        expected_shard = torch.tensor([0, 0, 0, 1, 1, 1])
        expected_local = torch.tensor([0, 50, 99, 0, 50, 99])
        assert torch.equal(shard_idx, expected_shard)
        assert torch.equal(local_slot, expected_local)

    def test_single_shard_resolve(self):
        # Single-shard (current default): every slot maps to shard 0
        buf = self._make_minimal_buffer(num_shards=1, slots_per_shard=500)
        assert buf._resolve(0) == (0, 0)
        assert buf._resolve(499) == (0, 499)

    def test_four_shards_resolve(self):
        buf = self._make_minimal_buffer(num_shards=4, slots_per_shard=50)
        # Boundary slots for each shard
        assert buf._resolve(0) == (0, 0)
        assert buf._resolve(49) == (0, 49)
        assert buf._resolve(50) == (1, 0)
        assert buf._resolve(149) == (2, 49)
        assert buf._resolve(199) == (3, 49)

    def test_total_slots_set_correctly(self):
        buf = self._make_minimal_buffer(num_shards=3, slots_per_shard=64)
        assert buf.total_slots == 192
        assert buf.slots_per_shard == 64
        assert buf.num_shards == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestRoles:

    def test_writer_attach_increments_writer_counter(self):
        """Writer role increments writer counter, not reader counter."""
        ready_evt = mp.Event()
        done_evt = mp.Event()
        result_q = mp.Queue()

        owner = SharedGPUStorage(_make_config(name="trole_writer"), role="owner")
        try:
            assert owner.metadata.get_active_writer_connections() == 0
            assert owner.metadata.get_active_reader_connections() == 0

            proc = mp.Process(
                target=_attach_as_writer,
                args=("trole_writer", ready_evt, done_evt, result_q),
            )
            proc.start()
            try:
                ready_evt.set()
                res = result_q.get(timeout=_CHILD_WAIT_S)
                assert "error" not in res, f"Subprocess error: {res['error']}"
                assert res["writer_count"] == 1
                assert owner.metadata.get_active_writer_connections() == 1
                assert owner.metadata.get_active_reader_connections() == 0

                # Tell subprocess to close
                done_evt.set()
                close_res = result_q.get(timeout=_CHILD_WAIT_S)
                assert close_res.get("closed"), f"Subprocess didn't close: {close_res}"
                proc.join(timeout=_CHILD_WAIT_S)

                assert owner.metadata.get_active_writer_connections() == 0
            finally:
                done_evt.set()
                proc.join(timeout=_CHILD_WAIT_S)
                if proc.is_alive():
                    proc.terminate()
        finally:
            owner.close()
            owner.unlink()

    def test_reader_attach_increments_reader_counter_only(self):
        """Reader role increments reader counter only, writer counter stays 0."""
        ready_evt = mp.Event()
        done_evt = mp.Event()
        result_q = mp.Queue()

        owner = SharedGPUStorage(_make_config(name="trole_reader"), role="owner")
        try:
            proc = mp.Process(
                target=_attach_as_reader,
                args=("trole_reader", ready_evt, done_evt, result_q),
            )
            proc.start()
            try:
                ready_evt.set()
                res = result_q.get(timeout=_CHILD_WAIT_S)
                assert "error" not in res, f"Subprocess error: {res['error']}"
                assert res["writer_count"] == 0
                assert res["reader_count"] == 1
                assert owner.metadata.get_active_reader_connections() == 1
                assert owner.metadata.get_active_writer_connections() == 0

                done_evt.set()
                close_res = result_q.get(timeout=_CHILD_WAIT_S)
                assert close_res.get("closed")
                proc.join(timeout=_CHILD_WAIT_S)

                assert owner.metadata.get_active_reader_connections() == 0
            finally:
                done_evt.set()
                proc.join(timeout=_CHILD_WAIT_S)
                if proc.is_alive():
                    proc.terminate()
        finally:
            owner.close()
            owner.unlink()

    def test_reader_does_not_start_p2p_process(self):
        """Reader role never starts a P2P copy process even if config.use_separate_process=True."""
        ready_evt = mp.Event()
        done_evt = mp.Event()
        result_q = mp.Queue()

        cfg = _make_config(name="trole_nop2p", use_p2p=True)
        owner = SharedGPUStorage(cfg, role="owner")
        try:
            proc = mp.Process(
                target=_attach_as_reader_no_p2p,
                args=("trole_nop2p", ready_evt, done_evt, result_q),
            )
            proc.start()
            try:
                ready_evt.set()
                res = result_q.get(timeout=_CHILD_WAIT_S)
                assert "error" not in res, f"Subprocess error: {res['error']}"
                assert res["p2p_none"] is True, "Reader should not start P2P process"

                done_evt.set()
                result_q.get(timeout=_CHILD_WAIT_S)
                proc.join(timeout=_CHILD_WAIT_S)
            finally:
                done_evt.set()
                proc.join(timeout=_CHILD_WAIT_S)
                if proc.is_alive():
                    proc.terminate()
        finally:
            owner.close()
            owner.unlink()

    def test_protocol_methods_raise_when_called_from_wrong_role(self):
        """Owner-only and writer-only protocol methods reject the wrong role.

        This test stays in-process because we only need the owner (no IPC attach).
        We instantiate a second owner under a different buffer name and use it as a
        stand-in for a 'wrong role' buffer, then temporarily patch its role attribute.
        """
        owner = SharedGPUStorage(_make_config(name="trole_guards"), role="owner")
        try:
            # Patch role to reader to trigger guards without CUDA IPC
            owner.role = "reader"

            with pytest.raises(AssertionError, match="owner-only"):
                owner.reset_scalar_aggregates({})
            with pytest.raises(ValueError, match="owner"):
                SharedSlotBuffer(owner, slots=1)
            with pytest.raises(AssertionError, match="owner-only"):
                owner.request_shutdown()
            with pytest.raises(RuntimeError, match="requires a writer attachment"):
                owner.add_timestep(
                    slot_start=0, slot_count=1, timestep=0,
                    actions=torch.zeros(1, 2),
                    rewards=torch.zeros(1),
                    dones=torch.zeros(1),
                    observations=torch.zeros(1, 4),
                )
            with pytest.raises(AssertionError, match="writer-only"):
                owner.increment_scalar_contributions()
            with pytest.raises(AssertionError, match="writer-only"):
                owner.set_batch_tensor("last_obs", 0, 1, torch.zeros(1, 4))
        finally:
            owner.role = "owner"  # restore so close/unlink work
            owner.close()
            owner.unlink()

    def test_phased_shutdown_waits_for_both_counters(self):
        """wait_for_readers_closed / wait_for_writers_closed each poll the right counter."""
        ready_r = mp.Event()
        ready_w = mp.Event()
        done_r = mp.Event()
        done_w = mp.Event()
        q_r = mp.Queue()
        q_w = mp.Queue()

        owner = SharedGPUStorage(_make_config(name="trole_shutdown"), role="owner")
        try:
            proc_r = mp.Process(
                target=_attach_as_reader,
                args=("trole_shutdown", ready_r, done_r, q_r),
            )
            proc_w = mp.Process(
                target=_attach_as_writer,
                args=("trole_shutdown", ready_w, done_w, q_w),
            )
            proc_r.start()
            proc_w.start()

            try:
                ready_r.set()
                ready_w.set()

                # Wait for both to report they're attached
                res_r = q_r.get(timeout=_CHILD_WAIT_S)
                res_w = q_w.get(timeout=_CHILD_WAIT_S)
                assert "error" not in res_r, res_r.get("error")
                assert "error" not in res_w, res_w.get("error")

                assert owner.metadata.get_active_reader_connections() == 1
                assert owner.metadata.get_active_writer_connections() == 1

                # Close reader, keep writer open
                done_r.set()
                q_r.get(timeout=_CHILD_WAIT_S)  # "closed"
                proc_r.join(timeout=_CHILD_WAIT_S)

                assert owner.metadata.get_active_reader_connections() == 0
                assert owner.metadata.get_active_writer_connections() == 1

                # Readers are closed → should return True immediately
                assert owner.wait_for_readers_closed(timeout=2.0)
                # Writers still open → should return False within short timeout
                assert not owner.wait_for_writers_closed(timeout=0.5)

                # Now close writer
                done_w.set()
                q_w.get(timeout=_CHILD_WAIT_S)  # "closed"
                proc_w.join(timeout=_CHILD_WAIT_S)

                assert owner.wait_for_writers_closed(timeout=2.0)
            finally:
                done_r.set()
                done_w.set()
                proc_r.join(timeout=_CHILD_WAIT_S)
                proc_w.join(timeout=_CHILD_WAIT_S)
                for p in (proc_r, proc_w):
                    if p.is_alive():
                        p.terminate()
        finally:
            owner.close()
            owner.unlink()


# ---------------------------------------------------------------------------
# Phase B tests: SlotManager shard-aware allocation
# ---------------------------------------------------------------------------

class TestSlotManagerShardAlloc:
    """SlotManager.claim_slots sequential first-fit — no CUDA required.

    We create a real SharedMetadata (shared-memory backed numpy arrays) and
    manipulate slot_status directly to set up each scenario.
    """

    def _make_manager(self, num_slots: int, name: str, num_shards: int = 1):
        """Create a SlotManager backed by real shared-memory SharedMetadata.

        num_slots is the TOTAL slot count (across all shards); slots_per_shard
        is derived internally as num_slots // num_shards.
        """
        from dex_scale.replay_buffers.shared_metadata import SharedMetadata
        from dex_scale.replay_buffers.slot_manager import SlotManager
        meta = SharedMetadata(buffer_name=name, max_num_slots=num_slots, create=True)
        mgr = SlotManager(
            metadata=meta,
            stale_timeout=30.0,
            num_shards=num_shards,
        )
        return mgr, meta

    def test_claim_starts_at_zero(self):
        """All slots empty — grid picker returns the lowest-indexed
        grid position (0). With num_slots=4 and max_num_slots=8, grid
        positions are {0, 4}; picker yields 0 first."""
        mgr, meta = self._make_manager(num_slots=8, name="shard_alloc_pref", num_shards=1)
        try:
            start, count = mgr.claim_slots(worker_id=1, num_slots=4, block=False)
            assert count == 4
            assert start == 0
        finally:
            meta.unlink()

    def test_second_claim_is_contiguous_after_first(self):
        """Grid positions {0, 4} in an 8-slot, 2-shard (×4) buffer.
        First claim takes position 0; second claim takes the next
        empty grid position, which is 4."""
        from dex_scale.replay_buffers.shared_metadata import STATUS_FILLING
        mgr, meta = self._make_manager(num_slots=8, name="shard_alloc_fallback", num_shards=2)
        try:
            # Simulate first claim having taken grid position 0
            meta.acquire_lock()
            meta.slot_status[:4] = STATUS_FILLING
            meta.metadata[4] -= 4
            meta.metadata[5] += 4
            meta.release_lock()

            # Next available grid position is 4 (in shard 1)
            start, count = mgr.claim_slots(worker_id=2, num_slots=4, block=False)
            assert count == 4
            assert start == 4, f"Expected grid-aligned start=4, got {start}"
        finally:
            meta.unlink()

    def test_cross_shard_grid_position_is_claimable(self):
        """When a grid position straddles a shard boundary, it's still
        claimable as a contiguous block. 12 slots / 2 shards × 6 /
        num_slots=4 gives grid positions {0, 4, 8}: position 4
        straddles the 0/1 boundary at index 6."""
        from dex_scale.replay_buffers.shared_metadata import STATUS_FILLING
        mgr, meta = self._make_manager(num_slots=12, name="shard_alloc_cross", num_shards=2)
        try:
            # Take pure-local positions 0 and 8 so only the cross-shard
            # position 4 remains.
            meta.acquire_lock()
            meta.slot_status[0:4] = STATUS_FILLING
            meta.slot_status[8:12] = STATUS_FILLING
            meta.metadata[4] -= 8
            meta.metadata[5] += 8
            meta.release_lock()

            start, count = mgr.claim_slots(worker_id=3, num_slots=4, block=False)
            assert count == 4
            assert start == 4, (
                f"Expected cross-shard grid start=4 (spans 0/1 boundary "
                f"at index 6), got {start}"
            )
        finally:
            meta.unlink()

    def test_claim_larger_than_the_buffer_is_a_config_error(self):
        """A claim that cannot tile the buffer is misconfiguration, not a wait."""
        mgr, meta = self._make_manager(num_slots=4, name="shard_alloc_insuf", num_shards=1)
        try:
            with pytest.raises(ValueError, match="tile"):
                mgr.claim_slots(worker_id=4, num_slots=8, block=False)
        finally:
            meta.unlink()


# ---------------------------------------------------------------------------
# Phase B tests: write_range / write_scatter dispatch (CUDA required)
# ---------------------------------------------------------------------------

def _write_range_worker(buffer_name, num_shards, slots_per_shard, ready_evt, done_evt, result_q):
    """Subprocess: attach as writer, exercise write_range, report results."""
    try:
        ready_evt.wait(timeout=15)
        time.sleep(0.2)

        cfg = SharedStorageConfig(
            buffer_name=buffer_name,
            device="cuda:0",
            timesteps=4,
            max_num_slots=slots_per_shard,
            input_shape=(3,),
            output_shape=(2,),
            num_shards=num_shards,
            shard_index=0,
            use_separate_process=False,
        )
        buf = SharedGPUStorage(cfg, role="writer", verbose=False)

        # Write range [0, slots_per_shard) at t=0 with known values.
        n = slots_per_shard
        vals = torch.arange(n * 3, dtype=torch.float32, device="cuda:0").reshape(n, 3)
        buf.write_range("observations", start=0, end=n, t=0, values=vals)

        # Read back and report
        tensor = buf.shard_tensors[0]["observations"]
        result_q.put({
            "written_mean": float(tensor[0, :n].mean().cpu()),
            "expected_mean": float(vals.mean().cpu()),
        })

        done_evt.wait(timeout=10)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc()})


def _write_scatter_worker(buffer_name, slots_per_shard, ready_evt, done_evt, result_q):
    """Subprocess: attach as writer, exercise write_scatter."""
    try:
        ready_evt.wait(timeout=15)
        time.sleep(0.2)

        cfg = SharedStorageConfig(
            buffer_name=buffer_name,
            device="cuda:0",
            timesteps=4,
            max_num_slots=slots_per_shard,
            input_shape=(3,),
            output_shape=(2,),
            num_shards=1,
            shard_index=0,
            use_separate_process=False,
        )
        buf = SharedGPUStorage(cfg, role="writer", verbose=False)

        # Scatter write to slots [0, 2, 4] at t=1 with known values.
        slots = torch.tensor([0, 2, 4], dtype=torch.int64, device="cuda:0")
        vals = torch.ones(3, 3, dtype=torch.float32, device="cuda:0") * 7.0
        buf.write_scatter("observations", global_slots=slots, t=1, values=vals)

        tensor = buf.shard_tensors[0]["observations"]
        written_slots = tensor[1, [0, 2, 4]].mean().item()
        unwritten_slots = tensor[1, [1, 3]].mean().item()
        result_q.put({
            "written_mean": written_slots,
            "unwritten_mean": unwritten_slots,
        })

        done_evt.wait(timeout=10)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        import traceback
        result_q.put({"error": str(exc), "tb": traceback.format_exc()})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestWriteDispatch:
    """Phase B: write_range / write_scatter dispatch tests."""

    def test_write_range_single_shard_fast_path(self):
        """Write to slots entirely within one shard; verify tensor updated."""
        slots_per_shard = 8
        name = "twr_single"
        ready_evt = mp.Event()
        done_evt = mp.Event()
        result_q = mp.Queue()

        cfg = SharedStorageConfig(
            buffer_name=name,
            device="cuda:0",
            timesteps=4,
            max_num_slots=slots_per_shard,
            input_shape=(3,),
            output_shape=(2,),
            use_separate_process=False,
        )
        owner = SharedGPUStorage(cfg, role="owner")
        try:
            proc = mp.Process(
                target=_write_range_worker,
                args=(name, 1, slots_per_shard, ready_evt, done_evt, result_q),
            )
            proc.start()
            try:
                ready_evt.set()
                res = result_q.get(timeout=20)
                assert "error" not in res, f"Subprocess error: {res.get('tb', res['error'])}"
                assert abs(res["written_mean"] - res["expected_mean"]) < 1e-4

                done_evt.set()
                result_q.get(timeout=_CHILD_WAIT_S)
                proc.join(timeout=_CHILD_WAIT_S)
            finally:
                done_evt.set()
                proc.join(timeout=_CHILD_WAIT_S)
                if proc.is_alive():
                    proc.terminate()
        finally:
            owner.close()
            owner.unlink()

    def test_write_scatter_dispatch(self):
        """Scatter write to non-contiguous slots; verify written/unwritten split."""
        slots_per_shard = 8
        name = "twr_scatter"
        ready_evt = mp.Event()
        done_evt = mp.Event()
        result_q = mp.Queue()

        cfg = SharedStorageConfig(
            buffer_name=name,
            device="cuda:0",
            timesteps=4,
            max_num_slots=slots_per_shard,
            input_shape=(3,),
            output_shape=(2,),
            use_separate_process=False,
        )
        owner = SharedGPUStorage(cfg, role="owner")
        try:
            proc = mp.Process(
                target=_write_scatter_worker,
                args=(name, slots_per_shard, ready_evt, done_evt, result_q),
            )
            proc.start()
            try:
                ready_evt.set()
                res = result_q.get(timeout=20)
                assert "error" not in res, f"Subprocess error: {res.get('tb', res['error'])}"
                # Slots [0,2,4] were written with 7.0; slots [1,3] were not
                assert abs(res["written_mean"] - 7.0) < 1e-4
                assert abs(res["unwritten_mean"] - 0.0) < 1e-4

                done_evt.set()
                result_q.get(timeout=_CHILD_WAIT_S)
                proc.join(timeout=_CHILD_WAIT_S)
            finally:
                done_evt.set()
                proc.join(timeout=_CHILD_WAIT_S)
                if proc.is_alive():
                    proc.terminate()
        finally:
            owner.close()
            owner.unlink()

    def test_role_guard_on_write_range(self):
        """Owner/reader calling write_range raises AssertionError."""
        cfg = SharedStorageConfig(
            buffer_name="twr_guard",
            device="cuda:0",
            timesteps=4,
            max_num_slots=8,
            input_shape=(3,),
            output_shape=(2,),
            use_separate_process=False,
        )
        owner = SharedGPUStorage(cfg, role="owner")
        try:
            owner.role = "reader"  # patch to non-writer
            with pytest.raises(AssertionError, match="writer-only"):
                owner.write_range(
                    "observations", start=0, end=2, t=0,
                    values=torch.zeros(2, 3, device="cuda:0")
                )
            with pytest.raises(AssertionError, match="writer-only"):
                owner.write_scatter(
                    "observations",
                    global_slots=torch.tensor([0, 1], device="cuda:0"),
                    t=0,
                    values=torch.zeros(2, 3, device="cuda:0")
                )
        finally:
            owner.role = "owner"
            owner.close()
            owner.unlink()

    def test_write_range_cross_shard_split(self):
        """write_range spanning shard boundary updates correct slice in each shard.

        This test uses a single-shard owner (the only shard we own) but
        exercises the cross-shard code path directly by patching num_shards and
        shard_tensors on the writer side in-process.

        Since CUDA IPC requires separate processes, we can't run a true
        multi-shard test in-process.  Instead we verify the slice arithmetic
        is correct by manually building two shard tensor dicts pointing to
        allocations on the same device and patching the writer's shard_tensors.
        """
        T = 4
        slots_per_shard = 4
        obs_shape = (3,)

        # Allocate two independent tensors acting as shard 0 and shard 1.
        shard0_obs = torch.zeros(T, slots_per_shard, *obs_shape, device="cuda:0")
        shard1_obs = torch.zeros(T, slots_per_shard, *obs_shape, device="cuda:0")

        # Build a minimal writer-like buffer via __new__ (no CUDA IPC needed).
        buf = SharedGPUStorage.__new__(SharedGPUStorage)
        buf.role = "writer"
        buf.num_shards = 2
        buf.shard_index = 0
        buf.slots_per_shard = slots_per_shard
        buf.total_slots = 2 * slots_per_shard
        buf.shard_tensors = [
            {"observations": shard0_obs},
            {"observations": shard1_obs},
        ]

        # Write slots [2, 6) (crosses shard boundary at slot 4) at t=0.
        # Global slots 2,3 → shard 0 local 2,3; global slots 4,5 → shard 1 local 0,1.
        vals = torch.arange(4 * 3, dtype=torch.float32, device="cuda:0").reshape(4, 3) + 1.0
        buf.write_range("observations", start=2, end=6, t=0, values=vals)

        # shard 0: only slots 2 and 3 should be non-zero.
        assert shard0_obs[0, 0].sum().item() == 0.0, "shard0 slot 0 should be untouched"
        assert shard0_obs[0, 1].sum().item() == 0.0, "shard0 slot 1 should be untouched"
        assert not torch.equal(shard0_obs[0, 2], torch.zeros(3, device="cuda:0")), "shard0 slot 2 should be written"
        assert not torch.equal(shard0_obs[0, 3], torch.zeros(3, device="cuda:0")), "shard0 slot 3 should be written"

        # shard 1: only slots 0 and 1 should be non-zero.
        assert not torch.equal(shard1_obs[0, 0], torch.zeros(3, device="cuda:0")), "shard1 slot 0 should be written"
        assert not torch.equal(shard1_obs[0, 1], torch.zeros(3, device="cuda:0")), "shard1 slot 1 should be written"
        assert shard1_obs[0, 2].sum().item() == 0.0, "shard1 slot 2 should be untouched"

        # Verify the actual values match the split slices of vals.
        torch.testing.assert_close(shard0_obs[0, 2:4], vals[:2])
        torch.testing.assert_close(shard1_obs[0, :2], vals[2:4])
