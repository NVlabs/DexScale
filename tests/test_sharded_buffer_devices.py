"""Tests for shard_devices population in SharedGPUStorage.

Tests here are:
  - CUDA owner test that shard_devices[own_index] is set and others are None.
  - CUDA multi-shard writer test requiring 2 GPUs (skipped otherwise).
  - Test that attach_via_ipc records owner_device in the pickle.
"""
import multiprocessing as mp
import pickle
import time
from pathlib import Path
import pytest
import torch

# Required for CUDA in subprocesses
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass


# ---------------------------------------------------------------------------
# CUDA: owner-side shard_devices population
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestShardDevicesOwner:
    """Owner role: shard_devices[own_index] is set; all other slots are None."""

    def _make_config(self, name, device="cuda:0", num_shards=1, shard_index=0):
        from dex_scale.replay_buffers import SharedStorageConfig
        return SharedStorageConfig(
            buffer_name=name,
            device=device,
            timesteps=4,
            max_num_slots=8,
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=num_shards,
            shard_index=shard_index,
        )

    def test_single_shard_owner_device_populated(self):
        """Single-shard owner: shard_devices = ['cuda:0'] (or whatever device)."""
        from dex_scale.replay_buffers import SharedGPUStorage
        device = "cuda:0"
        cfg = self._make_config("tsd_single_owner", device=device)
        buf = SharedGPUStorage(cfg, role="owner", verbose=False)
        try:
            assert len(buf.shard_devices) == 1
            assert buf.shard_devices[0] == str(torch.device(device))
        finally:
            buf.close()
            buf.unlink()

    def test_multi_shard_owner_knows_only_own_slot(self):
        """num_shards=2, shard_index=0 owner: shard_devices[0] set, [1] is None."""
        from dex_scale.replay_buffers import SharedGPUStorage
        device = "cuda:0"
        cfg = self._make_config(
            "tsd_multi_owner", device=device, num_shards=2, shard_index=0
        )
        buf = SharedGPUStorage(cfg, role="owner", verbose=False)
        try:
            assert len(buf.shard_devices) == 2
            assert buf.shard_devices[0] == str(torch.device(device))
            assert buf.shard_devices[1] is None
        finally:
            buf.close()
            buf.unlink()


# ---------------------------------------------------------------------------
# CUDA: IPC handles file contains owner_device
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_ipc_handles_contain_owner_device():
    """enable_cuda_ipc must write 'owner_device' into the pickle."""
    from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
    cfg = SharedStorageConfig(
        buffer_name="tsd_ipc_dev",
        device="cuda:0",
        timesteps=4,
        max_num_slots=8,
        input_shape=(4,),
        output_shape=(2,),
        extra_tensors=[],
        use_separate_process=False,
    )
    buf = SharedGPUStorage(cfg, role="owner", verbose=False)
    try:
        handles_path = Path("/tmp/tsd_ipc_dev_cuda_handles.pkl")
        assert handles_path.exists(), "Handles file must exist after owner init"
        with open(handles_path, "rb") as f:
            handles = pickle.load(f)
        assert "owner_device" in handles, "'owner_device' key must be in pickle"
        assert handles["owner_device"] == str(torch.device("cuda:0"))
    finally:
        buf.close()
        buf.unlink()


# ---------------------------------------------------------------------------
# CUDA 2-GPU: writer gets full shard_devices list
# ---------------------------------------------------------------------------

def _owner_shard0_proc(base_name, device, _unused, done_evt, result_q):
    """Subprocess: own shard-0 of a 2-shard logical buffer.

    Uses buffer_name=base_name with num_shards=2, shard_index=0.
    TensorStore writes to /tmp/{base_name}_shard0_cuda_handles.pkl directly.
    Also writes the legacy /tmp/{base_name}_config.json (shard_index==0).
    """
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device=device,
            timesteps=4,
            max_num_slots=8,
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=2,
            shard_index=0,
        )
        buf = SharedGPUStorage(cfg, role="owner", verbose=False)
        result_q.put({"ready": True})
        done_evt.wait(timeout=30)
        buf.close()
        buf.unlink()
        result_q.put({"closed": True})
    except Exception as exc:
        result_q.put({"error": str(exc)})


def _owner_shard1_proc(base_name, device, _unused, done_evt, result_q):
    """Subprocess: own shard-1 of a 2-shard logical buffer.

    Uses buffer_name=base_name with num_shards=2, shard_index=1.
    TensorStore writes to /tmp/{base_name}_shard1_cuda_handles.pkl directly.
    Does NOT write the legacy config (shard_index != 0).
    """
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device=device,
            timesteps=4,
            max_num_slots=8,
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=2,
            shard_index=1,
        )
        buf = SharedGPUStorage(cfg, role="owner", verbose=False)
        result_q.put({"ready": True})
        done_evt.wait(timeout=30)
        buf.close()
        buf.unlink()
        result_q.put({"closed": True})
    except Exception as exc:
        result_q.put({"error": str(exc)})


def _writer_proc_multi_shard(base_name, ready_evt, done_evt, result_q):
    """Subprocess: attach as multi-shard writer, report shard_devices.

    config.buffer_name = base_name  → metadata from shard-0 owner
    TensorStores: "{base_name}_shard0" and "{base_name}_shard1"
    """
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
        ready_evt.wait(timeout=15)
        time.sleep(0.5)  # ensure IPC files are flushed
        cfg = SharedStorageConfig(
            buffer_name=base_name,
            device="cuda:0",  # writer's own device; IPC overrides per-shard
            timesteps=4,
            max_num_slots=8,
            input_shape=(4,),
            output_shape=(2,),
            extra_tensors=[],
            use_separate_process=False,
            num_shards=2,
            shard_index=0,
        )
        buf = SharedGPUStorage(cfg, role="writer", verbose=False)
        result_q.put({"shard_devices": buf.shard_devices})
        done_evt.wait(timeout=10)
        buf.close()
        result_q.put({"closed": True})
    except Exception as exc:
        result_q.put({"error": str(exc)})


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="2 CUDA GPUs required"
)
def test_writer_shard_devices_populated_multi_shard():
    """Writer attaching to 2 shards (cuda:0, cuda:1) gets correct shard_devices.

    Naming layout:
      shard0 owner: buffer_name="tsd_writer_ms", num_shards=2, shard_index=0  (cuda:0)
        → writes /tmp/tsd_writer_ms_shard0_cuda_handles.pkl
        → writes /tmp/tsd_writer_ms_config.json (legacy, shard_index==0)
      shard1 owner: buffer_name="tsd_writer_ms", num_shards=2, shard_index=1  (cuda:1)
        → writes /tmp/tsd_writer_ms_shard1_cuda_handles.pkl
      writer:       buffer_name="tsd_writer_ms", num_shards=2
        → attaches TM("tsd_writer_ms_shard0") and TM("tsd_writer_ms_shard1")
        → metadata from shard0 owner (/dev/shm/tsd_writer_ms_meta)
    """
    base_name = "tsd_writer_ms"
    done0 = mp.Event()
    done1 = mp.Event()
    done_writer = mp.Event()
    rq0 = mp.Queue()
    rq1 = mp.Queue()
    rq_writer = mp.Queue()
    writer_ready = mp.Event()

    p0 = mp.Process(target=_owner_shard0_proc, args=(base_name, "cuda:0", None, done0, rq0))
    p1 = mp.Process(target=_owner_shard1_proc, args=(base_name, "cuda:1", None, done1, rq1))

    p0.start()
    p1.start()
    try:
        r0 = rq0.get(timeout=20)
        assert "error" not in r0, f"Owner-0 error: {r0.get('error')}"
        r1 = rq1.get(timeout=20)
        assert "error" not in r1, f"Owner-1 error: {r1.get('error')}"

        # Both owners ready: signal writer (set immediately since owners are up)
        writer_ready.set()

        p_writer = mp.Process(
            target=_writer_proc_multi_shard,
            args=(base_name, writer_ready, done_writer, rq_writer),
        )
        p_writer.start()
        try:
            res = rq_writer.get(timeout=20)
            assert "error" not in res, f"Writer error: {res.get('error')}"
            shard_devices = res["shard_devices"]
            assert len(shard_devices) == 2
            assert shard_devices[0] == str(torch.device("cuda:0")), (
                f"Expected cuda:0 for shard0, got {shard_devices[0]}"
            )
            assert shard_devices[1] == str(torch.device("cuda:1")), (
                f"Expected cuda:1 for shard1, got {shard_devices[1]}"
            )
        finally:
            done_writer.set()
            try:
                rq_writer.get(timeout=10)  # closed confirmation
            except Exception:
                pass
            p_writer.join(timeout=10)
            if p_writer.is_alive():
                p_writer.terminate()
    finally:
        done0.set()
        done1.set()
        p0.join(timeout=10)
        p1.join(timeout=10)
        for p in (p0, p1):
            if p.is_alive():
                p.terminate()
