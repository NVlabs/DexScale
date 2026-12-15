"""A writer spanning several learner shards must publish per-slot batch tensors.

Regression for the multi-rank PPO defect: a multi-shard writer keeps its payload
handles in ``SharedGPUStorage.shard_tensors`` and never attaches its own
``TensorStore``. That store answered ``get_extra_tensor_names() == []``, so the
rollout skipped its ``terminal_value`` write and every learner rank bootstrapped
GAE from zeros. The store now refuses to answer while unattached, and the rollout
asks the shard-aware ``SharedGPUStorage.extra_tensor_names()``.
"""
import multiprocessing as mp
import time

import pytest
import torch

from dex_scale.replay_buffers.tensor_store import StorageTensorSpec, TensorStore

pytestmark = [pytest.mark.replay_buffer]

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

_T, _TOTAL_SLOTS, _NUM_SHARDS = 4, 16, 2
_EXTRAS = [StorageTensorSpec("value", ()), StorageTensorSpec("terminal_value", (), per_timestep=False)]


def test_unattached_tensor_store_refuses_to_answer() -> None:
    store = TensorStore("h4_unattached", timesteps=_T, num_slots=2, device="cpu", create=False)
    for query in (store.get_extra_tensor_names, store.get_all_tensors,
                  lambda: store.get_extra_tensor("terminal_value"), lambda: store.get_core_tensor("dones")):
        with pytest.raises(RuntimeError, match="not attached"):
            query()
    creator = TensorStore("h4_creator", timesteps=_T, num_slots=2, device="cpu", create=True)
    creator.create_extra_tensors(_EXTRAS)
    assert creator.get_extra_tensor_names() == ["value", "terminal_value"]


def _owner_proc(base_name, device, shard_index, use_p2p, ready_q, done_evt, result_q):
    try:
        from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
        from dex_scale.replay_buffers.shared_metadata import STATUS_COMPLETE
        cfg = SharedStorageConfig(
            buffer_name=base_name, device=device, timesteps=_T, max_num_slots=_TOTAL_SLOTS,
            input_shape=(3,), output_shape=(2,), extra_tensors=list(_EXTRAS),
            use_separate_process=use_p2p, num_shards=_NUM_SHARDS, shard_index=shard_index)
        storage = SharedGPUStorage(cfg, role="owner", verbose=False)
        ready_q.put(shard_index)
        lo, hi = shard_index * storage.slots_per_shard, (shard_index + 1) * storage.slots_per_shard
        deadline = time.time() + 30
        while (storage.metadata.slot_status[lo:hi] != STATUS_COMPLETE).any():
            if time.time() > deadline:
                raise TimeoutError("shard never saw its slots COMPLETE")
            time.sleep(0.02)
        torch.cuda.synchronize(storage.device)
        result_q.put((shard_index, storage.tensor_store.get_extra_tensor("terminal_value").cpu().tolist()))
        done_evt.wait(timeout=30)
        storage.close()
        storage.unlink()
    except Exception as exc:  # pragma: no cover - surfaced by the test
        import traceback
        result_q.put(("error", f"{exc}\n{traceback.format_exc()}"))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("use_p2p", [False, True])
def test_multishard_writer_publishes_terminal_value_on_every_shard(use_p2p: bool) -> None:
    from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig

    shard_devices = ["cuda:0", "cuda:1" if torch.cuda.device_count() >= 2 else "cuda:0"]
    base_name = f"h4_ms_writer_{'p2p' if use_p2p else 'direct'}_{int(time.time() * 1e3) % 100000}"
    ctx = mp.get_context("spawn")
    ready_q, result_q, done_evt = ctx.Queue(), ctx.Queue(), ctx.Event()
    owners = [ctx.Process(target=_owner_proc, args=(base_name, dev, i, use_p2p, ready_q, done_evt, result_q))
              for i, dev in enumerate(shard_devices)]
    for p in owners:
        p.start()
    writer = None
    try:
        assert sorted(ready_q.get(timeout=60) for _ in owners) == [0, 1]
        time.sleep(0.3)  # let the discovery files land
        cfg = SharedStorageConfig(
            buffer_name=base_name, device="cuda:0", timesteps=_T, max_num_slots=_TOTAL_SLOTS,
            input_shape=(3,), output_shape=(2,), extra_tensors=list(_EXTRAS),
            use_separate_process=use_p2p, num_shards=_NUM_SHARDS, shard_index=0)
        writer = SharedGPUStorage(cfg, role="writer", verbose=False)

        # The shard-aware query the rollout gates its terminal_value write on ...
        assert "terminal_value" in writer.extra_tensor_names()
        # ... and the unattached per-writer store no longer answers "no extras".
        with pytest.raises(RuntimeError, match="not attached"):
            writer.tensor_store.get_extra_tensor_names()

        start, count = writer.claim_slots(worker_id=7, num_slots=_TOTAL_SLOTS)
        assert (start, count) == (0, _TOTAL_SLOTS), "one claim must span both shards"
        data = torch.arange(1, _TOTAL_SLOTS + 1, dtype=torch.float32, device="cuda:0")
        writer.set_batch_tensor("terminal_value", start, count, data)
        assert writer.mark_complete(start, count, policy_version=1)

        seen = {}
        while len(seen) < _NUM_SHARDS:
            shard, payload = result_q.get(timeout=60)
            assert shard != "error", payload
            seen[shard] = payload
        per_shard = _TOTAL_SLOTS // _NUM_SHARDS
        for shard in range(_NUM_SHARDS):
            expected = data[shard * per_shard:(shard + 1) * per_shard].cpu().tolist()
            assert seen[shard] == expected, f"shard {shard} terminal_value {seen[shard]} != {expected}"
    finally:
        if writer is not None:
            writer.close()
        done_evt.set()
        for p in owners:
            p.join(timeout=60)
