"""Replay read overhead at T=24, 32768 slots and 512-float observations.

Measures CPU selection with leases, whole-horizon view/copy contexts, window
selection/gather/release, and retention bookkeeping. Synthetic refill setup is
outside timed regions. Run: python scripts/benchmarks/bench_replay_buffer.py
"""

import argparse
import statistics
import time
import uuid

import numpy as np
import torch
from dex_rl.buffers.sampling import UniformWindows

from dex_scale.replay_buffers import SharedStorageConfig, BufferConfig, SharedGPUStorage
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

T, SLOTS, BATCH, ENVS, D = 24, 32768, 4096, 4096, 512


def timeit(fn, n=30, warmup=3, prepare=None):
    samples = []
    for iteration in range(warmup + n):
        if prepare is not None:
            prepare()
        start = time.perf_counter()
        fn()
        elapsed = (time.perf_counter() - start) * 1e3
        if iteration >= warmup:
            samples.append(elapsed)
    return statistics.median(samples)


def fill_all(host):
    """Publish complete nominal rounds through the same metadata mutations."""
    host.clear()
    for _ in range(SLOTS // ENVS):
        start, count = host.claim_slots(0, ENVS, block=False)
        assert count == ENVS
        assert host.mark_complete(start, count, policy_version=5, worker_id=0)


def bench_selectors():
    md = SharedMetadata(f"dpb_{uuid.uuid4().hex[:8]}", SLOTS, create=True)
    host = SlotManager(md, timesteps=T)
    rng = np.random.default_rng(0)
    try:
        fill_all(host)

        def select_batch():
            indices = host.select_batch(0, SLOTS, BATCH, ENVS, None, rng)
            assert indices is not None
            with md:
                host.table.release(indices)

        def select_windows():
            indices = host.draw_windows(0, SLOTS, BATCH // 2, 2, None, rng)
            assert indices is not None
            with md:
                host.table.release(np.unique(indices))

        print(f"\nselect + lease/release ({SLOTS} slots, batch {BATCH}) — median ms")
        for name, select in (("whole horizon", select_batch), ("window anchors", select_windows)):
            print(f"  {name:<20} {timeit(select):8.3f}")
    finally:
        md.close()
        md.unlink()


def make_buffer(device, **replay):
    cfg = SharedStorageConfig(
        buffer_name=f"dpb_gpu_{uuid.uuid4().hex[:8]}", device=device,
        timesteps=T, max_num_slots=SLOTS, input_shape=(D,), output_shape=(8,),
        use_separate_process=False,
        replay_buffer=BufferConfig(round_slots=ENVS, **replay))
    return SharedGPUStorage(cfg, role="owner", verbose=False)


def bench_acquire(device):
    print(f"\nacquire (batch {BATCH}×{T}×{D} fp32 ≈ {BATCH * T * D * 4 / 2**20:.0f} MiB) — median ms")
    for mode in ("zero_copy", "copy_out"):
        storage = make_buffer(device, learner_read=mode)
        reader = SharedSlotBuffer(storage, slots=BATCH, block=ENVS)
        try:
            def cycle():
                with reader.acquire_horizons():
                    pass

            ms = timeit(cycle, n=20, prepare=lambda: fill_all(storage.slot_manager))
            print(f"  {mode:<20} {ms:8.3f}")
        finally:
            reader.close()
            storage.close()
            storage.unlink()


def bench_windows(device):
    storage = make_buffer(device, retention="RecycleOldest", learner_read="copy_out", seed=0,
                          min_complete_slots=ENVS)
    reader = SharedSlotBuffer(storage, slots=BATCH, block=ENVS)
    try:
        fill_all(storage.slot_manager)
        sampler = UniformWindows()
        reader.check_composition(sampler, "window", min_draw_span=8)
        keys = sorted(reader.timestep_keys)
        for batch, window in ((4096, 2), (16384, 2), (4096, 8)):
            def cycle():
                starts, columns = reader.draw_anchors(sampler, batch // window, span=window)
                try:
                    rows = starts[:, None] + torch.arange(window, device=storage.device)
                    reader.gather(rows, columns, keys)
                finally:
                    reader.end_draw()

            ms = timeit(cycle, n=20)
            print(f"  windows B={batch:<6} W={window} {ms:8.3f} ms ({batch * D * 4 / 2**20:.0f} MiB)")
    finally:
        reader.close()
        storage.close()
        storage.unlink()


def bench_consume(device):
    print("\nconsume lock cycle — median ms")
    for retention, read in (("FreeAfterUse", "zero_copy"), ({"type": "KeepKUses", "k": 2}, "copy_out"),
                            ({"type": "KeepUntilStale", "max_version_gap": 8}, "copy_out"),
                            ("RecycleOldest", "copy_out")):
        storage = make_buffer(device, retention=retention, learner_read=read)
        indices = np.arange(BATCH)
        try:
            def prepare():
                fill_all(storage.slot_manager)
                with storage.metadata:
                    storage.slot_manager.table.acquire(indices)

            ms = timeit(lambda: storage.slot_manager.consume_batch(indices), n=20, prepare=prepare)
            name = retention if isinstance(retention, str) else retention["type"]
            print(f"  {name:<20} {ms:8.3f}")
        finally:
            storage.close()
            storage.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    bench_selectors()
    bench_acquire(args.device)
    print("\nwindow draws — median ms")
    bench_windows(args.device)
    bench_consume(args.device)
