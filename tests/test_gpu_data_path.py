"""Data-plane GPU integration tests: knobs on the real buffer data path.

In-process tests produce through the slot machinery directly (owner-side
tensor writes) so each case runs in milliseconds; the subprocess tests at
the bottom exercise the REAL write path (writer role, CUDA IPC, P2P
routing) collocated (writer on the owner's GPU) and disaggregated (writer
on the other GPU).

Sentinel: obs[t, s, 0] = slot*1000 + t, obs[t, s, 1] = fill generation —
gather alignment and torn reads are both detectable from any draw.
"""
import time
import uuid

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from dex_rl.buffers.flow import NoFlowControl
from dex_rl.buffers.retention import FreeAfterUse
from dex_rl.utils.imports import import_class

from dex_scale.replay_buffers import (
    SharedStorageConfig,
    BufferConfig,
    SharedGPUStorage,
)
from dex_scale.replay_buffers.shared_metadata import (
    STATUS_COMPLETE,
    STATUS_EMPTY,
)
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from tests._raw_gather import gather_windows

CUDA = torch.cuda.is_available()
TWO_GPUS = CUDA and torch.cuda.device_count() >= 2
pytestmark = [pytest.mark.replay_buffer, pytest.mark.gpu, pytest.mark.skipif(not CUDA, reason="CUDA required")]

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

T, SLOTS, ENVS, OBS, ACT = 8, 16, 4, 2, 1
W = 2

# Short names for the shipped plugins, with the parameters a test starts from.
RETENTION = {
    "free_after_use": None,
    "keep_until_stale": {"type": "dex_rl.buffers.retention.KeepUntilStale", "max_version_gap": 2},
    "keep_k_uses": {"type": "dex_rl.buffers.retention.KeepKUses", "k": 2},
    "recycle_oldest": {"type": "dex_rl.buffers.retention.RecycleOldest"},
}
FLOW = {
    "none": None,
    "replay_ratio": {"type": "dex_rl.buffers.flow.ReplayRatio", "target": 1.0, "tolerance_rounds": 1},
    "min_fresh_fraction": {"type": "dex_rl.buffers.flow.MinFreshFraction", "fraction": 0.25},
}


def dp_kwargs(retention="free_after_use", flow_control="none", learner_read="zero_copy",
              round_slots=ENVS, **kw):
    out = {"retention": RETENTION[retention], "flow_control": FLOW[flow_control],
           "learner_read": learner_read, "round_slots": round_slots}
    out.update(kw)
    return out


def make_buffer(name=None, device="cuda:0", **kw) -> SharedGPUStorage:
    cfg = SharedStorageConfig(
        buffer_name=name or f"dp_gpu_{uuid.uuid4().hex[:8]}",
        device=device,
        timesteps=T,
        max_num_slots=SLOTS,
        input_shape=(OBS,),
        output_shape=(ACT,),
        use_separate_process=False,
        replay_buffer=BufferConfig(**dp_kwargs(**kw)) if kw else None,
    )
    return SharedGPUStorage(cfg, role="owner", verbose=False)


def produce(buf: SharedGPUStorage, generation: int, worker_id: int = 0,
            version: int = None) -> int:
    """One in-process fill of ENVS slots with the (slot, t, gen) sentinel.
    Returns the claimed start (raises if nothing claimable)."""
    start, count = buf.slot_manager.claim_slots(
        worker_id=worker_id, num_slots=ENVS, block=False)
    assert count == ENVS, "no claimable position"
    obs = buf.tensor_store.get_core_tensor("observations")
    act = buf.tensor_store.get_core_tensor("actions")
    rew = buf.tensor_store.get_core_tensor("rewards")
    s = torch.arange(start, start + count, device=buf.device, dtype=torch.float32)
    for t in range(T):
        obs[t, start:start + count, 0] = s * 1000 + t
        obs[t, start:start + count, 1] = float(generation)
        act[t, start:start + count, 0] = float(generation)
        rew[t, start:start + count] = float(generation)
    torch.cuda.synchronize()
    buf.slot_manager.mark_complete(
        start, count, policy_version=generation if version is None else version,
        worker_id=worker_id)
    return start


@pytest.fixture
def cleanup():
    bufs = []
    yield bufs
    for b in bufs:
        b.close()
        b.unlink()


# ---------------------------------------------------------------------------
# learner_read: zero_copy aliases and defers release; copy_out releases early
# ---------------------------------------------------------------------------

def test_zero_copy_aliases_buffer_and_defers_release(cleanup):
    buf = make_buffer()
    cleanup.append(buf)
    produce(buf, generation=1)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    with reader.acquire_horizons(timeout=5) as exp:
        # Views alias slot memory: a buffer mutation shows through.
        buf.tensor_store.get_core_tensor("observations")[0, exp["slot_indices"][0], 0] = -77.0
        assert float(exp["observations"][0, 0, 0]) == -77.0
        # Slots stay COMPLETE until the post-update consume.
        assert (buf.metadata.slot_status[exp["slot_indices"]] == STATUS_COMPLETE).all()
    assert (buf.metadata.slot_status[exp["slot_indices"]] == STATUS_EMPTY).all()


def test_copy_out_releases_at_copy_event_and_is_private(cleanup):
    buf = make_buffer(learner_read="copy_out")
    cleanup.append(buf)
    produce(buf, generation=1)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    with reader.acquire_horizons(timeout=5) as exp:
        idx = exp["slot_indices"]
        # Early release: slots already EMPTY before the learner even trains.
        assert (buf.metadata.slot_status[idx] == STATUS_EMPTY).all()
        # Private copy: an immediate overwrite doesn't reach the batch.
        before = exp["observations"].clone()
        produce(buf, generation=2)     # refills the just-released slots
        assert torch.equal(exp["observations"], before)
        # Stashed versions survive the refill.
        assert (exp["slot_policy_versions"] == 1).all()
        # Exiting a copied read must leave a subsequent writer fill intact.
    assert buf.metadata.get_complete_count() == ENVS  # generation-2 fill intact


def test_copy_out_consecutive_contexts_read_fresh_data(cleanup):
    buf = make_buffer(learner_read="copy_out")
    cleanup.append(buf)
    produce(buf, generation=1)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    with reader.acquire_horizons(timeout=5) as exp1:
        assert (exp1["slot_policy_versions"] == 1).all()
    produce(buf, generation=2)
    with reader.acquire_horizons(timeout=5) as exp2:
        assert (exp2["slot_policy_versions"] == 2).all()


# ---------------------------------------------------------------------------
# sample_windows — gather alignment, bounds, bookkeeping, recycle lifecycle
# ---------------------------------------------------------------------------

def _window_buffer(cleanup, **kw):
    dp = {"retention": "recycle_oldest", "learner_read": "copy_out", "seed": 0}
    dp.update(kw)
    buf = make_buffer(**dp)
    cleanup.append(buf)
    return buf


def _draw_windows(reader, *, batch_size, window, timeout=5):
    """Exercise physical gathers within an explicit reader-owned lease."""
    storage = reader.storage
    anchors, starts = reader.draw_window_anchors(batch_size // window, window, timeout=timeout)
    try:
        rows = starts[:, None] + torch.arange(window, device=storage.device)
        batch = gather_windows(storage, anchors, rows, storage.per_timestep_keys())
        batch.update(anchor_slots=anchors, anchor_t=starts, window=window,
                     slot_policy_versions=storage.metadata.slot_policy_version[anchors].copy())
        return batch
    finally:
        reader.finish_window_draw(anchors, window)


def test_sample_windows_gather_alignment(cleanup):
    buf = _window_buffer(cleanup)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    for g in range(SLOTS // ENVS):
        produce(buf, generation=7, worker_id=g)
    out = _draw_windows(reader, batch_size=64, window=W, timeout=5)
    M = 64 // W
    assert out["observations"].shape == (M, W, OBS)
    slots_t = torch.from_numpy(out["anchor_slots"]).to(buf.device)
    t0 = out["anchor_t"]
    for w in range(W):
        expect = (slots_t * 1000 + (t0 + w)).float()
        assert torch.equal(out["observations"][:, w, 0], expect), \
            f"window row {w} misaligned"
    assert (out["observations"][..., 1] == 7).all()      # generation channel
    assert int(t0.max()) <= T - W


def test_sample_windows_bookkeeping_and_lease_release(cleanup):
    buf = _window_buffer(cleanup)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    produce(buf, generation=1)
    out = _draw_windows(reader, batch_size=32, window=W, timeout=5)
    md = buf.metadata
    assert (md.slot_lease_count == 0).all()              # released at copy event
    assert md.slot_transitions_drawn.sum() == 32         # += W per anchor
    assert md.get_trained_units() == 32
    uniq, hits = np.unique(out["anchor_slots"], return_counts=True)
    assert md.slot_times_trained[uniq].tolist() == hits.tolist()   # one read per anchor hit
    assert (md.slot_status[uniq] == STATUS_COMPLETE).all()   # pool keeps data


def test_sample_windows_recycle_cycle_consistent_under_overwrite(cleanup):
    buf = _window_buffer(cleanup)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    gen = 0
    for _ in range(SLOTS // ENVS):
        gen += 1
        produce(buf, generation=gen, version=gen)
    for _ in range(20):
        out = _draw_windows(reader, batch_size=32, window=W, timeout=5)
        gen += 1
        produce(buf, generation=gen, version=gen)        # recycles the oldest read block
        slots_t = torch.from_numpy(out["anchor_slots"]).to(buf.device).float()
        t0 = out["anchor_t"].float()
        # Self-consistency: every drawn window matches (slot, t) sentinel of
        # a single fill generation — torn reads would break either check.
        assert torch.equal(out["observations"][:, 0, 0], slots_t * 1000 + t0)
        g = out["observations"][..., 1]
        assert (g[:, 0] == g[:, 1]).all(), "window spans two fill generations"


def test_sample_windows_replay_ratio_pins_draws(cleanup):
    # The slack (one round) must cover >= one claim (cold start), so the
    # learner may run ahead by exactly that much.
    buf = _window_buffer(cleanup, flow_control="replay_ratio")
    reader = SharedSlotBuffer(buf, slots=ENVS)
    produce(buf, generation=1)                                     # inserted = 32
    _draw_windows(reader, batch_size=32, window=W, timeout=5)         # trained 32 <= 64
    _draw_windows(reader, batch_size=32, window=W, timeout=5)         # trained 64 <= 64
    with pytest.raises(TimeoutError):
        _draw_windows(reader, batch_size=32, window=W, timeout=0.3)   # 96 > 64: UTD pinned
    produce(buf, generation=2)                                     # inserted = 64
    _draw_windows(reader, batch_size=32, window=W, timeout=5)         # unblocked


def test_per_draw_waits_for_the_minimum_complete_pool(cleanup):
    buf = _window_buffer(cleanup, min_complete_slots=2 * ENVS)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    produce(buf, generation=1)                                  # ENVS complete: below the minimum
    with pytest.raises(TimeoutError):
        _draw_windows(reader, batch_size=8, window=W, timeout=0.3)
    produce(buf, generation=2)                                  # 2 × ENVS: the sampler kicks in
    assert _draw_windows(reader, batch_size=8, window=W, timeout=5)["observations"].shape[0] == 4


def test_sample_windows_rejected_without_a_retaining_pool(cleanup):
    buf = make_buffer()
    reader = SharedSlotBuffer(buf, slots=ENVS)
    cleanup.append(buf)
    with pytest.raises(ValueError, match="requires retaining replay"):   # compose.check_window_retention now owns the rule
        _draw_windows(reader, batch_size=8, window=W)


# ---------------------------------------------------------------------------
# Sub-fill batches: batch smaller than one worker fill (replay shape)
# ---------------------------------------------------------------------------

def test_subfill_fifo_drains_fill_in_order(cleanup):
    """free_after_use with batch < fill: FIFO drains each fill front-to-back,
    so grid positions become whole-EMPTY in order and writers never
    fragment-starve."""
    buf = make_buffer()
    cleanup.append(buf)
    produce(buf, generation=1)                       # one 4-slot fill
    for start in (0, 2):
        reader = SharedSlotBuffer(buf, slots=2, block=2)
        with reader.acquire_horizons(timeout=5) as exp:
            assert list(exp["slot_indices"]) == [start, start + 1]
    assert buf.metadata.get_empty_count() == SLOTS   # position fully drained
    produce(buf, generation=2)                       # claim works again


def test_zero_copy_recycle_unblocks_writer_once_read(cleanup):
    """recycle_oldest + zero_copy: draws reuse the pool, unread data is never
    evicted, and the learner's own read of the oldest position is what lets
    the writer recycle it."""
    buf = make_buffer(retention="recycle_oldest", learner_read="zero_copy", seed=0)
    cleanup.append(buf)
    for g in range(SLOTS // ENVS):                   # fill the whole pool
        produce(buf, generation=g + 1, worker_id=g, version=g + 1)
    md = buf.metadata
    # writers blocked: everything is unread (never-evict-unread)
    start, count = buf.slot_manager.claim_slots(9, ENVS, block=False)
    assert count == 0
    reader = SharedSlotBuffer(buf, slots=ENVS, block=ENVS)
    with reader.acquire_horizons(timeout=5) as exp:
        oldest = exp["slot_indices"]
    assert (md.slot_status[oldest] == STATUS_COMPLETE).all()
    assert (md.slot_lease_count == 0).all()
    # the one read position is the one the writer may recycle
    start, count = buf.slot_manager.claim_slots(9, ENVS, block=False)
    assert (start, count) == (int(oldest[0]), ENVS)
    assert md.get_discarded_untrained() == 0         # never burned unread


# ---------------------------------------------------------------------------
# keep_until_stale on the GPU acquire path: the copy-event consume sweeps
# ---------------------------------------------------------------------------

def test_keep_until_stale_sweeps_at_copy_event(cleanup):
    buf = make_buffer(retention="keep_until_stale", learner_read="copy_out")
    cleanup.append(buf)
    for g, v in enumerate((1, 9, 10, 10)):
        produce(buf, generation=g, worker_id=g, version=v)
    reader = SharedSlotBuffer(buf, slots=ENVS, block=ENVS)
    with reader.acquire_horizons(timeout=5) as exp:
        stat = buf.metadata.slot_status
        ver = buf.metadata.slot_policy_version
        # Copy completion sweeps v=1 (v_now=10, max gap=2).
        assert (stat[ver == 1] == STATUS_EMPTY).all()
        assert (stat[ver >= 9] == STATUS_COMPLETE).all()
        assert exp["observations"].shape == (T, ENVS, OBS)


# ---------------------------------------------------------------------------
# Combo matrix smoke: every legal combo does produce → acquire → consume
# with consistent counters and zero dangling leases
# ---------------------------------------------------------------------------

# Legality is what the plugins declare: the read mode must be one the
# retention allows, and a flow that can hold the learner back needs a victim
# rule or writer backpressure behind it, or a full pool deadlocks.
_RET_CLS = {n: import_class(RETENTION[n]["type"]) if RETENTION[n] else FreeAfterUse for n in RETENTION}
_FLOW_CLS = {n: import_class(FLOW[n]["type"]) if FLOW[n] else NoFlowControl for n in FLOW}


def _legal(ret, flow, read, *, windows):
    r, f = _RET_CLS[ret], _FLOW_CLS[flow]
    if read not in r.legal_reads:
        return False
    if windows and not r.retains:
        return False
    return not f.gates_learner or r.has_victim_rule or f.writer_backpressure_is_contract


LEGAL_SLOT_COMBOS = [(ret, flow, read) for ret in RETENTION for flow in FLOW
                     for read in ("zero_copy", "copy_out") if _legal(ret, flow, read, windows=False)]
LEGAL_WINDOW_COMBOS = [(ret, flow, "copy_out") for ret in RETENTION for flow in FLOW
                       if _legal(ret, flow, "copy_out", windows=True)]


def _counters_consistent(md):
    total = (md.get_empty_count() + md.get_filling_count()
             + md.get_complete_count())
    assert total == SLOTS, f"counter drift: {total} != {SLOTS}"
    n_complete = int((md.slot_status == STATUS_COMPLETE).sum())
    assert n_complete == md.get_complete_count()
    assert (md.slot_lease_count >= 0).all()


@pytest.mark.parametrize("ret,flow,read", LEGAL_SLOT_COMBOS)
def test_combo_slot_cycle(cleanup, ret, flow, read):
    # a whole-buffer round: generous slack, so the cycle itself never gates
    buf = make_buffer(retention=ret, flow_control=flow, learner_read=read, seed=0, round_slots=SLOTS)
    cleanup.append(buf)
    for g in range(SLOTS // ENVS):
        produce(buf, generation=g + 1, worker_id=g, version=g + 1)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    with reader.acquire_horizons(timeout=10) as exp:
        assert exp["observations"].shape == (T, ENVS, OBS)
    _counters_consistent(buf.metadata)
    assert (buf.metadata.slot_lease_count == 0).all()
    # a second cycle keeps working (retention left a coherent pool behind)
    with reader.acquire_horizons(timeout=10) as exp2:
        assert exp2["observations"].shape == (T, ENVS, OBS)
    _counters_consistent(buf.metadata)


@pytest.mark.parametrize("ret,flow,read", LEGAL_WINDOW_COMBOS)
def test_combo_window_cycle(cleanup, ret, flow, read):
    buf = make_buffer(retention=ret, flow_control=flow, learner_read=read, seed=0, round_slots=SLOTS)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    cleanup.append(buf)
    for g in range(SLOTS // ENVS):
        produce(buf, generation=g + 1, worker_id=g, version=g + 1)
    for _ in range(3):
        out = _draw_windows(reader, batch_size=16, window=W, timeout=10)
        assert out["observations"].shape[1] == W
    _counters_consistent(buf.metadata)
    assert (buf.metadata.slot_lease_count == 0).all()


# ---------------------------------------------------------------------------
# Cross-process: real writer role (CUDA IPC + write path), collocated and
# disaggregated, producing continuously against a window-draw consumer
# ---------------------------------------------------------------------------

def _writer_proc(buffer_name, writer_device, n_fills, done_evt, err_q, fills_done):
    try:
        time.sleep(0.3)   # let IPC handles flush
        cfg = SharedGPUStorage.load_config(buffer_name, wait=True,
                                          timeout_seconds=30)
        cfg.device = writer_device
        buf = SharedGPUStorage(cfg, role="writer", verbose=False)
        for gen in range(1, n_fills + 1):
            start, count = buf.claim_slots(worker_id=1, num_slots=ENVS,
                                           timeout=30)
            s = torch.arange(start, start + count, device=writer_device,
                             dtype=torch.float32)
            for t in range(T):
                obs = torch.zeros((count, OBS), device=writer_device)
                obs[:, 0] = s * 1000 + t
                obs[:, 1] = float(gen)
                buf.write_range("observations", start, start + count, t, obs)
                buf.write_range("actions", start, start + count, t,
                                torch.full((count, ACT), float(gen),
                                           device=writer_device))
                buf.write_range("rewards", start, start + count, t,
                                torch.full((count,), float(gen),
                                           device=writer_device))
                buf.write_range("dones", start, start + count, t,
                                torch.zeros((count,), dtype=torch.bool,
                                            device=writer_device))
            buf.mark_complete(start, count, policy_version=gen)
        fills_done.set()
        done_evt.wait(timeout=60)
        buf.close()
    except Exception as exc:   # pragma: no cover
        import traceback
        err_q.put(f"{exc}\n{traceback.format_exc()}")


def _run_producer_consumer(writer_device, n_fills=12, draws=15):
    name = f"dp_xproc_{uuid.uuid4().hex[:8]}"
    buf = make_buffer(name=name, retention="recycle_oldest", learner_read="copy_out", seed=0)
    reader = SharedSlotBuffer(buf, slots=ENVS)
    # The ready flag is normally set by the learner orchestration after
    # buffer finalization; the owner here IS finalized at construction.
    from pathlib import Path
    Path(f"/dev/shm/{name}_ready").touch()
    ctx = mp.get_context("spawn")
    done_evt = ctx.Event()
    fills_done = ctx.Event()
    err_q = ctx.Queue()
    proc = ctx.Process(target=_writer_proc,
                       args=(name, writer_device, n_fills, done_evt, err_q, fills_done))
    proc.start()
    try:
        # Never-evict-unread: the writer can only recycle blocks the learner has
        # drawn from, so the consumer keeps drawing until every fill is in.
        n = 0
        while n < draws or not fills_done.is_set():
            n += 1
            assert n < 10_000, "writer never finished"
            out = _draw_windows(reader, batch_size=32, window=W, timeout=60)
            slots_t = torch.from_numpy(out["anchor_slots"]).to(buf.device).float()
            t0 = out["anchor_t"].float()
            assert torch.equal(out["observations"][:, 0, 0],
                               slots_t * 1000 + t0)
            g = out["observations"][..., 1]
            assert (g[:, 0] == g[:, 1]).all()
        done_evt.set()
        proc.join(timeout=60)
        assert not proc.is_alive()
        assert err_q.empty(), err_q.get()
    finally:
        done_evt.set()
        if proc.is_alive():
            proc.terminate()
        buf.close()
        buf.unlink()


def test_cross_process_collocated_recycle_windows():
    _run_producer_consumer("cuda:0")


@pytest.mark.skipif(not TWO_GPUS, reason="needs 2 GPUs")
def test_cross_process_disaggregated_recycle_windows():
    _run_producer_consumer("cuda:1")
