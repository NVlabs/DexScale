"""Model-based fuzz and live-writer races for the slot host.

Fast check of the whole replay-buffer feature set without the full suite:
``scripts/test_replay_buffer.sh`` (CPU tier, marker ``replay_buffer and not
gpu``) and ``scripts/test_replay_buffer.sh --gpu`` (GPU tier).

Fuzz: one random op sequence (claim, complete, abandon, whole-horizon read +
consume, window draw + account) drives dex_rl's local SlotTable and dex_scale's
SlotManager over shared memory in lockstep; after every op the two tables must
agree column for column. The local table is the model; the host may only add
locks, worker ids and heartbeats around it.

Races: several writers claim/fill/complete continuously while a reader selects
and consumes, on the real shared-memory manager. Every batch carries a
sentinel (the writer stamps its version on every slot of a fill) so a torn
batch — slots from two fills, or a slot re-claimed mid-read — is detectable,
and the table invariants are checked under the lock after every step.
"""
import threading
import time
import uuid

import numpy as np
import pytest
import torch
from dex_rl.buffers.sampling import LeastTrainedFirst, UniformWindows
from dex_rl.buffers.slot_table import SlotTable, Status
from dex_rl.core.buffer import NotEnoughUnits

from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.config import BufferConfig

pytestmark = [pytest.mark.replay_buffer]

T, K, SLOTS = 4, 4, 32          # horizon, slots per claim, pool size
RETENTIONS = {
    "free_after_use": None,
    "keep_k_uses": {"type": "dex_rl.buffers.retention.KeepKUses", "k": 2},
    "keep_until_stale": {"type": "dex_rl.buffers.retention.KeepUntilStale", "max_version_gap": 2},
    "recycle_oldest": {"type": "dex_rl.buffers.retention.RecycleOldest"},
}
COLUMNS = ("status", "claim_seq", "version", "times_trained", "transitions_drawn", "priority", "lease")


def _config(retention: str, learner_read: str) -> BufferConfig:
    return BufferConfig(retention=RETENTIONS[retention], learner_read=learner_read,
                           round_slots=K, seed=0)


@pytest.fixture
def md():
    m = SharedMetadata(f"fuzz_{uuid.uuid4().hex[:8]}", max_num_slots=SLOTS, create=True)
    yield m
    m.close()
    m.unlink()


def _same(a: SlotTable, b: SlotTable) -> None:
    for name in COLUMNS:
        assert np.array_equal(getattr(a, name), getattr(b, name)), \
            f"{name}: model {getattr(a, name).tolist()} vs host {getattr(b, name).tolist()}"
    for name in ("next_claim_seq", "inserted", "trained", "discarded_unread", "cursor"):
        assert getattr(a.counters, name) == getattr(b.counters, name), name


# ---------------------------------------------------------------------------
# Model-based fuzz: the host over shared memory equals the local table
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("retention,learner_read", [
    ("free_after_use", "zero_copy"), ("keep_k_uses", "zero_copy"),
    ("keep_until_stale", "copy_out"), ("recycle_oldest", "zero_copy"), ("recycle_oldest", "copy_out"),
])
def test_host_over_shared_memory_matches_the_local_table(md, retention, learner_read):
    cfg = _config(retention, learner_read)
    host = SlotManager(md, num_shards=1, replay_buffer=cfg, timesteps=T)
    model = SlotTable(SLOTS, T, cfg.replay_rules(), round_slots=K, learner_read=learner_read)
    rng = np.random.default_rng(7)
    filling: list[np.ndarray] = []          # claims not yet completed (both sides in step)
    held: list[np.ndarray] = []             # whole-horizon reads not yet consumed
    version = 0
    for step in range(300):
        op = rng.choice(["claim", "complete", "abandon", "read", "consume", "window"])
        if op == "claim":
            try:
                b = model.claimable_block(K)
            except NotEnoughUnits:
                assert host.claim_slots(1, K, block=False) == (0, 0)
                continue
            slots = np.arange(b * K, (b + 1) * K)
            model.claim(slots, 0)
            assert host.claim_slots(1, K, block=False) == (int(slots[0]), K)
            filling.append(slots)
        elif op == "complete" and filling:
            slots = filling.pop(int(rng.integers(len(filling))))
            version += 1
            model.complete(slots, policy_version=version)
            assert host.mark_complete(int(slots[0]), K, policy_version=version, worker_id=1)
        elif op == "abandon" and filling:
            slots = filling.pop(int(rng.integers(len(filling))))
            model.abandon(slots)
            assert host.abandon_slots(int(slots[0]), K) == K
        elif op == "read" and not held:          # acquire() is exclusive: one held batch
            picked = host.select_batch(0, SLOTS, K, K, None, np.random.default_rng(step))
            if model.replay_rules.retaining:
                view = model.block_view(K)
                try:
                    want = LeastTrainedFirst().select(view, 1, np.random.default_rng(step))
                except NotEnoughUnits:
                    want = None
            else:
                tiles = model.complete_blocks(K)
                want = tiles[:1] if tiles.size else None
            if want is None or not model.learner_may_draw(K * T):
                assert picked is None
                continue
            slots = np.arange(want[0] * K, (want[0] + 1) * K)
            assert picked is not None and picked.tolist() == slots.tolist()
            model.acquire(slots)
            held.append(slots)
        elif op == "consume" and held:
            slots = held.pop(int(rng.integers(len(held))))
            model.consume(slots)
            host.consume_batch(slots)
        elif op == "window" and model.replay_rules.retaining:
            anchors = host.draw_windows(0, SLOTS, 8, 2, None, np.random.default_rng(step))
            try:
                want = UniformWindows().select(model.view(), 8, np.random.default_rng(step))
            except NotEnoughUnits:
                want = None
            if want is None:
                assert anchors is None
                continue
            assert anchors is not None and anchors.tolist() == want.tolist()
            model.acquire(np.unique(want))
            model.account_draw(want, 2)
            model.release(np.unique(want))
            host.account_window_draw(anchors, 2)
        _same(model, host.table)
        # host-only facts stay consistent with the table
        assert (md.slot_worker_ids[md.slot_status == Status.EMPTY] == -1).all()
        assert md.get_empty_count() + md.get_filling_count() + md.get_complete_count() == SLOTS


# ---------------------------------------------------------------------------
# Live-writer races on the shared-memory manager
# ---------------------------------------------------------------------------

def _invariants(sm: SlotManager) -> None:
    md = sm.metadata
    md.acquire_lock()
    try:
        status, lease, worker = md.slot_status, md.slot_lease_count, md.slot_worker_ids
        assert (lease >= 0).all()
        assert not ((status == Status.FILLING) & (lease > 0)).any(), "a FILLING slot is leased"
        assert (worker[status == Status.EMPTY] == -1).all()
        for pos in range(0, SLOTS, K):
            seg = status[pos:pos + K]
            assert (seg == seg[0]).all(), f"position {pos} is not claimed/completed as a unit"
    finally:
        md.release_lock()


def _writer(sm: SlotManager, worker_id: int, stop: threading.Event, fills: list, errors: list,
            observations: list | None = None) -> None:
    version = worker_id * 1000
    try:
        while not stop.is_set():
            started = time.perf_counter()
            start, count = sm.claim_slots(worker_id, K, block=False)
            if observations is not None:
                observations.append((worker_id, bool(count), time.perf_counter() - started))
            if not count:
                time.sleep(0.0005)
                continue
            version += 1
            sm.metadata.slot_priority[start:start + count] = float(version)   # the payload sentinel
            time.sleep(0.0002)
            if sm.mark_complete(start, count, policy_version=version, worker_id=worker_id):
                fills.append(version)
    except Exception as e:                      # surfaced by the test thread
        errors.append(e)


class RecentWindows(UniformWindows):
    """Stress sampler: bias towards fresh fragments without excluding older ones."""
    def select(self, view, count, rng):
        pool = view.drawable()
        if not pool.size:
            raise NotEnoughUnits("empty recency pool")
        age = view.claim_seq[pool].max() - view.claim_seq[pool]
        weights = np.exp(-age / 4.0)
        return rng.choice(pool, count, replace=True, p=weights / weights.sum())


def _reader(sm: SlotManager, stop: threading.Event, batches: list, errors: list, window: bool,
            logical_span: int = 0, recency: bool = False) -> None:
    rng = np.random.default_rng(1)
    try:
        while not stop.is_set():
            if logical_span:
                plan = sm.draw_logical_windows(8, logical_span, 1, RecentWindows() if recency else None, rng)
                if plan is None:
                    time.sleep(0.0005)
                    continue
                try:
                    sentinel = sm.metadata.slot_priority[plan.columns].copy()
                    steps = sm.logical.stream_steps(torch.from_numpy(plan.columns)).numpy() + plan.rows
                    assert (np.diff(steps, axis=1) == 1).all(), "discontinuous trajectory"
                    time.sleep(0.0003)
                    assert np.array_equal(sm.metadata.slot_priority[plan.columns], sentinel), "leased payload rewritten"
                    sm.account_logical_draw(plan)
                    batches.append(len(plan.anchor_slots))
                finally:
                    sm.release_logical_draw(plan)
            elif window:
                anchors = sm.draw_windows(0, SLOTS, 8, 2, None, rng)
                if anchors is None:
                    time.sleep(0.0005)
                    continue
                sentinel = sm.metadata.slot_priority[anchors].copy()
                versions = sm.metadata.slot_policy_version[anchors].copy()
                time.sleep(0.0003)
                assert np.array_equal(sm.metadata.slot_priority[anchors], sentinel), "leased slot rewritten"
                assert np.array_equal(sm.metadata.slot_policy_version[anchors], versions)
                sm.account_window_draw(anchors, 2)
                batches.append(len(anchors))
            else:
                idx = sm.select_batch(0, SLOTS, K, K, None, rng)
                if idx is None:
                    time.sleep(0.0005)
                    continue
                versions = sm.metadata.slot_policy_version[idx]
                assert (versions == versions[0]).all(), f"torn batch: versions {versions.tolist()}"
                assert (sm.metadata.slot_priority[idx] == float(versions[0])).all(), "payload from another fill"
                time.sleep(0.0003)
                assert (sm.metadata.slot_policy_version[idx] == versions[0]).all(), "re-claimed mid-read"
                sm.consume_batch(idx)
                batches.append(int(versions[0]))
    except Exception as e:
        errors.append(e)


def _race(md, retention: str, learner_read: str, *, window: bool, seconds: float = 1.5,
          logical_span: int = 0, recency: bool = False, stats: dict | None = None) -> tuple[list, list]:
    cfg = _config(retention, learner_read)
    cfg.window_mode = "logical" if logical_span else "default"
    sm = SlotManager(md, num_shards=1, replay_buffer=cfg, timesteps=T)
    sm.stale_timeout = 10.0
    stop, fills, batches, errors = threading.Event(), [], [], []
    observations = [] if stats is not None else None
    threads = [threading.Thread(target=_writer, args=(sm, w, stop, fills, errors, observations)) for w in (1, 2, 3)]
    threads.append(threading.Thread(target=_reader, args=(sm, stop, batches, errors, window, logical_span, recency)))
    started = time.perf_counter()
    for t in threads:
        t.start()
    deadline = time.time() + seconds
    while time.time() < deadline:
        _invariants(sm)
        time.sleep(0.01)
    stop.set()
    for t in threads:
        t.join(timeout=10)
        assert not t.is_alive(), "race worker did not stop"
    assert not errors, errors[0]
    _invariants(sm)
    if stats is not None:
        elapsed = time.perf_counter() - started
        refused = sum(not success for _, success, _ in observations)
        stats.update(seconds=elapsed, fills=len(fills), writer_fps=len(fills) * K * T / elapsed,
                     refusals_per_second=refused / elapsed,
                     refusal_fraction=refused / max(1, len(observations)),
                     claim_ms_p95=float(np.percentile([v[2] for v in observations], 95)) * 1000,
                     reader_batches_per_second=len(batches) / elapsed,
                     refused_poll_sleep_seconds=refused * 0.0005)
    return fills, batches


def test_logical_recency_leases_allow_concurrent_writer_progress():
    md = SharedMetadata(f"logical_race_{uuid.uuid4().hex[:8]}", SLOTS, window_mode="logical", logical_block_slots=K)
    try:
        stats = {}
        fills, batches = _race(md, "recycle_oldest", "copy_out", window=True,
                               logical_span=6, recency=True, stats=stats)
        assert len(fills) > 10 and len(batches) > 10, stats
        assert not md.slot_lease_count.any()
    finally:
        md.close()
        md.unlink()


def test_race_claims_against_frees_never_tear_a_batch(md):
    """free_after_use: writers refill positions the moment consume frees them;
    the reader never sees a slot from two fills."""
    fills, batches = _race(md, "free_after_use", "zero_copy", window=False)
    assert len(fills) > 10 and len(batches) > 10
    assert md.get_discarded_untrained() == 0


def test_race_recycling_never_evicts_a_leased_or_unread_block(md):
    """recycle_oldest under zero_copy: claims recycle read blocks while the
    reader holds leases on others; a leased or unread block is never overwritten."""
    fills, batches = _race(md, "recycle_oldest", "zero_copy", window=False)
    assert len(fills) > 10 and len(batches) > 10
    assert md.get_discarded_untrained() == 0


@pytest.mark.parametrize("learner_read", ["copy_out", "zero_copy"])
def test_race_window_draws_against_recycling(md, learner_read):
    """recycle_oldest: iid window draws lease slots while writers recycle (the
    ring cursor under copy_out, the oldest read block under zero_copy); a
    leased slot's payload is never rewritten under a draw."""
    fills, batches = _race(md, "recycle_oldest", learner_read, window=True)
    assert len(fills) > 8 and len(batches) > 10


def test_stale_reclaim_hands_a_dead_writers_position_to_another(md):
    """A writer that stops heartbeating loses its FILLING position to the
    detector; its late complete is refused, the new owner's is accepted."""
    sm = SlotManager(md, num_shards=1, timesteps=T)
    sm.stale_timeout = 0.05
    start, _ = sm.claim_slots(7, K, block=False)
    for _ in range(SLOTS // K - 1):
        sm.claim_slots(8, K, block=False)                      # pool full
    time.sleep(0.1)
    sm.detect_and_clear_stale()                                # everyone is stale: all reclaimed
    assert md.get_empty_count() == SLOTS
    again, _ = sm.claim_slots(9, K, block=False)
    assert again == start
    assert sm.mark_complete(start, K, policy_version=1, worker_id=7) is False
    assert sm.mark_complete(start, K, policy_version=2, worker_id=9) is True
    _invariants(sm)
