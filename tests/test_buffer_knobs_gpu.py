"""dex-rl's knob-interaction table, run against SharedSlotBuffer.

``PAIRS`` (dex-rl's ``tests/buffer_knob_table.py``) is the contract: one
row per pairing with a scripted op sequence and the observable it must produce.
The same rows run here against the real host — a SlotManager over shared
memory with GPU tensors behind it — so a knob behaves identically on both
backings, and a divergence fails one row by name. Refused rows must be refused
by the shared composition check with the same message before allocation.

Host-only knobs have rows of their own below (``HOST``), in the same vocabulary:
what only exists once the table is shared — stale-writer reclaim, two shards
read by two ranks, the PER write-back onto the shared priority column. The
read-mode release points (copy_out at the copy event, zero_copy through the
update) and the min_complete_slots wait are pinned in test_gpu_data_path.py.
"""
import importlib.util
import time
import uuid

from dex_rl.config_data import config_root
import numpy as np
import pytest
import torch
from dex_rl.buffers import ReplayRules, build_strategy
from dex_rl.buffers.slot_table import Status
from dex_rl.core.types import TensorSpec

from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from dex_scale.replay_buffers import SharedStorageConfig, SharedGPUStorage, BufferConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager

pytestmark = [pytest.mark.replay_buffer, pytest.mark.gpu,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

# The table is dex-rl test scaffolding (repo-root tests/, never in the wheel):
# one source of truth for both hosts, loaded from the dex-rl checkout. In a
# checkout config_root() is <checkout>/configs, so its parent is the checkout
# root; in a wheel it is dex_rl/configs, which has no tests/ beside it, and the
# skip below names that case.
_TABLE = config_root().parent / "tests" / "buffer_knob_table.py"
if not _TABLE.exists():
    pytest.skip("dex-rl knob table is test scaffolding of the dex-rl checkout; run against an editable install",
                allow_module_level=True)
_spec = importlib.util.spec_from_file_location("buffer_knob_table", _TABLE)
_table = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_table)
PAIRS, N, T, row = _table.PAIRS, _table.N, _table.T, _table.row

SPECS = [TensorSpec("obs", (2,)), TensorSpec("action", (1,)), TensorSpec("reward", ()),
         TensorSpec("done", (), dtype="bool")]
WRITER = 1


def _policy(replay: dict) -> dict:
    return {k: replay.get(k) for k in ("retention", "flow_control")}


def _slots(block: int) -> np.ndarray:
    return np.arange(block * N, (block + 1) * N)


def _gpu(r, slots_per_read: int):
    cfg = SharedStorageConfig(
        buffer_name=f"knobs_{uuid.uuid4().hex[:8]}", device="cuda:0", timesteps=T,
        max_num_slots=r["rounds"] * N, input_shape=(2,), output_shape=(1,), use_separate_process=False,
        replay_buffer=BufferConfig(**_policy(r["replay"]), learner_read=r["learner_read"],
                                         min_complete_slots=r["min_complete_slots"], round_slots=N, seed=0))
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    backing = SharedSlotBuffer(gpu, specs=SPECS, obs_keys=["obs"], slots=slots_per_read, block=N, info_specs={})
    strategy = build_strategy(r["replay"]["sampling"], granularity=r["consumer"])
    backing.check_composition(strategy, r["consumer"], min_draw_span=2, staleness_tolerant=r["tolerant"])
    return gpu, backing, strategy


def _fill(gpu: SharedGPUStorage, version: int) -> bool:
    start, count = gpu.slot_manager.claim_slots(worker_id=WRITER, num_slots=N, block=False)
    if count == 0:
        return False
    gpu.tensor_store.get_core_tensor("observations")[:, start:start + N] = float(version)
    gpu.tensor_store.get_core_tensor("last_obs")[start:start + N] = float(version)   # per-slot s_T
    torch.cuda.synchronize()
    gpu.slot_manager.mark_complete(start, N, policy_version=version, worker_id=WRITER)
    return True


def _complete_versions(backing) -> list[int]:
    view = backing.metadata()
    return sorted(set(view.version[view.complete].tolist()))


def _run_buffer(r) -> None:
    two_rounds = any(op[0].startswith("read2") for op in r["script"])
    gpu, backing, strategy = _gpu(r, 2 * N if two_rounds else N)
    try:
        seen = []
        for op, *args in r["script"]:
            if op == "fill":
                assert _fill(gpu, args[0]), (r["name"], "no claimable position")
            elif op == "fill_raises":
                assert not _fill(gpu, 99), r["name"]           # the host reports (0, 0) where the local raises
            elif op == "read":
                with backing.acquire() as b:
                    got = sorted(b.data["_version"].unique().tolist())
                seen.append(got)
                if args[0] is not None:
                    assert got == args[0], (r["name"], seen)
            elif op == "read2":
                with backing.acquire() as b:
                    assert sorted(b.data["_version"].unique().tolist()) == args[0], r["name"]
            elif op == "read2_has":
                with backing.acquire() as b:
                    assert args[0] in b.data["_version"].unique().tolist(), r["name"]
            elif op == "complete_versions":
                assert _complete_versions(backing) == args[0], (r["name"], _complete_versions(backing))
            elif op == "complete_rounds":
                assert backing.complete_slots // N == args[0], (r["name"], backing.complete_slots // N)
            elif op == "empty_rounds":
                for rd in args[0]:
                    assert (gpu.slot_manager.table.status[_slots(rd)] == Status.EMPTY).all(), r["name"]
            elif op == "draw_cols_within":
                _, cols = backing.draw_anchors(strategy, 200, span=2)
                backing.end_draw()
                allowed = {s for rd in args[0] for s in _slots(rd).tolist()}
                frac = np.mean([c in allowed for c in cols.tolist()])
                assert frac > (0.9 if len(args[0]) < r["rounds"] else 0.99), (r["name"], frac)
            elif op == "prioritize_round":
                backing.write_priorities(_slots(args[0]), np.full(N, 1000.0))
            elif op == "set_priority":
                backing.write_priorities(_slots(args[0]), np.full(N, float(args[1])))
            elif op == "ready":
                assert backing.ready_to_draw() is args[0], r["name"]
            elif op == "rows_are":
                assert backing.total_writes == args[0] * T and backing.size == args[0] * T, (
                    r["name"], backing.total_writes, backing.size, args[0] * T)
            elif op == "boundary_reads_sT":
                _, cols = backing.draw_anchors(strategy, 200, span=2)
                boundary = backing.gather_boundary(cols, [args[0]])[args[0]]
                backing.end_draw()
                for c, b in zip(cols.tolist(), boundary, strict=True):
                    assert float(b.flatten()[0]) == float(c // N), (r["name"], c, float(b.flatten()[0]))
            else:
                raise AssertionError(f"unknown buffer op {op!r}")
    finally:
        backing.close()
        gpu.close()
        gpu.unlink()


def _run_table(r, md) -> None:
    """Table-level rows on the shared-memory host: a claim is the host's claim
    (``claimable`` = the claim that the next ``claim`` completes)."""
    cfg = BufferConfig(**_policy(r["replay"]), learner_read=r["learner_read"], round_slots=N, seed=0)
    sm = SlotManager(md, num_shards=1, replay_buffer=cfg, timesteps=T)
    strategy = build_strategy(r["replay"]["sampling"], granularity=r["consumer"])
    sm.table.bind_strategy(strategy)
    pending = None
    for op, *args in r["script"]:
        if op == "claim":
            if pending != args[0]:
                start, count = sm.claim_slots(WRITER, N, block=False)
                assert (start, count) == (args[0] * N, N), (r["name"], start, count)
            pending = None
            assert sm.mark_complete(args[0] * N, N, policy_version=args[1], worker_id=WRITER), r["name"]
        elif op == "claimable":
            start, count = sm.claim_slots(WRITER, N, block=False)
            assert (start, count) == (args[0] * N, N), (r["name"], start, count)
            pending = args[0]
        elif op == "claimable_raises":
            assert sm.claim_slots(WRITER, N, block=False) == (0, 0), r["name"]
        elif op == "draw":
            md.acquire_lock()
            try:
                sm.table.account_draw(_slots(args[0]), T)
            finally:
                md.release_lock()
        elif op == "learner_may_draw":
            assert sm.table.learner_may_draw(1) is args[0], r["name"]
        elif op == "discarded_unread":
            assert sm.table.counters.discarded_unread == args[0], (r["name"], sm.table.counters.discarded_unread)
        elif op == "consume_frees":
            before = sm.table.status.copy()
            md.acquire_lock()
            try:
                sm.table.acquire(_slots(args[0]))
            finally:
                md.release_lock()
            sm.consume_batch(_slots(args[0]))
            freed = sorted({b for b in range(r["rounds"])
                            if (before[_slots(b)] == Status.COMPLETE).all()
                            and (sm.table.status[_slots(b)] == Status.EMPTY).all()})
            assert freed == args[1], (r["name"], freed)
        elif op == "select_excludes":
            pick = strategy.select(sm.table.view(), N, np.random.default_rng(0))
            assert not set(pick.tolist()) & set(_slots(args[0]).tolist()), r["name"]
        elif op == "select_includes":
            seen: set[int] = set()
            for seed in range(20):
                seen |= set(strategy.select(sm.table.view(), N, np.random.default_rng(seed)).tolist())
            assert seen & set(_slots(args[0]).tolist()), r["name"]
        elif op == "acquire":                          # an in-flight read holds the block's lease (host: under the lock)
            md.acquire_lock()
            try:
                sm.table.acquire(_slots(args[0]))
            finally:
                md.release_lock()
        elif op == "release":
            md.acquire_lock()
            try:
                sm.table.release(_slots(args[0]))
            finally:
                md.release_lock()
        else:
            raise AssertionError(f"unknown table op {op!r}")


def _shm(slots: int) -> SharedMetadata:
    return SharedMetadata(f"knobs_{uuid.uuid4().hex[:8]}", max_num_slots=slots, create=True)


@pytest.fixture
def md():
    m = _shm(64)
    yield m
    m.close()
    m.unlink()


@pytest.mark.parametrize("r", PAIRS, ids=[p["name"] for p in PAIRS])
def test_knob_pair_on_the_host(r):
    if r["refused"]:
        from dex_rl.buffers.compose import check_composition

        from dex_scale.learners.dex_rl import plan_buffer_read

        with pytest.raises(ValueError, match=r["refused"]):
            strategy = build_strategy(r["replay"]["sampling"], granularity=r["consumer"])
            plan_buffer_read(r["consumer"], None if r["consumer"] == "window" else N, r["min_complete_slots"])
            check_composition(
                strategy=strategy, consumer_granularity=r["consumer"],
                replay_rules=ReplayRules.from_config(_policy(r["replay"])),
                learner_read=r["learner_read"], staleness_tolerant=r["tolerant"],
            )
        return
    if r["level"] == "table":
        md = _shm(r["rounds"] * N)
        try:
            _run_table(r, md)
        finally:
            md.close()
            md.unlink()
    else:
        _run_buffer(r)


# ── host-only knobs ─────────────────────────────────────────────────────────

def test_write_priorities_steer_the_next_prioritized_draw():
    r = row("Prioritized x RecycleOldest: priorities written after a read steer the next draw",
                   {"sampling": {"type": "Prioritized", "alpha": 1.0}, "retention": "RecycleOldest"}, rounds=4)
    gpu, backing, _ = _gpu(r, N)
    try:
        for v in range(4):
            assert _fill(gpu, v)
        with backing.acquire() as b:
            first = sorted(b.data["_version"].unique().tolist())
        backing.write_priorities(_slots(2), np.full(N, 1e6))
        hits = 0
        for _ in range(10):
            with backing.acquire() as b:
                hits += b.data["_version"].unique().tolist() == [2]
        assert hits >= 9, (first, hits)
    finally:
        backing.close()
        gpu.close()
        gpu.unlink()


def test_stale_writer_position_is_reclaimed_and_its_late_complete_refused(md):
    sm = SlotManager(md, num_shards=1, replay_buffer=BufferConfig(round_slots=N, seed=0), timesteps=T)
    sm.stale_timeout = 0.05
    start, _ = sm.claim_slots(7, N, block=False)
    time.sleep(0.1)
    sm.detect_and_clear_stale()
    again, _ = sm.claim_slots(9, N, block=False)
    assert again == start
    assert sm.mark_complete(start, N, policy_version=1, worker_id=7) is False
    assert sm.mark_complete(start, N, policy_version=2, worker_id=9) is True


def test_two_shards_two_ranks_read_disjoint_positions(md):
    """learner_batch_slots per rank: each rank selects only inside its shard."""
    sm = SlotManager(md, num_shards=2, replay_buffer=BufferConfig(round_slots=N, seed=0), timesteps=T)
    half = md.max_num_slots // 2
    for shard in (0, 1):
        start, count = sm.claim_slots(WRITER, N, block=False, preferred_shard=shard)
        assert count == N and (start // half) == shard
        sm.mark_complete(start, N, policy_version=shard, worker_id=WRITER)
    picks = [sm.select_batch(lo, lo + half, N, N, None, np.random.default_rng(0)) for lo in (0, half)]
    assert picks[0] is not None and picks[1] is not None
    assert (picks[0] < half).all() and (picks[1] >= half).all()


def test_two_shards_window_draws_stay_inside_each_ranks_shard(md):
    """A per-draw rank draws anchors only from its own shard, as its whole-horizon
    counterpart selects only there."""
    sm = SlotManager(md, num_shards=2, replay_buffer=BufferConfig(retention="RecycleOldest", round_slots=N, seed=0),
                     timesteps=T)
    half = md.max_num_slots // 2
    for shard in (0, 1):
        for _ in range(2):
            start, count = sm.claim_slots(WRITER, N, block=False, preferred_shard=shard)
            assert count == N and start // half == shard
            sm.mark_complete(start, N, policy_version=shard, worker_id=WRITER)
    for lo in (0, half):
        anchors = sm.draw_windows(lo, lo + half, 16, 2, None, np.random.default_rng(0))
        assert anchors is not None and (anchors >= lo).all() and (anchors < lo + half).all()
        sm.account_window_draw(anchors, 2)
