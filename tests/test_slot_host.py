"""Data-plane knob unit tests — the SlotManager over CPU-shm metadata, no GPU.

Every decision comes from dex_rl's SlotTable bound over the shared columns;
these tests pin the host's composition of it: claims (grid, locality, cursor,
recycling), completes, consumes, gates, batch selection, window draws, leases.
The GPU data-path integration lives in test_gpu_data_path.py.
"""
import itertools
import uuid

import numpy as np
import pytest
from dex_rl.buffers.flow import BUILTIN_FLOWS
from dex_rl.buffers.retention import BUILTIN_RETENTIONS, RecycleOldest
from dex_rl.buffers.sampling import (
    LeastTrainedFirst,
    MixedFreshReplay,
    Prioritized,
    PrioritizedWindows,
    UniformReplay,
    UniformWindows,
    VersionWindow,
)

from dex_scale.replay_buffers.shared_metadata import (
    STATUS_COMPLETE,
    STATUS_EMPTY,
    SharedMetadata,
)
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.config import LEARNER_READS, BufferConfig

pytestmark = [pytest.mark.replay_buffer]

T = 4
RNG = np.random.default_rng(0)

# Short names for the shipped plugins, with the parameters a test starts from.
RETENTION = {
    "free_after_use": None,
    "keep_until_stale": {"type": "dex_rl.buffers.retention.KeepUntilStale", "max_version_gap": 3},
    "keep_k_uses": {"type": "dex_rl.buffers.retention.KeepKUses", "k": 2},
    "recycle_oldest": {"type": "dex_rl.buffers.retention.RecycleOldest"},
}
FLOW = {
    "none": None,
    "replay_ratio": {"type": "dex_rl.buffers.flow.ReplayRatio", "target": 1.0, "tolerance_rounds": 1},
    "min_fresh_fraction": {"type": "dex_rl.buffers.flow.MinFreshFraction", "fraction": 0.5},
}
PLUGIN_PARAMS = {"max_version_gap", "k", "target", "tolerance_rounds", "fraction"}


def _cfg(retention="free_after_use", flow_control="none", learner_read="zero_copy",
         round_slots=4, seed=None, **params):
    ret = dict(RETENTION[retention] or {}) or None
    flow = dict(FLOW[flow_control] or {}) or None
    for name, value in params.items():
        assert name in PLUGIN_PARAMS, name
        target = ret if name in ("max_version_gap", "k") else flow
        target[name] = value
    return BufferConfig(retention=ret, flow_control=flow, learner_read=learner_read,
                           round_slots=round_slots, seed=seed)


@pytest.fixture
def md():
    """Fresh 16-slot metadata region with a unique shm name."""
    m = SharedMetadata(f"dp_test_{uuid.uuid4().hex[:8]}", max_num_slots=16, create=True)
    yield m
    m.close()
    m.unlink()


def _mgr(md, retention="free_after_use", learner_read="zero_copy", **kw) -> SlotManager:
    return SlotManager(md, num_shards=1, replay_buffer=_cfg(retention, learner_read=learner_read, **kw),
                       timesteps=T)


def fill(sm: SlotManager, start: int, count: int = 4, *, worker=0, version=1, trained=0,
         priority=1.0) -> np.ndarray:
    """Claim + complete one grid position the way a writer does, then set
    the read-side columns a test wants to start from."""
    s, c = sm.claim_slots(worker, count, block=False)
    assert (s, c) == (start, count), f"expected position {start}, got {(s, c)}"
    sm.mark_complete(s, c, policy_version=version, worker_id=worker)
    md = sm.metadata
    md.slot_times_trained[s:s + c] = trained
    md.slot_priority[s:s + c] = priority
    return np.arange(s, s + c)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def test_learner_read_legality_comes_from_the_retention_declaration():
    """A read mode is legal exactly when the plugin declares it (a zero-copy
    read leases its slots for the whole update)."""
    names = {"FreeAfterUse": "free_after_use", "KeepUntilStale": "keep_until_stale",
             "KeepKUses": "keep_k_uses", "RecycleOldest": "recycle_oldest"}
    flows = {"NoFlowControl": "none", "ReplayRatio": "replay_ratio", "MinFreshFraction": "min_fresh_fraction"}
    assert {c.__name__ for c in BUILTIN_RETENTIONS} == set(names)
    assert {c.__name__ for c in BUILTIN_FLOWS} == set(flows)
    for ret_cls, flow_cls, read in itertools.product(BUILTIN_RETENTIONS, BUILTIN_FLOWS, LEARNER_READS):
        ret, flow = names[ret_cls.__name__], flows[flow_cls.__name__]
        if read in ret_cls.legal_reads:
            assert _cfg(ret, flow, read).is_retaining == ret_cls.retains
        else:
            with pytest.raises(ValueError, match="legal_reads"):
                _cfg(ret, flow, read)


def test_plugin_params_are_validated_where_the_plugin_is_built():
    with pytest.raises((TypeError, ValueError)):
        BufferConfig(retention={"type": "dex_rl.buffers.retention.KeepKUses"}, learner_read="copy_out")
    with pytest.raises(ValueError, match="RecycleOldest"):
        BufferConfig(retention={"type": "dex_rl.buffers.retention.RecycleOldest", "k": 2})
    with pytest.raises(ValueError):
        BufferConfig(retention={"type": "dex_rl.buffers.retention.NoSuchPolicy"})
    with pytest.raises(ValueError, match=r"\{type:"):
        BufferConfig(flow_control={"target": 1.0})


def test_default_config_is_todays_behavior_and_roundtrips():
    cfg = BufferConfig()
    assert cfg.is_default and not cfg.is_retaining
    cfg = _cfg("recycle_oldest", "replay_ratio", "copy_out", seed=7)
    assert BufferConfig.from_dict(cfg.to_dict()) == cfg
    assert isinstance(cfg.replay_rules().retention, RecycleOldest)


# ---------------------------------------------------------------------------
# Claims: grid, locality, claim_seq, status counts derive from the column
# ---------------------------------------------------------------------------

def test_claims_walk_grid_positions_and_stamp_claim_order(md):
    sm = _mgr(md)
    a = fill(sm, 0, worker=1, version=3)
    b = fill(sm, 4, worker=2, version=4)
    assert md.slot_claim_seq[a].tolist() == [0] * 4 and md.slot_claim_seq[b].tolist() == [1] * 4
    assert md.slot_policy_version[b].tolist() == [4] * 4          # stamped at complete
    assert md.slot_worker_ids[a].tolist() == [1] * 4
    assert (md.get_empty_count(), md.get_filling_count(), md.get_complete_count()) == (8, 0, 8)
    assert md.get_inserted_units() == 8 * T


def test_claim_must_tile_the_buffer(md):
    sm = _mgr(md)
    with pytest.raises(ValueError, match="tile"):
        sm.claim_slots(0, 3, block=False)


def test_locality_prefers_the_writers_shard_then_touching_then_foreign(md):
    sm = SlotManager(md, num_shards=2, slots_per_shard=8, timesteps=T,   # 4 positions of 4
                     replay_buffer=BufferConfig(claim_locality="prefer"))
    assert sm.claim_slots(1, 4, block=False, preferred_shard=1) == (8, 4)   # pure-local to shard 1
    assert sm.claim_slots(2, 4, block=False, preferred_shard=1) == (12, 4)
    assert sm.claim_slots(3, 4, block=False, preferred_shard=1) == (0, 4)   # foreign: lowest left
    assert sm.claim_slots(4, 4, block=False, preferred_shard=None) == (4, 4)
    assert sm.claim_slots(5, 4, block=False) == (0, 0)                      # full, no eviction


def test_abandon_and_stale_reclaim_return_filling_slots(md):
    sm = _mgr(md)
    sm.stale_timeout = 0.0
    s, _ = sm.claim_slots(1, 4, block=False)
    assert sm.abandon_slots(s, 4) == 4 and md.get_empty_count() == 16
    s, _ = sm.claim_slots(2, 4, block=False)
    md.slot_last_updated[s:s + 4] -= 1.0
    sm.detect_and_clear_stale()
    assert md.get_filling_count() == 0 and md.slot_worker_ids[s] == -1
    # the late writer's complete is refused: ownership moved on
    assert sm.mark_complete(s, 4, policy_version=1, worker_id=2) is False


# ---------------------------------------------------------------------------
# Whole-horizon selection: FIFO tiles under free_after_use, coverage otherwise
# ---------------------------------------------------------------------------

def test_fifo_prefers_the_oldest_contiguous_tile(md):
    sm = _mgr(md)
    fill(sm, 0, version=1)
    fill(sm, 4, version=2)
    fill(sm, 8, version=3)
    idx = sm.select_batch(0, 16, run=4, block=4, strategy=None, rng=RNG)
    assert idx.tolist() == [0, 1, 2, 3]
    assert (md.slot_lease_count[idx] == 1).all()                 # leased for the read
    sm.consume_batch(idx)
    assert (md.slot_status[idx] == STATUS_EMPTY).all() and (md.slot_lease_count == 0).all()
    assert sm.select_batch(0, 16, 4, 4, None, RNG).tolist() == [4, 5, 6, 7]


def test_fifo_miniblock_fallback_gathers_the_oldest_blocks(md):
    sm = SlotManager(md, num_shards=1, timesteps=T)
    fill(sm, 0, version=1)                    # claim_seq 0
    fill(sm, 4, version=2)                    # claim_seq 1
    fill(sm, 8, version=3)                    # claim_seq 2
    for expect in ([0, 1], [2, 3], [4, 5]):   # half-batches drain oldest-first
        half = sm.select_batch(0, 16, run=2, block=2, strategy=None, rng=RNG)
        assert half.tolist() == expect
        sm.consume_batch(half)
    # a run of two blocks takes the two oldest complete 2-blocks, across positions
    idx = sm.select_batch(0, 16, run=4, block=2, strategy=None, rng=RNG)
    assert idx.tolist() == [6, 7, 8, 9]
    sm.consume_batch(idx)
    fill(sm, 0, version=4)                    # claim_seq 3, lowest empty position
    sm.table.acquire(np.array([0, 1]))        # a reader took half of it out of band
    sm.consume_batch(np.array([0, 1]))
    idx = sm.select_batch(0, 16, run=4, block=2, strategy=None, rng=RNG)
    assert idx.tolist() == [2, 3, 10, 11]     # oldest first (claim_seq 2), then the new fill's other half
    assert sm.select_batch(0, 16, run=8, block=2, strategy=None, rng=RNG) is None   # 2 blocks < 4


def test_retained_pool_default_is_coverage_not_fifo(md):
    """Under a retaining policy pure FIFO would re-read the oldest position
    forever; the default walks the pool least-trained-first."""
    sm = _mgr(md, "recycle_oldest", learner_read="copy_out")
    for start in (0, 4, 8, 12):
        fill(sm, start, version=start // 4)
    seen = []
    for _ in range(4):
        idx = sm.select_batch(0, 16, 4, 4, None, RNG)
        seen.append(int(idx[0]))
        sm.consume_batch(idx)
    assert seen == [0, 4, 8, 12]
    assert (md.slot_times_trained == 1).all() and (md.slot_status == STATUS_COMPLETE).all()


def test_slot_strategies_compose_batches_over_blocks(md):
    sm = _mgr(md, "recycle_oldest", learner_read="copy_out")
    fill(sm, 0, version=1)
    fill(sm, 4, version=9, priority=0.001)
    fill(sm, 8, version=10, priority=100.0)
    # version window: only blocks within 3 of v_now=10, freshest first
    idx = sm.select_batch(0, 16, 4, 4, VersionWindow(max_version_gap=3), RNG)
    assert idx.tolist() == [8, 9, 10, 11]
    sm.consume_batch(idx)
    assert sm.select_batch(0, 16, 12, 4, VersionWindow(max_version_gap=3), RNG) is None
    # prioritized: block priority wins ~always
    hits = 0
    for _ in range(30):
        idx = sm.select_batch(0, 16, 4, 4, Prioritized(alpha=1.0), RNG)
        hits += int(idx[0] == 8)
        sm.consume_batch(idx)
    assert hits >= 28
    # uniform without replacement: two distinct blocks per 8-slot batch
    idx = sm.select_batch(0, 16, 8, 4, UniformReplay(), RNG)
    assert len(set(idx.tolist())) == 8
    sm.consume_batch(idx)
    # mixed fresh: at least half untrained blocks when they exist
    md.slot_times_trained[:] = 0
    md.slot_times_trained[8:12] = 3
    idx = sm.select_batch(0, 16, 8, 4, MixedFreshReplay(fresh_fraction=0.5), RNG)
    assert {int(i) // 4 for i in idx} <= {0, 1, 2} and 0 in {int(i) // 4 for i in idx}
    sm.consume_batch(idx)
    # least-trained-first is explicit too
    idx = sm.select_batch(0, 16, 4, 4, LeastTrainedFirst(), RNG)
    assert int(idx[0]) in (0, 4)


def test_window_strategy_is_refused_for_a_whole_horizon_batch(md):
    sm = _mgr(md, "recycle_oldest", learner_read="copy_out")
    fill(sm, 0)
    with pytest.raises(ValueError, match="window"):
        sm.select_batch(0, 16, 4, 4, UniformWindows(), RNG)


# ---------------------------------------------------------------------------
# Window draws
# ---------------------------------------------------------------------------

def test_window_draw_leases_then_accounts_per_anchor_hit(md):
    sm = _mgr(md, "recycle_oldest", learner_read="copy_out")
    fill(sm, 0)
    fill(sm, 4)
    anchors = sm.draw_windows(0, 16, num_anchors=32, window=2, strategy=None, rng=RNG)
    assert len(anchors) == 32 and set(np.unique(anchors)) <= set(range(8))
    uniq, counts = np.unique(anchors, return_counts=True)
    assert (md.slot_lease_count[uniq] == 1).all()
    sm.account_window_draw(anchors, window=2)
    assert (md.slot_lease_count == 0).all()
    assert md.slot_transitions_drawn[uniq].tolist() == (counts * 2).tolist()
    assert md.slot_times_trained[uniq].tolist() == counts.tolist()
    assert md.get_trained_units() == 64
    assert sm.draw_windows(0, 16, 4, 2, PrioritizedWindows(alpha=1.0), RNG) is not None
    with pytest.raises(ValueError, match="whole slots"):
        sm.draw_windows(0, 16, 4, 2, UniformReplay(), RNG)


def test_prioritized_window_anchors_follow_priority(md):
    sm = _mgr(md, "recycle_oldest", learner_read="copy_out")
    fill(sm, 0, priority=100.0)
    fill(sm, 4, priority=0.001)
    anchors = sm.draw_windows(0, 16, 200, 2, PrioritizedWindows(alpha=1.0), RNG)
    assert (anchors < 4).sum() > 190
    sm.account_window_draw(anchors, 2)


# ---------------------------------------------------------------------------
# Retention at consume
# ---------------------------------------------------------------------------

def test_keep_k_uses_frees_at_k(md):
    sm = _mgr(md, "keep_k_uses", learner_read="copy_out")
    idx = fill(sm, 0)
    sm.select_batch(0, 16, 4, 4, None, RNG)
    sm.consume_batch(idx)
    assert (md.slot_status[idx] == STATUS_COMPLETE).all()
    sm.select_batch(0, 16, 4, 4, None, RNG)
    sm.consume_batch(idx)
    assert (md.slot_status[idx] == STATUS_EMPTY).all()
    assert sm.claim_slots(1, 4, block=False) == (0, 4)


def test_keep_until_stale_sweeps_unleased_stale_slots_at_consume(md):
    sm = _mgr(md, "keep_until_stale", learner_read="copy_out")
    stale = fill(sm, 0, version=1)
    fresh = fill(sm, 4, version=9)
    md.slot_lease_count[0] = 1                        # another reader holds slot 0
    idx = sm.select_batch(0, 16, 4, 4, VersionWindow(max_version_gap=3), RNG)
    assert idx.tolist() == fresh.tolist()
    sm.consume_batch(idx)
    assert md.slot_status[stale].tolist() == [STATUS_COMPLETE, STATUS_EMPTY, STATUS_EMPTY, STATUS_EMPTY]
    assert (md.slot_status[fresh] == STATUS_COMPLETE).all()
    assert md.get_discarded_untrained() == 3


def test_recycle_oldest_never_frees_at_consume(md):
    sm = _mgr(md, "recycle_oldest", learner_read="copy_out")
    idx = fill(sm, 0)
    sm.select_batch(0, 16, 4, 4, None, RNG)
    sm.consume_batch(idx)
    assert (md.slot_status[idx] == STATUS_COMPLETE).all() and (md.slot_times_trained[idx] == 1).all()


# ---------------------------------------------------------------------------
# Claim-side recycling: cursor under copy_out, natural under zero_copy
# ---------------------------------------------------------------------------

def test_copy_out_recycle_is_a_ring_that_overwrites_its_block_read_or_not(md):
    sm = _mgr(md, "recycle_oldest", learner_read="copy_out")
    assert [fill(sm, s, worker=s // 4, version=1)[0] for s in (0, 4, 8, 12)] == [0, 4, 8, 12]
    # wrapped: the cursor block is unread -> overwritten anyway, the loss is on the books
    assert sm.claim_slots(9, 4, block=False) == (0, 4)
    assert md.get_discarded_untrained() == 4
    sm.mark_complete(0, 4, policy_version=2, worker_id=9)
    idx = sm.select_batch(0, 16, 4, 4, None, RNG)         # reads block 1 (least trained, oldest)
    assert idx.tolist() == [4, 5, 6, 7]
    assert sm.claim_slots(9, 4, block=False) == (0, 0)    # the cursor block is leased: wait, never skip ahead
    sm.consume_batch(idx)
    assert sm.claim_slots(9, 4, block=False) == (4, 4)    # read -> no further loss
    assert md.get_discarded_untrained() == 4


def test_zero_copy_recycle_takes_the_oldest_read_unleased_block(md):
    sm = _mgr(md, "recycle_oldest", learner_read="zero_copy")
    for s in (0, 4, 8, 12):
        fill(sm, s, worker=s // 4)
    md.slot_times_trained[4:8] = 1                        # only position 1 read
    md.slot_times_trained[12:16] = 1
    assert sm.claim_slots(9, 4, block=False) == (4, 4)    # oldest read, unread 0 skipped
    md.slot_lease_count[12:16] = 1
    assert sm.claim_slots(9, 4, block=False) == (0, 0)    # leased -> wait
    md.slot_lease_count[12:16] = 0
    assert sm.claim_slots(9, 4, block=False) == (12, 4)
    assert md.get_discarded_untrained() == 0


def test_recycling_an_unread_slot_counts_as_discarded(md):
    sm = _mgr(md, "recycle_oldest", learner_read="zero_copy")
    for s in (0, 4, 8, 12):
        fill(sm, s, worker=s // 4)
    md.slot_times_trained[0:2] = 1                        # half the block read
    assert sm.claim_slots(9, 4, block=False) == (0, 4)
    assert md.get_discarded_untrained() == 2
    assert (md.slot_times_trained[0:4] == 0).all() and (md.slot_priority[0:4] == 1.0).all()


def test_keep_until_stale_recycles_as_an_escape_hatch(md):
    sm = _mgr(md, "keep_until_stale", learner_read="copy_out")
    for s in (0, 4, 8, 12):
        fill(sm, s, worker=s // 4, version=5)
    assert sm.claim_slots(9, 4, block=False) == (0, 0)    # nothing stale, nothing read
    md.slot_times_trained[8:12] = 1
    assert sm.claim_slots(9, 4, block=False) == (8, 4)


def test_keep_k_uses_recycles_only_read_blocks_under_pressure(md):
    sm = _mgr(md, "keep_k_uses", learner_read="copy_out")
    for s in (0, 4, 8, 12):
        fill(sm, s, worker=s // 4)
    assert sm.claim_slots(9, 4, block=False) == (0, 0)    # nothing read: never sacrificed
    md.slot_times_trained[4:8] = 1
    assert sm.claim_slots(9, 4, block=False) == (4, 4)    # the one read block, oldest among them


# ---------------------------------------------------------------------------
# Flow control
# ---------------------------------------------------------------------------

def test_replay_ratio_gates_both_sides(md):
    sm = _mgr(md, "recycle_oldest", learner_read="copy_out", flow_control="replay_ratio",
              round_slots=4)   # target 1, slack = 1 round × 4 slots × T
    fill(sm, 0)                                            # the seed round: admitted unconditionally
    fill(sm, 4)                                            # current debt 4T == slack: admitted
    assert sm.claim_slots(1, 4, block=False) == (0, 0)     # debt 8T > slack: the writer waits for training
    anchors = sm.draw_windows(0, 16, 8, 2, None, RNG)      # 16 <= 8T + slack
    assert anchors is not None
    sm.account_window_draw(anchors, 2)                     # trained 16 = one round at T=4
    assert sm.claim_slots(1, 4, block=False) == (8, 4)     # debt back to 4T: admitted


def test_min_fresh_fraction_gates_the_learner(md):
    sm = _mgr(md, "recycle_oldest", learner_read="copy_out", flow_control="min_fresh_fraction",
              fraction=0.5)
    fill(sm, 0, version=1)
    fill(sm, 4, version=1)
    fill(sm, 8, version=5)                                 # 1/3 fresh
    assert sm.select_batch(0, 16, 4, 4, None, RNG) is None
    fill(sm, 12, version=5)                                # 2/4 fresh
    assert sm.select_batch(0, 16, 4, 4, None, RNG) is not None


def test_release_slots_frees_only_outside_a_read(md):
    sm = _mgr(md)
    idx = fill(sm, 0)
    sm.select_batch(0, 16, 4, 4, None, RNG)               # leased by a reader
    with pytest.raises(RuntimeError, match="leased"):
        sm.release_slots(idx)
    sm.consume_batch(idx)                                 # the reader hands it back
    other = fill(sm, 0)
    sm.release_slots(other)                               # administrative free, no read
    assert (md.slot_status == STATUS_EMPTY).all() and md.get_trained_units() == 4 * T


def test_host_waits_for_a_claimable_unit_instead_of_raising(md):
    """The table's verdict "no claimable unit now" is a NotEnoughUnits raise;
    the host turns it into a wait in its poll loop and is admitted the moment a
    read releases — never surfaced to the writer as an error."""
    import threading

    sm = _mgr(md)
    for s in (0, 4, 8, 12):
        fill(sm, s, worker=s // 4)
    held = sm.select_batch(0, 16, 4, 4, None, RNG)             # block 0 leased by a reader
    result = {}

    def writer():
        result["claim"] = sm.claim_slots(9, 4, block=True, timeout=10.0)

    t = threading.Thread(target=writer)
    t.start()
    t.join(timeout=0.3)
    assert t.is_alive()                                        # full pool: the claim waits
    sm.consume_batch(held)                                     # the read ends and frees block 0
    t.join(timeout=10.0)
    assert not t.is_alive() and result["claim"] == (0, 4)


def test_read_plan_follows_the_declared_granularity():
    """One meaning each: learner_batch_slots (slots per rank per iteration) for
    whole-horizon algorithms, min_complete_slots for per-draw ones — required
    on their side, forbidden on the other."""
    from dex_scale.learners.dex_rl import plan_buffer_read

    assert plan_buffer_read("slot", 4096, None) == 4096
    with pytest.raises(ValueError, match="learner_batch_slots is required"):
        plan_buffer_read("slot", None, None)
    with pytest.raises(ValueError, match="min_complete_slots.*does not apply"):
        plan_buffer_read("slot", 4096, 100)
    assert plan_buffer_read("window", None, 100) is None
    with pytest.raises(ValueError, match="learner_batch_slots.*does not apply"):
        plan_buffer_read("window", 4096, 100)
    with pytest.raises(ValueError, match="min_complete_slots.*is required"):
        plan_buffer_read("window", None, None)
    with pytest.raises(ValueError, match="unknown consumer granularity"):
        plan_buffer_read("unknown", 4096, None)
