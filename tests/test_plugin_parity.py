"""Third-party buffer plugins run on the GPU backing unchanged.

The principle under test: a developer who writes a ReplaySampler, a Retention or a
FlowControl in dex_rl (here: in this test module, outside both repos' plugin
files) and names it by dotted path gets the same behaviour on dex_scale's
SharedSlotBuffer as on dex_rl's local SlotBuffer — identical metadata tables
after identical writes and reads, identical draws from the same seed — with
zero dex_scale code touched.
"""
import uuid

import numpy as np
import pytest
import torch
from dex_rl.buffers import SlotBuffer
from dex_rl.buffers.sampling import LeastTrainedFirst
from dex_rl.buffers.slot_table import ReplayRules
from dex_rl.core.flow_control import FlowControl
from dex_rl.core.replay_sampler import ReplaySampler, Requirements
from dex_rl.core.retention import READ_MODES, Retention
from dex_rl.core.types import TensorSpec

from dex_scale.replay_buffers import BufferConfig, SharedGPUStorage, SharedStorageConfig
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

pytestmark = [pytest.mark.replay_buffer, pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

T, N, ROUNDS, OBS, ACT = 8, 4, 4, 2, 1
HERE = __name__


# ---------------------------------------------------------------------------
# The user's plugins — defined here, not in dex_rl.buffers
# ---------------------------------------------------------------------------

class KeepTwoReads(Retention):
    """Free a slot after its second whole-horizon read; recycle the oldest read
    block when nothing is EMPTY."""

    retains = True
    has_victim_rule = True
    legal_reads = READ_MODES
    frees_at_consume = True
    frees_on_draw = False

    def frees(self, slots, table):
        return slots[table.times_trained[slots] >= 2]

    def victim(self, table, k, learner_read):
        return table.oldest_recyclable_block(k)


class CountingFlow(FlowControl):
    """Never gates; counts how often each side asked (a plugin may keep state)."""

    gates_learner = False
    writer_backpressure_is_contract = False
    bounds_replay_ratio = False

    def __init__(self) -> None:
        self.asked = 0

    def writer_may_claim(self, table, claim_transitions):
        self.asked += 1
        return True

    def learner_may_draw(self, table, draw_transitions, within):
        self.asked += 1
        return True


class NewestWindows(ReplaySampler):
    """Window anchors weighted towards the newest claim."""

    requirements = Requirements(granularity="window", needs_columns=frozenset({"claim_seq"}),
                                needs_retained_pool=True, rotates_pool=True)

    def select(self, view, count, rng):
        pool = view.drawable()
        w = (view.claim_seq[pool] + 1).astype(np.float64)
        return rng.choice(pool, size=count, replace=True, p=w / w.sum())


class LastLegalStart(NewestWindows):
    def window_starts(self, count, *, max_start, stride, device, generator=None):
        return torch.full((count,), max_start // stride * stride,
                          dtype=torch.int64, device=device)


BLOCK = {"retention": {"type": f"{HERE}.KeepTwoReads"},
         "flow_control": {"type": f"{HERE}.CountingFlow"}}


# ---------------------------------------------------------------------------
# Two backings, one script
# ---------------------------------------------------------------------------

def _specs():
    return [TensorSpec("obs", (OBS,)), TensorSpec("action", (ACT,)), TensorSpec("reward", ()),
            TensorSpec("done", (), dtype="bool")]


def _local() -> SlotBuffer:
    buf = SlotBuffer(T, N, capacity_slots=ROUNDS * N, replay_rules=ReplayRules.from_config(BLOCK))
    buf.create_from_specs(_specs())
    buf.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)   # a target-anchored PPO declares this
    return buf


def _gpu():
    cfg = SharedStorageConfig(
        buffer_name=f"parity_{uuid.uuid4().hex[:8]}", device="cuda:0", timesteps=T,
        max_num_slots=N * ROUNDS, input_shape=(OBS,), output_shape=(ACT,),
        use_separate_process=False,
        replay_buffer=BufferConfig(**BLOCK, learner_read="zero_copy", round_slots=N, seed=0))
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    backing = SharedSlotBuffer(gpu, specs=_specs(), obs_keys=["obs"], slots=N, block=N, info_specs={})
    backing.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)
    return gpu, backing


def _write_round_local(buf: SlotBuffer, version: int) -> None:
    h = buf.begin_rollout(policy_version=version)
    for t in range(T):
        buf.add_timestep(h, obs=torch.full((N, OBS), float(version * 100 + t)),
                         action=torch.zeros(N, ACT), reward=torch.full((N,), float(version)),
                         done=torch.zeros(N, dtype=torch.bool))
    buf.end_rollout(h)


def _write_round_gpu(gpu: SharedGPUStorage, version: int) -> None:
    start, count = gpu.slot_manager.claim_slots(worker_id=version, num_slots=N, block=False)
    assert count == N
    obs = gpu.tensor_store.get_core_tensor("observations")
    rew = gpu.tensor_store.get_core_tensor("rewards")
    for t in range(T):
        obs[t, start:start + N] = float(version * 100 + t)
        rew[t, start:start + N] = float(version)
    torch.cuda.synchronize()
    gpu.slot_manager.mark_complete(start, N, policy_version=version, worker_id=version)


def _table(backing) -> dict[str, np.ndarray]:
    view = backing.metadata()
    return {name: np.asarray(getattr(view, name)) for name in ("complete", *sorted(view.COLUMNS))}


def _assert_same_tables(local, gpu_backing) -> None:
    a, b = _table(local), _table(gpu_backing)
    for name in a:
        assert np.array_equal(a[name], b[name]), f"{name}: local {a[name].tolist()} vs gpu {b[name].tolist()}"


def test_user_plugins_behave_identically_on_both_backings():
    local = _local()
    gpu, backing = _gpu()
    try:
        for version in range(ROUNDS):
            _write_round_local(local, version)
            _write_round_gpu(gpu, version)
        _assert_same_tables(local, backing)

        # Same strategy over the same tables with the same seed: the same anchors.
        picks = [NewestWindows().select(b.metadata(), 32, np.random.default_rng(3))
                 for b in (local, backing)]
        assert picks[0].tolist() == picks[1].tolist()

        # Whole-horizon reads under the user's retention, on identical tables:
        # the coverage order picks the same round on both backings.
        for _ in range(ROUNDS):
            with local.acquire() as batch_local, backing.acquire() as batch_gpu:
                assert torch.equal(batch_local.data["reward"].cpu(), batch_gpu.data["reward"].cpu())
        _assert_same_tables(local, backing)
        assert (local.table.times_trained == 1).all()

        # A per-draw read on each backing accounts the same way (each backing
        # draws from its own seeded stream, so compare the accounting).
        for b in (local, backing):
            rows, cols = b.draw_anchors(NewestWindows(), 16, span=2)
            b.gather(rows, cols, ["reward"])
        backing.end_draw()
        assert local.table.counters.trained == gpu.slot_manager.table.counters.trained
        assert local.table.transitions_drawn.sum() == gpu.slot_manager.table.transitions_drawn.sum()

        # The second read of every round frees it, through the same plugin call.
        for _ in range(ROUNDS):
            with local.acquire(), backing.acquire():
                pass
        assert (local.table.status == 0).all() and (gpu.slot_manager.table.status == 0).all()
        assert local.replay_rules.flow.asked > 0 and gpu.slot_manager.replay_rules.flow.asked > 0
    finally:
        backing.close()
        gpu.close()
        gpu.unlink()


@pytest.mark.parametrize("mode,expected", [("default", 2), ("trailing", 3)])
def test_custom_window_starts_are_used_on_gpu(mode, expected):
    cfg = SharedStorageConfig(
        buffer_name=f"row_sampler_{uuid.uuid4().hex[:8]}", device="cuda:0",
        timesteps=4, max_num_slots=8, input_shape=(1,), output_shape=(1,),
        trailing_steps={"observations": 1} if mode == "trailing" else {},
        use_separate_process=False,
        replay_buffer=BufferConfig(retention="RecycleOldest", window_mode=mode, round_slots=2))
    storage = SharedGPUStorage(cfg, verbose=False)
    reader = SharedSlotBuffer(storage, slots=2)
    try:
        start, count = storage.claim_slots(1, 2, block=False)
        obs = storage.tensor_store.get_core_tensor("observations")
        obs[:, start:start + count, 0] = torch.arange(obs.shape[0], device=obs.device)[:, None]
        assert storage.mark_complete(start, count)
        rows, cols = reader.draw_anchors(LastLegalStart(), 128, span=2)
        assert rows.device == obs.device
        assert torch.equal(rows, torch.full_like(rows, expected))
        assert torch.equal(reader.gather(rows, cols, ["obs"])["obs"],
                           torch.full((128, 1), float(expected), device=obs.device))
    finally:
        reader.end_draw()
        reader.close()
        storage.close()
        storage.unlink()
