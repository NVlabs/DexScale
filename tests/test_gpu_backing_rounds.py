"""A retained round on SharedSlotBuffer hands back its own boundary fields and
its as-of-acquisition ``_times_trained`` on every read, not only the first.

Under ``KeepKUses(k=2) × LeastTrainedFirst`` the reads go round 0, round 1,
round 0 again: each batch must carry that round's ``terminal_obs`` /
``terminal_done`` (the GPU buffer stores them per slot, so a second read must
find them), the first read of a round is all-fresh and the re-read all-replayed
under :func:`dex_rl.core.buffer.fresh_rows`, and the k-th read frees the round.
"""
import uuid

import pytest
import torch
from dex_rl.buffers.sampling import LeastTrainedFirst, OldestFirst
from dex_rl.buffers.slot_table import Status
from dex_rl.core.buffer import fresh_rows
from dex_rl.core.types import TensorSpec

from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from dex_scale.replay_buffers import SharedStorageConfig, SharedGPUStorage, BufferConfig
from dex_scale.replay_buffers.tensor_store import StorageTensorSpec as HostSpec

pytestmark = [pytest.mark.replay_buffer, pytest.mark.gpu,
              pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]

T, N, ROUNDS, OBS, ACT = 8, 4, 4, 2, 1
POLICY = {"retention": {"type": "KeepKUses", "k": 2}, "flow_control": None}


def _write_round(gpu: SharedGPUStorage, version: int) -> int:
    start, count = gpu.slot_manager.claim_slots(worker_id=version, num_slots=N, block=False)
    assert count == N
    gpu.tensor_store.get_core_tensor("rewards")[:, start:start + N] = float(version)
    gpu.tensor_store.get_core_tensor("last_obs")[start:start + N] = 1000.0 + version
    gpu.tensor_store.get_core_tensor("last_dones")[start:start + N] = version % 2 == 0
    torch.cuda.synchronize()
    gpu.slot_manager.mark_complete(start, N, policy_version=version, worker_id=version)
    return start


def test_retained_round_carries_its_boundary_fields_on_every_read():
    cfg = SharedStorageConfig(
        buffer_name=f"rounds_{uuid.uuid4().hex[:8]}", device="cuda:0", timesteps=T,
        max_num_slots=N * ROUNDS, input_shape=(OBS,), output_shape=(ACT,), use_separate_process=False,
        replay_buffer=BufferConfig(**POLICY, learner_read="zero_copy", round_slots=N, seed=0))
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    backing = SharedSlotBuffer(gpu, specs=[TensorSpec("obs", (OBS,)), TensorSpec("action", (ACT,)),
                               TensorSpec("reward", ()), TensorSpec("done", (), dtype="bool")], obs_keys=["obs"], slots=N, block=N, info_specs={})
    backing.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)
    try:
        starts = [_write_round(gpu, v) for v in (0, 1)]
        for expected_round, expected_times in ((0, 0), (1, 0), (0, 1)):
            with backing.acquire() as batch:
                data = batch.data
                assert (data["reward"] == expected_round).all()
                assert torch.equal(data["terminal_obs"], torch.full((N, OBS), 1000.0 + expected_round, device=gpu.device))
                assert data["terminal_done"].tolist() == [expected_round % 2 == 0] * N
                assert (data["_times_trained"] == expected_times).all()
                fresh = fresh_rows(data)
                assert fresh.shape == (T, N) and fresh.all() == (expected_times == 0)
        table = gpu.slot_manager.table
        assert (table.status[starts[0]:starts[0] + N] == Status.EMPTY).all(), "the k-th read frees round 0"
        assert (table.status[starts[1]:starts[1] + N] == Status.COMPLETE).all(), "round 1 waits for its second read"
    finally:
        backing.close()
        gpu.close()
        gpu.unlink()


# ---------------------------------------------------------------------------
# Every field of an acquired batch names the same round, over a multi-round pool
# ---------------------------------------------------------------------------

R_T, R_N, R_ROUNDS = 16, 64, 3


def _write_sentinel_round(gpu: SharedGPUStorage, round_id: int) -> int:
    """obs / value / reward carry round_id*1000 + slot per step; the boundary
    fields carry the same with .5 / .25 so a field from another round or a
    shifted slot is unmistakable."""
    start, count = gpu.slot_manager.claim_slots(worker_id=1, num_slots=R_N, block=False)
    assert count == R_N
    tm = gpu.tensor_store
    slots = torch.arange(start, start + R_N, device=gpu.device, dtype=torch.float32)
    key = round_id * 1000 + slots
    tm.get_core_tensor("observations")[:, start:start + R_N, 0] = key
    tm.get_core_tensor("rewards")[:, start:start + R_N] = float(round_id)
    tm.get_extra_tensor("value")[:, start:start + R_N] = key
    tm.get_core_tensor("last_obs")[start:start + R_N, 0] = key + 0.5
    tm.get_core_tensor("last_dones")[start:start + R_N] = True
    tm.get_extra_tensor("terminal_value")[start:start + R_N] = key + 0.25
    torch.cuda.synchronize()
    assert gpu.slot_manager.mark_complete(start, R_N, policy_version=round_id, worker_id=1)
    return start


def _assert_batch_is_round(batch, round_id: int, start: int, device) -> None:
    slots = torch.arange(start, start + R_N, device=device, dtype=torch.float32)
    key = round_id * 1000 + slots
    d = batch.data
    assert list(batch.slots) == list(range(start, start + R_N)), "the lease names other slots"
    assert torch.equal(d["obs"][:, :, 0], key.expand(R_T, -1)), "obs from another round/slot"
    assert torch.equal(d["value"], key.expand(R_T, -1)), "per-step extra from another round/slot"
    assert (d["reward"] == round_id).all()
    assert torch.equal(d["terminal_obs"][:, 0], key + 0.5), "boundary obs from another round/slot"
    assert torch.equal(d["terminal_value"], key + 0.25), "terminal_value from another round/slot"
    assert d["terminal_done"].shape == (R_N,) and d["terminal_done"].all()
    assert (d["_version"] == round_id).all() and (d["_times_trained"] == 0).all()
    assert d["T"] == R_T and d["N"] == R_N


@pytest.mark.parametrize("learner_read", ["zero_copy", "copy_out"])
def test_every_field_of_an_acquired_batch_names_the_same_round(learner_read):
    """OldestFirst × FreeAfterUse over a 3-round pool with two rounds complete:
    data, per-step extras, boundary fields, metadata columns and the lease all
    refer to the selected round's slots; consume frees exactly those slots and
    the next acquire moves to the next round — including a round written into
    slots the first read freed (the recycled-slot case)."""
    cfg = SharedStorageConfig(
        buffer_name=f"same_round_{uuid.uuid4().hex[:8]}", device="cuda:0", timesteps=R_T,
        max_num_slots=R_N * R_ROUNDS, input_shape=(OBS,), output_shape=(ACT,), use_separate_process=False,
        extra_tensors=[HostSpec("value", (), per_timestep=True), HostSpec("terminal_value", (), per_timestep=False)],
        replay_buffer=BufferConfig(retention=None, flow_control=None, learner_read=learner_read,
                                         round_slots=R_N, seed=0))
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    backing = SharedSlotBuffer(gpu, specs=[TensorSpec("obs", (OBS,)), TensorSpec("action", (ACT,)), TensorSpec("reward", ()),
                               TensorSpec("done", (), dtype="bool"), TensorSpec("value", ()),
                               TensorSpec("terminal_value", (), per_timestep=False)], obs_keys=["obs"], slots=R_N, block=R_N, info_specs={})
    backing.check_composition(OldestFirst(), "slot", staleness_tolerant=True)
    table = gpu.slot_manager.table
    try:
        starts = {0: _write_sentinel_round(gpu, 0), 1: _write_sentinel_round(gpu, 1)}
        with backing.acquire() as batch:
            _assert_batch_is_round(batch, 0, starts[0], gpu.device)
        assert (table.status[starts[0]:starts[0] + R_N] == Status.EMPTY).all(), "consume freed other slots"
        assert (table.status[starts[1]:starts[1] + R_N] == Status.COMPLETE).all()
        starts[2] = _write_sentinel_round(gpu, 2)             # a third round, possibly into the freed slots
        with backing.acquire() as batch:
            _assert_batch_is_round(batch, 1, starts[1], gpu.device)
        with backing.acquire() as batch:
            _assert_batch_is_round(batch, 2, starts[2], gpu.device)
        assert (table.status == Status.EMPTY).all()
    finally:
        backing.close()
        gpu.close()
        gpu.unlink()


def test_least_trained_first_rotates_across_nine_resident_rounds():
    """LeastTrainedFirst × RecycleOldest with nine rounds resident and no
    writer: the coverage order must visit every round before re-reading one,
    so after any number of acquires the times_trained histogram over rounds
    is flat to within one — no claim_seq tie-break refixating on a round."""
    rounds = 9
    cfg = SharedStorageConfig(
        buffer_name=f"rotate_{uuid.uuid4().hex[:8]}", device="cuda:0", timesteps=T,
        max_num_slots=N * rounds, input_shape=(OBS,), output_shape=(ACT,), use_separate_process=False,
        replay_buffer=BufferConfig(retention={"type": "RecycleOldest"}, flow_control=None,
                                         learner_read="zero_copy", round_slots=N, seed=0))
    gpu = SharedGPUStorage(cfg, role="owner", verbose=False)
    backing = SharedSlotBuffer(gpu, specs=[TensorSpec("obs", (OBS,)), TensorSpec("action", (ACT,)),
                               TensorSpec("reward", ()), TensorSpec("done", (), dtype="bool")], obs_keys=["obs"], slots=N, block=N, info_specs={})
    backing.check_composition(LeastTrainedFirst(), "slot", staleness_tolerant=True)
    table = gpu.slot_manager.table
    try:
        starts = [_write_round(gpu, v) for v in range(rounds)]
        # Uneven start: rounds 0-2 already read once, as after a partial cycle.
        for s in starts[:3]:
            with backing.acquire() as batch:
                assert (batch.data["reward"] == starts.index(s)).all()
        for k in range(4 * rounds):
            with backing.acquire():
                pass
            per_round = [int(table.times_trained[s]) for s in starts]
            assert max(per_round) - min(per_round) <= 1, (k, per_round)
        assert sorted(per_round) == [4] * 6 + [5] * 3, per_round
    finally:
        backing.close()
        gpu.close()
        gpu.unlink()
