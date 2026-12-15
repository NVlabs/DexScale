"""The P2P/direct routing decisions, asserted per writer/shard topology.

``SharedGPUStorage._compute_preferred_shard`` names the shard whose owner shares the
writer's device (None when disjoint); ``SlotManager._locality_order`` ranks grid
positions pure-local, straddling into that shard, then foreign; ``_route_via_p2p``
copies directly when every touched shard sits on the writer's device and otherwise
spawns one P2P child per touched shard, a mixed local/foreign range keeping the whole
write on P2P. The GPU topologies build real owners (one process per shard) and real
IPC writers and assert those decisions before checking that the payload landed in the
right shard at the right local rows.
"""
import multiprocessing as mp
import time
import traceback
import uuid

import numpy as np
import pytest
import torch

from dex_scale.replay_buffers import BufferConfig, SharedGPUStorage, SharedStorageConfig
from dex_scale.replay_buffers.shared_metadata import STATUS_COMPLETE, STATUS_EMPTY, SharedMetadata
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.tensor_store import StorageTensorSpec

pytestmark = [pytest.mark.replay_buffer]

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

_T, _OBS, _ACT = 2, 3, 2
_EXTRAS = [StorageTensorSpec("value", ()), StorageTensorSpec("terminal_value", (), per_timestep=False)]
_DIRECT_PATH_LINE = "using the direct copy path"

two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two CUDA devices required")

# Both tiers of the claim_locality knob: ``prefer`` falls through to a free remote shard,
# ``require`` (the default) waits for the writer's own shard when the claim fits it.
_CLAIM_LOCALITY = ["prefer", "require"]


def _claim_locality_config(mode: str) -> BufferConfig:
    return BufferConfig(claim_locality=mode)


# ---------------------------------------------------------------------------
# SlotManager tiers over CPU shared memory
# ---------------------------------------------------------------------------

def _slot_manager(num_shards: int, slots_per_shard: int, replay_buffer: BufferConfig | None = None):
    metadata = SharedMetadata(f"loc_{uuid.uuid4().hex[:8]}", max_num_slots=num_shards * slots_per_shard, create=True)
    return metadata, SlotManager(metadata=metadata, num_shards=num_shards, slots_per_shard=slots_per_shard,
                                 replay_buffer=replay_buffer)


def test_locality_order_ranks_local_then_straddling_then_foreign() -> None:
    """Three shards of four slots tiled by claims of three: position 1 straddles shards
    0-1 and position 2 straddles 1-2, so shard 2's preference sees all three tiers,
    shard 1 has no pure-local position at all, and claims walk the tiers in order."""
    # The three-tier order is the prefer mode's; require restricts a fitting claim to tier 0.
    metadata, sm = _slot_manager(num_shards=3, slots_per_shard=4,
                                 replay_buffer=BufferConfig(claim_locality="prefer"))
    try:
        assert sm._locality_order(3, 0).tolist() == [0, 1, 2, 3]
        assert sm._locality_order(3, 1).tolist() == [1, 2, 0, 3]
        assert sm._locality_order(3, 2).tolist() == [3, 2, 0, 1]
        assert sm._locality_order(3, None).tolist() == [0, 1, 2, 3], "no preference is the foreign tier only"
        starts = [sm.claim_slots(worker_id=1, num_slots=3, block=False, preferred_shard=2)[0] for _ in range(4)]
        assert starts == [9, 6, 0, 3], "pure-local, then straddling into shard 2, then foreign"
        assert sm.claim_slots(worker_id=1, num_slots=3, block=False, preferred_shard=2) == (0, 0)
    finally:
        metadata.close()
        metadata.unlink()


@pytest.mark.parametrize("claim_locality", _CLAIM_LOCALITY)
def test_full_preferred_shard_falls_through_per_claim_locality(claim_locality: str) -> None:
    metadata, sm = _slot_manager(num_shards=2, slots_per_shard=4, replay_buffer=_claim_locality_config(claim_locality))
    try:
        assert [sm.claim_slots(worker_id=1, num_slots=2, block=False, preferred_shard=0)[0] for _ in range(2)] == [0, 2]
        start, count = sm.claim_slots(worker_id=1, num_slots=2, block=False, preferred_shard=0)
        if claim_locality == "prefer":
            assert (start, count) == (4, 2), "no straddling position exists, so the foreign tier is next"
        else:
            assert (start, count) == (0, 0), "require never leaves the pure-local tier"
    finally:
        metadata.close()
        metadata.unlink()


# ---------------------------------------------------------------------------
# Real owners and IPC writers on two devices
# ---------------------------------------------------------------------------

def _config(base_name: str, device: str, num_shards: int, shard_index: int, total_slots: int,
            replay_buffer: BufferConfig | None = None) -> SharedStorageConfig:
    return SharedStorageConfig(
        buffer_name=base_name, device=device, timesteps=_T, max_num_slots=total_slots,
        input_shape=(_OBS,), output_shape=(_ACT,), extra_tensors=list(_EXTRAS),
        use_separate_process=True, num_shards=num_shards, shard_index=shard_index,
        replay_buffer=replay_buffer)


def _owner_proc(base_name, device, shard_index, num_shards, total_slots, ready_q, report_evt, result_q, done_evt):
    try:
        storage = SharedGPUStorage(_config(base_name, device, num_shards, shard_index, total_slots),
                                   role="owner", verbose=False)
        ready_q.put(shard_index)
        if not report_evt.wait(timeout=180):
            raise TimeoutError("owner never asked to report")
        torch.cuda.synchronize(storage.device)
        lo = shard_index * storage.slots_per_shard
        store = storage.tensor_store
        report = {"status": storage.metadata.slot_status[lo:lo + storage.slots_per_shard].copy()}
        for name in ("observations", "rewards", "dones", "last_obs", "last_dones"):
            report[name] = store.get_core_tensor(name).cpu().numpy()
        for name in ("value", "terminal_value"):
            report[name] = store.get_extra_tensor(name).cpu().numpy()
        result_q.put((shard_index, report))
        done_evt.wait(timeout=180)
        storage.close()
        storage.unlink()
    except Exception as exc:  # pragma: no cover - surfaced by the test
        result_q.put(("error", f"{exc}\n{traceback.format_exc()}"))


class _Owners:
    """One owner process per shard device; ``reports()`` collects each shard's tensors."""

    def __init__(self, base_name: str, devices: list[str], total_slots: int):
        ctx = mp.get_context("spawn")
        self.ready_q, self.result_q = ctx.Queue(), ctx.Queue()
        self.report_evt, self.done_evt = ctx.Event(), ctx.Event()
        self.procs = [ctx.Process(target=_owner_proc, args=(base_name, dev, i, len(devices), total_slots,
                                                            self.ready_q, self.report_evt, self.result_q,
                                                            self.done_evt))
                      for i, dev in enumerate(devices)]

    def __enter__(self) -> "_Owners":
        for p in self.procs:
            p.start()
        assert sorted(self.ready_q.get(timeout=120) for _ in self.procs) == list(range(len(self.procs)))
        time.sleep(0.3)  # let the discovery files land
        return self

    def reports(self) -> dict[int, dict[str, np.ndarray]]:
        self.report_evt.set()
        seen = {}
        while len(seen) < len(self.procs):
            shard, payload = self.result_q.get(timeout=120)
            assert shard != "error", payload
            seen[shard] = payload
        return seen

    def __exit__(self, *exc) -> None:
        self.done_evt.set()
        for p in self.procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()


def _writer(base_name: str, device: str, num_shards: int, total_slots: int,
            replay_buffer: BufferConfig | None = None) -> SharedGPUStorage:
    return SharedGPUStorage(_config(base_name, device, num_shards, 0, total_slots, replay_buffer),
                            role="writer", verbose=False)


def _base_name(tag: str) -> str:
    return f"p2p_route_{tag}_{uuid.uuid4().hex[:8]}"


# Sentinels encode the GLOBAL slot so a value landing in the wrong shard or row is visible.
def _obs(t: int, slots: torch.Tensor) -> torch.Tensor:
    return 1000.0 * (t + 1) + 10.0 * slots[:, None] + torch.arange(_OBS, device=slots.device)[None, :]


def _write_horizon(writer: SharedGPUStorage, start: int, count: int) -> None:
    """Per-step (write_timestep) and per-slot (set_batch_tensor) writes, then publication."""
    slots = torch.arange(start, start + count, device=writer.device, dtype=torch.float32)
    for t in range(_T):
        obs = _obs(t, slots)
        writer.add_pre_step(start, count, t, dones=(slots.long() + t) % 2 == 0, observations=obs)
        writer.add_post_step(start, count, t, actions=-obs[:, :_ACT], rewards=100.0 * t + slots,
                             value=-(100.0 * t + slots))
    writer.set_batch_tensor("terminal_value", start, count, 500.0 + slots)
    writer.set_last_obs(start, count, 7000.0 + 10.0 * slots[:, None] + torch.arange(_OBS, device=slots.device))
    writer.set_last_dones(start, count, slots.long() % 2 == 1)
    assert writer.mark_complete(start, count, policy_version=1)


def _expected_shard(shard: int, slots_per_shard: int, written: list[int]) -> dict[str, np.ndarray]:
    """What the owner of ``shard`` must hold after ``written`` global slots were published."""
    n = slots_per_shard
    exp = {"status": np.full(n, STATUS_EMPTY, dtype=np.int64),
           "observations": np.zeros((_T, n, _OBS), np.float32), "rewards": np.zeros((_T, n), np.float32),
           "dones": np.zeros((_T, n), bool), "value": np.zeros((_T, n), np.float32),
           "terminal_value": np.zeros(n, np.float32), "last_obs": np.zeros((n, _OBS), np.float32),
           "last_dones": np.zeros(n, bool)}
    for g in written:
        if g // n != shard:
            continue
        r = g - shard * n
        exp["status"][r] = STATUS_COMPLETE
        for t in range(_T):
            exp["observations"][t, r] = 1000.0 * (t + 1) + 10.0 * g + np.arange(_OBS)
            exp["rewards"][t, r] = 100.0 * t + g
            exp["value"][t, r] = -(100.0 * t + g)
            exp["dones"][t, r] = (g + t) % 2 == 0
        exp["terminal_value"][r] = 500.0 + g
        exp["last_obs"][r] = 7000.0 + 10.0 * g + np.arange(_OBS)
        exp["last_dones"][r] = g % 2 == 1
    return exp


def _assert_landed(reports: dict[int, dict[str, np.ndarray]], slots_per_shard: int, written: list[int]) -> None:
    for shard, report in reports.items():
        for name, expected in _expected_shard(shard, slots_per_shard, written).items():
            assert np.array_equal(report[name].astype(expected.dtype), expected), (
                f"shard {shard} {name}:\n{report[name]}\n!= expected\n{expected}")


@pytest.mark.gpu
@two_gpus
def test_colocated_writer_claims_its_shard_and_copies_directly(capsys) -> None:
    """Topology (a): shards on cuda:0/cuda:1, writer on cuda:1, claims of half a shard."""
    total, sps, envs = 8, 4, 2
    base = _base_name("colocated")
    with _Owners(base, ["cuda:0", "cuda:1"], total) as owners:
        writer = _writer(base, "cuda:1", 2, total)
        try:
            assert writer._compute_preferred_shard() == 1
            start, count = writer.claim_slots(worker_id=11, num_slots=envs)
            assert count == envs and start // sps == 1, f"claim [{start}:{start + count}) left shard 1"
            assert start == writer.slot_manager._locality_order(envs, 1)[0] * envs, "first pure-local position"
            assert writer._route_via_p2p(start, count) is False
            _write_horizon(writer, start, count)
            assert writer.p2p_processes == {}, "a direct writer spawns no P2P child"
            decisions = [line for line in capsys.readouterr().out.splitlines() if _DIRECT_PATH_LINE in line]
            assert len(decisions) == 1, "the direct decision is logged once"
            assert "[writer=11 src=cuda:1 -> shard 1 (cuda:1)]" in decisions[0], decisions
            _assert_landed(owners.reports(), sps, list(range(start, start + count)))
        finally:
            writer.close()


@pytest.mark.gpu
@two_gpus
def test_disjoint_writer_takes_the_foreign_tier_through_one_p2p_child_per_shard(capsys) -> None:
    """Topology (b): both shards on cuda:1, writer on cuda:0, one claim per shard."""
    total, sps = 8, 4
    base = _base_name("disjoint")
    with _Owners(base, ["cuda:1", "cuda:1"], total) as owners:
        writer = _writer(base, "cuda:0", 2, total)
        try:
            assert writer._compute_preferred_shard() is None
            assert writer.slot_manager._locality_order(sps, None).tolist() == [0, 1], "foreign tier, ascending"
            for expected_shard in (0, 1):
                start, count = writer.claim_slots(worker_id=12, num_slots=sps)
                assert (start, count) == (expected_shard * sps, sps)
                assert writer._route_via_p2p(start, count) is True
                _write_horizon(writer, start, count)
                assert sorted(writer.p2p_processes) == list(range(expected_shard + 1)), "one child per touched shard"
            for shard, p2p in writer.p2p_processes.items():
                assert p2p.buffer_device == torch.device("cuda:1")
                assert p2p.buffer_name == f"{base}_shard{shard}"
                assert p2p.identity == f"writer=12 src=cuda:0 -> shard {shard} (cuda:1)"
                assert p2p.process is not None and p2p.process.is_alive()
            assert _DIRECT_PATH_LINE not in capsys.readouterr().out
            _assert_landed(owners.reports(), sps, list(range(total)))
        finally:
            writer.close()


@pytest.mark.gpu
@two_gpus
def test_claim_spanning_two_shards_keeps_the_whole_write_on_p2p() -> None:
    """Topology (c): shards on cuda:0/cuda:1, writer on cuda:0, one claim covering both shards."""
    total, sps = 8, 4
    base = _base_name("spanning")
    with _Owners(base, ["cuda:0", "cuda:1"], total) as owners:
        writer = _writer(base, "cuda:0", 2, total)
        try:
            assert writer._compute_preferred_shard() == 0
            assert writer.slot_manager._locality_order(total, 0).tolist() == [0]
            start, count = writer.claim_slots(worker_id=13, num_slots=total)
            assert (start, count) == (0, total)
            assert (start // sps, (start + count - 1) // sps) == (0, 1), "the claim straddles both shards"
            assert writer._route_via_p2p(start, count) is True, "a mixed local/foreign range stays on P2P"
            assert writer._route_via_p2p(sps, sps) is True, "its foreign half is P2P"
            assert writer._route_via_p2p(0, sps) is False, "its local half alone would be direct"
            _write_horizon(writer, start, count)
            assert sorted(writer.p2p_processes) == [0, 1], "one child per touched shard, the local one included"
            assert writer.p2p_processes[0].buffer_device == torch.device("cuda:0")
            assert writer.p2p_processes[1].buffer_device == torch.device("cuda:1")
            assert writer.p2p_processes[0].identity == "writer=13 src=cuda:0 -> shard 0 (cuda:0)"
            assert writer.p2p_processes[1].identity == "writer=13 src=cuda:0 -> shard 1 (cuda:1)"
            _assert_landed(owners.reports(), sps, list(range(total)))
        finally:
            writer.close()


@pytest.mark.gpu
@two_gpus
@pytest.mark.timeout(600)          # ~125 s of real slot traffic per case: above the suite-wide 120 s
@pytest.mark.parametrize("claim_locality", _CLAIM_LOCALITY)
def test_two_colocated_writers_claim_their_own_shards_then_fall_through(claim_locality: str) -> None:
    """Topology (d): shards on cuda:0/cuda:1 with a writer on each, claims of half a shard."""
    total, sps, envs = 8, 4, 2
    replay_buffer = _claim_locality_config(claim_locality)
    base = _base_name(claim_locality)
    with _Owners(base, ["cuda:0", "cuda:1"], total):
        writers = {0: _writer(base, "cuda:0", 2, total, replay_buffer),
                   1: _writer(base, "cuda:1", 2, total, replay_buffer)}
        try:
            for shard, writer in writers.items():
                assert writer._compute_preferred_shard() == shard
            for _ in range(3):  # lockstep: each round's claims stay on the claimant's shard, no P2P
                claims = {shard: writer.claim_slots(worker_id=shard + 1, num_slots=envs)
                          for shard, writer in writers.items()}
                for shard, (start, count) in claims.items():
                    assert count == envs and start // sps == shard, f"writer {shard} claimed [{start}:{start + count})"
                    assert writers[shard]._route_via_p2p(start, count) is False
                for shard, (start, count) in claims.items():
                    assert writers[shard].mark_complete(start, count, policy_version=1)
                    writers[shard].release_slots(start, count)
            # Writer 0 fills shard 0 and writer 1 takes half of shard 1; writer 0's next claim
            # has no pure-local (or straddling) position left.
            held = [writers[0].claim_slots(worker_id=1, num_slots=envs) for _ in range(2)]
            assert [start for start, _ in held] == [0, 2]
            assert writers[1].claim_slots(worker_id=2, num_slots=envs) == (4, envs)
            start, count = writers[0].claim_slots(worker_id=1, num_slots=envs, block=False)
            if claim_locality == "prefer":
                assert (start, count) == (6, envs), "the foreign tier's first EMPTY position"
                assert writers[0]._route_via_p2p(start, count) is True, "a fall-through claim is a P2P write"
                assert writers[0]._compute_preferred_shard() == 0, "the preference itself does not move"
            else:
                assert (start, count) == (0, 0), "require waits for shard 0 instead of leaving it"
            assert not writers[0].p2p_processes, "deciding the route spawns nothing until a write"
        finally:
            for writer in writers.values():
                writer.close()
