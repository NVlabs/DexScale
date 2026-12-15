"""Fresh observation statistics follow publication, independently of replay draws.

CPU tests use the real shared metadata, allocator, reader and tensor gather.
Only pinned transfer/CUDA event boundaries are mocked; no simulator, CUDA
allocation or CUDA IPC is started.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import torch
from dex_rl.algos.off_policy.algo import OffPolicy

from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.shared_metadata import SharedMetadata
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from dex_scale.replay_buffers.slot_manager import SlotManager
from dex_scale.replay_buffers.tensor_store import TensorStore

pytestmark = pytest.mark.replay_buffer


class _Probe:
    def __init__(self, reader: SharedSlotBuffer) -> None:
        self.buffer = reader
        self._normalizer_cursor = 0
        self._next_keys = ["obs"]
        self.actor_values: list[float] = []
        self.critic_values: list[float] = []
        self.policy = SimpleNamespace(obs_keys=["obs"], obs_normalizer=SimpleNamespace(update=self._actor_update))
        self.q_critic = SimpleNamespace(obs_keys=["obs"], obs_normalizer=object(), update_obs_stats=self._critic_update)
        # No exploration module: the algorithm then reads with the two-argument contract.
        self.exploration = None

    def _actor_update(self, fields: dict[str, torch.Tensor]) -> None:
        self.actor_values.extend(fields["obs"].flatten().tolist())

    def _critic_update(self, fields: dict[str, torch.Tensor]) -> None:
        self.critic_values.extend(fields["obs"].flatten().tolist())

    def advance(self) -> None:
        OffPolicy._advance_normalizer_stats(self)


@dataclass
class _Replay:
    host: SlotManager
    readers: list[SharedSlotBuffer]
    probes: list[_Probe]
    horizon: int

    @property
    def reader(self) -> SharedSlotBuffer:
        return self.readers[0]

    @property
    def probe(self) -> _Probe:
        return self.probes[0]


@pytest.fixture
def make_replay(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., _Replay]]:
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: None)
    metadata_blocks: list[SharedMetadata] = []

    def make(
        *,
        mode: str = "default",
        shards: int = 1,
        horizon: int = 1,
        round_slots: int = 1,
        base_block: int = 1,
        track_publications: bool = True,
        slots_per_shard: int = 32,
    ) -> _Replay:
        name = f"normalizer_publication_{uuid4().hex}"
        metadata = SharedMetadata(
            name,
            max_num_slots=slots_per_shard * shards,
            create=True,
            window_mode=mode,
            logical_block_slots=base_block if mode == "logical" else None,
            track_publications=track_publications,
        )
        metadata_blocks.append(metadata)
        config = BufferConfig(
            window_mode=mode,
            retention="RecycleOldest",
            learner_read="copy_out",
            round_slots=round_slots,
            min_complete_slots=1,
        )
        host = SlotManager(metadata, replay_buffer=config, timesteps=horizon, num_shards=shards)
        readers = []
        for shard in range(shards):
            tails = {"observations": 3} if mode == "trailing" else {}
            tensors = TensorStore(
                name, timesteps=horizon, num_slots=slots_per_shard, device="cpu", trailing_steps=tails
            )
            tensors.create_core_tensors((1,), (1,))
            # Poison context so normalizer tests also detect accidental tail reads.
            tensors.get_core_tensor("observations").fill_(-999)
            storage = SimpleNamespace(
                role="owner",
                is_dict_obs=False,
                shard_index=shard,
                slots_per_shard=slots_per_shard,
                device=torch.device("cpu"),
                slot_manager=host,
                metadata=metadata,
                tensor_store=tensors,
                config=SimpleNamespace(timesteps=horizon, replay_buffer=config, extra_tensors=[]),
            )
            readers.append(SharedSlotBuffer(storage, slots=round_slots))
        return _Replay(host, readers, [_Probe(reader) for reader in readers], horizon)

    try:
        yield make
    finally:
        for metadata in metadata_blocks:
            metadata.close()
            metadata.unlink()


@pytest.fixture(params=["default", "trailing", "logical"])
def replay(make_replay: Callable[..., _Replay], request: pytest.FixtureRequest) -> _Replay:
    return make_replay(mode=request.param)


def _claim(replay: _Replay, value: float, *, width: int = 1, shard: int = 0) -> tuple[int, int]:
    start, count = replay.host.claim_slots(7, width, block=False, preferred_shard=shard)
    assert count == width
    for reader in replay.readers:
        storage = reader.storage
        shard_lo = storage.shard_index * storage.slots_per_shard
        begin, end = max(start, shard_lo), min(start + count, shard_lo + storage.slots_per_shard)
        if begin < end:
            storage.tensor_store.get_core_tensor("observations")[
                : replay.horizon, begin - shard_lo : end - shard_lo
            ].fill_(value)
    return start, count


def _publish(replay: _Replay, claim: tuple[int, int]) -> None:
    assert replay.host.mark_complete(*claim, worker_id=7)


def _claim_pattern(replay: _Replay, base: float, *, width: int, shard: int = 0) -> tuple[int, int]:
    """A claim whose row ``t`` of its ``e``-th slot reads ``base + 10 * t + e``, so a fold's
    time-major per-env order is checkable value by value (written into whichever shard(s) the
    claim landed in)."""
    start, count = replay.host.claim_slots(7, width, block=False, preferred_shard=shard)
    assert count == width
    for reader in replay.readers:
        storage = reader.storage
        shard_lo = storage.shard_index * storage.slots_per_shard
        store = storage.tensor_store.get_core_tensor("observations")
        for e in range(width):
            slot = start + e
            if shard_lo <= slot < shard_lo + storage.slots_per_shard:
                for t in range(replay.horizon):
                    store[t, slot - shard_lo] = base + 10 * t + e
    return start, count


def _expected_fold(base: float, horizon: int, n: int) -> torch.Tensor:
    return torch.tensor([[[base + 10 * t + e] for e in range(n)] for t in range(horizon)], dtype=torch.float32)


def test_claim_without_publication_does_not_repeat_old_observations(replay: _Replay) -> None:
    _publish(replay, _claim(replay, 11))
    replay.probe.advance()
    _claim(replay, 22)
    replay.probe.advance()
    assert replay.probe.actor_values == [11]
    assert replay.probe.critic_values == [11]


def test_publication_without_new_claim_updates_observations(replay: _Replay) -> None:
    pending = _claim(replay, 22)
    replay.probe.advance()
    _publish(replay, pending)
    replay.probe.advance()
    assert replay.probe.actor_values == [22]
    assert replay.probe.critic_values == [22]


def test_late_publication_is_not_hidden_by_a_newer_claim(replay: _Replay) -> None:
    older = _claim(replay, 11)
    newer = _claim(replay, 22)
    _publish(replay, newer)
    replay.probe.advance()
    _publish(replay, older)
    replay.probe.advance()
    assert replay.probe.actor_values == [22, 11]
    assert replay.probe.critic_values == [22, 11]


@pytest.mark.parametrize("mode", ["default", "trailing"])
def test_foreign_shard_claims_and_publications_do_not_repeat_local_data(
    make_replay: Callable[..., _Replay], mode: str
) -> None:
    replay = make_replay(mode=mode, shards=2)
    # copy_out allocation follows its cursor: full-shard claims make each
    # writer's destination explicit without relying on a locality preference.
    _publish(replay, _claim(replay, 11, width=32, shard=0))
    replay.probes[0].advance()
    foreign = _claim(replay, 22, width=32, shard=1)
    assert foreign[0] >= 32
    replay.probes[0].advance()
    replay.probes[1].advance()
    _publish(replay, foreign)
    replay.probes[0].advance()
    replay.probes[1].advance()
    assert replay.probes[0].actor_values == [11] * 32
    assert replay.probes[1].actor_values == [22] * 32
    assert replay.probes[0].critic_values == [11] * 32
    assert replay.probes[1].critic_values == [22] * 32


@pytest.mark.parametrize("mode", ["default", "trailing", "logical"])
def test_heterogeneous_one_two_four_block_publications_count_each_nominal_row_once(
    make_replay: Callable[..., _Replay], mode: str
) -> None:
    replay = make_replay(mode=mode, horizon=2, round_slots=4, base_block=2)
    claims = [_claim(replay, value, width=width) for value, width in ((11, 2), (22, 4), (33, 8))]
    expected = []
    for index in (2, 0, 1):
        _publish(replay, claims[index])
        expected.extend([11 * (index + 1)] * claims[index][1] * replay.horizon)
        replay.probe.advance()
        assert replay.probe.actor_values == expected
        assert replay.probe.critic_values == expected
        replay.probe.advance()
        assert replay.probe.actor_values == expected, "an unchanged publication cursor must not replay stats"
    assert len(expected) == 28, "reporting rounds must not truncate a writer's partial round"
    assert replay.host.table.counters.trained == 0
    assert not replay.host.table.lease.any()


@pytest.mark.parametrize("fail_after_copy", [False, True])
def test_failed_fresh_gather_preserves_cursor_and_releases_leases(
    replay: _Replay, monkeypatch: pytest.MonkeyPatch, fail_after_copy: bool
) -> None:
    _publish(replay, _claim(replay, 11))
    replay.probe.advance()
    _publish(replay, _claim(replay, 22))
    cursor = replay.probe._normalizer_cursor
    table = replay.host.table
    original = replay.reader._gather_fields

    def fail(rows: torch.Tensor, columns: torch.Tensor, keys: list[str]) -> dict[str, torch.Tensor]:
        assert table.lease.any(), "published source slots must be leased during the gather"
        if fail_after_copy:
            original(rows, columns, keys)
        raise RuntimeError("fresh gather failed")

    with monkeypatch.context() as patch:
        patch.setattr(replay.reader, "_gather_fields", fail)
        with pytest.raises(RuntimeError, match="fresh gather failed"):
            replay.probe.advance()
    assert replay.probe._normalizer_cursor == cursor
    assert replay.probe.actor_values == [11]
    assert replay.probe.critic_values == [11]
    assert not table.lease.any()
    assert table.counters.trained == 0
    replay.probe.advance()
    assert replay.probe.actor_values == [11, 22]
    assert replay.probe.critic_values == [11, 22]


def test_attached_writer_publications_are_visible_to_the_existing_reader(replay: _Replay) -> None:
    owner = replay.host.metadata
    attached = SharedMetadata(
        owner.buffer_name,
        max_num_slots=owner.max_num_slots,
        create=False,
        window_mode=owner.window_mode,
        logical_block_slots=owner.logical_block_slots,
        track_publications=True,
    )
    try:
        writer = SlotManager(attached, replay_buffer=replay.host.replay_buffer, timesteps=replay.horizon)
        start, count = writer.claim_slots(7, 1, block=False)
        assert count == 1
        replay.reader.storage.tensor_store.get_core_tensor("observations")[: replay.horizon, start].fill_(44)
        replay.probe.advance()
        assert replay.probe.actor_values == []
        assert writer.mark_complete(start, count, worker_id=7)
        replay.probe.advance()
        assert replay.probe.actor_values == [44]
        assert replay.probe.critic_values == [44]
    finally:
        attached.close()


def test_fresh_read_returns_private_nominal_rows_and_does_not_account_training(replay: _Replay) -> None:
    claim = _claim(replay, 55)
    _publish(replay, claim)
    cursor, fields = replay.reader.read_since(0, ["obs"])
    assert cursor > 0
    assert set(fields) == {"obs"}
    assert fields["obs"].shape == (1, 1)
    assert not replay.host.table.lease.any()
    assert replay.host.table.counters.trained == 0
    replay.reader.storage.tensor_store.get_core_tensor("observations").fill_(66)
    torch.testing.assert_close(fields["obs"], torch.tensor([[55.0]]))
    next_cursor, empty = replay.reader.read_since(cursor, ["obs"])
    assert next_cursor == cursor and empty == {}


@pytest.mark.parametrize("mode", ["default", "trailing", "logical"])
def test_rounds_read_folds_each_published_claim_time_major_per_env(
    make_replay: Callable[..., _Replay], mode: str
) -> None:
    """Two writers' rounds published out of claim order: the fold keeps publication order,
    puts each round's ``T`` rows first and its ``N`` envs second, leases nothing afterwards
    and accounts no training."""
    replay = make_replay(mode=mode, horizon=2, round_slots=4, base_block=4)
    first, second = _claim_pattern(replay, 100, width=4), _claim_pattern(replay, 200, width=4)
    _publish(replay, second)
    _publish(replay, first)

    cursor, fields = replay.reader.read_since(0, ["obs"], rounds=True)

    assert fields["obs"].shape == (2 * replay.horizon, 4, 1)
    torch.testing.assert_close(fields["obs"][: replay.horizon], _expected_fold(200, replay.horizon, 4))
    torch.testing.assert_close(fields["obs"][replay.horizon :], _expected_fold(100, replay.horizon, 4))
    # The same rows the flat read serves, once per row.
    assert sorted(fields["obs"].flatten().tolist()) == sorted(
        replay.reader.read_since(0, ["obs"])[1]["obs"].flatten().tolist()
    )
    assert not replay.host.table.lease.any()
    assert replay.host.table.counters.trained == 0
    assert replay.reader.read_since(cursor, ["obs"], rounds=True) == (cursor, {})


def test_rounds_read_splits_a_two_block_claim_into_two_rounds(make_replay: Callable[..., _Replay]) -> None:
    replay = make_replay(mode="logical", horizon=2, round_slots=4, base_block=4)
    _publish(replay, _claim_pattern(replay, 300, width=8))

    _, fields = replay.reader.read_since(0, ["obs"], rounds=True)

    assert fields["obs"].shape == (2 * replay.horizon, 4, 1)
    torch.testing.assert_close(fields["obs"][: replay.horizon], _expected_fold(300, replay.horizon, 4))
    torch.testing.assert_close(fields["obs"][replay.horizon :], _expected_fold(304, replay.horizon, 4))


@pytest.mark.parametrize("mode", ["default", "trailing", "logical"])
def test_rounds_read_refuses_a_partial_round_before_leasing(make_replay: Callable[..., _Replay], mode: str) -> None:
    """A published range narrower than a round (a straddling claim seen from one shard, or a
    partly reclaimed round) has no per-env order to restore: refused under the lock, no lease
    taken, cursor untouched -- the flat read still serves the rows."""
    replay = make_replay(mode=mode, horizon=2, round_slots=4, base_block=2)
    _publish(replay, _claim(replay, 11, width=2))
    _publish(replay, _claim(replay, 22, width=4))

    with pytest.raises(ValueError, match="whole rounds of 4 slots"):
        replay.reader.read_since(0, ["obs"], rounds=True)

    assert not replay.host.table.lease.any()
    cursor, fields = replay.reader.read_since(0, ["obs"])
    assert cursor > 0 and fields["obs"].shape == (6 * replay.horizon, 1)


def test_rounds_read_refuses_a_shard_boundary_inside_a_round(make_replay: Callable[..., _Replay]) -> None:
    """Under ``learner_read: copy_out`` the ring cursor places claims regardless of shard
    boundaries, so with a shard that does not tile the round the third 8-slot claim lands on
    [16, 24) of 2 x 20 slots: both shards then hold a partial round and refuse every folded
    read (the learner's boot check makes this geometry unreachable). The flat read still serves."""
    replay = make_replay(mode="default", shards=2, slots_per_shard=20, horizon=2, round_slots=8, base_block=8)
    for value in (11, 22, 33):
        _publish(replay, _claim(replay, value, width=8))
    for reader in replay.readers:
        with pytest.raises(ValueError, match="whole rounds of 8 slots"):
            reader.read_since(0, ["obs"], rounds=True)
        assert not replay.host.table.lease.any()
    flat = [reader.read_since(0, ["obs"])[1]["obs"].shape[0] for reader in replay.readers]
    assert flat == [20 * replay.horizon, 4 * replay.horizon]


def test_rounds_read_folds_each_shard_its_own_rounds(make_replay: Callable[..., _Replay]) -> None:
    """Two aligned shards: the ring cursor fills shard 0's four rounds, then shard 1's; each
    reader folds only the rounds published on its shard, in publication order."""
    replay = make_replay(mode="default", shards=2, slots_per_shard=32, horizon=2, round_slots=8, base_block=8)
    for value in (100, 200, 300, 400, 500):
        _publish(replay, _claim_pattern(replay, value, width=8))
    _, shard0 = replay.readers[0].read_since(0, ["obs"], rounds=True)
    _, shard1 = replay.readers[1].read_since(0, ["obs"], rounds=True)
    assert shard0["obs"].shape == (4 * replay.horizon, 8, 1) and shard1["obs"].shape == (replay.horizon, 8, 1)
    for index, base in enumerate((100, 200, 300, 400)):
        torch.testing.assert_close(
            shard0["obs"][index * replay.horizon : (index + 1) * replay.horizon],
            _expected_fold(base, replay.horizon, 8),
        )
    torch.testing.assert_close(shard1["obs"], _expected_fold(500, replay.horizon, 8))
    assert not replay.host.table.lease.any()


def test_the_learner_refuses_a_shard_that_does_not_tile_the_round_when_exploration_is_on() -> None:
    from dex_scale.learners.dex_rl import check_whole_rounds_per_shard

    check_whole_rounds_per_shard(32, 8)
    with pytest.raises(ValueError, match="multiple of envs_per_rollout=8"):
        check_whole_rounds_per_shard(20, 8)


def test_a_real_rnd_module_advances_from_the_folded_rounds_through_the_algorithm(
    make_replay: Callable[..., _Replay],
) -> None:
    """The probe carries dex-rl's RND: ``advance_stats`` requires ``(T, num_envs, *)`` rows,
    so the fold's second axis must be this shard's ``slots`` (= the module's ``num_envs``),
    and the return filter advances one step per folded row."""
    from dex_rl.algos.exploration import build_exploration_module

    def graph(hidden: list[int]) -> dict:
        return {
            "embed": {
                "type": "MLPHeadBlock",
                "input_dim": 1,
                "output_dim": 4,
                "hidden_dims": hidden,
                "activation": "elu",
                "inputs": {"emb": "obs"},
                "outputs": {"prediction": "rnd_emb"},
            }
        }

    cfg = {
        "type": "dex_rl.algos.exploration.rnd.RND",
        "weight": 1.0,
        "obs_specs": {"obs": "???"},
        "obs_clip": 5.0,
        "update_proportion": 1.0,
        "predictor_update": "first_epoch",
        "reward_normalization": {"enabled": True, "mode": "return_std", "g_max": float("inf"), "clip": None},
        "optimizer": {"type": "torch.optim.Adam", "lr": 1e-3},
        "target_graph": graph([8]),
        "predictor_graph": graph([8, 8]),
    }
    algo_cfg = {
        "obs_shape": (1,),
        "action_shape": (1,),
        "critic_obs_shape": None,
        "obs_keys_shapes": {"obs": (1,)},
        "num_envs": 4,
    }
    torch.manual_seed(0)
    module = build_exploration_module(cfg, algo_cfg=algo_cfg, num_envs=4, gamma=0.99, device="cpu")
    replay = make_replay(mode="default", horizon=3, round_slots=4, base_block=4)
    replay.probe.exploration = module
    before = next(iter(module.obs_normalizer.norms.values())).count.clone()
    for value in (100, 200):
        _publish(replay, _claim_pattern(replay, value, width=4))

    replay.probe.advance()
    module.merge_across_ranks()  # the update's unconditional merge; a no-op in one process

    norm = next(iter(module.obs_normalizer.norms.values()))
    assert float(norm.count - before) == 2 * replay.horizon * 4, "every folded row counted once"
    # The return filter takes one step per folded time row and records all N envs at each.
    assert float(module.reward_normalizer._rms.count) == 2 * replay.horizon * 4
    assert module.score({"obs": torch.randn(3, 1)}).shape == (3,)


def test_exploration_probe_receives_folded_rounds_through_the_algorithm(make_replay: Callable[..., _Replay]) -> None:
    """``OffPolicy._advance_normalizer_stats`` with an exploration module asks this host for
    ``rounds=True`` and hands the module ``(num_rounds * T, N, *)`` rows; the obs normalizers
    keep receiving the same rows."""
    replay = make_replay(mode="default", horizon=2, round_slots=4, base_block=4)
    seen: list[torch.Tensor] = []
    replay.probe.exploration = SimpleNamespace(
        obs_keys=["obs"], advance_stats=lambda fields: seen.append(fields["obs"])
    )
    _publish(replay, _claim_pattern(replay, 100, width=4))

    replay.probe.advance()

    assert len(seen) == 1 and seen[0].shape == (replay.horizon, 4, 1)
    torch.testing.assert_close(seen[0], _expected_fold(100, replay.horizon, 4))
    assert sorted(replay.probe.actor_values) == sorted(seen[0].flatten().tolist())


def test_clear_then_publish_does_not_reuse_a_pre_clear_cursor(replay: _Replay) -> None:
    _publish(replay, _claim(replay, 11))
    replay.probe.advance()
    cursor = replay.probe._normalizer_cursor
    replay.host.clear()
    replay.probe.advance()
    assert replay.probe.actor_values == [11]
    _publish(replay, _claim(replay, 22))
    replay.probe.advance()
    assert replay.probe._normalizer_cursor > cursor
    assert replay.probe.actor_values == [11, 22]
    assert replay.probe.critic_values == [11, 22]


def test_metadata_attachment_rejects_pre_publication_layout(replay: _Replay) -> None:
    owner = replay.host.metadata
    previous_layouts = {"default": 0, "logical": 4, "trailing": 2}
    # A pre-publication owner advertises the old protocol even when its mode
    # name matches. Reject it before mapping storage with the new dimensions.
    owner.metadata[owner._WINDOW_MODE_SLOT] = previous_layouts[owner.window_mode]
    with pytest.raises(ValueError, match="metadata layout differs"):
        SharedMetadata(
            owner.buffer_name,
            max_num_slots=owner.max_num_slots,
            create=False,
            window_mode=owner.window_mode,
            logical_block_slots=owner.logical_block_slots,
            track_publications=True,
        )


@pytest.mark.parametrize("mode", ["default", "trailing", "logical"])
@pytest.mark.parametrize("owner_tracks", [False, True])
def test_metadata_attachment_rejects_publication_tracking_mismatch(
    make_replay: Callable[..., _Replay], mode: str, owner_tracks: bool
) -> None:
    replay = make_replay(mode=mode, track_publications=owner_tracks)
    owner = replay.host.metadata
    with pytest.raises(ValueError, match="publication tracking differs"):
        SharedMetadata(
            owner.buffer_name,
            max_num_slots=owner.max_num_slots,
            create=False,
            window_mode=mode,
            logical_block_slots=owner.logical_block_slots,
            track_publications=not owner_tracks,
        )


def test_disabled_publication_tracking_allocates_no_index(make_replay: Callable[..., _Replay]) -> None:
    replay = make_replay(track_publications=False)
    owner = replay.host.metadata
    assert owner.publications is None
    assert replay.host.table.publications is None
    attached = SharedMetadata(
        owner.buffer_name, max_num_slots=owner.max_num_slots, create=False, track_publications=False
    )
    try:
        assert attached.publications is None
        writer = SlotManager(attached, replay_buffer=replay.host.replay_buffer, timesteps=replay.horizon)
        assert writer.table.publications is None
        start, count = writer.claim_slots(7, 1, block=False)
        assert count == 1 and writer.mark_complete(start, count, worker_id=7)
        assert replay.reader.complete_slots == 1
        assert replay.host.table.publications is None
    finally:
        attached.close()
