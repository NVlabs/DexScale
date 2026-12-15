"""The dex-scale learner drives dex-rl's ``CheckpointCoordinator``: every rank builds the
manager, only rank 0 writes, rank-shard writers get a host-pruned manager, elastic jobs
refuse shards, and ``SharedSlotBuffer`` exports the sampling stream shards store."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from dex_rl.utils.checkpoint import FINAL_CHECKPOINT_MARKER, CheckpointManager
from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator
from dex_rl.utils.distributed import DistributedContext

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer

pytestmark = pytest.mark.replay_buffer


def _learner(tmp_path: Path, *, rank: int, writes_rank_shards: bool = False, elastic: bool = False) -> DexRLLearner:
    config = {"task": "coordinator-test", "rank": rank, "logdir": str(tmp_path)}
    if elastic:
        config["elastic_connection"] = {"coordinator": "local"}
    learner = DexRLLearner(config)
    learner._asset_pins = {}
    learner.run_name = "run"
    learner._exp = SimpleNamespace(algorithm="test", num_envs=1, save_interval=3, save_interval_transitions=None,
                                   to_dict=lambda: {"algorithm": "test"})
    learner._composite = None
    learner._dist_ctx = DistributedContext(device="cpu", global_rank=rank, world_size=1)
    learner.algo = SimpleNamespace(
        action_chunk_size=1,
        writes_rank_shards=writes_rank_shards,
        global_transitions=lambda: None,
        prepare_checkpoint=lambda: None,
        checkpoint_state=lambda: {"weight": torch.ones(1)},
    )
    return learner


@pytest.mark.parametrize("rank", [0, 1])
def test_every_rank_builds_the_manager_and_only_rank_zero_touches_files(tmp_path: Path, rank: int) -> None:
    nn_dir = tmp_path / "run" / "nn"
    nn_dir.mkdir(parents=True)
    (nn_dir / FINAL_CHECKPOINT_MARKER).write_text("old\n")
    learner = _learner(tmp_path, rank=rank)

    learner._setup_checkpointing()
    manager, coordinator = learner._checkpoint_manager, learner._checkpoint_coordinator

    assert isinstance(manager, CheckpointManager) and isinstance(coordinator, CheckpointCoordinator)
    assert coordinator.ckpt_mgr is manager and coordinator.dist_ctx is learner._dist_ctx
    assert manager.save_interval == 3 and manager.prune_on_save
    assert (nn_dir / FINAL_CHECKPOINT_MARKER).exists()          # the build has no file side effects
    assert not (tmp_path / "run" / "configs").exists()
    learner._setup_checkpointing()
    assert learner._checkpoint_manager is manager               # built once, resume and run share it
    if rank == 0:
        learner._attach_checkpoint_reporting(fresh_start=True)
        assert not (nn_dir / FINAL_CHECKPOINT_MARKER).exists()
        assert list((tmp_path / "run").rglob("dex_rl_exp.yaml"))


def test_a_shard_writer_gets_a_host_pruned_manager(tmp_path: Path) -> None:
    learner = _learner(tmp_path, rank=0, writes_rank_shards=True)
    learner._setup_checkpointing()
    assert learner._checkpoint_manager.prune_on_save is False


def test_elastic_learners_refuse_rank_shards(tmp_path: Path) -> None:
    learner = _learner(tmp_path, rank=0, writes_rank_shards=True, elastic=True)
    with pytest.raises(ValueError, match="elastic learners are not supported with rank shards"):
        learner._setup_checkpointing()
    assert learner._checkpoint_manager is None


@pytest.mark.parametrize("generation", [None, 1, 2])
def test_startup_checks_bundle_identity_but_joiners_use_membership(tmp_path: Path, monkeypatch, generation) -> None:
    learner = _learner(tmp_path, rank=1)
    learner._dist_ctx.world_size = 2
    learner._dist_ctx.all_gather_object = Mock(side_effect=lambda digest: [digest, {**digest, "restored": "other-bundle"}])
    learner.algo.schedule_digest = lambda: {}
    learner.algo.consumer_granularity = "window"
    learner._restored_checkpoint = "10:verified-manifest"
    if generation is not None:
        learner._elastic = SimpleNamespace(connection=SimpleNamespace(generation=generation))
    learner._setup_loggers = Mock()
    learner._reporting_specs = Mock(return_value={})
    learner._run_per_draw = Mock()
    monkeypatch.setattr("dex_scale.utils.hang_debug.install", lambda: None)
    if generation == 2:
        learner.run()
        learner._dist_ctx.all_gather_object.assert_not_called()
        learner._run_per_draw.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="schedule state differs"):
            learner.run()
        learner._run_per_draw.assert_not_called()
        assert learner._dist_ctx.all_gather_object.call_args.args[0]["restored"] == learner._restored_checkpoint


def test_resume_runs_the_coordinator_with_the_task_slot_check(tmp_path: Path) -> None:
    learner = _learner(tmp_path, rank=0)
    learner.config["task_index_map"] = {"reach": 0, "lift": 1}
    manager = CheckpointManager(str(tmp_path / "src"), "src", extra_state_provider=lambda: {"task_slots": {"reach": 1, "lift": 0}})
    path = manager.save_final(7, learner.algo)
    learner.algo.restore_checkpoint = Mock()
    learner.algo.apply_startup_modifications = Mock()
    learner.algo.device = "cpu"

    with pytest.raises(ValueError, match="task_slots .* differ"):
        learner.load_checkpoint(path)

    learner.config["task_index_map"] = {"reach": 1, "lift": 0}
    learner.load_checkpoint(path)
    assert learner.current_iteration == 7
    learner.algo.restore_checkpoint.assert_called()


def test_periodic_saves_follow_the_managers_gate_and_the_final_marks_a_finished_budget(tmp_path: Path) -> None:
    learner = _learner(tmp_path, rank=0)
    learner._setup_checkpointing()
    manager = learner._checkpoint_manager
    for update in range(4):
        learner.current_iteration = update
        learner._checkpoint_step({"episode_reward": 1.0}, fresh_decision_rows=10)
    assert [p.name[:14] for p in Path(manager.log_dir).glob("last_*.pth")] == ["last_run_ep_3_"]

    learner.current_iteration = 4
    learner._save_terminal_checkpoint(True, clean=True)
    marker = Path(manager.log_dir) / FINAL_CHECKPOINT_MARKER
    assert torch.load(marker.parent / marker.read_text().strip(), weights_only=True)["update"] == 4


def test_a_retiring_owner_and_an_unclean_exit_write_no_marker(tmp_path: Path) -> None:
    learner = _learner(tmp_path, rank=0)
    learner._setup_checkpointing()
    log_dir = Path(learner._checkpoint_manager.log_dir)
    learner._retiring = True
    learner._save_terminal_checkpoint(True, clean=True)
    assert not list(log_dir.glob("*.pth"))
    learner._retiring = False
    learner.current_iteration = 2
    learner._save_terminal_checkpoint(True, clean=False)             # recovery checkpoint, no collectives
    files = list(log_dir.glob("*.pth"))
    assert len(files) == 1 and torch.load(files[0], weights_only=True)["update"] == 2
    assert not (log_dir / FINAL_CHECKPOINT_MARKER).exists()


def _reader_rng(seed: int) -> SharedSlotBuffer:
    reader = SharedSlotBuffer.__new__(SharedSlotBuffer)
    reader._dp_rng = np.random.default_rng(seed)
    return reader


def test_shared_slot_buffer_sampling_rng_round_trips_and_validates() -> None:
    reader = _reader_rng(3)
    state = reader.sampling_rng_state()
    expected = reader._dp_rng.integers(0, 1 << 30, size=4).tolist()
    other = _reader_rng(99)
    other.validate_sampling_rng_state(state)
    other = _reader_rng(99)
    other.load_sampling_rng_state(state)
    assert other._dp_rng.integers(0, 1 << 30, size=4).tolist() == expected
    with pytest.raises(ValueError, match="exactly the key 'slot'"):
        other.validate_sampling_rng_state({"slot": state["slot"], "window": None})
    with pytest.raises(ValueError, match="is not a PCG64 state"):
        other.load_sampling_rng_state({"slot": {"bit_generator": "MT19937"}})


@pytest.mark.parametrize("playback,expected", [
    ({"physics": "isaacsim_physx"}, ["seed=7", "physics=isaacsim_physx"]),
    ({"physics": None}, ["seed=7"]),
    ({"physics": "isaacsim_physx", "renderer": "rtx"}, ["seed=7", "physics=isaacsim_physx", "renderer=rtx"]),
    ({}, ["seed=7", "physics=newton"]),
    (None, ["seed=7", "physics=newton"]),
])
def test_saved_playback_config_applies_the_recorded_collector_presets(
    tmp_path: Path, playback: dict | None, expected: list[str],
) -> None:
    import yaml

    learner = _learner(tmp_path, rank=0)
    learner._exp.to_dict = lambda: {"algorithm": "test", "task_overrides": ["seed=7", "physics=newton"]}
    learner._setup_checkpointing()
    if playback is not None:
        (tmp_path / "run" / "dex_scale_launch_config.yaml").write_text(yaml.safe_dump({"playback": playback}))
    learner._attach_checkpoint_reporting(fresh_start=True)

    saved = yaml.safe_load((tmp_path / "run" / "configs" / "dex_rl_exp.yaml").read_text())
    assert saved["task_overrides"] == expected
    assert learner._exp.to_dict()["task_overrides"] == ["seed=7", "physics=newton"]
