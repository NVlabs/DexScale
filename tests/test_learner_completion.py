"""Learner-loop contracts on fakes: completion markers distinguish finished
budgets from emergency checkpoints; the whole-round loop publishes before its
acquire frees the slots."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from dex_rl.utils.checkpoint import (
    FINAL_CHECKPOINT_MARKER,
    TRAIN_LOOP_STATE_KEY,
    TRAINING_TRANSITIONS_KEY,
    CheckpointManager,
    TrainingTransitionCounter,
)
from dex_rl.utils.checkpoint_coordinator import CheckpointCoordinator, make_transition_counter
from dex_rl.utils.distributed import DistributedContext

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.lifecycle.builtins import UploadArtifactsDir

pytestmark = pytest.mark.replay_buffer


def _learner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    granularity: str,
    *,
    rank: int = 0,
) -> tuple[DexRLLearner, CheckpointManager]:
    learner = DexRLLearner({"task": "checkpoint-test", "rank": rank})
    learner._asset_pins = {}
    learner.max_iterations = 2
    learner._exp = SimpleNamespace(algorithm="test", num_envs=1)
    learner.env_info = {}
    learner._post_step_memory_logged = True
    learner.algo = SimpleNamespace(
        action_chunk_size=1,
        consumer_granularity=granularity,
        train_on=Mock(side_effect=lambda batch: {}),
        update=Mock(side_effect=lambda: {}),
        checkpoint_state=lambda: {"weight": torch.ones(1)},
    )
    report = SimpleNamespace(
        horizon=1,
        num_slots=1,
        round_slots=1,
        wait_seconds=0.0,
        inserted_transitions=2,
        trained_transitions=2,
        complete_slots=1,
        complete_by_shard=[1],
        filling_slots=0,
        slot_times_trained=torch.ones(1),
        slot_versions=np.zeros(1, dtype=np.int64),
        oldest_resident_version=None,
        info={},
        contributions=1,
    )
    learner.storage = SimpleNamespace(
        detect_and_clear_stale_slots=lambda: None,
        num_shards=1,
        is_shutdown_requested=lambda: False,
    )
    learner.buffer = SimpleNamespace(
        acquire=lambda: nullcontext(SimpleNamespace(report=report)),
        ready_to_draw=lambda: True,
        min_complete_slots=1,
        draw_report=lambda: report,
    )
    learner.algo.writes_rank_shards = False
    learner.algo.prepare_checkpoint = lambda: None
    learner.algo.global_transitions = lambda: None
    learner._dist_ctx = DistributedContext(device="cpu", global_rank=rank, world_size=1)
    checkpoint = CheckpointManager(str(tmp_path / "nn"), "test", save_interval=2)
    learner._checkpoint_manager = checkpoint
    learner._checkpoint_coordinator = CheckpointCoordinator(checkpoint, learner.algo, learner._dist_ctx)
    monkeypatch.setattr(learner, "_setup_loggers", lambda: None)
    monkeypatch.setattr(learner, "_attach_checkpoint_reporting", lambda **kwargs: None)
    monkeypatch.setattr(learner, "_reduce_episode_metrics", lambda *args: ({}, (0, 0)))
    monkeypatch.setattr(learner, "_log_metrics", lambda metrics, **kwargs: metrics)
    monkeypatch.setattr(learner, "on_shutdown", Mock())
    monkeypatch.setattr("dex_scale.utils.hang_debug.install", lambda: None)
    monkeypatch.setattr("dex_scale.learners.dex_rl.nvtx_range", lambda name: nullcontext())
    return learner, checkpoint


@pytest.mark.parametrize("granularity", ["slot", "window"])
@pytest.mark.parametrize("rank", [0, 1])
def test_budget_completion_marks_only_rank_zero_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    granularity: str,
    rank: int,
) -> None:
    learner, checkpoint = _learner(tmp_path, monkeypatch, granularity, rank=rank)
    learner.run()

    assert learner.current_iteration == 2
    learner.on_shutdown.assert_called_once()
    files = list(Path(checkpoint.log_dir).glob("*.pth"))
    marker = Path(checkpoint.log_dir) / FINAL_CHECKPOINT_MARKER
    if rank == 0:
        assert len(files) == 1
        assert marker.read_text().strip() == files[0].name
        assert torch.load(files[0], weights_only=True)["update"] == 2
    else:
        assert not files
        assert not marker.exists()


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("world_size", [1, 2])
def test_chunked_learner_counts_controls_and_reports_decision_throughput(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunk_size: int,
    world_size: int,
) -> None:
    learner, _ = _learner(tmp_path, monkeypatch, "slot")
    learner._exp.rollout_horizon = 16
    learner.algo.action_chunk_size = chunk_size
    learner.world_size = world_size
    learner.algo.policy = SimpleNamespace(
        predict_bus_specs={
            "action": SimpleNamespace(shape=(chunk_size, 2)),
        }
    )
    batch = learner.buffer.acquire().__enter__()
    batch.report.horizon = 16 // chunk_size
    batch.report.num_slots = 2
    logged = []
    throughput = []
    monkeypatch.setattr(
        learner, "_log_metrics", lambda metrics, **kwargs: logged.append(kwargs["env_steps"]) or metrics
    )
    monkeypatch.setattr(
        learner, "_update_throughput", lambda count, *args, **kwargs: throughput.append(count) or (count, 0.0)
    )
    learner.run()
    assert logged == [32 * world_size, 64 * world_size]
    assert throughput == [32 * world_size // chunk_size, 64 * world_size // chunk_size]


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_checkpoint_transition_cadence_counts_fresh_controls_and_persists_units(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunk_size: int,
) -> None:
    learner, _ = _learner(tmp_path, monkeypatch, "slot")
    learner.max_iterations = 3
    learner.algo.action_chunk_size = chunk_size
    with learner.buffer.acquire() as batch:
        batch.report.horizon = 4 // chunk_size
    monkeypatch.setattr(
        learner,
        "_reduce_episode_metrics",
        lambda *args: ({}, ((4, 4, 8)[learner.current_iteration] // chunk_size, 0)),
    )
    provider, counter = make_transition_counter(learner.algo, 8)
    checkpoint = CheckpointManager(
        str(tmp_path / "nn"),
        "test",
        save_interval_transitions=8,
        transitions_provider=provider,
    )
    coordinator = CheckpointCoordinator(
        checkpoint,
        learner.algo,
        learner._dist_ctx,
        transition_counter=counter,
    )
    learner._checkpoint_manager = checkpoint
    learner._checkpoint_coordinator = coordinator
    periodic = Mock(wraps=coordinator.periodic)
    monkeypatch.setattr(coordinator, "periodic", periodic)
    counts = []
    checkpoint_step = learner._checkpoint_step

    def record_step(structured: dict[str, float], fresh_transitions: int) -> None:
        checkpoint_step(structured, fresh_transitions)
        counts.append(counter())

    monkeypatch.setattr(learner, "_checkpoint_step", record_step)
    learner.run()

    assert counts == [4, 4, 8]  # A replay-only update must not advance the cadence.
    assert periodic.call_count == 1
    assert periodic.call_args.args[0] == 2
    path = next((tmp_path / "nn").glob("last_*.pth"))
    loop_state = torch.load(path, weights_only=True)[TRAIN_LOOP_STATE_KEY]
    assert loop_state[TRAINING_TRANSITIONS_KEY] == 8
    restored = TrainingTransitionCounter()
    restored.restore(loop_state, start_update=3)
    resumed = CheckpointManager(
        str(tmp_path / "resumed"),
        "test",
        save_interval_transitions=8,
        transitions_provider=restored,
    )
    resumed.restore_schedule_state(loop_state)
    assert not resumed.periodic_due(3)
    restored.advance(8)
    assert resumed.periodic_due(4)


@pytest.mark.parametrize("granularity", ["slot", "window"])
@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_failed_update_saves_without_marking_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    granularity: str,
    failure: type[BaseException],
) -> None:
    learner, checkpoint = _learner(tmp_path, monkeypatch, granularity)
    update = learner.algo.train_on if granularity == "slot" else learner.algo.update
    update.side_effect = [{}, failure("training stopped")]

    with pytest.raises(failure, match="training stopped"):
        learner.run()

    learner.on_shutdown.assert_called_once()
    files = list(Path(checkpoint.log_dir).glob("*.pth"))
    assert len(files) == 1
    assert torch.load(files[0], weights_only=True)["update"] == 1
    assert not (Path(checkpoint.log_dir) / FINAL_CHECKPOINT_MARKER).exists()


@pytest.mark.parametrize("chunk_size", [1, 4])
def test_elastic_chunked_counts_keep_global_decisions_and_physical_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chunk_size: int,
) -> None:
    learner, _ = _learner(tmp_path, monkeypatch, "slot")
    learner.algo.action_chunk_size = chunk_size
    learner._elastic = SimpleNamespace(
        connection=SimpleNamespace(generation=1),
        replay_totals=lambda report: SimpleNamespace(
            inserted_transitions=100 + 10 * learner.current_iteration,
            trained_transitions=200 + 20 * learner.current_iteration,
            capacity_slots=32,
            shards=2,
        ),
    )
    monkeypatch.setattr(learner, "_begin_iteration", lambda: learner.current_iteration < 2)
    logged, throughput = [], []
    monkeypatch.setattr(
        learner,
        "_log_metrics",
        lambda metrics, **kwargs: logged.append(kwargs["env_steps"]) or metrics,
    )
    monkeypatch.setattr(
        learner,
        "_update_throughput",
        lambda count, *args, **kwargs: throughput.append(count) or (count, 0.0),
    )
    learner.run()
    assert logged == [200 * chunk_size, 220 * chunk_size]
    assert throughput == [200, 220]


@pytest.mark.parametrize("granularity", ["slot", "window"])
@pytest.mark.parametrize("budget", [None, 0, 2])
def test_early_stop_saves_without_marking_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    granularity: str,
    budget: int | None,
) -> None:
    learner, checkpoint = _learner(tmp_path, monkeypatch, granularity)
    learner.max_iterations = budget
    monkeypatch.setattr(learner, "should_stop", lambda: learner.current_iteration >= 1)
    learner.run()

    assert learner.current_iteration == 1
    learner.on_shutdown.assert_called_once()
    files = list(Path(checkpoint.log_dir).glob("*.pth"))
    assert len(files) == 1
    assert torch.load(files[0], weights_only=True)["update"] == 1
    assert not (Path(checkpoint.log_dir) / FINAL_CHECKPOINT_MARKER).exists()


@pytest.mark.parametrize("granularity", ["slot", "window"])
def test_resumed_finished_budget_marks_terminal_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    granularity: str,
) -> None:
    learner, checkpoint = _learner(tmp_path, monkeypatch, granularity)
    learner.current_iteration = learner.max_iterations
    learner.run()

    learner.algo.train_on.assert_not_called()
    learner.algo.update.assert_not_called()
    marker = Path(checkpoint.log_dir) / FINAL_CHECKPOINT_MARKER
    final_path = marker.parent / marker.read_text().strip()
    assert torch.load(final_path, weights_only=True)["update"] == 2


@pytest.mark.parametrize("granularity", ["slot", "window"])
def test_shutdown_during_intake_does_not_mark_complete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    granularity: str,
) -> None:
    learner, checkpoint = _learner(tmp_path, monkeypatch, granularity)
    if granularity == "slot":
        learner.buffer.acquire = Mock(side_effect=RuntimeError("Shutdown requested"))
    else:
        learner.buffer.ready_to_draw = lambda: False
        learner.storage.is_shutdown_requested = lambda: True

    with pytest.raises(RuntimeError, match="Shutdown requested"):
        learner.run()

    learner.on_shutdown.assert_called_once()
    files = list(Path(checkpoint.log_dir).glob("*.pth"))
    assert len(files) == 1
    assert torch.load(files[0], weights_only=True)["update"] == 0
    assert not (Path(checkpoint.log_dir) / FINAL_CHECKPOINT_MARKER).exists()


@pytest.mark.parametrize("granularity", ["slot", "window"])
def test_final_save_failure_does_not_mark_complete_or_skip_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    granularity: str,
) -> None:
    learner, checkpoint = _learner(tmp_path, monkeypatch, granularity)
    monkeypatch.setattr(checkpoint, "save_final", Mock(side_effect=OSError("disk full")))
    marker_write = Mock(wraps=checkpoint.mark_complete)
    monkeypatch.setattr(checkpoint, "mark_complete", marker_write)
    learner.run()

    assert learner.current_iteration == 2
    learner.on_shutdown.assert_called_once()
    marker_write.assert_not_called()
    assert not (Path(checkpoint.log_dir) / FINAL_CHECKPOINT_MARKER).exists()


@pytest.mark.parametrize("granularity", ["slot", "window"])
@pytest.mark.parametrize("rank", [0, 1])
def test_reused_run_directory_clears_old_completion_only_on_rank_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    granularity: str,
    rank: int,
) -> None:
    learner, _ = _learner(tmp_path, monkeypatch, granularity, rank=rank)
    learner.config["logdir"] = str(tmp_path)
    learner.run_name = "reused"
    learner._exp = SimpleNamespace(
        algorithm="test",
        num_envs=1,
        save_interval=2,
        to_dict=lambda: {"algorithm": "test", "num_envs": 1},
    )
    learner._composite = None
    previous = CheckpointManager(str(tmp_path / "reused" / "nn"), "reused")
    previous.mark_complete(previous.save_final(2, learner.algo))
    marker = Path(previous.log_dir) / FINAL_CHECKPOINT_MARKER
    old_marker = marker.read_text()
    learner._checkpoint_manager = learner._checkpoint_coordinator = None  # the real build, on this rank
    monkeypatch.setattr(
        learner,
        "_attach_checkpoint_reporting",
        lambda **kwargs: DexRLLearner._attach_checkpoint_reporting(learner, **kwargs),
    )
    update = learner.algo.train_on if granularity == "slot" else learner.algo.update
    update.side_effect = RuntimeError("new attempt interrupted")

    with pytest.raises(RuntimeError, match="new attempt interrupted"):
        learner.run()

    learner.on_shutdown.assert_called_once()
    if rank == 0:
        assert not marker.exists()
    else:
        assert marker.read_text() == old_marker


def test_publish_precedes_slot_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A lockstep rollout claims the freed slots at once and syncs right after,
    so the new version must land before the acquire exit frees them."""
    learner, _ = _learner(tmp_path, monkeypatch, "slot")
    with learner.buffer.acquire() as batch:
        pass
    order: list[str] = []

    @contextmanager
    def acquire():
        try:
            yield batch
        finally:
            order.append("release")

    learner.buffer.acquire = acquire
    learner.policy_manager = Mock(current_version=0, publish=lambda: order.append("publish"))
    learner.run()

    assert order == ["publish", "release"] * 2


@pytest.mark.parametrize("granularity", ["slot", "window"])
def test_artifacts_written_after_readiness_upload_once_after_first_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, granularity: str
) -> None:
    """A collector exports its artifacts only after the learner is ready and the
    loggers exist only in run(), so the upload waits for the first update."""
    learner, _ = _learner(tmp_path, monkeypatch, granularity)
    learner.config.update(logdir=str(tmp_path), run_name="run")
    learner._hooks = [UploadArtifactsDir()]
    plan = tmp_path / "run" / "artifacts" / "deployment_plan.json"
    logger = SimpleNamespace(save_file=Mock())
    monkeypatch.setattr(learner, "_setup_loggers", lambda: setattr(learner, "_composite", logger))

    def collect_then_train(*args: object) -> dict[str, float]:
        plan.parent.mkdir(parents=True, exist_ok=True)
        plan.write_text("{}")
        return {}

    learner.algo.train_on.side_effect = collect_then_train
    learner.algo.update.side_effect = collect_then_train
    learner.run()

    assert learner.current_iteration == 2
    logger.save_file.assert_called_once_with(str(plan))


@pytest.mark.parametrize("save_kind", ["periodic", "best", "final", "recovery"])
def test_pinned_provenance_upload_follows_actual_checkpoint_save(tmp_path, monkeypatch, save_kind):
    learner, checkpoint = _learner(tmp_path, monkeypatch, "window")
    learner.config.update(wandb_run_id="stable", wandb_project="p", logdir=str(tmp_path))
    learner.run_name = "launch"
    learner.current_iteration = 1
    uploads = []

    def upload(*args, **kwargs):
        assert list(Path(checkpoint.log_dir).glob("*.pth")), "provenance preceded checkpoint creation"
        uploads.append(args)

    monkeypatch.setattr("dex_scale.utils.wandb_utils.upload_run_config", upload)
    if save_kind in ("periodic", "best"):
        if save_kind == "best":
            checkpoint.save_interval = 100
            checkpoint.save_best = True
            checkpoint.save_best_after = 0
        learner._checkpoint_step({"Env/ep_rew_mean": 10.0}, 2)
        learner._settle_checkpoint()
    else:
        learner._save_terminal_checkpoint(False, clean=save_kind == "final")
    assert uploads == [(str(tmp_path), "launch")]
