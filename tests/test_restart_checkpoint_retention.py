"""Lifecycle preparation preserves original checkpoint files until a cohort commits."""

import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from dex_rl.utils.checkpoint import CheckpointManager
from dex_rl.utils.distributed import DistributedContext

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.orchestration.base_orchestrator import BaseOrchestrator
from dex_scale.orchestration.control import LearnerControl
from dex_scale.orchestration.learner_manager import LearnerManager

pytestmark = pytest.mark.replay_buffer


@dataclass
class Lifecycle:
    owner: BaseOrchestrator
    manager: LearnerManager
    session: LearnerSession
    writer: CheckpointManager
    algo: SimpleNamespace
    control: LearnerControl
    loaded: list[int]

    def phase(self, action: str, **payload: str | bool) -> dict:
        return self.control.execute(action, {"operation_id": "change", **payload})

    def prepare(self, intent: str, **payload: str | bool) -> dict:
        return self.phase("prepare", intent=intent, **payload)

    def save(self, update: int) -> Path:
        path = self.writer.step(update - 1, 1.0, self.algo)
        assert path is not None
        return Path(path)


@pytest.fixture
def lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Lifecycle]:
    session = LearnerSession("retention", directory=tmp_path)
    generation = session.begin()
    session.publish_ready(generation)
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.LearnerSession", lambda _: session)
    monkeypatch.setattr("dex_scale.lifecycle.learner_session.LearnerSession", lambda _: session)

    learner = DexRLLearner({"task": "Ant", "logdir": str(tmp_path)})
    learner.run_name = "run"
    learner._asset_pins = {}
    learner._session = session
    learner._connection_generation = generation
    learner._dist_ctx = DistributedContext(device="cpu")
    learner._exp = SimpleNamespace(save_interval=1, save_interval_transitions=None)
    learner.algo = SimpleNamespace(
        action_chunk_size=1,
        writes_rank_shards=False,
        global_transitions=lambda: None,
        checkpoint_state=lambda: {"weight": torch.ones(1)},
    )
    learner._setup_checkpointing()
    writer = learner._checkpoint_manager
    manager = LearnerManager(
        task="Ant", envs_per_rollout=64, learner_gpus=["cuda:0"],
        logdir=str(tmp_path), buffer_name="retention", experiment_name="test", run_name="run",
    )
    state = {"pid": 123, "alive": True, "state": "ready", "generation": generation,
             "restart_supported": True, "training_started": False}
    manager.lifecycle_status = Mock(side_effect=lambda: dict(state))
    manager.get_exit_code = Mock(return_value=None)
    manager.wait_for_ready = Mock(return_value=True)
    loaded = []

    def stop(**kwargs: float) -> bool:
        if state["alive"]:
            writer.save_final(100, learner.algo)
            session.invalidate(state["generation"])
            session.finish(state["generation"])
            session.release_owner()
            state.update(alive=False, state="waiting")
        return True

    def start(**kwargs: bool) -> bool:
        if manager.checkpoint is not None:
            loaded.append(torch.load(manager.checkpoint, weights_only=True)["update"])
        new_generation = session.begin()
        session.publish_ready(new_generation)
        state.update(alive=True, state="ready", generation=new_generation)
        return True

    manager.stop = Mock(side_effect=stop)
    manager.start = Mock(side_effect=start)
    owner = BaseOrchestrator.__new__(BaseOrchestrator)
    owner.running = True
    owner.shutdown_requested = False
    owner.elastic = False
    owner._learner_monitor_paused = False
    owner._learner_lifecycle_lock = threading.RLock()
    owner.experiment_name, owner.run_name = "test", "run"
    owner.rollout_stage = "reuse"
    owner.rank, owner.world_size = 0, 1
    owner.learner_gpus = ["cuda:0"]
    owner.effective_startup_timeout = 1
    owner._write_state_file = Mock()
    owner.rollout_manager = Mock()
    owner.rollout_manager.get_active_rollouts.return_value = []
    owner.learner_manager = manager
    harness = Lifecycle(owner, manager, session, writer, learner.algo, LearnerControl(owner), loaded)
    try:
        yield harness
    finally:
        session.release_owner()


def test_prepared_restart_preserves_periodic_and_terminal_input(lifecycle: Lifecycle) -> None:
    checkpoint = lifecycle.save(10)
    assert lifecycle.prepare("restart", checkpoint=str(checkpoint))["ok"]
    lifecycle.save(11)
    assert checkpoint.exists(), "a periodic save after prepare must keep the selected input"
    assert lifecycle.phase("stop")["ok"]
    assert checkpoint.exists(), "the old learner's terminal save must keep the selected input"
    assert lifecycle.phase("start")["ok"]
    assert lifecycle.manager.checkpoint == str(checkpoint)
    assert lifecycle.loaded == [10]
    lifecycle.save(101)
    assert checkpoint.exists(), "a ready replacement cannot prune before cohort completion"
    assert lifecycle.phase("complete")["ok"]
    lifecycle.save(102)
    assert not checkpoint.exists(), "ordinary retention resumes after a successful replacement"


@pytest.mark.parametrize("fresh_start", [False, True])
@pytest.mark.parametrize("abort_after", [
    "prepare", "prepare_failure", "launch_failure", "readiness_failure", "ready", "complete_failure",
])
def test_aborted_start_keeps_every_stop_checkpoint_for_retry(
    lifecycle: Lifecycle, fresh_start: bool, abort_after: str,
) -> None:
    first = lifecycle.save(10)
    assert lifecycle.prepare("stop")["ok"]
    second = lifecycle.save(20)
    assert lifecycle.phase("stop")["ok"] and lifecycle.phase("complete")["ok"]
    assert first.exists() and second.exists()
    choice = {"fresh_start": True} if fresh_start else {"checkpoint": str(first)}
    if abort_after == "prepare_failure":
        lifecycle.owner._write_state_file.side_effect = OSError("state publication failed")
    prepared = lifecycle.prepare("start", **choice)
    if abort_after == "prepare_failure":
        assert not prepared["ok"]
        lifecycle.owner._write_state_file.side_effect = None
    else:
        assert prepared["ok"]
        start = lifecycle.manager.start.side_effect
        if abort_after != "prepare":
            if abort_after == "launch_failure":
                lifecycle.manager.start.side_effect = lambda **kwargs: False
            lifecycle.manager.wait_for_ready.return_value = abort_after != "readiness_failure"
            assert lifecycle.phase("start")["ok"] == (abort_after in {"ready", "complete_failure"})
        if abort_after in {"ready", "complete_failure"}:
            lifecycle.save(101)
        if abort_after == "complete_failure":
            lifecycle.owner._write_state_file.side_effect = OSError("state publication failed")
            assert not lifecycle.phase("complete")["ok"]
            lifecycle.owner._write_state_file.side_effect = None
        assert lifecycle.phase("abort")["ok"]
        lifecycle.manager.start.side_effect = start
    assert first.exists() and second.exists()
    lifecycle.manager.wait_for_ready.return_value = True
    assert lifecycle.prepare("start", checkpoint=str(second))["ok"]
    assert lifecycle.phase("start")["ok"] and lifecycle.phase("complete")["ok"]
    assert lifecycle.loaded[-1] == 20
    lifecycle.save(102)
    assert not first.exists() and not second.exists()


def test_aborted_prepare_resumes_normal_retention(lifecycle: Lifecycle) -> None:
    checkpoint = lifecycle.save(10)
    assert lifecycle.prepare("restart", checkpoint=str(checkpoint))["ok"]
    lifecycle.save(11)
    assert checkpoint.exists()
    assert lifecycle.phase("abort")["ok"]
    lifecycle.save(12)
    assert not checkpoint.exists()


def test_invalid_restart_restores_previous_retention_before_stopping(lifecycle: Lifecycle) -> None:
    checkpoint = lifecycle.save(10)
    reply = lifecycle.prepare("restart", checkpoint=str(checkpoint.parent / "missing.pth"))
    assert not reply["ok"]
    lifecycle.manager.stop.assert_not_called()
    lifecycle.save(11)
    assert not checkpoint.exists()


def test_direct_stop_start_preserves_original_path(lifecycle: Lifecycle) -> None:
    checkpoint = lifecycle.save(10)
    assert lifecycle.owner.stop_learner()
    assert checkpoint.exists()
    assert lifecycle.owner.restart_learner(checkpoint=str(checkpoint))
    assert lifecycle.manager.checkpoint == str(checkpoint)
    assert lifecycle.loaded == [10]
    lifecycle.save(101)
    assert not checkpoint.exists()


def test_direct_restart_preserves_original_path(lifecycle: Lifecycle) -> None:
    checkpoint = lifecycle.save(10)
    assert lifecycle.owner.restart_learner(checkpoint=str(checkpoint))
    assert lifecycle.manager.checkpoint == str(checkpoint)
    assert lifecycle.loaded == [10]
    lifecycle.save(101)
    assert not checkpoint.exists()


def test_manager_restart_preserves_input_until_the_owner_completes(lifecycle: Lifecycle) -> None:
    checkpoint = lifecycle.save(10)
    assert lifecycle.manager.restart(checkpoint=str(checkpoint))
    assert lifecycle.manager.checkpoint == str(checkpoint)
    assert lifecycle.loaded == [10]
    lifecycle.save(101)
    assert checkpoint.exists()
    lifecycle.owner.finish_learner_change(resume=True)
    lifecycle.save(102)
    assert not checkpoint.exists()


def test_checkpoint_attachments_survive_until_replacement_completes(lifecycle: Lifecycle) -> None:
    from dex_rl.utils.checkpoint import checkpoint_attachment_path

    from dex_scale.utils.revision_pins import LAUNCH_CONFIG

    (Path(lifecycle.writer.log_dir).parent / LAUNCH_CONFIG).write_text("experiment: original\n")
    checkpoint = lifecycle.save(10)
    attachment = Path(checkpoint_attachment_path(str(checkpoint), "_" + LAUNCH_CONFIG))
    assert lifecycle.prepare("restart", checkpoint=str(checkpoint))["ok"]
    assert lifecycle.phase("stop")["ok"]
    assert attachment.read_text() == "experiment: original\n"
    assert lifecycle.phase("start")["ok"] and lifecycle.phase("complete")["ok"]
    lifecycle.save(101)
    assert not attachment.exists()


def test_stop_during_startup_does_not_require_checkpoint_metadata(lifecycle: Lifecycle) -> None:
    checkpoint = lifecycle.save(10)
    lifecycle.session.invalidate(lifecycle.session.read().generation)
    lifecycle.session.finish(lifecycle.session.read().generation)
    lifecycle.session.release_owner()
    generation = lifecycle.session.begin()
    lifecycle.manager.stop.side_effect = lambda **kwargs: True
    assert lifecycle.owner.stop_learner()
    assert checkpoint.exists()
    assert lifecycle.session.read().generation == generation


@pytest.mark.parametrize("previous_pause", [False, True])
def test_aborted_prepare_while_starting_restores_previous_pruning_state(
    lifecycle: Lifecycle, previous_pause: bool,
) -> None:
    session = lifecycle.session
    session.invalidate(session.read().generation)
    session.finish(session.read().generation)
    session.release_owner()
    generation = session.begin()
    session.set_checkpoint_pruning_paused(previous_pause)
    initial_status = lifecycle.manager.lifecycle_status()
    lifecycle.manager.lifecycle_status.side_effect = lambda: {
        **initial_status, "state": "starting", "generation": generation,
    }
    assert lifecycle.prepare("stop")["ok"]
    assert session.read().checkpoint_pruning_paused
    assert lifecycle.phase("abort")["ok"]
    assert session.read().checkpoint_pruning_paused == previous_pause


def test_stop_before_initial_discovery_is_inherited_by_the_starting_owner(tmp_path: Path) -> None:
    session = LearnerSession("before-discovery", directory=tmp_path)
    assert session.read() is None
    assert session.set_checkpoint_pruning_paused(True) is False
    generation = session.begin()
    try:
        assert session.read().generation == generation
        with session.checkpoint_pruning_guard() as allowed:
            assert not allowed
    finally:
        session.release_owner()


@pytest.mark.parametrize("entry", ["prepare", "stop"])
def test_elastic_lifecycle_refuses_before_changing_state(lifecycle: Lifecycle, entry: str) -> None:
    owner = lifecycle.owner
    owner.elastic = True
    manager = owner.learner_manager = Mock(spec=[])
    endpoint = lifecycle.session.read()
    with pytest.raises(ValueError, match="Elastic jobs use resize"):
        if entry == "prepare":
            owner.prepare_learner_change(intent="stop")
        else:
            owner.stop_learner()
    assert not owner._learner_monitor_paused
    assert lifecycle.session.read() == endpoint
    owner._write_state_file.assert_not_called()
    assert manager.mock_calls == []


def test_preparation_waits_for_in_progress_pruning(tmp_path: Path) -> None:
    session = LearnerSession("pruning-lock", directory=tmp_path)
    session.begin()
    entered, release, prepared = threading.Event(), threading.Event(), threading.Event()

    def prune() -> None:
        with session.checkpoint_pruning_guard() as allowed:
            assert allowed
            entered.set()
            assert release.wait(5)

    def prepare() -> None:
        session.set_checkpoint_pruning_paused(True)
        prepared.set()

    pruning = threading.Thread(target=prune)
    preparing = threading.Thread(target=prepare)
    try:
        pruning.start()
        assert entered.wait(5)
        preparing.start()
        assert not prepared.wait(0.1)
        release.set()
        assert prepared.wait(5)
        with session.checkpoint_pruning_guard() as allowed:
            assert not allowed
    finally:
        release.set()
        pruning.join(5)
        if preparing.ident is not None:
            preparing.join(5)
        session.release_owner()
