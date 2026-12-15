"""The learner's teacher_obs_stats declaration travels config -> launch -> orchestrator -> collector tasks file.

The learner reads it, with the tasks the orchestrator actually submitted, from beside the env info
(``EnvInfoSharing.wait_for_writers``); see tests/test_learner_surgery_metadata.py for the learner side.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from dex_scale.cluster.commands.launch import _build_orchestrator_args
from dex_scale.orchestration.multi_task_orchestrator import MultiTaskOrchestrator
from dex_scale.orchestration.rollout_manager import RolloutManager
from dex_scale.orchestration.single_task_orchestrator import SingleTaskOrchestrator
from dex_scale.utils.env_info_sharing import EnvInfoSharing
from tests.test_orchestrator_start_cancellation import starting  # noqa: F401  (fixture)
from tests.test_orchestrator_subclass_kwargs import _cfg, _construct_real, _run_runner_main

LIFT, PEG = "Dextrah-KukaAllegro-Lift-Distill", "Dextrah-KukaAllegro-PegStandInsert-Distill"


@pytest.mark.parametrize("tasks, runner_module, cls", [
    ([LIFT], "single_task_orchestrator", SingleTaskOrchestrator),
    ([LIFT, PEG], "multi_task_orchestrator", MultiTaskOrchestrator),
])
@pytest.mark.parametrize("declared", [{"goal_pos": "teacher"}, None])
def test_the_declaration_reaches_the_rollout_manager(tasks, runner_module, cls, declared, monkeypatch):
    argv = _build_orchestrator_args(_cfg(tasks, teacher_obs_stats=declared), rank=0, world_size=1,
                                    master_addr="localhost")
    assert ("--teacher_obs_stats" in argv) is (declared is not None)
    kwargs = _run_runner_main(runner_module, cls.__name__, argv, monkeypatch)
    assert kwargs["teacher_obs_stats"] == declared
    _, _, rollout_kwargs = _construct_real(cls, kwargs)
    assert rollout_kwargs["teacher_obs_stats"] == declared


def test_an_unknown_choice_is_refused_in_the_config():
    with pytest.raises(ValidationError, match="teacher_obs_stats"):
        _cfg([LIFT], teacher_obs_stats={"goal_pos": "mean"})


@pytest.fixture
def info_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "buffer_env_info.json"
    monkeypatch.setattr(EnvInfoSharing, "_get_info_path", lambda _: path)
    return path


def _rollout_manager(**kwargs) -> RolloutManager:
    return RolloutManager(tasks=[LIFT, PEG], envs_per_rollout=8, buffer_name="buffer", **kwargs)


def test_the_submitted_collectors_tasks_and_the_declaration_are_published(info_path):
    manager = _rollout_manager(teacher_obs_stats={"goal_pos": "own"})
    manager.rollout_assignments = {worker: SimpleNamespace(task=task)
                                   for worker, task in enumerate([PEG, LIFT, PEG])}
    manager.declare_collector_tasks()
    published = json.loads(info_path.with_suffix(".writers.json").read_text())
    assert published["expected_tasks"] == sorted([LIFT, PEG])
    assert published["obs_stats"] == {"goal_pos": "own"}


def test_a_malformed_declaration_is_refused_before_any_collector_is_submitted():
    with pytest.raises(ValueError, match="teacher_obs_stats"):
        _rollout_manager(teacher_obs_stats={"goal_pos": "mean"})


def test_start_declares_the_collector_tasks_after_submitting_them(starting):  # noqa: F811
    owner = starting.owner
    owner.rollout_manager.submit_rollout_assignment.side_effect = (
        lambda *a: owner.rollout_manager.declare_collector_tasks.assert_not_called())
    assert owner.start() is True
    owner.rollout_manager.declare_collector_tasks.assert_called_once_with()


def test_a_refused_declaration_stops_the_run(starting):  # noqa: F811
    owner = starting.owner
    owner.rollout_manager.declare_collector_tasks.side_effect = ValueError("declared differently")
    assert owner.start() is False
    owner.shutdown.assert_called_once()
    owner.learner_manager.wait_for_ready.assert_not_called()
