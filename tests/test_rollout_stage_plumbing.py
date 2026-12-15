"""NodeConfig.rollout_stage reaches the orchestrator runners, BaseOrchestrator and the
RolloutManager's sim-lifecycle submit flag."""
import importlib
import sys
from unittest.mock import Mock

import pytest

from dex_scale.cluster.config import NodeConfig
from dex_scale.orchestration.single_task_orchestrator import SingleTaskOrchestrator


def _node(**over):
    kw = {"rollout_gpus": ["cuda:0"], "learner_gpus": ["cuda:1"], "envs_per_rollout": 64,
          "replay_buffer": {"capacity_slots": 128}, "learner_batch_slots": 64}
    kw.update(over)
    return NodeConfig(**kw)


def test_per_node_rollout_stage_defaults_to_fresh_and_takes_only_the_two_modes():
    assert _node().rollout_stage == "fresh"
    assert _node(rollout_stage="reuse").rollout_stage == "reuse"
    with pytest.raises(ValueError, match="rollout_stage"):
        _node(rollout_stage="warm")


def _run_main(monkeypatch, tmp_path, runner, cls, task_flag, extra):
    """Drive the runner's argparse up to orchestrator construction; ``start()`` failing exits it."""
    module = importlib.import_module(f"dex_scale.runners.{runner}")
    orchestrator_cls = Mock(return_value=Mock(start=Mock(return_value=False)))
    monkeypatch.setattr(module, cls, orchestrator_cls)
    monkeypatch.setattr(sys, "argv", [runner, task_flag, "T", "--total_envs", "64", "--envs_per_rollout", "64",
                                      "--experiment_name", "t", "--logdir", str(tmp_path), *extra])
    with pytest.raises(SystemExit):
        module.main()
    return orchestrator_cls


_RUNNER_CASES = [
    ("single_task_orchestrator", "SingleTaskOrchestrator", "--task"),
    ("multi_task_orchestrator", "MultiTaskOrchestrator", "--rollout_task"),
]


@pytest.mark.parametrize("runner, cls, task_flag", _RUNNER_CASES)
@pytest.mark.parametrize("extra, expected", [([], "fresh"), (["--rollout_stage", "reuse"], "reuse")])
def test_runner_parses_rollout_stage_into_the_orchestrator(monkeypatch, tmp_path, runner, cls, task_flag,
                                                            extra, expected):
    orchestrator_cls = _run_main(monkeypatch, tmp_path, runner, cls, task_flag, extra)
    assert orchestrator_cls.call_args.kwargs["rollout_stage"] == expected


@pytest.mark.parametrize("runner, cls, task_flag", _RUNNER_CASES)
def test_runner_rejects_an_unknown_rollout_stage_before_building_anything(monkeypatch, tmp_path, runner, cls,
                                                                          task_flag):
    orchestrator_cls = _run_main(monkeypatch, tmp_path, runner, cls, task_flag, ["--rollout_stage", "warm"])
    assert not orchestrator_cls.called


def test_orchestrator_hands_the_stage_to_the_rollout_manager_as_reuse_sim(tmp_path):
    kw = {"task": "T", "total_envs": 64, "envs_per_rollout": 64, "learner_gpus": ["cuda:1"],
          "rollout_gpus": ["cuda:0"], "logdir": str(tmp_path)}
    assert SingleTaskOrchestrator(**kw).rollout_manager.reuse_sim is False
    assert SingleTaskOrchestrator(rollout_stage="reuse", **kw).rollout_manager.reuse_sim is True
    with pytest.raises(ValueError, match="rollout_stage"):
        SingleTaskOrchestrator(rollout_stage="warm", **kw)


@pytest.mark.parametrize("runner, cls, task_flag", _RUNNER_CASES)
def test_own_run_recovery_can_replace_a_missing_parent(monkeypatch, tmp_path, runner, cls, task_flag):
    extra = ['--checkpoint', str(tmp_path / 'missing-parent.pth'), '--resume_own_run',
             '--wandb_run_id', 'stable', '--wandb_project', 'p', '--wandb_entity', 'e']
    orchestrator_cls = _run_main(monkeypatch, tmp_path, runner, cls, task_flag, extra)
    assert orchestrator_cls.call_args.kwargs['resume_own_run'] is True
    assert orchestrator_cls.call_args.kwargs['checkpoint'] == str(tmp_path / 'missing-parent.pth')
