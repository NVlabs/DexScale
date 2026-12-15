"""Every flag ``dex_scale launch`` can emit parses through both orchestrator runners and
reaches their orchestrator as the value launch set, so a flag skew fails here, not on a node."""
import atexit
import importlib
import json
import signal
import sys
from unittest.mock import Mock

import pytest

from dex_scale.cluster.commands.launch import _build_orchestrator_args
from dex_scale.cluster.config import ExperimentConfig, NodeConfig, WandbConfig
from dex_scale.lifecycle import HookSpec
from dex_scale.lifecycle.builtins import UploadArtifactsDir
from dex_scale.orchestration.base_orchestrator import BaseOrchestrator

_TASKS = ["Task-A-v0", "Task-B-v0"]


def _node(**over) -> NodeConfig:
    """Every NodeConfig knob launch forwards, at a non-default value."""
    kw = {"rollout_gpus": ["cuda:0"], "learner_gpus": ["cuda:1"], "envs_per_rollout": 64,
          "replay_buffer": {"capacity_slots": 128, "stale_timeout_s": 45, "metadata_lock_timeout_s": 12},
          "learner_batch_slots": 64, "learner_inference_policy": "frozen", "frozen_policy_publish": "blocking",
          "frozen_publish_drain_s": 2.5, "rollout_policy_sync_strategy": "copy", "p2p_queue_size": 7,
          "p2p_backpressure_timeout": 0.25, "rollout_stage": "reuse", "reload_modules": ["my_task.rewards", "my_task.env"]}
    kw.update(over)
    return NodeConfig(**kw)


def _config(tmp_path, tasks, per_node) -> ExperimentConfig:
    """Every ExperimentConfig field launch forwards, at a non-default value."""
    setup = tmp_path / "setup.py"
    setup.write_text("")
    return ExperimentConfig(
        name="skew", tasks=tasks, learner="custom_learner", rollout="custom_rollout", seed=7, master_port=8911, startup_timeout=30.0,
        rollout_setup_scripts=[str(setup)], learner_setup_scripts=[str(setup)], per_node=per_node,
        task_args={"env.k": 1}, per_task_args={tasks[-1]: {"env.j": 2}} if len(tasks) > 1 else {},
        hooks=[HookSpec(UploadArtifactsDir, args={"subdir": "art"})],
        asset_trees={"robot": "hf://datasets/o/assets@" + "a" * 40 + "/robots/robot/v1"},
        wandb=WandbConfig(project="p", entity="e", description="d", tags=["t1", "t2"], group="g"))


def _launch_argv(config, rank=0, world_size=1) -> list[str]:
    return _build_orchestrator_args(config, rank=rank, world_size=world_size, master_addr="10.0.0.1",
                                    profile_learner=True, profile_delay=5, profile_duration=6)


def _common_kwargs(config) -> dict:
    """What every launch shape must hand its orchestrator (the ``_node`` / ``_config`` values)."""
    setup = config.rollout_setup_scripts
    return {"learner": "custom_learner", "rollout": "custom_rollout", "total_envs": 64, "envs_per_rollout": 64, "seed": 7, "learner_timeout": 30.0,
            "experiment_name": "skew", "learner_gpus": ["cuda:1"], "rollout_gpus": ["cuda:0"],
            "capacity_slots": 128, "learner_batch_slots": 64, "stale_timeout": 45.0, "metadata_lock_timeout_s": 12.0,
            "replay_buffer": json.dumps(config.get_per_node().buffer_args), "learner_inference_policy": "frozen",
            "frozen_policy_publish": "blocking", "frozen_publish_drain_s": 2.5, "rollout_policy_sync_strategy": "copy",
            "p2p_queue_size": 7, "p2p_backpressure_timeout": 0.25, "rollout_stage": "reuse", "reload_modules": ["my_task.rewards", "my_task.env"],
            "rollout_setup_script": setup, "learner_setup_script": setup, "task_args": ["env.k=1"],
            "hooks_json": config.build_hooks_json(), "asset_trees_json": json.dumps(config.asset_trees), "wandb_project": "p", "wandb_entity": "e", "wandb_name": "skew",
            "wandb_notes": "d", "wandb_tags": ["t1", "t2"], "wandb_group": "g",
            "profile_learner": True, "profile_delay": 5, "profile_duration": 6, "master_port": 8911}


# shape -> (runner, orchestrator class name, config builder, rank, world_size, kwargs beyond the common set).
_SHAPES = {
    "single_learner": (
        "single_task_orchestrator", "SingleTaskOrchestrator",
        lambda tmp_path: _config(tmp_path, _TASKS[:1], _node()), 0, 1,
        {"task": _TASKS[0], "distributed": False}),
    "single_two_nodes": (
        "single_task_orchestrator", "SingleTaskOrchestrator",
        lambda tmp_path: _config(tmp_path, _TASKS[:1], [_node(), _node()]), 1, 2,
        {"task": _TASKS[0], "distributed": True, "rank": 1, "world_size": 2,
         "master_addr": "10.0.0.1", "master_port": 8911}),
    "multi_task_learner": (
        "multi_task_orchestrator", "MultiTaskOrchestrator",
        lambda tmp_path: _config(tmp_path, _TASKS, _node()), 0, 1,
        {"rollout_tasks": _TASKS, "max_num_tasks": 2, "per_task_args": {_TASKS[1]: ["env.j=2"]}}),
    "multi_task_two_nodes": (
        "multi_task_orchestrator", "MultiTaskOrchestrator",
        lambda tmp_path: _config(tmp_path, _TASKS, [_node(), _node()]), 1, 2,
        {"rollout_tasks": _TASKS, "distributed": True, "rank": 1, "world_size": 2,
         "master_addr": "10.0.0.1", "master_port": 8911,
         "per_task_args": {_TASKS[1]: ["env.j=2"]}}),
}


def _load_runner(name):
    return importlib.import_module(f"dex_scale.runners.{name}")


def _run_main(monkeypatch, tmp_path, module, argv):
    """Drive the loaded runner's main() on ``argv`` until start() fails it; only worker discovery is stubbed."""
    # --logdir is the runner's own flag: it keeps the launch-config yaml out of the checkout.
    monkeypatch.setattr(sys, "argv", [module.__name__, *argv, "--logdir", str(tmp_path)])
    with pytest.raises(SystemExit):
        module.main()


@pytest.mark.parametrize("shape", _SHAPES)
def test_runner_parses_the_full_launch_argv_into_its_orchestrator(monkeypatch, tmp_path, shape):
    runner, cls, make_config, rank, world_size, shape_kwargs = _SHAPES[shape]
    config = make_config(tmp_path)
    module = _load_runner(runner)
    orchestrator_cls = Mock(return_value=Mock(start=Mock(return_value=False)))
    monkeypatch.setattr(module, cls, orchestrator_cls)
    _run_main(monkeypatch, tmp_path, module, _launch_argv(config, rank, world_size))
    assert orchestrator_cls.called, "argparse rejected launch's argv before the orchestrator was built"
    kwargs = orchestrator_cls.call_args.kwargs
    for key, value in {**_common_kwargs(config), **shape_kwargs}.items():
        assert kwargs[key] == value, key


@pytest.mark.parametrize("shape", _SHAPES)
def test_runner_builds_its_real_orchestrator_from_the_launch_argv(monkeypatch, tmp_path, shape):
    """The kwargs each runner constructs are ones its real orchestrator class accepts."""
    runner, cls, make_config, rank, world_size, shape_kwargs = _SHAPES[shape]
    config = make_config(tmp_path)
    module = _load_runner(runner)
    built = []

    def _start(self):
        built.append(self)
        return False

    monkeypatch.setattr(BaseOrchestrator, "start", _start)
    # Prevent the constructor from registering process cleanup for a mocked start.
    monkeypatch.setattr(atexit, "register", lambda *args, **kwargs: None)
    _run_main(monkeypatch, tmp_path, module, _launch_argv(config, rank, world_size))
    # main() exits the same way on a constructor TypeError as on a failed start(): the instance is the evidence.
    assert built, f"{runner} exited before constructing {cls}"
    orchestrator = built[0]
    assert type(orchestrator) is getattr(module, cls)
    assert orchestrator.learner_manager.learner_name == "custom_learner"
    assert orchestrator.rollout_manager.rollout_name == "custom_rollout"
    command = orchestrator.learner_manager._build_command()
    assert command[command.index("--learner") + 1] == "custom_learner"
    assert "--agent" not in command
    assert orchestrator.rollout_manager.reuse_sim is True
    assert orchestrator.rollout_manager.reload_modules == ["my_task.rewards", "my_task.env"]
    assert orchestrator.learner_manager.hooks_json == orchestrator.rollout_manager.hooks_json == config.build_hooks_json()
    assert json.loads(command[command.index("--asset_trees") + 1]) == config.asset_trees
    assert orchestrator.rollout_manager.asset_trees == config.asset_trees


@pytest.mark.parametrize("tasks,rank,world_size", [
    (_TASKS[:1], 0, 1),
    (_TASKS[:1], 1, 2),
    (_TASKS, 0, 1),
    (_TASKS, 1, 2),
], ids=["single_host_ddp", "multiple_nodes", "multi_task_ddp", "multi_task_multiple_nodes"])
def test_authored_master_port_reaches_actual_torchrun_command(monkeypatch, tmp_path, tasks, rank, world_size):
    node = _node(learner_gpus=["cuda:0", "cuda:1"])
    config = _config(tmp_path, tasks, [node] * world_size).model_copy(update={"master_port": 19197})
    runner = "single_task_orchestrator" if len(tasks) == 1 else "multi_task_orchestrator"
    module = _load_runner(runner)
    built = []

    def stop_before_start(self):
        built.append(self)
        return False

    monkeypatch.setattr(BaseOrchestrator, "start", stop_before_start)
    monkeypatch.setattr(atexit, "register", lambda *args, **kwargs: None)
    monkeypatch.setattr(signal, "signal", lambda *args, **kwargs: None)
    _run_main(monkeypatch, tmp_path, module, _launch_argv(config, rank, world_size))

    assert built, "The runner rejected launch arguments before constructing the orchestrator"
    manager = built[0].learner_manager
    command = manager._build_command()
    expected_addr = "10.0.0.1" if world_size > 1 else "localhost"
    assert command[command.index("--rdzv_endpoint") + 1] == f"{expected_addr}:19197"
    assert command[command.index("--nproc_per_node") + 1] == "2"
    assert command[command.index("--nnodes") + 1] == str(world_size)
    assert command[command.index("--node_rank") + 1] == str(rank)
    assert manager.distributed is (world_size > 1)


@pytest.mark.parametrize("nodes,learners,rollouts", [(1, 1, 2), (1, 4, 2), (2, 1, 3), (2, 2, 4), (3, 2, 5), (2, 2, (2, 5))])
@pytest.mark.parametrize("multi_task", [False, True])
def test_topology_reaches_each_node_and_local_learner(monkeypatch, tmp_path, nodes, learners, rollouts, multi_task):
    tasks = _TASKS if multi_task else _TASKS[:1]
    counts = rollouts if isinstance(rollouts, tuple) else (rollouts,) * nodes
    per_node = [_node(
        learner_gpus=[f"cuda:{i}" for i in range(learners)],
        rollout_gpus=[f"cuda:{i}" for i in range(count)],
        replay_buffer={"capacity_slots": 64 * learners * count, "claim_locality": "prefer"},
    ) for count in counts]
    config = _config(tmp_path, tasks, per_node)
    module = _load_runner("multi_task_orchestrator" if multi_task else "single_task_orchestrator")
    built = []

    def stop_before_start(owner):
        built.append(owner)
        return False

    monkeypatch.setattr(BaseOrchestrator, "start", stop_before_start)
    monkeypatch.setattr(atexit, "register", lambda *args, **kwargs: None)
    monkeypatch.setattr(signal, "signal", lambda *args, **kwargs: None)
    for rank in range(nodes):
        rollouts = counts[rank]
        node = per_node[rank]
        _run_main(monkeypatch, tmp_path, module, _launch_argv(config, rank, nodes))
        owner = built[-1]
        assert owner.rank == rank
        assert owner.world_size == nodes
        assert owner.num_rollout_workers == rollouts
        assert owner.learner_gpus == node.learner_gpus
        command = owner.learner_manager._build_command()
        assert int(command[command.index("--capacity_slots") + 1]) == node.capacity_slots
        if nodes > 1 or learners > 1:
            assert command[command.index("--nnodes") + 1] == str(nodes)
            assert command[command.index("--nproc_per_node") + 1] == str(learners)
            assert command[command.index("--node_rank") + 1] == str(rank)
        workers = [{"pid": 100 + i, "_assigned_gpu": f"cuda:{i}"} for i in range(rollouts)]
        requests = owner.rollout_manager.create_rollout_assignments(workers)
        assert len(requests) == rollouts
        assert [request.task for request in requests] == [tasks[i % len(tasks)] for i in range(rollouts)]
        assert all(request.restart_count == 0 for request in requests)
