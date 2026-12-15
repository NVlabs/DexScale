"""Declared task -> one-hot slots: config validation, launcher argv, slot checks and the checkpoint ABI guard."""

import json

import pytest

from dex_scale.cluster.commands.launch import _build_orchestrator_args
from dex_scale.cluster.config import Dep, ExperimentConfig, NodeConfig
from dex_scale.utils.task_id import first_appearance_slots, validate_task_slots

REACH, GRASP, PUSH = "Task-Reach", "Task-Grasp", "Task-Push"


def _config(**over):
    base = dict(name="mt", tasks=[REACH, REACH], learner="dex_rl", rollout="dex_rl", seed=-1, deps_root="/tmp/deps",
                deps=[Dep(path="dex_scale", branch="b")],
                per_node=[NodeConfig(rollout_gpus=["cuda:0", "cuda:1"], learner_gpus=["cuda:0", "cuda:1"],
                                  envs_per_rollout=8, replay_buffer={"capacity_slots": 16})])
    base.update(over)
    return ExperimentConfig(**base)


def test_validate_task_slots_width_and_errors():
    assert validate_task_slots({REACH: 0, GRASP: 1}, [REACH]) == 2
    assert validate_task_slots({REACH: 0, PUSH: 5}, [REACH, PUSH], 6) == 6
    with pytest.raises(ValueError, match="below the highest"):
        validate_task_slots({REACH: 0, PUSH: 5}, [REACH], 3)
    with pytest.raises(ValueError, match="without a declared slot"):
        validate_task_slots({REACH: 0}, [REACH, GRASP])
    with pytest.raises(ValueError, match="several tasks"):
        validate_task_slots({REACH: 0, GRASP: 0}, [REACH])
    assert first_appearance_slots([GRASP, REACH, GRASP]) == {GRASP: 0, REACH: 1}


def test_config_task_slots_pin_max_num_tasks_and_runner():
    cfg = _config(task_slots={REACH: 0, GRASP: 1, PUSH: 2})
    assert cfg.max_num_tasks == 3
    assert cfg.resolved_runner.endswith("multi_task_orchestrator")
    args = _build_orchestrator_args(cfg, 0, 1, "localhost")
    assert args.count("--rollout_task") == 2
    assert args[args.index("--max_num_tasks") + 1] == "3"
    assert json.loads(args[args.index("--task_index_map") + 1]) == {REACH: 0, GRASP: 1, PUSH: 2}
    with pytest.raises(ValueError, match="below the highest"):
        _config(task_slots={REACH: 0, PUSH: 5}, max_num_tasks=3)


def test_per_node_tasks_select_each_collector_and_must_be_declared():
    nodes = [NodeConfig(rollout_gpus=["cuda:0", "cuda:1"], learner_gpus=["cuda:0", "cuda:1"], envs_per_rollout=8,
                     replay_buffer={"capacity_slots": 16}, tasks=t) for t in ([REACH, REACH], [GRASP, GRASP])]
    cfg = _config(per_node=nodes, task_slots={REACH: 0, GRASP: 1, PUSH: 2})
    assert cfg.node_tasks(0) == [REACH, REACH] and cfg.node_tasks(1) == [GRASP, GRASP]
    assert _build_orchestrator_args(cfg, 1, 2, "h")[_build_orchestrator_args(cfg, 1, 2, "h").index("--rollout_task") + 1] == GRASP
    with pytest.raises(ValueError, match="outside config.tasks"):
        _config(per_node=nodes[1:])  # grasp collectors without a declared slot or tasks entry
    with pytest.raises(ValueError, match="entries for"):
        _config(per_node=[NodeConfig(rollout_gpus=["cuda:0", "cuda:1"], learner_gpus=["cuda:0"], envs_per_rollout=8,
                                  replay_buffer={"capacity_slots": 16}, tasks=[REACH])])


def test_learner_refuses_a_checkpoint_with_a_different_slot_map():
    from dex_scale.learners import DexRLLearner

    check = DexRLLearner._check_task_slots
    me = type("L", (), {"config": {"task_index_map": {REACH: 0, GRASP: 1}}})()
    check(me, {"task_slots": {REACH: 0, GRASP: 1}})
    check(me, None)
    with pytest.raises(ValueError, match="permuted"):
        check(me, {"task_slots": {GRASP: 0, REACH: 1}})


def test_per_node_tasks_share_global_implicit_slots():
    from dex_scale.cluster.commands.launch import _build_orchestrator_args
    from dex_scale.cluster.config import NodeConfig
    from tests.test_cluster_commands import _test_config

    config = _test_config(
        tasks=["A", "B"],
        per_node=[
            NodeConfig(
                tasks=["A", "B"],
                rollout_gpus=["cuda:0", "cuda:2"],
                learner_gpus=["cuda:1"],
                envs_per_rollout=16,
                replay_buffer={"capacity_slots": 32},
            ),
            NodeConfig(
                tasks=["B"],
                rollout_gpus=["cuda:0"],
                learner_gpus=["cuda:1"],
                envs_per_rollout=16,
                replay_buffer={"capacity_slots": 32},
            ),
        ],
    )
    for rank in range(2):
        args = _build_orchestrator_args(config, rank=rank, world_size=2, master_addr="host")
        assert json.loads(args[args.index("--task_index_map") + 1]) == {"A": 0, "B": 1}
