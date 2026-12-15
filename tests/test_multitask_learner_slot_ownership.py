"""Collector admission cannot mutate the learner's checkpoint slot identity."""

import json

import pytest

from dex_scale.orchestration.multi_task_orchestrator import MultiTaskOrchestrator


def orchestrator(tmp_path, *, elastic=False):
    return MultiTaskOrchestrator(
        rollout_tasks=["A"],
        total_envs=4,
        envs_per_rollout=4,
        learner_gpus=["cuda:1"],
        rollout_gpus=["cuda:0"],
        max_num_tasks=3,
        capacity_slots=12,
        learner_batch_slots=4,
        elastic=elastic,
        logdir=str(tmp_path),
    )


@pytest.mark.parametrize("node", ["local", "remote:9000"])
def test_elastic_shards_receive_task_slots_and_reserved_width(tmp_path, node, monkeypatch):
    from dex_scale.elastic.topology import Placement
    from dex_scale.elastic.worker import LearnerConnection

    class Remote:
        def __init__(self, server, settings):
            self.settings = settings

    monkeypatch.setattr("dex_scale.orchestration.remote_learner_manager.RemoteLearnerManager", Remote)
    run = orchestrator(tmp_path, elastic=True)
    connection = LearnerConnection("127.0.0.1", 1234, "run", "learner", 1, "env_info", 0)
    shard = run.learner_manager.factory(
        Placement("learner", "learner", node, "cuda:1"), connection, {"index": 0, "shards": 16, "create": True}
    )
    if node == "local":
        args = shard._build_learner_args()
        assert json.loads(args[args.index("--task_index_map") + 1]) == {"A": 0}
        assert args[args.index("--max_num_tasks") + 1] == "3"
    else:
        assert shard.settings["task_index_map"] == {"A": 0}
        assert shard.settings["max_num_tasks"] == 3


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("declared", [False, True])
def test_launch_to_admission_preserves_restart_slots(tmp_path, monkeypatch, elastic, declared):
    from dex_scale.cluster.commands.launch import _build_orchestrator_args
    from tests.test_cluster_commands import _test_config

    config = _test_config(tasks=["A"], max_num_tasks=3, task_slots={"A": 0} if declared else None)
    args = _build_orchestrator_args(config, 0, 1, "localhost")
    slots = json.loads(args[args.index("--task_index_map") + 1]) if "--task_index_map" in args else None
    run = MultiTaskOrchestrator(
        rollout_tasks=["A"],
        total_envs=4,
        envs_per_rollout=4,
        learner_gpus=["cuda:1"],
        rollout_gpus=["cuda:0"],
        max_num_tasks=3,
        task_index_map=slots,
        capacity_slots=12,
        learner_batch_slots=4,
        elastic=elastic,
        logdir=str(tmp_path),
    )
    monkeypatch.setattr(run.rollout_manager, "submit_rollout_assignment", lambda *a: True)
    run.rollout_manager.stop_all_rollouts = lambda **kw: None
    if declared:
        with pytest.raises(ValueError, match="declared task_slots"):
            run.rollout_manager.add_rollout("B", "cuda:2", {"pid": 12345}, "rollout.py")
        return
    run.rollout_manager.add_rollout("B", "cuda:2", {"pid": 12345}, "rollout.py")
    assert run.rollout_manager.task_index_map == {"A": 0, "B": 1}
    if elastic:
        from dex_scale.elastic.topology import Placement
        from dex_scale.elastic.worker import LearnerConnection

        learner = run.learner_manager.factory(
            Placement("learner", "learner", "local", "cuda:1"),
            LearnerConnection("127.0.0.1", 1234, "run", "learner", 1, "env_info", 0),
            {"index": 0, "shards": 16, "create": True},
        )
    else:
        learner = run.learner_manager
    restarted = learner._build_learner_args()
    assert json.loads(restarted[restarted.index("--task_index_map") + 1]) == {"A": 0}
