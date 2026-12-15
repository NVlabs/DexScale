"""Public elastic configuration and resize requests share one job identity."""

from unittest.mock import Mock

import pytest

from dex_scale.cluster.commands.launch import _build_orchestrator_args
from dex_scale.cluster.config import ExperimentConfig, NodeConfig
from dex_scale.orchestration.control import LearnerControl, validate_command


@pytest.mark.parametrize("gpus", [["cuda:0"], ["cuda:0", "cuda:1"]])
def test_launch_derives_learner_count_from_gpu_placement(gpus: list[str]) -> None:
    node = NodeConfig(
        elastic=True,
        learner_gpus=gpus,
        rollout_gpus=["cuda:0"],
        envs_per_rollout=4,
        learner_batch_slots=32 // len(gpus),
        replay_buffer={"capacity_slots": 32, "learner_read": "copy_out"},
    )
    config = ExperimentConfig(name="test", tasks=["Ant"], learner="dex_rl", rollout="dex_rl", per_node=node)
    args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="10.0.0.1")
    assert "--learners" not in args
    assert [args[i + 1] for i, value in enumerate(args) if value == "--learner_gpu"] == gpus
    assert args[args.index("--master_addr") + 1] == "10.0.0.1"
    assert "--elastic" in args and "--distributed" not in args


def test_initial_count_is_not_a_second_configuration_source() -> None:
    with pytest.raises(TypeError, match="learners"):
        NodeConfig(
            elastic=True,
            learners=1,
            learner_gpus=["cuda:0", "cuda:1"],
            rollout_gpus=["cuda:0"],
            envs_per_rollout=4,
            replay_buffer={"capacity_slots": 32},
        )


@pytest.mark.parametrize("generation", [1, 2])
def test_local_and_remote_admission_use_the_same_shard_configuration(tmp_path, monkeypatch, generation):
    from dex_scale.elastic.topology import Placement
    from dex_scale.elastic.worker import LearnerConnection
    from dex_scale.orchestration.base_orchestrator import BaseOrchestrator

    local, remote = Mock(return_value=None), Mock(return_value=None)
    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.LearnerManager.__init__", local)
    monkeypatch.setattr("dex_scale.orchestration.remote_learner_manager.RemoteLearnerManager.__init__", remote)
    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.atexit.register", Mock())
    monkeypatch.setattr("dex_scale.orchestration.base_orchestrator.signal.signal", Mock())
    owner = BaseOrchestrator(
        learner_task="Ant",
        learner="dex_rl", rollout="dex_rl",
        total_envs=8,
        envs_per_rollout=4,
        learner_gpus=["cuda:0", "cuda:1"],
        capacity_slots=32,
        learner_batch_slots=4,
        elastic=True,
        logdir=str(tmp_path),
        buffer_name="replay",
        run_name="run",
        checkpoint="initial.pth",
        resume_own_run=True,
    )
    with pytest.raises(RuntimeError, match="started elastic job"):
        owner.rollout_manager._script_args(
            task="Ant", worker={"host": "localhost"}, worker_id=1, device="cpu", envs_per_rollout=4,
            rollout_idx=0, seed=0, rollout="dex_rl", policy_sync_strategy="copy")
    connection = LearnerConnection("127.0.0.1", 12345, "run", "joining", generation, "environment", 1)
    factory = owner.learner_manager.factory
    layout = {"index": 2, "shards": 16, "create": False}
    factory(Placement("joining", "learner", "local", "cuda:5"), connection, layout)
    factory(Placement("joining", "learner", "remote:8000", "cuda:5"), connection, layout)
    settings = local.call_args.kwargs
    remote.assert_called_once_with("remote:8000", settings)
    assert settings["learner_gpus"] == ["cuda:5"]
    assert settings["capacity_slots"] == 16, "per-shard capacity of the node allocation"
    assert settings["buffer_name"] == "replay", "every learner on a node owns a shard of one allocation"
    assert settings["shard_layout"] == layout
    # The learner owns the generation check; both transports carry the same launch settings.
    assert settings["checkpoint"] == "initial.pth"
    assert settings["resume_own_run"] is True
    assert settings["learner_batch_slots"] == 4
    assert settings["task"] == "Ant"


def test_resize_status_keeps_operation_outcome_and_refuses_stale_generation() -> None:
    owner = Mock()
    owner.learner_status.return_value = {"generation": "1"}
    control = LearnerControl(owner)
    payload = {
        "operation_id": "grow",
        "expected_generation": "1",
        "server": "gpu-b:8000",
        "gpus": ["cuda:0", "cuda:1"],
    }
    result = control.execute("resize", validate_command("resize", payload))
    assert result["ok"]
    owner.resize.assert_called_once_with(gpus=payload["gpus"], server=payload["server"], shrink=False, collectors=None, task=None)
    assert result["learner"]["operation"] == {"id": "grow", "intent": "resize", "phase": "complete"}
    # A lost response never causes the same operation to run twice.
    assert not control.execute("resize", payload)["ok"]
    owner.learner_status.return_value = {"generation": "2"}
    assert not control.execute("resize", payload | {"operation_id": "next"})["ok"]
    assert owner.resize.call_count == 1


def test_failed_resize_is_visible_after_the_request_returns() -> None:
    owner = Mock()
    owner.learner_status.return_value = {"generation": "1"}
    owner.resize.side_effect = RuntimeError("no available slot")
    control = LearnerControl(owner)
    result = control.execute(
        "resize", {"operation_id": "grow", "expected_generation": "1", "gpus": ["cuda:0", "cuda:5"]}
    )
    assert not result["ok"]
    assert control.status()["operation"]["phase"] == "failed"
    assert control.status()["active_command"] is None


@pytest.mark.parametrize(
    "target",
    [
        {},
        {"gpus": []},
        {"gpus": ["cuda:0"], "shrink": 1},
        {"gpus": "cuda:0"},
        {"gpus": [0]},
        {"gpus": ["cpu"]},
        {"gpus": ["cuda:0", "cuda:0"]},
        {"gpus": ["cuda:01"]},
        {"gpus": ["cuda:0"], "server": "missing-port"},
        {"gpus": [], "server": "server:65536"},
        {"gpus": [], "server": []},
        {"learners": 2},
        {"nodes": {"server:8000": ["cuda:0"]}},
    ],
)
def test_invalid_placement_is_rejected_before_discovery(target: dict) -> None:
    with pytest.raises(ValueError):
        validate_command("resize", {"operation_id": "grow", "expected_generation": "1", **target})


@pytest.mark.parametrize("server", [None, "gpu-b:8000"])
def test_shrink_removes_only_the_listed_gpus(server: str | None) -> None:
    owner = Mock()
    owner.learner_status.return_value = {"generation": "1"}
    payload = {
        "operation_id": "shrink",
        "expected_generation": "1",
        "gpus": ["cuda:5"],
        "server": server,
        "shrink": True,
    }
    assert LearnerControl(owner).execute("resize", validate_command("resize", payload))["ok"]
    owner.resize.assert_called_once_with(gpus=["cuda:5"], server=server, shrink=True, collectors=None, task=None)


def test_live_modification_refuses_elastic_cohort_before_mailbox_access() -> None:
    from dex_scale.orchestration.base_orchestrator import BaseOrchestrator

    owner = BaseOrchestrator.__new__(BaseOrchestrator)
    owner.elastic = True
    with pytest.raises(ValueError, match="fixed learner membership"):
        owner.modify_learner({})


def test_persistent_recorder_refuses_elastic_session_before_startup() -> None:
    from dex_scale.orchestration.base_orchestrator import BaseOrchestrator

    with pytest.raises(ValueError, match="persistent recorder"):
        BaseOrchestrator(
            learner_task="Ant", total_envs=4, learner="dex_rl", rollout="dex_rl", elastic=True,
            evaluation_json='{"recorder": true, "recorder_video_source": "visualizer:kit"}',
        )
