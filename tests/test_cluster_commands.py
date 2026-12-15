# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Tests for dex_scale CLI commands (status, setup, launch, stop, cleanup)."""

from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest

try:
    from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
    from dex_scale.cluster.config import (
        Dep,
        ExperimentConfig,
        NodeConfig,
        WandbConfig,
    )
except ImportError:
    pytest.skip("pydantic not installed", allow_module_level=True)


def _test_config(**overrides):
    """Create a test experiment config."""
    defaults = dict(
        name="test_exp",
        tasks=["Test-Task-v0"],
        learner="dex_rl", rollout="dex_rl",
        deps=[
            Dep(path="/workspace/repo_a", repo="org/repo_a", branch="main"),
            Dep(path="/workspace/repo_b", repo="org/repo_b", branch="dev"),
        ],
        rollout_setup_scripts=["scripts/register_tasks.py"],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0", "cuda:1"],
            learner_gpus=["cuda:2"],
            envs_per_rollout=2048,
            replay_buffer=dict(capacity_slots=4096),
            learner_batch_slots=4096,
        ),
    )
    defaults.update(overrides)
    return ExperimentConfig(**defaults)


# ---- Status Tests ----

class TestStatusCommand:
    @patch("dex_scale.cluster.commands.status.DexScaleClient")
    def test_status_queries_all_servers(self, MockClient, capsys):
        from dex_scale.cluster.commands.status import run_status

        instance = MockClient.return_value
        instance.server_state.return_value = {
            "workers_total": 4,
            "workers_available": 4,
            "deps": [],
            "active_jobs": [],
            "running_scripts": [],
        }

        run_status(["localhost:8000", "localhost:8001"], config=None)
        assert MockClient.call_count == 2

    @patch("dex_scale.cluster.commands.status.DexScaleClient")
    def test_status_reports_starting_workers(self, MockClient, capsys):
        from dex_scale.cluster.commands.status import run_status

        instance = MockClient.return_value
        instance.server_state.return_value = {
            "workers_total": 4,
            "workers_available": 0,
            "workers_starting": 4,
            "workers_busy": 0,
            "deps": [],
            "active_jobs": [],
            "running_scripts": [],
        }

        run_status(["localhost:8000"], config=None)
        output = capsys.readouterr().out
        assert "starting" in output
        assert "Tasks   : (starting)" in output
        assert "0/4 ready, 4 starting" in output

    @patch("dex_scale.cluster.commands.status.DexScaleClient")
    def test_status_does_not_report_legacy_pool_presets(self, MockClient, capsys):
        from dex_scale.cluster.commands.status import run_status

        instance = MockClient.return_value
        instance.server_state.return_value = {
            "workers_total": 2, "workers_available": 2, "deps": [], "active_jobs": [], "running_scripts": [],
            "workers_detail": [{"gpu": 0, "worker_index": 0, "physics": None},
                               {"gpu": 1, "worker_index": 0, "physics": "newton_mjwarp"}],
        }
        run_status(["localhost:8000"], config=None)
        assert "Physics" not in capsys.readouterr().out

    @patch("dex_scale.cluster.commands.status.DexScaleClient")
    def test_status_lists_workers_with_kit_camera_capability(self, MockClient, capsys):
        from dex_scale.cluster.commands.status import run_status

        instance = MockClient.return_value
        instance.server_state.return_value = {
            "workers_total": 2, "workers_available": 2, "deps": [], "active_jobs": [], "running_scripts": [],
            "workers_detail": [{"gpu": 0, "worker_index": 0, "kit_cameras_enabled": True},
                               {"gpu": 1, "worker_index": 0, "kit_cameras_enabled": False}],
        }
        run_status(["localhost:8000"], config=None)
        output = capsys.readouterr().out
        assert "Kit cameras : 0:0" in output
        assert "Camera renderer" not in output

        instance.server_state.return_value["workers_detail"][0]["kit_cameras_enabled"] = False
        run_status(["localhost:8000"], config=None)
        assert "Kit cameras" not in capsys.readouterr().out

    @patch("dex_scale.cluster.commands.status.DexScaleClient")
    def test_status_unknown(self, MockClient, capsys):
        from dex_scale.cluster.commands.status import run_status

        instance = MockClient.return_value
        instance.server_state.side_effect = DexScaleClientError("refused", "localhost:8000")

        run_status(["localhost:8000"], config=None)
        output = capsys.readouterr().out
        assert "unknown" in output

    @pytest.mark.parametrize("response_seconds, reachable", [(6, True), (25, True), (31, False)])
    def test_status_waits_for_forwarded_response_with_bounded_timeout(
        self, monkeypatch, capsys, response_seconds, reachable
    ):
        """Healthy OSMO forwards can take six seconds before any response bytes."""
        import requests

        from dex_scale.cluster.commands.status import run_status

        response = Mock()
        response.json.return_value = {
            "workers_total": 2,
            "workers_available": 2,
            "deps": [],
            "active_jobs": [],
            "running_scripts": [],
        }

        def forwarded_get(url, *, timeout):
            assert url == "http://localhost:8000/server/state"
            if response_seconds > timeout:
                raise requests.Timeout("Forwarded response exceeded read timeout")
            return response

        monkeypatch.setattr("dex_scale.cluster.client.requests.get", forwarded_get)
        run_status(["localhost:8000"])
        output = capsys.readouterr().out
        if reachable:
            assert "2/2 ready" in output
            assert "Request timed out" not in output
        else:
            assert "Request timed out" in output

    @patch("dex_scale.cluster.commands.status.DexScaleClient")
    def test_status_dep_match(self, MockClient, capsys):
        from dex_scale.cluster.commands.status import run_status

        config = _test_config()
        instance = MockClient.return_value
        instance.server_state.return_value = {
            "workers_total": 2,
            "workers_available": 2,
            "deps": [{"path": "/workspace/repo_a", "branch": "main", "commit": "abc"}],
            "active_jobs": [],
            "running_scripts": [],
        }

        run_status(["localhost:8000"], config=config)
        output = capsys.readouterr().out
        assert "match" in output

    @patch("dex_scale.cluster.commands.status.DexScaleClient")
    def test_status_dep_mismatch(self, MockClient, capsys):
        from dex_scale.cluster.commands.status import run_status

        config = _test_config()
        instance = MockClient.return_value
        instance.server_state.return_value = {
            "workers_total": 2,
            "workers_available": 2,
            "deps": [{"path": "/workspace/repo_a", "branch": "wrong_branch", "commit": "abc"}],
            "active_jobs": [],
            "running_scripts": [],
        }

        run_status(["localhost:8000"], config=config)
        output = capsys.readouterr().out
        assert "mismatch" in output


# ---- Setup Tests ----

class TestSetupCommand:
    @pytest.mark.parametrize("failure", ["exit", "submission", "error_envelope", "missing_process", "timeout"])
    @patch("dex_scale.cluster.commands.osmo.wait_for_script")
    @patch("dex_scale.cluster.commands.setup.DexScaleClient")
    def test_failed_git_setup_stops_before_adding_paths(
        self, MockClient: Mock, wait_for_script: Mock, failure: str,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from dex_scale.cluster.commands.setup import run_setup

        client = MockClient.return_value
        name = "cluster_setup_test_exp_0"
        client.run_script.return_value = {"status": "success", "process": {"name": name}}
        wait_for_script.return_value = {"running": False, "return_code": 1}
        if failure == "submission":
            client.run_script.side_effect = DexScaleClientError("cannot submit", "localhost:8000")
        elif failure == "error_envelope":
            client.run_script.return_value = {"status": "error", "message": "cannot submit"}
        elif failure == "missing_process":
            client.run_script.return_value = {"status": "success", "process": None}
        elif failure == "timeout":
            wait_for_script.side_effect = TimeoutError("setup still running")

        with pytest.raises(DexScaleClientError):
            run_setup(_test_config(), ["localhost:8000"])

        client.add_path.assert_not_called()
        client.workers_add_path.assert_not_called()
        output = capsys.readouterr().out
        assert "Setup complete" not in output
        assert name in output

    @patch("dex_scale.cluster.commands.osmo.wait_for_script")
    @patch("dex_scale.cluster.commands.setup.DexScaleClient")
    def test_paths_wait_for_exact_git_script_to_finish(
        self, MockClient: Mock, wait_for_script: Mock,
    ) -> None:
        from dex_scale.cluster.commands.setup import run_setup

        client = MockClient.return_value
        name = "cluster_setup_test_exp_0"
        client.run_script.return_value = {"status": "success", "process": {"name": name}}

        def finish_git(client_arg: DexScaleClient, script_name: str, *, poll_interval: float) -> dict[str, bool | int]:
            client.add_path.assert_not_called()
            client.workers_add_path.assert_not_called()
            return {"running": False, "return_code": 0}

        wait_for_script.side_effect = finish_git
        run_setup(_test_config(), ["localhost:8000"])

        wait_for_script.assert_called_once_with(client, name, poll_interval=1.0)
        assert client.add_path.call_count == 2
        assert client.workers_add_path.call_count == 2

    @pytest.mark.parametrize("failed_path", ["server", "worker"])
    @patch("dex_scale.cluster.commands.osmo.wait_for_script")
    @patch("dex_scale.cluster.commands.setup.DexScaleClient")
    def test_strict_setup_rejects_failed_path_refresh(self, MockClient, wait_for_script, failed_path):
        from dex_scale.cluster.commands.setup import run_setup

        client = MockClient.return_value
        client.run_script.return_value = {"process": {"name": "cluster_setup_test_exp_0"}}
        wait_for_script.return_value = {"running": False, "return_code": 0}
        client.add_path.return_value = {"status": "success"}
        client.workers_add_path.return_value = {"status": "success", "results": [
            {"status": "success", "response": {"status": "success"}},
        ]}
        if failed_path == "server":
            client.add_path.return_value = {"status": "error", "message": "missing path"}
        else:
            client.workers_add_path.return_value["results"][0]["response"]["status"] = "error"
        with pytest.raises(DexScaleClientError, match="Failed to add"):
            run_setup(_test_config(), ["localhost:8000"], strict_paths=True)

    @patch("dex_scale.cluster.commands.setup.DexScaleClient")
    def test_setup_adds_paths(self, MockClient):
        from dex_scale.cluster.commands.setup import run_setup

        config = _test_config()
        instance = MockClient.return_value
        instance.add_path.return_value = {}
        instance.workers_add_path.return_value = {}
        instance.run_script.return_value = {"process": {"name": "cluster_setup_test_exp_0"}}
        instance.script_status.return_value = {"script": {"running": False, "return_code": 0}}
        instance.submit_to_workers.return_value = []

        run_setup(config, ["localhost:8000"])

        # Should add_path for each dep
        assert instance.add_path.call_count == 2
        instance.add_path.assert_any_call("/workspace/repo_a")
        instance.add_path.assert_any_call("/workspace/repo_b")

    @patch("dex_scale.cluster.commands.setup.DexScaleClient")
    def test_setup_adds_worker_paths(self, MockClient):
        from dex_scale.cluster.commands.setup import run_setup

        config = _test_config()
        instance = MockClient.return_value
        instance.add_path.return_value = {}
        instance.workers_add_path.return_value = {}
        instance.run_script.return_value = {"process": {"name": "cluster_setup_test_exp_0"}}
        instance.script_status.return_value = {"script": {"running": False, "return_code": 0}}
        instance.submit_to_workers.return_value = []

        run_setup(config, ["localhost:8000"])
        assert instance.workers_add_path.call_count == 2

    @patch("dex_scale.cluster.commands.setup.DexScaleClient")
    def test_setup_does_not_submit_setup_scripts(self, MockClient):
        """Setup scripts are handled by the orchestrator, not dex_scale setup."""
        from dex_scale.cluster.commands.setup import run_setup

        config = _test_config()
        instance = MockClient.return_value
        instance.add_path.return_value = {}
        instance.workers_add_path.return_value = {}
        instance.run_script.return_value = {"process": {"name": "cluster_setup_test_exp_0"}}
        instance.script_status.return_value = {"script": {"running": False, "return_code": 0}}

        run_setup(config, ["localhost:8000"])
        instance.submit_to_workers.assert_not_called()


# ---- Launch Tests ----

@pytest.mark.parametrize("field", ["wandb.entity", "task_args.teacher_ckpt"])
def test_sweep_placeholder_refusal_offers_config_edit(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], field: str
) -> None:
    from dex_scale.cluster.commands import launch, sweep

    if field == "wandb.entity":
        config = _test_config(wandb=WandbConfig(project="test_project", entity="<your-wandb-entity>"))
    elif field == "task_args.teacher_ckpt":
        config = _test_config(task_args={"teacher_ckpt": "wandb:<entity>/<project>/<run_id>"})
    else:
        raise ValueError(f"Unexpected placeholder field: {field}")
    monkeypatch.setattr(launch, "DexScaleClient", Mock(side_effect=AssertionError("placeholder reached transport")))
    monkeypatch.setattr(sweep.time, "sleep", lambda seconds: None)
    sweep.run_sweep(config, ["localhost:8000"], {"method": "grid", "parameters": {}}, count=1)
    output = capsys.readouterr().out
    assert "Completed : 0/1" in output
    assert "Failed    : 1\n" in output
    assert field in output
    assert "in the experiment config" in output


class TestLaunchCommand:
    @pytest.mark.parametrize("entity", ["", " "])
    @pytest.mark.parametrize("environment_entity", [None, "example-entity"])
    def test_launch_preserves_empty_entity_for_server_defaults(
        self, monkeypatch: pytest.MonkeyPatch, entity: str, environment_entity: str | None
    ) -> None:
        from dex_scale.cluster.commands.launch import _build_orchestrator_args, validate_launch_placeholders

        if environment_entity is None:
            monkeypatch.delenv("WANDB_ENTITY", raising=False)
        else:
            monkeypatch.setenv("WANDB_ENTITY", environment_entity)
        config = _test_config(wandb=WandbConfig(project="test_project", entity=entity))

        validate_launch_placeholders(config)
        args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
        assert args[args.index("--wandb_entity") + 1] == entity
        assert args[args.index("--wandb_project") + 1] == "test_project"

    @pytest.mark.parametrize("entity", ["<entity>", "<your-wandb-entity>"])
    @pytest.mark.parametrize("server_launch", [False, True])
    def test_launch_rejects_unconfigured_entity_before_transport(
        self, monkeypatch: pytest.MonkeyPatch, entity: str, server_launch: bool
    ) -> None:
        from dex_scale.cluster.commands import launch
        from dex_scale.cluster.commands import server_launch as server_launch_module

        config = _test_config(wandb=WandbConfig(project="test_project", entity=entity))
        forbidden = Mock(side_effect=AssertionError("unconfigured launch reached transport"))
        monkeypatch.setattr(launch, "DexScaleClient", forbidden)
        monkeypatch.setattr(server_launch_module, "DexScaleClient", forbidden)
        monkeypatch.setenv("WANDB_ENTITY", "example-entity")
        with pytest.raises(ValueError, match=r"wandb\.entity"):
            launch.run_launch(config, ["localhost:8000"], server_launch=server_launch)

    @pytest.mark.parametrize("per_task", [False, True])
    @pytest.mark.parametrize("server_launch", [False, True])
    def test_launch_rejects_placeholder_teacher_before_transport(
        self, monkeypatch: pytest.MonkeyPatch, per_task: bool, server_launch: bool
    ) -> None:
        from dex_scale.cluster.commands import launch
        from dex_scale.cluster.commands import server_launch as server_launch_module

        teacher_args = {"teacher_ckpt": "wandb:<entity>/<project>/<run_id>"}
        if per_task:
            config = _test_config(per_task_args={"Test-Task-v0": teacher_args})
        else:
            config = _test_config(task_args=teacher_args)
        forbidden = Mock(side_effect=AssertionError("unconfigured launch reached transport"))
        monkeypatch.setattr(launch, "DexScaleClient", forbidden)
        monkeypatch.setattr(server_launch_module, "DexScaleClient", forbidden)
        with pytest.raises(ValueError, match="teacher_ckpt"):
            launch.run_launch(config, ["localhost:8000"], server_launch=server_launch)

    def test_launch_accepts_explicit_placeholder_overrides(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from dex_scale.cluster.commands import launch
        from dex_scale.cluster.helpers import apply_overrides

        config = _test_config(
            wandb=WandbConfig(project="test_project", entity="<your-wandb-entity>"),
            task_args={"teacher_ckpt": "wandb:<entity>/<project>/<run_id>"},
        )
        config = apply_overrides(
            config,
            ["wandb.entity=example-entity", "task_args.teacher_ckpt=wandb:example-entity/project/teacher"],
        )
        monkeypatch.setattr(launch, "_validate_gpus", lambda config, servers: False)
        assert launch.run_launch(config, ["localhost:8000"]) == 1
        assert "GPU placement is invalid" in capsys.readouterr().out
        args = launch._build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
        assert args[args.index("--wandb_entity") + 1] == "example-entity"
        assert "teacher_ckpt=wandb:example-entity/project/teacher" in args

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_single_node_no_distributed(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        config = _test_config()
        args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
        assert "--distributed" not in args

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_forwards_every_policy_sharing_knob(self, MockClient, mock_setup):
        """NodeConfig's policy-sharing knobs reach run_learner as set, not as the
        parser defaults (frozen_policy_publish once silently arrived as best_effort)."""
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        config = _test_config(per_node=NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=2048,
            replay_buffer=dict(capacity_slots=4096), learner_batch_slots=2048,
            learner_inference_policy="frozen", frozen_policy_publish="blocking",
            frozen_publish_drain_s=2.5,
            rollout_policy_sync_strategy="copy", p2p_queue_size=256, p2p_backpressure_timeout=0.5))
        args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
        for flag, value in (("--learner_inference_policy", "frozen"), ("--frozen_policy_publish", "blocking"),
                            ("--frozen_publish_drain_s", "2.5"), ("--rollout_policy_sync_strategy", "copy"),
                            ("--p2p_queue_size", "256"), ("--p2p_backpressure_timeout", "0.5")):
            assert args[args.index(flag) + 1] == value, flag

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_forwards_physics_in_both_forms(self, MockClient, mock_setup):
        """A bare name is one token; a per-slot dict becomes the pool's GPU:IDX:NAME tokens."""
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        def node(physics):
            return NodeConfig(rollout_gpus=["cuda:0", "cuda:1"], learner_gpus=["cuda:2"], envs_per_rollout=2048,
                           replay_buffer={"capacity_slots": 4096}, learner_batch_slots=2048, physics=physics)

        assert "--physics" not in _build_orchestrator_args(
            _test_config(per_node=node(None)), rank=0, world_size=1, master_addr="localhost")
        args = _build_orchestrator_args(_test_config(per_node=node("newton_mjwarp")), rank=0, world_size=1,
                                        master_addr="localhost")
        assert args[args.index("--physics") + 1:][:2] == ["newton_mjwarp", "--rollout_setup_script"]
        args = _build_orchestrator_args(_test_config(per_node=node({"0:0": "newton_mjwarp", "1:0": "physx"})),
                                        rank=0, world_size=1, master_addr="localhost")
        i = args.index("--physics")
        assert args[i + 1:i + 3] == ["0:0:newton_mjwarp", "1:0:physx"]

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_forwards_camera_renderer_in_both_forms(self, MockClient, mock_setup):
        """Same token forms as physics, under its own flag; the two travel side by side."""
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        def node(camera_renderer, physics=None):
            return NodeConfig(rollout_gpus=["cuda:0", "cuda:1"], learner_gpus=["cuda:2"], envs_per_rollout=2048,
                           replay_buffer={"capacity_slots": 4096}, learner_batch_slots=2048,
                           physics=physics, camera_renderer=camera_renderer)

        assert "--enable_cameras" not in _build_orchestrator_args(
            _test_config(per_node=node(None)), rank=0, world_size=1, master_addr="localhost")
        args = _build_orchestrator_args(_test_config(per_node=node("isaacsim_rtx")), rank=0, world_size=1,
                                        master_addr="localhost")
        assert args[args.index("--enable_cameras") + 1:][:2] == ["isaacsim_rtx", "--rollout_setup_script"]
        args = _build_orchestrator_args(_test_config(per_node=node({"0:0": "isaacsim_rtx", "1:0": "rtx"}, "newton_mjwarp")),
                                        rank=0, world_size=1, master_addr="localhost")
        i = args.index("--enable_cameras")
        assert args[i + 1:i + 3] == ["0:0:isaacsim_rtx", "1:0:rtx"]
        assert args[args.index("--physics") + 1] == "newton_mjwarp"

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_emits_replay_buffer_for_the_minimal_dict(self, MockClient, mock_setup):
        import json

        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        config = _test_config()   # replay_buffer=dict(capacity_slots=...) only
        args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
        node = config.per_node
        assert json.loads(args[args.index("--replay_buffer") + 1]) == {
            "round_slots": node.envs_per_rollout * len(node.rollout_gpus)}
        assert "--metadata_lock_timeout_s" not in args   # unset: the learner keeps the 30 s default

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_forwards_metadata_lock_timeout(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        config = _test_config(per_node=NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=2048,
            replay_buffer=dict(capacity_slots=4096, metadata_lock_timeout_s=12), learner_batch_slots=2048))
        args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
        assert args[args.index("--metadata_lock_timeout_s") + 1] == "12"

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_emits_rollout_stage_only_for_reuse(self, MockClient, mock_setup):
        """The default launch line stays develop's; only a reuse node asks the runner for it."""
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        assert "--rollout_stage" not in _build_orchestrator_args(_test_config(), rank=0, world_size=1,
                                                                 master_addr="localhost")
        config = _test_config(per_node=NodeConfig(
            rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=2048,
            replay_buffer=dict(capacity_slots=4096), learner_batch_slots=2048, rollout_stage="reuse"))
        args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
        assert args[args.index("--rollout_stage") + 1] == "reuse"

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_multi_node_distributed(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        config = _test_config()
        args = _build_orchestrator_args(config, rank=1, world_size=2, master_addr="10.0.0.1")
        assert "--distributed" in args
        assert args[args.index("--rank") + 1] == "1"
        assert args[args.index("--world_size") + 1] == "2"
        assert args[args.index("--master_addr") + 1] == "10.0.0.1"

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_includes_task_args(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        config = _test_config(
            task_args={"env.use_camera": True, "env.dict_obs": False},
        )
        args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
        assert "--task_args" in args
        idx = args.index("--task_args")
        assert "env.use_camera=True" in args[idx + 1:]

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_forwards_checkpoint_only_when_set(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        args = _build_orchestrator_args(_test_config(), rank=0, world_size=1, master_addr="localhost")
        assert "--checkpoint" not in args
        spec = "wandb-artifact://example-entity/proj/ckpts:v0/run/nn/last.pth"
        args = _build_orchestrator_args(
            _test_config(checkpoint=spec), rank=0, world_size=1, master_addr="localhost")
        assert args[args.index("--checkpoint") + 1] == spec

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_skip_setup(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import run_launch

        config = _test_config()
        instance = MockClient.return_value
        instance.run_script.return_value = {"name": "test"}
        instance.startup_status.return_value = {"state": "training"}

        run_launch(config, ["localhost:8000"], skip_setup=True)
        mock_setup.assert_not_called()

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_launch_includes_wandb(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import _build_orchestrator_args

        config = _test_config(
            wandb=WandbConfig(project="test_project", entity="example-entity", name="run1"),
        )
        args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
        assert "--wandb_project" in args
        assert args[args.index("--wandb_project") + 1] == "test_project"
        assert args[args.index("--wandb_name") + 1] == "run1"


    def test_launch_rejects_duplicate_local_learner_gpus(self, capsys):
        from dex_scale.cluster.commands.launch import _validate_local_learner_gpu_uniqueness

        config = ExperimentConfig(
            name="local_duplicate_gpu",
            tasks=["Test-Task-v0"],
            learner="dex_rl", rollout="dex_rl",
            per_node=[
                NodeConfig(rollout_gpus=["cuda:0", "cuda:1"], learner_gpus=["cuda:1", "cuda:0"],
                        envs_per_rollout=4096, replay_buffer=dict(capacity_slots=8192), learner_batch_slots=4096),
                NodeConfig(rollout_gpus=["cuda:0", "cuda:1"], learner_gpus=["cuda:1", "cuda:0"],
                        envs_per_rollout=4096, replay_buffer=dict(capacity_slots=8192), learner_batch_slots=4096),
            ],
        )

        ok = _validate_local_learner_gpu_uniqueness(
            config, ["localhost:9000", "localhost:9001"]
        )

        assert ok is False
        output = capsys.readouterr().out
        assert "Invalid local multi-node learner placement" in output
        assert "both use cuda:1" in output

    def test_launch_allows_osmo_forwarded_duplicate_learner_gpus(self, tmp_path):
        from dex_scale.cluster.commands.launch import _validate_local_learner_gpu_uniqueness

        osmo_config = tmp_path / "osmo_dex_servers.json"
        osmo_config.write_text(
            '{"dex_servers": [{"local_port": 9000}, {"local_port": 9001}]}'
        )
        config = ExperimentConfig(
            name="osmo_duplicate_gpu_names",
            tasks=["Test-Task-v0"],
            learner="dex_rl", rollout="dex_rl",
            osmo_config=str(osmo_config),
            per_node=[
                NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:0"],
                        envs_per_rollout=4096, replay_buffer=dict(capacity_slots=4096), learner_batch_slots=2048),
                NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:0"],
                        envs_per_rollout=4096, replay_buffer=dict(capacity_slots=4096), learner_batch_slots=2048),
            ],
        )

        assert _validate_local_learner_gpu_uniqueness(
            config, ["localhost:9000", "localhost:9001"]
        ) is True


# ---- Stop Tests ----

class TestStopCommand:
    @patch("dex_scale.cluster.commands.stop.DexScaleClient")
    def test_stop_named_script(self, MockClient):
        from dex_scale.cluster.commands.stop import run_stop

        instance = MockClient.return_value
        instance.list_scripts.return_value = {
            "scripts": [{"name": "test_exp", "running": True}]
        }
        instance.stop_script.return_value = {"status": "success"}

        run_stop("test_exp", ["localhost:8000"])
        instance.stop_script.assert_any_call("test_exp")

    @patch("dex_scale.cluster.commands.stop.DexScaleClient")
    def test_stop_no_matching_scripts(self, MockClient, capsys):
        from dex_scale.cluster.commands.stop import run_stop

        instance = MockClient.return_value
        instance.list_scripts.return_value = {
            "scripts": [{"name": "other_job", "running": True}]
        }

        run_stop("test_exp", ["localhost:8000"])
        output = capsys.readouterr().out
        assert "No scripts matching" in output


# ---- Cleanup Tests ----

class TestCleanupCommand:
    @patch("dex_scale.cluster.commands.cleanup.DexScaleClient")
    def test_cleanup_removes_in_reverse_order(self, MockClient):
        from dex_scale.cluster.commands.cleanup import run_cleanup

        config = _test_config()
        instance = MockClient.return_value
        instance.remove_path.return_value = {}
        instance.workers_remove_path.return_value = {}

        run_cleanup(config, ["localhost:8000"])

        # Should be called in reverse dep order: repo_b first, then repo_a
        remove_calls = [c.args[0] for c in instance.remove_path.call_args_list]
        assert remove_calls == ["/workspace/repo_b", "/workspace/repo_a"]

    @patch("dex_scale.cluster.commands.cleanup.DexScaleClient")
    def test_cleanup_sets_reload_modules(self, MockClient):
        from dex_scale.cluster.commands.cleanup import run_cleanup

        config = _test_config()
        instance = MockClient.return_value
        instance.remove_path.return_value = {}
        instance.workers_remove_path.return_value = {}

        run_cleanup(config, ["localhost:8000"])

        for c in instance.workers_remove_path.call_args_list:
            assert c.kwargs.get("reload_modules") is True or c.args[1] is True


# ---- Auto-select server tests ----


def test_worker_ready_for_jobs_requires_queue_dirs():
    from dex_scale.cluster.helpers import _worker_ready_for_jobs

    assert not _worker_ready_for_jobs({
        "status": "idle",
        "script_dir": "/tmp/queue",
    })
    assert _worker_ready_for_jobs({
        "status": "idle",
        "script_dir": "/tmp/queue",
        "completed_dir": "/tmp/completed",
        "failed_dir": "/tmp/failed",
    })
    assert not _worker_ready_for_jobs({"is_ready": False})


def _meta(addr, workflow=None, host=None):
    """Shorthand for a metadata entry as discover_servers_with_metadata returns."""
    return {
        "address": addr,
        "port": int(addr.rsplit(":", 1)[1]),
        "workflow_name": workflow,
        "task_name": None,
        "host": host,
        "source": "osmo" if workflow else "local",
    }


def _cap(gpu_ids, *, claims=None, running=None):
    """Shorthand for a server_capacity() response."""
    return {
        "gpu_ids": gpu_ids,
        "claims": claims or {},
        "running_scripts": running or [],
        "is_idle": not (claims or running),
    }


class TestAutoSelectServers:
    """The auto-selection contract — workflow affinity + capacity check."""

    def _config(self, *, world_size=1):
        from dex_scale.cluster.config import NodeSelectionMatch
        cfg = _test_config()
        if world_size > 1:
            cfg = cfg.model_copy(update={
                "node_selection": NodeSelectionMatch(
                    mode="match", task="Test-Task-v0",
                    total_envs=4096, count=world_size,
                ),
            })
        return cfg

    @patch("dex_scale.cluster.helpers.server_capacity")
    @patch("dex_scale.cluster.helpers.discover_servers_with_metadata")
    def test_single_node_picks_idle_eligible(self, mock_disc, mock_cap):
        """No node_selection → world_size=1 → pick the first idle server
        that has the required GPUs."""
        from dex_scale.cluster.helpers import auto_select_servers
        mock_disc.return_value = [
            _meta("localhost:8000", workflow="wf-a"),
            _meta("localhost:8001", workflow="wf-b"),
        ]
        # First server is busy, second is idle. Both have the required GPUs.
        mock_cap.side_effect = lambda addr: {
            "localhost:8000": _cap([0, 1, 2], claims={"0": "other-job"}),
            "localhost:8001": _cap([0, 1, 2]),
        }[addr]

        chosen = auto_select_servers(self._config(), verbose=False)

        assert chosen == ["localhost:8001"]

    @patch("dex_scale.cluster.helpers.server_capacity")
    @patch("dex_scale.cluster.helpers.discover_servers_with_metadata")
    def test_multi_node_prefers_same_workflow(self, mock_disc, mock_cap):
        """Two idle servers in the same OSMO workflow beat two idle
        servers spread across workflows."""
        from dex_scale.cluster.helpers import auto_select_servers
        mock_disc.return_value = [
            _meta("localhost:8000", workflow="wf-multi"),
            _meta("localhost:8001", workflow="wf-multi"),
            _meta("localhost:8002", workflow="wf-singleton"),
        ]
        mock_cap.return_value = _cap([0, 1, 2])  # all idle, all GPUs

        chosen = auto_select_servers(
            self._config(world_size=2), verbose=False)

        assert chosen == ["localhost:8000", "localhost:8001"], (
            "Expected the two wf-multi servers to be picked together."
        )

    @patch("dex_scale.cluster.helpers.server_capacity")
    @patch("dex_scale.cluster.helpers.discover_servers_with_metadata")
    def test_capacity_check_drops_missing_rollout_gpus(self, mock_disc, mock_cap):
        """A server missing a rollout GPU is dropped (workers required
        on rollout GPUs, no way to spawn rollouts without them)."""
        from dex_scale.cluster.helpers import auto_select_servers
        mock_disc.return_value = [
            _meta("localhost:8000", workflow="wf-multi"),
            _meta("localhost:8001", workflow="wf-multi"),
            _meta("localhost:8002", workflow="wf-fallback"),
        ]
        # _test_config declares rollout_gpus=["cuda:0","cuda:1"], so
        # cuda:0 and cuda:1 must be in the pool.
        # 8000 missing cuda:0 (a rollout GPU) → ineligible. Same-
        # workflow group then only has 1 idle slot, < 2, so selection
        # falls through to the cross-workflow path.
        mock_cap.side_effect = lambda addr: {
            "localhost:8000": _cap([1, 2]),       # missing rollout GPU 0
            "localhost:8001": _cap([0, 1, 2]),
            "localhost:8002": _cap([0, 1, 2]),
        }[addr]

        chosen = auto_select_servers(
            self._config(world_size=2), verbose=False)

        assert "localhost:8000" not in chosen
        assert set(chosen) == {"localhost:8001", "localhost:8002"}

    @patch("dex_scale.cluster.helpers.server_capacity")
    @patch("dex_scale.cluster.helpers.discover_servers_with_metadata")
    def test_learner_gpu_not_in_pool_is_allowed(self, mock_disc, mock_cap):
        """The learner GPU is NOT required to be in the worker pool.

        Learners run as standalone orchestrator-spawned processes that
        don't claim workers — they just need a CUDA device on the
        machine. dex_servers register only the GPUs that have rollout
        workers attached, so a config that puts the learner on a GPU
        without a worker (e.g. on a dedicated 4th GPU on a 3-worker
        pool) must still be acceptable. Regression for the case where
        ``per_node.learner_gpu=cuda:3`` on a 3-GPU worker pool was
        wrongly rejecting every server.
        """
        from dex_scale.cluster.helpers import auto_select_servers
        mock_disc.return_value = [
            _meta("localhost:8000", workflow="wf-a"),
        ]
        # _test_config declares learner_gpu=cuda:2, rollout_gpus=[0,1].
        # Pool has only cuda:0 + cuda:1 (no worker on the learner GPU).
        # Rollout GPUs are present → server is eligible.
        mock_cap.return_value = _cap([0, 1])

        chosen = auto_select_servers(self._config(), verbose=False)

        assert chosen == ["localhost:8000"], (
            "Server should be eligible — the learner GPU not being in "
            "the worker pool is expected (learner doesn't claim workers)."
        )

    @patch("dex_scale.cluster.helpers.server_capacity")
    @patch("dex_scale.cluster.helpers.discover_servers_with_metadata")
    def test_falls_back_to_cross_workflow(self, mock_disc, mock_cap):
        """When no single workflow has enough idle servers, pick the
        best idle set across workflows."""
        from dex_scale.cluster.helpers import auto_select_servers
        mock_disc.return_value = [
            _meta("localhost:8000", workflow="wf-a"),  # idle
            _meta("localhost:8001", workflow="wf-b"),  # idle
        ]
        mock_cap.return_value = _cap([0, 1, 2])

        chosen = auto_select_servers(
            self._config(world_size=2), verbose=False)

        assert len(chosen) == 2
        assert set(chosen) == {"localhost:8000", "localhost:8001"}

    @patch("dex_scale.cluster.helpers.server_capacity")
    @patch("dex_scale.cluster.helpers.discover_servers_with_metadata")
    def test_returns_empty_when_insufficient_capacity(self, mock_disc, mock_cap):
        """When fewer eligible servers than nodes requested, return []
        so the caller can emit a helpful error."""
        from dex_scale.cluster.helpers import auto_select_servers
        mock_disc.return_value = [_meta("localhost:8000", workflow="wf-a")]
        mock_cap.return_value = _cap([0, 1, 2])

        chosen = auto_select_servers(
            self._config(world_size=2), verbose=False)

        assert chosen == []

    @patch("dex_scale.cluster.helpers.server_capacity")
    @patch("dex_scale.cluster.helpers.discover_servers_with_metadata")
    def test_unreachable_server_skipped(self, mock_disc, mock_cap):
        """A server that ``server_capacity`` returns None for (unreachable)
        is excluded from selection."""
        from dex_scale.cluster.helpers import auto_select_servers
        mock_disc.return_value = [
            _meta("localhost:8000", workflow="wf-a"),
            _meta("localhost:8001", workflow="wf-b"),
        ]
        mock_cap.side_effect = lambda addr: {
            "localhost:8000": None,                  # unreachable
            "localhost:8001": _cap([0, 1, 2]),
        }[addr]

        chosen = auto_select_servers(self._config(), verbose=False)

        assert chosen == ["localhost:8001"]

    @patch("dex_scale.cluster.helpers.server_capacity")
    @patch("dex_scale.cluster.helpers.discover_servers_with_metadata")
    def test_explicit_num_nodes_overrides_world_size(self, mock_disc, mock_cap):
        """``num_nodes`` argument overrides ``config.world_size`` —
        lets the user request a 2-node placement on a 1-node config
        without editing the file."""
        from dex_scale.cluster.helpers import auto_select_servers
        mock_disc.return_value = [
            _meta("localhost:8000", workflow="wf-a"),
            _meta("localhost:8001", workflow="wf-a"),
            _meta("localhost:8002", workflow="wf-b"),
        ]
        mock_cap.return_value = _cap([0, 1, 2])

        # Single-node config but explicit num_nodes=2 → returns 2 servers
        chosen = auto_select_servers(
            self._config(), num_nodes=2, verbose=False)

        assert len(chosen) == 2

    def test_world_size_from_per_node_list(self):
        """A config with ``per_node`` as a list infers world_size from
        the list length, not 1.

        DDP-style configs (e.g. dex_distill_ddp.py) declare
        one NodeConfig per rank — that list length IS the multi-node
        declaration. Auto-select uses ``config.world_size`` to decide
        how many servers to pick; if world_size defaulted to 1
        regardless of per_node shape, the DDP config would auto-select
        a single server and the second rank would never get a host.
        """
        cfg = ExperimentConfig(
            name="ddp_test",
            tasks=["Test-Task-v0"],
            learner="dex_rl", rollout="dex_rl",
            per_node=[
                NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                        envs_per_rollout=256, replay_buffer=dict(capacity_slots=256), learner_batch_slots=128),
                NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                        envs_per_rollout=256, replay_buffer=dict(capacity_slots=256), learner_batch_slots=128),
            ],
        )
        assert cfg.world_size == 2, (
            f"DDP config with per_node=[2 entries] should have "
            f"world_size=2, got {cfg.world_size}."
        )

    def test_world_size_single_per_node_is_one(self):
        """Single NodeConfig (the common case) → world_size 1."""
        cfg = _test_config()  # has a single NodeConfig
        assert cfg.world_size == 1


class TestOsmoDatasetResolution:
    """OSMO dataset declarations on Dep + top-level → flat resolved list."""

    def _config_with_dep_dataset(self):
        from dex_scale.cluster.config import Dep, DepDataset, OsmoDataset
        return ExperimentConfig(
            name="distill_test",
            tasks=["Test-Task-v0"],
            learner="dex_rl", rollout="dex_rl",
            deps_root="/workspace",
            deps=[
                Dep(
                    path="dex",
                    branch="develop",
                    osmo_datasets=[
                        DepDataset(
                            name="my-dataset",
                            uri="s3://bucket/my-dataset/",
                            symlink_relative="src/dextrah/assets/distillation_assets",
                            symlink_subpath="distillation_assets",
                        ),
                    ],
                ),
            ],
            osmo_datasets=[
                OsmoDataset(
                    name="shared-task-assets",
                    uri="s3://bucket/shared-task-assets/",
                    target="/workspace/shared",
                    symlink_to="/workspace/somewhere/shared_assets",
                    symlink_subpath="data",
                ),
            ],
            per_node=NodeConfig(
                rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                envs_per_rollout=256, replay_buffer=dict(capacity_slots=256), learner_batch_slots=128,
            ),
        )

    def test_dep_dataset_symlink_resolves_against_dep_path(self):
        """``DepDataset.symlink_relative`` is anchored to
        ``<deps_root>/<dep.path>`` at resolve-time."""
        cfg = self._config_with_dep_dataset()
        items = cfg.all_osmo_datasets()
        # Should have 1 top-level + 1 dep-attached
        assert len(items) == 2
        # Dep-attached one has the resolved absolute symlink_to
        dep_attached = [
            i for i in items if i.name == "my-dataset"
        ]
        assert len(dep_attached) == 1
        ds = dep_attached[0]
        assert ds.uri == "s3://bucket/my-dataset/"
        assert ds.symlink_to == "/workspace/dex/src/dextrah/assets/distillation_assets", f"got {ds.symlink_to!r}"
        assert ds.symlink_subpath == "distillation_assets"

    def test_top_level_dataset_passes_through(self):
        """A top-level ``OsmoDataset`` shows up in the resolved list
        unchanged (no rewriting of its already-absolute paths)."""
        cfg = self._config_with_dep_dataset()
        items = cfg.all_osmo_datasets()
        top = [i for i in items if i.name == "shared-task-assets"]
        assert len(top) == 1
        assert top[0].uri == "s3://bucket/shared-task-assets/"
        assert top[0].target == "/workspace/shared"
        assert top[0].symlink_to == "/workspace/somewhere/shared_assets"

    def test_no_datasets_returns_empty(self):
        """Config without any datasets → empty list. Setup uses this to
        skip the dataset step entirely."""
        cfg = _test_config()  # no osmo_datasets anywhere
        assert cfg.all_osmo_datasets() == []

    def test_dep_dataset_respects_custom_deps_root(self):
        """Override deps_root → DepDataset symlinks shift accordingly.
        Important for local dev where deps_root is ``~/Development``
        instead of ``/workspace``."""
        from dex_scale.cluster.config import Dep, DepDataset
        cfg = ExperimentConfig(
            name="distill_local",
            tasks=["Test-Task-v0"],
            learner="dex_rl", rollout="dex_rl",
            deps_root="/home/me/dev",
            deps=[
                Dep(
                    path="dex",
                    branch="develop",
                    osmo_datasets=[
                        DepDataset(
                            name="ds-x",
                            uri="s3://bucket/ds-x/",
                            symlink_relative="assets/x",
                        ),
                    ],
                ),
            ],
            per_node=NodeConfig(
                rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                envs_per_rollout=1, replay_buffer=dict(capacity_slots=1), learner_batch_slots=1,
            ),
        )
        items = cfg.all_osmo_datasets()
        assert items[0].symlink_to == "/home/me/dev/dex/assets/x"
        # ``target=None`` on the DepDataset → resolved to deps_root,
        # NOT hardcoded /workspace.
        assert items[0].target == "/home/me/dev"

    def test_dataset_target_inherits_deps_root_by_default(self):
        """Both DepDataset and top-level OsmoDataset default ``target``
        to ``deps_root`` — datasets land alongside deps. Avoids the
        ``/workspace`` hardcoding that broke local-dev setup."""
        from dex_scale.cluster.config import Dep, DepDataset, OsmoDataset
        cfg = ExperimentConfig(
            name="x",
            tasks=["Test-Task-v0"],
            learner="dex_rl", rollout="dex_rl",
            deps_root="/home/me/dev",
            deps=[Dep(
                path="d", branch="main",
                osmo_datasets=[DepDataset(name="ds1", uri="s3://bucket/ds1/", symlink_relative="a")],
            )],
            osmo_datasets=[OsmoDataset(name="ds2", uri="s3://bucket/ds2/", symlink_to="/abs")],
            per_node=NodeConfig(
                rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                envs_per_rollout=1, replay_buffer=dict(capacity_slots=1), learner_batch_slots=1,
            ),
        )
        items = {i.name: i for i in cfg.all_osmo_datasets()}
        assert items["ds1"].target == "/home/me/dev"
        assert items["ds2"].target == "/home/me/dev"

    def test_deps_root_honors_env_var(self, monkeypatch):
        """``$DEX_SCALE_DEPS_ROOT`` becomes the default — local-dev
        users can ``export DEX_SCALE_DEPS_ROOT=$HOME/Development``
        and skip the ``--set deps_root=...`` ceremony forever."""
        monkeypatch.setenv("DEX_SCALE_DEPS_ROOT", "/home/me/dev")
        cfg = ExperimentConfig(
            name="x", tasks=["Test-Task-v0"], learner="dex_rl", rollout="dex_rl",
            per_node=NodeConfig(
                rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                envs_per_rollout=1, replay_buffer=dict(capacity_slots=1), learner_batch_slots=1,
            ),
        )
        assert cfg.deps_root == "/home/me/dev"

    def test_deps_root_default_is_workspace_when_no_env(self, monkeypatch):
        """A local launch defaults to the workspace installed by OSMO startup."""
        monkeypatch.delenv("DEX_SCALE_DEPS_ROOT", raising=False)
        cfg = ExperimentConfig(
            name="x", tasks=["Test-Task-v0"], learner="dex_rl", rollout="dex_rl",
            per_node=NodeConfig(
                rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"],
                envs_per_rollout=1, replay_buffer=dict(capacity_slots=1), learner_batch_slots=1,
            ),
        )
        assert cfg.deps_root == "/dex_ws"
        startup = Path("scripts/osmo/start_dex_server.sh").read_text()
        assert f"export DEX_SCALE_DEPS_ROOT={cfg.deps_root}" in startup


# ---- Launch claim-gate tests ----

def _claim_conflict(payload, server="localhost:8000"):
    return DexScaleClientError("409 CONFLICT", server, 409, payload)


class TestLaunchClaimGate:
    """Launch must gate on the server's worker-claim readiness signal.

    A launch issued right after pool start races Isaac-Sim worker boot: the
    server refuses the claim with per-GPU ``"not_ready"`` (HTTP 409). Launch
    must retry those until ``boot_timeout`` — never proceed into an
    orchestrator that discovers an empty worker pool — and must still abort
    immediately when the GPUs are held by another job.
    """

    READY_POOL = {"pool": {"running": True, "gpu_pools": {"0": {}, "1": {}}}}

    def _instance(self, MockClient):
        instance = MockClient.return_value
        instance.pool_status.return_value = self.READY_POOL
        instance.server_state.return_value = {"gpu_layout": {
            "gpus": [{"uuid": "GPU-first"}, {"uuid": "GPU-second"}, {"uuid": "GPU-third"}],
            "visibility": {"CUDA_VISIBLE_DEVICES": None},
        }}
        instance.run_script.return_value = {"name": "test"}
        instance.startup_status.return_value = {"state": "training"}
        return instance

    @patch("dex_scale.cluster.commands.launch.time.sleep")
    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_retries_claim_while_workers_boot(self, MockClient, mock_setup, mock_sleep):
        from dex_scale.cluster.commands.launch import run_launch

        instance = self._instance(MockClient)
        instance.claim_workers.side_effect = [
            _claim_conflict({"unavailable": {"0": "not_ready", "1": "not_ready"}}),
            {"claimed": [0, 1]},
        ]
        rc = run_launch(_test_config(), ["localhost:8000"], skip_setup=True)
        assert rc == 0
        assert instance.claim_workers.call_count == 2
        instance.run_script.assert_called_once()

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_aborts_when_gpus_held_by_another_job(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import run_launch

        instance = self._instance(MockClient)
        instance.claim_workers.side_effect = _claim_conflict(
            {"unavailable": {"0": "other_experiment"}})
        rc = run_launch(_test_config(), ["localhost:8000"], skip_setup=True)
        assert rc == 1
        instance.run_script.assert_not_called()

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_aborts_when_boot_timeout_expires(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import run_launch

        instance = self._instance(MockClient)
        instance.claim_workers.side_effect = _claim_conflict(
            {"unavailable": {"0": "not_ready", "1": "not_ready"}})
        rc = run_launch(_test_config(), ["localhost:8000"], skip_setup=True,
                        boot_timeout=0.0)
        assert rc == 1
        instance.run_script.assert_not_called()

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_old_server_without_claims_endpoint_proceeds(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import run_launch

        instance = self._instance(MockClient)
        instance.claim_workers.side_effect = DexScaleClientError(
            "404 NOT FOUND", "localhost:8000", 404)
        rc = run_launch(_test_config(), ["localhost:8000"], skip_setup=True)
        assert rc == 0
        instance.run_script.assert_called_once()

    @patch("dex_scale.cluster.commands.launch.run_setup")
    @patch("dex_scale.cluster.commands.launch.DexScaleClient")
    def test_gpu_validation_failure_exits_nonzero(self, MockClient, mock_setup):
        from dex_scale.cluster.commands.launch import run_launch

        instance = MockClient.return_value
        instance.pool_status.side_effect = DexScaleClientError(
            "Connection refused", "localhost:8000")
        rc = run_launch(_test_config(), ["localhost:8000"], skip_setup=True)
        assert rc == 1
        instance.run_script.assert_not_called()
