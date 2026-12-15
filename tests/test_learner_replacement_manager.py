"""Per-node replacement phases preserve the distributed learner topology."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from dex_scale.lifecycle.learner_session import LearnerEndpoint, LearnerSession
from dex_scale.orchestration.learner_manager import LearnerManager

pytestmark = pytest.mark.replay_buffer


def manager() -> LearnerManager:
    return LearnerManager(
        task="test", envs_per_rollout=16, learner_gpus=["cuda:0", "cuda:1"],
        logdir="/tmp/test", buffer_name="replacement", experiment_name="test",
        distributed=True, rank=1, world_size=2, master_addr="10.0.0.1", master_port=29600,
    )


def session_record(monkeypatch, state: str = "waiting") -> Mock:
    session = Mock()
    session.read.return_value = LearnerEndpoint("old", 12345, state)
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.LearnerSession", Mock(return_value=session))
    return session


def test_start_replacement_preserves_torchrun_topology_without_stopping(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"checkpoint")
    learner = manager()
    learner.process = Mock(pid=12345)
    learner.process.poll.return_value = 0
    learner.start = Mock(return_value=True)
    learner.stop = Mock()
    session_record(monkeypatch)
    assert learner.start_replacement(checkpoint=str(checkpoint), wandb_name="resumed")
    learner.stop.assert_not_called()
    learner.start.assert_called_once_with(output_callback=None, preserve_env_info=True)
    command = learner._build_command()
    for option, expected in {
        "--nnodes": "2", "--nproc_per_node": "2", "--node_rank": "1",
        "--rdzv_backend": "c10d",
        "--rdzv_endpoint": "10.0.0.1:29600", "--learner_gpus": "cuda:0,cuda:1",
        "--buffer_name": "replacement_rank1", "--checkpoint": str(checkpoint),
    }.items():
        assert command[command.index(option) + 1] == expected


def test_start_replacement_rejects_live_parent_before_mutation(monkeypatch):
    learner = manager()
    learner.process = Mock()
    learner.process.poll.return_value = None
    learner.start = Mock()
    session_record(monkeypatch)
    assert not learner.start_replacement(fresh_start=True, wandb_name="new")
    assert learner.wandb_name is None
    learner.start.assert_not_called()


def test_start_without_overlay_returns_to_original_experiment_settings(tmp_path, monkeypatch):
    learner = manager()
    learner.learner_name = "dex_rl"
    learner.config_file = "/original/experiment.yaml"
    learner.task_args = ["algo_cfg.num_updates=300"]
    learner.start = Mock(return_value=True)
    session_record(monkeypatch)
    overlay = tmp_path / "learner.yaml"
    overlay.write_text("algo_cfg:\n  num_updates: 600\n")
    assert learner.start_replacement(fresh_start=True, learner_config=str(overlay))
    assert learner.learner_config == str(overlay)
    assert learner.start_replacement(fresh_start=True)
    assert learner.learner_config is None
    assert learner.config_file == "/original/experiment.yaml"
    assert learner.task_args == ["algo_cfg.num_updates=300"]
    assert "--learner_config" not in learner._build_command()


@pytest.mark.parametrize("state", ["starting", "ready", "draining", "stopped"])
def test_start_replacement_requires_clean_drain(monkeypatch, state):
    learner = manager()
    learner.process = Mock()
    learner.process.poll.return_value = 0
    learner.start = Mock()
    session_record(monkeypatch, state)
    with pytest.raises(RuntimeError, match="clean IPC drain"):
        learner.start_replacement(fresh_start=True)
    learner.start.assert_not_called()


def test_ddp_endpoint_ownership_follows_ancestry_not_process_group(monkeypatch):
    learner = manager()
    learner.process = Mock(pid=100)
    endpoint = LearnerEndpoint("new", 101, "ready")
    owner = Mock()
    owner.parents.return_value = [SimpleNamespace(pid=100), SimpleNamespace(pid=99)]
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.psutil.Process", Mock(return_value=owner))
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.os.getpgid", lambda pid: pid)
    assert learner._owns_endpoint(endpoint)


def test_lifecycle_status_exposes_current_node_group(monkeypatch):
    learner = manager()
    learner.process = Mock(pid=12345)
    learner.process.poll.return_value = None
    learner.learner_info.pid = 12345
    session_record(monkeypatch, "ready")
    assert learner.lifecycle_status() == {
        "pid": 12345, "alive": True, "state": "ready",
        "generation": "old", "restart_supported": True, "training_started": False,
    }


def test_lifecycle_status_before_first_session(monkeypatch):
    learner = manager()
    session_record(monkeypatch).read.return_value = None
    assert learner.lifecycle_status() == {
        "pid": None, "alive": False, "state": "starting",
        "generation": None, "restart_supported": True, "training_started": False,
    }


def test_stop_reaps_ranks_outside_launchers_process_group(monkeypatch):
    learner = manager()
    learner.process = Mock(pid=100)
    child = Mock(pid=101)
    launcher = Mock()
    launcher.children.return_value = [child]
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.psutil.Process", Mock(return_value=launcher))
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.os.getpgid", lambda pid: pid)
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.os.killpg", Mock())
    wait_children = Mock(side_effect=[([], [child]), ([child], [])])
    monkeypatch.setattr("dex_scale.orchestration.learner_manager.psutil.wait_procs", wait_children)
    assert learner.stop()
    child.kill.assert_called_once()
    assert wait_children.call_count == 2


def test_failed_setup_session_is_owned_after_launcher_and_rank_already_exited(tmp_path, monkeypatch):
    name = f"failed_setup_{uuid4().hex}"
    learner = LearnerManager(task="test", envs_per_rollout=1, learner_gpus=["cuda:0"],
                             logdir=str(tmp_path), buffer_name=name, experiment_name="test")
    # Torchrun's owner rank lives in a separate process group. It can finish a
    # failed setup before the orchestrator has observed any starting endpoint.
    owner = (
        "import os,sys; from dex_scale.lifecycle.learner_session import LearnerSession; "
        "s=LearnerSession(sys.argv[1]); "
        "g=s.begin(launch_id=os.environ['DEX_SCALE_LEARNER_LAUNCH_ID']); "
        "s.invalidate(g); s.finish(g); s.release_owner()"
    )
    launcher = (
        "import subprocess,sys; "
        "subprocess.run([sys.executable,'-c',sys.argv[1],sys.argv[2]], "
        "check=True,start_new_session=True)"
    )
    launcher_path = tmp_path / "launcher.py"
    launcher_path.write_text(launcher)
    monkeypatch.setattr(learner, "_build_command", lambda: [sys.executable, str(launcher_path), owner, name])
    try:
        assert learner.start()
        assert learner.wait_for_exit(timeout=10)
        endpoint = LearnerSession(name).read()
        assert endpoint.state == "waiting" and endpoint.owner_pid != learner.process.pid
        assert endpoint.launch_id == learner._launch_id
        assert learner._session_generation is None
        # No live ancestry is needed, and no ready state has ever been seen.
        assert learner.request_experiment_stop()
        assert LearnerSession(name).read().state == "stopped"
        assert not learner._owns_endpoint(LearnerEndpoint("foreign", endpoint.owner_pid, "waiting", launch_id="foreign"))
    finally:
        if learner.is_alive():
            learner.stop()
        for path in Path("/tmp").glob(f"{name}*"):
            if path.is_file():
                path.unlink()


def test_stop_does_not_report_zombie_ranks_as_running(monkeypatch):
    import psutil

    learner = manager()
    learner.process = Mock(pid=100)
    child = Mock(pid=101)
    child.status.return_value = psutil.STATUS_ZOMBIE
    launcher = Mock()
    launcher.children.return_value = [child]
    monkeypatch.setattr('dex_scale.orchestration.learner_manager.psutil.Process', Mock(return_value=launcher))
    monkeypatch.setattr('dex_scale.orchestration.learner_manager.os.getpgid', lambda pid: pid)
    monkeypatch.setattr('dex_scale.orchestration.learner_manager.os.killpg', Mock())
    monkeypatch.setattr('dex_scale.orchestration.learner_manager.psutil.wait_procs',
                        Mock(return_value=([], [child])))
    assert learner.stop()
    child.kill.assert_not_called()
