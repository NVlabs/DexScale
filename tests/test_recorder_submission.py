# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Recorder slot: settings, worker split, and the script the orchestrator submits to it."""

import json

import pytest

from dex_scale.orchestration.evaluation_manager import EvaluationSettings
from dex_scale.orchestration.rollout_manager import RolloutManager


def _worker(pid, gpu, idx, script_dir):
    return {
        "pid": pid,
        "gpu_pool": str(gpu),
        "worker_index": idx,
        "status": "idle",
        "port": None,
        "script_dir": str(script_dir),
        "kit_cameras_enabled": True,
    }


class TestRecorderSettings:
    def test_recorder_requires_a_video_source(self):
        with pytest.raises(ValueError, match="recorder_video_source"):
            EvaluationSettings(recorder=True)
        ok = EvaluationSettings(recorder=True, recorder_video_source="sensor:cam:depth")
        assert EvaluationSettings.from_json(ok.to_json()) == ok

    @pytest.mark.parametrize("field", ["recorder_envs", "recorder_every_versions", "recorder_video_length"])
    def test_recorder_ints_are_positive(self, field):
        with pytest.raises(ValueError, match=field):
            EvaluationSettings(**{field: 0})

    def test_recorder_source_vocabulary(self):
        with pytest.raises(ValueError, match="recorder_video_source"):
            EvaluationSettings(recorder_video_source="rgb_array")


def _manager(**overrides):
    kwargs = {
        "tasks": ["Isaac-Ant-Direct"],
        "envs_per_rollout": 4096,
        "buffer_name": "buf",
        "rollout": "dex_rl",
        "task_args": ["algo_cfg.lr=0.001"],
        "per_task_args": {"Isaac-Ant-Direct": ["env.foo=1"]},
        "hooks_json": '[{"module":"m","qualname":"H","args":{}}]',
        "asset_trees_json": '{"robot": "hf://datasets/o/assets@c/robots/robot/v1"}',
        "logdir": "logs/x",
        "run_name": "run1",
        "config_file": "cfg.yaml",
        "setup_script": ["reg.py"],
        "seed": 7,
        "enable_http": False,
        "startup_timeout": 12.5,
        "policy_sync_strategy": "alias",
        "reuse_sim": False,
    }
    kwargs.update(overrides)
    return RolloutManager(**kwargs)


def _published_args(script_dir):
    files = list(script_dir.glob("*.py"))
    assert len(files) == 1, files
    text = files[0].read_text()
    assert text.startswith("# __CREATE_NEW_STAGE__\n")
    start = text.index("sys.argv.extend(")
    return eval(text[start + len("sys.argv.extend(") : text.index(")", start)]), files[0].name


def test_submit_recorder_publishes_recorder_agent_with_private_policy_copy(tmp_path):
    manager = _manager()
    queue = tmp_path / "queue"
    queue.mkdir()
    template = tmp_path / "rollout.py"
    template.write_text("import sys\nprint(sys.argv)\n")
    worker = _worker(55, 1, 1, queue)
    ok = manager.submit_recorder(
        worker, str(template), envs=4, video_source="sensor:cam", every_versions=50, video_length=120, wandb=False
    )
    assert ok is True
    args, name = _published_args(queue)
    assert name.startswith("recorder_request_55")
    pairs = dict(zip(args[::2], args[1::2], strict=False))
    assert pairs["--rollout"] == "dex_rl_recorder"
    assert pairs["--envs_per_rollout"] == "4" and pairs["--device"] == "cuda:1"
    assert pairs["--worker_id"] == "55" and pairs["--rollout_idx"] == "0"
    assert pairs["--rollout_policy_sync_strategy"] == "copy"  # alias would tear mid-clip
    assert pairs["--recorder_video_source"] == "sensor:cam"
    assert pairs["--recorder_every_versions"] == "50" and pairs["--recorder_video_length"] == "120"
    assert "--recorder_no_wandb" in args
    # Same environment wiring as a collector.
    assert pairs["--buffer_name"] == "buf" and pairs["--config"] == "cfg.yaml"
    assert pairs["--logdir"] == "logs/x" and pairs["--run_name"] == "run1"
    assert pairs["--setup_script"] == "reg.py" and pairs["--seed"] == "7"
    assert "algo_cfg.lr=0.001" in args and "env.foo=1" in args
    assert pairs["--hooks"].startswith("[{")
    assert json.loads(pairs["--asset_trees"]) == manager.asset_trees


def test_collector_args_unchanged_by_shared_builder(tmp_path):
    """The collector path still emits its own rollout, env count, device and sync strategy."""
    manager = _manager()
    worker = _worker(9, 0, 0, tmp_path)
    args = manager._script_args(
        task="Isaac-Ant-Direct",
        worker=worker,
        worker_id=9,
        device="cuda:0",
        envs_per_rollout=4096,
        rollout_idx=3,
        seed=10,
        rollout="dex_rl",
        policy_sync_strategy="alias",
    )
    pairs = dict(zip(args[::2], args[1::2], strict=False))
    assert pairs["--rollout"] == "dex_rl" and pairs["--envs_per_rollout"] == "4096"
    assert pairs["--device"] == "cuda:0" and pairs["--rollout_idx"] == "3" and pairs["--seed"] == "10"
    assert pairs["--rollout_policy_sync_strategy"] == "alias"
    assert pairs["--startup_timeout"] == "12.5" and pairs["--num_rollouts"] == str(manager.total_rollouts)
    assert not any(a.startswith("--recorder") for a in args)


def test_submit_recorder_refuses_kit_sources_on_a_cameraless_worker(tmp_path):
    manager = _manager()
    queue = tmp_path / "queue"
    queue.mkdir()
    worker = _worker(56, 1, 1, queue)
    worker["kit_cameras_enabled"] = False
    with pytest.raises(RuntimeError, match="needs Kit cameras"):
        manager.submit_recorder(
            worker, str(tmp_path / "rollout.py"), envs=4, video_source="sensor:cam", every_versions=50, video_length=120
        )
    assert not list(queue.iterdir())  # nothing was published
