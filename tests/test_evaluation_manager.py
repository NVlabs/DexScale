# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Cadence, worker selection and submission of the evaluation service (no DexScaleServer)."""

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from dex_scale.orchestration import evaluation_manager as em
from dex_scale.orchestration.evaluation_manager import (
    EvaluationManager,
    EvaluationSettings,
    build_eval_args,
    choose_worker,
    submit_eval_script,
    submit_for_experiment,
    video_source_needs_kit,
)
from dex_scale.utils import eval_records


def _worker(pid, gpu, status="idle", cameras=False, port=None):
    return {
        "pid": pid,
        "gpu_pool": str(gpu),
        "status": status,
        "kit_cameras_enabled": cameras,
        "port": port,
        "script_dir": f"/tmp/w{pid}",
    }


def _checkpoint(run_dir: Path, update: int, age_s: float = 0.0) -> str:
    nn = run_dir / "nn"
    nn.mkdir(exist_ok=True)
    path = nn / f"last_run_ep_{update}_rew_1.0.pth"
    path.write_bytes(b"x")
    stamp = time.time() - age_s
    os.utime(path, (stamp, stamp))
    return str(path)


# ---------------------------------------------------------------- settings


class TestSettings:
    def test_defaults_roundtrip_json(self):
        s = EvaluationSettings()
        assert EvaluationSettings.from_json(s.to_json()) == s

    @pytest.mark.parametrize("field", ["every_checkpoints", "num_envs", "num_episodes", "video_length"])
    def test_non_positive_ints_are_refused(self, field):
        with pytest.raises(ValueError, match=field):
            EvaluationSettings(**{field: 0})

    def test_video_source_must_be_an_isaac_lab_source(self):
        with pytest.raises(ValueError, match="video_source"):
            EvaluationSettings(video_source="rgb_array")
        assert EvaluationSettings(video_source="sensor:tiled_camera:depth").video_source

    def test_replace_ignores_none_overrides(self):
        s = EvaluationSettings(num_episodes=10).replace(num_episodes=None, gpu="cuda:3")
        assert s.num_episodes == 10 and s.gpu == "cuda:3"


@pytest.mark.parametrize(
    "source,needs",
    [
        (None, False),
        ("visualizer", True),
        ("visualizer:kit", True),
        ("visualizer:kit:streaming_view", True),
        ("visualizer:newton", False),
        ("visualizer:newton_rtx", False),
        ("sensor:cam", True),
        ("sensor:cam:depth", True),
    ],
)
def test_video_source_needs_kit(source, needs):
    assert video_source_needs_kit(source) is needs


# ---------------------------------------------------------------- worker choice


class TestChooseWorker:
    def test_only_idle_workers(self):
        workers = [_worker(1, 0, status="busy"), _worker(2, 1)]
        assert choose_worker(workers, settings=EvaluationSettings(), learner_gpus=[])["pid"] == 2

    def test_prefers_a_non_learner_gpu(self):
        workers = [_worker(1, 1), _worker(2, 2)]
        chosen = choose_worker(workers, settings=EvaluationSettings(), learner_gpus=["cuda:1"])
        assert chosen["pid"] == 2

    def test_gpu_pin_wins(self):
        workers = [_worker(1, 1), _worker(2, 2)]
        chosen = choose_worker(workers, settings=EvaluationSettings(gpu="cuda:1"), learner_gpus=["cuda:1"])
        assert chosen["pid"] == 1

    def test_kit_video_requires_camera_capable_worker(self):
        workers = [_worker(1, 0, cameras=False), _worker(2, 1, cameras=True)]
        settings = EvaluationSettings(video_source="visualizer:kit")
        assert choose_worker(workers, settings=settings, learner_gpus=[])["pid"] == 2
        assert choose_worker(workers[:1], settings=settings, learner_gpus=[]) is None

    def test_newton_visualizer_needs_no_kit_cameras(self):
        workers = [_worker(1, 0, cameras=False)]
        settings = EvaluationSettings(video_source="visualizer:newton")
        assert choose_worker(workers, settings=settings, learner_gpus=[])["pid"] == 1


# ---------------------------------------------------------------- args


def test_build_eval_args_encodes_every_setting():
    settings = EvaluationSettings(
        num_envs=16,
        num_episodes=8,
        video_source="visualizer:kit",
        video_length=120,
        success_key="in_success_region",
        wandb=False,
    )
    args = build_eval_args(
        run_dir="/r",
        checkpoint="/r/nn/c.pth",
        task="T",
        learner="dex_rl_ppo",
        device="cuda:2",
        settings=settings,
        setup_scripts=["a.py", "b.py"],
        record_id="iter5_x",
        worker_id=77,
    )
    assert "--no_wandb" in args
    paired = [a for a in args if a != "--no_wandb"]
    pairs = dict(zip(paired[::2], paired[1::2], strict=True))
    assert pairs["--run_dir"] == "/r" and pairs["--checkpoint"] == "/r/nn/c.pth"
    assert pairs["--task"] == "T" and pairs["--device"] == "cuda:2"
    assert pairs["--num_envs"] == "16" and pairs["--num_episodes"] == "8"
    assert pairs["--video_source"] == "visualizer:kit" and pairs["--video_length"] == "120"
    assert pairs["--success_key"] == "in_success_region" and pairs["--record_id"] == "iter5_x"
    assert pairs["--worker_id"] == "77"
    assert args.count("--setup_script") == 2


def test_build_eval_args_refuses_non_dex_rl_agent():
    with pytest.raises(ValueError, match="dex_rl"):
        build_eval_args(
            run_dir="/r",
            checkpoint="c",
            task="T",
            learner="custom_learner",
            device="cuda:0",
            settings=EvaluationSettings(),
            setup_scripts=None,
            record_id="x",
        )


def test_filesystem_submission_publishes_marked_script_with_args(tmp_path):
    worker = _worker(9, 0)
    worker["script_dir"] = str(tmp_path)
    submit_eval_script(worker, ["--task", "T"], "eval_request_9.py", enable_http=False)
    published = list(tmp_path.glob("eval_request_9*.py"))
    assert len(published) == 1
    text = published[0].read_text()
    assert text.startswith("# __CREATE_NEW_STAGE__\n")
    assert "sys.argv.extend" in text and "'--task', 'T'" in text


def test_http_submission_failure_is_loud():
    worker = _worker(9, 0, port=5555)
    with patch("dex_scale.utils.worker_requests.post_json", return_value={"status": "error", "message": "busy"}):
        with pytest.raises(RuntimeError, match="busy"):
            submit_eval_script(worker, ["--task", "T"], "eval_request_9.py", enable_http=True)


# ---------------------------------------------------------------- cadence


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def _manager(run_dir, settings, workers, clock, submissions):
    return EvaluationManager(
        settings,
        run_dir=str(run_dir),
        task="Isaac-Ant-Direct",
        learner="dex_rl_ppo",
        learner_gpus=["cuda:1"],
        setup_scripts=None,
        enable_http=True,
        dex_server_port=9000,
        discover=lambda: workers,
        submit=lambda worker, args, name: submissions.append((worker, args, name)),
        now=clock,
    )


def test_poll_submits_every_kth_new_checkpoint(tmp_path):
    clock, submissions = FakeClock(), []
    mgr = _manager(tmp_path, EvaluationSettings(every_checkpoints=2), [_worker(1, 2)], clock, submissions)
    assert mgr.poll() is None  # no checkpoint yet
    _checkpoint(tmp_path, 100, age_s=20)
    assert mgr.poll() is None  # 1st checkpoint: cadence not reached
    assert mgr.poll() is None  # same checkpoint again: no-op
    ckpt = _checkpoint(tmp_path, 200)
    result = mgr.poll()  # 2nd checkpoint: submit
    assert result["checkpoint"] == ckpt and result["iteration"] == 200
    assert result["worker"]["pid"] == 1
    assert len(submissions) == 1
    worker, args, name = submissions[0]
    assert name == "eval_request_1.py"
    assert args[args.index("--device") + 1] == "cuda:2"
    assert args[args.index("--checkpoint") + 1] == ckpt
    assert mgr.state()["checkpoints_seen"] == 2


def test_inflight_evaluation_blocks_until_record_or_timeout(tmp_path):
    clock, submissions = FakeClock(), []
    settings = EvaluationSettings(every_checkpoints=1, inflight_timeout_s=600)
    mgr = _manager(tmp_path, settings, [_worker(1, 2)], clock, submissions)
    _checkpoint(tmp_path, 100, age_s=30)
    first = mgr.poll()
    assert first is not None
    _checkpoint(tmp_path, 200, age_s=20)
    assert mgr.poll() is None  # first evaluation still running
    assert len(submissions) == 1
    # An unrelated record (an on-demand evaluation, a recorder clip) does not count as done.
    eval_records.append_eval_record(tmp_path, {"record_id": "eval_ondemand_x", "iteration": 100, "status": "ok"})
    eval_records.append_eval_record(tmp_path, {"record_id": "clip_v3", "kind": "clip", "clips": ["c.mp4"]})
    _checkpoint(tmp_path, 250, age_s=15)
    assert mgr.poll() is None
    # The submitted record lands → the next checkpoint is evaluated.
    eval_records.append_eval_record(tmp_path, {"record_id": first["record_id"], "iteration": 100, "status": "ok"})
    _checkpoint(tmp_path, 300, age_s=10)
    assert mgr.poll()["iteration"] == 300
    assert len(submissions) == 2
    # No record but the timeout elapsed → a stuck evaluator does not stall the schedule.
    _checkpoint(tmp_path, 400)
    assert mgr.poll() is None
    clock.t += 601
    _checkpoint(tmp_path, 500)
    assert mgr.poll()["iteration"] == 500
    assert len(submissions) == 3


def test_poll_survives_no_idle_worker(tmp_path, capsys):
    clock, submissions = FakeClock(), []
    mgr = _manager(tmp_path, EvaluationSettings(), [_worker(1, 2, status="busy")], clock, submissions)
    _checkpoint(tmp_path, 100)
    assert mgr.poll() is None
    assert submissions == []
    assert "no idle worker" in capsys.readouterr().out


def test_submit_without_worker_is_loud(tmp_path):
    mgr = _manager(tmp_path, EvaluationSettings(video_source="visualizer:kit"), [_worker(1, 2)], FakeClock(), [])
    with pytest.raises(RuntimeError, match="enable_cameras"):
        mgr.submit("/x.pth", 1)


# ---------------------------------------------------------------- on-demand entry


def test_submit_for_experiment_merges_authored_settings_and_overrides(tmp_path):
    ckpt = _checkpoint(tmp_path, 700)
    state_path = tmp_path / "orchestrator.json"
    state = {
        "learner_name": "dex_rl_ppo",
        "learner_task": "Isaac-Ant-Direct",
        "learner_gpus": ["cuda:1"],
        "setup_scripts": ["reg.py"],
        "enable_http": True,
        "dex_server_port": 9100,
        "evaluation": {"settings": EvaluationSettings(num_episodes=12, success_key="k").__dict__},
    }
    state_path.write_text(json.dumps(state))
    captured = {}

    def fake_submit(worker, args, name, *, enable_http):
        captured.update(worker=worker, args=args, name=name, enable_http=enable_http)

    with (
        patch.object(em, "discover_workers", return_value=[_worker(4, 3, port=7000)]) as disc,
        patch.object(em, "submit_eval_script", side_effect=fake_submit),
    ):
        result = submit_for_experiment(state, state_path, overrides={"num_envs": 4, "num_episodes": None})

    disc.assert_called_once_with(enable_http=True, dex_server_port=9100)
    assert result["checkpoint"] == ckpt and result["iteration"] == 700
    pairs = dict(zip(captured["args"][::2], captured["args"][1::2], strict=True))
    assert pairs["--num_episodes"] == "12"  # authored
    assert pairs["--num_envs"] == "4"  # override
    assert pairs["--success_key"] == "k"
    assert pairs["--setup_script"] == "reg.py"
    assert captured["enable_http"] is True


def test_submit_for_experiment_without_checkpoint_is_loud(tmp_path):
    state_path = tmp_path / "orchestrator.json"
    state = {"learner_name": "dex_rl_ppo", "learner_task": "T", "enable_http": False}
    with patch.object(em, "discover_workers", return_value=[]):
        with pytest.raises(RuntimeError, match="no periodic checkpoint"):
            submit_for_experiment(state, state_path)


def test_submit_for_experiment_infers_task_from_rollouts_when_unrecorded(tmp_path):
    _checkpoint(tmp_path, 1)
    state_path = tmp_path / "orchestrator.json"
    state = {
        "learner_name": "dex_rl_ppo",
        "enable_http": False,
        "rollouts": [{"task": "Isaac-Ant-Direct"}, {"task": "Isaac-Ant-Direct"}],
    }
    with (
        patch.object(em, "discover_workers", return_value=[_worker(1, 0)]),
        patch.object(em, "submit_eval_script") as sub,
    ):
        submit_for_experiment(state, state_path)
    args = sub.call_args.args[1]
    assert args[args.index("--task") + 1] == "Isaac-Ant-Direct"
