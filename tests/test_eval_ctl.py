# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale eval run|status`` argument mapping and output (no workers)."""

import argparse
import json
from unittest.mock import patch

from dex_scale.runners import eval_ctl
from dex_scale.utils import eval_records


def _parse(argv):
    parser = argparse.ArgumentParser()
    eval_ctl.add_arguments(parser)
    return parser.parse_args(argv)


def _state_file(tmp_path, **extra):
    path = tmp_path / "orchestrator.json"
    path.write_text(json.dumps({"learner_name": "dex_rl_ppo", "learner_task": "T", **extra}))
    return path


def test_run_maps_flags_to_overrides_and_prints_submission(tmp_path, capsys):
    state_path = _state_file(tmp_path)
    args = _parse(
        [
            "run",
            "--experiment_name",
            "exp",
            "--state_file",
            str(state_path),
            "--num_episodes",
            "8",
            "--video_source",
            "visualizer:kit",
            "--no_wandb",
            "--gpu",
            "cuda:2",
        ]
    )
    result = {"record_id": "iter1_x", "checkpoint": "/r/nn/last_ep_1.pth", "worker": {"pid": 5, "gpu": "2", "port": 1}}
    with patch("dex_scale.orchestration.evaluation_manager.submit_for_experiment", return_value=result) as sub:
        assert eval_ctl.run(args) == 0
    kwargs = sub.call_args.kwargs
    assert kwargs["overrides"]["num_episodes"] == 8
    assert kwargs["overrides"]["video_source"] == "visualizer:kit"
    assert kwargs["overrides"]["wandb"] is False
    assert kwargs["overrides"]["gpu"] == "cuda:2"
    assert kwargs["overrides"]["num_envs"] is None
    assert kwargs["checkpoint"] is None
    out = capsys.readouterr().out
    assert "iter1_x" in out and "worker 5" in out


def test_run_json_output_is_one_document(tmp_path, capsys):
    state_path = _state_file(tmp_path)
    args = _parse(["run", "--experiment_name", "exp", "--state_file", str(state_path), "--json"])
    result = {"record_id": "r", "checkpoint": "c", "worker": {"pid": 1, "gpu": "0", "port": None}}
    with patch("dex_scale.orchestration.evaluation_manager.submit_for_experiment", return_value=result):
        assert eval_ctl.run(args) == 0
    assert json.loads(capsys.readouterr().out.strip()) == result


def test_run_reports_missing_state_with_nonzero_exit(tmp_path, capsys):
    args = _parse(["run", "--experiment_name", "exp", "--state_file", str(tmp_path / "missing.json")])
    assert eval_ctl.run(args) == 1
    assert "orchestrator state not found" in capsys.readouterr().out


def test_run_reports_submission_failure(tmp_path, capsys):
    state_path = _state_file(tmp_path)
    args = _parse(["run", "--experiment_name", "exp", "--state_file", str(state_path)])
    with patch(
        "dex_scale.orchestration.evaluation_manager.submit_for_experiment",
        side_effect=RuntimeError("no idle worker for evaluation"),
    ):
        assert eval_ctl.run(args) == 1
    assert "no idle worker" in capsys.readouterr().out


def test_status_lists_records(tmp_path, capsys):
    state_path = _state_file(tmp_path)
    eval_records.append_eval_record(
        tmp_path,
        {
            "record_id": "iter100_a",
            "iteration": 100,
            "status": "ok",
            "success_rate": 0.25,
            "ep_rew_mean": 12.34,
            "num_episodes": 16,
            "clips": ["iter100_a_0000.mp4"],
        },
    )
    args = _parse(["status", "--experiment_name", "exp", "--state_file", str(state_path)])
    assert eval_ctl.run(args) == 0
    out = capsys.readouterr().out
    assert "0.250" in out and "12.34" in out and "iter100_a" in out

    args = _parse(["status", "--experiment_name", "exp", "--state_file", str(state_path), "--json"])
    assert eval_ctl.run(args) == 0
    assert json.loads(capsys.readouterr().out)[0]["record_id"] == "iter100_a"


def test_status_with_no_records_says_so(tmp_path, capsys):
    state_path = _state_file(tmp_path)
    args = _parse(["status", "--experiment_name", "exp", "--state_file", str(state_path)])
    assert eval_ctl.run(args) == 0
    assert "No evaluations recorded" in capsys.readouterr().out
