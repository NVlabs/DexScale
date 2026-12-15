# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Dormant clip recorder: cadence rule, on-demand requests, record summary, W&B ref, routes."""

import argparse
import json
from unittest.mock import Mock, patch

import pytest

from dex_scale.runners import eval_ctl
from dex_scale.utils import eval_records
from dex_scale.utils.eval_wandb import wandb_run_ref
from dex_scale.utils.record_requests import (
    clip_due,
    pending_requests,
    requests_dir,
    take_record_request,
    write_record_request,
)


@pytest.mark.parametrize(
    "version,last,every,due",
    [
        (0, None, 100, True),  # first attach records immediately
        (50, 0, 100, False),
        (100, 0, 100, True),
        (199, 100, 100, False),
        (250, 100, 100, True),
    ],
)
def test_clip_due(version, last, every, due):
    assert clip_due(version, last, every) is due


def test_requests_are_consumed_oldest_first(tmp_path):
    assert take_record_request(tmp_path) is None
    assert pending_requests(tmp_path) == 0
    first = write_record_request(tmp_path, video_length=120, note="a")
    second = write_record_request(tmp_path)
    assert first.parent == requests_dir(tmp_path)
    assert pending_requests(tmp_path) == 2
    taken = take_record_request(tmp_path)
    assert taken["request_file"] == first.name and taken["video_length"] == 120 and taken["note"] == "a"
    assert not first.exists()
    assert take_record_request(tmp_path)["request_file"] == second.name
    assert take_record_request(tmp_path) is None


def test_request_rejects_non_positive_length(tmp_path):
    with pytest.raises(ValueError, match="video_length"):
        write_record_request(tmp_path, video_length=0)


def test_summary_keeps_headline_from_evaluations_and_clips_from_recorder(tmp_path):
    eval_records.append_eval_record(
        tmp_path,
        {
            "record_id": "iter100",
            "kind": "evaluation",
            "iteration": 100,
            "status": "ok",
            "success_rate": 0.5,
            "ep_rew_mean": 1.0,
            "clips": [],
            "success_key": "s",
        },
    )
    eval_records.append_eval_record(
        tmp_path,
        {
            "record_id": "clip_v120",
            "kind": "clip",
            "iteration": None,
            "policy_version": 120,
            "status": "ok",
            "success_rate": None,
            "ep_rew_mean": 0.2,
            "clips": ["clip_v120_0000.mp4"],
            "timestamp": 5.0,
        },
    )
    summary = eval_records.eval_summary(tmp_path)
    assert summary["latest"]["record_id"] == "iter100"  # a clip never replaces the headline
    assert summary["count"] == 1 and summary["clip_count"] == 1
    assert [h["record_id"] for h in summary["history"]] == ["iter100"]
    assert summary["clips"] == ["clip_v120_0000.mp4"]
    assert summary["latest_clip"] == {"record_id": "clip_v120", "policy_version": 120, "timestamp": 5.0}


def test_summary_with_only_clips_uses_the_clip_as_latest(tmp_path):
    eval_records.append_eval_record(
        tmp_path,
        {
            "record_id": "clip_v1",
            "kind": "clip",
            "policy_version": 1,
            "status": "ok",
            "clips": ["c.mp4"],
        },
    )
    summary = eval_records.eval_summary(tmp_path)
    assert summary["latest"] is None and summary["count"] == 0 and summary["clips"] == ["c.mp4"]


def test_wandb_run_ref_parses_learner_url(tmp_path):
    assert wandb_run_ref(tmp_path) is None
    (tmp_path / "wandb_url.txt").write_text("https://wandb.ai/example-entity/dex_rl/runs/abc123\n")
    assert wandb_run_ref(tmp_path) == ("example-entity", "dex_rl", "abc123")
    (tmp_path / "wandb_url.txt").write_text("not a url")
    with pytest.raises(ValueError, match="unrecognized"):
        wandb_run_ref(tmp_path)


def test_eval_ctl_record_writes_a_request(tmp_path, capsys):
    state_path = tmp_path / "orchestrator.json"
    state_path.write_text(json.dumps({"learner_name": "dex_rl_ppo"}))
    parser = argparse.ArgumentParser()
    eval_ctl.add_arguments(parser)
    args = parser.parse_args(
        [
            "record",
            "--experiment_name",
            "exp",
            "--state_file",
            str(state_path),
            "--video_length",
            "90",
            "--note",
            "before adr bump",
        ]
    )
    assert eval_ctl.run(args) == 0
    assert "Clip requested" in capsys.readouterr().out
    request = take_record_request(tmp_path)
    assert request["video_length"] == 90 and request["note"] == "before adr bump"


def test_server_record_route_queues_request(tmp_path):
    pytest.importorskip("flask")
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    server = Mock()
    server.list_scripts.return_value = []
    api = DexScaleServerHTTPAPI(server, host="127.0.0.1", port=19997)
    api.app.testing = True
    client = api.app.test_client()
    run_dir = tmp_path / "logs" / "experiments" / "exp_run"
    run_dir.mkdir(parents=True)
    (run_dir / "orchestrator.json").write_text("{}")
    with patch("dex_scale.utils.orchestrator_state.state_file", return_value=run_dir / "orchestrator.json"):
        ok = client.post("/experiments/exp/record", json={"video_length": 60})
        bad = client.post("/experiments/exp/record", json={"video_length": -1})
    assert ok.status_code == 200 and ok.get_json()["status"] == "success"
    assert take_record_request(run_dir)["video_length"] == 60
    assert bad.status_code == 400
    with patch("dex_scale.utils.orchestrator_state.state_file", return_value=tmp_path / "none" / "orchestrator.json"):
        assert client.post("/experiments/nope/record", json={}).status_code == 404


def test_dashboard_record_clip_forwards_to_server():
    pytest.importorskip("flask")
    from dex_scale.cluster.commands.web_dashboard import create_web_dashboard_app

    app = create_web_dashboard_app(["localhost:9000"])
    app.testing = True
    client = app.test_client()
    with patch("dex_scale.cluster.commands.web_dashboard.DexScaleClient") as MockClient:
        MockClient.return_value.record_clip.return_value = {"status": "success", "request_file": "r.json"}
        resp = client.post(
            "/api/record_clip", json={"server": "localhost:9000", "experiment_name": "exp", "video_length": 45}
        )
    assert resp.status_code == 200 and resp.get_json()["request_file"] == "r.json"
    MockClient.return_value.record_clip.assert_called_once_with("exp", {"video_length": 45})
    assert client.post("/api/record_clip", json={"server": "localhost:9000"}).status_code == 400
    html = client.get("/").get_data(as_text=True)
    assert "recordClip(" in html and "Record clip" in html


def test_failed_request_is_parked_with_its_error(tmp_path):
    from dex_scale.utils.record_requests import (
        park_failed_request,
        pending_requests,
        take_record_request,
        write_record_request,
    )

    write_record_request(tmp_path, video_length=60, note="ops")
    request = take_record_request(tmp_path)
    parked = park_failed_request(tmp_path, request, RuntimeError("encoder died"))
    assert parked.parent.name == "failed" and parked.name == request["request_file"]
    body = json.loads(parked.read_text())
    assert body["video_length"] == 60 and body["note"] == "ops" and "encoder died" in body["error"]
    assert pending_requests(tmp_path) == 0  # parked requests are not retried
