# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""`dex_scale osmo consolidate` and the dashboard button: one pass that prunes, repairs, registers and reconnects."""

from unittest.mock import patch

import pytest

from dex_scale.cluster.commands import osmo


def _fake_capture(outputs):
    def capture(*args):
        return outputs[args[0]]

    return capture


def test_consolidate_runs_the_three_steps_and_summarises():
    outputs = {
        "reconcile": (
            1,
            "GHOST        localhost:8012 wf-a/t0 — pruned\nDOWN         localhost:8020 wf-b/t1 tunnel died\n1 disagreement(s) remain.",
        ),
        "refresh": (0, "UNREGISTERED localhost:8033 wf-c/t0 — added"),
        "start": (0, "Starting 1 port forward(s)..."),
    }
    with patch.object(osmo, "_capture_script", side_effect=_fake_capture(outputs)) as cap:
        result = osmo.run_osmo_consolidate()
    assert [c.args for c in cap.call_args_list] == [("reconcile", "--fix", "--prune"), ("refresh",), ("start",)]
    assert result["ok"] is True  # reconcile's rc 1 was only the DOWN row that start repairs
    assert result["summary"] == {"pruned": 1, "fixed": 0, "added": 1, "restarted": 1}


def test_consolidate_stops_at_a_failed_step():
    outputs = {
        "reconcile": (0, "Registry agrees with 3 live tunnel(s)."),
        "refresh": (2, "osmo: not logged in"),
        "start": (0, ""),
    }
    with patch.object(osmo, "_capture_script", side_effect=_fake_capture(outputs)):
        result = osmo.run_osmo_consolidate()
    assert result["ok"] is False and [s["name"] for s in result["steps"]] == ["reconcile", "refresh"]
    assert result["steps"][1]["failed"] is True


def test_dashboard_consolidate_route_reports_discovery_mode():
    pytest.importorskip("flask")
    from dex_scale.cluster.commands import web_dashboard

    fake = {"ok": True, "steps": [], "summary": {"pruned": 2, "fixed": 0, "added": 1, "restarted": 0}}
    app = web_dashboard.create_web_dashboard_app(["localhost:9000"])
    app.testing = True
    with patch.object(osmo, "run_osmo_consolidate", return_value=dict(fake)):
        body = app.test_client().post("/api/osmo/consolidate").get_json()
    assert body["status"] == "success" and body["summary"]["pruned"] == 2 and body["discovery"] is False
    following = web_dashboard.create_web_dashboard_app([], discover=lambda: [])
    following.testing = True
    with patch.object(osmo, "run_osmo_consolidate", return_value=dict(fake)):
        assert following.test_client().post("/api/osmo/consolidate").get_json()["discovery"] is True
    assert "consolidateServers(" in app.test_client().get("/").get_data(as_text=True)


def test_consolidate_cli_dispatches_the_parsed_subcommand(monkeypatch):
    import sys

    from dex_scale.cli import main

    monkeypatch.setattr(sys, "argv", ["dex_scale", "osmo", "consolidate"])
    result = {"ok": True, "steps": [], "summary": {"pruned": 0, "fixed": 0, "added": 0, "restarted": 0}}
    with patch.object(osmo, "run_osmo_consolidate", return_value=result) as run:
        with pytest.raises(SystemExit) as exit_info:
            main()
    assert exit_info.value.code == 0
    run.assert_called_once_with()
