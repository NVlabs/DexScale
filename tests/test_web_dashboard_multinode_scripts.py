# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""A node without the orchestrator record folds its learner-rank scripts into the run, not eight jobs."""

import pytest

pytest.importorskip("flask")

from dex_scale.cluster.commands import web_dashboard  # noqa: E402

RUN = "h2mc_reach_c10s2_8gpu_yaml_20261013_211148"


def test_script_runs_groups_rank_scripts_by_run():
    names = [f"{RUN}_learner-2-{r}" for r in range(8)] + ["other_run_rank3", "standalone_probe"]
    assert web_dashboard.script_runs(names) == [
        {"run_name": RUN, "scripts": 8},
        {"run_name": "other_run", "scripts": 1},
        {"run_name": "standalone_probe", "scripts": 1},
    ]


class _Client:
    states = {}

    def __init__(self, server, timeout=None):
        self.server = server

    def server_state(self):
        return dict(self.states[self.server])


def test_status_reports_script_runs_per_server(monkeypatch):
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    _Client.states = {
        "localhost:8047": {
            "status": "ok",
            "active_jobs": [{"run_name": RUN, "experiment_name": RUN, "metrics": {"reward": 1.0}}],
        },
        "localhost:8037": {
            "status": "ok",
            "active_jobs": [],
            "running_scripts": [f"{RUN}_learner-2-{r}" for r in range(8)],
        },
    }
    monkeypatch.setattr(web_dashboard, "DexScaleClient", _Client)
    app = web_dashboard.create_web_dashboard_app(["localhost:8047", "localhost:8037"])
    app.testing = True
    body = app.test_client().get("/api/cluster_status").get_json()
    by_server = {s["server"]: s for s in body["servers"]}
    assert by_server["localhost:8037"]["script_runs"] == [{"run_name": RUN, "scripts": 8}]
    assert by_server["localhost:8047"]["jobs"][0]["run_name"] == RUN
    html = app.test_client().get("/").get_data(as_text=True)
    assert "s.script_runs.forEach" in html and "s.scripts.forEach(n=>" not in html
