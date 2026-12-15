# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""The dashboard's Tasks tab: per-task aggregation of configs, policies, runs and evals, plus launch."""

from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("flask")

from flask.testing import FlaskClient  # noqa: E402

from dex_scale.cli import build_parser  # noqa: E402
from dex_scale.cluster.commands import web_dashboard  # noqa: E402

HISTORY = [
    {
        "run_name": "cartpole_a",
        "experiment_name": "cartpole_sync",
        "tasks": ["Isaac-Cartpole-v0"],
        "mtime": 100.0,
        "active": False,
        "wandb_url": "https://wandb/x",
        "evaluation": {"latest": {"success_rate": 0.75, "iteration": 40, "timestamp": 90.0}},
    },
    {"run_name": "ant_old", "experiment_name": "ant_async", "tasks": [], "mtime": 50.0, "active": True},
]
JOBS = [{"run_name": "ant_old", "task_rollout_counts": {"Isaac-Ant-v0": 2}}]


def _write_experiment(dir_, stem, body):
    (dir_ / f"{stem}.py").write_text(body)


@pytest.fixture
def client(tmp_path, monkeypatch):
    root = tmp_path
    # The policy library is a per-machine directory, not part of the checkout.
    monkeypatch.setenv("DEX_SCALE_POLICY_LIBRARY", str(root / "policy_library"))
    exp = root / "experiments" / "configs"
    exp.mkdir(parents=True)
    lib = root / "policy_library" / "Isaac-Ant-v0"
    lib.mkdir(parents=True)
    (lib / "ant_best.yaml").write_text(
        "name: ant_best\ntask: Isaac-Ant-v0\ncheckpoint: wandb:e/p/r\nmetrics:\n  Best/eval_score: 17.4\n"
    )
    _write_experiment(
        exp,
        "ant_async",
        "from dex_scale.cluster.config import ExperimentConfig, NodeConfig\n"
        "config = ExperimentConfig(name='ant_async', tasks=['Isaac-Ant-v0'], learner='dex_rl_ppo', rollout='dex_rl_ppo',\n"
        "    per_node=[NodeConfig(rollout_gpus=['cuda:0'], learner_gpus=['cuda:1'], envs_per_rollout=512,\n"
        "        replay_buffer=dict(capacity_slots=512), learner_batch_slots=512)])\n",
    )
    _write_experiment(exp, "broken", "raise SystemExit('bad config')\n")
    (root / "scripts" / "workflows").mkdir(parents=True)
    (root / "scripts" / "workflows" / "register_ant.py").write_text("gym.register('Isaac-Ant-v0')\n")
    app = web_dashboard.create_web_dashboard_app(["localhost:9000"], repo_root=root)
    app.testing = True
    yield app.test_client(), root


def _patch_servers():
    return patch(
        "requests.get",
        side_effect=lambda url, timeout: _Resp(url),
    )


class _Resp:
    ok = True

    def __init__(self, url):
        self.url = url

    def json(self):
        if self.url.endswith("/server/state"):
            return {"active_jobs": JOBS}
        if self.url.endswith("/server/orchestrator_history"):
            return {"entries": HISTORY}
        return {}


def test_tasks_aggregates_configs_policies_runs_and_evals(client):
    c, _ = client
    with _patch_servers():
        d = c.get("/api/tasks?fresh=1").get_json()
    by_task = {t["task"]: t for t in d["tasks"]}
    assert set(by_task) == {"Isaac-Ant-v0", "Isaac-Cartpole-v0"}
    ant = by_task["Isaac-Ant-v0"]
    assert [e["name"] for e in ant["experiments"]] == ["ant_async"]
    assert ant["experiments"][0]["total_envs"] == 512 and ant["experiments"][0]["nodes"] == 1
    assert ant["policies"][0]["name"] == "ant_best" and ant["policies"][0]["metrics"]["Best/eval_score"] == 17.4
    assert ant["runs"] == {
        "total": 1,
        "active": 1,
        "last_mtime": 50.0,
        "recent": [
            {"run_name": "ant_old", "server": "localhost:9000", "wandb_url": None, "active": True, "mtime": 50.0}
        ],
    }
    assert ant["registered_by"] == ["scripts/workflows/register_ant.py"]
    cart = by_task["Isaac-Cartpole-v0"]
    assert cart["latest_eval"] == {"success_rate": 0.75, "iteration": 40, "timestamp": 90.0, "run_name": "cartpole_a"}
    assert cart["experiments"] == [] and cart["runs"]["total"] == 1
    assert d["experiment_count"] == 2  # the broken config is counted and reported, not fatal


def test_broken_experiment_config_is_reported_not_fatal(client):
    c, root = client
    with _patch_servers():
        d = c.get("/api/tasks?fresh=1").get_json()
    broken = web_dashboard.load_experiment_summary(root / "experiments" / "configs" / "broken.py", root)
    assert broken["error"] == "SystemExit: bad config" and broken["path"] == "experiments/configs/broken.py"
    assert d["experiment_count"] == 2


def test_tasks_response_is_cached_until_fresh(client):
    c, _ = client
    with _patch_servers() as get:
        c.get("/api/tasks?fresh=1")
        calls = get.call_count
        cached = c.get("/api/tasks").get_json()
        assert get.call_count == calls and "cached_age_s" in cached
        c.get("/api/tasks?fresh=1")
        assert get.call_count == 2 * calls


@pytest.mark.parametrize(
    "overrides",
    [
        [],
        ["name=ant_8000"],
        ["wandb.entity=example-team", "name=ant_8000", "wandb.project=project with spaces"],
        ["name=ant_8000", "wandb.project=project with spaces", "wandb.entity=example-team"],
    ],
)
def test_launch_runs_dex_scale_launch_detached(client: tuple[FlaskClient, Path], overrides: list[str]) -> None:
    c, root = client
    with patch("subprocess.Popen") as popen:
        popen.return_value.pid = 777
        d = c.post(
            "/api/launch",
            json={
                "config": "experiments/configs/ant_async.py",
                "servers": ["localhost:9000"],
                "set": overrides,
                "rollout_stage": "reuse",
            },
        ).get_json()
    assert d["status"] == "success" and d["pid"] == 777
    cmd = popen.call_args.args[0]
    assert cmd[1:4] == ["-m", "dex_scale", "launch"]
    assert cmd[4] == str(root / "experiments" / "configs" / "ant_async.py")
    assert cmd[cmd.index("--servers") + 1] == "localhost:9000"
    args = build_parser().parse_args(cmd[3:])
    assert args.set == (overrides or None)
    assert cmd[cmd.index("--rollout_stage") + 1] == "reuse"
    assert popen.call_args.kwargs["start_new_session"] is True
    assert (root / d["log"]).read_text().startswith("$ ")


def test_launch_rejects_bad_inputs(client):
    c, _ = client
    assert c.post("/api/launch", json={"config": "experiments/configs/ant_async.py"}).status_code == 400
    r = c.post("/api/launch", json={"config": "../../etc/passwd", "servers": ["localhost:9000"]})
    assert r.status_code == 400 and "experiments/configs" in r.get_json()["message"]
    r = c.post(
        "/api/launch",
        json={"config": "experiments/configs/ant_async.py", "servers": ["localhost:9000"], "set": ["novalue"]},
    )
    assert r.status_code == 400 and "key=value" in r.get_json()["message"]


def test_tasks_tab_replaces_the_placeholder():
    html = web_dashboard._HTML
    assert "Coming Soon" not in html and "Task Registry" not in html
    assert 'id="tab-tasks"' in html and "/api/tasks" in html and "/api/launch" in html
    assert "playFromLibrary(" in html and 'id="nav-tab-evaluation"' in html
