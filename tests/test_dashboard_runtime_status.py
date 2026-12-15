"""Live dashboard facts must retain zero values and never imply stale data is current."""

import json
import shutil
import subprocess
from unittest.mock import Mock, patch

import pytest

from dex_scale.cluster.commands import web_dashboard
from dex_scale.server.http_api import DexScaleServerHTTPAPI
from dex_scale.utils.metrics_utils import write_metrics_file


def test_metrics_preserves_current_finite_adr_without_converting_device_values(tmp_path):
    class DeviceValue:
        def __float__(self):
            raise AssertionError("must not synchronize a device value")

    metrics = {
        "Info/adr_level": 0.0,
        "Info/reach/adr_num_increments": 12,
        "Info/task_2/adr": 3.5,
        "Info/task_3/adr_level": float("nan"),
        "Info/task_4/adr_level": float("inf"),
        "Info/task_5/adr_level": DeviceValue(),
        "Info/task_6/adr_level": True,
        "Info/task_7/adr_level": "9",
        "Info/success_rate": 0.8,
        "Best/adr20": 0.9,
    }
    write_metrics_file(str(tmp_path), "run", 1, 10, metrics)
    path = tmp_path / "run/metrics.json"
    first = json.loads(path.read_text())
    assert first["adr"] == {
        "Info/adr_level": 0.0, "Info/reach/adr_num_increments": 12.0, "Info/task_2/adr": 3.5,
    }
    write_metrics_file(str(tmp_path), "run", 2, 10, {})
    second = json.loads(path.read_text())
    assert second["adr"] == {}
    assert second["start_time"] == first["start_time"]


def test_server_state_reports_loaded_and_disk_revisions_without_an_extra_pool_probe(monkeypatch, tmp_path):
    server = Mock()
    server.get_gpu_layout.return_value = None
    server.list_scripts.return_value = []
    server.get_worker_claims.return_value = {}
    server.get_worker_pool_status.return_value = {"gpu_pools": {}}
    monkeypatch.chdir(tmp_path)
    with patch("dex_scale.server.restart.repo_sha", return_value="loaded123"):
        api = DexScaleServerHTTPAPI(server)
    with patch("dex_scale.server.restart.repo_sha", return_value="disk456"):
        body = api.app.test_client().get("/server/state").get_json()
    assert body["build"] == {"revision": "loaded123", "disk_revision": "disk456"}
    server.get_worker_pool_status.assert_called_once_with()


def test_dashboard_forwards_build_and_adr_in_existing_status_request(monkeypatch):
    build = {"revision": "old", "disk_revision": "new"}
    metrics = {"adr": {"Info/task_0/adr_level": 0.0}, "timestamp": 100.0}
    client = Mock()
    client.server_state.return_value = {"build": build, "active_jobs": [{"run_name": "r", "metrics": metrics}]}
    monkeypatch.setattr(web_dashboard, "DexScaleClient", lambda *a, **kw: client)
    monkeypatch.setattr(web_dashboard, "_load_osmo_port_to_workflow", lambda: {})
    app = web_dashboard.create_web_dashboard_app(["localhost:9000"])
    row = app.test_client().get("/api/cluster_status").get_json()["servers"][0]
    assert row["build"] == build
    assert row["jobs"][0]["metrics"] == metrics
    client.server_state.assert_called_once_with()


def _render(function, argument):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js required for dashboard rendering")
    source = web_dashboard._HTML.split(f"function {function}(", 1)[1].split("\nfunction ", 1)[0]
    js = (
        "function esc(v){return String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('\"','&quot;')}\n"
        + f"function {function}(" + source
        + f"\nprocess.stdout.write({function}({json.dumps(argument)}, 120));"
    )
    return subprocess.run([node], input=js, text=True, capture_output=True, check=True, timeout=10).stdout


def test_adr_card_names_tasks_marks_stale_and_escapes_labels():
    job = {"task_index_map": {"<reach>": 2}, "metrics": {
        "adr": {"Info/task_2/adr_level": 0.0, "Info/grasp/adr_num_increments": 5.5}, "timestamp": 110,
    }}
    fresh = _render("adrSummary", job)
    assert "&lt;reach&gt;" in fresh and "grasp" in fresh and ">0<" in fresh and "5.5" in fresh
    assert "ADR level" in fresh and "ADR increments" in fresh
    assert "stale" not in fresh and "10s ago" in fresh
    job["metrics"]["timestamp"] = 20
    assert "stale" in _render("adrSummary", job)
    del job["metrics"]["timestamp"]
    assert "unknown age" in _render("adrSummary", job)
    assert _render("adrSummary", {"metrics": {"adr": {}}}) == ""


def test_build_card_distinguishes_loaded_and_disk_revisions():
    html = _render("buildSummary", {"revision": "loaded123456789", "disk_revision": "<new>"})
    assert "loaded1234567" in html and "&lt;new&gt;" in html and "checkout changed" in html
    assert "checkout changed" not in _render("buildSummary", {"revision": "same", "disk_revision": "same"})
    assert "unknown" in _render("buildSummary", {})


def test_revision_poll_uses_a_thirty_second_cache(monkeypatch):
    from dex_scale.server.restart import ServerRestart

    clock = [100.0]
    monkeypatch.setattr('dex_scale.server.restart.time.monotonic', lambda: clock[0])
    with patch('dex_scale.server.restart.repo_sha', return_value='loaded'):
        restart = ServerRestart(Mock(), None)
    with patch('dex_scale.server.restart.repo_sha', return_value='disk') as probe:
        assert restart.revisions()['disk_revision'] == 'disk'
        clock[0] += 29
        assert restart.revisions()['disk_revision'] == 'disk'
        assert probe.call_count == 1
        clock[0] += 1
        restart.revisions()
        assert probe.call_count == 2


def test_git_fingerprint_timeout_returns_unknown(tmp_path):
    from dex_scale.utils.build_info import _git

    with patch('dex_scale.utils.build_info.subprocess.run', side_effect=subprocess.TimeoutExpired('git', 2)) as run:
        assert _git(tmp_path, 'diff', 'HEAD') is None
    assert run.call_args.kwargs['timeout'] == 60
    with patch('dex_scale.utils.build_info.subprocess.run', return_value=Mock(returncode=0, stdout=b'head')) as run:
        _git(tmp_path, 'diff', 'HEAD', timeout=2)
    assert run.call_args.kwargs['timeout'] == 2


def test_reward_label_identifies_retained_observations_and_escapes_the_update():
    previous = {"reward": 0.0, "reward_iteration": 4, "iteration": 10, "reward_timestamp": 110}
    html = _render("rewardLabel", previous)
    assert "10s ago" in html and "Last observed at update 4" in html
    previous["reward_iteration"] = "<script>"
    assert "&lt;script&gt;" in _render("rewardLabel", previous)
    assert _render("rewardLabel", {"reward": None}) == "Reward"
    assert "unknown age" in _render("rewardLabel", {"reward": 1.0})


def test_nonfinite_reward_is_visible_instead_of_unknown():
    failed = {'reward': None, 'reward_nonfinite': True,
              'reward_iteration': 4, 'reward_timestamp': 110}
    assert 'Non-finite' in _render('rewardWarning', failed)
    assert 'var(--red)' in _render('rewardWarning', failed)
    assert 'Last observed at update 4' in _render('rewardLabel', failed)
    assert _render('rewardWarning', {'reward': None}) == ''
    assert _render('rewardWarning', {'reward': 0.0, 'reward_nonfinite': False}) == ''
