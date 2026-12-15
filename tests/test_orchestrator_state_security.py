"""Experiment names cannot select state outside the run directory boundary."""

import os
from unittest.mock import Mock

import pytest

from dex_scale.utils.orchestrator_state import state_file


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr("dex_scale.utils.paths.project_root", lambda: tmp_path)
    (tmp_path / "logs" / "experiments").mkdir(parents=True)
    return tmp_path


@pytest.mark.parametrize("name", ["", ".", "..", "../other", "/tmp/other", "a/b", "a\\b", "x\0y"])
def test_rejects_path_names(project, name):
    with pytest.raises(ValueError, match="experiment name"):
        state_file(name)


def test_names_are_literal_not_glob_patterns(project):
    other = project / "logs/experiments/run_abc_001/orchestrator.json"
    other.parent.mkdir()
    other.write_text("{}")
    assert state_file("run_*") == project / "logs/experiments/run_*/orchestrator.json"


@pytest.mark.parametrize("match_prefix", [False, True])
def test_rejects_run_symlink_escape(project, match_prefix):
    outside = project / "outside"
    outside.mkdir()
    (outside / "orchestrator.json").write_text("{}")
    (project / "logs/experiments" / ("run_001" if match_prefix else "run")).symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        state_file("run")


def test_rejects_state_file_symlink_escape(project):
    outside = project / "outside.json"
    outside.write_text("{}")
    run = project / "logs/experiments/run"
    run.mkdir()
    (run / "orchestrator.json").symlink_to(outside)
    with pytest.raises(ValueError, match="outside"):
        state_file("run")


def test_exact_and_newest_prefix_keep_supported_names_with_spaces(project):
    runs = project / "logs/experiments"
    for name, stamp in [("my run_001", 100), ("my run_002", 200)]:
        path = runs / name / "orchestrator.json"
        path.parent.mkdir()
        path.write_text("{}")
        os.utime(path, (stamp, stamp))
    assert state_file("my run") == runs / "my run_002/orchestrator.json"
    exact = runs / "my run/orchestrator.json"
    exact.parent.mkdir()
    exact.write_text("{}")
    assert state_file("my run") == exact


def test_record_route_cannot_write_into_parent_of_experiments(project):
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    (project / "logs/orchestrator.json").write_text("{}")
    server = Mock()
    server.list_scripts.return_value = []
    api = DexScaleServerHTTPAPI(server, host="127.0.0.1", port=19997)
    api.app.testing = True
    response = api.app.test_client().post("/experiments/../record", json={"note": "must stay inside run"})
    assert response.status_code == 400
    assert not (project / "logs/eval/record_requests").exists()


def test_path_like_note_stays_in_json_content(project):
    import json

    from dex_scale.utils.record_requests import write_record_request

    note = "../../outside.json"
    run = project / "logs/experiments/run"
    path = write_record_request(run, note=note)
    assert path.parent == run / "eval/record_requests"
    assert path.suffix == ".json"
    assert json.loads(path.read_text())["note"] == note
    assert not (project / "outside.json").exists()


@pytest.mark.parametrize("match_prefix", [False, True])
def test_rejects_run_symlink_to_another_experiment(project, match_prefix):
    runs = project / "logs/experiments"
    other = runs / "other"
    other.mkdir()
    (other / "orchestrator.json").write_text("{}")
    (runs / ("victim_001" if match_prefix else "victim")).symlink_to(other)
    with pytest.raises(ValueError, match="run directory"):
        state_file("victim")


def test_record_route_cannot_write_into_another_experiment(project):
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    runs = project / "logs/experiments"
    other = runs / "other"
    other.mkdir()
    (other / "orchestrator.json").write_text("{}")
    (runs / "victim").symlink_to(other)
    server = Mock()
    server.list_scripts.return_value = []
    api = DexScaleServerHTTPAPI(server, host="127.0.0.1", port=19997)
    api.app.testing = True
    response = api.app.test_client().post("/experiments/victim/record", json={"note": "wrong run"})
    assert response.status_code == 400
    assert not (other / "eval/record_requests").exists()


@pytest.mark.parametrize("redirect", ["eval", "eval/record_requests"])
def test_record_route_rejects_symlinked_request_directories(project, redirect):
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    runs = project / "logs/experiments"
    run = runs / "victim"
    run.mkdir()
    (run / "orchestrator.json").write_text("{}")
    other = runs / "other"
    other.mkdir()
    link = run / redirect
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(other, target_is_directory=True)
    server = Mock()
    server.list_scripts.return_value = []
    api = DexScaleServerHTTPAPI(server, host="127.0.0.1", port=0)
    api.app.testing = True
    response = api.app.test_client().post("/experiments/victim/record", json={"note": "wrong run"})
    assert response.status_code == 400
    assert not list(other.iterdir())
