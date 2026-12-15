"""Script log requests stay inside the script log directory."""

from unittest.mock import Mock

import pytest

from dex_scale.server.http_api import DexScaleServerHTTPAPI


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return DexScaleServerHTTPAPI(Mock(), port=0).app.test_client()


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@pytest.mark.parametrize("name", ["probe", "training run"])
def test_script_logs_preserve_stream_and_tail(client, tmp_path, stream, name):
    directory = tmp_path / "logs/scripts"
    directory.mkdir(parents=True)
    (directory / f"{name}.{stream}.log").write_text("first\nsecond\n")
    response = client.get(f"/scripts/{name}/logs", query_string={"stream": stream, "tail": 1})
    assert response.status_code == 200
    assert response.get_json()["lines"] == ["second"]


def test_script_logs_reject_stream_path_traversal(client, tmp_path):
    (tmp_path / "logs/scripts/probe.stdout").mkdir(parents=True)
    (tmp_path / "logs/private.log").write_text("outside scripts\n")
    response = client.get("/scripts/probe/logs", query_string={"stream": "stdout/../../private"})
    assert response.status_code == 400
    assert b"outside scripts" not in response.data


@pytest.mark.parametrize("name", ["..", ".", r"..\private"])
def test_script_logs_reject_invalid_names(client, name):
    assert client.get(f"/scripts/{name}/logs").status_code == 400


def test_script_logs_reject_symlink_outside_log_directory(client, tmp_path):
    directory = tmp_path / "logs/scripts"
    directory.mkdir(parents=True)
    outside = tmp_path / "private.log"
    outside.write_text("outside scripts\n")
    (directory / "probe.stdout.log").symlink_to(outside)
    response = client.get("/scripts/probe/logs")
    assert response.status_code == 400
    assert b"outside scripts" not in response.data
