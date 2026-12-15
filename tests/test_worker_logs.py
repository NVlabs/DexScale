"""Worker diagnostics remain bounded and accessible without OSMO logs."""

import io
import json

import pytest


def test_worker_output_is_teeed_rotated_and_read_in_order(tmp_path):
    from dex_scale.utils.worker_logs import capture_stream, tail_worker_log

    data = b"".join(f"line {i:03}\n".encode() for i in range(80))
    console = io.StringIO()
    capture_stream(io.BytesIO(data), tmp_path / "gpu0_worker0.stdout.log", console, max_bytes=100)
    assert console.getvalue() == data.decode()
    files = list(tmp_path.iterdir())
    assert len(files) == 3
    assert all(p.stat().st_size <= 110 for p in files)
    assert tail_worker_log(tmp_path, 0, 0, "stdout", 12)[-1] == "line 079"
    assert len(tail_worker_log(tmp_path, 0, 0, "stdout", 12)) == 12
    with pytest.raises(ValueError):
        tail_worker_log(tmp_path, 0, 0, "../../secret", 10)


def test_experiment_worker_logs_use_saved_slots_after_completion(tmp_path):
    from dex_scale.utils.worker_logs import experiment_worker_logs

    logs = tmp_path / "logs"
    state = logs / "experiments" / "probe" / "orchestrator.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"rollouts": [{"gpu": "cuda:1", "worker_index": 0}]}))
    workers = logs / "workers"
    workers.mkdir()
    (workers / "gpu1_worker0.stdout.log").write_text("reload hash abc\nadopted retained simulation\n")
    result = experiment_worker_logs(logs, "probe_rank2", worker_directory=workers, tail=10, stream="stdout")
    assert result[0]["slot"] == "1:0"
    assert "reload hash abc" in result[0]["lines"]
    with pytest.raises(ValueError):
        experiment_worker_logs(logs, "../probe", worker_directory=workers, tail=10, stream="stdout")


def test_worker_logs_endpoint_and_cli(tmp_path, monkeypatch, capsys):
    from types import SimpleNamespace

    from dex_scale.cluster.commands import logs
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    state = tmp_path / "logs/experiments/probe/orchestrator.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"rollouts": [{"gpu": "cuda:0", "worker_index": 1}]}))
    path = tmp_path / "logs/workers/gpu0_worker1.stdout.log"
    path.parent.mkdir(parents=True)
    path.write_text("Reloaded task modules: hash\nadopted retained simulation\n")
    monkeypatch.chdir(tmp_path)
    http = DexScaleServerHTTPAPI(
        SimpleNamespace(worker_pool=SimpleNamespace(log_directory=path.parent)), port=0
    ).app.test_client()
    response = http.get("/scripts/probe/worker_logs?tail=2&stream=stdout")
    assert response.status_code == 200
    assert http.get("/scripts/probe/worker_logs?stream=invalid").status_code == 400
    client = SimpleNamespace(
        list_scripts=lambda: {"scripts": []},
        script_logs=lambda *a, **k: {"lines": []},
        worker_logs=lambda *a, **k: response.get_json(),
        server_state=lambda: {"active_jobs": []},
    )
    monkeypatch.setattr(logs, "DexScaleClient", lambda *a, **k: client)
    logs.run_logs("probe", ["node"], workers=True)
    out = capsys.readouterr().out
    assert "Worker 0:1" in out and "Reloaded task modules: hash" in out
