"""Safe target discovery and machine-readable lifecycle command outcomes."""

from __future__ import annotations

import json
from pathlib import Path
from threading import Barrier, Lock
from unittest.mock import Mock

import pytest

from dex_scale.cluster.client import DexScaleClientError
from dex_scale.cluster.commands import learner
from dex_scale.lifecycle.learner_config import load_overrides, overrides_digest


def _status(**overrides: str | int | bool | None) -> dict:
    return {"status": "success", "learner": {
        "experiment_name": "ant", "run_name": "ant_123", "orchestrator_pid": 42,
        "learner_pid": 43, "learner_alive": True, "monitor_paused": False, "state": "ready",
        "generation": "allocation-one", "restart_supported": True, "rollout_stage": "fresh",
        "active_command": None, "operation": None, "node_rank": 0, "node_world_size": 1,
        "learner_gpus": ["cuda:0"], **overrides,
    }}


def _clients(monkeypatch: pytest.MonkeyPatch, responses: dict) -> dict[str, Mock]:
    clients = {}
    for server, response in responses.items():
        client = Mock(server=server)
        if isinstance(response, DexScaleClientError):
            client.learner_status.side_effect = response
        else:
            client.learner_status.return_value = response
        clients[server] = client
    monkeypatch.setattr(learner, "DexScaleClient", clients.__getitem__)
    return clients


@pytest.mark.parametrize("shrink", [False, True])
def test_resize_on_the_coordinator_needs_no_target(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], shrink: bool,
) -> None:
    gpus = ["cuda:5"]
    response = _status()
    response["learner"].update(elastic={}, restart_supported=False)
    clients = _clients(monkeypatch, {
        "localhost:8000": response,
        "unrelated:8000": DexScaleClientError("offline", "unrelated:8000", 503),
    })
    clients["localhost:8000"].learner_control.return_value = response
    assert learner.run_learner("resize", "ant_123", ["localhost:8000", "unrelated:8000"],
                               gpus=gpus, shrink=shrink, json_output=True) == 0
    call = clients["localhost:8000"].learner_control.call_args
    assert call.args[:2] == ("ant_123", "resize")
    assert call.args[2] == {"operation_id": json.loads(capsys.readouterr().out)["operation_id"],
                            "gpus": gpus, "server": None, "shrink": shrink, "expected_generation": "allocation-one"}
    clients["unrelated:8000"].learner_status.assert_not_called()


@pytest.mark.parametrize("shrink", [False, True])
def test_remote_resize_is_sent_once_to_the_discovered_job_coordinator(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], shrink: bool,
) -> None:
    gpus = ["cuda:5"]
    response = _status()
    response["learner"].update(elastic={}, restart_supported=False)
    clients = _clients(monkeypatch, {
        "coordinator:8000": response,
        "target:8000": DexScaleClientError("no local coordinator", "target:8000", 404),
    })
    clients["coordinator:8000"].learner_control.return_value = response
    assert learner.run_learner("resize", "ant_123", ["coordinator:8000"],
                               server="target:8000", gpus=gpus, shrink=shrink, json_output=True) == 0
    call = clients["coordinator:8000"].learner_control.call_args
    assert call.args[:2] == ("ant_123", "resize")
    assert call.args[2] == {"operation_id": json.loads(capsys.readouterr().out)["operation_id"],
                            "gpus": gpus, "server": "target:8000", "shrink": shrink, "expected_generation": "allocation-one"}
    clients["target:8000"].learner_status.assert_not_called()
    clients["target:8000"].learner_control.assert_not_called()


def test_resize_timeout_reports_uncertain_outcome_without_retrying(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    response = _status()
    response["learner"].update(elastic={}, restart_supported=False)
    client = _clients(monkeypatch, {"localhost:8000": response})["localhost:8000"]
    client.learner_control.side_effect = DexScaleClientError("timeout", "localhost:8000", 504)
    assert learner.run_learner("resize", "ant_123", ["localhost:8000"],
                               gpus=["cuda:0", "cuda:5"], json_output=True) == 1
    assert "uncertain" in json.loads(capsys.readouterr().out)["message"]
    assert client.learner_control.call_count == 1


def test_status_reports_exact_matches_as_single_json_document(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    clients = _clients(monkeypatch, {
        "a:9000": _status(), "b:9000": _status(learner_pid=55),
        "c:9000": DexScaleClientError("not found", "c:9000", 404),
    })
    assert learner.run_learner("status", "ant", list(clients), json_output=True) == 0
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    assert captured.err == ""
    assert result["status"] == "success"
    assert [entry["server"] for entry in result["learners"]] == ["a:9000", "b:9000"]
    assert [entry["learner_pid"] for entry in result["learners"]] == [43, 55]
    for client in clients.values():
        client.learner_status.assert_called_once_with("ant")
        client.learner_control.assert_not_called()


def test_unreachable_server_does_not_hide_discovery_errors(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    clients = _clients(monkeypatch, {
        "a:9000": DexScaleClientError("Connection refused", "a:9000"),
        "b:9000": _status(),
    })
    assert learner.run_learner("status", "ant", list(clients), json_output=True) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "error"
    assert result["errors"][0]["server"] == "a:9000"
    clients["b:9000"].learner_status.assert_called_once()


def test_status_rejects_prefix_match_returned_by_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    _clients(monkeypatch, {"a:9000": _status(experiment_name="ant-other", run_name="ant-other_123")})
    assert learner.run_learner("status", "ant", ["a:9000"], json_output=True) == 1
    result = json.loads(capsys.readouterr().out)
    assert "different experiment" in result["errors"][0]["message"]


@pytest.mark.parametrize("response", [
    {"status": "error", "message": "already stopped"},
    {"status": "success"},
    {"status": "success", "learner": {"experiment_name": "ant", "run_name": "ant_123"}},
])
def test_incomplete_server_response_is_reported_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], response: dict,
) -> None:
    _clients(monkeypatch, {"a:9000": response})
    assert learner.run_learner("status", "ant", ["a:9000"], json_output=True) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_status_deduplicates_server_addresses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    clients = _clients(monkeypatch, {"a:9000": _status()})
    assert learner.run_learner("status", "ant", ["a:9000", "a:9000"], json_output=True) == 0
    clients["a:9000"].learner_status.assert_called_once()
    assert len(json.loads(capsys.readouterr().out)["learners"]) == 1


def test_no_servers_returns_parseable_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert learner.run_learner("status", "ant", [], json_output=True) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "error"
    assert "--servers" in result["message"]


@pytest.mark.parametrize("overrides", [
    {"node_world_size": 2},
    {"node_world_size": None},
    {"node_rank": True},
    {"restart_supported": False},
])
def test_incomplete_or_unsupported_cohort_never_mutates(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], overrides: dict,
) -> None:
    clients = _clients(monkeypatch, {"a:9000": _status(**overrides)})
    assert learner.run_learner("stop", "ant", list(clients), json_output=True) == 1
    assert "No changes made" in json.loads(capsys.readouterr().out)["message"]
    clients["a:9000"].learner_control.assert_not_called()


@pytest.mark.parametrize("second", [
    {"run_name": "ant_other", "node_rank": 1},
    {"node_rank": 0},
    {"node_rank": 1, "node_world_size": 3},
])
def test_mixed_runs_duplicate_ranks_and_disagreeing_topology_never_mutate(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], second: dict,
) -> None:
    clients = _clients(monkeypatch, {
        "a:9000": _status(node_rank=0, node_world_size=2),
        "b:9000": _status(**{"node_world_size": 2, **second}),
    })
    assert learner.run_learner("stop", "ant", list(clients), json_output=True) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"
    for client in clients.values():
        client.learner_control.assert_not_called()


def _cohort(monkeypatch: pytest.MonkeyPatch) -> dict[str, Mock]:
    return _clients(monkeypatch, {
        "a:9000": _status(node_rank=0, node_world_size=2, generation="a-generation"),
        "b:9000": _status(node_rank=1, node_world_size=2, generation="b-generation"),
    })


def _prepared_status(response: dict, payload: dict, digest: str | None = None) -> dict:
    return _status(**{**response["learner"], "operation": {
        "id": payload["operation_id"], "intent": payload["intent"], "phase": "prepared",
        "config_digest": digest if digest is not None else overrides_digest({}),
    }})


@pytest.mark.parametrize("action, args", [
    ("stop", {}), ("restart", {"fresh_start": True}),
    ("restart", {"checkpoint": "/server/checkpoint.pth"}),
    ("restart", {"fresh_start": True, "learner_config": "/server/learner.yaml"}),
    ("start", {"fresh_start": True}),
    ("start", {"checkpoint": "/server/checkpoint.pth", "learner_config": "/server/learner.yaml"}),
])
def test_phases_wait_for_all_nodes_and_start_distributed_peers_concurrently(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], action: str, args: dict,
) -> None:
    clients = _cohort(monkeypatch)
    calls = []
    lock = Lock()
    starts = Barrier(2)
    if action == "start":
        for client in clients.values():
            client.learner_status.return_value["learner"].update(
                learner_alive=False, state="waiting", monitor_paused=True)

    def handle(server: str, run_name: str, phase: str, payload: dict, **kwargs: float) -> dict:
        with lock:
            assert run_name == "ant_123"
            assert kwargs["timeout_seconds"] == 35.0
            if phase == "prepare":
                assert payload["expected_generation"] == server[0] + "-generation"
                assert payload["intent"] == action
                if action in ("start", "restart"):
                    assert {k: payload[k] for k in args} == args
            if phase == "stop":
                assert sum(p == "prepare" for _, p, _ in calls) == 2
            if phase == "start":
                assert sum(p == "stop" for _, p, _ in calls) == (0 if action == "start" else 2)
                assert sum(p == "prepare" for _, p, _ in calls) == 2
            if phase == "complete":
                previous = "stop" if action == "stop" else "start"
                assert sum(p == previous for _, p, _ in calls) == 2
            calls.append((server, phase, payload["operation_id"]))
        if phase == "start":
            starts.wait(timeout=2)
        if phase == "prepare":
            return _prepared_status(clients[server].learner_status.return_value, payload)
        status = clients[server].learner_status.return_value["learner"]
        return _status(**{**status, "monitor_paused": action == "stop", "state": "waiting" if action == "stop" else "ready"})

    for server, client in clients.items():
        client.learner_control.side_effect = lambda *a, _server=server, **kw: handle(_server, *a, **kw)
    assert learner.run_learner(action, "ant", list(clients), timeout_seconds=35,
                               json_output=True, **args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "success"
    assert {entry["server"] for entry in result["learners"]} == set(clients)
    assert {operation for _, _, operation in calls} == {result["operation_id"]}
    assert [phase for _, phase, _ in calls].count("start") == (0 if action == "stop" else 2)
    assert all(phase != "abort" for _, phase, _ in calls)


@pytest.mark.parametrize("failed_phase, expected", [
    ("prepare", {"prepare": 2, "abort": 1}),
    ("stop", {"prepare": 2, "stop": 2, "abort": 2}),
    ("start", {"prepare": 2, "stop": 2, "start": 2, "abort": 2}),
])
def test_failed_phase_prevents_progress_and_releases_known_reservations_without_retry(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failed_phase: str, expected: dict,
) -> None:
    clients = _cohort(monkeypatch)
    calls = []

    def handle(server: str, run_name: str, phase: str, payload: dict, **kwargs: float) -> dict:
        calls.append((server, phase))
        if server == "b:9000" and phase == failed_phase:
            raise DexScaleClientError("Request timed out", server)
        if phase == "prepare":
            return _prepared_status(clients[server].learner_status.return_value, payload)
        return clients[server].learner_status.return_value

    for server, client in clients.items():
        client.learner_control.side_effect = lambda *a, _server=server, **kw: handle(_server, *a, **kw)
    assert learner.run_learner("restart", "ant", list(clients), fresh_start=True, json_output=True) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "error"
    assert result["operation_id"]
    assert result["errors"][0]["phase"] == failed_phase
    assert {phase: sum(p == phase for _, p in calls) for _, phase in calls} == expected


def test_operator_abort_releases_only_the_named_operation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    clients = _cohort(monkeypatch)
    clients["a:9000"].learner_status.return_value["learner"]["operation"] = {
        "id": "orphan", "intent": "restart", "phase": "stopped"}
    clients["b:9000"].learner_status.return_value["learner"]["monitor_paused"] = True
    clients["a:9000"].learner_control.return_value = _status(node_rank=0, node_world_size=2, monitor_paused=True)
    assert learner.run_learner("abort", "ant", list(clients), operation_id="orphan", json_output=True) == 0
    assert json.loads(capsys.readouterr().out)["operation_id"] == "orphan"
    clients["a:9000"].learner_control.assert_called_once_with(
        "ant_123", "abort", {"operation_id": "orphan"}, timeout_seconds=120.0)
    clients["b:9000"].learner_control.assert_not_called()


def test_operator_abort_refuses_to_release_another_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    clients = _cohort(monkeypatch)
    clients["a:9000"].learner_status.return_value["learner"]["operation"] = {
        "id": "different", "intent": "restart", "phase": "prepared"}
    assert learner.run_learner("abort", "ant", list(clients), operation_id="orphan", json_output=True) == 1
    assert "different operation" in json.loads(capsys.readouterr().out)["message"]
    for client in clients.values():
        client.learner_control.assert_not_called()


def test_failed_complete_never_aborts_already_resumed_peers(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    clients = _cohort(monkeypatch)
    calls = []

    def handle(server: str, run_name: str, phase: str, payload: dict, **kwargs: float) -> dict:
        calls.append((server, phase))
        if server == "b:9000" and phase == "complete":
            raise DexScaleClientError("Request timed out", server)
        if phase == "prepare":
            return _prepared_status(clients[server].learner_status.return_value, payload)
        return clients[server].learner_status.return_value

    for server, client in clients.items():
        client.learner_control.side_effect = lambda *a, _server=server, **kw: handle(_server, *a, **kw)
    assert learner.run_learner("restart", "ant", list(clients), fresh_start=True, json_output=True) == 1
    result = json.loads(capsys.readouterr().out)
    assert "learner complete" in result["message"]
    assert all(phase != "abort" for _, phase in calls)


@pytest.mark.parametrize("phase, rejected", [("prepared", False), ("ready", True)])
def test_manual_abort_handles_partial_prepare_but_refuses_partial_completion(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], phase: str, rejected: bool,
) -> None:
    clients = _cohort(monkeypatch)
    clients["a:9000"].learner_status.return_value["learner"]["operation"] = {
        "id": "orphan", "intent": "restart", "phase": phase}
    clients["a:9000"].learner_control.return_value = _status(node_rank=0, node_world_size=2)
    assert learner.run_learner("abort", "ant", list(clients), operation_id="orphan", json_output=True) == int(rejected)
    result = json.loads(capsys.readouterr().out)
    if rejected:
        assert "learner complete" in result["message"]
        clients["a:9000"].learner_control.assert_not_called()
    else:
        clients["a:9000"].learner_control.assert_called_once()
    clients["b:9000"].learner_control.assert_not_called()


def test_manual_complete_releases_only_remaining_ready_reservations(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    clients = _cohort(monkeypatch)
    clients["a:9000"].learner_status.return_value["learner"]["operation"] = {
        "id": "orphan", "intent": "restart", "phase": "ready"}
    clients["a:9000"].learner_control.return_value = _status(node_rank=0, node_world_size=2)
    assert learner.run_learner("complete", "ant", list(clients), operation_id="orphan", json_output=True) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "success"
    clients["a:9000"].learner_control.assert_called_once_with(
        "ant_123", "complete", {"operation_id": "orphan"}, timeout_seconds=120.0)
    clients["b:9000"].learner_control.assert_not_called()


@pytest.mark.parametrize("state, alive", [("ready", True), ("draining", False), ("waiting", True)])
def test_start_rejects_a_cohort_that_is_not_fully_stopped_before_reserving_any_node(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], state: str, alive: bool,
) -> None:
    clients = _cohort(monkeypatch)
    clients["a:9000"].learner_status.return_value["learner"].update(state="waiting", learner_alive=False)
    clients["b:9000"].learner_status.return_value["learner"].update(state=state, learner_alive=alive)
    assert learner.run_learner("start", "ant", list(clients), fresh_start=True, json_output=True) == 1
    result = json.loads(capsys.readouterr().out)
    assert "every learner to have stopped and drained" in result["message"]
    for client in clients.values():
        client.learner_control.assert_not_called()


@pytest.mark.parametrize("action", ["start", "restart"])
@pytest.mark.parametrize("equivalent", [False, True])
def test_validated_config_contents_must_match_on_every_node_before_process_changes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path,
    action: str, equivalent: bool,
) -> None:
    clients = _cohort(monkeypatch)
    if action == "start":
        for client in clients.values():
            client.learner_status.return_value["learner"].update(
                learner_alive=False, state="waiting", monitor_paused=True)
    first = "algo_cfg:\n  num_epochs: 4\n  optimizer:\n    lr: 0.0002\n"
    second = ("# Same settings, different formatting and key order.\n"
              "algo_cfg: {optimizer: {lr: 0.0002}, num_epochs: 4}\n" if equivalent else
              "algo_cfg: {optimizer: {lr: 0.0002}, num_epochs: 8}\n")
    digests = {}
    for server, contents in zip(clients, (first, second), strict=True):
        path = tmp_path / f"{server[0]}.yaml"
        path.write_text(contents)
        validated = load_overrides(str(path), frozenset({"algo_cfg.num_epochs", "algo_cfg.optimizer"}))
        digests[server] = overrides_digest(validated)
    calls = []

    def handle(server: str, run_name: str, phase: str, payload: dict, **kwargs: float) -> dict:
        calls.append((server, phase))
        response = clients[server].learner_status.return_value
        if phase == "prepare":
            assert payload["learner_config"] == "/server/learner.yaml"
            return _prepared_status(response, payload, digests[server])
        return response

    for server, client in clients.items():
        client.learner_control.side_effect = lambda *a, _server=server, **kw: handle(_server, *a, **kw)
    assert learner.run_learner(action, "ant", list(clients), fresh_start=True,
                               learner_config="/server/learner.yaml", json_output=True) == int(not equivalent)
    result = json.loads(capsys.readouterr().out)
    assert [phase for _, phase in calls[:2]] == ["prepare", "prepare"]
    if equivalent:
        assert result["status"] == "success"
        assert all(phase != "abort" for _, phase in calls)
        assert sum(phase == "start" for _, phase in calls) == 2
    else:
        assert result["status"] == "error"
        assert all("contents differ" in error["message"] for error in result["errors"])
        assert sorted(calls[2:]) == [("a:9000", "abort"), ("b:9000", "abort")]
        assert "no stop or start was issued" in result["message"]


@pytest.mark.parametrize("digest", [None, "", 123])
def test_missing_or_invalid_prepared_config_digest_cannot_bypass_consistency_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], digest: str | int | None,
) -> None:
    clients = _cohort(monkeypatch)
    calls = []

    def handle(server: str, run_name: str, phase: str, payload: dict, **kwargs: float) -> dict:
        calls.append((server, phase))
        response = clients[server].learner_status.return_value
        if phase == "prepare":
            response = _prepared_status(response, payload)
            if server == "b:9000":
                response["learner"]["operation"]["config_digest"] = digest
        return response

    for server, client in clients.items():
        client.learner_control.side_effect = lambda *a, _server=server, **kw: handle(_server, *a, **kw)
    assert learner.run_learner("restart", "ant", list(clients), fresh_start=True, json_output=True) == 1
    result = json.loads(capsys.readouterr().out)
    assert "no valid content digest" in result["errors"][0]["message"]
    assert sorted(calls) == [("a:9000", "abort"), ("a:9000", "prepare"),
                             ("b:9000", "abort"), ("b:9000", "prepare")]
