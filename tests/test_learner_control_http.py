"""Operator controls target live managed orchestrators, never arbitrary PIDs."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.orchestration.control import LearnerControl
from dex_scale.server import learner_control
from dex_scale.server.http_api import DexScaleServerHTTPAPI

OPERATION = "c14b03f0-e673-46b2-9ff7-68c8f6de24a3"


@pytest.fixture
def control_api(tmp_path, monkeypatch):
    statuses = {
        101: {
            "experiment_name": "shadow-hand",
            "run_name": "shadow-hand-001",
            "orchestrator_pid": 101,
            "learner_pid": 201,
            "learner_alive": True,
            "monitor_paused": False,
            "state": "ready",
            "generation": "first-allocation",
            "restart_supported": True,
            "training_started": False,
            "learner_exit_code": None,
            "error": None,
            "rollout_stage": "reuse",
            "active_command": None,
            "operation": None,
            "node_rank": 0,
            "node_world_size": 1,
            "learner_gpus": [0],
        }
    }
    scripts = [{"name": "managed-launch", "pid": 101, "running": True}]
    calls = []
    failures = {}

    def path(pid):
        return tmp_path / f"control-{pid}.sock"

    path(101).touch()

    def request_control(pid, action, **kwargs):
        calls.append((pid, action, kwargs))
        if pid in failures:
            raise failures[pid]
        if action == "prepare":
            statuses[pid]["operation"] = {"id": kwargs["operation_id"], "intent": kwargs["intent"], "phase": "prepared"}
        elif action == "stop":
            statuses[pid].update(monitor_paused=True, learner_alive=False, state="waiting")
        elif action == "start":
            statuses[pid].update(monitor_paused=True, learner_alive=True, state="ready")
        elif action == "complete":
            statuses[pid].update(monitor_paused=False, operation=None)
        return {"ok": True, "learner": dict(statuses[pid])}

    server = Mock()
    server.list_scripts.side_effect = lambda: [dict(script) for script in scripts]
    server.get_script_status.side_effect = lambda name: next(
        (dict(script) for script in scripts if script["name"] == name), None
    )
    server.get_worker_pool_status.return_value = {"gpu_pools": {}}
    server.get_worker_claims.return_value = {}
    monkeypatch.setattr(learner_control, "control_path", path)
    monkeypatch.setattr(learner_control, "request_control", request_control)
    app = DexScaleServerHTTPAPI(server).app
    app.testing = True
    return SimpleNamespace(
        client=app.test_client(),
        server=server,
        scripts=scripts,
        statuses=statuses,
        calls=calls,
        failures=failures,
        path=path,
    )


@pytest.mark.parametrize("name", ["shadow-hand", "shadow-hand-001", "managed-launch"])
def test_status_resolves_exact_managed_names(control_api, name):
    response = control_api.client.get(f"/experiments/{name}/learner")
    assert response.status_code == 200
    assert response.json["status"] == "success"
    assert response.json["learner"]["orchestrator_pid"] == 101
    assert {action for _, action, _ in control_api.calls} == {"status"}


def test_pause_is_not_an_alias_for_destructive_stop(control_api):
    response = control_api.client.post("/experiments/shadow-hand/learner/pause", json={"operation_id": OPERATION})
    assert response.status_code == 404
    assert control_api.calls == []


@pytest.mark.parametrize("name", ["missing", "shadow", "101"])
def test_missing_and_partial_names_do_not_select_a_process(control_api, name):
    response = control_api.client.post(
        f"/experiments/{name}/learner/prepare",
        json={"operation_id": OPERATION, "intent": "stop", "expected_generation": "first-allocation"},
    )
    assert response.status_code == 404
    assert not any(action == "prepare" for _, action, _ in control_api.calls)


def test_replacement_phases_dispatch_to_same_managed_process(control_api):
    base = "/experiments/shadow-hand-001/learner"
    response = control_api.client.post(
        f"{base}/prepare",
        json={
            "operation_id": OPERATION,
            "intent": "restart",
            "checkpoint": "/checkpoints/epoch 20.pth",
            "expected_generation": "first-allocation",
            "timeout_seconds": 12,
        },
    )
    assert response.status_code == 200
    options = control_api.calls[-1][2]
    assert options["checkpoint"] == "/checkpoints/epoch 20.pth"
    assert options["expected_generation"] == "first-allocation"
    assert options["timeout"] == 12.0
    for action in ("stop", "start", "complete"):
        response = control_api.client.post(f"{base}/{action}", json={"operation_id": OPERATION})
        assert response.status_code == 200
        assert control_api.calls[-1] == (101, action, {"operation_id": OPERATION, "timeout": 1000.0})
    assert not response.json["learner"]["monitor_paused"]
    control_api.server.stop_script.assert_not_called()


def test_explicit_fresh_start(control_api):
    response = control_api.client.post(
        "/experiments/shadow-hand/learner/prepare",
        json={
            "operation_id": OPERATION,
            "intent": "restart",
            "fresh_start": True,
            "expected_generation": "first-allocation",
        },
    )
    assert response.status_code == 200
    assert control_api.calls[-1][2]["fresh_start"] is True


def test_start_forwards_declared_learner_config(control_api):
    response = control_api.client.post(
        "/experiments/shadow-hand/learner/prepare",
        json={
            "operation_id": OPERATION,
            "intent": "start",
            "fresh_start": True,
            "learner_config": "/configs/new-learner.yaml",
            "expected_generation": "first-allocation",
        },
    )
    assert response.status_code == 200
    assert control_api.calls[-1][2]["intent"] == "start"
    assert control_api.calls[-1][2]["learner_config"] == "/configs/new-learner.yaml"


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"checkpoint": ""},
        {"checkpoint": 23},
        {"fresh_start": False},
        {"fresh_start": 1},
        {"checkpoint": "ckpt", "fresh_start": True},
        {"checkpoint": "ckpt", "device": "cuda:1"},
        {"checkpoint": "ckpt", "timeout_seconds": 0},
        {"checkpoint": "ckpt", "timeout_seconds": True},
        {"checkpoint": "ckpt", "timeout_seconds": "900"},
        {"checkpoint": "ckpt", "timeout_seconds": float("inf")},
        {"checkpoint": "ckpt", "timeout_seconds": float("nan")},
        {"checkpoint": "ckpt", "timeout_seconds": 1801},
    ],
)
def test_invalid_restart_is_refused_before_discovery(control_api, fields):
    response = control_api.client.post(
        "/experiments/shadow-hand/learner/prepare",
        json={
            "operation_id": OPERATION,
            "intent": "restart",
            "expected_generation": "first-allocation",
            **fields,
        },
    )
    assert response.status_code == 400
    assert control_api.calls == []


@pytest.mark.parametrize("body", [[], "checkpoint.pth", None])
def test_non_object_request_is_refused(control_api, body):
    response = control_api.client.post("/experiments/shadow-hand/learner/prepare", json=body)
    assert response.status_code in (400, 415)
    assert control_api.calls == []


@pytest.mark.parametrize("action", ["stop", "start", "complete", "abort"])
def test_phases_reject_unknown_keys_before_discovery(control_api, action):
    response = control_api.client.post(
        f"/experiments/shadow-hand/learner/{action}", json={"operation_id": OPERATION, "pid": 303}
    )
    assert response.status_code == 400
    assert control_api.calls == []


def test_ambiguous_experiment_requires_unique_run_name(control_api):
    control_api.path(102).touch()
    control_api.scripts.append({"name": "another-launch", "pid": 102, "running": True})
    control_api.statuses[102] = dict(control_api.statuses[101], run_name="shadow-hand-002", orchestrator_pid=102)
    response = control_api.client.get("/experiments/shadow-hand/learner")
    assert response.status_code == 409
    assert "shadow-hand-001" in response.json["message"]
    assert "shadow-hand-002" in response.json["message"]
    assert all(action == "status" for _, action, _ in control_api.calls)


def test_dead_script_is_not_discovered(control_api):
    control_api.scripts[0]["running"] = False
    response = control_api.client.get("/experiments/shadow-hand/learner")
    assert response.status_code == 404
    assert control_api.calls == []


def test_no_socket_is_not_a_controllable_orchestrator(control_api):
    control_api.path(101).unlink()
    response = control_api.client.get("/experiments/shadow-hand/learner")
    assert response.status_code == 404
    assert control_api.calls == []


def test_present_but_inaccessible_socket_is_reported(control_api):
    control_api.failures[101] = ConnectionRefusedError("owner unavailable")
    response = control_api.client.get("/experiments/shadow-hand/learner")
    assert response.status_code == 503
    assert "owner unavailable" in response.json["message"]
    assert all(action == "status" for _, action, _ in control_api.calls)


def test_process_replacement_between_discovery_and_dispatch_is_refused(control_api):
    control_api.server.get_script_status.side_effect = lambda name: {"name": name, "pid": 999, "running": True}
    response = control_api.client.post("/experiments/shadow-hand/learner/stop", json={"operation_id": OPERATION})
    assert response.status_code == 409
    assert all(action == "status" for _, action, _ in control_api.calls)


@pytest.mark.parametrize("code", [400, 409, 500])
def test_remote_error_preserves_http_status(control_api, monkeypatch, code):
    original = learner_control.request_control

    def request_control(pid, action, **kwargs):
        if action == "status":
            return original(pid, action, **kwargs)
        return {"ok": False, "status_code": code, "error": "Learner operation refused"}

    monkeypatch.setattr(learner_control, "request_control", request_control)
    response = control_api.client.post("/experiments/shadow-hand/learner/stop", json={"operation_id": OPERATION})
    assert response.status_code == code
    assert response.json["message"] == "Learner operation refused"


@pytest.mark.parametrize("generation", ["", 101, False, []])
def test_invalid_generation_is_refused_before_discovery(control_api, generation):
    response = control_api.client.post(
        "/experiments/shadow-hand/learner/prepare",
        json={
            "operation_id": OPERATION,
            "intent": "stop",
            "expected_generation": generation,
        },
    )
    assert response.status_code == 400
    assert control_api.calls == []


@pytest.mark.parametrize("intent", [[], {}])
def test_invalid_intent_returns_json_bad_request(control_api, intent):
    response = control_api.client.post(
        "/experiments/shadow-hand/learner/prepare", json={"operation_id": OPERATION, "intent": intent}
    )
    assert response.status_code == 400
    assert response.json["status"] == "error"
    assert control_api.calls == []


def test_http_phases_reach_live_unix_socket_without_log_discovery(tmp_path, monkeypatch):
    """Exercise real framing, peer credentials and reservation state through HTTP."""
    monkeypatch.setattr("dex_scale.orchestration.control.CONTROL_DIRECTORY", tmp_path)
    learner = {
        "experiment_name": "custom-root",
        "run_name": "custom-root-001",
        "orchestrator_pid": os.getpid(),
        "learner_pid": 201,
        "learner_alive": True,
        "monitor_paused": False,
        "state": "ready",
        "generation": "first",
        "restart_supported": True,
        "rollout_stage": "reuse",
        "node_rank": 0,
        "node_world_size": 1,
        "learner_gpus": [0],
    }
    events = []

    def prepare(**kwargs):
        was_monitor_paused = learner["monitor_paused"]
        learner["monitor_paused"] = True
        events.append(("prepare", kwargs))
        return was_monitor_paused, "validated-overlay"

    def stop():
        learner.update(learner_alive=False, state="waiting")
        events.append(("stop", {}))
        return True

    def start(**kwargs):
        learner.update(learner_alive=True, learner_pid=202, state="ready", generation="second")
        events.append(("start", kwargs))
        return True

    def finish(*, resume):
        learner["monitor_paused"] = not resume
        events.append(("finish", {"resume": resume}))

    owner = SimpleNamespace(
        learner_status=lambda: dict(learner),
        prepare_learner_change=prepare,
        stop_learner=stop,
        start_replacement_learner=start,
        finish_learner_change=finish,
    )
    server = Mock()
    script = {"name": "managed-launch", "pid": os.getpid(), "running": True}
    server.list_scripts.return_value = [script]
    server.get_script_status.return_value = script
    controller = LearnerControl(owner)
    controller.start()
    client = DexScaleServerHTTPAPI(server).app.test_client()
    base = "/experiments/custom-root-001/learner"
    try:
        assert client.get(base).json["learner"]["generation"] == "first"
        response = client.post(
            f"{base}/prepare",
            json={
                "operation_id": OPERATION,
                "intent": "restart",
                "fresh_start": True,
                "expected_generation": "first",
            },
        )
        assert response.status_code == 200
        assert response.json["learner"]["operation"]["phase"] == "prepared"
        assert response.json["learner"]["operation"]["config_digest"] == "validated-overlay"
        for action in ("stop", "start", "complete"):
            response = client.post(f"{base}/{action}", json={"operation_id": OPERATION})
            assert response.status_code == 200
        current = client.get(base).json["learner"]
        assert current["generation"] == "second"
        assert current["learner_alive"] and not current["monitor_paused"]
        assert current["operation"] is None
        assert [event for event, _ in events] == ["prepare", "stop", "start", "finish"]
        assert events[2][1]["expected_learner_config_digest"] == "validated-overlay"
        server.stop_script.assert_not_called()
    finally:
        controller.close()


@pytest.mark.parametrize("target", [None, "gpu-b:9000"])
def test_resize_forwards_the_placement_target_without_colliding_with_the_server_argument(control_api, target):
    """The payload's `server` field is the placement target; it must reach the orchestrator."""
    response = control_api.client.post(
        "/experiments/shadow-hand-001/learner/resize",
        json={"operation_id": OPERATION, "gpus": ["cuda:1"], "expected_generation": "first-allocation",
              "server": target, "shrink": False},
    )
    assert response.status_code == 200, response.json
    pid, action, options = control_api.calls[-1]
    assert (pid, action) == (101, "resize")
    assert options["gpus"] == ["cuda:1"] and options["server"] == target and options["shrink"] is False


def test_unexpected_learner_command_errors_carry_their_message(control_api):
    """A non-RuntimeError from the control path answers 500 with the type and message, not a bare Flask 500."""
    control_api.failures[101] = KeyError("learner-2-0")
    response = control_api.client.post(
        "/experiments/shadow-hand-001/learner/resize",
        json={"operation_id": OPERATION, "gpus": ["cuda:1"], "expected_generation": "first-allocation"},
    )
    assert response.status_code == 500
    assert "KeyError" in response.json["message"] and "learner-2-0" in response.json["message"]


def test_unknown_script_status_keeps_the_200_envelope_with_a_null_script(control_api):
    # Launch/osmo completion polls read this envelope; the remote learner
    # supervisor keys on ``script: null`` to tell "forgotten" from "unavailable".
    response = control_api.client.get("/scripts/vanished")
    assert response.status_code == 200
    assert response.json["status"] == "error"
    assert "script" in response.json and response.json["script"] is None
    assert "not found" in response.json["message"]


def test_delete_of_unknown_script_is_404_not_a_server_failure(control_api):
    response = control_api.client.delete("/scripts/vanished")
    assert response.status_code == 404
    assert response.json["status"] == "error"
    control_api.server.stop_script.assert_not_called()


@pytest.mark.parametrize("stopped, code", [(True, 200), (False, 500)])
def test_delete_of_known_script_reports_the_stop_outcome(control_api, stopped, code):
    control_api.server.stop_script.return_value = stopped
    response = control_api.client.delete("/scripts/managed-launch")
    assert response.status_code == code
    control_api.server.stop_script.assert_called_once_with("managed-launch", expected_job_id=None)


def test_rollout_actions_pass_through_with_their_collector_records(control_api, monkeypatch):
    """The route and the server helper admit the rollout actions and keep the collector fields of the answer."""
    record = {"worker_id": 300, "gpu": "cuda:3", "task": "Ant", "rollout_idx": 2, "status": "starting"}
    original = learner_control.request_control

    def request_control(pid, action, **kwargs):
        if action.startswith("rollout_"):
            control_api.calls.append((pid, action, kwargs))
            return {"ok": True, "learner": dict(control_api.statuses[pid]), "rollout": record, "rollouts": [record]}
        return original(pid, action, **kwargs)

    monkeypatch.setattr(learner_control, "request_control", request_control)
    response = control_api.client.post(
        "/experiments/shadow-hand-001/learner/rollout_add",
        json={"operation_id": OPERATION, "task": "Ant", "gpu": "cuda:3", "per_task_args": ["env.k=1"]},
    )
    assert response.status_code == 200, response.json
    assert response.json["rollout"] == record and response.json["rollouts"] == [record]
    assert response.json["learner"]["run_name"] == "shadow-hand-001"
    pid, action, options = control_api.calls[-1]
    assert (pid, action) == (101, "rollout_add") and options["per_task_args"] == ["env.k=1"]
    response = control_api.client.post("/experiments/shadow-hand-001/learner/rollout_status", json={})
    assert response.status_code == 200 and response.json["rollouts"] == [record]
    response = control_api.client.post("/experiments/shadow-hand-001/learner/rollout_migrate", json={})
    assert response.status_code == 404


def test_collector_replace_passes_http_validation(control_api):
    payload = {"operation_id": OPERATION, "worker_id": 42, "reload_modules": ["task.reward"], "wait_seconds": 10}
    response = control_api.client.post("/experiments/shadow-hand/learner/rollout_replace", json=payload)
    assert response.status_code == 200
    assert any(action == "rollout_replace" and args["reload_modules"] == ["task.reward"]
               for _, action, args in control_api.calls)


def test_startup_confirmation_requires_an_update_not_a_live_process(control_api):
    response = control_api.client.get('/scripts/managed-launch/startup')
    assert response.status_code == 200
    assert response.json['state'] == 'starting'
    control_api.statuses[101]['training_started'] = True
    assert control_api.client.get('/scripts/managed-launch/startup').json['state'] == 'training'
    assert control_api.client.get('/scripts/managed/startup').status_code == 404


@pytest.mark.parametrize('saved_pid,return_code,trained,expected', [
    (101, 0, True, 'training'),
    (102, 0, True, 'failed'),
    (101, 1, True, 'failed'),
    (101, 0, False, 'failed'),
])
def test_short_job_confirmation_requires_its_own_successful_snapshot(
    control_api, tmp_path, monkeypatch, saved_pid, return_code, trained, expected,
):
    import json

    control_api.scripts[0].update(running=False, return_code=return_code)
    monkeypatch.setattr(learner_control, 'project_root', lambda: tmp_path)
    directory = tmp_path / 'logs/experiments/managed-launch'
    directory.mkdir(parents=True)
    (directory / 'orchestrator.json').write_text(json.dumps({
        'name': 'managed-launch', 'pid': saved_pid, 'learner': {'training_started': trained},
        'error': 'unknown environment token',
    }))
    response = control_api.client.get('/scripts/managed-launch/startup')
    assert response.status_code == 200
    assert response.json['state'] == expected
    if expected == 'failed' and saved_pid == 101:
        assert response.json['error'] == 'unknown environment token'


def test_dead_parent_without_final_snapshot_does_not_confirm_training(control_api, tmp_path, monkeypatch):
    control_api.scripts[0].update(running=False, return_code=0)
    monkeypatch.setattr(learner_control, 'project_root', lambda: tmp_path)
    response = control_api.client.get('/scripts/managed-launch/startup')
    assert response.json['state'] == 'failed'
    assert 'without confirming' in response.json['error']


def test_learner_failure_is_reported_while_orchestrator_is_still_cleaning_up(control_api):
    control_api.statuses[101].update(learner_alive=False, learner_exit_code=1, error='unknown env token')
    response = control_api.client.get('/scripts/managed-launch/startup')
    assert response.json['state'] == 'failed'
    assert response.json['error'] == 'unknown env token'


def test_old_orchestrator_requires_update_instead_of_confirming_startup(control_api):
    del control_api.statuses[101]['training_started']
    response = control_api.client.get('/scripts/managed-launch/startup')
    assert response.status_code == 409
    assert 'lacks startup confirmation' in response.json['message']


def test_empty_elastic_cohort_before_spawn_is_starting_not_failed(control_api):
    control_api.statuses[101].update(learner_pid=None, learner_alive=False, learner_exit_code=0)
    response = control_api.client.get('/scripts/managed-launch/startup')
    assert response.json['state'] == 'starting'
