"""Launch acceptance is durable and setup failures cannot leave pending claims."""

import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from uuid import uuid4

import pytest

from dex_scale.cluster.config import ExperimentConfig, NodeConfig
from dex_scale.server import launch


def config():
    return ExperimentConfig(
        name="test",
        tasks=["Task"],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:1"],
            envs_per_rollout=1024,
            learner_batch_slots=1024,
            replay_buffer={"capacity_slots": 2048},
        ),
    )


@pytest.fixture
def request_spec():
    return launch.LaunchRequest(
        operation_id=uuid4(),
        config=config(),
        node_rank=0,
        run_name="test_run",
        script_name="test_run",
        args=["--run_name", "test_run"],
    )


@pytest.fixture
def manager(tmp_path, monkeypatch):
    server = Mock()
    server.claim_workers.return_value = {"claimed": [0], "unavailable": {}}
    server.run_script.return_value = "test_run"
    server.get_script_status.return_value = {"name": "test_run", "pid": 123, "running": True}
    monkeypatch.setattr(launch, "_validate_gpus", Mock(return_value=True))
    monkeypatch.setattr(launch, "run_setup", Mock())
    return launch.LaunchManager(server, 9000, directory=tmp_path)


def test_acceptance_is_idempotent_even_after_manager_restart(manager, request_spec):
    first, code = manager.launch(request_spec)
    assert code == 200 and first["state"] == "submitted"
    assert manager.launch(request_spec) == (first, code)
    replacement = launch.LaunchManager(manager.server, 9000, directory=manager.directory)
    assert replacement.launch(request_spec) == (first, code)
    manager.server.run_script.assert_called_once()
    launch.run_setup.assert_called_once_with(request_spec.config, ["localhost:9000"], strict_paths=True)
    manager.server.release_workers.assert_not_called()


def test_setup_failure_releases_claims_and_cannot_be_reexecuted(manager, request_spec):
    launch.run_setup.side_effect = RuntimeError("git fetch failed")
    result, code = manager.launch(request_spec)
    assert code == 500 and result["state"] == "failed"
    manager.server.release_workers.assert_called_once_with("test_run")
    manager.server.run_script.assert_not_called()
    manager.launch(request_spec)
    assert launch.run_setup.call_count == 1


def test_ambiguous_submission_keeps_claims(manager, request_spec):
    manager.server.run_script.return_value = None
    result, code = manager.launch(request_spec)
    assert code == 500 and result["state"] == "unknown"
    manager.server.release_workers.assert_not_called()


def test_operation_cannot_change_payload_or_be_replaced_for_same_run(manager, request_spec):
    manager.launch(request_spec)
    changed = request_spec.model_copy(update={"skip_setup": True})
    assert manager.launch(changed)[1] == 409
    another_id = request_spec.model_copy(update={"operation_id": uuid4()})
    assert manager.launch(another_id)[1] == 409
    assert manager.server.run_script.call_count == 1


def test_inflight_status_is_nonblocking_and_restart_cannot_replay(manager, request_spec):
    entered, release = threading.Event(), threading.Event()

    def setup(*args, **kwargs):
        entered.set()
        assert release.wait(3)

    launch.run_setup.side_effect = setup
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(manager.launch, request_spec)
        try:
            assert entered.wait(1)
            assert manager.launch(request_spec)[1] == 202
            replacement = launch.LaunchManager(manager.server, 9000, directory=manager.directory)
            result, code = replacement.launch(request_spec)
            assert code == 409 and result["state"] == "unknown"
        finally:
            release.set()
        assert pending.result()[1] == 200
    assert manager.server.run_script.call_count == 1


def test_journal_never_stores_credentials(manager, request_spec):
    request_spec.env = {"WANDB_API_KEY": "secret-for-test"}
    manager.launch(request_spec)
    assert all("secret-for-test" not in path.read_text() for path in manager.directory.glob("*.json"))


def test_not_ready_timeout_never_submits_or_releases_another_job(manager, request_spec):
    request_spec.boot_timeout = 0
    manager.server.claim_workers.return_value = {"claimed": [], "unavailable": {"0": "not_ready"}}
    result, code = manager.launch(request_spec)
    assert code == 500 and result["state"] == "failed"
    manager.server.run_script.assert_not_called()
    manager.server.release_workers.assert_not_called()


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("submit_only", [False, True])
def test_single_node_launcher_makes_one_submit_and_confirms_by_default(monkeypatch, elastic, submit_only):
    from dex_scale.cluster.commands import server_launch

    requests = []
    discoveries = []
    experiment = config()
    experiment.learner = experiment.rollout = "dex_rl"
    experiment.get_per_node(0).elastic = elastic

    class Client:
        def __init__(self, server, **kwargs):
            self.server = server

        def discover_ip(self):
            discoveries.append(self.server)
            return "10.0.0.5"

        def launch_experiment(self, payload, *, timeout):
            requests.append(payload)
            assert timeout > 10
            return {"state": "submitted", "process": {"name": payload["script_name"]}, "timings_s": {}}

    monkeypatch.setattr(server_launch, "DexScaleClient", Client)
    preflight = Mock(return_value=32123)
    monkeypatch.setattr(server_launch, "validate_rendezvous", preflight)
    confirm = Mock(return_value=0)
    monkeypatch.setattr(server_launch, "_wait_for_startup", confirm)
    assert (
        server_launch.run_server_launch(
            experiment,
            ["localhost:8058"],
            run_name="test_run",
            skip_setup=True,
            wait=False,
            submit_only=submit_only,
            shutdown_on_exit=False,
            boot_timeout=600,
            profile_learner=False,
            profile_delay=30,
            profile_duration=30,
        )
        == 0
    )
    assert confirm.call_count == int(not submit_only)
    assert discoveries == (["localhost:8058"] if elastic else [])
    if elastic:
        preflight.assert_called_once_with(["localhost:8058"], "10.0.0.5", experiment.master_port)
    else:
        preflight.assert_not_called()
    if elastic:
        args = requests[0]["args"]
        assert args[args.index("--master_addr") + 1] == "10.0.0.5"
        assert "--elastic" in args
    assert len(requests) == 1
    assert requests[0]["args"].count("--run_name") == 1
    assert "hooks" not in requests[0]["config"]


def test_http_launch_validates_and_recovers_the_same_operation(manager, request_spec):
    from dex_scale.server.http_api import DexScaleServerHTTPAPI

    api = DexScaleServerHTTPAPI(manager.server)
    api.launch_manager = manager
    client = api.app.test_client()
    assert client.post("/server/launch", json={}).status_code == 400
    payload = request_spec.model_dump(mode="json")
    assert client.post("/server/launch", json={**payload, "boot_timeout": float("inf")}).status_code == 400
    accepted = client.post("/server/launch", json=payload)
    assert accepted.status_code == 200
    assert client.get(f"/server/launch/{request_spec.operation_id}").json == accepted.json
    assert client.post("/server/launch", json=payload).json == accepted.json
    assert client.get(f"/server/launch/{uuid4()}").status_code == 404
    manager.server.run_script.assert_called_once()


def test_launch_retry_digest_is_stable_across_hash_seeds(manager, request_spec):
    gpus = [f"cuda:{i}" for i in range(4)]
    request_spec.config.per_node = NodeConfig(
        rollout_gpus=gpus, learner_gpus=gpus, envs_per_rollout=1024,
        learner_batch_slots=1024, replay_buffer={"capacity_slots": 4096},
    )
    wire = request_spec.model_dump_json(exclude={"config": {"hooks"}})
    dumps = [subprocess.run(
        [sys.executable, "-c",
         "import sys; from dex_scale.server.launch import LaunchRequest; "
         "print(LaunchRequest.model_validate_json(sys.stdin.read()).model_dump_json(exclude={'config': {'hooks'}}))"],
        input=wire, text=True, capture_output=True, check=True,
        env={**os.environ, "PYTHONHASHSEED": str(seed)},
    ).stdout.strip() for seed in range(6)]
    assert len(set(dumps)) == 1
    first = manager.launch(launch.LaunchRequest.model_validate_json(dumps[0]))
    assert first[1] == 200
    replacement = launch.LaunchManager(manager.server, 9000, directory=manager.directory)
    for payload in dumps:
        assert replacement.launch(launch.LaunchRequest.model_validate_json(payload)) == first
    manager.server.run_script.assert_called_once()


def test_skip_setup_still_fetches_the_experiments_asset_trees(manager, request_spec, monkeypatch):
    fetch = Mock()
    monkeypatch.setattr(launch, "fetch_asset_trees", fetch)
    spec = request_spec.model_copy(update={"skip_setup": True})
    _, code = manager.launch(spec)
    assert code == 200
    launch.run_setup.assert_not_called()
    fetch.assert_called_once_with(spec.config, ["localhost:9000"], spec.run_name)


@pytest.mark.parametrize("fetch_failed", [False, True])
def test_multinode_fetch_finishes_on_every_server_before_any_launch(monkeypatch, fetch_failed):
    from dex_scale.cluster.client import DexScaleClientError
    from dex_scale.cluster.commands import server_launch

    experiment = config()
    experiment.learner = experiment.rollout = "dex_rl"
    experiment.asset_trees = {"robot": "hf://datasets/o/assets@" + "a" * 40 + "/robots/robot/v1"}
    servers = ["node0:9000", "node1:9000"]
    fetched = []
    requests = []

    def fetch(config, destinations, run_name):
        assert destinations == servers
        assert not requests
        if fetch_failed:
            raise DexScaleClientError("cold node fetch failed", destinations[1])
        fetched.extend(destinations)

    class Client:
        def __init__(self, server, **kwargs):
            self.server = server

        def discover_ip(self):
            return "10.0.0.5"

        def launch_experiment(self, payload, *, timeout):
            assert fetched == servers
            requests.append(payload)
            return {"state": "submitted", "process": {"name": payload["script_name"]}, "timings_s": {}}

    monkeypatch.setattr(server_launch, "DexScaleClient", Client)
    monkeypatch.setattr(server_launch, "fetch_asset_trees", fetch, raising=False)
    monkeypatch.setattr(server_launch, "_validate_gpus", lambda *args: True)
    monkeypatch.setattr(server_launch, "claim_launch_workers", lambda *args: True)
    monkeypatch.setattr(server_launch, "_release_claims", Mock())
    monkeypatch.setattr(server_launch, "validate_rendezvous", Mock(return_value=32123))
    code = server_launch.run_server_launch(
        experiment,
        servers,
        run_name="test_run",
        skip_setup=True,
        wait=False,
        submit_only=True,
        shutdown_on_exit=False,
        boot_timeout=600,
        profile_learner=False,
        profile_delay=30,
        profile_duration=30,
    )
    assert code == int(fetch_failed)
    assert len(requests) == (0 if fetch_failed else 2)


def test_server_interrupted_fetch_releases_claims_and_records_failure(manager, request_spec, monkeypatch):
    monkeypatch.setattr(launch, "fetch_asset_trees", Mock(side_effect=KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        manager.launch(request_spec)
    manager.server.release_workers.assert_called_once_with(request_spec.run_name)
    manager.server.run_script.assert_not_called()
    assert manager.status(request_spec.operation_id).state == "failed"


@pytest.mark.parametrize("failure", [None, "claim", "setup", "fetch", "interrupt", "discovery", "args", "submit"])
def test_multinode_preparation_claims_before_setup_and_cleans_up_before_submit(monkeypatch, failure):
    from dex_scale.cluster.client import DexScaleClientError
    from dex_scale.cluster.commands import launch as client_launch
    from dex_scale.cluster.commands import server_launch

    experiment = config()
    experiment.learner = experiment.rollout = "dex_rl"
    experiment.asset_trees = {"robot": "hf://datasets/o/assets@" + "a" * 40 + "/robots/robot/v1"}
    servers = ["node0:9000", "node1:9000"]
    clients = {server: Mock() for server in servers}
    events = []

    def claim(server):
        events.append(("claim", server))
        if failure == "claim" and server == servers[1]:
            raise DexScaleClientError("busy", server, status_code=409, payload={"unavailable": {"0": "other"}})

    def setup(config, destinations, *, strict_paths):
        assert events == [("claim", server) for server in servers]
        assert strict_paths and destinations == servers
        events.append(("setup", None))
        if failure == "setup":
            raise DexScaleClientError("setup failed", servers[0])

    def fetch(config, destinations, run_name):
        assert events[-1] == ("setup", None)
        events.append(("fetch", None))
        if failure == "fetch":
            raise DexScaleClientError("fetch failed", servers[0])
        if failure == "interrupt":
            raise KeyboardInterrupt()

    def submit(server, payload, *, timeout):
        assert ("fetch", None) in events
        assert payload["skip_setup"]
        events.append(("submit", server))
        if failure == "submit" and server == servers[0]:
            raise DexScaleClientError("lost response", server)
        return {"state": "submitted", "process": {"name": payload["script_name"]}, "timings_s": {}}

    for server, client in clients.items():
        client.claim_workers.side_effect = lambda *args, server=server: claim(server)
        client.launch_experiment.side_effect = lambda payload, timeout, server=server: submit(
            server, payload, timeout=timeout
        )
        client.discover_ip.return_value = "10.0.0.5"
    if failure == "discovery":
        clients[servers[0]].discover_ip.side_effect = DexScaleClientError("unreachable", servers[0])
    monkeypatch.setattr(client_launch, "DexScaleClient", lambda server, **kwargs: clients[server])
    monkeypatch.setattr(server_launch, "DexScaleClient", lambda server, **kwargs: clients[server])
    monkeypatch.setattr(server_launch, "_validate_gpus", lambda *args: True, raising=False)
    monkeypatch.setattr(server_launch, "run_setup", setup, raising=False)
    monkeypatch.setattr(server_launch, "fetch_asset_trees", fetch)
    monkeypatch.setattr(server_launch, "validate_rendezvous", Mock(return_value=32123))
    if failure == "args":
        monkeypatch.setattr(server_launch, "_build_orchestrator_args", Mock(side_effect=ValueError("bad args")))
    kwargs = {
        "run_name": "test_run",
        "skip_setup": False,
        "wait": False,
        "submit_only": True,
        "shutdown_on_exit": False,
        "boot_timeout": 600,
        "profile_learner": False,
        "profile_delay": 30,
        "profile_duration": 30,
    }
    if failure in {"interrupt", "args"}:
        with pytest.raises(KeyboardInterrupt if failure == "interrupt" else ValueError):
            server_launch.run_server_launch(experiment, servers, **kwargs)
    else:
        assert server_launch.run_server_launch(experiment, servers, **kwargs) == int(failure is not None)
    for rank, client in enumerate(clients.values()):
        expected_cleanup = failure not in {None, "submit"} and (failure != "claim" or rank == 0)
        assert client.cancel_pending_launch.call_count == int(expected_cleanup)
        if expected_cleanup:
            client.cancel_pending_launch.assert_called_once_with("test_run")
        if failure not in {None, "submit"}:
            client.launch_experiment.assert_not_called()
