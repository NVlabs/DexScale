"""Independent fixed-cohort jobs must never borrow another job's rendezvous store."""

import multiprocessing
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.distributed.elastic.rendezvous import RendezvousParameters
from torch.distributed.elastic.rendezvous.c10d_rendezvous_backend import create_backend
from torch.distributed.elastic.rendezvous.utils import _parse_rendezvous_config

from dex_scale.cluster.config import ExperimentConfig, NodeConfig
from dex_scale.orchestration.learner_manager import LearnerManager


def _command(name: str, **kwargs: object) -> list[str]:
    return LearnerManager(
        task="Task",
        envs_per_rollout=1,
        learner_gpus=["cuda:0", "cuda:1"],
        logdir="/tmp",
        buffer_name=name,
        experiment_name="same_config",
        run_name=name,
        **kwargs,
    )._build_command()


def _flag(command: list[str], key: str) -> str:
    return command[command.index(key) + 1]


def _store_worker(command: list[str], pipe) -> None:
    try:
        params = RendezvousParameters(
            backend="c10d",
            endpoint=_flag(command, "--rdzv_endpoint"),
            run_id=_flag(command, "--rdzv_id"),
            min_nodes=1,
            max_nodes=1,
            **(_parse_rendezvous_config(_flag(command, "--rdzv_conf")) | {"read_timeout": 3}),
        )
        _, store = create_backend(params)
        dist.init_process_group(
            "gloo", store=dist.PrefixStore(params.run_id, store), rank=0, world_size=1, timeout=timedelta(seconds=3)
        )
        pipe.send(("ready", store.port))
        while pipe.recv() == "step":
            store.set(params.run_id + "/progress", "alive")
            value = torch.tensor(1)
            dist.all_reduce(value)
            pipe.send(("step", value.item()))
        dist.destroy_process_group()
    except Exception as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        pipe.close()


def _start(command):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_store_worker, args=(command, child))
    process.start()
    child.close()
    assert parent.poll(30), "rendezvous worker did not answer"
    return process, parent, parent.recv()


def _stop(process, pipe):
    if process.is_alive():
        try:
            pipe.send("stop")
        except (BrokenPipeError, EOFError):
            pass
        process.join(5)
    if process.is_alive():
        process.kill()
        process.join(5)
    pipe.close()


def test_default_jobs_own_independent_stores_and_survive_peer_completion():
    a, pa, ready_a = _start(_command("job_a"))
    try:
        b, pb, ready_b = _start(_command("job_b"))
        try:
            assert ready_a[0] == ready_b[0] == "ready"
            assert ready_a[1] != ready_b[1], "different run IDs still shared the TCPStore owner"
            _stop(a, pa)
            pb.send("step")
            assert pb.poll(10)
            assert pb.recv() == ("step", 1)
        finally:
            _stop(b, pb)
    finally:
        if a.is_alive():
            _stop(a, pa)


def test_explicit_port_cannot_silently_join_another_job():
    a, pa, ready = _start(_command("job_owner", master_port=0))
    try:
        assert ready[0] == "ready"
        b, pb, result = _start(_command("job_collision", master_port=ready[1]))
        try:
            assert result[0] == "error", "occupied explicit port silently attached to another job"
            assert "C10d store" in result[1]
        finally:
            _stop(b, pb)
    finally:
        _stop(a, pa)


def test_multinode_direct_runner_requires_a_shared_selected_port():
    with pytest.raises(ValueError, match="master_port.*multi-node"):
        _command("job", distributed=True, world_size=2, master_port=0)


def test_multinode_port_taken_after_preflight_fails_without_disrupting_owner():
    from dex_scale.utils.rendezvous_probe import RendezvousProbe, probe_rendezvous

    with RendezvousProbe(0) as probe:
        probe_rendezvous("127.0.0.1", probe.port, probe.token)
        selected_port = probe.port
    # Another job wins the gap between the reachability probe and torchrun.
    owner, owner_pipe, ready = _start(_command("handoff_winner", master_port=selected_port))
    try:
        assert ready == ("ready", selected_port)
        contender, contender_pipe, result = _start(_command(
            "handoff_loser", distributed=True, rank=0, world_size=2, master_port=selected_port,
        ))
        try:
            assert result[0] == "error"
            assert "C10d store" in result[1]
            owner_pipe.send("step")
            assert owner_pipe.poll(10)
            assert owner_pipe.recv() == ("step", 1)
        finally:
            _stop(contender, contender_pipe)
    finally:
        _stop(owner, owner_pipe)


def test_default_experiment_requests_an_automatic_port():
    cfg = ExperimentConfig(
        name="job",
        tasks=["Task"],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:1"],
            envs_per_rollout=1,
            replay_buffer={"capacity_slots": 1},
            learner_batch_slots=1,
        ),
    )
    assert cfg.master_port == 0


@pytest.mark.parametrize("rank", [0, 1])
def test_only_node_zero_owns_multinode_store(rank):
    command = _command("job", distributed=True, rank=rank, world_size=2, master_port=32123)
    conf = _parse_rendezvous_config(_flag(command, "--rdzv_conf"))
    assert conf["is_host"] == str(rank == 0).lower()


@pytest.mark.parametrize("server_owned", [False, True])
def test_multinode_dispatch_propagates_selected_port_without_mutating_config(monkeypatch, server_owned):
    from unittest.mock import Mock

    from dex_scale.cluster.commands import launch, server_launch

    cfg = ExperimentConfig(
        name="job",
        tasks=["Task"],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:1"],
            envs_per_rollout=1,
            replay_buffer={"capacity_slots": 1},
            learner_batch_slots=1,
        ),
    )
    servers = ["node0:9000", "node1:9000"]
    clients = {server: Mock() for server in servers}
    for client in clients.values():
        client.discover_ip.return_value = "10.0.0.1"
        client.network_preflight.return_value = {"token": "identity", "port": 32123}
        client.claim_workers.return_value = {"claimed": [0], "unavailable": {}}
        client.startup_status.return_value = {"state": "training"}
        client.run_script.side_effect = lambda **kw: {"process": {"name": kw["name"]}}
        client.launch_experiment.side_effect = lambda payload, **kw: {
            "state": "submitted",
            "process": {"name": payload["script_name"]},
            "timings_s": {},
        }
    for module in (launch, server_launch):
        monkeypatch.setattr(module, "DexScaleClient", lambda server, **kw: clients[server])
    monkeypatch.setattr(launch, "_validate_gpus", lambda *args: True)
    monkeypatch.setattr(launch, "_validate_local_learner_gpu_uniqueness", lambda *args: True)
    monkeypatch.setattr(launch.time, "sleep", lambda _: None)
    assert launch.run_launch(cfg, servers, skip_setup=True, server_launch=server_owned) == 0
    for client in clients.values():
        if server_owned:
            payload = client.launch_experiment.call_args.args[0]
            args = payload["args"]
            assert payload["config"]["master_port"] == 32123
        else:
            args = client.run_script.call_args.kwargs["args"]
        assert _flag(args, "--master_port") == "32123"
    assert cfg.master_port == 0
