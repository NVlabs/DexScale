"""Ordinary learner subprocesses train from a continuously routed IPC collector."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
import time
import traceback
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import torch
import yaml

from dex_scale.elastic.topology import Node
from dex_scale.lifecycle.learner_session import ExperimentStopped
from dex_scale.lifecycle.learner_slot import learner_slot
from dex_scale.orchestration.elastic_learner_manager import ElasticLearnerManager
from dex_scale.orchestration.learner_manager import LearnerManager
from dex_scale.orchestration.remote_learner_manager import RemoteLearnerManager
from dex_scale.replay_buffers.slot_manager import StorageShutdown
from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.utils.env_info_sharing import EnvInfoSharing
from tests.test_elastic_nccl import _off_policy_config, _policy_config

pytestmark = pytest.mark.gpu


class SyntheticCollector(DexRLRollout):
    def create_environment(self):
        return None

    def create_policy_wrapper(self):
        from dex_rl.algos.registry import assemble_rollout_policy, get_config_class
        from dex_rl.utils.distributed import DistributedContext
        from dex_rl.utils.env import EnvInfo
        from neural_blocks.utils.yaml_load import load_yaml

        if self.rollout_policy is not None:
            return self.rollout_policy.policy
        experiment = load_yaml(self.config["config"])
        algorithm = experiment["algorithm"]
        self._exp = get_config_class(algorithm).from_dex_rl_cfg(
            experiment, task_id=self.task, algorithm=algorithm,
            num_envs=self.config["envs_per_rollout"], device=str(self.device),
        )
        self._exp.set_env_info(EnvInfo.from_dict(self.get_env_info())).resolve_env_info()
        self.rollout_policy = assemble_rollout_policy(
            algorithm, exp=self._exp, dist_ctx=DistributedContext(device=str(self.device)),
        )
        return self.rollout_policy.policy

    def _build_info_tensor_specs(self) -> dict[str, dict[str, Any]]:
        # Synthetic transitions have no environment diagnostics to discover.
        return {}

    def get_networks_for_sharing(self):
        return {}

    def get_env_info(self) -> dict:
        return {
            "obs_shape": (4,),
            "action_shape": (2,),
            "obs_shape_metadata": {"is_dict": False},
            "obs_groups": {"obs": ["obs"]},
            "obs_space_shapes": {"obs": (4,)},
            "info_tensor_specs": self.info_tensor_specs,
        }

    def fill_buffer(self, start: int, count: int) -> None:
        storage = self.storage
        for row in range(storage.config.timesteps):
            values = {
                "observations": torch.randn(count, 4, device=self.device),
                "actions": torch.zeros(count, 2, device=self.device),
                "rewards": torch.ones(count, device=self.device),
                "dones": torch.zeros(count, dtype=torch.bool, device=self.device),
            }
            for spec in storage.config.extra_tensors:
                if spec.per_timestep and not spec.is_scalar_aggregate:
                    values[spec.name] = torch.full(
                        (count, *spec.shape),
                        float(spec.name == "scale"),
                        dtype=getattr(torch, spec.dtype),
                        device=self.device,
                    )
            storage.write_timestep(start, count, row, **values)
            if storage.config.trailing_steps:
                self._write_trailing_rows(count, values)
        storage.set_last_obs(start, count, torch.randn(count, 4, device=self.device))
        storage.set_last_dones(start, count, torch.zeros(count, dtype=torch.bool, device=self.device))
        for spec in storage.config.extra_tensors:
            if not spec.per_timestep:
                storage.set_batch_tensor(
                    spec.name,
                    start,
                    count,
                    torch.zeros((count, *spec.shape), dtype=getattr(torch, spec.dtype), device=self.device),
                )
        time.sleep(0.005)


def _collect(name: str, config: str, worker_id: int, stop, errors,
             metadata_connection: dict[str, str | int | float]) -> None:
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    collector = SyntheticCollector(
        {
            "task": "elastic-test",
            "buffer_name": name,
            "config": config,
            "envs_per_rollout": 4,
            "device": "cuda:0",
            "elastic": True,
            "metadata_connection": metadata_connection,
            "startup_timeout": 60,
            "worker_id": worker_id,
        }
    )
    try:
        collector._share_env_info()
        collector.policy = collector.create_policy_wrapper()
        collector.connect_learner(timeout=60)
        if collector.policy_manager.inference_policy == "shared":
            assert collector.policy_manager.sync_strategy == "alias"
        while not stop.is_set():
            try:
                collector.collect_rollout()
            except StorageShutdown:
                # The node's last learner left: wait for a new allocation on this node.
                collector.disconnect_learner()
                collector.connect_learner(timeout=60)
    except ExperimentStopped:
        pass
    except BaseException:
        traceback.print_exc()
        errors.put(traceback.format_exc())
    finally:
        collector.disconnect_learner()


@pytest.mark.parametrize(
    "collectors,inference_policy,remote,window_mode,initial_gpus,retire_original",
    [
        (1, "shared", False, "default", ("cuda:0",), False),
        (3, "frozen", False, "default", ("cuda:0",), False),
        (1, "frozen", True, "default", ("cuda:0",), False),
        (1, "shared", False, "logical", ("cuda:0",), False),
        (1, "frozen", True, "trailing", ("cuda:0",), False),
        (1, "shared", False, "default", ("cuda:0", "cuda:1"), False),
        (1, "frozen", False, "default", ("cuda:0",), True),
        (1, "shared", False, "default", ("cuda:0",), True),
        (1, "shared", True, "default", ("cuda:0",), True),
    ],
)
def test_running_job_grows_its_buffer_and_shrinks_without_restarting_survivor(
    tmp_path,
    collectors: int,
    inference_policy: str,
    remote: bool,
    window_mode: str,
    initial_gpus: tuple[str, ...],
    retire_original: bool,
) -> None:
    library = os.environ.get("DEX_SCALE_TEST_NCCL")
    if not library or torch.cuda.device_count() < 2:
        pytest.skip("Select NCCL >= 2.29 and two CUDA devices")
    if window_mode == "logical":
        # Logical windows stay single-shard; a shared elastic allocation has many.
        pytest.skip("window_mode=logical requires one learner shard")
    if remote:
        # A remote learner owns its own node's allocation under the same buffer
        # name; on loopback that is this host's live allocation, which the session
        # owner lock rightly refuses. Multi-host admission needs two hosts.
        pytest.skip("loopback 'remote' shares the host's allocation namespace")
    name = f"elastic_job_{uuid4().hex}"
    config = tmp_path / "learner.yaml"
    experiment = {
        "algorithm": "ppo",
        "rollout_horizon": 2,
        "policy": _policy_config(),
        "save_interval": 100000,
        "algo_cfg": {
            "num_updates": 100000,
            "num_epochs": 1,
            "minibatch_size": 8,
            "seq_length": 1,
            "shuffle_data": False,
            "amp": False,
            "optimizer": {"type": "torch.optim.Adam", "lr": 0.0003},
            "normalization": {
                "obs": {"enabled": False},
                "value": {"enabled": False},
                "reward": {"enabled": False},
                "advantage": {"enabled": True, "scope": "rollout"},
            },
        },
    }
    if window_mode != "default":
        policy, cfg, q_critic = _off_policy_config("sac")
        cfg.update(n_step=3, gradient_steps=1, num_updates=100000)
        cfg["replay"]["min_complete_slots"] = 4
        cfg["lr_scheduler"]["num_updates"] = 100000
        experiment.update(
            algorithm="sac", policy=policy, algo_cfg=cfg, q_critic=q_critic, buffer={"window_mode": window_mode}
        )
    config.write_text(yaml.safe_dump(experiment, sort_keys=False))
    lines = deque(maxlen=100)
    http_server = http_thread = server = None
    target_server = None
    if remote:
        from werkzeug.serving import make_server

        from dex_scale.server.server import DexScaleServer
        from dex_scale.server.http_api import DexScaleServerHTTPAPI

        server = DexScaleServer()
        http_server = make_server("127.0.0.1", 0, DexScaleServerHTTPAPI(server).app, threaded=True)
        http_thread = threading.Thread(target=http_server.serve_forever, daemon=True)
        http_thread.start()
        target_server = f"127.0.0.1:{http_server.server_port}"
    expanded_gpus = ["cuda:1"]

    def output(stream, label: str) -> None:
        for line in stream:
            lines.append(f"{label}: {line}")

    def factory(placement, connection, shard_layout):
        settings = {
            "task": "elastic-test",
            "envs_per_rollout": 4,
            "learner_gpus": [placement.slot],
            "logdir": str(tmp_path),
            "buffer_name": name,
            "shard_layout": shard_layout,
            "experiment_name": name,
            "learner": "dex_rl",
            "config_file": str(config),
            "run_name": name,
            "capacity_slots": 32,
            "learner_batch_slots": 4 if window_mode == "default" else None,
            "elastic_connection": asdict(connection),
            # One collector feeds two learner GPUs: it must spill into the foreign
            # shard once its own is full (``require`` would starve the joiner).
            "replay_buffer": json.dumps({"learner_read": "copy_out", "round_slots": 4 * collectors,
                                         "claim_locality": "prefer"}),
            "startup_timeout": 60,
            "learner_inference_policy": inference_policy,
        }
        if placement.node == "local":
            return LearnerManager(**settings)
        return RemoteLearnerManager(placement.node, settings)

    manager = ElasticLearnerManager(
        node=Node(
            "local",
            collectors=tuple(f"0:{i}" for i in range(collectors)),
            learners=initial_gpus,
        ),
        buffer_name=name,
        run_id=name,
        factory=factory,
        library=library,
        timeout=60,
    )
    context = mp.get_context("spawn")
    stop, errors = context.Event(), context.Queue()
    writers = []

    def progress(minimum: int) -> dict:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            assert all(writer.is_alive() for writer in writers), list(lines)
            assert manager.is_alive(), list(lines)
            status = manager.status()
            if status["replay"]["trained_transitions"] >= minimum:
                return status
            time.sleep(0.03)
        pytest.fail("Training stopped making progress:\n" + "".join(lines))

    try:
        assert manager.start(output)
        writers = [context.Process(target=_collect, args=(
            name, str(config), i + 1, stop, errors, asdict(manager.metadata_connection())))
            for i in range(collectors)]
        EnvInfoSharing.expect_tasks(name, ["elastic-test"], {})   # as the orchestrator does after submission
        for writer in writers:
            writer.start()
        assert manager.wait_for_ready(timeout=60), "".join(lines)
        first = progress(24)
        assert first["replay"]["shards"] == len(initial_gpus)
        pid = first["learners"][0]["pid"]
        first_name = f"{name}_shard{first['learners'][0]['shard']}"
        discovery = Path(f"/tmp/{first_name}_cuda_handles.pkl").read_bytes()
        if remote and window_mode == "default":
            with learner_slot(str(torch.cuda.get_device_properties(1).uuid), "occupied"):
                with pytest.raises(RuntimeError, match="exited before successful client drain"):
                    manager.resize(server=target_server, gpus=expanded_gpus)
            assert manager.status()["state"] == "ready"
            assert manager.status()["learners"][0]["pid"] == pid
            progress(first["replay"]["trained_transitions"] + 24)
        expanded = manager.resize(server=target_server, gpus=expanded_gpus)
        assert expanded["replay"]["capacity_slots"] == 64
        assert expanded["replay"]["shards"] == 2
        assert expanded["learners"][0]["pid"] == pid
        grown = progress(expanded["replay"]["trained_transitions"] + 32)
        removed_index = 0 if retire_original else 1
        removed = grown["learners"][removed_index]["pid"]
        survivor = grown["learners"][1 - removed_index]
        survivor_name = f"{name}_shard{survivor['shard']}"
        survivor_discovery = Path(f"/tmp/{survivor_name}_cuda_handles.pkl").read_bytes()
        shrink_gpus = ["cuda:0"] if retire_original else expanded_gpus
        shrink_server = None if retire_original else target_server
        shrunk = manager.resize(server=shrink_server, gpus=shrink_gpus, shrink=True)
        assert shrunk["replay"]["capacity_slots"] == 32
        assert shrunk["replay"]["trained_transitions"] >= grown["replay"]["trained_transitions"]
        assert shrunk["learners"][0]["pid"] == survivor["pid"]
        assert not Path(f"/proc/{removed}").exists()
        assert Path(f"/tmp/{survivor_name}_cuda_handles.pkl").read_bytes() == survivor_discovery
        if retire_original:
            assert list((tmp_path / name / "nn").glob("last_*.pth"))
            assert not (tmp_path / name / "nn" / "final_checkpoint.txt").exists()
        if retire_original and remote:
            # Data never crosses nodes: with no learner left on the collectors'
            # node, their allocation is gone and they wait for a new local learner.
            assert manager.is_alive()
            assert shrunk["state"] == "ready"
            assert all(writer.is_alive() for writer in writers)
            assert not Path(f"/tmp/{name}_config.json").exists()
            with pytest.raises(ValueError, match="at least one learner"):
                manager.resize(server=target_server, gpus=["cuda:1"], shrink=True)
            regrown = manager.resize(gpus=["cuda:0"])
            assert regrown["learners"][1]["pid"] != removed
            progress(regrown["replay"]["trained_transitions"] + 24)
        else:
            progress(shrunk["replay"]["trained_transitions"] + 24)
            if not retire_original:
                assert Path(f"/tmp/{first_name}_cuda_handles.pkl").read_bytes() == discovery
            regrown = manager.resize(server=shrink_server, gpus=shrink_gpus)
            assert regrown["learners"][1]["pid"] != removed
            assert regrown["replay"]["capacity_slots"] == 64
            progress(regrown["replay"]["trained_transitions"] + 32)
    except BaseException:
        print("".join(lines))
        raise
    finally:
        stop.set()
        manager.request_experiment_stop()
        manager.stop(sigint_timeout=5.0)
        for writer in writers:
            if writer.pid is not None:
                writer.join(timeout=15)
                if writer.is_alive():
                    writer.kill()
                    writer.join(timeout=5)
        EnvInfoSharing.cleanup(name)
        if http_server is not None:
            for script in server.list_scripts():
                if script["running"]:
                    server.stop_script(script["name"])
            http_server.shutdown()
            http_server.server_close()
            http_thread.join(timeout=5)
    assert all(writer.exitcode == 0 for writer in writers)
    assert errors.empty(), errors.get_nowait()
