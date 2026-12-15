"""Loaded rollout loop reconnects to replacement learner processes through CUDA IPC."""

import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass
from threading import Thread
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
from dex_rl.buffers.slot_table import Status

from dex_scale.learners.base import Learner
from dex_scale.rollouts.base import Rollout
from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.policy_sharing.shared_policy import SharedPolicy
from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
from dex_scale.utils.ipc import signal_ready

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA IPC requires a GPU"),
]


def _owner_process(pipe, name, directory, version, inference_policy):
    session = LearnerSession(name, directory=directory)
    learner = None
    try:
        generation = session.begin()
        storage = SharedGPUStorage(
            SharedStorageConfig(
                buffer_name=name,
                timesteps=2,
                max_num_slots=4,
                input_shape=(3,),
                output_shape=(2,),
                device="cuda:0",
                use_separate_process=False,
            ),
            verbose=False,
        )
        model = torch.nn.Linear(3, 2, device="cuda:0").requires_grad_(False)
        model.weight.zero_()
        model.bias.fill_(version)
        policy = SharedPolicy(
            f"{name}_policy", {"model": model}, torch.device("cuda:0"), inference_policy=inference_policy
        )
        policy.publish()
        learner = SimpleNamespace(
            _shutdown_done=False,
            _iteration_stop=None,
            _session=session,
            _connection_generation=generation,
            _ready_shm_name=signal_ready(f"{name}_ready"),
            storage=storage,
            policy_manager=policy,
            _upload_checkpoint_to_wandb=lambda: None,
            _on_storage_drained=lambda: None,
            local_rank=0,
            rank=0,
            distributed=False,
        )
        session.publish_ready(generation, config_digest="same-loaded-rollout")
        pipe.send(("ready", generation))
        assert pipe.poll(40), "test did not request learner retirement"
        assert pipe.recv() == "retire"
        deadline = time.monotonic() + 30
        while storage.slot_manager.table.count(Status.COMPLETE) < 4:
            assert time.monotonic() < deadline, "rollout did not fill this allocation"
            time.sleep(0.01)
        torch.testing.assert_close(
            storage.tensor_store.get_core_tensor("actions"), torch.full((2, 4, 2), float(version), device="cuda:0")
        )
        Learner.on_shutdown(learner)
        assert session.read().state == "waiting", "successful drain did not permit learner replacement"
        pipe.send(("closed", generation))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
        raise
    finally:
        if learner is not None:
            Learner.on_shutdown(learner)
        session.release_owner()
        pipe.close()


@dataclass
class _Environment:
    steps: int = 0

    def step(self):
        self.steps += 1
        return torch.full((2, 3), float(self.steps), device="cuda:0")


class _Rollout(Rollout):
    def __init__(self, name, directory):
        super().__init__(
            {
                "task": "synthetic",
                "device": "cuda:0",
                "buffer_name": name,
                "worker_id": 7,
                "envs_per_rollout": 2,
                "metadata_timeout": 10,
            }
        )
        self._session = LearnerSession(name, directory=directory)
        self.env = _Environment()
        self.policy = torch.nn.Linear(3, 2, device="cuda:0").requires_grad_(False)
        self._env_info_cache = {"obs_shape_metadata": {"is_dict": False}}

    def create_environment(self):
        raise AssertionError("learner replacement rebuilt the loaded environment")

    def create_policy_wrapper(self):
        raise AssertionError("learner replacement rebuilt the loaded policy")

    def fill_buffer(self, start, count):
        for row in range(self.storage.config.timesteps):
            self.check_connection()
            observations = self.env.step()
            self.storage.write_timestep(
                start,
                count,
                row,
                observations=observations,
                actions=self.policy(observations),
                rewards=torch.zeros(count, device=self.device),
                dones=torch.zeros(count, dtype=torch.bool, device=self.device),
            )


def _receive(pipe, state):
    assert pipe.poll(50), f"learner did not reach {state}"
    actual, value = pipe.recv()
    assert actual == state, value
    return value


@pytest.mark.parametrize("inference_policy", ["shared", "frozen"])
def test_loaded_rollout_loop_survives_real_owner_process_replacement(tmp_path, monkeypatch, inference_policy):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    name = f"loop_gpu_{uuid4().hex[:12]}"
    rollout = _Rollout(name, tmp_path)
    env, model = rollout.env, rollout.policy
    errors = []

    def collect():
        try:
            rollout._run_continuous()
        except BaseException as error:
            errors.append(error)
        finally:
            rollout.disconnect_learner()

    thread = Thread(target=collect, daemon=True)
    context = mp.get_context("spawn")
    owners = []
    previous_steps = 0
    try:
        for version in (1, 2):
            parent, child = context.Pipe()
            process = context.Process(target=_owner_process, args=(child, name, tmp_path, version, inference_policy))
            process.start()
            child.close()
            owners.append((process, parent))
            generation = _receive(parent, "ready")
            if version == 1:
                rollout.connect_learner(timeout=20)
                thread.start()
            parent.send("retire")
            assert _receive(parent, "closed") == generation
            process.join(10)
            assert process.exitcode == 0
            assert thread.is_alive() and not errors, errors
            assert rollout.env is env and rollout.policy is model
            assert env.steps > previous_steps
            previous_steps = env.steps
            assert rollout._connection_generation == generation
            assert rollout.storage is None and rollout.policy_manager is None
            # The exporter exited; the loaded policy still has private weights.
            torch.testing.assert_close(
                model(torch.zeros(2, 3, device="cuda:0")), torch.full((2, 2), float(version), device="cuda:0")
            )
        rollout._session.stop()
        thread.join(5)
        assert not thread.is_alive()
        assert not errors
    finally:
        rollout._session.stop()
        if rollout.storage is not None:
            rollout.storage.metadata.request_shutdown()
        if thread.ident is not None:
            thread.join(5)
        assert not thread.is_alive(), "rollout did not exit during test cleanup"
        rollout.disconnect_learner()
        for process, pipe in owners:
            if process.is_alive():
                process.terminate()
                process.join(10)
            pipe.close()
