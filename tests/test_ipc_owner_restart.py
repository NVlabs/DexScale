"""A loaded rollout reconnects after the exporting learner process has exited."""

import multiprocessing as mp
import traceback
import uuid

import pytest
import torch

from dex_scale.policy_sharing.shared_policy import SharedPolicy
from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA IPC requires a GPU"),
]


def _config(name, num_shards=1, shard_index=0):
    return SharedStorageConfig(
        buffer_name=name,
        timesteps=1,
        max_num_slots=4,
        input_shape=(3,),
        output_shape=(2,),
        device="cuda:0",
        use_separate_process=False,
        num_shards=num_shards,
        shard_index=shard_index,
    )


def _network():
    return torch.nn.LSTM(3, 4).cuda().requires_grad_(False)


def _owner(connection, name, generation, inference_policy, num_shards):
    owners = []
    policy = None
    try:
        for shard in range(num_shards):
            owners.append(SharedGPUStorage(_config(name, num_shards, shard), verbose=False))
        model = _network()
        for parameter in model.parameters():
            parameter.fill_(generation / 10)
        policy = SharedPolicy(
            f"{name}_policy",
            {"model": model},
            torch.device("cuda:0"),
            inference_policy=inference_policy,
        )
        policy.publish()
        expected = model(torch.ones(2, 1, 3, device="cuda:0"))[0].cpu().tolist()
        connection.send(("ready", expected))
        assert connection.poll(40), "client did not write"
        assert connection.recv() == "verify"
        for storage in owners:
            torch.testing.assert_close(
                storage.tensor_store.get_core_tensor("observations")[0],
                torch.full((4 // num_shards, 3), generation, device="cuda:0", dtype=torch.float32),
            )
        connection.send(("verified", None))
        assert connection.poll(40), "client did not disconnect"
        assert connection.recv() == "close"
        assert owners[0].metadata.get_active_writer_connections() == 0
        assert int(policy.version_counter[1]) == 0
        policy.close()
        policy.unlink()
        policy = None
        for storage in owners:
            storage.close()
            storage.unlink()
        owners.clear()
        connection.send(("closed", None))
    except BaseException:
        connection.send(("error", traceback.format_exc()))
        raise
    finally:
        if policy is not None:
            policy.close()
            policy.unlink()
        for storage in owners:
            storage.close()
            storage.unlink()
        connection.close()


def _receive(connection, expected):
    assert connection.poll(50), f"owner did not reach {expected}"
    state, value = connection.recv()
    assert state == expected, value
    return value


@pytest.mark.parametrize("inference_policy", ["shared", "frozen"])
@pytest.mark.parametrize("num_shards", [1, 2])
def test_loaded_rollout_reconnects_to_two_successive_owner_processes(inference_policy, num_shards, monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    name = f"restart_{uuid.uuid4().hex[:12]}"
    model = _network()
    model_identity = id(model)
    context = mp.get_context("spawn")

    for generation in (1, 2):
        parent, child = context.Pipe()
        owner = context.Process(target=_owner, args=(child, name, generation, inference_policy, num_shards))
        owner.start()
        child.close()
        writer = policy = None
        try:
            expected = torch.tensor(_receive(parent, "ready"), device="cuda:0")
            writer = SharedGPUStorage(_config(name, num_shards), role="writer", verbose=False)
            policy = SharedPolicy(
                f"{name}_policy",
                {"model": model},
                torch.device("cuda:0"),
                is_owner=False,
            )
            policy.load_policy(force=True)
            assert id(model) == model_identity
            torch.testing.assert_close(model(torch.ones(2, 1, 3, device="cuda:0"))[0], expected)
            start, count = writer.claim_slots(worker_id=7, num_slots=4)
            writer.write_timestep(
                start, count, 0, observations=torch.full((4, 3), generation, device="cuda:0", dtype=torch.float32)
            )
            assert writer.mark_complete(start, count)
            parent.send("verify")
            _receive(parent, "verified")

            policy.close()
            policy = None
            writer.close()
            writer = None
            parent.send("close")
            _receive(parent, "closed")
            owner.join(timeout=10)
            assert owner.exitcode == 0
            # No exporting process remains. The same module can still execute.
            torch.testing.assert_close(model(torch.ones(2, 1, 3, device="cuda:0"))[0], expected)
        finally:
            if policy is not None:
                policy.close()
            if writer is not None:
                writer.close()
            if owner.is_alive():
                owner.terminate()
                owner.join(timeout=10)
            parent.close()
