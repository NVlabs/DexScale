"""Real IPC writers, sharded owners and NCCL updates over completed tails."""

import multiprocessing as mp
import queue
import traceback
import uuid
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from dex_rl.buffers.slot_table import Status
from torch.nn.parallel import DistributedDataParallel

from dex_scale.rollouts.dex_rl import DexRLRollout
from dex_scale.replay_buffers.tensor_store import StorageTensorSpec
from dex_scale.replay_buffers.config import BufferConfig
from dex_scale.replay_buffers.config import SharedStorageConfig
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer
from tests._raw_gather import gather_windows

pytestmark = [
    pytest.mark.replay_buffer,
    pytest.mark.gpu,
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="two GPUs required"),
]


def config(name, rank, shards, horizon, p2p):
    return SharedStorageConfig(
        buffer_name=name,
        device=f"cuda:{rank % 2}",
        timesteps=horizon,
        max_num_slots=224 if shards == 2 else 528,
        num_shards=shards,
        shard_index=rank,
        input_shape=(2,),
        output_shape=(1,),
        use_separate_process=p2p,
        trailing_steps={"observations": 3, "rewards": 2, "critic_obs": 3, "terminated": 2},
        extra_tensors=[StorageTensorSpec("critic_obs", (3,)), StorageTensorSpec("terminated", (), dtype="bool")],
        replay_buffer=BufferConfig(
            window_mode="trailing",
            retention="RecycleOldest",
            round_slots=32 if shards == 2 else 48,
            min_complete_slots=1,
            claim_locality="prefer",   # one cuda:0 writer stands in for a writer per shard
        ),
    )


def owner(name, rank, shards, horizon, p2p, init_file, ready, written, finished, stop, results):
    gpu = None
    try:
        torch.cuda.set_device(rank % 2)
        gpu = SharedGPUStorage(config(name, rank, shards, horizon, p2p), role="owner", verbose=False)
        reader = SharedSlotBuffer(gpu, slots=gpu.config.replay_buffer.round_slots)
        ready.put(rank)
        assert written.wait(90), "writer did not publish"
        # All owners must have a complete local slot, even if the first claim
        # crosses a boundary and later claims route into other shards.
        anchors, starts = reader.draw_window_anchors(32, 4, timeout=15)
        assert (anchors >= rank * gpu.slots_per_shard).all()
        assert (anchors < (rank + 1) * gpu.slots_per_shard).all()
        data = gather_windows(
            gpu, anchors, starts[:, None] + torch.arange(4, device=gpu.device), ["observations", "critic_obs"]
        )
        torch.testing.assert_close(
            data["observations"][:, 3] - data["observations"][:, 0], torch.full_like(data["observations"][:, 0], 3)
        )
        torch.testing.assert_close(
            data["critic_obs"][..., :2] - data["observations"], torch.full_like(data["observations"], 100)
        )
        assert gpu.tensor_store.core_tensors["actions"].shape[0] == horizon
        reader.finish_window_draw(anchors, 4)
        if shards == 2:
            dist.init_process_group(
                "nccl", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
            )
            torch.manual_seed(11)
            net = DistributedDataParallel(torch.nn.Linear(2, 1, device=gpu.device), device_ids=[rank])
            optimizer = torch.optim.SGD(net.parameters(), lr=1e-7)
            before = net.module.weight.detach().clone()
            for _ in range(4):
                anchors, starts = reader.draw_window_anchors(16, 4, timeout=10)
                batch = gather_windows(gpu, anchors, starts, ["observations"])["observations"]
                reader.finish_window_draw(anchors, 4)
                optimizer.zero_grad(set_to_none=True)
                net(batch).square().mean().backward()
                optimizer.step()
            assert not torch.equal(before, net.module.weight)
            copies = [torch.empty_like(net.module.weight) for _ in range(2)]
            dist.all_gather(copies, net.module.weight.detach())
            torch.testing.assert_close(copies[0], copies[1], rtol=0, atol=0)
            dist.destroy_process_group()
        results.put({"rank": rank, "read": True})
        assert finished.wait(90), "writer did not clean up"
        assert not (gpu.metadata.slot_status == Status.FILLING).any()
        assert not gpu.metadata.slot_lease_count.any()
        results.put({"rank": rank, "clean": True})
        stop.wait(90)
    except BaseException:
        results.put({"error": traceback.format_exc(), "rank": rank})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        if gpu is not None:
            gpu.close()
            gpu.unlink()


def writer(name, shards, horizon, p2p, written, release, finished, results):
    gpu = None
    try:
        torch.cuda.set_device(0)
        cfg = SharedGPUStorage.load_config(name)
        gpu = SharedGPUStorage(cfg, role="writer", verbose=False)
        rollout = object.__new__(DexRLRollout)
        rollout.storage = gpu
        rollout._pending_rollouts = []
        count = cfg.replay_buffer.round_slots
        step = 0
        first_crossed = False
        # First fill all available claim blocks in allocator order, then stop
        # as soon as every shard has at least one published slot. No manual
        # tensor attachment or bypass of the allocator/publication path.
        for _ in range(30):
            start, n = gpu.claim_slots(77, count, block=False)
            assert n == count, "insufficient room for tails"
            first_crossed |= len(gpu._shard_segments(start, n)) > 1
            for row in range(horizon):
                values = torch.arange(n, device="cuda:0").float() + step * 1000
                fields = {
                    "observations": values[:, None].expand(-1, 2),
                    "critic_obs": (values + 100)[:, None].expand(-1, 3),
                    "rewards": values,
                    "terminated": torch.zeros(n, dtype=torch.bool, device="cuda:0"),
                    "actions": torch.ones(n, 1, device="cuda:0"),
                    "dones": torch.zeros(n, dtype=torch.bool, device="cuda:0"),
                }
                # Divide the temporal scale so each successive observation
                # differs by one, preserving env identity in fractional part.
                fields["observations"] = fields["observations"] / 1000
                fields["critic_obs"] = fields["observations"][:, :1].expand(-1, 3) + 100
                gpu.add_pre_step(start, n, row, observations=fields["observations"], dones=fields["dones"])
                gpu.add_post_step(
                    start,
                    n,
                    row,
                    actions=fields["actions"],
                    rewards=fields["rewards"],
                    critic_obs=fields["critic_obs"],
                    terminated=fields["terminated"],
                )
                rollout._write_trailing_rows(n, fields)
                step += 1
            assert rollout.complete_rollout(start, n, policy_version=step)
            complete = [
                bool(
                    (
                        gpu.metadata.slot_status[r * gpu.slots_per_shard : (r + 1) * gpu.slots_per_shard]
                        == Status.COMPLETE
                    ).any()
                )
                for r in range(shards)
            ]
            if all(complete) and first_crossed:
                break
        else:
            raise AssertionError("no complete pool on all shards")
        results.put({"writer": True, "crossed": first_crossed, "p2p_shards": list(gpu.p2p_processes)})
        written.set()
        assert release.wait(90)
        rollout._discard_pending_rollouts()
        assert not (gpu.metadata.slot_status == Status.FILLING).any()
        finished.set()
    except BaseException:
        results.put({"error": traceback.format_exc(), "writer": True})
        written.set()
        finished.set()
    finally:
        if gpu is not None:
            gpu.close()


@pytest.mark.parametrize(
    "shards,horizon,p2p",
    [(2, 1, False), (2, 4, False), (2, 1, True), (2, 4, True), (3, 1, False), (3, 1, True)],
)
def test_trailing_multishard(shards, horizon, p2p, tmp_path):
    ctx = mp.get_context("spawn")
    ready, results = ctx.Queue(), ctx.Queue()
    written, release, finished, stop = [ctx.Event() for _ in range(4)]
    name = f"trailing_shards_{uuid.uuid4().hex[:10]}"
    processes = []

    def receive(q):
        try:
            result = q.get(timeout=120)
        except queue.Empty:
            pytest.fail("subprocess timeout")
        if isinstance(result, dict) and "error" in result:
            pytest.fail(result["error"])
        return result

    try:
        for rank in range(shards):
            process = ctx.Process(
                target=owner,
                args=(
                    name,
                    rank,
                    shards,
                    horizon,
                    p2p,
                    str(tmp_path / "nccl"),
                    ready,
                    written,
                    finished,
                    stop,
                    results,
                ),
            )
            process.start()
            processes.append(process)
            assert receive(ready) == rank
        process = ctx.Process(target=writer, args=(name, shards, horizon, p2p, written, release, finished, results))
        process.start()
        processes.append(process)
        observations = [receive(results) for _ in range(shards + 1)]
        assert sum(r.get("read", False) for r in observations) == shards
        writer_report = next(r for r in observations if "writer" in r)
        assert writer_report["crossed"]
        if p2p:
            assert set(writer_report["p2p_shards"]) == set(range(shards))
        release.set()
        assert all(receive(results)["clean"] for _ in range(shards))
        # IPC consumers and their copy helpers must detach before owners free
        # the shared allocations; cleanup assertions alone do not prove that.
        processes[-1].join(timeout=30)
        assert processes[-1].exitcode == 0
        stop.set()
        for process in processes[:-1]:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        release.set()
        finished.set()
        stop.set()
        written.set()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        ready.close()
        results.close()
