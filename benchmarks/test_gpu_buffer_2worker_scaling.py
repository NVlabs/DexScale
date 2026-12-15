"""
Test SharedGPUStorage with 2 parallel rollout workers.

Extends test_buffer_vs_plain.py pattern to multi-worker scenario.
Measures buffer write performance with cross-GPU contention.

IMPORTANT: Simulation runs on dedicated sim_stream (for optimal overlap).
Buffer writes use a separate buffer_stream for async cross-GPU transfers.
Event-based synchronization bridges sim_stream ↔ buffer_stream.
"""

import multiprocessing as mp
import time
from contextlib import ExitStack
from dataclasses import replace
from uuid import uuid4

import torch

from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer


def simulate_env_step(batch_size, obs_shape, device="cuda:0", sim_stream=None):
    """
    Simulate environment step on specified stream.
    Returns obs tensor and event that signals when obs is ready.
    
    Note: If sim_stream is provided, runs on that stream for async coordination.
    """
    if sim_stream is None:
        sim_stream = torch.cuda.current_stream(device)
    
    # Run on specified stream for async coordination
    with torch.cuda.stream(sim_stream):
        torch.cuda.nvtx.range_push("GPU Work 1 (physics)")
        x = torch.randn(batch_size, *obs_shape, device=device, dtype=torch.float32)
        for _ in range(5):
            x = torch.relu(x)
            x = x * 0.99 + torch.randn_like(x) * 0.01
            x = torch.tanh(x * 0.1)  
            x = x + torch.sin(x) * 0.05  
        torch.cuda.nvtx.range_pop()
        
        torch.cuda.nvtx.range_push("GPU Work 2 (rendering/obs)")
        obs = x + torch.randn_like(x) * 0.02
        for _ in range(3):
            obs = torch.relu(obs)
            obs = obs * 0.98 + torch.randn_like(obs) * 0.01
            obs = obs + torch.cos(obs) * 0.03 
        obs = torch.clamp(obs, -1.0, 1.0)
        torch.cuda.nvtx.range_pop()
        
        # Record event when obs is ready (NO synchronize!)
        torch.cuda.nvtx.range_push("Record Event (obs ready)")
        obs_ready_event = torch.cuda.Event()
        obs_ready_event.record(sim_stream)
        torch.cuda.nvtx.range_pop()
    
    return obs, obs_ready_event


def consume_horizons(readers, num_horizons, learner_device, *, train):
    """Keep source leases until simulated training (or an empty read) finishes.

    Owners and learners share this process. Writer subprocesses independently
    attach through IPC; their next claim supplies backpressure while a read is
    held. Separate buffers use one reader each, including the write-only case.
    """
    total_start = time.perf_counter()
    train_times = []
    for horizon_idx in range(num_horizons):
        wait_start = time.perf_counter()
        with ExitStack() as leases:
            batches = [leases.enter_context(reader.acquire_horizons(timeout=30.0))
                       for reader in readers]
            wait_time = (time.perf_counter() - wait_start) * 1000
            if train:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(torch.cuda.current_stream(learner_device)):
                    start.record()
                    for batch in batches:
                        x = batch["observations"].flatten(2)
                        for _ in range(5):
                            x = torch.relu(x)
                            x = x @ torch.randn(x.shape[-1], 256, device=learner_device)
                            x = torch.tanh(x)
                        loss = x.mean() + batch["actions"].mean() + batch["rewards"].mean()
                        (torch.randn_like(x) * loss * x).sum()
                    end.record()
        # Exiting the read contexts waits for GPU work before freeing sources.
        # Event timing therefore measures completed compute, not host enqueue.
        train_time = start.elapsed_time(end) if train else 0.0
        train_times.append(train_time)
        print(f"[Learner] Horizon {horizon_idx}: wait={wait_time:.1f}ms, train={train_time:.1f}ms")
    return {
        "process": "learner",
        "device": learner_device,
        "total_time": (time.perf_counter() - total_start) * 1000,
        "avg_train_time": sum(train_times) / len(train_times),
        "num_horizons": num_horizons,
    }


def worker_process(worker_id, buffer_name, num_envs, num_horizons, obs_shape, device, result_queue):
    """Collect on a simulation stream and publish each freshly claimed horizon."""
    storage = None
    pending = None
    try:
        torch.cuda.set_device(device)
        config = replace(SharedGPUStorage.load_config(buffer_name), device=device)
        storage = SharedGPUStorage(config, role="writer", verbose=False)
        circular_obs = [torch.zeros((num_envs, *obs_shape), device=device) for _ in range(10)]
        actions = torch.randn((num_envs, 1), device=device)
        rewards = torch.randn(num_envs, device=device)
        dones = torch.zeros(num_envs, dtype=torch.bool, device=device)
        sim_stream = torch.cuda.Stream(device=device)
        write_stream = torch.cuda.Stream(device=device)
        sim_stream.wait_stream(torch.cuda.current_stream(device))
        write_stream.wait_stream(torch.cuda.current_stream(device))
        copies_done = [None] * len(circular_obs)
        total_start = time.perf_counter()
        for horizon_idx in range(num_horizons):
            start, count = storage.claim_slots(worker_id, num_envs, timeout=30.0)
            pending = (start, count)
            with torch.cuda.nvtx.range(f"Worker{worker_id}_Horizon{horizon_idx}"):
                for row in range(config.timesteps):
                    index = row % len(circular_obs)
                    # A reused source must outlive its previous async clone/copy.
                    if copies_done[index] is not None:
                        sim_stream.wait_event(copies_done[index])
                    obs, _ = simulate_env_step(num_envs, obs_shape, device, sim_stream)
                    with torch.cuda.stream(sim_stream):
                        circular_obs[index].copy_(obs, non_blocking=True)
                        ready = torch.cuda.Event()
                        ready.record()
                    with torch.cuda.stream(write_stream):
                        write_stream.wait_event(ready)
                        storage.add_timestep(
                            start, count, row, observations=circular_obs[index],
                            actions=actions, rewards=rewards, dones=dones)
                        copies_done[index] = torch.cuda.Event()
                        copies_done[index].record()
                with torch.cuda.stream(write_stream):
                    if not storage.mark_complete(start, count):
                        raise RuntimeError("benchmark writer lost its claim before publication")
                pending = None
        torch.cuda.synchronize(device)
        total_time = (time.perf_counter() - total_start) * 1000
        result_queue.put({
            "worker_id": worker_id, "device": device, "total_time": total_time,
            "avg_time": total_time / num_horizons, "num_horizons": num_horizons,
        })
    except Exception as error:
        import traceback
        traceback.print_exc()
        result_queue.put({"worker_id": worker_id, "error": str(error)})
    finally:
        if storage is not None:
            try:
                storage.flush_pending_copies()
                torch.cuda.synchronize(device)
                if pending is not None:
                    storage.abandon_slots(*pending)
            finally:
                storage.close()


def run_workers(worker_devices, *, num_horizons, train, shard_mode=False):
    """Run the owner/consumer here and one IPC producer per worker device.

    ``shard_mode`` preserves the original comparison of separate per-worker
    buffers, all on cuda:1. It is not a distributed multi-learner shard test.
    Empty read scopes recycle those write-only buffers after publication.
    """
    learner_device = "cuda:1"
    num_envs, obs_shape, timesteps = 768, (100, 100, 1), 16
    torch.cuda.set_device(learner_device)
    context = mp.get_context("spawn")
    results = context.Queue()
    storages, readers, processes = [], [], []
    try:
        for index in range(len(worker_devices) if shard_mode else 1):
            config = SharedStorageConfig(
                timesteps=timesteps,
                max_num_slots=num_envs if shard_mode else num_envs * len(worker_devices),
                input_shape=obs_shape, output_shape=(1,), device=learner_device,
                buffer_name=f"two_worker_{uuid4().hex}_{index}",
            )
            storage = SharedGPUStorage(config, role="owner", verbose=False)
            storages.append(storage)
            readers.append(SharedSlotBuffer(storage, slots=config.max_num_slots, block=num_envs))
        for index, device in enumerate(worker_devices):
            storage = storages[index] if shard_mode else storages[0]
            process = context.Process(
                target=worker_process,
                args=(index + 1, storage.config.buffer_name, num_envs, num_horizons,
                      obs_shape, device, results))
            process.start()
            processes.append(process)
        learner_result = consume_horizons(readers, num_horizons, learner_device, train=train)
        worker_results = [results.get(timeout=60) for _ in processes]
        for process in processes:
            process.join(30)
            if process.exitcode != 0:
                raise RuntimeError(f"worker process exit code: {process.exitcode}")
        for result in worker_results:
            if "error" in result:
                raise RuntimeError(f"Worker {result['worker_id']} failed: {result['error']}")
        return sorted(worker_results, key=lambda result: result["worker_id"]), learner_result
    finally:
        # The owner must outlive every attached worker, also when training fails.
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(10)
            if process.is_alive():
                process.kill()
                process.join()
        for reader in readers:
            reader.close()
        for storage in storages:
            storage.close()
            storage.unlink()
        results.close()
        results.join_thread()


def test_sequential_workers():
    """One worker at a time, with an empty owner read to recycle every horizon."""
    first, _ = run_workers(["cuda:0"], num_horizons=3, train=False)
    second, _ = run_workers(["cuda:1"], num_horizons=3, train=False)
    return first[0], second[0]


def test_1worker_with_learner():
    """One cross-GPU worker and simulated training on the owner GPU."""
    workers, learner = run_workers(["cuda:0"], num_horizons=6, train=True)
    return workers[0], learner


def test_2workers_with_learner(shard_mode=False):
    """Two workers, sharing one buffer or writing separate buffers without compute."""
    workers, learner = run_workers(
        ["cuda:0", "cuda:1"], num_horizons=6, train=not shard_mode, shard_mode=shard_mode)
    return workers[0], workers[1], None if shard_mode else learner


if __name__ == "__main__":
    # Enable multiprocessing
    mp.set_start_method('spawn', force=True)
    
    print("\n" + "#"*80)
    print("# SharedGPUStorage: 2-Worker Scaling Test")
    print("#"*80)
    print("\nThis test extends test_buffer_vs_plain.py to multiple workers.")
    print("It measures cross-GPU vs same-GPU buffer write performance.")
    print("\nIMPORTANT: Simulation runs on dedicated sim_stream (for overlap).")
    print("           Buffer writes use separate buffer_stream for async coordination.")
    print("\nRun with: nsys profile -o profile_2workers --trace=cuda,nvtx python benchmarks/test_gpu_buffer_2worker_scaling.py")
    
    # Enable peer access
    print("\nChecking peer access...")
    can_access_01 = torch.cuda.can_device_access_peer(0, 1)
    can_access_10 = torch.cuda.can_device_access_peer(1, 0)
    print(f"  cuda:0 -> cuda:1: {can_access_01}")
    print(f"  cuda:1 -> cuda:0: {can_access_10}")
    
    # Test 1: 1 Worker + Learner (baseline)
    worker1_1w, learner_1w = test_1worker_with_learner()
    
    # Test 2: 2 Workers + Learner (scaling)
    worker1_2w, worker2_2w, learner_2w = test_2workers_with_learner()
    worker1_shard, worker2_shard, _ = test_2workers_with_learner(shard_mode=True)
    
    # Summary
    print("\n" + "#"*80)
    print("# SUMMARY: Scaling Analysis")
    print("#"*80)
    
    print(f"\n1 Worker + Learner (baseline):")
    print(f"  Worker 1 (cross-GPU): {worker1_1w['avg_time']:.2f}ms per horizon")
    print(f"  Learner training:     {learner_1w['avg_train_time']:.2f}ms per horizon")
    print(f"  Total throughput:     {1000 / worker1_1w['avg_time']:.2f} horizons/sec")
    
    print(f"\n2 Workers + Learner (scaling):")
    print(f"  Worker 1 (cross-GPU): {worker1_2w['avg_time']:.2f}ms per horizon")
    print(f"  Worker 2 (same-GPU):  {worker2_2w['avg_time']:.2f}ms per horizon")
    print(f"  Learner training:     {learner_2w['avg_train_time']:.2f}ms per horizon")
    print(f"  Avg worker time:      {(worker1_2w['avg_time'] + worker2_2w['avg_time']) / 2:.2f}ms per horizon")
    print(f"  Total throughput:     {2000 / ((worker1_2w['avg_time'] + worker2_2w['avg_time']) / 2):.2f} horizons/sec")
    
    print(f"\n2 Workers (sharded buffers, no learner):")
    print(f"  Worker 1: {worker1_shard['avg_time']:.2f}ms per horizon")
    print(f"  Worker 2: {worker2_shard['avg_time']:.2f}ms per horizon")
    
    print(f"\nScaling Metrics:")
    # Check if Worker 1 slowed down when Worker 2 was added
    worker1_slowdown = (worker1_2w['avg_time'] / worker1_1w['avg_time'] - 1) * 100
    print(f"  Worker 1 slowdown with 2nd worker: {worker1_slowdown:+.1f}%")
    
    # Overall throughput improvement
    throughput_1w = 1000 / worker1_1w['avg_time']
    throughput_2w = 2000 / ((worker1_2w['avg_time'] + worker2_2w['avg_time']) / 2)
    throughput_gain = (throughput_2w / throughput_1w - 1) * 100
    print(f"  Throughput gain with 2 workers: {throughput_gain:+.1f}%")
    
    # Ideal would be 2x (100% gain), check efficiency
    scaling_efficiency = (throughput_2w / throughput_1w) / 2.0 * 100
    print(f"  Scaling efficiency: {scaling_efficiency:.1f}% (100% = perfect)")
    
    # Cross-GPU penalty
    print(f"\n  Cross-GPU penalty: {worker1_2w['avg_time'] / worker2_2w['avg_time']:.2f}x")
    
    # Bottleneck analysis
    if learner_2w['avg_train_time'] < worker1_2w['avg_time'] * 0.5:
        print(f"\n✅ System is worker-bound (good for scaling)")
        print(f"   Learner: {learner_2w['avg_train_time']:.1f}ms < Workers: {worker1_2w['avg_time']:.1f}ms")
    else:
        print(f"\n⚠️  System approaching learner-bound (scaling limited)")
    
    if scaling_efficiency > 90:
        print(f"\n🎉 Excellent scaling! ({scaling_efficiency:.1f}% efficiency)")
    elif scaling_efficiency > 75:
        print(f"\n✅ Good scaling ({scaling_efficiency:.1f}% efficiency)")
    elif scaling_efficiency > 50:
        print(f"\n⚠️  Moderate scaling ({scaling_efficiency:.1f}% efficiency)")
    else:
        print(f"\n❌ Poor scaling ({scaling_efficiency:.1f}% efficiency)")
    
    print("#"*80)
