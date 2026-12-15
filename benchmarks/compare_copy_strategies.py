"""
Compare 3 copy strategies with realistic synthetic workload.

Strategies:
1. Distributed Direct Write - each worker writes directly to its buffer slice
2. Centralized Shared Buffer - single learner writer, workers send via queues
3. SharedGPUStorage with P2P - production implementation with P2P copy process

Scenarios:
A. 1 worker cuda:0 → learner cuda:1 (pure cross-GPU)
B. 1 worker cuda:0 + 1 worker cuda:1 → learner cuda:1 (mixed)
"""

import torch
import torch.multiprocessing as mp
import time
from dataclasses import replace
import argparse
import os
from typing import List, Tuple, Dict
import warnings

from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig

warnings.filterwarnings('ignore', category=UserWarning)
try:
    mp.set_start_method('spawn', force=True)
except:
    pass


def simulate_work(duration_ms: float, device: str):
    """Simulate computational work (like env.step()) for specified duration."""
    torch.cuda.set_device(device)
    
    # Create dummy computation to burn time
    target_time = duration_ms / 1000.0  # Convert to seconds
    start = time.perf_counter()
    
    # Simple matrix operations to simulate work
    size = 1000
    a = torch.randn(size, size, device=device)
    
    while (time.perf_counter() - start) < target_time:
        b = torch.mm(a, a)
        torch.cuda.synchronize(device)


# IPC helpers
def get_ipc_handle(tensor: torch.Tensor) -> Tuple:
    return tensor.untyped_storage()._share_cuda_()


def tensor_from_ipc_handle(handle: Tuple, shape: Tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    dummy = torch.empty(1, dtype=dtype, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        storage_cls = type(dummy.storage())
    shared_storage = storage_cls._new_shared_cuda(*handle)
    tensor = torch.empty(0, dtype=dtype, device=device)
    tensor.set_(shared_storage, 0, shape)
    return tensor


# ============================================================================
# STRATEGY 1: Distributed Direct Write
# ============================================================================

def distributed_worker(
    worker_id: int,
    worker_gpu: int,
    learner_gpu: int,
    ipc_handle: Tuple,
    buffer_shape: Tuple,
    slot_start: int,
    slot_count: int,
    num_iterations: int,
    synthetic_work_ms: float,
    obs_shape: Tuple,
    timesteps: int,
    start_barrier: mp.Barrier,
    result_queue: mp.Queue
):
    try:
        worker_device = f'cuda:{worker_gpu}'
        learner_device = f'cuda:{learner_gpu}'
        
        torch.cuda.set_device(learner_device)
        dest_buffer = tensor_from_ipc_handle(ipc_handle, buffer_shape, torch.float32, torch.device(learner_device))
        slot_slice = slice(slot_start, slot_start + slot_count)
        dest_slice = dest_buffer[slot_slice]
        
        copy_stream = torch.cuda.Stream(device=learner_device)
        
        # Preallocate source tensor
        with torch.cuda.device(worker_device):
            src_tensor = torch.randn(slot_count, *obs_shape, dtype=torch.float32, device=worker_device)
        
        start_barrier.wait()
        
        torch.cuda.synchronize(worker_device)
        torch.cuda.synchronize(learner_device)
        
        start_time = time.perf_counter()
        total_batches = 0
        
        for i in range(num_iterations):
            for t in range(timesteps):
                # Simulate work (env.step())
                simulate_work(synthetic_work_ms, worker_device)
                
                # Generate new data
                with torch.cuda.device(worker_device):
                    src_tensor.copy_(torch.randn_like(src_tensor))
                
                # Cross-GPU copy
                with torch.cuda.stream(copy_stream):
                    dest_slice.copy_(src_tensor, non_blocking=True)
                
                total_batches += 1
        
        copy_stream.synchronize()
        elapsed = time.perf_counter() - start_time
        fps = total_batches / elapsed if elapsed > 0 else 0
        
        result_queue.put({
            'worker_id': worker_id,
            'fps': fps,
            'batches': total_batches,
            'elapsed_ms': elapsed * 1000,
            'error': None
        })
        
    except Exception as e:
        result_queue.put({'worker_id': worker_id, 'error': str(e)})


def run_distributed(worker_gpus: List[int], learner_gpu: int, num_iterations: int, 
                    synthetic_work_ms: float, obs_shape: Tuple, timesteps: int, slots_per_worker: int):
    """Run distributed direct-write strategy."""
    ctx = mp.get_context('spawn')
    
    total_slots = len(worker_gpus) * slots_per_worker
    buffer_shape = (total_slots, *obs_shape)
    
    # Create buffer on learner GPU
    dest_buffer = torch.zeros(buffer_shape, device=f'cuda:{learner_gpu}', dtype=torch.float32)
    ipc_handle = get_ipc_handle(dest_buffer)
    
    result_queue = ctx.Queue()
    start_barrier = ctx.Barrier(len(worker_gpus))
    
    procs = []
    for i, worker_gpu in enumerate(worker_gpus):
        slot_start = i * slots_per_worker
        proc = ctx.Process(
            target=distributed_worker,
            args=(i, worker_gpu, learner_gpu, ipc_handle, buffer_shape, slot_start, 
                  slots_per_worker, num_iterations, synthetic_work_ms, obs_shape, 
                  timesteps, start_barrier, result_queue)
        )
        proc.start()
        procs.append(proc)
    
    for proc in procs:
        proc.join()
    
    results = []
    while not result_queue.empty():
        results.append(result_queue.get())
    
    return results


# ============================================================================
# STRATEGY 2: Centralized Writer (Shared Buffer)
# ============================================================================

def centralized_shared_worker(
    worker_id: int,
    worker_gpu: int,
    num_iterations: int,
    synthetic_work_ms: float,
    obs_shape: Tuple,
    timesteps: int,
    slots_per_worker: int,
    queue: mp.Queue,
    start_barrier: mp.Barrier,
    stop_event: mp.Event,
    result_queue: mp.Queue
):
    try:
        worker_device = f'cuda:{worker_gpu}'
        torch.cuda.set_device(worker_device)
        
        start_barrier.wait()
        
        start_time = time.perf_counter()
        total_batches = 0
        
        for i in range(num_iterations):
            for t in range(timesteps):
                # Simulate work
                simulate_work(synthetic_work_ms, worker_device)
                
                # Generate data
                src_tensor = torch.randn(slots_per_worker, *obs_shape, device=worker_device, dtype=torch.float32)
                src_tensor = src_tensor.clone()
                src_tensor.share_memory_()
                
                # Send to learner
                queue.put((worker_id, worker_id * slots_per_worker, slots_per_worker, src_tensor))
                total_batches += 1
        
        queue.put(None)
        
        elapsed = time.perf_counter() - start_time
        fps = total_batches / elapsed if elapsed > 0 else 0
        
        result_queue.put({
            'worker_id': worker_id,
            'fps': fps,
            'batches': total_batches,
            'elapsed_ms': elapsed * 1000,
            'error': None
        })
        
        stop_event.wait()
        
    except Exception as e:
        result_queue.put({'worker_id': worker_id, 'error': str(e)})


def centralized_shared_learner(
    num_workers: int,
    learner_gpu: int,
    queues: List[mp.Queue],
    ipc_handle: Tuple,
    buffer_shape: Tuple,
    start_barrier: mp.Barrier,
    result_queue: mp.Queue
):
    try:
        learner_device = f'cuda:{learner_gpu}'
        torch.cuda.set_device(learner_device)
        
        dest_buffer = tensor_from_ipc_handle(ipc_handle, buffer_shape, torch.float32, torch.device(learner_device))
        write_stream = torch.cuda.Stream(device=learner_device)
        
        start_barrier.wait()
        
        start_time = time.perf_counter()
        total_batches = 0
        active_workers = set(range(num_workers))
        
        while active_workers:
            for worker_id in list(active_workers):
                try:
                    job = queues[worker_id].get(timeout=0.001)
                    if job is None:
                        active_workers.remove(worker_id)
                        continue
                    
                    w_id, slot_start, slot_count, src_tensor = job
                    slot_slice = slice(slot_start, slot_start + slot_count)
                    
                    with torch.cuda.stream(write_stream):
                        dest_buffer[slot_slice].copy_(src_tensor, non_blocking=True)
                    
                    total_batches += 1
                except:
                    pass
        
        write_stream.synchronize()
        elapsed = time.perf_counter() - start_time
        fps = total_batches / elapsed if elapsed > 0 else 0
        
        result_queue.put({
            'total_batches': total_batches,
            'fps': fps,
            'elapsed_ms': elapsed * 1000,
            'error': None
        })
        
    except Exception as e:
        result_queue.put({'error': str(e)})


def run_centralized_shared(worker_gpus: List[int], learner_gpu: int, num_iterations: int,
                           synthetic_work_ms: float, obs_shape: Tuple, timesteps: int, slots_per_worker: int):
    """Run centralized writer with shared buffer."""
    ctx = mp.get_context('spawn')
    
    total_slots = len(worker_gpus) * slots_per_worker
    buffer_shape = (total_slots, *obs_shape)
    
    dest_buffer = torch.zeros(buffer_shape, device=f'cuda:{learner_gpu}', dtype=torch.float32)
    ipc_handle = get_ipc_handle(dest_buffer)
    
    queues = [ctx.Queue(maxsize=100) for _ in worker_gpus]
    result_queue = ctx.Queue()
    start_barrier = ctx.Barrier(len(worker_gpus) + 1)
    stop_event = ctx.Event()
    
    # Start learner
    learner_proc = ctx.Process(
        target=centralized_shared_learner,
        args=(len(worker_gpus), learner_gpu, queues, ipc_handle, buffer_shape, start_barrier, result_queue)
    )
    learner_proc.start()
    
    # Start workers
    procs = []
    for i, worker_gpu in enumerate(worker_gpus):
        proc = ctx.Process(
            target=centralized_shared_worker,
            args=(i, worker_gpu, num_iterations, synthetic_work_ms, obs_shape, timesteps,
                  slots_per_worker, queues[i], start_barrier, stop_event, result_queue)
        )
        proc.start()
        procs.append(proc)
    
    learner_proc.join()
    stop_event.set()
    
    for proc in procs:
        proc.join(timeout=5)
    
    results = []
    while not result_queue.empty():
        results.append(result_queue.get())
    
    return results


# ============================================================================
# STRATEGY 3: SharedGPUStorage with P2P
# ============================================================================

def gpu_buffer_worker(
    worker_id: int, worker_gpu: int, buffer_name: str, slot_count: int,
    num_iterations: int, synthetic_work_ms: float, obs_shape: Tuple,
    timesteps: int, start_barrier: mp.Barrier, result_queue: mp.Queue,
):
    """Compare completed P2P payload copies; no learner reads this private claim."""
    buffer = None
    claim = None
    try:
        worker_device = f'cuda:{worker_gpu}'
        torch.cuda.set_device(worker_gpu)
        config = replace(SharedGPUStorage.load_config(buffer_name), device=worker_device)
        buffer = SharedGPUStorage(config, role="writer", verbose=False)
        claim = buffer.claim_slots(worker_id, slot_count, timeout=30.0)
        slot_start, slot_count = claim
        obs_src = torch.randn(slot_count, *obs_shape, device=worker_device)
        actions_src = torch.randn(slot_count, 1, device=worker_device)
        rewards_src = torch.randn(slot_count, device=worker_device)
        dones_src = torch.zeros(slot_count, dtype=torch.bool, device=worker_device)
        start_barrier.wait(timeout=60)
        torch.cuda.synchronize(worker_gpu)
        start_time = time.perf_counter()
        total_batches = 0
        for _ in range(num_iterations):
            for row in range(timesteps):
                simulate_work(synthetic_work_ms, worker_device)
                obs_src.copy_(torch.randn_like(obs_src))
                buffer.add_timestep(
                    slot_start, slot_count, row, observations=obs_src,
                    actions=actions_src, rewards=rewards_src, dones=dones_src)
                total_batches += 1
        # Queue submission is not a completed copy. Include the final flush in
        # elapsed time so P2P and direct-copy throughput compare completed work.
        buffer.flush_pending_copies()
        buffer.synchronize_writes(*claim)
        elapsed = time.perf_counter() - start_time
        result_queue.put({
            'worker_id': worker_id, 'fps': total_batches / elapsed,
            'batches': total_batches, 'elapsed_ms': elapsed * 1000, 'error': None,
        })
    except Exception as error:
        import traceback
        traceback.print_exc()
        result_queue.put({'worker_id': worker_id, 'error': str(error)})
    finally:
        if buffer is not None:
            try:
                buffer.flush_pending_copies()
                if claim is not None:
                    buffer.synchronize_writes(*claim)
                    buffer.abandon_slots(*claim)
            finally:
                buffer.close()


def run_gpu_buffer(worker_gpus: List[int], learner_gpu: int, num_iterations: int,
                   synthetic_work_ms: float, obs_shape: Tuple, timesteps: int, slots_per_worker: int):
    """Run SharedGPUStorage with P2P strategy."""
    ctx = mp.get_context('spawn')
    
    total_slots = len(worker_gpus) * slots_per_worker
    buffer_name = f"compare_test_{os.getpid()}_{int(time.time())}"
    
    # Create buffer with P2P enabled
    buffer_config = SharedStorageConfig(
        timesteps=timesteps,
        max_num_slots=total_slots,
        input_shape=obs_shape,
        output_shape=(1,),
        device=f'cuda:{learner_gpu}',
        buffer_name=buffer_name,
        use_separate_process=True,  # Enable P2P
        p2p_queue_size=500,
        p2p_backpressure=True,
        p2p_backpressure_timeout=0.001,
        extra_tensors=[],
    )
    buffer = SharedGPUStorage(buffer_config, role="owner", verbose=False)
    procs = []
    result_queue = None
    try:
        result_queue = ctx.Queue()
        start_barrier = ctx.Barrier(len(worker_gpus))

        # Start workers
        for i, worker_gpu in enumerate(worker_gpus):
            proc = ctx.Process(
                target=gpu_buffer_worker,
                args=(i, worker_gpu, buffer_name, slots_per_worker, num_iterations,
                      synthetic_work_ms, obs_shape, timesteps, start_barrier, result_queue)
            )
            proc.start()
            procs.append(proc)

        for proc in procs:
            proc.join()

        results = [result_queue.get(timeout=30) for _ in procs]

        return results
    finally:
        for process in procs:
            if process.is_alive():
                process.terminate()
            process.join(10)
            if process.is_alive():
                process.kill()
                process.join()
        buffer.close()
        buffer.unlink()
        if result_queue is not None:
            result_queue.close()
            result_queue.join_thread()


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', choices=['A', 'B'], required=True,
                       help='A: 1 worker cuda:0, B: 2 workers cuda:0+cuda:1')
    parser.add_argument('--strategy', choices=['distributed', 'centralized_shared', 'gpu_buffer'], required=True)
    parser.add_argument('--iterations', type=int, default=500)
    parser.add_argument('--synthetic_work_ms', type=float, default=20.0)
    args = parser.parse_args()
    
    # Parameters
    obs_shape = (100, 100, 3)
    timesteps = 4
    slots_per_worker = 1024
    learner_gpu = 1
    
    if args.scenario == 'A':
        worker_gpus = [0]
    else:  # B
        worker_gpus = [0, 1]
    
    print(f"\n{'='*80}")
    print(f"ReplaySampler: {args.strategy}")
    print(f"Scenario: {args.scenario} - Workers on {worker_gpus}, Learner on cuda:{learner_gpu}")
    print(f"Synthetic work: {args.synthetic_work_ms} ms per step")
    print(f"Iterations: {args.iterations}, Timesteps: {timesteps}")
    print(f"{'='*80}\n")
    
    if args.strategy == 'distributed':
        results = run_distributed(worker_gpus, learner_gpu, args.iterations, args.synthetic_work_ms,
                                 obs_shape, timesteps, slots_per_worker)
    elif args.strategy == 'centralized_shared':
        results = run_centralized_shared(worker_gpus, learner_gpu, args.iterations, args.synthetic_work_ms,
                                        obs_shape, timesteps, slots_per_worker)
    elif args.strategy == 'gpu_buffer':
        results = run_gpu_buffer(worker_gpus, learner_gpu, args.iterations, args.synthetic_work_ms,
                                obs_shape, timesteps, slots_per_worker)
    else:
        print(f"ReplaySampler {args.strategy} not implemented")
        return
    
    # Print results
    print("\nResults:")
    print("-" * 80)
    
    worker_results = [r for r in results if 'worker_id' in r]
    learner_results = [r for r in results if 'total_batches' in r]
    
    if worker_results:
        for r in worker_results:
            if r.get('error'):
                print(f"Worker {r['worker_id']}: ERROR - {r['error']}")
            else:
                print(f"Worker {r['worker_id']}: {r['fps']:.1f} batches/s ({r['batches']} batches)")
        
        total_fps = sum(r['fps'] for r in worker_results if not r.get('error'))
        print(f"\nAggregate throughput: {total_fps:.1f} batches/s")
    
    if learner_results:
        r = learner_results[0]
        if r.get('error'):
            print(f"Learner: ERROR - {r['error']}")
        else:
            print(f"Learner throughput: {r['fps']:.1f} batches/s ({r['total_batches']} batches)")


if __name__ == "__main__":
    main()

