"""
SharedGPUStorage direct-write scaling test.

Tests the SharedGPUStorage API with use_separate_process=False to measure
overhead compared to raw IPC direct writes.

Compare with:
- test_isolated_direct_write.py (raw IPC baseline)
- test_isolated_multiproc_copy.py (centralized writer)
"""

import os
import time
from dataclasses import replace
import torch
import torch.multiprocessing as mp

from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig

# Set multiprocessing start method for CUDA
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass  # Already set


def _buffer_write_worker(
    worker_id: int, buffer_name: str, slot_count: int, num_iterations: int,
    timesteps: int, obs_shape: tuple, start_barrier: mp.Barrier, result_queue: mp.Queue,
):
    """Measure payload writes into a private FILLING claim, without a learner.

    This copy microbenchmark deliberately never publishes. The claim protects
    the destination for the timed loop; completed copies are abandoned at exit.
    """
    buffer = None
    claim = None
    try:
        torch.cuda.set_device('cuda:0')
        config = replace(SharedGPUStorage.load_config(buffer_name), device='cuda:0')
        buffer = SharedGPUStorage(config, role="writer", verbose=False)
        claim = buffer.claim_slots(worker_id, slot_count, timeout=30.0)
        slot_start, slot_count = claim
        obs_src = torch.randn(slot_count, *obs_shape, device='cuda:0')
        actions_src = torch.randn(slot_count, 1, device='cuda:0')
        rewards_src = torch.randn(slot_count, device='cuda:0')
        dones_src = torch.zeros(slot_count, dtype=torch.bool, device='cuda:0')
        start_barrier.wait(timeout=60)
        torch.cuda.synchronize('cuda:0')
        torch.cuda.synchronize('cuda:1')
        start_time = time.perf_counter()
        total_batches = 0
        for iteration in range(num_iterations):
            for row in range(timesteps):
                obs_src.copy_(torch.randn_like(obs_src))
                buffer.add_timestep(
                    slot_start, slot_count, row, observations=obs_src,
                    actions=actions_src, rewards=rewards_src, dones=dones_src)
                total_batches += 1
            if (iteration + 1) % 50 == 0:
                print(f"[Worker {worker_id}] Completed {iteration + 1} iterations ({total_batches} batches)")
        buffer.synchronize_writes(*claim)
        elapsed = time.perf_counter() - start_time
        result_queue.put({
            'worker_id': worker_id, 'elapsed': elapsed * 1000,
            'fps': total_batches / elapsed, 'batches': total_batches, 'error': None,
        })
    except Exception as error:
        import traceback
        traceback.print_exc()
        result_queue.put({
            'worker_id': worker_id, 'elapsed': 0, 'fps': 0, 'batches': 0, 'error': str(error),
        })
    finally:
        if buffer is not None:
            try:
                if claim is not None:
                    buffer.synchronize_writes(*claim)
                    buffer.abandon_slots(*claim)
            finally:
                buffer.close()


def run_buffer_direct_write_test(num_workers: int, num_iterations: int = 1000):
    """
    Run SharedGPUStorage direct-write test with N rollout workers.
    
    Args:
        num_workers: Number of rollout workers
        num_iterations: Number of iterations per worker
        
    Returns:
        Dict with performance metrics
    """
    print(f"[Main] Getting spawn context...")
    ctx = mp.get_context('spawn')
    
    # Test parameters - MUST MATCH other tests for comparison
    obs_shape = (100, 100, 3)  # Observation shape (H, W, C)
    timesteps = 4  # Number of timesteps per iteration
    slots_per_worker = 1024  # Slots per rollout worker
    total_slots = num_workers * slots_per_worker
    
    buffer_name = f"gpu_buffer_direct_write_test_{os.getpid()}_{int(time.time())}"
    
    print(f"[Main] Creating SharedGPUStorage '{buffer_name}' on cuda:1...")
    # Create buffer with use_separate_process=False for direct writes
    buffer_config = SharedStorageConfig(
        timesteps=timesteps,
        max_num_slots=total_slots,
        input_shape=obs_shape,
        output_shape=(1,),
        device='cuda:1',
        buffer_name=buffer_name,
        use_separate_process=False,  # Direct writes, no P2P process
        extra_tensors=[],
    )
    buffer = SharedGPUStorage(buffer_config, role="owner", verbose=True)
    rollout_procs = []
    result_queue = None
    try:
        print(f"[Main] Creating barrier and result queue...")
        result_queue = ctx.Queue()
        start_barrier = ctx.Barrier(num_workers)

        print(f"[Main] Starting {num_workers} rollout workers...")
        # Start rollout workers
        for i in range(num_workers):
            slot_count = slots_per_worker

            proc = ctx.Process(
                target=_buffer_write_worker,
                args=(i, buffer_name, slot_count,
                      num_iterations, timesteps, obs_shape, start_barrier, result_queue)
            )
            proc.start()
            rollout_procs.append(proc)

        print(f"[Main] Waiting for rollout workers to finish...")
        # Wait for all workers to finish
        for i, proc in enumerate(rollout_procs):
            print(f"[Main] Waiting for rollout worker {i}...")
            proc.join()
            print(f"[Main] Rollout worker {i} joined")

        print(f"[Main] Collecting results...")
        # Collect results
        results = [result_queue.get(timeout=30) for _ in rollout_procs]

        print(f"[Main] Got {len(results)} results")

        # Check for errors
        errors = [r for r in results if r['error']]
        if errors:
            raise RuntimeError(f"Worker errors: {errors}")

        return {
            'num_workers': num_workers,
            'results': results,
        }
    finally:
        for process in rollout_procs:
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


if __name__ == "__main__":
    print("=" * 80)
    print("SharedGPUStorage DIRECT-WRITE SCALING TEST")
    print("=" * 80)
    print("Test parameters (match other isolated tests):")
    print("  - obs_shape: (100, 100, 3)")
    print("  - timesteps per iteration: 4")
    print("  - iterations: 1000")
    print("  - slots per worker: 1024")
    print("  - Total batches per worker: 4000")
    print("  - use_separate_process: False (direct writes, no P2P)")
    print()
    
    num_iterations = 1000
    
    for num_workers in [1, 2, 3, 4]:
        print(f"\n{'='*80}")
        print(f"Test: {num_workers} Rollout Worker{'s' if num_workers > 1 else ''} (SharedGPUStorage Direct)")
        print(f"{'='*80}")
        
        try:
            summary = run_buffer_direct_write_test(num_workers, num_iterations)
            
            results = summary['results']
            
            print(f"\n✓ Test completed successfully")
            print(f"\n--- Rollout Workers (SharedGPUStorage Direct Write) ---")
            worker_fps = [r['fps'] for r in results]
            worker_elapsed = [r['elapsed'] for r in results]
            worker_batches = [r['batches'] for r in results]
            
            print(f"  Per-worker batches: {worker_batches}")
            print(f"  Per-worker FPS: {[f'{fps:.1f}' for fps in worker_fps]}")
            print(f"  Per-worker elapsed (ms): {[f'{e:.1f}' for e in worker_elapsed]}")
            print(f"  Aggregate throughput: {sum(worker_fps):.1f} batches/s")
            
            # Compare with isolated direct write baseline (will be updated after running)
            # Uncomment after getting baseline from test_isolated_direct_write.py
            # if num_workers == 4:
            #     baseline_fps = 203.6  # From test_isolated_direct_write.py
            #     overhead_pct = ((sum(worker_fps) - baseline_fps) / baseline_fps) * 100
            #     print(f"\n  → Overhead vs. raw IPC: {overhead_pct:+.1f}%")
            
        except Exception as e:
            print(f"\n✗ Test failed: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 80)
    print("All tests completed")
    print("=" * 80)

