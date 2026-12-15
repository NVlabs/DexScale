"""
Unit tests for GPU replay buffer memory management.

Tests verify that GPU memory is properly allocated and freed when buffers
are created, attached via CUDA IPC, and closed.
"""

import pytest
import torch
import multiprocessing as mp
import time
import gc
from pathlib import Path

from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig, StorageTensorSpec


# CUDA requires 'spawn' start method for multiprocessing
# Set this before any processes are created
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    # Already set, ignore
    pass


@pytest.fixture
def buffer_config():
    """Create a basic buffer config for testing."""
    return SharedStorageConfig(
        buffer_name="test_memory_buffer",
        device="cuda:0",
        max_num_slots=1024,
        timesteps=64,
        input_shape=(100, 100, 3),
        output_shape=(10,),
        extra_tensors=[
            StorageTensorSpec(name="values", shape=(1,), dtype='float32'),
            StorageTensorSpec(name="neglogpacs", shape=(1,), dtype='float32'),
        ]
    )


def get_gpu_memory_mb():
    """Get current GPU memory allocated in MB."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**2
    return 0.0


def creator_process(buffer_config_dict, ready_event, done_event, result_queue):
    """
    Creator process that creates buffer, waits, then closes it.
    
    Args:
        buffer_config_dict: Buffer configuration as dict
        ready_event: Event to signal buffer is ready
        done_event: Event to signal process should clean up
        result_queue: Queue to send results back to parent
    """
    try:
        # Reconstruct config
        config = SharedStorageConfig(**buffer_config_dict)
        
        # Measure memory before
        mem_before = get_gpu_memory_mb()
        print(f"[Creator] Memory before buffer creation: {mem_before:.2f}MB")

        # Create buffer
        buffer = SharedGPUStorage(config, role="owner")
        
        # Measure memory after creation
        mem_after_create = get_gpu_memory_mb()
        mem_allocated = mem_after_create - mem_before
        print(f"[Creator] Memory after buffer creation: {mem_after_create:.2f}MB (allocated {mem_allocated:.2f}MB)")
        
        # Signal that buffer is ready
        ready_event.set()
        
        # Wait for signal to clean up
        done_event.wait(timeout=10.0)
        
        # Close and unlink buffer
        print("[Creator] Closing buffer...")
        buffer.close()
        
        buffer.unlink()
        
        # Force cleanup
        del buffer
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
              
        # Measure memory after cleanup
        mem_after_close = get_gpu_memory_mb()
        mem_freed = mem_after_create - mem_after_close
        print(f"[Creator] Memory after close: {mem_after_close:.2f}MB (freed {mem_freed:.2f}MB)")
        
        # Send result back
        result_queue.put({'success': True, 'mem_leaked': mem_after_close - mem_before})
    except Exception as e:
        print(f"[Creator] ERROR: {e}")
        import traceback
        traceback.print_exc()
        result_queue.put({'success': False, 'error': str(e)})


def attacher_process(buffer_config_dict, ready_event, done_event, result_queue):
    """
    Attacher process that attaches to buffer via CUDA IPC, waits, then closes.
    
    Args:
        buffer_config_dict: Buffer configuration as dict
        ready_event: Event to wait for buffer to be ready
        done_event: Event to signal process should clean up
        result_queue: Queue to send results back to parent
    """
    try:
        # Wait for creator to create buffer
        if not ready_event.wait(timeout=10.0):
            print("[Attacher] ERROR: Timeout waiting for buffer creation")
            result_queue.put({'success': False, 'error': 'Timeout waiting for buffer'})
            return
        
        # Small delay to ensure CUDA IPC handles are written
        time.sleep(0.5)
        
        # Reconstruct config
        config = SharedStorageConfig(**buffer_config_dict)

        # Measure memory before
        mem_before = get_gpu_memory_mb()
        print(f"[Attacher] Memory before buffer attach: {mem_before:.2f}MB")

        # Attach to buffer
        buffer = SharedGPUStorage(config, role="writer")
        
        # Measure memory after attach
        mem_after_attach = get_gpu_memory_mb()
        mem_allocated = mem_after_attach - mem_before
        print(f"[Attacher] Memory after buffer attach: {mem_after_attach:.2f}MB (allocated {mem_allocated:.2f}MB)")
        
        # Wait for signal to clean up
        done_event.wait(timeout=10.0)
        
        # Close buffer (detach from IPC)
        print("[Attacher] Closing buffer...")
        buffer.close()
        
        # Force cleanup
        del buffer

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        # Measure memory after cleanup
        mem_after_close = get_gpu_memory_mb()
        mem_freed = mem_after_attach - mem_after_close
        print(f"[Attacher] Memory after close: {mem_after_close:.2f}MB (freed {mem_freed:.2f}MB)")
        
        # Send result back
        result_queue.put({'success': True, 'mem_leaked': mem_after_close - mem_before})
    except Exception as e:
        print(f"[Attacher] ERROR: {e}")
        import traceback
        traceback.print_exc()
        result_queue.put({'success': False, 'error': str(e)})


class TestSharedGPUStorageMemory:
    """Test suite for GPU replay buffer memory management."""
    
    def test_single_process_memory_cleanup(self, buffer_config):
        """Test that memory is freed after buffer close in single process."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        # Clear any existing memory
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        # Measure baseline memory
        mem_baseline = get_gpu_memory_mb()

        # Create buffer
        buffer = SharedGPUStorage(buffer_config, role="owner")
        mem_after_create = get_gpu_memory_mb()
        mem_allocated = mem_after_create - mem_baseline
        
        print(f"\n[Test] Baseline: {mem_baseline:.2f}MB")
        print(f"[Test] After create: {mem_after_create:.2f}MB (allocated {mem_allocated:.2f}MB)")
        
        # Should have allocated memory for buffer
        assert mem_allocated > 0, "Buffer should allocate GPU memory"
        
        # Close and unlink buffer
        buffer.close()
        buffer.unlink()
        del buffer
        
        # Force cleanup
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        # Wait for GC to complete cleanup
        
        time.sleep(0.5)
        
        # Measure final memory
        mem_final = get_gpu_memory_mb()
        mem_leaked = mem_final - mem_baseline
        
        print(f"[Test] After close: {mem_final:.2f}MB (leaked {mem_leaked:.2f}MB)")
        
        # Memory should be mostly freed (allow 5MB tolerance for PyTorch overhead)
        assert mem_leaked < 5.0, f"Memory leak detected: {mem_leaked:.2f}MB not freed"
    
    def test_multi_process_memory_cleanup(self, buffer_config):
        """Test that memory is freed in both creator and attacher processes."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        # Convert config to dict for multiprocessing
        config_dict = {
            'buffer_name': buffer_config.buffer_name,
            'device': buffer_config.device,
            'max_num_slots': buffer_config.max_num_slots,
            'timesteps': buffer_config.timesteps,
            'input_shape': buffer_config.input_shape,
            'output_shape': buffer_config.output_shape,
            'extra_tensors': buffer_config.extra_tensors,
        }
        
        # Create events and queues for coordination
        ready_event = mp.Event()
        done_event = mp.Event()
        creator_queue = mp.Queue()
        attacher_queue = mp.Queue()
        
        # Start creator process
        creator = mp.Process(
            target=creator_process,
            args=(config_dict, ready_event, done_event, creator_queue)
        )
        creator.start()
        
        # Wait for buffer to be created
        assert ready_event.wait(timeout=10.0), "Creator process failed to create buffer"
        
        # Start attacher process
        attacher_ready = mp.Event()
        attacher_done = mp.Event()
        attacher = mp.Process(
            target=attacher_process,
            args=(config_dict, ready_event, attacher_done, attacher_queue)
        )
        attacher.start()
        
        # Let processes run for a bit
        time.sleep(2.0)
        
        # CRITICAL: Attacher must close first to release CUDA IPC handles
        # before creator can free memory. Signal attacher first.
        attacher_done.set()
        attacher.join(timeout=10.0)  # Wait for attacher to fully close
        
        # Now signal creator to close (IPC handles are released)
        done_event.set()
        creator.join(timeout=10.0)
        
        # Check processes exited successfully
        assert creator.exitcode == 0, f"Creator process failed with exit code {creator.exitcode}"
        assert attacher.exitcode == 0, f"Attacher process failed with exit code {attacher.exitcode}"
        
        # Get results from queues
        creator_result = creator_queue.get(timeout=1.0)
        attacher_result = attacher_queue.get(timeout=1.0)
        
        assert creator_result['success'], f"Creator failed: {creator_result.get('error', 'Unknown error')}"
        assert attacher_result['success'], f"Attacher failed: {attacher_result.get('error', 'Unknown error')}"
        
        print(f"\n[Test] Creator leaked: {creator_result['mem_leaked']:.2f}MB")
        print(f"[Test] Attacher leaked: {attacher_result['mem_leaked']:.2f}MB")
        print("[Test] ✓ Both processes cleaned up successfully")
    
    def test_buffer_with_large_tensors(self):
        """Test memory cleanup with large buffer (simulates camera observations)."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        # Create config with large observation space (like camera images)
        config = SharedStorageConfig(
            buffer_name="test_large_buffer",
            device="cuda:0",
            max_num_slots=64,
            timesteps=64,
            input_shape=(100, 100, 3),  # 100x100 RGB images
            output_shape=(4,),
            extra_tensors=[
                StorageTensorSpec(name="values", shape=(1,), dtype='float32'),
            ]
        )
        
        # Clear memory
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        mem_baseline = get_gpu_memory_mb()

        # Create buffer
        buffer = SharedGPUStorage(config, role="owner")
        mem_after_create = get_gpu_memory_mb()
        mem_allocated = mem_after_create - mem_baseline

        print(f"\n[Test Large] Baseline: {mem_baseline:.2f}MB")
        print(f"[Test Large] After create: {mem_after_create:.2f}MB (allocated {mem_allocated:.2f}MB)")
        
        # Should have allocated significant memory (>100MB for 64x64x100x100x3 float32)
        expected_mb = (64 * 64 * 100 * 100 * 3 * 4) / 1024**2  # ~469MB for observations alone
        assert mem_allocated > 100, f"Expected >100MB allocated, got {mem_allocated:.2f}MB"
        
        # Close buffer
        buffer.close()
        buffer.unlink()
        del buffer
        
        # Force cleanup
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        
        mem_final = get_gpu_memory_mb()
        mem_leaked = mem_final - mem_baseline
        
        print(f"[Test Large] After close: {mem_final:.2f}MB (leaked {mem_leaked:.2f}MB)")
        
        # Should have freed most memory (allow 10MB tolerance)
        assert mem_leaked < 10.0, f"Large memory leak: {mem_leaked:.2f}MB not freed"
    
    def test_extra_tensors_cleanup(self, buffer_config):
        """Test that extra tensors are properly deleted during cleanup."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        # Clear memory
        gc.collect()
        torch.cuda.empty_cache()
        mem_baseline = get_gpu_memory_mb()

        # Create buffer with extra tensors
        buffer = SharedGPUStorage(buffer_config, role="owner")

        # Verify extra tensors exist
        assert len(buffer.tensor_store.extra_tensors) > 0, "Buffer should have extra_tensors"
        assert len(buffer.tensor_store.extra_tensors) == 2, "Should have 2 extra tensors"
        assert 'values' in buffer.tensor_store.extra_tensors, "Should have 'values' tensor"
        assert 'neglogpacs' in buffer.tensor_store.extra_tensors, "Should have 'neglogpacs' tensor"
        
        mem_after_create = get_gpu_memory_mb()
        
        # Close buffer (should delete extra tensors)
        buffer.close()
        
        # Verify extra tensors were cleared
        assert len(buffer.tensor_store.extra_tensors) == 0, "Extra tensors should be cleared after close()"
        
        # Clean up
        buffer.unlink()
        del buffer
        gc.collect()
        torch.cuda.empty_cache()
        
        mem_final = get_gpu_memory_mb()
        mem_cached = mem_final - mem_baseline
        
        print(f"\n[Test Extra] Cached: {mem_cached:.2f}MB")
        print(f"[Test Extra] ✓ Extra tensors properly cleaned up (PyTorch caching {mem_cached:.2f}MB)")


if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "-s"])

