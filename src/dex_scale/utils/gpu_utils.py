"""
GPU utilities for process management and monitoring.

This module provides utilities for interacting with NVIDIA GPUs,
including process cleanup, memory monitoring, and device management.
"""

import subprocess
import time
from typing import List, Optional, Set

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


def cleanup_orphaned_gpu_processes(
    gpu_device: str,
    excluded_pids: Set[int],
    learner_pid: Optional[int] = None,
    exclude_learner: bool = True
) -> int:
    """
    Kill orphaned GPU processes that were not cleaned up.
    
    This is useful after learner restarts or when shutting down training,
    to ensure no stale processes remain on the GPU.
    
    Args:
        gpu_device: GPU device string (e.g., 'cuda:0')
        excluded_pids: Set of PIDs to exclude from cleanup
        learner_pid: PID of the learner process to optionally exclude
        exclude_learner: If True, exclude learner PID from cleanup
    
    Returns:
        Number of processes killed
    
    Example:
        >>> killed = cleanup_orphaned_gpu_processes(
        ...     'cuda:0', 
        ...     excluded_pids={1234, 5678},
        ...     learner_pid=9999
        ... )
        [GPU] Cleaned up 2 orphaned GPU process(es)
    """
    if not PSUTIL_AVAILABLE:
        print("[GPU] ⚠️  psutil not available, cannot cleanup GPU processes")
        return 0
    
    if not gpu_device or not gpu_device.startswith('cuda:'):
        return 0
    
    gpu_id = int(gpu_device.split(':')[1])
    
    # Collect PIDs to exclude from cleanup
    exclude_pids = set(excluded_pids)
    if exclude_learner and learner_pid is not None:
        exclude_pids.add(learner_pid)
    
    try:
        # Get all processes running on this GPU
        gpu_pids = get_gpu_processes(gpu_id)
        if not gpu_pids:
            return 0
        
        # Find orphaned processes (not in exclude list)
        orphaned_pids = [pid for pid in gpu_pids if pid not in exclude_pids]
        
        if not orphaned_pids:
            return 0
        
        # Kill orphaned Python processes
        killed_count = 0
        for pid in orphaned_pids:
            try:
                proc = psutil.Process(pid)
                
                # Only kill Python processes (avoid killing system processes)
                if 'python' not in proc.name().lower():
                    continue
                
                # Check if this is a child of torchrun (let torchrun manage its own children)
                try:
                    parent_pid = proc.ppid()
                    if parent_pid in exclude_pids:
                        continue
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                
                # Kill the process
                proc.kill()
                killed_count += 1
                
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        
        if killed_count > 0:
            time.sleep(2.0)
            print(f"[GPU] Cleaned up {killed_count} orphaned GPU process(es) on {gpu_device}")
        
        return killed_count
        
    except Exception as e:
        print(f"[GPU] ⚠️  GPU cleanup error on {gpu_device}: {e}")
        return 0


def get_gpu_processes(gpu_id: int) -> List[int]:
    """
    Get list of process PIDs running on a specific GPU.
    
    Args:
        gpu_id: GPU device ID (0, 1, etc.)
    
    Returns:
        List of PIDs running on the GPU
    
    Example:
        >>> pids = get_gpu_processes(0)
        >>> print(f"GPU 0 has {len(pids)} processes")
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits', f'--id={gpu_id}'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0 and result.stdout.strip():
            pids = [int(pid.strip()) for pid in result.stdout.strip().split('\n') if pid.strip()]
            return pids
        
        return []
        
    except Exception:
        return []


def get_gpu_memory_usage(gpu_id: int) -> Optional[float]:
    """
    Get GPU memory usage for a specific GPU.
    
    Args:
        gpu_id: GPU device ID (0, 1, etc.)
    
    Returns:
        Memory usage in MB, or None if unavailable
    
    Example:
        >>> memory = get_gpu_memory_usage(0)
        >>> print(f"GPU 0 using {memory:.1f} MB")
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits', f'--id={gpu_id}'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
        return None
        
    except Exception:
        return None


def get_gpu_memory_free(gpu_id: int) -> Optional[float]:
    """
    Get free GPU memory for a specific GPU.
    
    Args:
        gpu_id: GPU device ID (0, 1, etc.)
    
    Returns:
        Free memory in MB, or None if unavailable
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', f'--id={gpu_id}'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
        return None
        
    except Exception:
        return None


def get_gpu_utilization(gpu_id: int) -> Optional[float]:
    """
    Get GPU utilization percentage.
    
    Args:
        gpu_id: GPU device ID (0, 1, etc.)
    
    Returns:
        GPU utilization (0-100), or None if unavailable
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits', f'--id={gpu_id}'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0 and result.stdout.strip():
            return float(result.stdout.strip())
        return None
        
    except Exception:
        return None


def get_available_gpus() -> List[int]:
    """
    Get list of available GPU device IDs.
    
    Returns:
        List of GPU IDs (e.g., [0, 1, 2, 3])
    
    Example:
        >>> gpus = get_available_gpus()
        >>> print(f"Found {len(gpus)} GPUs: {gpus}")
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0 and result.stdout.strip():
            gpu_ids = [int(gpu_id.strip()) for gpu_id in result.stdout.strip().split('\n') if gpu_id.strip()]
            return gpu_ids
        
        return []
        
    except Exception:
        return []


def get_gpu_info(gpu_id: int) -> Optional[dict]:
    """
    Get comprehensive information about a GPU.
    
    Args:
        gpu_id: GPU device ID
    
    Returns:
        Dictionary with GPU info (memory_used, memory_free, utilization, etc.)
        or None if unavailable
    """
    try:
        result = subprocess.run(
            ['nvidia-smi', 
             '--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu',
             '--format=csv,noheader,nounits',
             f'--id={gpu_id}'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0 and result.stdout.strip():
            parts = [p.strip() for p in result.stdout.strip().split(',')]
            if len(parts) >= 6:
                return {
                    'id': gpu_id,
                    'name': parts[0],
                    'memory_total_mb': float(parts[1]),
                    'memory_used_mb': float(parts[2]),
                    'memory_free_mb': float(parts[3]),
                    'utilization_percent': float(parts[4]),
                    'temperature_c': float(parts[5]),
                }
        
        return None
        
    except Exception:
        return None


def extract_gpu_id(gpu_device: str) -> Optional[int]:
    """
    Extract GPU ID from device string.
    
    Args:
        gpu_device: GPU device string (e.g., 'cuda:0', 'cuda:1')
    
    Returns:
        GPU ID (int) or None if invalid format
    
    Example:
        >>> gpu_id = extract_gpu_id('cuda:0')
        >>> print(gpu_id)  # 0
    """
    if not gpu_device or not isinstance(gpu_device, str):
        return None
    
    if ':' in gpu_device:
        try:
            return int(gpu_device.split(':')[1])
        except (ValueError, IndexError):
            return None
    
    return None


def get_detailed_gpu_memory_info(gpu_device: str, current_pid: Optional[int] = None) -> Optional[dict]:
    """
    Get detailed GPU memory usage information with multiple fallback methods.
    
    Tries in order:
    1. pynvml per-process memory (most accurate)
    2. pynvml total GPU memory (fallback in containers)
    3. PyTorch allocated memory (final fallback)
    
    Args:
        gpu_device: GPU device string (e.g., 'cuda:0')
        current_pid: Process ID to query (default: current process)
    
    Returns:
        Dictionary with 'device', 'memory_used_mb', 'note' keys, or None if unavailable
    
    Example:
        >>> info = get_detailed_gpu_memory_info('cuda:0')
        >>> if info:
        ...     print(f"GPU {info['device']} using {info['memory_used_mb']:.1f} MB ({info['note']})")
    """
    import os
    
    if gpu_device is None:
        return None
    
    gpu_id = extract_gpu_id(gpu_device)
    if gpu_id is None:
        return None
    
    if current_pid is None:
        current_pid = os.getpid()
    
    # Try pynvml first (most accurate)
    try:
        import pynvml
        
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)
        
        # Try to get per-process memory
        try:
            processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            
            for proc in processes:
                if proc.pid == current_pid:
                    memory_used_mb = proc.usedGpuMemory / 1024 / 1024
                    pynvml.nvmlShutdown()
                    return {
                        'device': gpu_device,
                        'memory_used_mb': memory_used_mb,
                        'note': 'process memory',
                    }
        except Exception:
            pass
        
        # Process not found, use total GPU memory
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        memory_used_mb = mem_info.used / 1024 / 1024
        pynvml.nvmlShutdown()
        
        return {
            'device': gpu_device,
            'memory_used_mb': memory_used_mb,
            'note': 'total GPU memory',
        }
    except Exception:
        pass
    
    # Fallback to torch
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.set_device(gpu_id)
            return {
                'device': gpu_device,
                'memory_used_mb': torch.cuda.memory_allocated(gpu_id) / 1024 / 1024,
                'note': 'torch allocated memory',
            }
    except Exception:
        pass
    
    return None


