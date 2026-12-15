"""Utilities for profiling workers and processes with nsys."""

import time
from typing import List, Optional, Tuple


def parse_worker_spec(worker_spec: str) -> Optional[Tuple[int, int]]:
    """
    Parse worker specification for profiling.
    
    Args:
        worker_spec: Worker specification in format "gpu:worker_index" (e.g., "0:0")
    
    Returns:
        Tuple of (gpu_id, worker_index), or None if invalid
    """
    try:
        parts = worker_spec.split(':')
        if len(parts) != 2:
            raise ValueError(f"Invalid format: {worker_spec}")
        gpu_id = int(parts[0])
        worker_index = int(parts[1])
        return (gpu_id, worker_index)
    except (ValueError, IndexError) as e:
        print(f"[Profiling] Error parsing worker spec '{worker_spec}': {e}")
        print(f"[Profiling] Expected format: 'gpu:worker_index' (e.g., '0:0')")
        return None


def wrap_with_nsys(
    cmd: List[str],
    output_prefix: str,
    delay: int = 30,
    duration: int = 30,
    enable_kit_profiler: bool = True,
) -> Tuple[List[str], str]:
    """
    Wrap command with nsys profile for GPU profiling.
    
    Args:
        cmd: Original command to execute
        output_prefix: Prefix for output file (e.g., "worker_gpu0_idx0_profile")
        delay: Delay before starting profiling in seconds (default: 30)
        duration: Duration of profiling in seconds (default: 30)
        enable_kit_profiler: Enable Isaac Sim's Kit profiler with NVTX markers (default: True)
    
    Returns:
        Tuple of (wrapped_command, output_filename)
    """
    # Generate unique filename with timestamp
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_file = f"{output_prefix}_{timestamp}"
    
    # Build nsys profile command
    nsys_cmd = [
        "nsys", "profile",
        "--force-overwrite=true",
        f"--output={output_file}",
        "--sample=cpu",
        "--trace=cuda,nvtx,osrt,cudnn,cublas",
        "--cuda-memory-usage=true",
        "--cuda-graph-trace=node",
        f"--delay={delay}",
        f"--duration={duration}",
    ]
    
    # Add original command
    nsys_cmd.extend(cmd)
    
    # Add Kit profiler args if enabled (for Isaac Sim)
    if enable_kit_profiler:
        kit_profiler_args = "--/profiler/enabled=true --/app/profilerBackend=nvtx --/app/profileFromStart=true"
        nsys_cmd.extend(["--kit_args", kit_profiler_args])
    
    return nsys_cmd, f"{output_file}.nsys-rep"

