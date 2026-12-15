# Worker Profiling Guide

Guide for profiling DexScaleSimWorkers using NVIDIA Nsight Systems (nsys).

## Overview

`dex_scale serve` supports profiling individual workers using `nsys profile`. This allows you to capture detailed performance traces including:
- CUDA kernels
- NVTX markers
- CPU sampling
- GPU memory usage
- CUDA graph traces

## Quick Start

### Basic Profiling

Profile the first worker on GPU 0:

```bash
python -m dex_scale serve \
  --gpus 0:1 \
  --enable_cameras \
  --enable_profiling \
  --profile_worker 0:0
```

### Profile Specific Worker

To profile worker index 1 on GPU 0:

```bash
python -m dex_scale serve \
  --gpus 0:2 \
  --enable_cameras \
  --enable_profiling \
  --profile_worker 0:1
```

### Profile Worker on Different GPU

To profile the first worker on GPU 1:

```bash
python -m dex_scale serve \
  --gpus 0:2 1:2 \
  --enable_cameras \
  --enable_profiling \
  --profile_worker 1:0
```

## Command Line Options

### `--enable_profiling`
Enables nsys profiling. Must be used with `--profile_worker`.

### `--profile_worker GPU:WORKER_IDX`
Specifies which worker to profile in format `"gpu:worker_index"`.

**Examples:**
- `0:0` - GPU 0, worker index 0 (first worker on GPU 0)
- `0:1` - GPU 0, worker index 1 (second worker on GPU 0)
- `1:0` - GPU 1, worker index 0 (first worker on GPU 1)
- `2:3` - GPU 2, worker index 3 (fourth worker on GPU 2)

## Profile Output

Profiles are saved with unique timestamps to avoid overwriting:
```
worker_gpu{GPU_ID}_idx{WORKER_IDX}_profile_{TIMESTAMP}.nsys-rep
```

**Examples:**
- `worker_gpu0_idx0_profile_20241202_153045.nsys-rep` - First worker on GPU 0
- `worker_gpu1_idx2_profile_20241202_154120.nsys-rep` - Third worker on GPU 1

Each profiling run generates a unique file with a timestamp in `YYYYMMDD_HHMMSS` format.

## Worker Respawn Behavior

**Important**: After nsys completes profiling (exits after 60 seconds), the worker will automatically respawn **without profiling enabled**. 

### Key Constraints

- ✅ **Only one worker profiled per session** - Profiling is a one-time operation
- ✅ **Profiling never repeats** - Once completed, all workers spawn normally
- ✅ **No overhead after profiling** - All workers run at full speed

### Example Timeline

```
T=0s:    Profiled worker spawns WITH nsys profiling enabled
T=30s:   nsys starts capturing (after --delay=30)
T=60s:   nsys stops and exits (after --duration=30)
T=60s:   Worker process terminates (nsys exits)
T=62s:   Worker auto-respawns WITHOUT profiling (runs normally)
T=62s+:  All workers run at full speed (profiling completed)
```

If any worker crashes after profiling is completed, it will respawn WITHOUT profiling.

## Profiling Parameters

The profiling command is built by `src/dex_scale/utils/profiling_utils.py`.
With the default `--profile_delay 30 --profile_duration 30`, it uses:

```bash
nsys profile \
    --force-overwrite=true \
    --output=worker_gpu{GPU}_idx{IDX}_profile \
    --sample=cpu \
    --trace=cuda,nvtx,osrt,cudnn,cublas \
    --cuda-memory-usage=true \
    --cuda-graph-trace=node \
    --delay=30 \
    --duration=30 \
    <worker command>
```

### Parameters Explained

- `--force-overwrite=true`: Overwrite existing profile files
- `--sample=cpu`: Sample CPU activity
- `--trace=cuda,nvtx,osrt,cudnn,cublas`: Trace CUDA operations, NVTX markers, OS runtime, cuDNN, cuBLAS
- `--cuda-memory-usage=true`: Track GPU memory usage
- `--cuda-graph-trace=node`: Trace CUDA graph nodes
- `--delay=30`: Start profiling after 30 seconds (skip startup)
- `--duration=30`: Profile for 30 seconds

### Isaac Sim Profiler Integration

The worker is also launched with Isaac Sim's built-in profiler enabled:
```
--kit_args "--/profiler/enabled=true --/app/profilerBackend=nvtx --/app/profileFromStart=true"
```

This adds NVTX markers from Isaac Sim for better visibility into simulation operations.

## Viewing Profiles

### On Linux

Open directly with Nsight Systems:
```bash
nsys-ui worker_gpu0_idx0_profile.nsys-rep
```

### Transfer to Windows

1. Transfer the `.nsys-rep` file to Windows
2. Open with Nsight Systems (Windows version)

### Nsight Systems Download

Download from: https://developer.nvidia.com/nsight-systems

## Complete Example

### 1. Start Worker Pool with Profiling

```bash
python -m dex_scale serve \
  --gpus 0:2 1:2 \
  --enable_cameras \
  --enable_profiling \
  --profile_worker 0:0
```

Profiling-specific output (abridged):
```
Profiling: ENABLED for worker 0:0 (delay=30s, duration=30s)
[WorkerPool] Profiling ENABLED for GPU 0, worker 0 (delay=30s, duration=30s)
[WorkerPool] Worker will respawn WITHOUT profiling after nsys completes
[WorkerPool] Profile output: worker_gpu0_idx0_profile_20241202_153045.nsys-rep
[WorkerPool] Command: nsys profile --force-overwrite=true --output=worker_gpu0_idx0_profile_20241202_153045 ...
```

### 2. Run Training

In another terminal:
```bash
python -m dex_scale.runners.single_task_orchestrator \
  --task Isaac-Cartpole-Camera-Direct \
  --total_envs 1024 \
  --envs_per_rollout 1024 \
  --rollout_gpu cuda:0 \
  --learner_gpu cuda:1
```

### 3. Wait for Profiling and View Profile

After ~60 seconds, you'll see:
```
[WorkerPool] Worker died: GPU 0, PID 12345, index 0 (total restarts: 1)
[WorkerPool] Profiling already completed - spawning worker normally
[WorkerPool] Spawning worker on GPU 0 (index 0)...
```

View the profile:
```bash
# List profiles
ls -lh worker_gpu*_profile_*.nsys-rep

# View the profile
nsys-ui worker_gpu0_idx0_profile_20241202_153045.nsys-rep
```

The replacement worker is available without the profiler. The running
experiment's recovery policy determines whether its interrupted collector is
resubmitted; inspect experiment status and worker logs.

## Profiling Multiple Workers

**Important**: Only **one worker is profiled per session**. Once profiling completes, all workers spawn normally without profiling.

### To Profile Different Workers

Restart the worker pool with a different `--profile_worker` specification:

```bash
# Session 1: Profile first worker on GPU 0
python -m dex_scale serve \
  --gpus 0:2 --enable_cameras \
  --enable_profiling --profile_worker 0:0
# Wait for profiling to complete (60s), then Ctrl+C

# Session 2: Profile second worker on GPU 0
python -m dex_scale serve \
  --gpus 0:2 --enable_cameras \
  --enable_profiling --profile_worker 0:1
# Wait for profiling to complete (60s), then Ctrl+C

# Session 3: Profile worker on different GPU
python -m dex_scale serve \
  --gpus 0:2 1:2 --enable_cameras \
  --enable_profiling --profile_worker 1:0
```

Each session generates a unique profile file with a timestamp.

## Troubleshooting

### Profile Not Generated

**Issue**: No `.nsys-rep` file after running
**Solution**: 
- Wait for full duration (30s delay + 30s profiling = 60s minimum)
- Check worker is actually executing work (not idle)
- Verify nsys is installed: `which nsys`
- Check current directory for files: `ls -lh worker_gpu*_profile_*.nsys-rep`

### Worker Keeps Restarting

**Issue**: Worker respawns repeatedly after profiling
**Solution**: One restart after the profiled process exits is expected. Repeated
restarts require inspecting worker errors. The replacement should start without
profiling; check logs to confirm:
```
[WorkerPool] Profiling already completed - spawning worker normally
```

All subsequent worker spawns (for any GPU/index) will be normal, without profiling overhead.

### Permission Denied

**Issue**: Cannot write profile file
**Solution**: 
- Check write permissions in current directory
- Run from a directory you own

### Worker Crashes During Profiling

**Issue**: Worker exits with error during profiling
**Solution**:
- Check `logs/dex_workers/script_failed_*/` for error logs
- Try profiling without `--enable_cameras` first
- Reduce `serve --profile_duration` if running out of memory

### nsys Not Found

**Issue**: `nsys: command not found`
**Solution**:
```bash
# Check if nsys is installed
dpkg -l | grep nsight

# Install Nsight Systems
# Download .deb from https://developer.nvidia.com/nsight-systems
sudo dpkg -i NsightSystems-*.deb
```

## Best Practices

1. **Profile One Worker**: Only profile one worker at a time to minimize overhead
2. **Use Appropriate Delay**: Set `serve --profile_delay` long enough for Isaac Sim to initialize and the workload to begin (default: 30s; the CLI suggests about 300s for Isaac Sim steady state)
3. **Reasonable Duration**: Bound the capture with `serve --profile_duration` (default: 30s)
4. **Keep server access**: Profiling uses the normal server/worker launch path; no separate HTTP-enable flag is needed
5. **Check Disk Space**: Profile files can be 100MB-1GB depending on complexity

## Integration with Orchestrator

Profiling works seamlessly with the single task orchestrator:

```bash
# Terminal 1: Start profiled worker pool
python -m dex_scale serve \
  --gpus 0:1 \
  --enable_cameras \
  --enable_profiling --profile_worker 0:0

# Terminal 2: Run orchestrator (no changes needed)
python -m dex_scale.runners.single_task_orchestrator \
  --task Isaac-Cartpole-Camera-Direct \
  --total_envs 1024 \
  --rollout_gpu cuda:0 \
  --learner_gpu cuda:1
```

The orchestrator will use the profiled worker normally, and the profile will capture the actual training workload.

## See Also

- Profiling command builder: [`profiling_utils.py`](../src/dex_scale/utils/profiling_utils.py)
- NVTX markers in code: Search for `torch.cuda.nvtx.range_push/pop`
- Nsight Systems docs: https://docs.nvidia.com/nsight-systems/

## References

- [NVIDIA Nsight Systems](https://developer.nvidia.com/nsight-systems)
- [NVTX Documentation](https://docs.nvidia.com/cuda/nvtx/index.html)
- [Isaac Sim Profiling](https://docs.omniverse.nvidia.com/isaacsim/latest/manual_standalone_python.html#profiling)
