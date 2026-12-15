"""
Benchmark env.step() on cuda:0 worker.

Copy this file to the dex_worker's script_queue directory:
    cp scripts/examples/simple/benchmark_cuda0.py /path/to/script_queue_<PID>/
"""

import time
import torch
import gymnasium as gym
from isaaclab_tasks.utils import parse_env_cfg
import isaaclab_tasks  # noqa: F401

# Configuration
TASK = "Isaac-Cartpole-Camera-Direct"
NUM_ENVS = 1024
NUM_STEPS = 6000
WARMUP_STEPS = 10
DEVICE = "cuda:0"
WORKER_ID = 0

def main():
    """Benchmark pure env.step() performance."""
    
    worker_prefix = f"[Worker {WORKER_ID} GPU {DEVICE}]"
    
    print("\n" + "="*80)
    print(f"{worker_prefix} ISAAC SIM ENV.STEP() BENCHMARK")
    print("="*80)
    print(f"Task: {TASK}")
    print(f"Num envs: {NUM_ENVS}")
    print(f"Steps: {NUM_STEPS} (+ {WARMUP_STEPS} warmup)")
    print(f"Device: {DEVICE}")
    print("="*80 + "\n")
    
    # Create environment
    print(f"{worker_prefix} Creating environment...")
    env_cfg = parse_env_cfg(TASK, device=DEVICE, num_envs=NUM_ENVS, use_fabric=True)
    env = gym.make(TASK, cfg=env_cfg)
    
    # Print device info
    print(f"{worker_prefix} Environment created:")
    print(f"  - env.device: {env.unwrapped.device}")
    print(f"  - env.sim.device: {env.unwrapped.sim.device}")
    print(f"  - CUDA current device: cuda:{torch.cuda.current_device()}")
    
    # Check carb settings
    try:
        import carb
        settings = carb.settings.get_settings()
        wait_idle = settings.get('/app/hydraEngine/waitIdle')
        wait_ms = settings.get('/app/hydraEngine/waitMs')
        print(f"  - hydraEngine/waitIdle: {wait_idle}")
        print(f"  - hydraEngine/waitMs: {wait_ms}")
    except:
        print(f"  - Could not read carb settings")
    
    print()
    
    # Reset environment
    print(f"{worker_prefix} Resetting environment...")
    obs, _ = env.reset()
    print(f"{worker_prefix} Observation shape: {obs['policy'].shape}, device: {obs['policy'].device}")
    
    # Create random actions - get correct shape from action_space
    # action_space.shape is (num_envs, action_dim) so we need the last dimension
    action_space_shape = env.action_space.shape
    if len(action_space_shape) == 1:
        action_dim = action_space_shape[0]
    else:
        action_dim = action_space_shape[-1]  # Last dimension is action_dim
    
    print(f"{worker_prefix} Action space shape: {action_space_shape}, action_dim: {action_dim}")
    actions = torch.zeros(NUM_ENVS, action_dim, device=env.unwrapped.device)
    
    print(f"\n{worker_prefix} Starting warmup ({WARMUP_STEPS} steps)...")
    for i in range(WARMUP_STEPS):
        actions.uniform_(-1.0, 1.0)
        obs, rewards, dones, truncated, infos = env.step(actions)
    
    print(f"{worker_prefix} Warmup complete. Starting benchmark...")
    print()
    
    # Benchmark loop
    step_times = []
    
    for i in range(NUM_STEPS):
        # Random actions
        actions.uniform_(-1.0, 1.0)
        
        # Time env.step()
        t_start = time.perf_counter()
        obs, rewards, dones, truncated, infos = env.step(actions)
        t_end = time.perf_counter()
        
        step_time_ms = (t_end - t_start) * 1000
        step_times.append(step_time_ms)
        
        # Print every 10 steps
        if i % 10 == 0:
            print(f"{worker_prefix} Step {i}/{NUM_STEPS}: {step_time_ms:.2f} ms")
    
    # Statistics
    import statistics
    
    avg_time = statistics.mean(step_times)
    min_time = min(step_times)
    max_time = max(step_times)
    median_time = statistics.median(step_times)
    stdev_time = statistics.stdev(step_times) if len(step_times) > 1 else 0
    fps = 1000.0 / avg_time if avg_time > 0 else 0
    
    print()
    print("="*80)
    print(f"{worker_prefix} BENCHMARK RESULTS")
    print("="*80)
    print(f"Device: {DEVICE}")
    print(f"Steps completed: {NUM_STEPS}")
    print(f"Average time:    {avg_time:.2f} ms")
    print(f"Median time:     {median_time:.2f} ms")
    print(f"Min time:        {min_time:.2f} ms")
    print(f"Max time:        {max_time:.2f} ms")
    print(f"Std deviation:   {stdev_time:.2f} ms")
    print(f"FPS per env:     {fps:.1f}")
    print(f"Total FPS:       {fps * NUM_ENVS:.0f}")
    print("="*80 + "\n")
    
    # Cleanup
    env.close()


if __name__ == "__main__":
    main()

