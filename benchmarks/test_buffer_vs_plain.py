"""
Compare plain tensor vs SharedGPUStorage tensor with REAL Isaac Sim environments.

Tests both camera and non-camera environments to isolate rendering overhead.

Stream Management:
  - Uses torch.cuda.set_stream(sim_stream) to force Isaac Sim onto dedicated stream
  - If Isaac Sim internally calls cudaDeviceSynchronize(), all streams will STILL block
  - Camera rendering likely requires sync for pixel readback
  - Non-camera (state-based) environments might avoid sync

Usage:
  python benchmarks/test_buffer_vs_plain.py           # Simple state-based env (fast)
  python benchmarks/test_buffer_vs_plain.py --camera  # Camera environment (with rendering)

Profiling:
  nsys profile -o profile_no_camera --trace=cuda,nvtx --delay=35 --duration=20 \\
    python benchmarks/test_buffer_vs_plain.py
    
  nsys profile -o profile_camera --trace=cuda,nvtx --delay=35 --duration=20 \\
    python benchmarks/test_buffer_vs_plain.py --camera
"""

import time
from contextlib import contextmanager
from dataclasses import replace
import torch
import os
import queue
import torch.multiprocessing as mp
from typing import Optional
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'

# Set multiprocessing start method for CUDA compatibility
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass  # Already set

# Global Isaac Sim environment (initialized once, reused across tests)
ISAAC_ENV = None
ISAAC_SIM_APP = None
ISAAC_ENV_USE_CAMERA = None  # Track which camera mode was used for initialization


@contextmanager
def _claimed_writer(config, worker_device, *, verbose=False):
    """Own storage until a write-only benchmark's IPC client and copies finish."""
    # Keep the import after Isaac Sim initialization, like the benchmark callers.
    from dex_scale.replay_buffers import SharedGPUStorage

    owner = SharedGPUStorage(config, role="owner", verbose=verbose)
    writer = None
    claim = None
    try:
        with torch.cuda.device(worker_device):
            writer = SharedGPUStorage(replace(config, device=worker_device), role="writer", verbose=verbose)
            claim = writer.claim_slots(worker_id=1, num_slots=config.max_num_slots, timeout=30.0)
            yield writer, *claim
    finally:
        try:
            if writer is not None:
                try:
                    writer.flush_pending_copies()
                    # These benchmarks issue writes on explicit streams as well
                    # as defaults. Cleanup must cover either success or failure.
                    torch.cuda.synchronize(worker_device)
                    torch.cuda.synchronize(config.device)
                    if claim is not None:
                        writer.abandon_slots(*claim)
                finally:
                    writer.close()
        finally:
            owner.close()
            owner.unlink()


def initialize_isaac_env(num_envs=1024, device="cuda:0", use_camera=False, task_name=None):
    """
    Initialize Isaac Sim environment once for reuse across tests.
    
    Args:
        num_envs: Number of environments
        device: Device to run on
        use_camera: If True, use camera environment. If False, use simple state-based env.
        task_name: Optional task name (e.g., "Isaac-Reorient-Cube-Shadow-Camera-Direct")
                   If None, uses Cartpole environments
    
    Returns (env, simulation_app, obs_shape).
    """
    global ISAAC_ENV, ISAAC_SIM_APP, ISAAC_ENV_USE_CAMERA
    
    # Check if we can reuse existing environment
    if ISAAC_ENV is not None and ISAAC_ENV_USE_CAMERA == use_camera:
        # Same camera mode - reuse existing environment
        obs_space = ISAAC_ENV.observation_space
        if hasattr(obs_space, 'spaces'):
            # Dict observation space (camera env)
            obs_shape = obs_space["policy"].shape[1:]
        else:
            # Box observation space (simple env)
            obs_shape = obs_space.shape[1:]
        return ISAAC_ENV, ISAAC_SIM_APP, obs_shape
    
    # Camera mode changed or first initialization - need to reinitialize
    if ISAAC_ENV is not None:
        print(f"⚠️  Environment already initialized")
        print(f"⚠️  Must restart Python to change environment (global state issue)")
        return None, None, None
    
    env_type = task_name if task_name else ("RGB Camera" if use_camera else "Simple State")
    print(f"\n[Isaac Sim] Initializing {env_type} environment (this takes ~10s)...")
    
    try:
        # CRITICAL: Must initialize AppLauncher BEFORE any Isaac Sim imports (like test_production_minimal.py)
        from isaaclab.app import AppLauncher
        
        # Determine if cameras should be enabled
        # If custom task name provided, check if it contains "Vision", "Camera", "RGB", or "Depth"
        # Otherwise use the use_camera flag
        needs_cameras = use_camera
        if task_name and any(keyword in task_name for keyword in ["Vision", "Camera", "RGB", "Depth", "Image"]):
            needs_cameras = True
            print(f"[Isaac Sim] Detected vision/camera task - enabling cameras")
        
        # Configure app launcher for headless mode
        app_launcher = AppLauncher(
            headless=True,
            enable_cameras=needs_cameras,
            kit_args="--/profiler/enabled=true --/app/profilerBackend=nvtx --/app/profileFromStart=true"
        )
        ISAAC_SIM_APP = app_launcher.app
        
        # Import tasks AFTER AppLauncher (critical order!)
        print("[Isaac Sim] Importing Isaac Lab tasks...")
        import isaaclab_tasks  # noqa: F401
        import gymnasium as gym
        
        # NOW create environment (after isaaclab_tasks)
        print("[Isaac Sim] Creating environment...")
        
        if task_name:
            # Use gym.make for registered environments (like Repose-Cube)
            print(f"[Isaac Sim] Loading task from registry: {task_name}")
            from isaaclab_tasks.utils import parse_env_cfg
            
            env_cfg = parse_env_cfg(task_name, device=device, num_envs=num_envs, use_fabric=True)
            ISAAC_ENV = gym.make(task_name, cfg=env_cfg)
        elif use_camera:
            # Camera environment (RGB camera) - Cartpole
            from isaaclab_tasks.direct.cartpole.cartpole_camera_env import CartpoleRGBCameraEnvCfg, CartpoleCameraEnv
            env_cfg = CartpoleRGBCameraEnvCfg()
            env_cfg.scene.num_envs = num_envs
            env_cfg.sim.device = device
            ISAAC_ENV = CartpoleCameraEnv(cfg=env_cfg)
        else:
            # Simple state-based environment (no cameras) - Cartpole
            from isaaclab_tasks.direct.cartpole.cartpole_env import CartpoleEnvCfg, CartpoleEnv
            env_cfg = CartpoleEnvCfg()
            env_cfg.scene.num_envs = num_envs
            env_cfg.sim.device = device
            ISAAC_ENV = CartpoleEnv(cfg=env_cfg)
        
        # Get observation shape from environment (call reset like test_production_minimal.py)
        print("[Isaac Sim] Resetting environment to get observation shape...")
        obs, _ = ISAAC_ENV.reset()
        
        # Extract observations based on structure
        print(f"[Isaac Sim] Observation type: {type(obs)}")
        if isinstance(obs, dict):
            print(f"[Isaac Sim] Observation keys: {obs.keys()}")
            obs_data = obs["policy"]  # Dict observation (camera env or complex obs)
        else:
            obs_data = obs  # Direct tensor (state-based env)
        obs_shape = obs_data.shape[1:]  # Remove batch dimension
        
        print(f"[Isaac Sim] ✓ Initialized with {num_envs} envs")
        print(f"[Isaac Sim]   Observation shape: {obs_shape}")
        print(f"[Isaac Sim]   Observation size: {obs_data[0].numel() * 4 / 1024 / 1024:.2f} MB per env")
        
        # Track which camera mode we used
        ISAAC_ENV_USE_CAMERA = use_camera
        
        return ISAAC_ENV, ISAAC_SIM_APP, obs_shape
        
    except (ImportError, TypeError) as e:
        print(f"[Isaac Sim] ✗ Not available or incompatible: {e}")
        if ISAAC_SIM_APP is not None:
            try:
                ISAAC_SIM_APP.close()
            except:
                pass
        ISAAC_ENV = None
        ISAAC_SIM_APP = None
        return None, None, None


def simulate_env_step(batch_size, obs_shape, device="cuda:0", sim_stream=None):
    """
    Simulate environment step with synthetic GPU work.
    Returns obs tensor and event that signals when obs is ready.
    """
    if sim_stream is None:
        sim_stream = torch.cuda.current_stream(device)
    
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


def simulate_real_env_step(env, static_actions, device="cuda:0", sim_stream=None):
    """
    Simulate environment step using REAL Isaac Sim environment.
    Returns obs tensor and event that signals when obs is ready.
    
    Attempts to force Isaac Sim onto sim_stream by setting it as current stream.
    """
    if sim_stream is None:
        sim_stream = torch.cuda.current_stream(device)
    
    # CRITICAL: Set sim_stream as THE current stream for this device
    # This makes it the default for all CUDA ops (including Isaac Sim's internal ops)
    prev_stream = torch.cuda.current_stream(device)
    torch.cuda.set_stream(sim_stream)
    
    try:
        # Isaac Sim env.step() - should now use sim_stream as "current"
        torch.cuda.nvtx.range_push("Isaac Sim env.step()")
        obs, rewards, dones, truncated, infos = env.step(static_actions)
        
        # Handle both Dict observations (camera env) and Box observations (simple env)
        if isinstance(obs, dict):
            obs_data = obs["policy"]
        else:
            obs_data = obs
        torch.cuda.nvtx.range_pop()
        
        # CRITICAL: Immediately clone the observation to break default stream dependency
        # Isaac Sim might create obs on default stream; this forces it onto sim_stream
        torch.cuda.nvtx.range_push("Clone obs to break default stream dependency")
        obs_detached = obs_data.clone()  # Clone within sim_stream context
        torch.cuda.nvtx.range_pop()
        
        # Record event when obs is ready (NO synchronize!)
        torch.cuda.nvtx.range_push("Record Event (obs ready)")
        obs_ready_event = torch.cuda.Event()
        obs_ready_event.record(sim_stream)
        torch.cuda.nvtx.range_pop()
        
        return obs_detached, obs_ready_event
    finally:
        # Restore previous stream
        torch.cuda.set_stream(prev_stream)


def test_with_plain_tensor():
    """Baseline: Plain PyTorch tensor (from original test)."""
    print("\n" + "="*80)
    print("TEST 1: Plain PyTorch Tensor (baseline)")
    print("="*80)
    
    batch_size = 1024
    obs_shape = (200000,)
    buffer_size = 10
    num_iterations = 50
    buffer_device = torch.device("cuda:1")
    worker_device = "cuda:0"
    
    # Plain tensors (same structure as SharedGPUStorage: [T, N, *shape])
    obs_buffer = torch.zeros((buffer_size, batch_size, *obs_shape), dtype=torch.float32, device=buffer_device)
    actions_buffer = torch.zeros((buffer_size, batch_size, 1), dtype=torch.float32, device=buffer_device)
    rewards_buffer = torch.zeros((buffer_size, batch_size), dtype=torch.float32, device=buffer_device)
    dones_buffer = torch.zeros((buffer_size, batch_size), dtype=torch.bool, device=buffer_device)
    
    # Circular buffers
    circular_obs = [torch.zeros((batch_size, *obs_shape), dtype=torch.float32, device=worker_device) for _ in range(10)]
    
    # Static data
    static_actions = torch.randn((batch_size, 1), dtype=torch.float32, device=worker_device)
    static_rewards = torch.randn(batch_size, dtype=torch.float32, device=worker_device)
    static_dones = torch.zeros(batch_size, dtype=torch.bool, device=worker_device)
    
    # Create streams
    sim_stream = torch.cuda.Stream(device=worker_device)
    buffer_stream = torch.cuda.Stream(device=buffer_device)
    
    worker_start = time.perf_counter()
    
    for i in range(num_iterations):
        torch.cuda.nvtx.range_push(f"Iter{i}")
        
        # 1. Simulate env step
        torch.cuda.nvtx.range_push("EnvStep")
        obs_torch, obs_ready_event = simulate_env_step(
            batch_size, obs_shape, device=worker_device, sim_stream=sim_stream
        )
        torch.cuda.nvtx.range_pop()
        
        # 2. Copy to circular buffer on worker device
        circular_idx = i % len(circular_obs)
        with torch.cuda.stream(sim_stream):
            circular_obs[circular_idx].copy_(obs_torch, non_blocking=True)
            circular_event = torch.cuda.Event()
            circular_event.record(sim_stream)
        
        # 3. Write ALL data to shared replay buffer (cross-GPU)
        torch.cuda.nvtx.range_push(f"BufferWrite")
        with torch.cuda.stream(buffer_stream):
            buffer_stream.wait_event(circular_event)
            buffer_slot = i % 10
            # Write all 4 tensors (apples-to-apples with add_timestep)
            obs_buffer[buffer_slot, :].copy_(circular_obs[circular_idx], non_blocking=True)
            actions_buffer[buffer_slot, :].copy_(static_actions, non_blocking=True)
            rewards_buffer[buffer_slot, :].copy_(static_rewards, non_blocking=True)
            dones_buffer[buffer_slot, :].copy_(static_dones, non_blocking=True)
        torch.cuda.nvtx.range_pop()
        
        torch.cuda.nvtx.range_pop()
    
    # Wait for all work to complete
    torch.cuda.synchronize()
    
    worker_time = (time.perf_counter() - worker_start) * 1000
    print(f"Completed in {worker_time:.2f} ms ({worker_time/num_iterations:.2f} ms/iter)")
    
    return worker_time


def test_env_stepping_only():
    """Baseline: Only env stepping, no buffer operations."""
    print("\n" + "="*80)
    print("TEST 1.5: Env Stepping Only (no buffer ops)")
    print("="*80)
    
    batch_size = 1024
    obs_shape = (200000,)
    num_iterations = 50
    worker_device = "cuda:0"
    
    # Create stream for simulation
    sim_stream = torch.cuda.Stream(device=worker_device)
    
    worker_start = time.perf_counter()
    
    for i in range(num_iterations):
        torch.cuda.nvtx.range_push(f"Iter{i}")
        
        # ONLY simulate env step - no buffer operations
        torch.cuda.nvtx.range_push("EnvStep")
        obs_torch, obs_ready_event = simulate_env_step(
            batch_size, obs_shape, device=worker_device, sim_stream=sim_stream
        )
        torch.cuda.nvtx.range_pop()
        
        torch.cuda.nvtx.range_pop()
    
    # Wait for all work to complete
    torch.cuda.synchronize()
    
    worker_time = (time.perf_counter() - worker_start) * 1000
    print(f"Completed in {worker_time:.2f} ms ({worker_time/num_iterations:.2f} ms/iter)")
    print(f"Pure env stepping overhead: {worker_time/num_iterations:.2f} ms/iter")
    
    return worker_time


def test_with_buffer_tensor():
    """Test with SharedGPUStorage tensor (same code, different tensor)."""
    print("\n" + "="*80)
    print("TEST 2: SharedGPUStorage Tensor")
    print("="*80)
    
    # Import dex_scale (after Isaac Lab if initialized)
    from dex_scale.replay_buffers import SharedGPUStorage, SharedStorageConfig
    
    batch_size = 1024
    obs_shape = (200000,)
    buffer_size = 10
    num_iterations = 50
    buffer_device = "cuda:1"  # String, not torch.device
    worker_device = "cuda:0"
    
    # Create SharedGPUStorage
    buffer_config = SharedStorageConfig(
        timesteps=buffer_size,
        max_num_slots=batch_size,
        input_shape=obs_shape,
        output_shape=(1,),  # dummy
        device=buffer_device,
        buffer_name="test_buffer_tensor",
        extra_tensors=[],
    )
    
    buffer = SharedGPUStorage(buffer_config, role="owner", verbose=False)
    
    # Get all buffer tensors (same structure as plain tensor: [T, N, *shape])
    obs_buffer = buffer.tensor_store.get_core_tensor('observations')
    actions_buffer = buffer.tensor_store.get_core_tensor('actions')
    rewards_buffer = buffer.tensor_store.get_core_tensor('rewards')
    dones_buffer = buffer.tensor_store.get_core_tensor('dones')
    
    print(f"Buffer obs tensor shape: {obs_buffer.shape}, device: {obs_buffer.device}")
    
    # Circular buffers
    circular_obs = [torch.zeros((batch_size, *obs_shape), dtype=torch.float32, device=worker_device) for _ in range(10)]
    
    # Static data
    static_actions = torch.randn((batch_size, 1), dtype=torch.float32, device=worker_device)
    static_rewards = torch.randn(batch_size, dtype=torch.float32, device=worker_device)
    static_dones = torch.zeros(batch_size, dtype=torch.bool, device=worker_device)
    
    # Create streams
    sim_stream = torch.cuda.Stream(device=worker_device)
    buffer_stream = torch.cuda.Stream(device=buffer_device)
    
    worker_start = time.perf_counter()
    
    for i in range(num_iterations):
        torch.cuda.nvtx.range_push(f"Iter{i}")
        
        # 1. Simulate env step
        torch.cuda.nvtx.range_push("EnvStep")
        obs_torch, obs_ready_event = simulate_env_step(
            batch_size, obs_shape, device=worker_device, sim_stream=sim_stream
        )
        torch.cuda.nvtx.range_pop()
        
        # 2. Copy to circular buffer on worker device
        circular_idx = i % len(circular_obs)
        with torch.cuda.stream(sim_stream):
            circular_obs[circular_idx].copy_(obs_torch, non_blocking=True)
            circular_event = torch.cuda.Event()
            circular_event.record(sim_stream)
        
        # 3. Write ALL data to shared replay buffer (cross-GPU)
        torch.cuda.nvtx.range_push(f"BufferWrite")
        with torch.cuda.stream(buffer_stream):
            buffer_stream.wait_event(circular_event)
            buffer_slot = i % 10
            # Write all 4 tensors (apples-to-apples with add_timestep)
            obs_buffer[buffer_slot, :].copy_(circular_obs[circular_idx], non_blocking=True)
            actions_buffer[buffer_slot, :].copy_(static_actions, non_blocking=True)
            rewards_buffer[buffer_slot, :].copy_(static_rewards, non_blocking=True)
            dones_buffer[buffer_slot, :].copy_(static_dones, non_blocking=True)
        torch.cuda.nvtx.range_pop()
        
        torch.cuda.nvtx.range_pop()
    
    # Wait for all work to complete
    sim_stream.synchronize()
    buffer_stream.synchronize()
    
    worker_time = (time.perf_counter() - worker_start) * 1000
    print(f"Completed in {worker_time:.2f} ms ({worker_time/num_iterations:.2f} ms/iter)")
    
    # Cleanup
    buffer.close()
    buffer.unlink()
    
    return worker_time


def test_with_add_timestep():
    """Test with buffer.add_timestep() method."""
    print("\n" + "="*80)
    print("TEST 3: SharedGPUStorage.add_timestep() Method")
    print("="*80)
    
    # Import dex_scale (after Isaac Lab if initialized)
    from dex_scale.replay_buffers import SharedStorageConfig
    
    batch_size = 1024
    obs_shape = (200000,)
    buffer_size = 10
    num_iterations = 50
    buffer_device = "cuda:1"
    worker_device = "cuda:0"
    
    # Create SharedGPUStorage
    buffer_config = SharedStorageConfig(
        timesteps=buffer_size,
        max_num_slots=batch_size,
        input_shape=obs_shape,
        output_shape=(1,),  # dummy
        device=buffer_device,
        buffer_name="test_add_timestep",
        extra_tensors=[],
        use_separate_process=False,
    )
    
    with _claimed_writer(buffer_config, worker_device) as (buffer, slot_start, slot_count):
        print(f"Claimed slots: start={slot_start}, count={slot_count}")
    
        # Circular buffers
        circular_obs = [torch.zeros((batch_size, *obs_shape), dtype=torch.float32, device=worker_device) for _ in range(10)]
    
        # Static data (same as other tests)
        static_actions = torch.randn((batch_size, 1), dtype=torch.float32, device=worker_device)
        static_rewards = torch.randn(batch_size, dtype=torch.float32, device=worker_device)
        static_dones = torch.zeros(batch_size, dtype=torch.bool, device=worker_device)
    
        # Create streams
        sim_stream = torch.cuda.Stream(device=torch.device(worker_device))
        buffer_stream = torch.cuda.Stream(device=torch.device(buffer_device))
    
        worker_start = time.perf_counter()
    
        for i in range(num_iterations):
            torch.cuda.nvtx.range_push(f"Iter{i}")
        
            # 1. Simulate env step
            torch.cuda.nvtx.range_push("EnvStep")
            obs_torch, obs_ready_event = simulate_env_step(
                batch_size, obs_shape, device=worker_device, sim_stream=sim_stream
            )
            torch.cuda.nvtx.range_pop()
        
            # 2. Copy to circular buffer on worker device
            circular_idx = i % len(circular_obs)
            with torch.cuda.stream(sim_stream):
                circular_obs[circular_idx].copy_(obs_torch, non_blocking=True)
                circular_event = torch.cuda.Event()
                circular_event.record(sim_stream)
        
            # 3. Write to buffer using add_timestep() method
            torch.cuda.nvtx.range_push(f"BufferWrite_add_timestep")
            with torch.cuda.stream(buffer_stream):
                buffer_stream.wait_event(circular_event)
                buffer_slot = i % 10
            
                # Use add_timestep API (writes all 4 tensors)
                buffer.add_timestep(
                    slot_start=slot_start,
                    slot_count=slot_count,
                    timestep=buffer_slot,
                    observations=circular_obs[circular_idx],
                    actions=static_actions,
                    rewards=static_rewards,
                    dones=static_dones,
                )
            torch.cuda.nvtx.range_pop()
        
            torch.cuda.nvtx.range_pop()
    
        # Wait for all work to complete
        sim_stream.synchronize()
        buffer_stream.synchronize()
        buffer.flush_pending_copies()
    
        worker_time = (time.perf_counter() - worker_start) * 1000
        print(f"Completed in {worker_time:.2f} ms ({worker_time/num_iterations:.2f} ms/iter)")
    
        return worker_time


def test_with_real_isaac_env_only(num_iterations=500):
    """Test ONLY Isaac Sim env.step() without any buffer operations."""
    print("\n" + "="*80)
    print(f"TEST 4: Real Isaac Sim ONLY (no buffer) - {num_iterations} iterations")
    print("="*80)
    
    # Use already-initialized Isaac Sim environment
    global ISAAC_ENV, ISAAC_SIM_APP
    env = ISAAC_ENV
    
    if env is None:
        print("⚠️  Skipping - Isaac Sim not available or incompatible")
        return None
    
    # Get observation shape from environment
    obs_space = env.observation_space
    if hasattr(obs_space, 'spaces'):
        isaac_obs_shape = obs_space["policy"].shape[1:]
    else:
        isaac_obs_shape = obs_space.shape[1:]
    
    # Handle wrapped vs unwrapped environments
    batch_size = getattr(env, 'num_envs', None) or env.unwrapped.num_envs
    worker_device = "cuda:0"
    
    print(f"Using Isaac Sim obs_shape: {isaac_obs_shape}")
    print(f"Running {num_iterations} iterations of pure env.step()...")
    
    # Static actions for Isaac Sim
    action_dim = env.action_space.shape[1] if len(env.action_space.shape) > 1 else env.action_space.shape[0]
    static_actions = torch.zeros((batch_size, action_dim), dtype=torch.float32, device=worker_device)
    
    # Create stream for env work
    sim_stream = torch.cuda.Stream(device=worker_device)
    
    # Reset environment
    print("Resetting environment...")
    try:
        env.reset()
        print("✓ Environment reset successful")
    except (TypeError, RuntimeError) as e:
        print(f"✗ Environment reset failed: {e}")
        print(f"⚠️  Skipping test - Isaac Sim initialization issue")
        return None
    
    # Warmup
    for _ in range(10):
        obs_torch, _ = simulate_real_env_step(env, static_actions, device=worker_device, sim_stream=sim_stream)
    torch.cuda.synchronize()
    
    # Timed run - ONLY env.step(), no buffer operations
    worker_start = time.perf_counter()
    
    for i in range(num_iterations):
        torch.cuda.nvtx.range_push(f"Iter{i}")
        
        # ONLY env step - no circular buffer, no cross-GPU copies, no buffer writes
        torch.cuda.nvtx.range_push("RealEnvStep")
        obs_torch, obs_ready_event = simulate_real_env_step(
            env, static_actions, device=worker_device, sim_stream=sim_stream
        )
        torch.cuda.nvtx.range_pop()
        
        torch.cuda.nvtx.range_pop()
    
    # Wait for sim stream to complete
    sim_stream.synchronize()
    
    worker_time = (time.perf_counter() - worker_start) * 1000
    avg_time = worker_time / num_iterations
    steps_per_sec = (num_iterations * batch_size) / (worker_time / 1000)
    
    print(f"Completed in {worker_time:.2f} ms ({avg_time:.3f} ms/iter)")
    print(f"Throughput: {steps_per_sec:,.0f} steps/sec")
    
    return worker_time


def test_with_real_isaac_env_plain_tensor(num_iterations=50000):
    """Test with REAL Isaac Sim environment + plain tensor (direct access)."""
    print("\n" + "="*80)
    print(f"TEST 5: Real Isaac Sim + Plain Tensor - {num_iterations} iterations")
    print("="*80)
    
    # Use already-initialized Isaac Sim environment
    global ISAAC_ENV, ISAAC_SIM_APP
    env = ISAAC_ENV
    
    if env is None:
        print("⚠️  Skipping - Isaac Sim not available or incompatible")
        return None
    
    # Get observation shape from environment
    obs_space = env.observation_space
    if hasattr(obs_space, 'spaces'):
        isaac_obs_shape = obs_space["policy"].shape[1:]
    else:
        isaac_obs_shape = obs_space.shape[1:]
    
    # Handle wrapped vs unwrapped environments
    batch_size = getattr(env, 'num_envs', None) or env.unwrapped.num_envs
    obs_shape = isaac_obs_shape  # Use Isaac Sim's actual obs shape
    buffer_size = 10
    buffer_device = torch.device("cuda:1")
    worker_device = "cuda:0"
    
    # Work around Isaac Sim's internal cudaDeviceSynchronize() by completing copies early
    SYNC_BUFFER_STREAM_EACH_ITER = False  # Set to True to test explicit sync
    USE_EAGER_STAGING_COPY = True  # Immediately copy Isaac's obs to break memory dependency
    USE_PINNED_MEMORY = False  # Allocate tensors with pinned memory backing
    ENABLE_MEMPOOL_ACCESS = True  # Enable memory pool peer access between GPUs
    
    print(f"Using Isaac Sim obs_shape: {obs_shape}")
    print(f"Explicit buffer stream sync each iter: {SYNC_BUFFER_STREAM_EACH_ITER}")
    print(f"Eager staging copy (break Isaac dependency): {USE_EAGER_STAGING_COPY}")
    print(f"Pinned memory allocation: {USE_PINNED_MEMORY}")
    print(f"Enable mempool access: {ENABLE_MEMPOOL_ACCESS}")
    
    # Create streams FIRST (before allocating tensors)
    sim_stream = torch.cuda.Stream(device=worker_device)
    buffer_stream = torch.cuda.Stream(device=buffer_device)
    
    # Enable peer access and memory pool access between GPUs for optimal P2P transfers
    if ENABLE_MEMPOOL_ACCESS:
        print("\n🔧 Enabling P2P and memory pool access between GPUs...")
        try:
            # Check if P2P access is available
            can_access_01 = torch.cuda.can_device_access_peer(0, 1)
            can_access_10 = torch.cuda.can_device_access_peer(1, 0)
            print(f"  P2P capability cuda:0 -> cuda:1: {can_access_01}")
            print(f"  P2P capability cuda:1 -> cuda:0: {can_access_10}")
            
            if can_access_01 and can_access_10:
                # Explicitly enable device peer access (if not already enabled)
                # This is usually automatic, but we make it explicit
                print(f"  ✓ P2P access available between cuda:0 and cuda:1")
                
                # PyTorch doesn't expose cudaMemPoolSetAccess directly
                # But enabling P2P access is sufficient for efficient transfers
                print(f"  ✓ Using standard P2P with CUDA memory allocator")
            else:
                print(f"  ⚠️  P2P not available - will fall back to CPU staging")
        except Exception as e:
            print(f"  ⚠️  Error checking P2P access: {e}")
    
    print(f"\n{'Allocating tensors with PINNED memory...' if USE_PINNED_MEMORY else 'Allocating tensors...'}")
    
    # Note: For GPU tensors, pin_memory allocates pinned host backing for faster transfers
    # This can improve P2P performance in some cases
    use_pinned = USE_PINNED_MEMORY
    
    # Plain tensors on buffer device (cuda:1)
    obs_buffer = torch.empty((buffer_size, batch_size, *obs_shape), dtype=torch.float32, 
                             device=buffer_device)
    actions_buffer = torch.empty((buffer_size, batch_size, 1), dtype=torch.float32, 
                                 device=buffer_device)
    rewards_buffer = torch.empty((buffer_size, batch_size), dtype=torch.float32, 
                                 device=buffer_device)
    dones_buffer = torch.empty((buffer_size, batch_size), dtype=torch.bool, 
                               device=buffer_device)
    
    # CRITICAL: Staging buffer to IMMEDIATELY receive Isaac Sim observations
    # This breaks the dependency on Isaac's internal memory/sync points
    # We copy Isaac's obs here FIRST, then do cross-GPU copy from this buffer
    isaac_obs_staging = torch.empty((batch_size, *obs_shape), dtype=torch.float32,
                                    device=worker_device)
    
    # Circular buffers on worker device (cuda:0)
    # CRITICAL: Need enough slots so we never reuse a buffer that's still being copied
    num_circular_buffers = 50  # Much larger to allow deep pipelining
    circular_obs = [
        torch.empty((batch_size, *obs_shape), dtype=torch.float32, 
                   device=worker_device)
        for _ in range(num_circular_buffers)
    ]
    
    # Optionally optimize memory for better P2P
    if use_pinned:
        # For GPU-to-GPU P2P, "pinned" in the traditional sense (CPU) isn't relevant
        # Instead, we ensure memory is physically allocated and ready for P2P access
        print(f"  🔧 Initializing GPU memory for optimal P2P...")
        
        # Touch all memory to ensure physical allocation (avoid lazy allocation)
        obs_buffer.zero_()
        actions_buffer.zero_()
        rewards_buffer.zero_()
        dones_buffer.zero_()
        isaac_obs_staging.zero_()
        for circ_buf in circular_obs:
            circ_buf.zero_()
        
        # Ensure all allocations are complete
        torch.cuda.synchronize()
        print(f"  ✓ GPU memory pre-allocated and initialized")
    
    # Track when each circular buffer slot is free to reuse
    circular_buffer_events = [None] * num_circular_buffers
    
    # Static data (actions for Isaac Sim) - on worker device
    action_dim = env.action_space.shape[1] if len(env.action_space.shape) > 1 else env.action_space.shape[0]
    static_actions = torch.zeros((batch_size, action_dim), dtype=torch.float32, device=worker_device)
    static_actions_for_buffer = torch.randn((batch_size, 1), dtype=torch.float32, device=worker_device)
    static_rewards = torch.randn(batch_size, dtype=torch.float32, device=worker_device)
    static_dones = torch.zeros(batch_size, dtype=torch.bool, device=worker_device)
    
    # Reset environment before first step
    print("Resetting environment...")
    try:
        env.reset()
        print("✓ Environment reset successful")
    except (TypeError, RuntimeError) as e:
        print(f"✗ Environment reset failed: {e}")
        print(f"⚠️  Skipping test - Isaac Sim initialization issue")
        return None
    
    # Check P2P access between devices
    print("\n🔍 GPU P2P Configuration:")
    print(f"  Worker device:  {worker_device}")
    print(f"  Buffer device:  {buffer_device}")
    can_access = torch.cuda.can_device_access_peer(0, 1)
    print(f"  P2P Access (GPU0→GPU1): {'✓ ENABLED' if can_access else '✗ DISABLED (will use CPU staging!)'}")
    
    # Verify tensor locations
    print(f"\n📍 Tensor Locations:")
    print(f"  circular_obs[0]:  {circular_obs[0].device} (is_pinned={circular_obs[0].is_pinned()})")
    print(f"  obs_buffer[0]:    {obs_buffer[0].device} (is_pinned={obs_buffer[0].is_pinned()})")
    
    # Print transfer size diagnostics
    obs_bytes = obs_buffer[0].element_size() * obs_buffer[0].nelement()
    actions_bytes = actions_buffer[0].element_size() * actions_buffer[0].nelement()
    rewards_bytes = rewards_buffer[0].element_size() * rewards_buffer[0].nelement()
    dones_bytes = dones_buffer[0].element_size() * dones_buffer[0].nelement()
    total_bytes = obs_bytes + actions_bytes + rewards_bytes + dones_bytes
    print(f"\n📊 P2P Transfer Size per Iteration:")
    print(f"  Observations: {obs_bytes / 1024:.1f} KB")
    print(f"  Actions:      {actions_bytes / 1024:.1f} KB")
    print(f"  Rewards:      {rewards_bytes / 1024:.1f} KB")
    print(f"  Dones:        {dones_bytes / 1024:.1f} KB")
    print(f"  TOTAL:        {total_bytes / 1024:.1f} KB ({total_bytes / 1024 / 1024:.2f} MB)\n")
    
    worker_start = time.perf_counter()
    
    for i in range(num_iterations):
        torch.cuda.nvtx.range_push(f"Iter{i}")
        
        circular_idx = i % len(circular_obs)
        buffer_slot = i % 10
        
        # CRITICAL: Wait for this circular buffer slot to be free (if it was used before)
        # This only blocks if we're reusing a slot that's still being copied to GPU1
        if circular_buffer_events[circular_idx] is not None:
            torch.cuda.nvtx.range_push("WaitCircularBufferFree")
            with torch.cuda.stream(sim_stream):
                sim_stream.wait_event(circular_buffer_events[circular_idx])
            torch.cuda.nvtx.range_pop()
        
        # 1. REAL Isaac Sim env step
        # NOTE: Isaac Sim likely calls cudaDeviceSynchronize() at the START of env.step()
        # This limits async overlap potential, but we can still optimize the copy itself
        torch.cuda.nvtx.range_push("RealEnvStep")
        obs_torch, obs_ready_event = simulate_real_env_step(
            env, static_actions, device=worker_device, sim_stream=sim_stream
        )
        
        # First iteration: verify observation is on GPU (not CPU)
        if i == 0:
            print(f"🔍 First Observation Verification:")
            print(f"  obs_torch.device:    {obs_torch.device}")
            print(f"  obs_torch.is_pinned: {obs_torch.is_pinned()}")
            print(f"  obs_torch.is_cuda:   {obs_torch.is_cuda}")
            if obs_torch.is_cuda:
                print(f"  ✓ Observation is on GPU - Direct P2P copy possible")
            else:
                print(f"  ✗ WARNING: Observation is on CPU - Will stage through host memory!")
        
        # ReplaySampler: Break dependency on Isaac's internal memory
        if USE_EAGER_STAGING_COPY:
            # CRITICAL: Immediately copy Isaac's obs into OUR staging buffer
            # This breaks the dependency on Isaac's internal memory
            # Once this copy completes, Isaac's next cudaDeviceSynchronize() won't wait for our cross-GPU ops
            torch.cuda.nvtx.range_push("EagerCopy_BreakIsaacDependency")
            with torch.cuda.stream(sim_stream):
                isaac_obs_staging.copy_(obs_torch, non_blocking=True)
                # Sync this copy to ensure it completes FAST (before next env.step())
                # Small cost but guarantees we're done with Isaac's memory
                sim_stream.synchronize()  # Block sim_stream briefly
            torch.cuda.nvtx.range_pop()
            
            # Now copy from OUR staging buffer to circular buffer (no Isaac dependency)
            torch.cuda.nvtx.range_push("CircularCopy_SameGPU")
            with torch.cuda.stream(sim_stream):
                circular_obs[circular_idx].copy_(isaac_obs_staging, non_blocking=True)
                circular_event = torch.cuda.Event()
                circular_event.record(sim_stream)
                torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()
        else:
            # Original approach: direct copy from Isaac's obs (may block on Isaac's sync)
            torch.cuda.nvtx.range_push("CircularCopy_SameGPU")
            with torch.cuda.stream(sim_stream):
                circular_obs[circular_idx].copy_(obs_torch, non_blocking=True)
                circular_event = torch.cuda.Event()
                circular_event.record(sim_stream)
                torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()
        
        # 2. Write ALL data to plain tensors (cross-GPU)
        # CRITICAL: ALL copies must happen INSIDE buffer_stream context
        # Even though Isaac's sync will wait for this, proper P2P makes it fast
        # See: https://github.com/pytorch/pytorch/issues/15568
        
        torch.cuda.nvtx.range_push(f"BufferWrite_CrossGPU")
        with torch.cuda.stream(buffer_stream):
            # First, wait for source data to be ready (event from sim_stream)
            torch.cuda.nvtx.range_push("WaitForSourceData")
            buffer_stream.wait_event(circular_event)
            torch.cuda.nvtx.range_pop()
            
            # IMPORTANT: Also wait for this circular buffer slot to be free from previous cross-GPU copy
            if circular_buffer_events[circular_idx] is not None:
                torch.cuda.nvtx.range_push("WaitPreviousCrossGPUCopyDone")
                buffer_stream.wait_event(circular_buffer_events[circular_idx])
                torch.cuda.nvtx.range_pop()
            
            # Cross-GPU observation copy using PyTorch (DtoD via P2P)
            torch.cuda.nvtx.range_push("Copy_Obs_CrossGPU")
            obs_buffer[buffer_slot, :].copy_(circular_obs[circular_idx], non_blocking=True)
            torch.cuda.nvtx.range_pop()
            
            # Small data copies (actions, rewards, dones)
            torch.cuda.nvtx.range_push("Copy_Actions_CrossGPU")
            actions_buffer[buffer_slot, :].copy_(static_actions_for_buffer, non_blocking=True)
            torch.cuda.nvtx.range_pop()
            
            torch.cuda.nvtx.range_push("Copy_Rewards_CrossGPU")
            rewards_buffer[buffer_slot, :].copy_(static_rewards, non_blocking=True)
            torch.cuda.nvtx.range_pop()
            
            torch.cuda.nvtx.range_push("Copy_Dones_CrossGPU")
            dones_buffer[buffer_slot, :].copy_(static_dones, non_blocking=True)
            torch.cuda.nvtx.range_pop()
            
            # Record event: circular_obs[circular_idx] is now in use for cross-GPU copy
            # The next time we want to reuse this slot, we'll wait for this event
            torch.cuda.nvtx.range_push("RecordCrossGPUComplete")
            buffer_copy_done = torch.cuda.Event()
            buffer_copy_done.record(buffer_stream)
            circular_buffer_events[circular_idx] = buffer_copy_done
            torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_pop()
        
        # 3. Optional: Explicitly sync buffer_stream to complete cross-GPU copy
        # before next iteration's Isaac Sim sync (reduces uncertainty)
        if SYNC_BUFFER_STREAM_EACH_ITER:
            torch.cuda.nvtx.range_push("SyncBufferStream")
            buffer_stream.synchronize()
            torch.cuda.nvtx.range_pop()
        
        torch.cuda.nvtx.range_pop()
    
    # Wait for both streams to complete
    sim_stream.synchronize()
    buffer_stream.synchronize()
    
    worker_time = (time.perf_counter() - worker_start) * 1000
    print(f"Completed in {worker_time:.2f} ms ({worker_time/num_iterations:.2f} ms/iter)")
    
    return worker_time


def p2p_copy_process_worker(
    copy_queue, stop_event, buffer_device, 
    obs_buffer, actions_buffer, rewards_buffer, dones_buffer, buffer_size):
    """
    Separate process for handling P2P copies from cuda:0 to cuda:1.
    This runs in a completely separate process with its own CUDA context.
    """
    try:
        # Initialize CUDA in this process
        torch.cuda.set_device(buffer_device)
        buffer_stream = torch.cuda.Stream(device=buffer_device)
        
        print(f"  🔄 Copy process started (PID: {os.getpid()}) on {buffer_device}")
        torch.cuda.nvtx.range_push("P2PCopyProcess_Init")
        torch.cuda.nvtx.range_pop()
        
        # Process-local stats
        processed_count = 0
        last_report_time = time.perf_counter()
        
        # Immediate startup test
        print(f"  🔄 Copy process ready, waiting for jobs...")
        first_job_received = False
        
        while not stop_event.is_set():
            try:
                # Get next copy job (with timeout to check stop_event)
                job = copy_queue.get(timeout=0.1)
                
                if not first_job_received:
                    print(f"  ✅ Copy process received first job!")
                    first_job_received = True
                    
                # Detailed tracing for first few frames
                trace_this = processed_count < 3
                
                if trace_this:
                    t0 = time.perf_counter()
                    print(f"    [Frame {processed_count}] Job received from queue")
                    
                if job is None:  # Poison pill
                    break
                    
                slot_idx, obs_src, actions_src, rewards_src, dones_src = job
                buffer_slot = slot_idx % buffer_size
                
                if trace_this:
                    t1 = time.perf_counter()
                    print(f"    [Frame {processed_count}] Unpacked job data ({(t1-t0)*1000:.2f}ms)")
                
                torch.cuda.nvtx.range_push(f"P2PProc_Iter{slot_idx}")
                
                # Data is already ready (main process synchronized before submitting)
                # No event waiting needed - can directly start copying
                if trace_this:
                    t2 = time.perf_counter()
                    print(f"    [Frame {processed_count}] Data ready (pre-synchronized in main process)")
                
                # Cross-GPU copies (cuda:0 → cuda:1)
                if trace_this:
                    print(f"    [Frame {processed_count}] Starting obs copy ({obs_buffer[buffer_slot].numel()*4/1024/1024:.1f} MB)...")
                    
                torch.cuda.nvtx.range_push("P2P_ObsCopy")
                with torch.cuda.stream(buffer_stream):
                    obs_buffer[buffer_slot, :].copy_(obs_src, non_blocking=True)
                torch.cuda.nvtx.range_pop()
                
                if trace_this:
                    t3 = time.perf_counter()
                    print(f"    [Frame {processed_count}] obs copy issued ({(t3-t2)*1000:.2f}ms)")
                
                if trace_this:
                    print(f"    [Frame {processed_count}] Starting metadata copy...")
                    
                torch.cuda.nvtx.range_push("P2P_MetadataCopy")
                with torch.cuda.stream(buffer_stream):
                    actions_buffer[buffer_slot, :].copy_(actions_src, non_blocking=True)
                    rewards_buffer[buffer_slot, :].copy_(rewards_src, non_blocking=True)
                    dones_buffer[buffer_slot, :].copy_(dones_src, non_blocking=True)
                torch.cuda.nvtx.range_pop()
                
                if trace_this:
                    t4 = time.perf_counter()
                    print(f"    [Frame {processed_count}] metadata copy issued ({(t4-t3)*1000:.2f}ms)")
                    print(f"    [Frame {processed_count}] TOTAL TIME: {(t4-t0)*1000:.2f}ms")
                
                torch.cuda.nvtx.range_pop()
                
                # Track progress
                processed_count += 1
                
                # Frequent early reporting, then every 1000
                should_report = False
                if processed_count in [1, 10, 100, 500]:
                    should_report = True
                elif processed_count % 1000 == 0:
                    should_report = True
                    
                if should_report:
                    elapsed = time.perf_counter() - last_report_time
                    if processed_count == 1:
                        print(f"  ✅ Copy process: First frame processed!")
                    else:
                        fps = (processed_count if processed_count < 1000 else 1000.0) / elapsed if elapsed > 0 else 0
                        try:
                            qsize = copy_queue.qsize()
                        except:
                            qsize = "N/A"
                        print(f"  🔄 Copy process: Processed {processed_count} frames | Rate: {fps:.1f} fps | Queue: {qsize}")
                    if processed_count % 1000 == 0:
                        last_report_time = time.perf_counter()
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"  ⚠️  Copy process error: {e}")
                import traceback
                traceback.print_exc()
                break
        
        torch.cuda.nvtx.range_push("P2PCopyProcess_Shutdown")
        # Wait for any remaining operations
        buffer_stream.synchronize()
        torch.cuda.nvtx.range_pop()
        
        print(f"  🔄 Copy process stopped (PID: {os.getpid()})")
        print(f"  🔄 Total frames processed by copy process: {processed_count}")
        
    except Exception as e:
        print(f"  ✗ Copy process fatal error: {e}")
        import traceback
        traceback.print_exc()


class P2PCopyProcess:
    """Dedicated process for handling P2P copies from cuda:0 to cuda:1."""
    
    def __init__(self, buffer_device, obs_buffer, actions_buffer, rewards_buffer, dones_buffer, buffer_size, 
                 queue_size=3, backpressure=True, backpressure_timeout=0.001):
        self.buffer_device = buffer_device
        self.obs_buffer = obs_buffer
        self.actions_buffer = actions_buffer
        self.rewards_buffer = rewards_buffer
        self.dones_buffer = dones_buffer
        self.buffer_size = buffer_size
        self.backpressure = backpressure
        self.backpressure_timeout = backpressure_timeout
        self.queue_size = queue_size  # Store for later access
        
        # Multiprocessing primitives with larger queue
        self.copy_queue = mp.Queue(maxsize=queue_size)
        self.stop_event = mp.Event()
        self.process = None
        
        # Stats
        self.submitted_count = 0
        self.dropped_count = 0
        self.blocked_count = 0
        self.total_block_time = 0.0
        
    def start(self):
        """Start the copy process."""
        # Share tensors across processes
        self.obs_buffer.share_memory_()
        self.actions_buffer.share_memory_()
        self.rewards_buffer.share_memory_()
        self.dones_buffer.share_memory_()
        
        self.process = mp.Process(
            target=p2p_copy_process_worker,
            args=(
                self.copy_queue, self.stop_event, self.buffer_device,
                self.obs_buffer, self.actions_buffer, self.rewards_buffer, 
                self.dones_buffer, self.buffer_size
            ),
            daemon=False
        )
        self.process.start()
        print(f"  ✓ P2P copy process started (PID: {self.process.pid})")
        
    def stop(self):
        """Stop the copy process."""
        self.stop_event.set()
        # Send poison pill
        try:
            self.copy_queue.put(None, timeout=1.0)
        except:
            pass
            
        if self.process:
            self.process.join(timeout=5.0)
            if self.process.is_alive():
                print(f"  ⚠️  Copy process did not stop gracefully, terminating...")
                self.process.terminate()
                self.process.join(timeout=2.0)
        print(f"  ✓ P2P copy process stopped")
    
    def submit_copy(self, slot_idx, obs_src, actions_src, rewards_src, dones_src):
        """Submit a copy job to the process."""
        submit_start = time.perf_counter()
        
        # Share memory for cross-process access
        obs_src.share_memory_()
        actions_src.share_memory_()
        rewards_src.share_memory_()
        dones_src.share_memory_()
        
        try:
            if self.backpressure:
                # Block until queue has space (backpressure)
                # Very short timeout to avoid long blocking in main loop
                self.copy_queue.put(
                    (slot_idx, obs_src, actions_src, rewards_src, dones_src),
                    block=True,  # Will wait for space
                    timeout=self.backpressure_timeout  # Very short: 1ms default
                )
            else:
                # Non-blocking: drop frame if queue is full
                self.copy_queue.put(
                    (slot_idx, obs_src, actions_src, rewards_src, dones_src),
                    block=False  # Raise queue.Full immediately
                )
            
            submit_time = time.perf_counter() - submit_start
            if submit_time > 0.0001:  # More than 0.1ms
                self.blocked_count += 1
                self.total_block_time += submit_time
                
            self.submitted_count += 1
            
            # Periodic queue size monitoring
            if self.submitted_count % 1000 == 0:
                try:
                    qsize = self.copy_queue.qsize()
                except:
                    qsize = "N/A"
                avg_block_time = (self.total_block_time / self.blocked_count * 1000) if self.blocked_count > 0 else 0
                print(f"  📊 Queue: {qsize}/{self.queue_size} | Submitted: {self.submitted_count} | " +
                      f"Dropped: {self.dropped_count} | Blocked: {self.blocked_count} ({avg_block_time:.2f}ms avg)")
                
        except queue.Full:
            self.dropped_count += 1
            if self.dropped_count % 100 == 0:
                print(f"  ⚠️  Copy queue full! Dropped {self.dropped_count} frames (queue size: {self.queue_size})")
                print(f"       P2P transfer cannot keep up with simulation speed")
    
    def get_stats(self):
        """Get submission statistics."""
        avg_block_time = (self.total_block_time / self.blocked_count * 1000) if self.blocked_count > 0 else 0
        try:
            current_qsize = self.copy_queue.qsize()
        except:
            current_qsize = 'N/A'
        return {
            'submitted': self.submitted_count,
            'dropped': self.dropped_count,
            'blocked': self.blocked_count,
            'avg_block_time_ms': avg_block_time,
            'total_block_time_ms': self.total_block_time * 1000,
            'queue_size': current_qsize,
            'queue_capacity': self.queue_size
        }


def test_with_real_isaac_env_multiprocess_copy(num_iterations=50000):
    """Test with REAL Isaac Sim + dedicated P2P copy process (multiprocessing).
    
    Workflow (all on sim_stream):
    1. env.step() -> get obs, rewards, dones from Isaac Sim
    2. sim_stream.synchronize() -> ensure data is ready
    3. submit_copy() -> share_memory_() and submit to mp.Queue
    4. Copy process does P2P (cuda:0 -> cuda:1) to preallocated buffers asynchronously
    
    No cloning needed - synchronization ensures data stability!
    """
    print("\n" + "="*80)
    print(f"TEST 5B: Real Isaac Sim + Multiprocess P2P Copy - {num_iterations} iterations")
    print("="*80)
    
    # Use already-initialized Isaac Sim environment
    global ISAAC_ENV, ISAAC_SIM_APP
    env = ISAAC_ENV
    
    if env is None:
        print("⚠️  Skipping - Isaac Sim not available or incompatible")
        return None
    
    # Get observation shape from environment
    obs_space = env.observation_space
    if hasattr(obs_space, 'spaces'):
        isaac_obs_shape = obs_space["policy"].shape[1:]
    else:
        isaac_obs_shape = obs_space.shape[1:]
    
    # Handle wrapped vs unwrapped environments
    batch_size = getattr(env, 'num_envs', None) or env.unwrapped.num_envs
    obs_shape = isaac_obs_shape
    buffer_size = 10
    buffer_device = torch.device("cuda:1")
    worker_device = "cuda:0"
    
    print(f"Using Isaac Sim obs_shape: {obs_shape}")
    print(f"Dedicated copy process: ENABLED (separate Python process on cuda:1)")
    print(f"Optimized: No cloning - using CUDA events to ensure data ready")
    
    # Create sim stream
    sim_stream = torch.cuda.Stream(device=worker_device)
    
    print("\nAllocating tensors...")
    
    # Get action dimension
    action_dim = env.action_space.shape[1] if len(env.action_space.shape) > 1 else env.action_space.shape[0]
    
    # Buffers on cuda:1 (will be shared with process)
    obs_buffer = torch.empty((buffer_size, batch_size, *obs_shape), dtype=torch.float32, device=buffer_device)
    actions_buffer = torch.empty((buffer_size, batch_size, action_dim), dtype=torch.float32, device=buffer_device)
    rewards_buffer = torch.empty((buffer_size, batch_size), dtype=torch.float32, device=buffer_device)
    dones_buffer = torch.empty((buffer_size, batch_size), dtype=torch.bool, device=buffer_device)
    
    # Actions for env.step() on cuda:0
    actions = torch.zeros((batch_size, action_dim), dtype=torch.float32, device=worker_device)
    
    # Reset environment
    print("Resetting environment...")
    try:
        env.reset()
        print("✓ Environment reset successful")
    except (TypeError, RuntimeError) as e:
        print(f"✗ Environment reset failed: {e}")
        return None
    
    # Configuration for copy process
    # For camera observations (~30MB each), need large queue as P2P takes time
    QUEUE_SIZE = 1000  # Very large queue to buffer many frames
    BACKPRESSURE = True  # Enable backpressure (block if queue full)
    BACKPRESSURE_TIMEOUT = 0.001  # 1ms timeout (short to avoid long blocks)
    
    # Start dedicated P2P copy process
    print("\n🔄 Starting dedicated P2P copy process...")
    copy_process = P2PCopyProcess(
        buffer_device, obs_buffer, actions_buffer, rewards_buffer, dones_buffer, buffer_size,
        queue_size=QUEUE_SIZE,
        backpressure=BACKPRESSURE,
        backpressure_timeout=BACKPRESSURE_TIMEOUT
    )
    copy_process.start()
    
    # Give process time to initialize
    time.sleep(0.5)
    
    # Transfer size diagnostics
    obs_bytes = obs_buffer[0].element_size() * obs_buffer[0].nelement()
    actions_bytes = actions_buffer[0].element_size() * actions_buffer[0].nelement()
    rewards_bytes = rewards_buffer[0].element_size() * rewards_buffer[0].nelement()
    dones_bytes = dones_buffer[0].element_size() * dones_buffer[0].nelement()
    total_bytes = obs_bytes + actions_bytes + rewards_bytes + dones_bytes
    print(f"\n📊 P2P Transfer Size per Iteration:")
    print(f"  Observations: {obs_bytes / 1024:.1f} KB")
    print(f"  Actions:      {actions_bytes / 1024:.1f} KB")
    print(f"  Rewards:      {rewards_bytes / 1024:.1f} KB")
    print(f"  Dones:        {dones_bytes / 1024:.1f} KB")
    print(f"  TOTAL:        {total_bytes / 1024:.1f} KB ({total_bytes / 1024 / 1024:.2f} MB)")
    print(f"\n⚙️  Workflow:")
    print(f"  1. env.step() → Get obs, rewards, dones from Isaac Sim (on sim_stream)")
    print(f"  2. Synchronize sim_stream → Ensure data ready")
    print(f"  3. submit_copy() → share_memory_() + submit to mp.Queue (on sim_stream)")
    print(f"  4. P2P Copy Process → Async transfer cuda:0 → cuda:1 to preallocated buffers")
    print(f"\n⚙️  Configuration:")
    print(f"  Queue size: {QUEUE_SIZE}")
    print(f"  Buffer size: {buffer_size} timesteps on cuda:1")
    print(f"  No cloning - direct tensor sharing after synchronization")
    
    worker_start = time.perf_counter()
    
    try:
        for i in range(num_iterations):
            torch.cuda.nvtx.range_push(f"Iter{i}")
            
            # 1. env.step() and submit - all on same stream
            torch.cuda.nvtx.range_push("env.step()")
            with torch.cuda.stream(sim_stream):
                torch.cuda.set_stream(sim_stream)
                obs, rewards, dones, truncated, infos = env.step(actions)
                
                # Extract policy observations
                if isinstance(obs, dict):
                    obs_data = obs["policy"]
                else:
                    obs_data = obs
                
                # Synchronize to ensure data is ready before submission
                sim_stream.synchronize()
                
                # Submit to copy process (share_memory_ happens inside)
                torch.cuda.nvtx.range_push("submit_to_queue")
                copy_process.submit_copy(i, obs_data, actions, rewards, dones)
                torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_pop()
            
            torch.cuda.nvtx.range_pop()
    
    finally:
        # Stop copy process
        print("\n🔄 Stopping copy process...")
        
        # Print final stats
        stats = copy_process.get_stats()
        frames_queued = stats['submitted'] - stats['dropped']
        print(f"\n📊 Final Copy Process Statistics:")
        print(f"  Frames submitted:    {stats['submitted']}")
        print(f"  Frames dropped:      {stats['dropped']}")
        print(f"  Frames queued:       {frames_queued} (submitted - dropped)")
        print(f"  Times blocked:       {stats['blocked']}")
        print(f"  Avg block time:      {stats['avg_block_time_ms']:.3f}ms")
        print(f"  Total block time:    {stats['total_block_time_ms']:.2f}ms")
        print(f"\n  ℹ️  Note: Copy process will report 'Frames processed' separately")
        
        if stats['dropped'] > 0:
            drop_rate = (stats['dropped'] / stats['submitted']) * 100 if stats['submitted'] > 0 else 0
            print(f"  Drop rate:           {drop_rate:.2f}%")
            print(f"  Queue capacity:      {stats['queue_capacity']}")
            print(f"  Current queue size:  {stats['queue_size']}")
            print(f"\n  💡 Analysis:")
            if drop_rate < 5:
                print(f"     ✅ Low drop rate - acceptable for async operation")
            elif drop_rate < 20:
                print(f"     ⚠️  Moderate drop rate - P2P slightly slower than sim")
            else:
                print(f"     ❌ High drop rate - P2P significantly slower than sim")
            print(f"\n  🔧 Solutions:")
            print(f"     1. Increase QUEUE_SIZE (currently {stats['queue_capacity']}) to 2000+")
            print(f"     2. Reduce observation size (currently {obs_bytes / 1024 / 1024:.1f} MB)")
            print(f"     3. Use faster GPU interconnect (NVLink > PCIe)")
            print(f"     4. Sample less frequently (copy every N frames)")
            print(f"\n  ℹ️  Note: Drops are EXPECTED if sim faster than P2P - this shows true async!")
        
        if stats['blocked'] > 0:
            block_rate = (stats['blocked'] / stats['submitted']) * 100 if stats['submitted'] > 0 else 0
            print(f"  Block rate:          {block_rate:.2f}%")
            if block_rate > 5:
                print(f"\n  ⚠️  Frequent blocking detected!")
                print(f"     P2P process is bottleneck. Simulation waiting for P2P to catch up.")
        
        copy_process.stop()
    
    # Wait for sim stream to complete
    sim_stream.synchronize()
    
    worker_time = (time.perf_counter() - worker_start) * 1000
    
    print(f"\n⏱️  Timing:")
    print(f"  Total time:          {worker_time:.2f} ms")
    print(f"  Time per iteration:  {worker_time/num_iterations:.3f} ms")
    print(f"  Iterations/sec:      {num_iterations / (worker_time/1000):.1f}")
    
    return worker_time


def test_with_real_isaac_env_add_timestep(num_iterations=500, use_p2p_process=False):
    """Test with REAL Isaac Sim environment + add_timestep() API."""
    print("\n" + "="*80)
    if use_p2p_process:
        print(f"TEST 6: Real Isaac Sim + add_timestep() with P2P Process - {num_iterations} iterations")
    else:
        print(f"TEST 6: Real Isaac Sim + add_timestep() (direct copy) - {num_iterations} iterations")
    print("="*80)
    
    # Import dex_scale (after Isaac Lab initialization)
    from dex_scale.replay_buffers import SharedStorageConfig
    
    # Use already-initialized Isaac Sim environment
    global ISAAC_ENV, ISAAC_SIM_APP
    env = ISAAC_ENV
    
    if env is None:
        print("⚠️  Skipping - Isaac Sim not available or incompatible")
        return None
    
    # Get observation shape from environment
    obs_space = env.observation_space
    if hasattr(obs_space, 'spaces'):
        isaac_obs_shape = obs_space["policy"].shape[1:]
    else:
        isaac_obs_shape = obs_space.shape[1:]
    
    # Handle wrapped vs unwrapped environments
    batch_size = getattr(env, 'num_envs', None) or env.unwrapped.num_envs
    obs_shape = isaac_obs_shape  # Use Isaac Sim's actual obs shape
    buffer_size = 10
    buffer_device = "cuda:1"
    worker_device = "cuda:0"
    
    print(f"Using Isaac Sim obs_shape: {obs_shape}")
    print(f"P2P Process: {'ENABLED' if use_p2p_process else 'DISABLED (direct copy)'}")
    
    # Create streams FIRST
    sim_stream = torch.cuda.Stream(device=torch.device(worker_device))
    buffer_stream = torch.cuda.Stream(device=torch.device(buffer_device))
    
    # Get action dimension
    action_dim = env.action_space.shape[1] if len(env.action_space.shape) > 1 else env.action_space.shape[0]
    
    # Create SharedGPUStorage with optional P2P process
    buffer_config = SharedStorageConfig(
        timesteps=buffer_size,
        max_num_slots=batch_size,
        input_shape=obs_shape,
        output_shape=(action_dim,),
        device=buffer_device,
        buffer_name="test_real_isaac_add_timestep",
        extra_tensors=[],
        use_separate_process=use_p2p_process,
        p2p_queue_size=500,
        p2p_backpressure=True,
        p2p_backpressure_timeout=0.001,
    )
    
    with _claimed_writer(buffer_config, worker_device, verbose=True) as (buffer, slot_start, slot_count):
        print(f"Claimed slots: start={slot_start}, count={slot_count}")
    
        # Actions for env.step()
        actions = torch.zeros((slot_count, action_dim), dtype=torch.float32, device=worker_device)
    
        # Reset environment
        print("Resetting environment...")
        try:
            env.reset()
            print("✓ Environment reset successful")
        except (TypeError, RuntimeError) as e:
            print(f"✗ Environment reset failed: {e}")
            print(f"⚠️  Skipping test - Isaac Sim initialization issue")
            return None
    
        worker_start = time.perf_counter()
    
        try:
            for i in range(num_iterations):
                torch.cuda.nvtx.range_push(f"Iter{i}")
            
                timestep = i % buffer_size
            
                # 1. env.step() on sim_stream
                torch.cuda.nvtx.range_push("env.step()")
                with torch.cuda.stream(sim_stream):
                    torch.cuda.set_stream(sim_stream)
                    obs, rewards, dones, truncated, infos = env.step(actions)
                
                    # Extract policy observations
                    if isinstance(obs, dict):
                        obs_data = obs["policy"]
                    else:
                        obs_data = obs
                
                    # CRITICAL: Always synchronize to ensure data is ready
                    # This is needed for both direct copy and P2P process
                    sim_stream.synchronize()
                torch.cuda.nvtx.range_pop()
            
                # 2. Add to buffer using add_timestep() API
                # If use_p2p_process=True, this submits to async P2P process
                # Otherwise, does direct copy
                torch.cuda.nvtx.range_push("add_timestep()")
                buffer.add_timestep(
                    slot_start=slot_start,
                    slot_count=slot_count,
                    timestep=timestep,
                    observations=obs_data,
                    actions=actions,
                    rewards=rewards,
                    dones=dones,
                )
                torch.cuda.nvtx.range_pop()
            
                torch.cuda.nvtx.range_pop()
    
        finally:
            # Print P2P stats if enabled
            if use_p2p_process:
                stats = buffer.get_p2p_stats()
                if stats:
                    print(f"\n📊 P2P Process Statistics:")
                    print(f"  Submitted: {stats['submitted']}")
                    print(f"  Dropped: {stats['dropped']}")
                    if stats['dropped'] > 0:
                        drop_rate = (stats['dropped'] / stats['submitted']) * 100
                        print(f"  Drop rate: {drop_rate:.2f}%")

        # Include completed payload copies, including the P2P queue, in timing.
        sim_stream.synchronize()
        buffer.flush_pending_copies()
        torch.cuda.synchronize(worker_device)
        torch.cuda.synchronize(buffer_device)

        worker_time = (time.perf_counter() - worker_start) * 1000
        print(f"Completed in {worker_time:.2f} ms ({worker_time/num_iterations:.2f} ms/iter)")

        return worker_time


if __name__ == "__main__":
    import sys
    
    # Parse command line args
    use_camera = "--camera" in sys.argv or "--with-camera" in sys.argv
    use_multiprocess = "--multiprocess" in sys.argv or "--mp" in sys.argv
    
    # Check for task name argument
    task_name = None
    for i, arg in enumerate(sys.argv):
        if arg.startswith("--task="):
            task_name = arg.split("=")[1]
        elif arg == "--task" and i + 1 < len(sys.argv):
            task_name = sys.argv[i + 1]
    
    print("\n" + "#"*80)
    print("# Compare Plain Tensor vs SharedGPUStorage Tensor")
    print("#"*80)
    print("\nThis test isolates buffer API overhead with REAL Isaac Sim:")
    print("  - Test 4: env.step() ONLY (baseline - no buffer)")
    print("  - Test 5: env.step() + Plain tensor writes (inline cross-GPU copy)")
    print("  - Test 5B: env.step() + Multiprocess P2P copy (async via torch.multiprocessing)")
    print("  - Test 6: env.step() + add_timestep() API (cross-GPU)")
    print("\nTests 1-3: Synthetic GPU work (COMMENTED OUT)")
    print(f"Tests 4-6: REAL Isaac Sim environment ({'WITH CAMERA' if use_camera else 'NO CAMERA'})")
    print("\nUsage:")
    print("  python benchmarks/test_buffer_vs_plain.py                                      # Cartpole (state-based)")
    print("  python benchmarks/test_buffer_vs_plain.py --camera                             # Cartpole (with camera)")
    print("  python benchmarks/test_buffer_vs_plain.py --task Isaac-Reorient-Cube-Shadow-Camera-Direct  # Specific task")
    print("  python benchmarks/test_buffer_vs_plain.py --multiprocess                       # Use async P2P process")
    print("  python benchmarks/test_buffer_vs_plain.py --task <task_name> --multiprocess    # Custom task + async P2P")
    print("\nExamples:")
    print("  # Cartpole with camera")
    print("  python benchmarks/test_buffer_vs_plain.py --camera --multiprocess")
    print("")
    print("  # Repose Cube Shadow Vision task")
    print("  python benchmarks/test_buffer_vs_plain.py --task Isaac-Reorient-Cube-Shadow-Camera-Direct --multiprocess")
    print("")
    print("\nProfiling:")
    print("  nsys profile -o profile --trace=cuda,nvtx --delay=35 --duration=20 \\")
    print("    python benchmarks/test_buffer_vs_plain.py --task Isaac-Reorient-Cube-Shadow-Camera-Direct --multiprocess")
    
    # Enable peer access
    print("\nChecking peer access...")
    can_access_01 = torch.cuda.can_device_access_peer(0, 1)
    can_access_10 = torch.cuda.can_device_access_peer(1, 0)
    print(f"  cuda:0 -> cuda:1: {can_access_01}")
    print(f"  cuda:1 -> cuda:0: {can_access_10}")
    
    # Initialize Isaac Sim FIRST (before running any tests)
    print("\n" + "="*80)
    if task_name:
        print(f"Initializing Isaac Sim with task: {task_name}...")
    else:
        print(f"Initializing Isaac Sim ({'WITH camera' if use_camera else 'WITHOUT camera'})...")
    print("="*80)
    isaac_env, isaac_sim_app, isaac_obs_shape = initialize_isaac_env(
        num_envs=256, 
        device="cuda:0", 
        use_camera=use_camera,
        task_name=task_name
    )
    
    if isaac_env is not None:
        print(f"✅ Isaac Sim initialized successfully")
        if task_name:
            print(f"   Task: {task_name}")
        print(f"   Observation shape: {isaac_obs_shape}")
        print(f"   Num envs: 256")
    else:
        print(f"⚠️  Isaac Sim initialization failed - Tests 4-5 will be skipped")
    
    # Wait for nsys to start profiling if using --delay
    print("\n[Profiling] Waiting 5s before starting tests (for nsys --delay)...")
    # time.sleep(5)
    print("[Profiling] Starting tests now!\n")
    
    # # Test 1: Plain tensor (baseline)
    # plain_time = test_with_plain_tensor()
    
    # # Test 2: Buffer tensor (direct access)
    # buffer_time = test_with_buffer_tensor()
    
    # # Test 3: add_timestep() method (synthetic GPU work)
    # method_time = test_with_add_timestep()
    
    # Dummy values for commented tests
    # plain_time = 0
    # buffer_time = 0
    # method_time = 0
    
    # Run comparison with 100 iterations each
    NUM_ITER = 1000
    
    print("\n" + "="*80)
    print(f"RUNNING COMPARISON: 5 Tests × {NUM_ITER} Iterations Each")
    print("="*80)
    
    # Test 1: Isaac Sim ONLY (baseline - no buffer operations)
    print("\n🔷 Test 1/5: Isaac Sim stepping only (baseline)")
    isaac_only_time = test_with_real_isaac_env_only(num_iterations=NUM_ITER)
    
    # Test 2: Isaac Sim + Plain Tensor (inline P2P copy)
    print("\n🔷 Test 2/5: Isaac Sim + Plain Tensor (inline P2P)")
    isaac_plain_time = test_with_real_isaac_env_plain_tensor(num_iterations=NUM_ITER)
    
    # Test 3: Isaac Sim + Multiprocess P2P Copy (manual implementation)
    print("\n🔷 Test 3/5: Isaac Sim + Multiprocess P2P Copy (manual)")
    isaac_multiprocess_time = test_with_real_isaac_env_multiprocess_copy(num_iterations=NUM_ITER)
    
    # Test 4: Isaac Sim + SharedGPUStorage (direct copy)
    print("\n🔷 Test 4/5: Isaac Sim + SharedGPUStorage (direct copy)")
    isaac_buffer_direct_time = test_with_real_isaac_env_add_timestep(num_iterations=NUM_ITER, use_p2p_process=False)
    
    # Test 5: Isaac Sim + SharedGPUStorage with P2P Process
    print("\n🔷 Test 5/5: Isaac Sim + SharedGPUStorage with P2P Process")
    isaac_buffer_p2p_time = test_with_real_isaac_env_add_timestep(num_iterations=NUM_ITER, use_p2p_process=True)
    
    # Comparison Summary
    print("\n" + "="*80)
    if task_name:
        env_type = task_name
    else:
        env_type = "Cartpole RGB Camera" if use_camera else "Cartpole State"
    print(f"📊 COMPARISON SUMMARY - {env_type} ({NUM_ITER} iterations)")
    print("="*80)
    
    if all([isaac_only_time, isaac_plain_time, isaac_multiprocess_time, isaac_buffer_direct_time, isaac_buffer_p2p_time]):
        print(f"\n{'Test':<45} {'Total (ms)':<12} {'Per Iter (ms)':<15} {'FPS':<10} {'vs Baseline':<12}")
        print("-" * 95)
        
        # Baseline
        baseline_fps = NUM_ITER / (isaac_only_time / 1000) if isaac_only_time > 0 else 0
        print(f"{'1. Isaac Sim ONLY (baseline)':<45} {isaac_only_time:>10.2f}  {isaac_only_time/NUM_ITER:>13.3f}  {baseline_fps:>8.1f}  {'---':<12}")
        
        # Plain tensor
        plain_fps = NUM_ITER / (isaac_plain_time / 1000) if isaac_plain_time > 0 else 0
        plain_overhead = (isaac_plain_time / isaac_only_time - 1) * 100 if isaac_only_time > 0 else 0
        plain_overhead_str = f"+{plain_overhead:.1f}%" if plain_overhead >= 0 else f"{plain_overhead:.1f}%"
        print(f"{'2. + Plain Tensor (inline P2P)':<45} {isaac_plain_time:>10.2f}  {isaac_plain_time/NUM_ITER:>13.3f}  {plain_fps:>8.1f}  {plain_overhead_str:<12}")
        
        # Multiprocess manual
        mp_fps = NUM_ITER / (isaac_multiprocess_time / 1000) if isaac_multiprocess_time > 0 else 0
        mp_overhead = (isaac_multiprocess_time / isaac_only_time - 1) * 100 if isaac_only_time > 0 else 0
        mp_overhead_str = f"+{mp_overhead:.1f}%" if mp_overhead >= 0 else f"{mp_overhead:.1f}%"
        print(f"{'3. + Multiprocess P2P (manual)':<45} {isaac_multiprocess_time:>10.2f}  {isaac_multiprocess_time/NUM_ITER:>13.3f}  {mp_fps:>8.1f}  {mp_overhead_str:<12}")
        
        # SharedGPUStorage direct
        buffer_direct_fps = NUM_ITER / (isaac_buffer_direct_time / 1000) if isaac_buffer_direct_time > 0 else 0
        buffer_direct_overhead = (isaac_buffer_direct_time / isaac_only_time - 1) * 100 if isaac_only_time > 0 else 0
        buffer_direct_overhead_str = f"+{buffer_direct_overhead:.1f}%" if buffer_direct_overhead >= 0 else f"{buffer_direct_overhead:.1f}%"
        print(f"{'4. + SharedGPUStorage (direct copy)':<45} {isaac_buffer_direct_time:>10.2f}  {isaac_buffer_direct_time/NUM_ITER:>13.3f}  {buffer_direct_fps:>8.1f}  {buffer_direct_overhead_str:<12}")
        
        # SharedGPUStorage with P2P
        buffer_p2p_fps = NUM_ITER / (isaac_buffer_p2p_time / 1000) if isaac_buffer_p2p_time > 0 else 0
        buffer_p2p_overhead = (isaac_buffer_p2p_time / isaac_only_time - 1) * 100 if isaac_only_time > 0 else 0
        buffer_p2p_overhead_str = f"+{buffer_p2p_overhead:.1f}%" if buffer_p2p_overhead >= 0 else f"{buffer_p2p_overhead:.1f}%"
        print(f"{'5. + SharedGPUStorage with P2P Process':<45} {isaac_buffer_p2p_time:>10.2f}  {isaac_buffer_p2p_time/NUM_ITER:>13.3f}  {buffer_p2p_fps:>8.1f}  {buffer_p2p_overhead_str:<12}")
        
        print("\n💡 Analysis:")
        
        # Find best performing approach
        times = {
            'Plain Tensor': (isaac_plain_time, plain_overhead),
            'Manual Multiprocess': (isaac_multiprocess_time, mp_overhead),
            'SharedGPUStorage Direct': (isaac_buffer_direct_time, buffer_direct_overhead),
            'SharedGPUStorage P2P': (isaac_buffer_p2p_time, buffer_p2p_overhead),
        }
        best_approach = min(times, key=lambda k: times[k][0])
        best_time, best_overhead = times[best_approach]
        
        print(f"\n  🏆 Best Performer: {best_approach}")
        print(f"     Time: {best_time:.2f} ms ({best_time/NUM_ITER:.3f} ms/iter)")
        print(f"     Overhead: {best_overhead:.1f}%")
        
        # SharedGPUStorage P2P vs Direct comparison
        print(f"\n  🔧 SharedGPUStorage Analysis:")
        if isaac_buffer_p2p_time < isaac_buffer_direct_time:
            improvement = (1 - isaac_buffer_p2p_time / isaac_buffer_direct_time) * 100
            print(f"    ✅ P2P Process is {improvement:.1f}% FASTER than direct copy!")
            print(f"       → Async P2P integration working well")
        elif isaac_buffer_p2p_time == isaac_buffer_direct_time:
            print(f"    ➖ P2P Process has SAME performance as direct copy")
        else:
            slowdown = (isaac_buffer_p2p_time / isaac_buffer_direct_time - 1) * 100
            print(f"    ⚠️  P2P Process is {slowdown:.1f}% slower than direct copy")
            print(f"       → Check queue size or dropped frames")
        
        # Overall overhead assessment
        print(f"\n  📊 Overall Assessment:")
        if best_overhead < 5:
            print(f"     ✅ EXCELLENT! Overhead is only {best_overhead:.1f}%")
            print(f"        → Minimal impact on simulation throughput")
        elif best_overhead < 10:
            print(f"     ✅ GOOD! Overhead is {best_overhead:.1f}%")
            print(f"        → Acceptable for most use cases")
        elif best_overhead < 20:
            print(f"     ⚠️  MODERATE overhead: {best_overhead:.1f}%")
            print(f"        → Consider optimization if throughput critical")
        else:
            print(f"     ❌ HIGH overhead: {best_overhead:.1f}%")
            print(f"        → Significant bottleneck, needs optimization")
        
        # Recommendations
        print(f"\n  💡 Recommendations:")
        if best_approach.startswith('SharedGPUStorage'):
            print(f"     ✅ Use {best_approach} in production!")
            if 'P2P' in best_approach:
                print(f"        → Enable use_separate_process=True in SharedStorageConfig")
            else:
                print(f"        → Use use_separate_process=False (direct copy sufficient)")
        else:
            print(f"     ⚠️  Best: {best_approach}, but consider SharedGPUStorage for:")
            print(f"        → Cleaner API and slot management")
            print(f"        → Built-in metadata and coordination")
            print(f"        → Production-ready error handling")
    else:
        print("\n⚠️  One or more tests failed - cannot generate comparison")
    
    print("\n✅ All tests completed!")
    print("\nFor detailed profiling, run with:")
    print(f"  nsys profile -o profile_comparison --trace=cuda,nvtx --delay=35 --duration=20 \\")
    print(f"    python benchmarks/test_buffer_vs_plain.py {'--camera ' if use_camera else ''}{'--multiprocess' if use_multiprocess else ''}")
    
    # Cleanup Isaac Sim at the very end
    # Note: Commented out to allow inspection of results
    # if ISAAC_SIM_APP is not None:
    #     print("\n[Isaac Sim] Closing...")
    #     ISAAC_SIM_APP.close()
    #     print("[Isaac Sim] ✓ Closed")

