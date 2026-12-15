"""
Example: Using the Single Task Orchestrator for Distributed Training

This script demonstrates how to use the SingleTaskOrchestrator class
programmatically for distributed RL training.

Prerequisites:
    1. Start dex servers:
       /workspace/isaaclab/_isaac_sim/python.sh -m dex_scale.runners.sim_worker --enable_http
    
    2. Run this script:
       python example_master.py

The orchestrator will:
- Start a learner worker on GPU 1
- Discover available dex servers
- Submit rollout assignments to dex servers
- Monitor health and provide status updates
- Handle graceful shutdown on Ctrl+C
"""

import signal
import sys
from dex_scale import SingleTaskOrchestrator


def main():
    """Example of using the single task orchestrator programmatically."""
    
    print("="*80)
    print("Single Task Orchestrator Example")
    print("="*80)
    print()
    print("This example demonstrates distributed RL training using:")
    print("  - 1 learner worker (trains policy)")
    print("  - 2 rollout assignments (collect experiences)")
    print("  - Automatic health monitoring")
    print()
    print("Press Ctrl+C to gracefully shutdown")
    print("="*80)
    print()
    
    # Create the single task orchestrator
    orchestrator = SingleTaskOrchestrator(
        task="Isaac-Ant-Direct",           # Task to train
        total_envs=8192,                # Total environments across all rollouts
        learner_gpus=["cuda:1"],        # GPU(s) for learner (list for intra-node DDP)
        rollout_gpus=["cuda:0", "cuda:1"], # GPU(s) for rollouts
                                        # Single GPU: "cuda:0"
                                        # Multiple GPUs: ["cuda:0", "cuda:2"]
        seed=42,                        # Random seed for learner
        # Training budget is set in dex-rl config or task_args.
        envs_per_rollout=4096,          # Envs per rollout request (2 workers)
        max_restarts=3,                 # Max restart attempts per worker
        health_check_interval=10.0,     # Health check every 10 seconds
        random_rollout_seeds=True,      # Use random seeds for rollout assignments (default)
        logdir="logs/experiments",          # Directory for training logs
    )
    
    # Setup signal handler for graceful shutdown
    def signal_handler(signum, frame):
        print("\n[Example] Shutting down...")
        orchestrator.shutdown()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # Start all workers
        print("[Example] Starting distributed training system...")
        orchestrator.start()
        
        # Get shared resource information
        buffer_name, policy_name = orchestrator.get_shared_objects()
        print(f"\n[Example] Shared Resources Available:")
        print(f"  Buffer name: {buffer_name}")
        print(f"  Policy name: {policy_name}")
        print(f"\n  Other processes can attach to these shared resources")
        print(f"  using the SharedGPUStorage and SharedPolicy classes.")
        print()
        
        # Run the orchestrator (blocks until shutdown)
        print("[Example] Training started! Monitoring workers...")
        print("[Example] Status updates will appear every 60 seconds.")
        print()
        orchestrator.run()
        
    except KeyboardInterrupt:
        print("\n[Example] Interrupted by user")
    except Exception as e:
        print(f"\n[Example] Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        orchestrator.shutdown()


if __name__ == "__main__":
    main()

