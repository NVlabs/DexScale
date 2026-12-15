#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Example: Using DexScaleServer to manage worker pools across GPUs.

This example shows how to use DexScaleServer's integrated worker pool management
to spawn, monitor, and control DexScaleSimWorker instances across multiple GPUs.
"""

import sys
import time
import signal
from pathlib import Path

from dex_scale.server import DexScaleServer


def main():
    """Example of managing worker pools with DexScaleServer."""
    
    print("="*60)
    print("DexScaleServer Worker Pool Management Example")
    print("="*60)
    print()
    
    # Create DexScaleServer instance
    print("[Example] Creating DexScaleServer...")
    dex_server = DexScaleServer(
        enable_http=True,  # Workers will have HTTP API
        monitor_interval=5.0  # Check health every 5 seconds
    )
    
    # Configure worker pools for GPUs
    print("[Example] Configuring GPU pools...")
    dex_server.configure_gpu_pool(gpu_id=0, worker_count=2, auto_respawn=True)
    dex_server.configure_gpu_pool(gpu_id=1, worker_count=1, auto_respawn=True)
    
    # Start the worker pool
    print("[Example] Starting worker pool...")
    dex_server.start_worker_pool()
    
    # Setup graceful shutdown
    def signal_handler(signum, frame):
        print("\n[Example] Shutting down...")
        dex_server.stop_worker_pool()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    print()
    print("[Example] Worker pool is running!")
    print("[Example] Press Ctrl+C to stop")
    print()
    
    # Monitor and print status
    try:
        while True:
            time.sleep(10)
            dex_server.print_worker_pool_status()
            
            # Example: Discover workers using existing methods
            print("\n[Example] Discovering workers...")
            workers = DexScaleServer.discover_sim_workers()
            if workers:
                print(f"[Example] Found {len(workers)} workers via discovery")
                for w in workers:
                    print(f"  - Worker PID {w['pid']} on port {w['port']}")
            else:
                print("[Example] No workers discovered yet (they may still be starting)")
            print()
    
    except KeyboardInterrupt:
        print("\n[Example] Shutting down...")
        dex_server.stop_worker_pool()


if __name__ == "__main__":
    main()

