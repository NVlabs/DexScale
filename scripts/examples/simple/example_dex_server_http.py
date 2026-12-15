#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Example: Using DexScaleServer with HTTP API for remote management.

This example shows how to enable HTTP API on DexScaleServer to:
- Run standalone scripts remotely
- Manage worker pools
- Query status

The HTTP API allows you to control DexScaleServer from anywhere on the network.
"""

import sys
import time
import signal
from pathlib import Path

from dex_scale.server import DexScaleServer


def main():
    """Example of DexScaleServer with HTTP API."""
    
    print("="*60)
    print("DexScaleServer HTTP API Example")
    print("="*60)
    print()
    
    # Create DexScaleServer instance with HTTP API enabled
    print("[Example] Creating DexScaleServer with HTTP API...")
    dex_server = DexScaleServer(
        enable_http=True,  # Enable DexScaleServer HTTP API
        http_port=9000,
        enable_worker_http=True  # Also enable HTTP on spawned workers
    )
    
    # Configure worker pools
    print("[Example] Configuring worker pools...")
    dex_server.configure_gpu_pool(gpu_id=0, worker_count=2)
    dex_server.configure_gpu_pool(gpu_id=1, worker_count=1)
    
    print()
    print("="*60)
    print("HTTP API is now available!")
    print("="*60)
    print()
    print("You can now use curl or any HTTP client to control DexScaleServer:")
    print()
    print("# Run a standalone script:")
    print('curl -X POST http://localhost:9000/run \\')
    print('  -H "Content-Type: application/json" \\')
    print('  -d \'{"script_path": "/path/to/script.py", "args": ["--arg1", "value"]}\'')
    print()
    print("# List running scripts:")
    print("curl http://localhost:9000/scripts")
    print()
    print("# Get script status:")
    print("curl http://localhost:9000/scripts/my_script")
    print()
    print("# Stop a script:")
    print("curl -X DELETE http://localhost:9000/scripts/my_script")
    print()
    print("# Start worker pool:")
    print("curl -X POST http://localhost:9000/pool/start")
    print()
    print("# Get pool status:")
    print("curl http://localhost:9000/pool/status")
    print()
    print("# Configure GPU pool:")
    print('curl -X POST http://localhost:9000/pool/configure \\')
    print('  -H "Content-Type: application/json" \\')
    print('  -d \'{"gpu_id": 0, "worker_count": 3, "auto_respawn": true}\'')
    print()
    print("# Discover workers:")
    print("curl http://localhost:9000/workers/discover")
    print()
    print("="*60)
    print()
    
    # Setup graceful shutdown
    def signal_handler(signum, frame):
        print("\n[Example] Shutting down...")
        dex_server.stop_worker_pool()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Optional: Start worker pool now
    start_pool = input("Start worker pool now? (y/n): ").strip().lower()
    if start_pool == 'y':
        dex_server.start_worker_pool()
        print("[Example] Worker pool started!")
    
    print("\n[Example] Server running. Press Ctrl+C to stop.")
    
    # Keep running
    try:
        while True:
            time.sleep(10)
            # Optionally print status
            if dex_server.running:
                dex_server.print_worker_pool_status()
    except KeyboardInterrupt:
        print("\n[Example] Shutting down...")
        dex_server.stop_worker_pool()


if __name__ == "__main__":
    main()

