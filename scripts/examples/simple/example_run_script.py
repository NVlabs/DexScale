#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
Example: Using DexScaleServer.run_script() to launch standalone processes.

This example demonstrates how to run Python and shell scripts as
standalone processes using DexScaleServer, separate from the worker pool.
"""

import sys
import time
import signal
from pathlib import Path

from dex_scale.server import DexScaleServer


def main():
    """Example of running standalone scripts with DexScaleServer."""
    
    print("="*60)
    print("DexScaleServer Run Script Example")
    print("="*60)
    print()
    
    # Create DexScaleServer instance (no worker pool needed)
    print("[Example] Creating DexScaleServer...")
    dex_server = DexScaleServer()
    
    # Example 1: Run a simple script
    print("\n[Example 1] Running a simple script...")
    script_path = Path(__file__).parent / "distributed_workflow" / "example_script.py"
    
    process_name = dex_server.run_script(
        script_path=str(script_path),
        name="test_script",
        show_output=True
    )
    
    if process_name:
        print(f"[Example] Script launched: {process_name}")
        
        # Check status
        time.sleep(2)
        status = dex_server.get_script_status(process_name)
        if status:
            print(f"[Example] Status: {status}")
    
    # Example 2: Run a shell script
    print("\n[Example 2] Running a shell script...")
    shell_script = Path(__file__).parent / "example_shell_script.sh"
    
    if shell_script.exists():
        shell_name = dex_server.run_script(
            script_path=str(shell_script),
            args=["--name", "DexScaleServer", "--verbose"],
            name="test_shell",
            shell=True,
            show_output=True
        )
        
        if shell_name:
            print(f"[Example] Shell script launched: {shell_name}")
            time.sleep(3)  # Wait for shell script to complete
    else:
        print("[Example] Shell script not found, skipping")
    
    # Example 3: Run Python script with arguments
    print("\n[Example 3] Running Python script with arguments...")
    
    # You could run the single task orchestrator like this:
    # orchestrator_path = Path(__file__).parent / "distributed_workflow" / "example_master.py"
    # 
    # process_name = dex_server.run_script(
    #     script_path=str(orchestrator_path),
    #     args=["--task", "Isaac-Ant", "--num_envs", "4096"],
    #     name="orchestrator",
    #     show_output=True
    # )
    
    # Example 4: List all running scripts
    print("\n[Example 4] Listing all running scripts...")
    scripts = dex_server.list_scripts()
    if scripts:
        print(f"[Example] Running scripts: {len(scripts)}")
        for script in scripts:
            print(f"  - {script['name']}: PID {script['pid']}, Running: {script['running']}")
    else:
        print("[Example] No scripts running")
    
    # Example 5: Stop a script
    if process_name:
        print("\n[Example 5] Stopping script...")
        time.sleep(1)
        dex_server.stop_script(process_name)
    
    print("\n[Example] Done!")


if __name__ == "__main__":
    main()

