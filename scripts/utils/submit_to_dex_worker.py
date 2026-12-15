#!/usr/bin/env python3
"""
Command-line tool for submitting scripts to dex workers.

This script allows you to submit Python scripts to dex workers for execution,
optionally with CLI arguments.

Usage:
    # Submit to specific worker
    python submit_to_dex_worker.py --port 8080 --script /path/to/script.py --args "--arg1 value1 --arg2 value2"
    
    # Submit to any idle worker
    python submit_to_dex_worker.py --script /path/to/script.py --args "--worker_id 0 --num_envs 4096"
    
    # Submit script content directly
    python submit_to_dex_worker.py --port 8080 --content "print('Hello')" --name test.py
"""

import argparse
import sys
from pathlib import Path
from dex_scale.server import DexScaleServer


def main():
    """Command-line interface for submitting scripts to dex workers."""
    parser = argparse.ArgumentParser(
        description="Submit scripts to dex workers for execution",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Submit to specific worker with arguments
  %(prog)s --port 8080 --script src/dex_scale/runners/rollout.py --args "--worker_id 0 --num_envs 4096"
  
  # Submit to any idle worker
  %(prog)s --script src/dex_scale/runners/rollout.py --args "--worker_id 1"
  
  # Submit script content
  %(prog)s --port 8080 --content "print('test')" --name test.py
        """
    )
    
    # Worker selection
    parser.add_argument('--port', type=int, help='Port of specific dex worker (uses first match)')
    parser.add_argument('--find_idle', action='store_true', help='Find and use an idle worker (default behavior if --port not specified)')
    
    # Script input
    script_group = parser.add_mutually_exclusive_group(required=True)
    script_group.add_argument('--script', type=str, help='Path to script file')
    script_group.add_argument('--content', type=str, help='Script content as string')
    
    # Script options
    parser.add_argument('--name', type=str, help='Script name (required with --content)')
    parser.add_argument('--args', type=str, help='CLI arguments to pass to script (space-separated string)')
    parser.add_argument('--no_modify', action='store_true', help='Do not inject arguments into script')
    
    args = parser.parse_args()
    
    # Validate
    if args.content and not args.name:
        parser.error('--name is required when using --content')
    
    # Parse arguments
    script_args = None
    if args.args:
        # Split arguments string into list
        import shlex
        script_args = shlex.split(args.args)
    
    # Find worker
    worker = None
    
    if args.port:
        # Find worker by port
        print(f"Finding dex worker on port {args.port}...")
        workers = DexScaleServer.discover_sim_workers()
        for w in workers:
            if w.get('port') == args.port:
                worker = w
                break
        
        if not worker:
            print(f"✗ No dex worker found on port {args.port}")
            sys.exit(1)
    else:
        # Find idle worker
        print("Finding idle dex worker...")
        worker = DexScaleServer.find_idle_worker()
        
        if not worker:
            print("✗ No idle workers available")
            sys.exit(1)
    
    # Submit script
    print(f"Submitting script to worker on port {worker['port']}...")
    
    # Convert script_path to absolute path if provided (worker expects absolute paths)
    script_path_abs = None
    if args.script:
        script_path_abs = str(Path(args.script).resolve())
        if args.script != script_path_abs:
            print(f"  Resolved path: {script_path_abs}")
    
    result = DexScaleServer.submit_script(
        server=worker,
        script_path=script_path_abs,
        script_content=args.content,
        script_name=args.name,
        args=script_args,
        modify_script=not args.no_modify
    )
    
    if result and result.get('status') == 'success':
        print(f"✓ {result['message']}")
        print(f"  Worker PID: {worker['pid']}")
        print(f"  Worker Port: {worker['port']}")
        print(f"  Script path: {result['script_path']}")
        if result.get('args_injected'):
            print(f"  Arguments injected: {script_args}")
    else:
        print(f"✗ Failed to submit script")
        if result:
            print(f"  Error: {result.get('message', 'Unknown error')}")
        sys.exit(1)


if __name__ == '__main__':
    main()

