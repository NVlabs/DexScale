#!/usr/bin/env python3
"""
Command-line tool for discovering and querying dex workers.

This script allows you to:
- Discover all dex workers running on the local node
- Query a specific worker's status
- Find idle workers available for job submission

Usage:
    # Discover all workers from filesystem registry
    python discover_sim_workers.py
    
    # Discover workers from specific DexScaleServers
    python discover_sim_workers.py --server-ports 9000 9001
    
    # Query specific worker
    python discover_sim_workers.py --port 8080
    
    # Find an idle worker
    python discover_sim_workers.py --find-idle
    
    # Include stale workers
    python discover_sim_workers.py --include-stale
"""

import argparse
import json
from dex_scale.server import DexScaleServer


def main():
    """Command-line interface for discovering dex workers."""
    parser = argparse.ArgumentParser(
        description="Discover and query dex workers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Discover all workers from filesystem registry
  %(prog)s
  
  # Discover workers from specific DexScaleServers
  %(prog)s --server_ports 9000 9001
  
  # Query specific worker
  %(prog)s --port 45673
  
  # Find an idle worker
  %(prog)s --find_idle
        """
    )
    parser.add_argument('--server_ports', type=int, nargs='+', 
                       help='DexScaleServer HTTP API ports to query (e.g., 9000 9001)')
    parser.add_argument('--hosts', type=str, nargs='+', default=['localhost'],
                       help='Hostnames for DexScaleServer instances (e.g., 192.168.1.10 192.168.1.11). Default: localhost')
    parser.add_argument('--include_stale', action='store_true', 
                       help='Include workers with stale heartbeats (filesystem mode only)')
    parser.add_argument('--port', type=int, help='Query specific worker by port')
    parser.add_argument('--find_idle', action='store_true', help='Find an idle worker')
    
    args = parser.parse_args()
    
    if args.port:
        # Query specific worker
        print(f"Querying dex worker on port {args.port}...")
        
        if DexScaleServer.health_check(args.port):
            print("✓ Worker is healthy")
            
            status = DexScaleServer.get_status(args.port)
            if status:
                print(f"\nStatus:")
                print(json.dumps(status, indent=2))
            
            info = DexScaleServer.get_info(args.port)
            if info:
                print(f"\nDetailed Info:")
                print(json.dumps(info, indent=2))
        else:
            print("✗ Worker is not responding")
    
    elif args.find_idle:
        # Find idle worker
        worker = DexScaleServer.find_idle_worker()
        if worker:
            print("Found idle worker:")
            DexScaleServer.print_sim_workers([worker])
        else:
            print("No idle workers found")
    
    else:
        # Discover workers
        if args.server_ports:
            host_str = ", ".join(args.hosts)
            print(f"Discovering workers from DexScaleServers at {host_str}:{args.server_ports}")
            workers = DexScaleServer.discover_sim_workers(
                server_ports=args.server_ports,
                hosts=args.hosts
            )
        else:
            print("Discovering workers from filesystem registry...")
            workers = DexScaleServer.discover_sim_workers(include_stale=args.include_stale)
        
        DexScaleServer.print_sim_workers(workers)


if __name__ == '__main__':
    main()

