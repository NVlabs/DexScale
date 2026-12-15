"""
Worker management for distributed training orchestration.

This module handles discovery, health monitoring, and filtering of dex workers.
For GPU-related operations, see dex_scale.utils.gpu_utils.
"""

from itertools import zip_longest
from typing import List, Dict, Set, Optional

from dex_scale.server import DexScaleServer


class WorkerDiscovery:
    """Manages dex worker discovery and health monitoring."""

    def __init__(self, rollout_gpus: List[str], num_rollout_workers: int, enable_http: bool = False, dex_server_port: int = 9000):
        """
        Initialize worker discovery.

        Args:
            rollout_gpus: List of GPU device strings (e.g., ['cuda:0', 'cuda:1'])
            num_rollout_workers: Number of rollout workers needed
            enable_http: Enable HTTP-based worker discovery (default: False, uses filesystem registry)
            dex_server_port: DexScaleServer port for worker discovery (default: 9000)
        """
        self.rollout_gpus = rollout_gpus
        self.num_rollout_workers = num_rollout_workers
        self.enable_http = enable_http
        self.dex_server_port = dex_server_port

    def discover_workers(self, server_ports: List[int] = None, for_restart: bool = False) -> List[Dict]:
        """
        Discover dex workers running on the requested GPU pools.

        Filters workers by GPU pool ID to match rollout_gpus specification.
        Returns idle workers interleaved in requested GPU order, preserving
        discovery order within each pool.

        Args:
            server_ports: Ports to check for DexScaleServer HTTP API (default: uses self.dex_server_port)
            for_restart: If True, discovering for restart (only need 1 worker), not initial setup

        Returns:
            List of worker info dictionaries for idle workers in requested GPUs
        """
        print("[WorkerDiscovery] Discovering dex workers...")
        print(f"[WorkerDiscovery] Looking for workers in GPU pools: {', '.join(self.rollout_gpus)}")

        try:
            # Use configured dex_server_port if server_ports not provided
            if server_ports is None:
                server_ports = [self.dex_server_port]
                print(f"[WorkerDiscovery] Using configured DexScaleServer port: {self.dex_server_port}")

            # Discover workers based on enable_http flag
            if self.enable_http:
                # Use DexScaleServer HTTP API (requires workers started with --enable_http)
                all_workers = self._discover_via_http(server_ports)
            else:
                # Use filesystem registry (direct file-based discovery)
                print("[WorkerDiscovery] Using filesystem registry (HTTP disabled)")
                all_workers = DexScaleServer.discover_sim_workers(include_stale=False)

            # Extract GPU IDs from rollout_gpus (e.g., "cuda:0" -> "0")
            requested_gpu_pools = self._extract_gpu_ids(self.rollout_gpus)

            # Filter workers by GPU pool; recorder-role slots never collect.
            matching_workers = [
                w for w in all_workers
                if w.get('gpu_pool') in requested_gpu_pools and w.get('role', 'collector') == 'collector'
            ]

            # Further filter for idle workers
            idle_matching = [w for w in matching_workers if w.get('status') == 'idle']

            # Task assignment cycles through this order. Discovery order must
            # not swap tasks across GPUs or exhaust one pool before another.
            workers_by_gpu = {gpu.split(':')[1]: [] for gpu in self.rollout_gpus if ':' in gpu}
            for worker in idle_matching:
                workers_by_gpu[worker['gpu_pool']].append(worker)
            idle_matching = []
            for group in zip_longest(*workers_by_gpu.values()):
                idle_matching.extend(worker for worker in group if worker is not None)

            self._print_discovery_summary(all_workers, matching_workers, idle_matching, requested_gpu_pools, for_restart)

            return idle_matching

        except Exception as e:
            print(f"[WorkerDiscovery] ✗ Failed to discover dex workers: {e}")
            import traceback
            traceback.print_exc()
            return []

    def discover_recorder(self, server_ports: List[int] = None) -> Optional[Dict]:
        """The node's idle recorder-role worker (``serve --recorder``), or None."""
        if server_ports is None:
            server_ports = [self.dex_server_port]
        if self.enable_http:
            all_workers = self._discover_via_http(server_ports)
        else:
            all_workers = DexScaleServer.discover_sim_workers(include_stale=False)
        return next((w for w in all_workers
                     if w.get('role') == 'recorder' and w.get('status') == 'idle'), None)

    def _discover_via_http(self, server_ports: List[int]) -> List[Dict]:
        """
        Discover workers via DexScaleServer HTTP API.

        Args:
            server_ports: Ports to try for DexScaleServer API

        Returns:
            List of all discovered workers
        """
        try:
            print(f"[WorkerDiscovery] Attempting discovery via DexScaleServer HTTP API (ports: {server_ports})...")
            all_workers = DexScaleServer.discover_sim_workers(server_ports=server_ports, hosts="localhost")
            if all_workers:
                print(f"[WorkerDiscovery] Found {len(all_workers)} workers via DexScaleServer HTTP API")
                return all_workers
            else:
                raise Exception("No workers found via HTTP API")
        except Exception as e:
            print(f"[WorkerDiscovery] HTTP API discovery failed ({e}), falling back to filesystem registry...")
            return DexScaleServer.discover_sim_workers(include_stale=False)

    @staticmethod
    def _extract_gpu_ids(gpu_strings: List[str]) -> Set[str]:
        """
        Extract GPU IDs from device strings.

        Args:
            gpu_strings: List of GPU strings like ['cuda:0', 'cuda:1']

        Returns:
            Set of GPU IDs like {'0', '1'}
        """
        gpu_ids = set()
        for gpu_str in gpu_strings:
            if ':' in gpu_str:
                gpu_id = gpu_str.split(':')[1]
                gpu_ids.add(gpu_id)
        return gpu_ids

    def _print_discovery_summary(
        self,
        all_workers: List[Dict],
        matching_workers: List[Dict],
        idle_matching: List[Dict],
        requested_gpu_pools: Set[str],
        for_restart: bool = False
    ) -> None:
        """Print summary of worker discovery."""
        print(f"[WorkerDiscovery] Found {len(all_workers)} total workers")
        print(f"[WorkerDiscovery] Found {len(matching_workers)} workers in requested GPU pools ({', '.join(requested_gpu_pools)})")
        print(f"[WorkerDiscovery] Found {len(idle_matching)} idle workers in requested GPU pools")

        if for_restart:
            # During restart, we only need 1 worker replacement
            print(f"[WorkerDiscovery] Looking for 1 worker to replace failed rollout")
            if len(idle_matching) == 0:
                print(f"[WorkerDiscovery] ⚠ Warning: No idle workers available for restart")
            for i, worker in enumerate(idle_matching[:1]):
                gpu_pool_str = f"GPU {worker.get('gpu_pool', 'unknown')}"
                print(f"[WorkerDiscovery]   Worker {i+1}: PID={worker['pid']}, Port={worker['port']}, {gpu_pool_str}")
        else:
            # During initial setup, print expected worker count
            print(f"[WorkerDiscovery] Need {self.num_rollout_workers} workers for rollout")
            if len(idle_matching) < self.num_rollout_workers:
                print(f"[WorkerDiscovery] ⚠ Warning: Only {len(idle_matching)} idle workers available, need {self.num_rollout_workers}")

            for i, worker in enumerate(idle_matching[:self.num_rollout_workers]):
                gpu_pool_str = f"GPU {worker.get('gpu_pool', 'unknown')}"
                print(f"[WorkerDiscovery]   Worker {i+1}: PID={worker['pid']}, Port={worker['port']}, {gpu_pool_str}")
