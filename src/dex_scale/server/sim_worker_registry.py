"""
DexScaleSimWorker Registry for cluster-wide worker discovery.

Provides file-based registry for tracking active DexScaleSimWorker instances
across the cluster using shared filesystem (/tmp/dex_workers/).
"""

import json
import time
from pathlib import Path
from typing import Dict, List

import psutil


class DexScaleSimWorkerRegistry:
    """
    Registry for tracking dex workers on the local node.

    Uses file-based registry in /tmp/dex_workers/ for discovery.
    Each worker registers itself with a JSON file containing metadata.
    """

    REGISTRY_DIR = Path("/tmp/dex_workers")
    CLEANUP_INTERVAL = 30  # seconds
    STALE_THRESHOLD = 60  # seconds

    def __init__(self):
        """Initialize the registry."""
        self.REGISTRY_DIR.mkdir(exist_ok=True, parents=True)
        self._last_cleanup = 0

    def register_server(self, server_info: Dict) -> None:
        """
        Register a dex worker in the registry.

        Args:
            server_info: Dictionary with worker metadata (pid, port, hostname, etc.)
        """
        pid = server_info['pid']
        registry_file = self.REGISTRY_DIR / f"server_{pid}.json"

        # Add timestamp
        server_info['last_heartbeat'] = time.time()

        # Write atomically
        temp_file = registry_file.with_suffix('.tmp')
        with open(temp_file, 'w') as f:
            json.dump(server_info, f, indent=2)
        temp_file.rename(registry_file)

    def update_heartbeat(self, pid: int) -> None:
        """
        Update heartbeat timestamp for a worker.

        Args:
            pid: Process ID of the worker
        """
        registry_file = self.REGISTRY_DIR / f"server_{pid}.json"

        if registry_file.exists():
            try:
                with open(registry_file, 'r') as f:
                    server_info = json.load(f)

                server_info['last_heartbeat'] = time.time()

                # Write atomically
                temp_file = registry_file.with_suffix('.tmp')
                with open(temp_file, 'w') as f:
                    json.dump(server_info, f, indent=2)
                temp_file.rename(registry_file)
            except Exception as e:
                print(f"[WARNING] Failed to update heartbeat: {e}")

    def unregister_server(self, pid: int) -> None:
        """
        Remove a worker from the registry.

        Args:
            pid: Process ID of the worker to remove
        """
        registry_file = self.REGISTRY_DIR / f"server_{pid}.json"
        if registry_file.exists():
            try:
                registry_file.unlink()
            except Exception as e:
                print(f"[WARNING] Failed to unregister worker: {e}")

    def get_all_servers(self, include_stale: bool = False) -> List[Dict]:
        """
        Get list of all registered workers.

        Args:
            include_stale: If True, include workers with stale heartbeats

        Returns:
            List of worker info dictionaries
        """
        # Cleanup stale entries periodically
        if time.time() - self._last_cleanup > self.CLEANUP_INTERVAL:
            self._cleanup_stale_entries()
            self._last_cleanup = time.time()

        servers = []
        current_time = time.time()

        for registry_file in self.REGISTRY_DIR.glob("server_*.json"):
            try:
                with open(registry_file, 'r') as f:
                    server_info = json.load(f)

                # Check if worker is still alive
                pid = server_info['pid']
                if not psutil.pid_exists(pid):
                    # Process is dead, remove from registry
                    registry_file.unlink()
                    continue

                # Check heartbeat
                last_heartbeat = server_info.get('last_heartbeat', 0)
                age = current_time - last_heartbeat
                server_info['heartbeat_age'] = age
                server_info['is_stale'] = age > self.STALE_THRESHOLD

                if not server_info['is_stale'] or include_stale:
                    servers.append(server_info)

            except Exception as e:
                print(f"[WARNING] Failed to read registry file {registry_file}: {e}")

        return servers

    def _cleanup_stale_entries(self) -> None:
        """Remove registry entries for dead processes."""
        for registry_file in self.REGISTRY_DIR.glob("server_*.json"):
            try:
                with open(registry_file, 'r') as f:
                    server_info = json.load(f)

                pid = server_info['pid']
                if not psutil.pid_exists(pid):
                    registry_file.unlink()

            except Exception:
                # If we can't read it, try to remove it
                try:
                    registry_file.unlink()
                except Exception:
                    pass
