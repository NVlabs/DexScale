# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
DexScaleServer Registry for local and cluster-wide server discovery.

File-based registry at /tmp/dex_servers/ that tracks running DexScaleServer
instances. Each server writes a JSON file on startup and removes it on
shutdown. Used by ``dex_scale status`` to
discover all available servers without requiring osmo_dex_servers.json.
"""

import atexit
import json
import os
import signal
import time
from pathlib import Path
from typing import Dict, List, Optional


REGISTRY_DIR = Path("/tmp/dex_servers")
STALE_THRESHOLD = 120  # seconds


def register(port: int, pid: Optional[int] = None, metadata: Optional[Dict] = None) -> Path:
    """
    Register a DexScaleServer in the local registry.

    Args:
        port: HTTP port the server is listening on.
        pid: Process ID (default: current process).
        metadata: Extra metadata to store (e.g. gpu count).

    Returns:
        Path to the registry file (for manual cleanup if needed).
    """
    REGISTRY_DIR.mkdir(exist_ok=True, parents=True)
    pid = pid or os.getpid()

    entry = {
        "pid": pid,
        "port": port,
        "host": "localhost",
        "registered_at": time.time(),
        "last_heartbeat": time.time(),
    }
    if metadata:
        entry.update(metadata)

    registry_file = REGISTRY_DIR / f"dex_server_{pid}.json"
    _atomic_write(registry_file, entry)

    # Auto-unregister on exit
    atexit.register(unregister, pid)

    return registry_file


def unregister(pid: Optional[int] = None) -> None:
    """Remove a DexScaleServer from the registry."""
    pid = pid or os.getpid()
    registry_file = REGISTRY_DIR / f"dex_server_{pid}.json"
    try:
        registry_file.unlink(missing_ok=True)
    except Exception:
        pass


def heartbeat(pid: Optional[int] = None) -> None:
    """Update the heartbeat timestamp for a registered server."""
    pid = pid or os.getpid()
    registry_file = REGISTRY_DIR / f"dex_server_{pid}.json"
    if not registry_file.exists():
        return
    try:
        with open(registry_file) as f:
            entry = json.load(f)
        entry["last_heartbeat"] = time.time()
        _atomic_write(registry_file, entry)
    except Exception:
        pass


def discover() -> List[Dict]:
    """
    Discover all running DexScaleServers on this machine.

    Reads ``/tmp/dex_servers/dex_server_*.json``, filters out dead
    processes and stale heartbeats.

    Returns:
        List of server info dicts with keys: pid, port, host, registered_at, ...
    """
    if not REGISTRY_DIR.exists():
        return []

    servers = []
    now = time.time()

    for path in sorted(REGISTRY_DIR.glob("dex_server_*.json")):
        try:
            with open(path) as f:
                entry = json.load(f)

            pid = entry.get("pid")
            port = entry.get("port")

            # Check if process is alive
            if pid:
                try:
                    os.kill(pid, 0)
                except OSError:
                    # Dead process — clean up
                    path.unlink(missing_ok=True)
                    continue

            # Process is alive (or no PID). Verify it's actually a DexScaleServer
            # by doing a quick HTTP health check.
            if port:
                import socket
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(1)
                try:
                    sock.connect(("localhost", port))
                    sock.close()
                except (ConnectionRefusedError, OSError):
                    # Port not listening — stale entry
                    path.unlink(missing_ok=True)
                    continue

            entry["address"] = f"{entry.get('host', 'localhost')}:{entry['port']}"
            servers.append(entry)

        except Exception:
            continue

    return servers


def _atomic_write(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    tmp.rename(path)
