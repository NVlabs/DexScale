"""
DexScaleServer - Cluster management for distributed RL training.

This module provides cluster-level coordination and discovery of DexScaleSimWorker
nodes across the network.

Components:
- DexScaleServer: Main cluster manager class for discovering and coordinating workers
- DexScaleSimWorkerRegistry: File-based registry for worker discovery

Example:
    from dex_scale.server import DexScaleServer

    # Discover all workers
    workers = DexScaleServer.discover_sim_workers()

    # Submit script to a worker
    DexScaleServer.submit_script(
        server=workers[0],
        script_path="my_script.py"
    )
"""

from importlib import import_module
from importlib.util import find_spec

from .server import DexScaleServer
from .sim_worker_registry import DexScaleSimWorkerRegistry

__all__ = ["DexScaleServer", "DexScaleSimWorkerRegistry"]
if find_spec("flask") is not None:
    __all__.append("DexScaleServerHTTPAPI")


def __getattr__(name: str) -> type:
    if name == "DexScaleServerHTTPAPI" and name in __all__:
        return getattr(import_module(".http_api", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
