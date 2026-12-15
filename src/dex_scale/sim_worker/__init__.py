"""
DexScale simulation worker for executing scripts within Isaac Sim.

Provides a queue-based script execution system with interrupt handling
and HTTP API for discovery and status monitoring.
"""

from importlib import import_module
from importlib.util import find_spec

_EXPORTS = {
    "DexScaleSimWorker": ".worker",
    "ScriptRequest": ".script_executor",
    "DexScaleSimWorkerAPI": ".api",
}
if find_spec("flask") is not None:
    _EXPORTS["DexScaleSimWorkerHTTP"] = ".http_api"

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> type:
    # Orchestrators import requests without running a simulator or learner.
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_EXPORTS[name], __name__), name)
