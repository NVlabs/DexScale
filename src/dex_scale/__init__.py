"""
DexScale server - Distributed Execution Server for Isaac Sim Workloads

A modern distributed computing framework for managing Isaac Sim workloads across
multiple GPUs with shared memory acceleration.
"""

__version__ = "1.1.0"

# The orchestration stack pulls in torch and the dex_server; import it on
# first attribute access so ``dex_scale --help`` and ``import dex_scale`` stay
# instant.
_ORCHESTRATION_EXPORTS = (
    "SingleTaskOrchestrator",
    "ProcessStatus",
    "RolloutAssignment",
    "LearnerInfo",
    "WorkerDiscovery",
    "LearnerManager",
    "RolloutManager",
    "StatusReporter",
)

__all__ = list(_ORCHESTRATION_EXPORTS)


def __getattr__(name: str):
    if name in _ORCHESTRATION_EXPORTS:
        import importlib
        return getattr(importlib.import_module("dex_scale.orchestration"), name)
    raise AttributeError(f"module 'dex_scale' has no attribute {name!r}")
