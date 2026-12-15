"""Shared replay storage, process coordination and learner reads.

Algorithms and shared replay rules live in dex-rl. This package supplies
CUDA IPC payloads, shared metadata and the distributed reader.
"""

_EXPORTS = {
    "P2PCopyProcess": "p2p_copy_process",
    "BufferConfig": "config",
    "SharedGPUStorage": "shared_gpu_storage",
    "SharedMetadata": "shared_metadata",
    "SharedSlotBuffer": "slot_buffer",
    "SharedStorageConfig": "config",
    "SlotManager": "slot_manager",
    "StorageTensorSpec": "tensor_store",
    "TensorStore": "tensor_store",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> type:
    # Spawned copy workers need IPC helpers, not learner-side replay rules.
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
