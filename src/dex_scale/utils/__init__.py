"""Utility modules for dex_scale, loaded only when requested."""

from types import ModuleType

__all__ = [
    "EnvInfoSharing",
    "config_overrides",
    "distributed",
    "gpu_utils",
    "ipc",
    "http_helpers",
    "process_manager",
    "shared_memory_utils",
    "script_utils",
    "profiling_utils",
]


def __getattr__(name: str) -> ModuleType | type:
    # IPC children and server metadata helpers do not need learner frameworks or Torch.
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    if name == "EnvInfoSharing":
        value = import_module(".env_info_sharing", __name__).EnvInfoSharing
    else:
        value = import_module(f".{name}", __name__)
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
