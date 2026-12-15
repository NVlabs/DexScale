"""Rollout extension points; implementations load only on selection."""

from importlib import import_module

from .registry import get_rollout, list_rollouts, load_builtins, register_rollout

_EXPORTS = {
    "Rollout": ("base", None),
    "DexRLRollout": ("dex_rl", "dex_rl"),
}


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, registered_name = _EXPORTS[name]
    if registered_name is not None:
        try:
            load_builtins(registered_name)
        except ValueError as error:
            if isinstance(error.__cause__, ImportError):
                raise error.__cause__ from None
            raise
    return getattr(import_module(f"{__name__}.{module}"), name)


__all__ = ["Rollout", "DexRLRollout", "register_rollout", "get_rollout", "list_rollouts"]


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
