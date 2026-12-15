"""Lazy registration shared by the independent learner and rollout catalogs."""

import sys
from collections.abc import Callable
from importlib import import_module
from typing import Generic, TypeVar

T = TypeVar("T")
_MISSING = object()


class _Registry(Generic[T]):
    def __init__(self, role: str, builtins: dict[str, tuple[str, str]]) -> None:
        self.role = role
        self.builtins = builtins
        self.classes: dict[str, type[T]] = {}
        self._loading: set[str] = set()

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def decorate(cls: type[T]) -> type[T]:
            if name in self.classes:
                if name in self._loading or self.classes[name] is cls:
                    return cls
                print(f"[Registry] Overwriting existing {self.role}: {name}", file=sys.stderr)
            self.classes[name] = cls
            return cls
        return decorate

    def load_builtins(self, name: str | None = None) -> None:
        """Load only this role, preserving custom registrations and failed imports."""
        for key in self.builtins if name is None else (name,):
            if key not in self.builtins:
                continue
            previous = self.classes.get(key, _MISSING)
            already_loading = key in self._loading
            self._loading.add(key)
            try:
                module, class_name = self.builtins[key]
                cls = getattr(import_module(module), class_name)
            except BaseException as error:
                if previous is _MISSING:
                    self.classes.pop(key, None)
                else:
                    self.classes[key] = previous
                if not isinstance(error, ImportError):
                    raise
                if name is not None:
                    raise ValueError(f"Built-in {self.role} '{key}' is unavailable: {error}") from error
                print(f"[Registry] Could not import {self.role} '{key}': {error}", file=sys.stderr)
                continue
            finally:
                if not already_loading:
                    self._loading.discard(key)
            self.classes.setdefault(key, cls)

    def get(self, name: str) -> type[T]:
        if name not in self.classes:
            self.load_builtins(name)
        if name not in self.classes:
            raise ValueError(
                f"{self.role.capitalize()} '{name}' not registered. "
                f"Available {self.role}s: {self.list()}. "
                f"Run setup scripts to register custom {self.role}s."
            )
        return self.classes[name]

    def list(self) -> list[str]:
        self.load_builtins()
        return list(self.classes)

    def clear(self) -> None:
        """Clear registrations; later lookup restores cached built-in classes."""
        self.classes.clear()
