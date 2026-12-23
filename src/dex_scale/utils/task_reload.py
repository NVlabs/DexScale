"""Explicit between-job reloads of task Python modules.

This is not simulator hot reload. Callers select computation modules whose
objects are released with the previous environment. Retained simulator owners
and their dependencies must not be included.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
from pathlib import Path, PurePosixPath
from types import FunctionType, ModuleType

RELOAD_MARKER = "# __RELOAD_MODULES__ "
# Packages a worker keeps for its lifetime: reloading one would leave the objects the retained
# simulation, learner and engine state still hold bound to the old code. neural_blocks (dex-rl's
# block-graph framework) and neural_networks (general-purpose blocks) are separate packages.
_PROTECTED = frozenset(
    {
        "dex_scale",
        "dex_rl",
        "isaaclab",
        "isaaclab_physx",
        "isaaclab_isaacsim",
        "isaaclab_newton",
        "isaacsim",
        "omni",
        "pxr",
        "carb",
        "torch",
        "warp",
        "newton",
        "neural_blocks",
        "neural_networks",
        "dex_tensors",
        "fabrics_sim",
    }
)


def validate_reload_modules(names: list[str]) -> None:
    """Validate exact module names without importing task code on the launcher."""
    if not isinstance(names, list) or any(
        not isinstance(name, str) or not name or not all(p.isidentifier() for p in name.split(".")) for name in names
    ):
        raise ValueError("reload_modules must be a list of dotted Python module names")
    if len(set(names)) != len(names):
        raise ValueError("reload_modules contains duplicate modules")
    for name in names:
        if name.split(".")[0] in _PROTECTED:
            raise ValueError(f"Cannot hot reload retained infrastructure module {name!r}; restart the worker")


def reload_marker(names: list[str]) -> str:
    """Encode the explicit reload request for filesystem and HTTP submissions."""
    validate_reload_modules(names)
    return RELOAD_MARKER + json.dumps(names)


def validate_task_checkout(path: Path, changed: list[str]) -> None:
    """Refuse an update that changes infrastructure the worker imported from this checkout.

    The worker never reloads a protected package, so a checkout carrying one (a dex
    checkout carries dex_tensors) may update only while that package's files stay as loaded: a
    changed path inside the package, or at or above it (a submodule holding it), is refused.

    Args:
        path: The checkout root (resolved here, so an aliased path compares like the real one).
        changed: Checkout-relative paths of every file the update changes, as ``git diff
            --name-only --no-renames`` lists them: without ``--no-renames`` a file moved out of
            the package lists only its new path.

    Raises:
        ValueError: The update changes a loaded protected package, or the package is reached
            through a symlink or holds one, where a change elsewhere could alter what it loads.
    """
    path = path.resolve()
    for name in _PROTECTED:
        module = sys.modules.get(name)
        source = vars(module).get("__file__") if isinstance(module, ModuleType) else None
        if source is None:
            continue
        loaded = Path(source).absolute()
        if "__path__" in vars(module):
            loaded = loaded.parent
        if not loaded.resolve().is_relative_to(path):
            continue
        held = _location_in_checkout(path, name, loaded)
        for changed_path in map(PurePosixPath, changed):
            # Inside the package: an edit to it. Above it: a path holding it, such as a submodule
            # gitlink or a directory replaced as a whole.
            if changed_path.is_relative_to(held) or held.is_relative_to(changed_path):
                raise ValueError(
                    f"Cannot update {path}: the new revision changes retained infrastructure {name!r}; "
                    "restart the worker"
                )


def _location_in_checkout(root: Path, name: str, loaded: Path) -> PurePosixPath:
    """Where ``loaded`` sits in the checkout at ``root``, refusing a layout with a symlink in it.

    Git lists changes by path and never through a symlink, so comparing paths is complete only
    when no link (and no ``..``) lies between the checkout root and the package's files. The walk
    starts at the outermost ancestor of ``loaded`` that resolves to ``root``: a link from outside
    (an aliased home) is how the checkout is reached and is allowed, while a link inside it
    (``src -> .``) is walked and refused.

    Returns:
        The package's checkout-relative path.

    Raises:
        ValueError: ``loaded`` reaches the checkout only through a symlink from outside it, or a
            symlink or ``..`` lies on the walk from the root or inside the package's tree.
    """
    ancestor = next((p for p in (*reversed(loaded.parents), loaded) if p.resolve() == root), None)
    if ancestor is None:
        raise ValueError(
            f"Cannot update {root}: retained infrastructure {name!r} is loaded from {loaded}, which reaches "
            "this checkout only through a symlink; restart the worker"
        )
    relative = loaded.relative_to(ancestor)
    walked = [ancestor.joinpath(*relative.parts[: i + 1]) for i in range(len(relative.parts))]
    if loaded.is_dir():
        walked += [Path(directory, entry) for directory, dirs, files in os.walk(loaded) for entry in dirs + files]
    for entry in walked:
        if entry.name == ".." or entry.is_symlink():
            raise ValueError(
                f"Cannot update {root}: retained infrastructure {name!r} is loaded through or holds {entry}, "
                "a symlink or '..'; such a checkout is not updated in place, restart the worker"
            )
    return PurePosixPath(relative.as_posix())


def reload_task_modules(names: list[str]) -> dict[str, str]:
    """Reload exact source modules in caller-specified dependency order.

    Dependencies go before explicitly selected consumers. Direct function/class
    imports in other modules are rebound without executing their code.
    Packages are refused: recursively reloading a package can
    replace classes that still own the retained simulation. All source is compiled
    before any module is changed. Runtime failures propagate; retrying a partially
    executed reload requires restarting the worker.

    Returns:
        SHA-256 source fingerprints for launch diagnostics.
    """
    validate_reload_modules(names)
    importlib.invalidate_caches()
    prepared = []
    for name in names:
        module = sys.modules.get(name)
        if module is None:
            spec = importlib.util.find_spec(name)
            if spec is None:
                raise ModuleNotFoundError(f"No module named {name!r}")
            module = importlib.util.module_from_spec(spec)
        if "__path__" in vars(module):
            raise ValueError(f"{name!r} is a package; specify exact task modules in dependency order")
        source = module.__spec__.origin if module.__spec__ is not None else None
        if source is None or not source.endswith(".py"):
            raise ValueError(f"{name!r} has no Python source file to reload")
        data = Path(source).read_bytes()
        prepared.append((name, module, compile(data, source, "exec"), hashlib.sha256(data).hexdigest()))
    positions = {name: index for index, name in enumerate(names)}
    bindings = []
    for name, module, _, _ in prepared:
        for key, value in tuple(vars(module).items()):
            if isinstance(value, (FunctionType, type)) and value.__module__ == name:
                bindings.append((value, module, key))
    old_definitions = {id(value): (module, key) for value, module, key in bindings}
    consumers = []
    for consumer_name, consumer in tuple(sys.modules.items()):
        if not isinstance(consumer, ModuleType):
            continue
        for key, value in tuple(vars(consumer).items()):
            definition = old_definitions.get(id(value))
            if definition is None:
                continue
            producer = definition[0].__name__
            if consumer_name == producer:
                continue
            if consumer_name in positions:
                if positions[consumer_name] < positions[producer]:
                    raise ValueError(f"Reload {producer!r} before its consumer {consumer_name!r}")
            else:
                consumers.append((consumer, key, *definition))
    # Gym accepts direct classes/functions as entry points and cfg kwargs.
    # These references are not module globals. Refresh only exact definitions
    # from the requested modules; leave strings and instantiated configs alone.
    registrations = []
    gym_registration = sys.modules.get("gymnasium.envs.registration")
    if gym_registration is not None:
        for spec in tuple(gym_registration.registry.values()):
            definition = old_definitions.get(id(spec.entry_point))
            if definition is not None:
                registrations.append((spec, None, *definition))
            for key, value in tuple(spec.kwargs.items()):
                definition = old_definitions.get(id(value))
                if definition is not None:
                    registrations.append((spec, key, *definition))
    revisions = {}
    for name, module, code, digest in prepared:
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)
        # Execute source directly: reload() may use stale timestamp/size pyc files
        # after a quick edit, and leaves names deleted from the source behind.
        namespace = vars(module)
        metadata = {
            key: namespace[key]
            for key in (
                "__name__",
                "__package__",
                "__loader__",
                "__spec__",
                "__file__",
                "__cached__",
            )
            if key in namespace
        }
        namespace.clear()
        namespace.update(metadata)
        try:
            exec(code, namespace)
        except BaseException as exc:
            raise RuntimeError(f"Task reload failed in {name!r}; restart the worker before another job") from exc
        revisions[name] = digest
    for consumer, key, producer, original_name in consumers:
        if original_name not in vars(producer):
            raise RuntimeError(
                f"Reload removed {producer.__name__}.{original_name}, still imported by "
                f"{consumer.__name__}; update its consumers and restart the worker"
            )
        vars(consumer)[key] = vars(producer)[original_name]
    for spec, key, producer, original_name in registrations:
        if gym_registration.registry.get(spec.id) is not spec:
            continue  # An explicitly reloaded registration module replaced it.
        if original_name not in vars(producer):
            raise RuntimeError(
                f"Reload removed {producer.__name__}.{original_name}, still registered in Gym; "
                "update its registration and restart the worker"
            )
        replacement = vars(producer)[original_name]
        if key is None:
            spec.entry_point = replacement
        else:
            spec.kwargs[key] = replacement
    return revisions
