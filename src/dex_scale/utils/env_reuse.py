"""Is the hot simulation the next rollout script asked for?

A persistent worker can keep the SimulationContext and USD stage alive
between scripts. Each script rebuilds its environment objects; the compatibility
guard protects the retained context from a configuration it was not built for.
It compares the previous build with the new request and names every differing
field that requires reconstruction.
"""

from __future__ import annotations

import dataclasses
from copy import deepcopy
from enum import Enum
from typing import Any

#: Host-level fields that do not change the retained simulation layout.
#: Environment computation parameters are classified separately below.
REUSE_ALLOWED_FIELDS = frozenset({"seed"})


class _Missing(Enum):
    ABSENT = "<absent>"

    def __repr__(self) -> str:
        return self.value


_ABSENT = _Missing.ABSENT


def _runtime_parameter(path: str) -> bool:
    # Match environment roots, never a similarly named field inside a scene or sensor.
    return "[" not in path and (path == "episode_length_s" or path.startswith(("reward_cfg.", "rewards.")))


def _runtime_value(path: str, value: Any) -> bool:
    if isinstance(value, dict):
        return bool(value) and all(_runtime_value(f"{path}.{key}", item) for key, item in value.items())
    return _runtime_parameter(path) and (type(value) in (int, float) or value is _ABSENT)


def environment_fingerprint(
    resolved: dict[str, Any], *, num_envs: int, seed: int | None, overrides: list[str]
) -> dict[str, Any]:
    """Normalize the shared rollout and Policy Player environment inputs."""
    from dex_rl.utils.dex_rl_cfg import apply_overrides

    environment = deepcopy(resolved.get("env"))
    if environment is None:
        environment = {}
    apply_overrides(environment, overrides, "env")
    # Mapping replacement and dotted leaf edits can affect typed cfg defaults differently.
    mapping_paths = []
    for token in overrides:
        path, separator, _ = token.partition("=")
        if separator and path.startswith("env."):
            parsed = {}
            apply_overrides(parsed, [token], "env")
            value = parsed
            for part in path.removeprefix("env.").split("."):
                value = value[part]
            if isinstance(value, dict):
                mapping_paths.append(path)
    return {
        "num_envs": num_envs,
        "seed": seed,
        "env": environment,
        "obs_groups": resolved.get("obs_groups"),
        "mapping_override_paths": mapping_paths,
    }


class EnvReuseRefused(ValueError):
    """The live simulation was built from a different configuration."""


@dataclasses.dataclass(frozen=True)
class SimBuild:
    """What a simulation was (or would be) built from."""

    task_id: str
    env_cfg: Any  # resolved environment construction inputs
    sim_cfg: Any  # the SimulationCfg the SimulationContext was built from


def to_plain(obj: Any) -> Any:
    """A comparable, JSON-like view of a cfg: nested mappings of primitives.

    Configclasses and dataclasses become their field mapping (``to_dict`` when
    the class offers it), sequences become lists, anything else its ``repr``.
    """
    if hasattr(obj, "to_dict"):
        return to_plain(obj.to_dict())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_plain(v) for v in obj]
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return repr(obj)


def diff_cfgs(live: Any, new: Any, prefix: str = "") -> list[tuple[str, Any, Any]]:
    """Every leaf that differs between two cfgs as ``(dotted.path, live, new)``;
    a key present on one side only counts, shown as ``<absent>``."""
    a, b = to_plain(live), to_plain(new)
    if isinstance(a, dict) and isinstance(b, dict):
        out: list[tuple[str, Any, Any]] = []
        for key in sorted(set(a) | set(b)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in a:
                out.append((path, _ABSENT, b[key]))
            elif key not in b:
                out.append((path, a[key], _ABSENT))
            else:
                out.extend(diff_cfgs(a[key], b[key], path))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out.extend(diff_cfgs(x, y, f"{prefix}[{i}]"))
        return out
    return [] if type(a) is type(b) and a == b else [(prefix, a, b)]


def assert_env_reusable(live: SimBuild, new: SimBuild) -> None:
    """Refuse to hand a hot simulation to a script that would build a different one.

    Args:
        live: The build behind the simulation that is alive.
        new: The build the next script would perform.

    Raises:
        EnvReuseRefused: On a task-id mismatch or a construction field change
            outside the seed and scalar computation parameters. The message
            lists every incompatible path with both values.
    """
    differences: list[tuple[str, Any, Any]] = []
    allowed: list[tuple[str, Any, Any]] = []
    if live.task_id != new.task_id:
        differences.append(("task_id", live.task_id, new.task_id))
    for path, a, b in diff_cfgs(live.env_cfg, new.env_cfg, "env"):
        if path.split(".", 1)[-1] in REUSE_ALLOWED_FIELDS:
            continue
        # Dex-rl wraps the resolved task environment in an outer host fingerprint.
        relative = path.removeprefix("env.").removeprefix("env.")
        if _runtime_value(relative, a) and _runtime_value(relative, b):
            allowed.append((path, a, b))
            continue
        if relative in ("reward_cfg", "rewards"):
            if (a is _ABSENT and _runtime_value(relative, b)) or (b is _ABSENT and _runtime_value(relative, a)):
                allowed.append((path, a, b))
                continue
        differences.append((path, a, b))
    # The env cfg usually embeds the sim cfg the context was built from; when
    # the two are one, a sim difference is already listed under env.sim.
    seen = {
        (path.removeprefix("env.sim."), repr(a), repr(b)) for path, a, b in differences if path.startswith("env.sim.")
    }
    for path, a, b in diff_cfgs(live.sim_cfg, new.sim_cfg, "sim"):
        if (path.removeprefix("sim."), repr(a), repr(b)) not in seen:
            differences.append((path, a, b))
    if not differences:
        if allowed:
            print(f"[Reuse] Reusing simulation with computation edits: {allowed}", flush=True)
        return
    lines = "\n".join(f"  {path}: live={a!r} new={b!r}" for path, a, b in differences)
    raise EnvReuseRefused(
        f"the hot simulation was built for {live.task_id!r} and the script asks for a different build; "
        f"{len(differences)} field(s) differ (the retained context must be rebuilt):\n{lines}"
    )


def describe_reuse(new: SimBuild) -> str:
    """One log line for the worker: which build the hot simulation is serving."""
    plain = to_plain(new.env_cfg)
    scene = plain.get("scene", {}) if isinstance(plain, dict) else {}
    num_envs = scene.get("num_envs", "?") if isinstance(scene, dict) else "?"
    sim = to_plain(new.sim_cfg)
    dt = sim.get("dt", "?") if isinstance(sim, dict) else "?"
    return f"reusing the hot simulation for {new.task_id}: {num_envs} envs, sim dt={dt}"
