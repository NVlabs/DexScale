"""Episode-stat scalar aggregates — rollout-side declaration + computation.

Owns the full contract:

* :func:`episode_info_tensor_specs` — declares the scalar-aggregate slots
  the rollout attaches. Each entry carries optional ``report_as`` metadata
  that the generic
  :func:`dex_scale.utils.aggregates.plan_reported_aggregates`
  picks up on the learner side — no per-key knowledge anywhere outside
  this module.

* :func:`compute_step_aggregates` — per-step finished-episode sums and
  count, returned as a key→GPU-scalar dict matching the spec.

To add a new derived metric (e.g. ``success_rate = ep_success_count /
ep_count``), declare it once here — both the writer (rollout) and the
reader (learner) pick it up via this module.
"""
from __future__ import annotations

from typing import Any

import torch


def episode_info_tensor_specs() -> dict[str, dict]:
    """Scalar-aggregate specs the rollout attaches for episode stats."""
    return {
        "ep_count": {
            "shape": (), "dtype": "float64", "is_scalar_aggregate": True,
        },
        "ep_return_sum": {
            "shape": (), "dtype": "float64", "is_scalar_aggregate": True,
            "report_as": {"name": "episode_reward", "divide_by": "ep_count"},
        },
        "ep_length_sum": {
            "shape": (), "dtype": "float64", "is_scalar_aggregate": True,
            "report_as": {"name": "episode_length", "divide_by": "ep_count"},
        },
    }


def counted_info_tensor_specs(info_specs: dict[str, dict]) -> dict[str, dict]:
    """Give ordinary scalar Info means a divisor counting actual reported steps."""
    result = {name: dict(spec) for name, spec in info_specs.items()}
    denominators = {spec["report_as"]["divide_by"] for spec in info_specs.values() if "report_as" in spec}
    for name, spec in info_specs.items():
        if not spec.get("is_scalar_aggregate") or "report_as" in spec or name in denominators:
            continue
        count = f"{name}/contributed_rows"
        if count in result:
            raise ValueError(f"Metric count name collides with a declared field: {count}")
        result[count] = {"shape": (), "dtype": "float64", "is_scalar_aggregate": True}
        result[name]["presence_count"] = count
        result[name]["report_as"] = {"name": f"Info/{name}", "divide_by": count}
    return result


def control_info_tensor_specs(
    info_specs: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Reduce ordinary diagnostics over controls using matching contribution counts.

    Episode numerators already declare a divisor and retain that contract.
    Per-environment diagnostics exclude reset padding. Global scalars keep all
    control steps because their environment contributions cannot be separated.
    Counts travel atomically with their sums through the shared buffer.
    The returned declarations replace the ordinary value schema with float64
    sums/counts; use this instead of single-action counted_info_tensor_specs.
    """
    result = {name: dict(spec) for name, spec in info_specs.items()}
    divisors = {spec["report_as"]["divide_by"] for spec in info_specs.values() if "report_as" in spec}
    for name, spec in info_specs.items():
        if "report_as" in spec or name in divisors:
            continue
        count_key = f"{name}/contributed_controls"
        if count_key in result:
            raise ValueError(f"Metric count name collides with a declared field: {count_key}")
        result[name]["control_count_key"] = count_key
        # Preserve whether individual rows can be masked before declaring sums.
        result[name]["mask_control_rows"] = not spec.get("is_scalar_aggregate", False)
        result[name]["is_scalar_aggregate"] = True
        result[name]["dtype"] = "float64"
        result[name]["report_as"] = {"name": f"Info/{name}", "divide_by": count_key}
        result[count_key] = {"shape": (), "dtype": "float64", "is_scalar_aggregate": True}
    return result


def task_info_tensor_specs(
    info_specs: dict[str, dict], num_tasks: int, task_index_map: dict[str, int] | None = None,
) -> dict[str, dict]:
    """Declare scalar reports for every task using task-local denominators.

    Every rollout declares the same task-indexed columns. Only its own task
    contributes values, so collective reduction does not dilute a task's success
    or curriculum by the number of other tasks. Episode ratios retain their
    episode-count divisor; ordinary scalar info uses its own contributed-row
    count so a field absent from another task does not produce a false zero.
    Optional task names affect report labels only; storage stays task-indexed.
    Unnamed reserved slots retain their task_N labels for the storage lifetime.
    """
    scalars = {name: spec for name, spec in info_specs.items() if spec.get("is_scalar_aggregate", False)}
    denominators = {spec["report_as"]["divide_by"] for spec in scalars.values() if "report_as" in spec}
    missing = denominators - scalars.keys()
    if missing:
        raise ValueError(f"Task metric denominators must be scalar aggregates: {sorted(missing)}")
    labels = {index: f"task_{index}" for index in range(num_tasks)}
    if task_index_map is not None:
        if len(set(task_index_map.values())) != len(task_index_map):
            raise ValueError("Task metric indices must be unique")
        for name, index in task_index_map.items():
            if not name or "/" in name or not 0 <= index < num_tasks:
                raise ValueError(f"Invalid task metric name/index: {name!r}: {index}")
            labels[index] = name
        if len(set(labels.values())) != num_tasks:
            raise ValueError("Task metric names collide with reserved task labels")
    result = {}
    for task in range(num_tasks):
        prefix = f"task_{task}/"
        report_prefix = f"Info/{labels[task]}/"
        for name, spec in scalars.items():
            task_spec = {"shape": (), "dtype": "float64", "is_scalar_aggregate": True}
            if "report_as" in spec:
                report = spec["report_as"]
                task_spec["report_as"] = {
                    "name": f"{report_prefix}{report['name'].removeprefix('Info/')}",
                    "divide_by": f"{prefix}{report['divide_by']}",
                }
            elif name not in denominators:
                count_key = f"{prefix}{name}/contributed_rows"
                result[count_key] = {"shape": (), "dtype": "float64", "is_scalar_aggregate": True}
                task_spec["report_as"] = {"name": f"{report_prefix}{name}", "divide_by": count_key}
            result[f"{prefix}{name}"] = task_spec
    return result


def copy_task_aggregates(
    aggregates: dict[str, torch.Tensor], task_index: int, sources: tuple[str, ...],
) -> None:
    """Stage one finished horizon's task reports without per-step GPU work."""
    prefix = f"task_{task_index}/"
    for name in sources:
        aggregates[f"{prefix}{name}"].copy_(aggregates[name])
        count = aggregates.get(f"{prefix}{name}/contributed_rows")
        if count is not None and f"{name}/contributed_rows" not in aggregates:
            count.fill_(1)


def compute_step_aggregates(
    ep_return: torch.Tensor,
    ep_steps: torch.Tensor,
    finished: torch.Tensor,
    *,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Per-step finished-episode sums + count, as 0-d GPU scalars.

    Returned dict keys match :func:`episode_info_tensor_specs`. Caller
    assigns each value into ``local_scalar_aggregates[key][step]``.

    All ops stay on GPU — masked sums are no-ops when nothing finished
    (sum of all-zero mask = 0).
    """
    finished_mask = finished.to(ep_return.dtype)
    return {
        "ep_return_sum": (ep_return * finished_mask).sum(dtype=dtype),
        "ep_length_sum": (ep_steps * finished_mask).sum(dtype=dtype),
        "ep_count": finished.sum(dtype=dtype),
    }
