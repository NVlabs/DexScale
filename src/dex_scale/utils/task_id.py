"""The multi-task orchestrator’s one-hot task identity.

The dex-rl collector appends ``task_id`` through TaskIDGymEnvWrapper;
the policy observation groups decide whether to consume it.
"""

from __future__ import annotations

import re

import gymnasium as gym
import numpy as np
import torch

TASK_ID_KEY = "task_id"


def task_id_one_hot(task_index: int, max_num_tasks: int, num_envs: int, device) -> torch.Tensor:
    if not 0 <= task_index < max_num_tasks:
        raise ValueError(f"task_index={task_index} must be in [0, {max_num_tasks})")
    one_hot = torch.zeros(max_num_tasks, dtype=torch.float32, device=device)
    one_hot[task_index] = 1.0
    return one_hot.unsqueeze(0).expand(num_envs, -1)


def task_id_space(max_num_tasks: int, batch: tuple = ()) -> gym.spaces.Box:
    return gym.spaces.Box(-1.0, 1.0, (*batch, max_num_tasks), dtype=np.float32)


def validate_task_slots(task_slots: dict, tasks, max_num_tasks: int | None = None) -> int:
    """Check a declared task->slot map and return the one-hot width it implies.

    Slots are unique non-negative ints, every task in ``tasks`` has a slot, and ``max_num_tasks`` (when given) is
    above the highest slot; otherwise the width is highest slot + 1.
    """
    if not task_slots:
        raise ValueError("task_slots must name at least one task")
    slots = list(task_slots.values())
    if any((not isinstance(v, int)) or isinstance(v, bool) or v < 0 for v in slots):
        raise ValueError(f"task_slots values must be non-negative ints: {task_slots}")
    if len(set(slots)) != len(slots):
        raise ValueError(f"task_slots assigns one slot to several tasks: {task_slots}")
    missing = [t for t in dict.fromkeys(tasks) if t not in task_slots]
    if missing:
        raise ValueError(f"tasks without a declared slot: {missing} (task_slots={task_slots})")
    width = max(slots) + 1
    if max_num_tasks is not None:
        if max_num_tasks < width:
            raise ValueError(f"max_num_tasks ({max_num_tasks}) is below the highest declared slot + 1 ({width})")
        width = max_num_tasks
    return width


def first_appearance_slots(tasks) -> dict:
    """The legacy map: tasks numbered by first appearance in the launch list."""
    return {task: idx for idx, task in enumerate(dict.fromkeys(tasks))}


NUM_TASKS_KEY = "num_tasks"
_TASK_SLOT_METRIC = re.compile(r"^Info/task/(\d+)/(.+)$")
_TASK_FRAC_METRIC = re.compile(r"^Info/task_frac_(\d+)$")


def bind_num_tasks(cfg: dict, one_hot_width: int | None, overrides) -> bool:
    """Pin a recipe's root ``num_tasks`` to the host's one-hot width.

    A multi-task recipe derives every per-task size from one root scalar (dex-rl's
    ``${num_tasks}``), and the host owns that width (``max_num_tasks``). A recipe that
    does not spell the key is left alone (dex-rl refuses a root override it does not
    spell). An operator token ``num_tasks=`` that disagrees with the host is refused:
    the width is the host's, not the launch's. Returns True when the key was bound.
    """
    if not one_hot_width or NUM_TASKS_KEY not in cfg:
        return False
    width = int(one_hot_width)
    for token in overrides or ():
        key, sep, value = token.partition("=")
        if sep and key == NUM_TASKS_KEY and str(value).strip() != str(width):
            raise ValueError(
                f"task_args {NUM_TASKS_KEY}={value} disagrees with the host's one-hot width {width} "
                f"(max_num_tasks / declared task slots); the host sets {NUM_TASKS_KEY}, drop the token"
            )
    cfg[NUM_TASKS_KEY] = width
    return True


def slot_labels(task_index_map: dict | None, one_hot_width: int | None = None) -> dict[int, str]:
    """Slot -> report label: the declared task name, else the reserved slot's ``task_<k>``."""
    labels = {int(slot): name for name, slot in (task_index_map or {}).items()}
    for slot in range(int(one_hot_width or 0)):
        labels.setdefault(slot, f"task_{slot}")
    return labels


LEARNER_TASK_METRIC_SEGMENT = "learner"


def relabel_task_metrics(metrics: dict, labels: dict[int, str]) -> dict:
    """Rename the learner's slot-indexed ``Info/task/<k>/<name>`` and ``Info/task_frac_<k>`` to the
    host's task labels under their own segment, ``Info/<label>/learner/<name>`` and
    ``Info/<label>/learner/task_frac``, so the algorithm's per-task statistics land beside the
    collectors' per-task reports (``Info/<label>/<field>``) and cannot overwrite one: the
    collectors' fields carry no ``/`` and the labels are the collectors' own. dex-rl stays
    name-free; the host owns labels. A slot without a label keeps its key."""
    if not labels or not metrics:
        return metrics
    seg = LEARNER_TASK_METRIC_SEGMENT
    out: dict = {}
    for key, value in metrics.items():
        m = _TASK_SLOT_METRIC.match(key)
        if m and int(m.group(1)) in labels:
            out[f"Info/{labels[int(m.group(1))]}/{seg}/{m.group(2)}"] = value
            continue
        m = _TASK_FRAC_METRIC.match(key)
        if m and int(m.group(1)) in labels:
            out[f"Info/{labels[int(m.group(1))]}/{seg}/task_frac"] = value
            continue
        out[key] = value
    return out
