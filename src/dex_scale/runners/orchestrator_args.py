"""Argument conversion shared by the orchestrator entry points."""


def parse_per_task_args(raw: list[list[str]], tasks: list[str]) -> dict[str, list[str]]:
    """Collect repeated override groups, rejecting tasks outside the experiment."""
    result: dict[str, list[str]] = {}
    for task, *overrides in raw:
        if task not in tasks:
            raise ValueError(f"per_task_args names unknown task {task!r}; expected one of {tasks}")
        result.setdefault(task, []).extend(overrides)
    return result
