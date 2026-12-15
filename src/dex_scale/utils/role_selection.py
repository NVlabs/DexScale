"""Learner and rollout implementation selection."""


def resolve_roles(*, learner: str | None = None, rollout: str | None = None) -> tuple[str, str]:
    """Fill the default implementation for an unselected role.

    Raises:
        ValueError: A selected name is empty.
    """
    for role, name in (("learner", learner), ("rollout", rollout)):
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError(f"{role} must be a non-empty registered name")
    return ("dex_rl" if learner is None else learner, "dex_rl" if rollout is None else rollout)
