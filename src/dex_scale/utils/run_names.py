"""Run identity encoded in managed multi-node script names."""


def script_run_name(name: str) -> str:
    """Remove only the launcher's ASCII numeric node-rank suffix."""
    base, separator, rank = name.rpartition("_rank")
    return base if separator and rank.isascii() and rank.isdecimal() else name


def matches_run(script_name: str, run_name: str) -> bool:
    return script_name == run_name or script_run_name(script_name) == run_name
