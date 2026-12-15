"""Connect Dex's run mapping and checkpoint schema to scale's asset preparation."""

import importlib.util
import sys
from collections.abc import Mapping
from typing import Any


def validate_asset_trees(pins: Mapping[str, str], *, source: str) -> None:
    """Require the checkpoint schema owner and valid tree names before a run fetches assets."""
    if importlib.util.find_spec("dextrah") is None:
        raise RuntimeError(f"{source}: nonempty asset_trees require Dex (the dextrah package) for checkpoint pins")
    from dextrah.assets.trees import is_tree_name

    for tree in pins:
        if not is_tree_name(tree):
            raise ValueError(f"{source}: invalid asset tree name {tree!r}")


def configure_asset_trees(pins: Mapping[str, str], *, source: str) -> None:
    """Set Dex's mapping for a prepared run.

    An empty run clears a previous Dex mapping in a persistent process without importing
    Dex into a process that has never used it. Preparation must finish before this call.
    """
    if not pins and "dextrah.assets.trees" not in sys.modules:
        return
    from dextrah.assets.trees import bind_trees

    bind_trees(pins, pinned_by=source)


def checkpoint_pins(extra: Mapping[str, Any], *, source: str) -> dict[str, str]:
    """Read current or historical checkpoint pins with the schema owner's parser."""
    state = extra["asset_pins"]
    if isinstance(state, Mapping) and not state:
        return {}
    from dextrah.assets.trees import pins_from_state

    return pins_from_state(state, source=source)


def pins_state(pins: Mapping[str, str]) -> dict[str, str]:
    """Serialize pins through Dex; tree-free learners import no consumer package."""
    if not pins:
        return {}
    from dextrah.assets.trees import pins_state as serialize

    return serialize(pins)
