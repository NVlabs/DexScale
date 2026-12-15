"""Process-local registry of live IPC owners.

Every owner constructor here (shared storage, policy manager) unlinks and
recreates its POSIX segments and semaphore under the same name. Attached
rollouts keep private mmaps of the OLD segments and never notice: writers
fill an orphaned slot table, publishes land in a snapshot nobody reads, the
connection counters restart at zero. A second owner must therefore never
replace a live owner's segments. Clients must disconnect and the owner
must close before another allocation can use its name.
"""
from __future__ import annotations

import threading

# The worker hot-reloads dex_scale.* between scripts; the registry must survive
# that (it is also excluded from the reload set), so re-executing this module
# keeps the existing state instead of starting empty.
_lock = globals().get("_lock") or threading.Lock()
_live: dict[str, str] = globals().get("_live") if isinstance(globals().get("_live"), dict) else {}


def refuse_if_live(name: str) -> None:
    """Raise before a constructor touches any segment if ``name`` is owned here."""
    with _lock:
        holder = _live.get(name)
    if holder is not None:
        raise RuntimeError(
            f"a live {holder} owner for {name!r} already exists in this process; constructing "
            f"another would unlink the segments its rollouts still map. Disconnect its clients "
            f"and close the existing owner first.")


def register(name: str, what: str) -> None:
    """Record a successfully constructed owner (a failed constructor never registers)."""
    with _lock:
        _live[name] = what


def claim(name: str, what: str) -> None:
    """refuse_if_live + register, for callers that cannot fail in between."""
    refuse_if_live(name)
    register(name, what)


def release(name: str) -> None:
    with _lock:
        _live.pop(name, None)


def is_live(name: str) -> bool:
    with _lock:
        return name in _live
