"""Registry selection is independent of the imported code checkout."""

import fcntl
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def registry_path() -> Path:
    """Use an explicit fleet registry, otherwise the working directory's registry."""
    configured = os.environ.get('DEX_SCALE_OSMO_CONFIG')
    if configured is not None:
        if not configured.strip():
            raise ValueError('DEX_SCALE_OSMO_CONFIG must name a registry file')
        return Path(configured).expanduser().resolve()
    return Path('scripts/osmo/osmo_dex_servers.json').resolve()


@contextmanager
def registry_lock(path: Path) -> Iterator[None]:
    """Serialize registry load, port selection and atomic replacement across processes."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
