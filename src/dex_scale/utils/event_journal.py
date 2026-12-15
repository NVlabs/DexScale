"""Append-only lifecycle evidence, independent of the live process registry."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import socket
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


def journal_path() -> Path:
    """Return the machine-user journal shared by checkouts."""
    return Path(os.environ.get('DEX_SCALE_JOURNAL',
        str(Path.home() / '.local/state/dex_scale/journal.jsonl')))


def record_event(event: str, *, run: str, cause: str = '') -> None:
    """Append a lifecycle event; a logging failure must not interrupt job cleanup."""
    entry = {'time': datetime.now(timezone.utc).isoformat(), 'host': socket.gethostname(),
             'event': event, 'run': run, 'cause': cause[-4000:]}
    path = journal_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.write(json.dumps(entry) + '\n')
            stream.flush()
    except OSError:
        logging.getLogger(__name__).exception('Could not append lifecycle event to %s', path)


def read_events(*, run: str | None = None, limit: int = 100) -> list[dict[str, str]]:
    """Read recent events, optionally matching an exact run/script name."""
    if not 1 <= limit <= 10000:
        raise ValueError('journal limit must be between 1 and 10000')
    path = journal_path()
    try:
        stream = path.open(encoding='utf-8')
    except FileNotFoundError:
        return []
    entries: deque[dict[str, str]] = deque(maxlen=limit)
    with stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        for line in stream:
            entry = json.loads(line)
            if run is None or entry['run'] == run:
                entries.append(entry)
    return list(entries)
