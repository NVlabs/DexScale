"""Read persistent lifecycle events locally or from selected DexScaleServers."""

from __future__ import annotations

import json

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.utils.event_journal import read_events


def run_journal(servers: list[str] | None, name: str | None, limit: int, as_json: bool) -> int:
    """Print events and preserve per-server retrieval errors in JSON output."""
    events = []
    errors = {}
    if servers:
        for server in servers:
            try:
                events.extend(DexScaleClient(server, timeout=60).journal(name, limit)['events'])
            except DexScaleClientError as exc:
                errors[server] = str(exc)
    else:
        events = read_events(run=name, limit=limit)
    events.sort(key=lambda item: item['time'])
    if as_json:
        print(json.dumps({'events': events, 'errors': errors}))
    else:
        for item in events:
            print(f"{item['time']} {item['host']} {item['run']} {item['event']}: {item['cause']}")
        for server, error in errors.items():
            print(f'{server}: {error}')
    return int(bool(errors))
