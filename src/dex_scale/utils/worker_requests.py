"""Worker HTTP requests with generation-fenced script admission."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

import requests


def submit_script(url: str, *, json: dict[str, Any], timeout: float) -> requests.Response:
    """Pin admission before POST; never refresh and retry a stale submission."""
    status = requests.get(url.removesuffix("/submit") + "/status", timeout=timeout)
    status.raise_for_status()
    generation = status.json()["submission_generation"]
    if not isinstance(generation, str) or not generation:
        raise ValueError("Worker has no submission generation; update/restart it")
    return requests.post(url, json=json, timeout=timeout,
                         headers={"X-Dex-Submission-Generation": generation})


def post_json(url: str, payload: dict[str, Any], timeout: float = 10) -> dict[str, Any]:
    """Return the worker's JSON body; HTTP and transport errors become ``{"status": "error", ...}``."""
    if url.endswith("/submit"):
        try:
            response = submit_script(url, json=payload, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError, KeyError) as exc:
            return {"status": "error", "message": str(exc)}
    data = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode(errors="replace")
        try:
            return json.loads(raw)
        except Exception:
            return {"status": "error", "message": f"HTTP {exc.code}: {raw}"}
    except urllib.error.URLError as exc:
        return {"status": "error", "message": str(exc.reason)}
