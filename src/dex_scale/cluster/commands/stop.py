# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale stop`` — stop running experiment across cluster nodes."""

from __future__ import annotations

import time

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.run_names import resolve_cluster_run
from dex_scale.utils.run_names import matches_run

_STOP_CONFIRM_TIMEOUT_S = 30.0


def _confirmed_after_reply_loss(client: DexScaleClient, name: str, job_id: str) -> bool:
    deadline = time.monotonic() + _STOP_CONFIRM_TIMEOUT_S
    while True:
        try:
            result = client.script_stop_status(name, job_id, timeout=min(10, max(0.1, deadline - time.monotonic())))
            if result.get("confirmed") is True and result.get("job_id") == job_id:
                return True
        except DexScaleClientError as exc:
            if exc.status_code is not None and exc.status_code < 500:
                return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(1, max(0, deadline - time.monotonic())))


def stop_job(client: DexScaleClient, server: str, script_name: str, job_id: str | None) -> tuple[bool, str]:
    """Stop one script and confirm its cleanup, never resending the stop after a lost reply.

    Args:
        client: Client of the server running the script.
        server: That server's ``HOST:PORT``, for diagnostics.
        script_name: The script's name on that server.
        job_id: The server-assigned identity of the run to stop; ``None`` only for a server
            without job identities, which stops whatever runs under the name.

    Returns:
        ``(True, note)`` when cleanup is confirmed, where ``note`` is empty or says how it was
        confirmed; ``(False, reason)`` when it is not.
    """
    try:
        result = client.stop_script(script_name, job_id=job_id) if job_id else client.stop_script(script_name)
        if result.get("status") != "success":
            raise DexScaleClientError(result.get("message", "Stop was not confirmed"), server)
        return True, ""
    except DexScaleClientError as exc:
        if (job_id and (exc.status_code is None or exc.status_code >= 500)
                and _confirmed_after_reply_loss(client, script_name, job_id)):
            return True, "cleanup confirmed after lost/delayed reply"
        return False, str(exc)


def run_stop(name: str, servers: list[str]) -> int:
    """Stop matching jobs, retaining claims whenever cleanup is unconfirmed."""
    print(f"\n=== Stopping {name} ===\n")
    try:
        selection = resolve_cluster_run(name, {server: DexScaleClient(server, timeout=120) for server in servers},
                                        newest=False, require_complete=True)
    except (DexScaleClientError, ValueError) as exc:
        print(f"  ✗ Cannot resolve {name!r}; no scripts stopped: {exc}")
        return 1
    stopped = 0
    failures = len(selection.failures)
    for server, error in selection.failures:
        print(f"[{server}] ✗ Control request failed: {error}")
    run_name = selection.run_name
    for server, client, scripts in selection.inventory:
        # Server teardown includes graceful learner drain and signal escalation.
        print(f"[{server}]")
        try:
            matched = [s for s in scripts if matches_run(s["name"], run_name)]
            if not matched:
                print(f"  No scripts matching {name!r}; nothing confirmed stopped")
                failures += 1
                continue
            node_failed = False
            legacy_release = False
            for script in matched:
                script_name, job_id = script["name"], script.get("job_id")
                legacy_release |= not bool(job_id)
                confirmed, detail = stop_job(client, server, script_name, job_id)
                if confirmed:
                    print(f"  ✓ Stopped {script_name}" + (f" ({detail})" if detail else ""))
                    stopped += 1
                else:
                    print(f"  ✗ Stop unconfirmed for {script_name}: {detail}")
                    failures += 1
                    node_failed = True
            # Updated servers release under the stop's job-identity fence. Only
            # servers without that protocol retain the old name-only release.
            if not node_failed and legacy_release:
                release = client.release_workers(run_name)
                if release.get("status") == "error":
                    raise DexScaleClientError(release.get("message", "Claim release failed"), server)
        except DexScaleClientError as exc:
            print(f"  ✗ Control request failed: {exc}")
            failures += 1
    if failures:
        print(f"\n=== Stop incomplete: {stopped} confirmed, {failures} failed/unconfirmed ===")
        return 1
    if not stopped:
        print("\n=== Nothing stopped ===")
        return 1
    print(f"\n=== Stop complete: {stopped} confirmed ===")
    return 0
