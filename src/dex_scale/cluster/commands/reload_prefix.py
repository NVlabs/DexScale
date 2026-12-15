# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale reload_prefix`` — manage hot-reload include prefixes."""

from __future__ import annotations

from typing import Iterable, Optional

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError


def run_reload_prefix(
    servers: list[str],
    action: str,
    prefixes: Optional[Iterable[str]] = None,
) -> int:
    """Dispatch a reload_prefix operation across the given servers.

    Args:
        servers:  Server addresses ``host:port`` to target.
        action:   ``list`` | ``add`` | ``remove``.
        prefixes: Module prefixes (e.g. ``["dextrah", "fabrics_sim"]``).
                  Required for ``add`` / ``remove``.

    Returns:
        Process exit code. ``0`` on full success; ``1`` when any server
        is unreachable or any worker reports a failure.
    """
    if action in ("add", "remove") and not prefixes:
        print(f"Error: 'reload_prefix {action}' requires at least one prefix.")
        return 1

    overall_ok = True
    for server in servers:
        client = DexScaleClient(server, timeout=15)
        header = f"=== {server} ==="
        print(header)
        try:
            if action == "list":
                resp = client._get("/workers/list_reload_prefixes")
                union = resp.get("union") or []
                results = resp.get("results") or []
                print(f"  union ({len(union)}): {', '.join(union) or '<none>'}")
                for r in results:
                    pid = r.get("worker_pid")
                    status = r.get("status")
                    if status == "success":
                        plist = r.get("prefixes") or []
                        print(f"  worker pid={pid}: {', '.join(plist) or '<none>'}")
                    else:
                        overall_ok = False
                        print(f"  worker pid={pid}: {status} — "
                              f"{r.get('message') or r.get('response')}")

            elif action == "add":
                resp = client._post(
                    "/workers/add_reload_prefix",
                    data={"prefixes": list(prefixes)},
                )
                _print_mutation_result(resp)
                overall_ok &= _all_worker_results_ok(resp)

            elif action == "remove":
                resp = client._post(
                    "/workers/remove_reload_prefix",
                    data={"prefixes": list(prefixes)},
                )
                _print_mutation_result(resp)
                overall_ok &= _all_worker_results_ok(resp)

            else:
                print(f"Error: unknown reload_prefix action {action!r}.")
                return 1

        except DexScaleClientError as e:
            overall_ok = False
            print(f"  {e}")

    return 0 if overall_ok else 1


def _print_mutation_result(resp: dict) -> None:
    msg = resp.get("message") or "(no message)"
    print(f"  {msg}")
    for r in resp.get("results") or []:
        pid = r.get("worker_pid")
        status = r.get("status")
        body = r.get("response") or {}
        prefixes = body.get("prefixes") if isinstance(body, dict) else None
        if status == "success":
            print(f"  worker pid={pid}: ok "
                  f"({', '.join(prefixes) if prefixes else '<unchanged>'})")
        else:
            print(f"  worker pid={pid}: {status} — "
                  f"{r.get('message') or body}")


def _all_worker_results_ok(resp: dict) -> bool:
    results = resp.get("results") or []
    if not results:
        return False
    return all(r.get("status") == "success" for r in results)
