# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Refresh declared dependency checkouts and import paths on idle servers.

Preflight the entire server cohort, then fetch/check out each server's requested
remote revisions before removing cached modules and re-adding import paths.
A failed git step leaves import paths intact; a later failure can leave earlier
servers updated. This is not an atomic multi-server operation. Do not launch
experiments concurrently with sync.

Removing ``sys.modules`` entries does not update references held by existing
objects. Restart persistent servers/workers after changing their runtime packages.
Unlike ``setup``, sync does not clone missing dependencies or register setup scripts.
"""

from __future__ import annotations

import os
import time
from typing import Optional

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.commands.osmo import wait_for_script
from dex_scale.cluster.commands.setup import _build_git_setup_script
from dex_scale.cluster.config import Dep, ExperimentConfig
from dex_scale.cluster.output import print_status


class _AdHocDepsConfig:
    """Minimal duck-typed stand-in for :class:`ExperimentConfig`.

    Exposes the two attributes/methods :func:`_build_git_setup_script`
    and :func:`run_sync` actually use — ``deps`` and
    ``resolve_dep_path``. Lets ``dex_scale sync --path .../foo`` run
    without forcing the user to write a full ExperimentConfig file
    just to refresh one repo. The ``name`` attribute is purely for
    log labelling.
    """

    def __init__(self, deps: list[Dep], deps_root: str = "/workspace",
                 name: str = "ad_hoc_sync"):
        self.deps = deps
        self.deps_root = deps_root
        self.name = name

    def resolve_dep_path(self, dep: Dep) -> str:
        if os.path.isabs(dep.path):
            return dep.path
        return os.path.join(self.deps_root, dep.path)


def run_sync(
    config,
    servers: list[str],
    *,
    deps_filter: Optional[list[str]] = None,
    branch_override: Optional[str] = None,
    pull: bool = True,
    require_idle: bool = True,
) -> None:
    """Refresh selected dependency checkouts and import paths on every server.

    Args:
        config:           Either an :class:`ExperimentConfig` (full
                          experiment cfg path) or any duck-typed object
                          with ``deps`` and ``resolve_dep_path`` —
                          including the ad-hoc :class:`_AdHocDepsConfig`
                          built by ``dex_scale sync --path ...``.
                          Sync only needs the dep list + ``deps_root``;
                          the rest of ExperimentConfig (tasks, agent,
                          per_node, wandb…) is irrelevant here.
        servers:          Server addresses to sync.
        deps_filter:      Optional list of dep ``path`` strings to limit
                          the sync to. ``None`` means "every dep in
                          ``config.deps``".
        branch_override:  Optional branch name applied to every selected
                          dep. ``None`` keeps each dep on its configured
                          branch.
        pull:             When False, skip the git step (useful when
                          you've already pulled manually or edited
                          files directly inside the container —
                          ``sync`` then just flushes module caches).
        require_idle:     When True (default), refuse to sync any
                          server that has busy workers. Reloading code
                          out from under a running task corrupts it.
                          Set False if you know you're between
                          launches.
    """
    selected_deps = config.deps
    if deps_filter is not None:
        wanted = set(deps_filter)
        selected_deps = [d for d in config.deps if d.path in wanted]

    if not selected_deps:
        print("[sync] No deps to refresh.")
        if deps_filter is not None:
            available = ", ".join(d.path for d in config.deps) or "(none)"
            print(f"       --deps filter matched 0; available: {available}")
        return

    print()
    print(f"=== Syncing {len(selected_deps)} dep(s) "
          f"on {len(servers)} server(s) ===")
    for d in selected_deps:
        target_branch = branch_override or d.branch
        print(f"  • {d.path:30s}  →  {target_branch}")
    if not pull:
        print("  (--no_pull: skipping git step; flushing caches only)")
    print()

    clients = [(server, DexScaleClient(server, timeout=60)) for server in servers]
    # Check the whole cohort before changing any checkout. Loaded rollouts
    # may outlive their orchestrator, so standalone script names are insufficient.
    if require_idle:
        for server, client in clients:
            try:
                state = client.server_state()
            except DexScaleClientError as e:
                raise DexScaleClientError(f"Cannot safely sync: {e}", server) from e
            running = state["running_scripts"]
            busy = state["workers_busy"]
            if running or busy:
                raise DexScaleClientError(
                    f"Cannot sync busy server: {busy} active workers; "
                    f"scripts={running}. Stop the experiment before syncing.", server)

    completed: list[str] = []

    def partial_failure(message: str, server: str) -> DexScaleClientError:
        progress = "; ".join(completed) or "none"
        return DexScaleClientError(
            f"{message}. Completed: {progress}. Failed request outcome may be unknown; "
            "later steps were not attempted. Changes were not rolled back. "
            "Do not launch until sync completes.", server)

    for i, (server, client) in enumerate(clients):
        print(f"[Node {i}] {server}")

        # Fetch and check out the requested remote revision.
        if pull:
            git_script = _build_git_setup_script(
                config,
                deps_filter=deps_filter,
                branch_override=branch_override,
            )
            script_name = f"cluster_sync_{config.name}_{i}_{int(time.time())}"
            try:
                client.run_script(
                    script_path="/bin/bash",
                    args=["-c", git_script],
                    name=script_name,
                    show_output=True,
                    shell=True,
                )
                status = wait_for_script(
                    client, script_name, poll_interval=1.0, max_wait=600.0,
                )
            except (DexScaleClientError, TimeoutError) as e:
                raise partial_failure(f"Git sync failed: {e}", server) from e
            # A failed checkout must not be reported as a successful refresh.
            if status.get("return_code") != 0:
                raise partial_failure(
                    f"Git sync failed on {server} (exit {status.get('return_code')}); "
                    f"see dex_scale server errors {server}", server)
            completed.append(f"{server}: git checkout")
            print_status(f"  Git: \033[32m✓\033[0m {script_name}")

        # Drop cached modules only after git succeeds. A failed fetch must
        # leave the running worker's import paths intact.
        for dep in selected_deps:
            path = config.resolve_dep_path(dep)
            for fn, label in [
                (lambda p: client.workers_remove_path(p, reload_modules=True),
                 "workers"),
                (lambda p: client.remove_path(p, reload_modules=True),
                 "server"),
            ]:
                try:
                    fn(path)
                    completed.append(f"{server}: remove_path({label}) {path}")
                except DexScaleClientError as e:
                    raise partial_failure(f"remove_path({label}) {path} failed: {e}", server) from e
            print(f"  Cleared cached modules under {path}")

        # Re-add paths. workers_add_path defaults to reload_modules=True
        #    which drops any None sentinels + invalidates importlib's
        #    finder cache. The path was removed above, so this add
        #    actually creates a fresh sys.path entry.
        for dep in selected_deps:
            path = config.resolve_dep_path(dep)
            try:
                client.add_path(path)
                completed.append(f"{server}: add_path(server) {path}")
            except DexScaleClientError as e:
                raise partial_failure(f"add_path(server) {path} failed: {e}", server) from e
            try:
                client.workers_add_path(path)
                completed.append(f"{server}: add_path(workers) {path}")
                print(f"  Re-added {path} (server + workers)")
            except DexScaleClientError as e:
                raise partial_failure(f"workers_add_path {path} failed: {e}", server) from e

        print()

    print("=== Sync complete ===")
    print()
    print("Selected repositories and import paths have been refreshed.")
    print("Existing objects still hold references to loaded code. Restart persistent "
          "servers/workers after updating their runtime packages.")
    print()
