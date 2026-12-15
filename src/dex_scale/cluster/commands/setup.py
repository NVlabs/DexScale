# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale setup`` — install deps on cluster nodes."""

from __future__ import annotations

import posixpath
import shlex
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from threading import Event

from pydantic import JsonValue

from dex_scale.cluster.client import (
    DexScaleClient,
    DexScaleClientError,
    started_process,
    unconfirmed_submission_hint,
)
from dex_scale.cluster.commands.stop import stop_job
from dex_scale.cluster.config import ExperimentConfig
from dex_scale.cluster.output import print_status

#: ``(client, server, script name, job id)`` of a script a per-server step started.
StartedScript = tuple[DexScaleClient, str, str, str | None]


def _build_git_setup_script(
    config: ExperimentConfig,
    deps_filter: list[str] | None = None,
    branch_override: str | None = None,
) -> str:
    """Build a shell script that performs git operations for *deps*.

    Args:
        config:           Experiment config — used for ``deps_root`` and
                          the full dep list.
        deps_filter:      Optional list of dep ``path`` strings to limit
                          the script to (matches ``Dep.path``). ``None``
                          means "every dep in ``config.deps``".
        branch_override:  Override the branch checked out across **every
                          selected dep**. Useful for ``dex_scale sync
                          --branch <name>``. ``None`` keeps each dep on
                          its configured branch.
    """
    selected = list(config.deps)
    if deps_filter is not None:
        wanted = set(deps_filter)
        selected = [d for d in selected if d.path in wanted]

    lines = ["#!/bin/bash", "set -e", ""]

    # Resolve dependency revisions before changing any working-tree checkout.
    # Deps run in list order under `set -e`, so a branch that no longer exists on its origin used
    # to abort midway with the earlier repos already moved, leaving a half-repinned pod that a
    # `launch --skip_setup` retry would then train on.
    lines.append("DEX_SCALE_MISSING_REFS=")
    lines.append("DEX_SCALE_UNREACHABLE=")
    for i, dep in enumerate(selected):
        full_path = config.resolve_dep_path(dep)
        target_branch = branch_override or dep.branch
        revision = dep.commit or f"refs/remotes/origin/{target_branch}"
        quoted = shlex.quote(full_path)
        rev_q = shlex.quote(revision + "^{commit}")
        lines.append(f"DEX_SCALE_FETCHED_{i}=")
        if dep.repo and dep.commit is not None:
            # ls-remote lists refs, not arbitrary commits. Fetch the object graph
            # without a working-tree checkout so pins can be verified first.
            lines.append(f"if [ ! -d {quoted}/.git ]; then")
            lines.append(f"  mkdir -p {shlex.quote(str(Path(full_path).parent))}")
            lines.append(f"  git clone --no-checkout -- {shlex.quote(dep.repo)} {quoted}")
            lines.append("fi")
        lines.append(f"if [ -d {quoted}/.git ]; then")
        # A fetch that fails is a network or URL fault, reported as such; a fetch that succeeds and
        # still cannot resolve the revision is a dead branch. Either aborts before any checkout.
        lines.append(f"  if git -C {quoted} fetch --prune --quiet origin; then")
        lines.append(f"    DEX_SCALE_FETCHED_{i}=1")
        lines.append(f"    git -C {quoted} rev-parse --verify --quiet {rev_q} >/dev/null \\")
        lines.append(f'      || DEX_SCALE_MISSING_REFS="${{DEX_SCALE_MISSING_REFS}} {full_path}:{revision}"')
        lines.append("  else")
        lines.append(f'    DEX_SCALE_UNREACHABLE="${{DEX_SCALE_UNREACHABLE}} {full_path}"')
        lines.append("  fi")
        if dep.repo and dep.commit is None:
            # Not cloned yet: ask the origin for the branch directly (Dep.repo is the clone URL).
            # `--exit-code` answers 2 for "no such ref" and another nonzero code for an unreachable origin.
            lines.append("else")
            lines.append(f"  if git ls-remote --exit-code --heads {shlex.quote(dep.repo)} {shlex.quote(target_branch)} >/dev/null 2>&1; then :")
            lines.append("  else")
            lines.append("    DEX_SCALE_RC=$?")
            lines.append(f'    if [ "$DEX_SCALE_RC" -eq 2 ]; then DEX_SCALE_MISSING_REFS="${{DEX_SCALE_MISSING_REFS}} {full_path}:{revision}"')
            lines.append(f'    else DEX_SCALE_UNREACHABLE="${{DEX_SCALE_UNREACHABLE}} {dep.repo}"; fi')
            lines.append("  fi")
        lines.append("fi")
    lines.append('if [ -n "$DEX_SCALE_UNREACHABLE" ]; then')
    lines.append('  echo "ERROR: could not reach the origin of these dependencies (network fault or wrong repo URL):" >&2')
    lines.append('  for dep in $DEX_SCALE_UNREACHABLE; do echo "  $dep" >&2; done')
    lines.append('  echo "Nothing was checked out. Re-run setup once the origin answers." >&2')
    lines.append("  exit 1")
    lines.append("fi")
    lines.append('if [ -n "$DEX_SCALE_MISSING_REFS" ]; then')
    lines.append('  echo "ERROR: these dependency revisions do not exist on their origins:" >&2')
    lines.append('  for ref in $DEX_SCALE_MISSING_REFS; do echo "  $ref" >&2; done')
    lines.append('  echo "Nothing was checked out. Repoint the branch in the config (a deleted or'
                 ' renamed branch is the usual cause) and re-run setup." >&2')
    lines.append("  exit 1")
    lines.append("fi")
    lines.append("")

    for i, dep in enumerate(selected):
        full_path = config.resolve_dep_path(dep)
        target_branch = branch_override or dep.branch
        if dep.commit is not None and branch_override is not None:
            raise ValueError(f"{dep.path} pins commit {dep.commit}; remove the pin before overriding its branch")
        lines.append(f'echo "=== Setting up {full_path} ==="')

        # Clone-if-missing: ``Dep.repo`` is the clone URL. When the dep
        # directory doesn't already exist on the remote and we have a
        # URL to clone from, do it here so a brand-new dep can be added
        # via ``dex_scale setup`` without resubmitting the OSMO
        # workflow. Falls back to a clear error when the dir is missing
        # AND no repo URL is configured.
        if dep.repo:
            lines.append(f'if [ ! -d "{full_path}/.git" ]; then')
            lines.append(f'  echo "  cloning {dep.repo} → {full_path}"')
            lines.append(f'  mkdir -p "$(dirname {full_path})"')
            # ``git lfs clone`` matches the pattern in dex_server_run.yaml
            # for the dextrah / dex-rl family; falls back to plain
            # ``git clone`` for repos that don't use LFS.
            lines.append(f'  if command -v git-lfs >/dev/null 2>&1; then')
            lines.append(f'    git lfs clone {dep.repo} {full_path}')
            lines.append(f'  else')
            lines.append(f'    git clone {dep.repo} {full_path}')
            lines.append(f'  fi')
            lines.append(f'fi')
        else:
            # No repo URL → require the directory to already exist.
            # Most likely user error is "running setup locally and
            # deps_root is the OSMO default ``/dex_ws`` instead of
            # the user's actual dev tree." Spell out the four ways out.
            lines.append(f'if [ ! -d "{full_path}/.git" ]; then')
            lines.append(f'  echo "ERROR: {full_path!r} is not a git repo." >&2')
            lines.append(f'  echo "" >&2')
            lines.append(f'  echo "Four ways to fix:" >&2')
            lines.append(f'  echo "  1. (LOCAL DEV) Set DEX_SCALE_DEPS_ROOT to '
                         f'your dev tree:" >&2')
            lines.append(f'  echo "       export DEX_SCALE_DEPS_ROOT=\\$HOME/Development" >&2')
            lines.append(f'  echo "     Every config + dex_scale command then '
                         f'resolves deps to your local tree." >&2')
            lines.append(f'  echo "" >&2')
            lines.append(f'  echo "  2. Override per-launch:" >&2')
            lines.append(f'  echo "       dex_scale setup <cfg> --set deps_root=/path/to/dev" >&2')
            lines.append(f'  echo "" >&2')
            lines.append(f'  echo "  3. Use an absolute Dep.path (bypasses deps_root):" >&2')
            lines.append(f'  echo "       Dep(path={dep.path!r}, ...) -> Dep(path=\\"/abs/path/{dep.path}\\", ...)" >&2')
            lines.append(f'  echo "" >&2')
            lines.append(f'  echo "  4. Let setup clone for you — add a repo URL:" >&2')
            lines.append(f'  echo "       Dep(path={dep.path!r}, repo=\\"https://...\\", ...)" >&2')
            lines.append(f'  exit 1')
            lines.append(f'fi')

        lines.append(f"cd {shlex.quote(full_path)}")
        # The pre-flight already fetched a dep that was cloned before setup; a dep cloned above is fresh.
        lines.append(f'[ -n "$DEX_SCALE_FETCHED_{i}" ] || git fetch --prune origin')
        revision = dep.commit or f"refs/remotes/origin/{target_branch}"
        lines.append(f"DEX_SCALE_REVISION=$(git rev-parse --verify {shlex.quote(revision + '^{commit}')})")
        lines.append(f'CURRENT=$(git rev-parse --abbrev-ref HEAD)')
        lines.append(f'if [ "$CURRENT" != "{target_branch}" ]; then')
        if branch_override is None and dep.commit is None:
            prefix = shlex.quote(f"WARNING: {full_path}: replacing dependency branch ")
            suffix = shlex.quote(
                f" -> {target_branch}. Dep.branch is authoritative during setup; "
                "sync --branch does not persist into later launches. "
                "Update Dep.branch or use launch --skip_setup to keep the current checkout.")
            lines.append(f"  printf '%s%s%s\\n' {prefix} \"$CURRENT\" {suffix} >&2")
        lines.append(f"  git stash -q 2>/dev/null || true")
        lines.append("fi")
        # Pods carry no local commits, so track the remote tip directly: a rebased
        # feature branch diverges from the pod's copy and `git pull` refuses it.
        if dep.commit is not None:
            lines.append('echo "  pinned commit: $DEX_SCALE_REVISION (detached HEAD)"')
            lines.append('git checkout -q --detach "$DEX_SCALE_REVISION"')
        else:
            lines.append(f'git checkout -q -B {shlex.quote(target_branch)} "$DEX_SCALE_REVISION"')
        # The pod boot exports GIT_LFS_SKIP_SMUDGE=1, so a checkout leaves new LFS
        # objects as pointers; one batched pull materializes them (no-op without LFS).
        lines.append("git lfs pull")
        lines.append(f'echo "  branch: $(git rev-parse --abbrev-ref HEAD)"')
        lines.append(f'echo "  commit: $(git rev-parse --short HEAD)"')
        lines.append("")

    lines.append('echo "=== Git setup complete ==="')
    return "\n".join(lines)


def _started_job_identity(process: dict[str, JsonValue], server: str, name: str) -> str | None:
    job_id = process.get("job_id")
    if isinstance(job_id, str) and job_id:
        return job_id
    print_status(
        f"  \033[33m[{server}] {name}: accepted without a job identity; "
        "automatic cleanup unavailable. Inspect or stop it explicitly: "
        f"dex_scale logs {name} --servers {server}. "
        "Update dex-scale and restart the server to enable fenced cleanup.\033[0m"
    )
    return None


def _stop_started_scripts(started: list[StartedScript]) -> None:
    """Stop the jobs a failing per-server step started, reporting each.

    The server reaps descendants even after the parent exits. Never stop a later job that reused
    the name, or a legacy submission without an identity. Unreadable status still permits a fenced
    stop; unconfirmed cleanup is reported without replacing the original setup failure.

    Args:
        started: Every script the step started.
    """

    def stop_server(scripts: list[StartedScript]) -> None:
        for client, server, name, job_id in scripts:
            if job_id is None:
                print(f"  [{server}] {name}: cleanup unconfirmed; no job identity, left running")
                continue
            parent_exited = False
            try:
                response = client.script_status(name)
            except DexScaleClientError as exc:
                print(f"  [{server}] {name}: status unreadable ({exc}); stopping it")
            else:
                # ``GET /scripts/<name>`` answers 200 with ``script: null`` once the name is gone, and
                # 200 with an error envelope and no ``script`` when the server fails to read it.
                if "script" not in response:
                    print(f"  [{server}] {name}: status unreadable ({response.get('message', response)}); stopping it")
                elif response["script"] is None:
                    print(f"  [{server}] {name}: no longer on the server")
                    continue
                elif response["script"].get("job_id") != job_id:
                    print(f"  [{server}] {name}: now another job's name; left alone")
                    continue
                elif not response["script"]["running"]:
                    parent_exited = True
            confirmed, detail = stop_job(client, server, name, job_id)
            if confirmed:
                notes = []
                if parent_exited:
                    notes.append("parent had exited")
                if detail:
                    notes.append(detail)
                print(f"  [{server}] {name}: stopped" + (f" ({'; '.join(notes)})" if notes else ""))
            else:
                print_status(
                    f"  \033[31m[{server}] {name}: stop unconfirmed ({detail}); "
                    f"inspect: dex_scale logs {name} --servers {server}\033[0m"
                )

    by_server: dict[str, list[StartedScript]] = {}
    for script in started:
        by_server.setdefault(script[1], []).append(script)
    # Each request is bounded, but a lost server must not postpone every other server's cleanup.
    with ThreadPoolExecutor(max_workers=max(1, len(by_server))) as pool:
        futures = [pool.submit(stop_server, scripts) for scripts in by_server.values()]
        for future in as_completed(futures):
            future.result()


def _require_started_job(status: dict[str, JsonValue], script: StartedScript) -> None:
    """Refuse a final status that belongs to a later job reusing the script's name.

    Raises:
        DexScaleClientError: the server now reports another job under that name.
    """
    _, server, name, job_id = script
    if job_id is not None and status.get("job_id") != job_id:
        raise DexScaleClientError(f"{name} now belongs to job {status.get('job_id')}; the result of {job_id} is unknown", server)


@contextmanager
def _stopping_started_on_failure() -> Iterator[list[StartedScript]]:
    """Track the scripts a per-server step starts; leaving by any exception, Ctrl-C included, stops them.

    Yields:
        The list the step appends each started script to, as soon as its server accepts it.
    """
    started: list[StartedScript] = []
    try:
        yield started
    except BaseException:
        _stop_started_scripts(started)
        raise


def _await_started(started: list[StartedScript], await_one: Callable[[StartedScript, Event], None]) -> None:
    """Wait for every started script concurrently; the first failure cancels the other waits and propagates.

    Args:
        started: The scripts to wait for.
        await_one: Waits for one script and raises on its failure. The event requests cancellation
            so a failed node need not wait for a slow sibling.
    """
    cancelled = Event()
    pool = ThreadPoolExecutor(max_workers=max(1, len(started)))
    try:
        futures = [pool.submit(await_one, script, cancelled) for script in started]
        for future in as_completed(futures):
            future.result()
    finally:
        cancelled.set()
        pool.shutdown(wait=False, cancel_futures=True)


def _provision_osmo_datasets(
    config: ExperimentConfig, servers: list[str],
) -> None:
    """Download every declared OSMO dataset on the supplied servers.

    Submit destinations sequentially, then monitor them concurrently without an elapsed-time limit
    while status remains reachable. Setup invokes this separately for each server in order.
    A failed download or submission stops accepted siblings by job identity. Declarations
    sharing a destination share one download, which publishes all their symlinks.

    Raises:
        ValueError: two declarations give one destination different URIs.
        DexScaleClientError: a server refused a download, or a download
            failed or timed out, naming its script.
    """
    from dex_scale.cluster.commands.osmo import DOWNLOAD_RUNNER, _download_args, _link_target, wait_for_script

    datasets = config.all_osmo_datasets()
    if not datasets:
        return

    # Two runners downloading into one directory would race on its transfer and markers. Targets are
    # absolute and free of "..", so normalizing only merges spellings of one directory.
    destinations: dict[tuple[str, str], tuple[str, list[tuple[str, str]]]] = {}
    for ds in datasets:
        target = posixpath.normpath(ds.target)
        uri, links = destinations.setdefault((target, ds.name), (ds.uri, []))
        if uri != ds.uri:
            raise ValueError(f"OSMO dataset {target}/{ds.name} is declared with two sources: {uri} and {ds.uri}")
        if ds.symlink_to:
            sym_target = _link_target(target, ds.name, ds.symlink_subpath)
            if (sym_target, ds.symlink_to) not in links:
                links.append((sym_target, ds.symlink_to))

    print(f"  OSMO datasets: {len(datasets)} declared "
          f"({', '.join(d.name for d in datasets)})")
    print(f"  OSMO datasets: dispatching {len(servers) * len(destinations)} downloads "
          f"({len(destinations)} destination(s) × {len(servers)} server(s))")

    with _stopping_started_on_failure() as started:
        for i, server in enumerate(servers):
            client = DexScaleClient(server, timeout=60)
            for j, ((target, name), (uri, links)) in enumerate(destinations.items()):
                # Distinct names let each destination run while later submissions are dispatched.
                script_name = f"osmo_dataset_{name}_{i * 1000 + j}"
                try:
                    result = client.run_script(
                        script_path=DOWNLOAD_RUNNER,
                        args=_download_args(name, target, links, uri=uri),
                        name=script_name,
                        show_output=True,
                    )
                except DexScaleClientError as e:
                    hint = unconfirmed_submission_hint(e, script_name, server)
                    if hint is None:
                        raise
                    raise DexScaleClientError(
                        f"OSMO dataset {name}: submission of {script_name} unconfirmed ({e}); {hint}",
                        server, status_code=e.status_code, payload=e.payload,
                    ) from e
                process = started_process(result, script_name)
                if process is None:
                    raise DexScaleClientError(
                        f"OSMO dataset {name} download was not started: {result.get('message', result)}",
                        server,
                    )
                started.append((client, server, script_name, _started_job_identity(process, server, script_name)))
                # Dataset scripts have distinct names from the training run's log.
                print(f"  ↳ [{server}] script: {script_name}  "
                      f"(tail with: dex_scale logs {script_name} --servers {server})")

        print("  OSMO datasets: waiting for download commands (large datasets may take minutes; "
              "each invocation checks and resumes existing files)...")

        def await_download(script: StartedScript, cancelled: Event) -> None:
            client, server, script_name, _ = script
            # Rate-limit log requests while keeping a long transfer visible.
            _last = [0.0]

            def _on_progress(elapsed: float, status: dict[str, JsonValue]) -> None:
                if cancelled.is_set():
                    raise InterruptedError("OSMO dataset monitoring cancelled")
                if elapsed - _last[0] < 15.0:
                    return
                _last[0] = elapsed
                if status.get("unreachable") is True:
                    print(f"  ↳ [{server}] {script_name}  {int(elapsed):4d}s  status unreachable; outcome unknown")
                    return
                tail = "<no output yet>"
                try:
                    resp = client.script_logs(script_name, tail=1, stream="stdout")
                    lines = resp.get("lines", [])
                    if lines:
                        tail = lines[-1].strip()[:100]
                except DexScaleClientError:
                    pass
                print(f"  ↳ [{server}] {script_name}  {int(elapsed):4d}s  {tail}")

            try:
                status = wait_for_script(client, script_name, max_wait=None, on_progress=_on_progress)
            except TimeoutError as e:
                raise DexScaleClientError(str(e), server) from e
            _require_started_job(status, script)
            if status.get("return_code") != 0:
                raise DexScaleClientError(
                    f"OSMO dataset download {script_name!r} failed (exit code {status.get('return_code')}); "
                    f"inspect: dex_scale logs {script_name} --servers {server}",
                    server,
                )
            print(f"  [{server}] {script_name}: download command finished; review its transfer report: "
                  f"dex_scale logs {script_name} --servers {server}")

        _await_started(started, await_download)


#: A cold fetch of a large tree set can take tens of minutes; a cached one returns at once.
ASSET_FETCH_TIMEOUT_S = 4 * 3600.0


def fetch_asset_trees(config: ExperimentConfig, servers: list[str], run_name: str) -> None:
    """Fetch every ``config.asset_trees`` root into each server's asset cache; a cached tree is a no-op.

    ``dex_scale launch`` runs this on every launch, ``--skip_setup`` included, as one
    :mod:`dex_scale.runners.fetch_asset_trees` script per server, named after the launch's
    ``run_name``. Every server's script is submitted before any is awaited, so servers and trees
    fill concurrently. A refused submission, a failed or timed-out fetch, or an interrupt stops
    the fetches still running (a stopped fetch never names a partial generation).

    Raises:
        DexScaleClientError: a server refused the script, or a fetch failed or timed out, naming
            its script.
    """
    from dex_scale.cluster.commands.osmo import wait_for_script

    if not config.asset_trees:
        return
    from dex_scale.utils.asset_trees import asset_tree_fetch_context

    roots = sorted(set(config.asset_trees.values()))
    context = "; ".join(
        f"{name}: {root} ({asset_tree_fetch_context(root)})"
        for name, root in sorted(config.asset_trees.items())
    )

    def await_fetch(script: StartedScript, cancelled: Event) -> None:
        client, server, script_name, _ = script

        def check_cancelled(elapsed: float, status: dict[str, JsonValue]) -> None:
            if cancelled.is_set():
                raise InterruptedError("Asset fetch monitoring cancelled")

        try:
            status = wait_for_script(
                client, script_name, max_wait=ASSET_FETCH_TIMEOUT_S, on_progress=check_cancelled
            )
        except TimeoutError as e:
            raise DexScaleClientError(f"{e}; {context}", server) from e
        _require_started_job(status, script)
        if status.get("return_code") != 0:
            raise DexScaleClientError(
                f"asset tree fetch failed (exit code {status.get('return_code')}); {context}; "
                f"inspect: dex_scale logs {script_name} --servers {server}",
                server,
            )

    with _stopping_started_on_failure() as started:
        for index, server in enumerate(servers):
            client = DexScaleClient(server, timeout=60)
            script_name = f"asset_trees_{run_name}_{index}"
            print(f"[{server}] Asset trees: {', '.join(sorted(config.asset_trees))}  (script {script_name})")
            try:
                result = client.run_script(
                    script_path="dex_scale.runners.fetch_asset_trees", args=roots, name=script_name
                )
            except DexScaleClientError as exc:
                raise DexScaleClientError(
                    f"asset tree fetch submission failed: {exc}; {context}",
                    server, status_code=exc.status_code, payload=exc.payload,
                ) from exc
            process = started_process(result, script_name)
            if process is None:
                raise DexScaleClientError(
                    f"asset tree fetch was not started: {result.get('message', result)}; {context}", server
                )
            started.append((client, server, script_name, _started_job_identity(process, server, script_name)))
        _await_started(started, await_fetch)


def run_setup(config: ExperimentConfig, servers: list[str], reload: bool = False, *, strict_paths: bool = False) -> None:
    """Install (or re-install) deps on each server.

    Always:
      1. ``git fetch / checkout <branch> / pull`` for every dep on every
         server (via :meth:`DexScaleClient.run_script`).
      2. ``add_path`` (server's sys.path).
      3. ``workers_add_path`` (each worker's sys.path).

    When ``reload=True``, also drops the **currently-cached** modules
    from server + worker ``sys.modules`` before re-adding the path:

      0a. ``remove_path(path, reload_modules=True)`` — server side
      0b. ``workers_remove_path(path, reload_modules=True)`` — workers
      ... then steps 1-3 as normal.

    Use ``reload=True`` whenever you've changed code in a dep and want
    the new version picked up without restarting the worker pool. Use
    the default ``reload=False`` for fresh setup (the modules haven't
    been imported yet, so there's nothing to drop).
    """
    from dex_scale.cluster.commands.osmo import wait_for_script

    print()
    label = "Re-syncing" if reload else "Setting up"
    print(f"=== {label} {config.name} on {len(servers)} node(s) ===")
    # Show resolved deps_root so the user catches a wrong root
    # immediately rather than after the first git error. Most useful
    # for local-dev sanity-checking against $DEX_SCALE_DEPS_ROOT.
    print(f"  deps_root: {config.deps_root}")
    if config.all_osmo_datasets():
        print(f"  datasets : {len(config.all_osmo_datasets())} declared")
    print()

    for i, server in enumerate(servers):
        client = DexScaleClient(server, timeout=60)
        print(f"[Node {i}] {server}")

        # 0. Reload mode: drop cached modules first so the post-pull
        #    code is what gets imported. ``workers_remove_path`` removes
        #    *path* from sys.path AND pops every sys.modules entry whose
        #    ``__file__`` lives under that path, when reload_modules=
        #    True. Without this step, ``git pull`` updates disk but the
        #    in-process Python state keeps the old code.
        if reload:
            for dep in config.deps:
                path = config.resolve_dep_path(dep)
                try:
                    client.workers_remove_path(path, reload_modules=True)
                    print(f"  Reload: cleared cached modules under {path} (workers)")
                except DexScaleClientError as e:
                    print_status(f"  Reload: \033[33mremove_path failed for workers — "
                          f"falling through. {e}\033[0m")
                try:
                    # Server-side: use ``remove_path`` (not workers_*) — it
                    # operates on the dex_server process's sys.modules.
                    client.remove_path(path, reload_modules=True)
                    print(f"  Reload: cleared cached modules under {path} (server)")
                except DexScaleClientError as e:
                    print_status(f"  Reload: \033[33mremove_path failed for server — "
                          f"falling through. {e}\033[0m")

        # 1. Git operations (run shell script on remote)
        if config.deps:
            print("  Git: checking out branches...")
            git_script = _build_git_setup_script(config)

            script_name = f"cluster_setup_{config.name}_{i}"
            print(f"  Git: script {script_name}")
            try:
                result = client.run_script(
                    script_path="/bin/bash",
                    args=["-c", git_script],
                    name=script_name,
                    show_output=True,
                    shell=True,  # /bin/bash isn't a .sh path; force shell mode
                )
                if started_process(result, script_name) is None:
                    raise DexScaleClientError(f"Git setup was not started: {result.get('message', result)}", server)
                # Paths and training must not race unfinished git operations. A failed wait leaves the
                # script to finish: stopping it mid-checkout would leave the pod half re-pinned.
                status = wait_for_script(client, script_name, poll_interval=1.0)
                if status.get("return_code") != 0:
                    raise DexScaleClientError(
                        f"Git setup {script_name!r} failed (exit code {status.get('return_code')})",
                        server,
                    )
            except (DexScaleClientError, TimeoutError) as e:
                print_status(f"  Git: \033[31mFailed\033[0m — {e}")
                print(f"  Inspect: dex_scale logs {script_name} --servers {server}")
                if isinstance(e, TimeoutError):
                    raise DexScaleClientError(str(e), server) from e
                raise
            print("  Git: completed")

        # Submit this server's datasets before waiting for them together; setup advances to the
        # next server only after this one's downloads and path registration finish.
        _provision_osmo_datasets(config, [server])

        # 2. Add paths to server and workers. ``workers_add_path`` defaults
        #    to ``reload_modules=True`` (drops None sentinels + invalidates
        #    importlib finder cache) so the re-add picks up the fresh code.
        for dep in config.deps:
            path = config.resolve_dep_path(dep)

            try:
                result = client.add_path(path)
                if strict_paths and result.get("status") != "success":
                    raise DexScaleClientError(f"Failed to add server path {path}: {result}", server)
                print(f"  Path: added {path} to server")
            except DexScaleClientError as e:
                print_status(f"  Path: \033[31mFailed add_path {path}\033[0m — {e}")
                if strict_paths:
                    raise

            try:
                result = client.workers_add_path(path)
                if strict_paths and (
                    result.get("status") != "success" or any(
                        row.get("status") != "success" or row.get("response", {}).get("status") == "error"
                        for row in result.get("results", [])
                    )
                ):
                    raise DexScaleClientError(f"Failed to add worker path {path}: {result}", server)
                print(f"  Path: added {path} to workers")
            except DexScaleClientError as e:
                print_status(f"  Path: \033[31mFailed workers_add_path {path}\033[0m — {e}")
                if strict_paths:
                    raise

        # Note: rollout_setup_scripts are NOT submitted to workers here.
        # The orchestrator handles this automatically via --rollout_setup_script
        # before each rollout starts. This avoids queuing setup scripts behind
        # already-running rollouts on busy workers.

        print()

    print(f"=== {'Re-sync' if reload else 'Setup'} complete ===")
    print()
