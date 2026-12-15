# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""OSMO transport plumbing — submit / refresh / port-forward in one place.

``dex_scale osmo …`` wraps the three steps users run by hand to get a
working cluster connection:

1. ``osmo workflow submit scripts/osmo/dex_server_run.yaml --pool <pool> --set-string image=<image>``
2. ``python scripts/osmo/osmo_port_forward.py refresh``
3. ``python scripts/osmo/osmo_port_forward.py start``

Power users can still drive each step directly via the script — this
module just shells out to it for the cluster-CLI convenience surface.

Why shell out rather than import: ``scripts/osmo/osmo_port_forward.py``
isn't packaged (only ``src/dex_scale`` is on the install path). Keeping
the script as the source of truth + shelling out avoids forcing a
package-layout change, and the script's user-facing output (the
"Started in background (PID: …)" lines) shows up naturally.
"""
from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, List

from pydantic import JsonValue

from dex_scale.cluster.output import print_status
from dex_scale.utils.storage_paths import (
    require_dataset_link,
    require_dataset_target,
    require_relative_path,
    require_single_dir_name,
    require_storage_uri,
)

if TYPE_CHECKING:
    from dex_scale.cluster.client import DexScaleClient


SCRIPT_STATUS_OUTAGE_TIMEOUT_S = 180.0


def _repo_root() -> Path:
    """Walk up from this file to the dex_scale repo root.

    ``cluster/commands/osmo.py`` → ``cluster/`` → ``dex_scale/`` →
    ``src/`` → repo root. Stable as long as the package layout stays
    ``src/dex_scale/...``.
    """
    return Path(__file__).resolve().parents[4]


def _script() -> Path:
    """Absolute path to the OSMO port-forward script."""
    return _repo_root() / "scripts" / "osmo" / "osmo_port_forward.py"


def _run_script(*args: str) -> int:
    """Invoke ``osmo_port_forward.py`` with the given args; return rc."""
    script = _script()
    if not script.is_file():
        print(f"[osmo] error: cannot find {script}", file=sys.stderr)
        return 1
    return subprocess.run([sys.executable, str(script), *args]).returncode


def _capture_script(*args: str) -> tuple[int, str]:
    """Like :func:`_run_script` but return ``(rc, combined output)`` for callers that report it."""
    script = _script()
    if not script.is_file():
        return 1, f"cannot find {script}"
    proc = subprocess.run([sys.executable, str(script), *args], capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


_CONSOLIDATE_STEPS = (
    ("reconcile", ("reconcile", "--fix", "--prune")),
    ("refresh", ("refresh",)),
    ("start", ("start",)),
)


def run_osmo_consolidate() -> dict:
    """Make the registry and tunnels match what is running on OSMO, in one pass.

    ``reconcile --fix --prune`` drops rows whose workflow is gone (the dashboard's
    unreachable servers) and repairs rows that disagree with their tunnel; ``refresh``
    registers running workflows that have no row yet; ``start`` brings up every missing
    tunnel, including ones that died under a running workflow. Each step's output is
    returned so a caller can show what changed. ``ok`` is False when any step failed.
    """
    steps = []
    for name, args in _CONSOLIDATE_STEPS:
        rc, output = _capture_script(*args)
        # reconcile exits 1 while DOWN rows remain; start repairs those, so that rc is not a failure here
        failed = rc != 0 and not (name == "reconcile" and "DOWN" in output)
        steps.append({"name": name, "rc": rc, "output": output, "failed": failed})
        if failed:
            break
    summary = {
        key: sum(line.startswith(tag) for step in steps for line in step["output"].splitlines())
        for key, tag in (("pruned", "GHOST"), ("fixed", "MISMATCH"), ("added", "UNREGISTERED"), ("restarted", "DOWN"))
    }
    return {"ok": not any(s["failed"] for s in steps), "steps": steps, "summary": summary}


def _have(cmd: str) -> bool:
    return shutil.which(cmd) is not None


#: Where an opted-in ``hf-token`` credential is mounted; start_dex_server.sh reads ``token`` there.
HF_TOKEN_MOUNT = "/tmp/hf-token"


def _with_hf_token(workflow: Path) -> Path:
    """A copy of ``workflow`` beside it (its ``localpath`` files resolve the same) that also mounts
    the ``hf-token`` credential on every task: next to each task's ``wandb`` credential."""
    text = workflow.read_text()
    pattern = re.compile(r"^(?P<indent>[ \t]+)wandb: /tmp/wandb\n", re.M)
    if not pattern.search(text):
        raise ValueError(f"{workflow}: --hf_token needs a credentials block naming wandb: /tmp/wandb")
    patched = pattern.sub(lambda m: f"{m[0]}{m['indent']}hf-token: {HF_TOKEN_MOUNT}\n", text)
    with tempfile.NamedTemporaryFile(
        mode="w", prefix=f".{workflow.stem}.hf_token.", suffix=workflow.suffix,
        dir=workflow.parent, delete=False,
    ) as copy:
        copy.write(patched)
    return Path(copy.name)


def run_osmo_submit(
    pool: str,
    workflow: Path | None = None,
    *,
    image: str | None = None,
    num_gpus: int | None = None,
    cpu: int | None = None,
    memory: str | None = None,
    storage: str | None = None,
    name: str | None = None,
    enable_cameras: bool | None = None,
    multinode: bool = False,
    dex_scale_branch: str | None = None,
    hf_token: bool = False,
) -> None:
    """Submit a server workflow that prepares its application workspace.

    Bundled workflows require an explicit runtime image built with
    ``docker/build_rdma_image.sh``. Custom workflows may supply their own image
    default. Unspecified resource settings remain the workflow's defaults.

    Doesn't wait for the server to come up — submission returns as soon
    as OSMO accepts the workflow, but it may take several minutes
    before the dex_server is actually listening (image pull, Isaac
    Sim init, worker pool startup). Run ``dex_scale osmo connect``
    later, once ``osmo workflow list`` shows the workflow as running.

    Args:
        pool:     OSMO pool name.
        workflow: Override the workflow YAML path. Defaults to
                  ``scripts/osmo/dex_server_run.yaml``.
        image: Runtime image accessible to the OSMO workers. Required for the
               bundled workflows; optional for a custom workflow with its own default.
        multinode: Select the bundled eight-server grouped workflow instead.
                   Mutually exclusive with a custom workflow.
        hf_token: Mount the ``hf-token`` OSMO credential on every task, for experiments whose
                  ``asset_trees`` pin ``hf://`` roots (a cold fetch needs it); the submitter
                  must have registered it. Without it the workflow needs no Hugging Face access.
    """
    if dex_scale_branch is not None and (not dex_scale_branch.strip() or dex_scale_branch != dex_scale_branch.strip()):
        raise ValueError("dex_scale_branch must be a non-empty branch without surrounding whitespace")
    if multinode and workflow is not None:
        raise ValueError("multinode and workflow are mutually exclusive")
    if num_gpus is not None and num_gpus < 1:
        raise ValueError("num_gpus must be a positive integer")
    if cpu is not None and cpu < 1:
        raise ValueError("cpu must be a positive integer")
    bundled_workflows = tuple(
        _repo_root() / "scripts" / "osmo" / filename
        for filename in ("dex_server_run.yaml", "dex_server_run_multi.yaml")
    )
    wf = workflow if workflow is not None else bundled_workflows[int(multinode)]
    bundled = wf.resolve() in bundled_workflows
    if (image is None and bundled) or (image is not None and not image.strip()):
        raise ValueError(
            "--image must name your runtime image; build it with docker/build_rdma_image.sh "
            "--base BASE_IMAGE --tag IMAGE (see docker/README.md)"
        )
    if name is not None and not name.startswith("dex_server_run"):
        raise ValueError("name must start with 'dex_server_run' so 'dex_scale osmo connect' can discover it")
    if not _have("osmo"):
        print("[osmo] 'osmo' CLI not found on PATH; install / login first.",
              file=sys.stderr)
        sys.exit(1)
    if not wf.is_file():
        print(f"[osmo] workflow YAML not found: {wf}", file=sys.stderr)
        sys.exit(1)
    print(f"[osmo] submitting {wf.name} to pool '{pool}' ...")
    values = []
    if enable_cameras is not None:
        values.append(f"enable_cameras={int(enable_cameras)}")
    if dex_scale_branch is not None:
        values.append(f"dex_scale_branch={dex_scale_branch}")
    numeric_values = []
    for key, value in (("image", image), ("memory", memory), ("storage", storage)):
        if value is not None:
            values.append(f"{key}={value}")
    if num_gpus is not None:
        numeric_values.append(f"num_gpu={num_gpus}")
        values.append(f"gpu_config={' '.join(f'{gpu}:1' for gpu in range(num_gpus))}")
    if cpu is not None:
        numeric_values.append(f"cpu={cpu}")
    if name is not None:
        values.append(f"workflow_name={name}")
    submitted = _with_hf_token(wf) if hf_token else wf
    command = [
        "osmo", "workflow", "submit", str(submitted), "--pool", pool,
        "--format-type", "json",
    ]
    if numeric_values:
        command.extend(["--set", *numeric_values])
    if values:
        command.extend(["--set-string", *values])
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    finally:
        if submitted != wf:
            submitted.unlink(missing_ok=True)
    if result.stderr:
        print(result.stderr, end="", file=sys.stderr)
    if result.returncode != 0:
        print(result.stdout, end="", file=sys.stderr)
        sys.exit(result.returncode)
    # Some CLI versions return zero for a server-side rejection. Only a
    # returned workflow identity establishes that submission was accepted.
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError:
        print("[osmo] Invalid submission response; outcome is unknown. "
              "Check 'osmo workflow list' before retrying.", file=sys.stderr)
        sys.exit(1)
    if not isinstance(payload, dict):
        print("[osmo] Submission returned no workflow identity; check "
              "'osmo workflow list' before retrying.", file=sys.stderr)
        sys.exit(1)
    if payload.get("code", 0) != 0:
        print(f"[osmo] Submission failed: {payload.get('message', payload)}", file=sys.stderr)
        sys.exit(1)
    workflow_name = payload.get("name")
    if not isinstance(workflow_name, str) or not workflow_name.strip():
        print("[osmo] Submission returned no workflow identity; check "
              "'osmo workflow list' before retrying.", file=sys.stderr)
        sys.exit(1)
    print(f"[osmo] Workflow ID: {workflow_name}")
    if payload.get("overview"):
        print(f"[osmo] Workflow overview: {payload['overview']}")
    for warning in payload.get("warnings", []):
        print(f"[osmo] Warning: {warning}")
    print()
    print("[osmo] Submission accepted. The server takes several minutes "
          "to come up; once 'osmo workflow list' shows it running:")
    print("       dex_scale osmo connect")


def _workflow_args(workflows: List[str] | None) -> List[str]:
    return ["--workflow", *workflows] if workflows else []


def run_osmo_connect(workflows: List[str] | None = None, start: bool = True) -> None:
    """Add running workflows to the server registry, then start their port forwards.

    Registered servers keep their local ports; only new (workflow, task)
    pairs are assigned one, so connecting a new workflow never moves the
    forwards of a fleet that is already training. ``workflows`` limits both
    steps to those names; ``start=False`` stops after updating the registry.
    Requires running OSMO workflows: start new allocations with
    ``dex_scale osmo serve`` and wait for container startup first.
    """
    print("[osmo] refresh: discovering running dex_server workflows ...")
    rc = _run_script("refresh", *_workflow_args(workflows))
    if rc != 0:
        print(f"[osmo] refresh failed (rc={rc}); aborting", file=sys.stderr)
        sys.exit(rc)
    if not start:
        return
    run_osmo_start(workflows)


def run_osmo_start(workflows: List[str] | None = None) -> None:
    """Start port forwards for registered servers without touching the registry."""
    print("[osmo] forward: starting port forwards in background ...")
    rc = _run_script("start", *_workflow_args(workflows))
    if rc != 0:
        print(f"[osmo] start failed (rc={rc})", file=sys.stderr)
        sys.exit(rc)

    # Show the final status so the user has a copy-pasteable summary.
    print()
    _run_script("status")


def run_osmo_reconcile(
    fix: bool = False, prune: bool = False, force_drop: list[str] | None = None,
) -> None:
    """Report where the registry disagrees with the live tunnels; repair with fix / prune."""
    args = ["reconcile"]
    if force_drop:
        args.extend(["--force_drop", *force_drop])
    if fix:
        args.append("--fix")
    if prune:
        args.append("--prune")
    sys.exit(_run_script(*args))


def run_osmo_disconnect() -> None:
    """Stop all running port forwards started by the script."""
    sys.exit(_run_script("stop"))


def run_osmo_status() -> None:
    """Show port-forward status (PIDs, alive/dead, logs)."""
    sys.exit(_run_script("status"))


# ---------------------------------------------------------------------------
# Dataset download — run ``osmo data download`` on already-running servers
# ---------------------------------------------------------------------------

# Keep downloads beside the cloned repositories on the remote container.
DEFAULT_TARGET_PARENT = "/workspace"


#: Runs on the server's own interpreter when submitted as a module script.
DOWNLOAD_RUNNER = "dex_scale.runners.download_osmo_data"


def _link_target(target_dir: str, dataset_name: str, symlink_subpath: str | None) -> str:
    """The downloaded path a consumer symlink points at: the dataset root, or ``symlink_subpath`` inside it."""
    download_root = str(Path(target_dir) / dataset_name)
    if symlink_subpath is not None:
        require_relative_path(symlink_subpath, "symlink_subpath")
        return f"{download_root}/{symlink_subpath}"
    return download_root


def _download_args(dataset_name: str, target_dir: str, links: list[tuple[str, str]], *, uri: str) -> list[str]:
    """Arguments of :data:`DOWNLOAD_RUNNER` for one resumable OSMO 6.4 URI download.

    Args:
        dataset_name: Local directory name beneath ``target_dir``.
        target_dir: Parent directory on the server.
        links: ``(downloaded path, consumer symlink)`` pairs the runner publishes afterwards.
        uri: Storage URI accepted by OSMO 6.4.
    """
    require_single_dir_name(dataset_name, "Dataset name")
    require_storage_uri(uri)
    require_dataset_target(target_dir)
    args = [dataset_name, "--uri", uri, "--target", target_dir]
    for downloaded, link in links:
        require_dataset_link(str(Path(target_dir) / dataset_name), downloaded, link)
        args.extend(["--link", downloaded, link])
    return args


def wait_for_script(
    client: DexScaleClient,
    script_name: str,
    *,
    poll_interval: float = 5.0,
    max_wait: float | None = 1800.0,
    on_progress: Callable[[float, dict[str, JsonValue]], None] | None = None,
) -> dict[str, JsonValue]:
    """Poll a dispatched script until it exits. Returns the final status.

    Args:
        client:        :class:`DexScaleClient` for the server hosting the script.
        script_name:   ``name`` passed to ``run_script``.
        poll_interval: Seconds between polls. 5s default keeps the GIL
                       cost minimal on the dex_server.
        max_wait:      Give up after this many seconds and raise
                       :class:`TimeoutError`. ``None`` allows a healthy download to run
                       indefinitely; consecutive unreachable polls still fail after 180s.
        on_progress:   Optional callback ``(elapsed_seconds, status_dict)
                       -> None`` invoked on each poll. Use for a
                       ``[5s] downloading...`` style readout. Unreachable polls report
                       ``running=None`` and ``unreachable=True``; their outcome is unknown.

    Returns the final status dict — ``{"running": False, "return_code":
    int, ...}``. The caller is expected to check ``return_code`` to
    detect script failure.
    """
    import time as _time

    from dex_scale.cluster.client import DexScaleClientError

    start = _time.monotonic()
    last_reachable = start
    while True:
        try:
            response = client.script_status(script_name)
        except DexScaleClientError as exc:
            if exc.status_code is not None and exc.status_code < 500:
                raise
            # Retry a short outage without claiming the remote process is still running.
            status = {"running": None, "return_code": None, "unreachable": True}
        else:
            if response.get("status") == "error":
                raise DexScaleClientError(str(response.get("message", response)), client.server)
            if "script" in response:
                status = response["script"]
            elif "data" in response:
                status = response["data"]
            else:
                status = response
            if status is None:
                raise DexScaleClientError(f"script {script_name!r} is no longer on the server", client.server)
            if not isinstance(status, dict) or not isinstance(status.get("running"), bool):
                raise DexScaleClientError(f"Invalid status for script {script_name!r}: {status}", client.server)

        now = _time.monotonic()
        elapsed = now - start
        if status.get("unreachable") is not True:
            last_reachable = now
        if on_progress is not None:
            on_progress(elapsed, status)

        if status["running"] is False:
            return status
        if now - last_reachable >= SCRIPT_STATUS_OUTAGE_TIMEOUT_S:
            raise DexScaleClientError(
                f"script {script_name!r} status unreachable for {SCRIPT_STATUS_OUTAGE_TIMEOUT_S:.0f}s; "
                "its outcome is unknown. Restore the server connection and check before retrying: "
                f"{shlex.join(['dex_scale', 'logs', script_name, '--servers', client.server])}",
                client.server,
            )
        if max_wait is not None and elapsed > max_wait:
            state = "status unreachable; its outcome is unknown" if status.get("unreachable") else "still running"
            raise TimeoutError(
                f"script {script_name!r} {state} after {max_wait:.0f}s on {client.server}; "
                f"check before retrying: {shlex.join(['dex_scale', 'logs', script_name, '--servers', client.server])}"
            )
        _time.sleep(poll_interval)


def run_osmo_dataset_download(
    dataset_name: str,
    servers: list[str],
    *,
    uri: str,
    target_dir: str | None = None,
    symlink_link: str | None = None,
    symlink_subpath: str | None = None,
    wait_seconds: float | None = None,
) -> bool:
    """Run ``osmo data download`` on every selected dex_server.

    Args:
        dataset_name:   Local dataset directory name (e.g. ``my-dataset``).
        uri:            Storage URI accepted by OSMO 6.4 (e.g. ``s3://bucket/data/``).
        servers:        List of ``"host:port"`` addresses. **Caller
                        must specify the exact servers** — datasets are
                        not auto-routed because they have to land on
                        the same server that will read them at runtime;
                        the CLI enforces ``--servers`` for the same
                        reason.
        target_dir:     Absolute PARENT directory on the remote. The
                        host creates a ``<dataset_name>/``
                        directory inside this dir, so the dataset itself
                        ends up at ``<target_dir>/<dataset_name>/``.
                        Defaults to ``/workspace``.
        symlink_link:   Optional absolute path (on the remote) where a
                        symlink to the downloaded asset should be
                        created. Mirrors the OSMO yaml's runtime
                        ``ln -sf /osmo/data/input/0/<name>/...`` step.
        symlink_subpath: Sub-path inside the downloaded dataset that the
                        symlink should point at (e.g.
                        ``distillation_assets`` for the dex
                        case). Combined with ``<target_dir>/<dataset_name>``
                        to form the link target. Ignored if
                        ``symlink_link`` is None.
        wait_seconds:   If set, block this long (rough estimate) before
                        returning so the launching shell sees the
                        download finish before the next command runs.
                        ``None`` returns as soon as the script is
                        submitted; check progress via
                        ``dex_scale status`` or the script logs.

    Returns:
        Whether every server confirmed it started its download. A refused or unconfirmed
        submission is reported per server; the wait is skipped when no download may be running.
    """
    from dex_scale.cluster.client import (
        DexScaleClient,
        DexScaleClientError,
        started_process,
        unconfirmed_submission_hint,
    )

    target = DEFAULT_TARGET_PARENT if target_dir is None else target_dir
    download_root = f"{target}/{dataset_name}"
    links: list[tuple[str, str]] = []
    try:
        downloaded = _link_target(target, dataset_name, symlink_subpath)
        if symlink_link is not None:
            links.append((downloaded, symlink_link))
        args = _download_args(dataset_name, target, links, uri=uri)
    except ValueError as exc:
        raise SystemExit(f"Error: {exc}") from exc

    print()
    print(f"=== Downloading {dataset_name!r} on {len(servers)} server(s) ===")
    print(f"    target parent : {target}")
    print(f"    lands at      : {download_root}")
    for sym_target, link in links:
        print(f"    symlink       : {link} -> {sym_target}")
    print()

    started: list[str] = []
    refused: list[str] = []
    unconfirmed: list[str] = []
    for i, server in enumerate(servers):
        client = DexScaleClient(server, timeout=30)
        name = f"osmo_dataset_{dataset_name}_{i}"
        print(f"[Node {i}] {server}")
        try:
            result = client.run_script(script_path=DOWNLOAD_RUNNER, args=args, name=name, show_output=True)
        except DexScaleClientError as e:
            hint = unconfirmed_submission_hint(e, name, server)
            if hint is None:
                print_status(f"  \033[31mRefused:\033[0m {e}")
                refused.append(server)
                continue
            print_status(f"  \033[31mSubmission unconfirmed:\033[0m {e}")
            print(f"  {hint}")
            unconfirmed.append(server)
            continue
        if started_process(result, name) is None:
            print_status(f"  \033[31mNot started:\033[0m {result.get('message', result)}")
            refused.append(server)
        else:
            print(f"  Submitted: {name}")
            started.append(server)

    if wait_seconds and (started or unconfirmed):
        import time as _time
        print(f"\nWaiting {wait_seconds:.0f}s before returning (completion is not verified) ...")
        _time.sleep(wait_seconds)

    print()
    if refused:
        print_status(f"=== \033[31mNot started on {', '.join(refused)}\033[0m ===")
    if unconfirmed:
        print_status(f"=== \033[31mSubmission unconfirmed on {', '.join(unconfirmed)}\033[0m ===")
    if started:
        print(f"=== Download submitted on {', '.join(started)} ===")
    print("Monitor progress with:")
    print("  dex_scale status")
    print(f"  dex_scale logs osmo_dataset_{dataset_name}_<rank>")
    print()
    return not (refused or unconfirmed)
