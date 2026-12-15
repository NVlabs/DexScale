# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale server`` — operate a single DexScaleServer over its HTTP API.

Cluster-wide views live in ``dex_scale status`` / ``pool``; this group is the
per-server toolbox: health, raw state, the scripts it is running, their
errors, ad-hoc script runs, sys.path management and OSMO file transfer.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.commands.logs import filter_gym_noise
from dex_scale.cluster.helpers import osmo_config_path, osmo_entry_for_server
from dex_scale.cluster.output import print_status
from dex_scale.utils.storage_paths import require_single_dir_name, require_storage_uri

# Where a dex_server started by the OSMO workflow YAMLs writes its logs.
REMOTE_LOGS_ROOT = "/workspace/dex_scale/logs"
DEFAULT_CHECKPOINT_NAME = "dextrah_lstm.pth"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="server_command", required=True, metavar="<action>")

    def verb(name: str, help_text: str, **kwargs) -> argparse.ArgumentParser:
        sp = sub.add_parser(name, help=help_text, **kwargs)
        sp.add_argument("server", metavar="HOST:PORT", help="DexScaleServer address, e.g. localhost:9000.")
        return sp

    verb("status", "Health plus a worker-pool summary.")
    verb("state", "Full server state as JSON (deps, active jobs, workers).")
    verb("lifecycle", "Loaded/on-disk revision, boot identity and restart readiness.")
    sp = verb("restart", "Reload an idle server and its workers using the original serve arguments.")
    sp.add_argument("--branch", help="Fetch this DexScale branch from origin and restart at its exact commit.")
    sp.add_argument("--timeout", type=float, default=300, help="Seconds to wait for replacement readiness.")
    sp.add_argument("--expected_revision", help="Require this full revision; defaults to the fetched branch commit or current checkout.")
    sp = verb("scripts", "List running / finished scripts, or one script's detail.")
    sp.add_argument("name", nargs="?", help="Script name for detail view.")
    verb("errors", "Failed scripts with their stderr tails, plus rollout errors.")
    sp = verb("run", "Run a script or module as a standalone process on the server.",
              usage="%(prog)s HOST:PORT SCRIPT [--name NAME] [--env KEY=VALUE] [--cwd CWD] "
                    "[--no_output] [-- SCRIPT_ARGS ...]")
    sp.add_argument("script", help="Path on the server, or a dotted module (dex_scale.runners.…).")
    _add_run_options(sp)
    sp.add_argument("args", nargs=argparse.REMAINDER,
                    help="Everything after the script: run options, then '--', then the "
                         "script's own arguments.")
    verb("discover", "List the workers this server manages.")
    verb("discover_ip", "OSMO-internal IP of the server's pod (DDP master_addr).")
    sp = verb("add_path", "Add a directory to the server's sys.path.")
    sp.add_argument("path")
    sp = verb("remove_path", "Remove a directory from the server's sys.path.")
    sp.add_argument("path")
    verb("list_paths", "Show the server's sys.path.")
    sp = verb("workers_add_path", "Add a directory to every worker's sys.path.")
    sp.add_argument("path")
    sp = verb("workers_remove_path", "Remove a directory from every worker's sys.path.")
    sp.add_argument("path")
    sp = verb("submit_to_workers", "Queue a script on every worker of this server (e.g. a task-registration script).")
    sp.add_argument("script", help="Script path on the server.")
    sp.add_argument("args", nargs=argparse.REMAINDER, help="Arguments for the script; put them after '--'.")
    sp = verb("rsync", "Copy a local path into the server's OSMO pod (osmo workflow rsync).")
    sp.add_argument("local_path")
    sp.add_argument("remote_path")
    sp = verb("checkpoint_pull", "Pull a checkpoint out of the server's OSMO pod.")
    sp.add_argument("experiment", help="Experiment name under logs/experiments on the pod.")
    sp.add_argument("local_dir", nargs="?", default=None,
                    help="Destination directory (default: logs/experiments/<experiment>/nn).")
    sp.add_argument("--checkpoint_name", default=DEFAULT_CHECKPOINT_NAME,
                    help=f"File under <experiment>/nn/ (default: {DEFAULT_CHECKPOINT_NAME}).")
    sp.add_argument("--checkpoint_path", default=None,
                    help=f"Explicit remote file; relative paths resolve under {REMOTE_LOGS_ROOT}.")
    sp.add_argument("--uri", required=True,
                    help="Storage URI (e.g. s3://bucket/prefix) the pod uploads to and this "
                         "host downloads from; each pull retains its own sub-prefix. "
                         "Use a storage lifecycle rule to expire these transfer objects.")


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--name", default=None, help="Process name (default: script stem).")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                        help="Environment variable for the process (repeatable).")
    parser.add_argument("--cwd", default=None, help="Working directory on the server.")
    parser.add_argument("--no_output", action="store_true",
                        help="Don't inherit the server's stdout/stderr.")


def _split_run_args(args: argparse.Namespace) -> tuple[argparse.Namespace, list[str]]:
    """Apply run options written after the script; return (options, script_args).

    argparse hands every token after the ``script`` positional to the
    remainder, so ``dex_scale server run H mod --name x -- --task T`` arrives
    with ``--name x`` inside ``args``. Tokens before ``--`` are run options,
    tokens after it belong to the script.
    """
    rest = list(args.args)
    if "--" in rest:
        idx = rest.index("--")
        option_tokens, script_args = rest[:idx], rest[idx + 1:]
    else:
        option_tokens, script_args = [], rest
    opts = argparse.ArgumentParser(prog="dex_scale server run", add_help=False)
    _add_run_options(opts)
    parsed = opts.parse_args(option_tokens)
    parsed.name = parsed.name or args.name
    parsed.env = list(args.env) + list(parsed.env)
    parsed.cwd = parsed.cwd or args.cwd
    parsed.no_output = parsed.no_output or args.no_output
    return parsed, script_args


def _print_json(data: dict) -> None:
    print(json.dumps(data, indent=2, sort_keys=True))


def _parse_env(pairs: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"Error: --env expects KEY=VALUE, got {pair!r}")
        key, value = pair.split("=", 1)
        env[key] = value
    return env


def run_status(client: DexScaleClient) -> int:
    health = client.health()
    print(f"{client.server}: {health.get('status', '?')}")
    pool = client.pool_status()
    for gpu_id, gpu in sorted(pool.get("pools", {}).items()):
        workers = gpu.get("workers", [])
        ready = sum(1 for w in workers if w.get("status") in ("idle", "busy"))
        print(f"  GPU {gpu_id}: {ready}/{gpu.get('desired_count', len(workers))} workers ready")
        for w in workers:
            print(f"    pid={w.get('pid')} port={w.get('port')} status={w.get('status')}")
    return 0


def run_restart(client: DexScaleClient, timeout: float, expected_revision: str | None, branch: str | None = None) -> int:
    """Submit once and wait for a new boot of the requested build."""
    if timeout <= 0:
        raise DexScaleClientError("--timeout must be positive", client.server)
    before = client.server_lifecycle()
    if not before["restart_supported"]:
        raise DexScaleClientError("Restart requires the dex_scale serve owner", client.server)
    revision = expected_revision if branch else expected_revision or before["disk_revision"]
    if not revision and not branch:
        raise DexScaleClientError("Cannot verify the server checkout revision", client.server)
    operation_id = str(uuid4())
    print(f"Restart operation: {operation_id}", flush=True)
    deadline = time.monotonic() + timeout
    try:
        if branch:
            accepted = client.server_restart(operation_id, revision, branch=branch)
            revision = accepted["target_revision"]
        else:
            client.server_restart(operation_id, revision)
    except DexScaleClientError as exc:
        if exc.status_code is not None and 400 <= exc.status_code < 500:
            raise
        # A lost response cannot establish whether the restart was accepted.
        print(f"{exc}; checking operation status without resubmitting", file=sys.stderr)
    while time.monotonic() < deadline:
        try:
            state = client.server_lifecycle()
        except DexScaleClientError:
            time.sleep(min(1, max(0, deadline - time.monotonic())))
            continue
        if branch and state["operation_id"] == operation_id and revision is None:
            revision = state["target_revision"]
        if state["instance"] != before["instance"]:
            if state["operation_id"] != operation_id:
                raise DexScaleClientError("Server was replaced by a different operation", client.server)
            if not revision or state["revision"] != revision:
                raise DexScaleClientError(f"Replacement loaded {state['revision']}, expected {revision}", client.server)
            if state["ready"]:
                print(f"✓ Server and workers ready at {revision}")
                return 0
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise DexScaleClientError(
        f"Restart {operation_id} was not confirmed within {timeout:g}s; "
        f"inspect dex_scale server lifecycle {client.server} and server logs before retrying",
        client.server,
    )


def run_scripts(client: DexScaleClient, name: str | None) -> int:
    if name:
        _print_json(client.script_status(name))
        return 0
    scripts = client.list_scripts().get("scripts", [])
    if not scripts:
        print("No scripts.")
        return 0
    for s in scripts:
        rc = s.get("return_code")
        state = "running" if rc is None else f"exited {rc}"
        print(f"  {s['name']:40s} pid={s.get('pid', '?'):<8} {state}")
    return 0


def run_errors(client: DexScaleClient) -> int:
    found = False
    scripts = client.list_scripts().get("scripts", [])
    failed = [s for s in scripts if s.get("return_code") not in (None, 0)]
    if failed:
        found = True
        print_status("\033[31mFailed server scripts:\033[0m")
        for s in failed:
            print(f"  ✗ {s['name']} (exit code: {s['return_code']})")
            detail = client.script_status(s["name"]).get("script", {})
            error = detail.get("error")
            if error:
                print_status(f"\n\033[33m--- {s['name']} stderr ---\033[0m")
                for line in filter_gym_noise(error.splitlines())[-20:]:
                    print(line)
    state = client.server_state()
    for job in state.get("active_jobs", []):
        bad = [r for r in job.get("rollouts", []) if r.get("error")]
        if not bad:
            continue
        found = True
        print_status(f"\n\033[31mFailed rollouts ({job.get('name', '?')}):\033[0m")
        for r in bad:
            print(f"  ✗ Rollout {r.get('worker_id')} [{r.get('task')}] on {r.get('gpu')}")
            for line in r["error"].strip().splitlines()[-5:]:
                print(f"    {line}")
    if not found:
        print_status("\033[32m✓ No errors found\033[0m")
    return 0


def run_run(client: DexScaleClient, args: argparse.Namespace) -> int:
    opts, script_args = _split_run_args(args)
    result = client.run_script(
        script_path=args.script,
        args=script_args,
        name=opts.name,
        env=_parse_env(opts.env) or None,
        cwd=opts.cwd,
        show_output=not opts.no_output,
    )
    print(f"✓ Started {result.get('name', args.script)} (pid {result.get('pid', '?')})")
    return 0


def run_discover(client: DexScaleClient) -> int:
    workers = client.discover_workers().get("workers", [])
    if not workers:
        print("No workers.")
        return 0
    for w in workers:
        print(f"  pid={w.get('pid'):<8} port={w.get('port'):<6} gpu={w.get('gpu_pool')} "
              f"status={w.get('status')}")
    return 0


def run_discover_ip(client: DexScaleClient) -> int:
    ip = client.discover_ip()
    print(ip)
    print(f"Use as DDP master: --master_addr {ip} --master_port 8910", file=sys.stderr)
    return 0


def _osmo_workflow(server: str) -> tuple[str, str]:
    entry = osmo_entry_for_server(server)
    if entry is None:
        config = osmo_config_path()
        raise SystemExit(
            f"Error: no OSMO workflow for {server} in "
            f"{config or 'scripts/osmo/osmo_dex_servers.json'}. "
            "Run 'dex_scale osmo connect' first.")
    if not shutil.which("osmo"):
        raise SystemExit("Error: 'osmo' CLI not found.")
    return entry["workflow_name"], entry["task_name"]


def run_rsync(server: str, local_path: str, remote_path: str) -> int:
    """Upload ``local_path`` into the pod at ``remote_path``.

    The OSMO rsync receiver is rooted at ``/osmo/run/workspace``; paths outside it
    fail with ``OpenRoot``. ``remote_path`` is a directory: rsync places
    ``local_path`` inside it, so pass the destination directory, not the file.
    """
    workflow, task = _osmo_workflow(server)
    print(f"Syncing {local_path} → {workflow}/{task}:{remote_path}")
    rc = subprocess.run(
        ["osmo", "workflow", "rsync", "upload", workflow, task, f"{local_path}:{remote_path}"],
    ).returncode
    print("✓ Sync complete" if rc == 0 else "✗ Sync failed")
    return rc


def _osmo_exec(workflow: str, task: str, entry: str) -> str:
    """Run ``entry`` in the pod; ``osmo workflow exec`` needs a PTY to start."""
    argv = ["osmo", "workflow", "exec", workflow, task, "--entry", entry]
    if shutil.which("script"):
        argv = ["script", "-q", "-c", " ".join(_shell_quote(a) for a in argv), "/dev/null"]
    proc = subprocess.run(argv, capture_output=True, text=True)
    return (proc.stdout + proc.stderr).replace("\r", "")


def _shell_quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def run_checkpoint_pull(server: str, args: argparse.Namespace) -> int:
    try:
        # The experiment names one sub-prefix of the transfer URI, which must stay unique per pull.
        require_single_dir_name(args.experiment, "Experiment (under logs/experiments)")
        require_storage_uri(args.uri)
    except ValueError as e:
        raise SystemExit(f"Error: {e}") from e
    workflow, task = _osmo_workflow(server)
    if args.checkpoint_path:
        remote_file = args.checkpoint_path
        if not remote_file.startswith("/"):
            remote_file = f"{REMOTE_LOGS_ROOT}/{remote_file}"
        checkpoint_name = Path(remote_file).name
    else:
        checkpoint_name = args.checkpoint_name
        remote_file = f"{REMOTE_LOGS_ROOT}/experiments/{args.experiment}/nn/{checkpoint_name}"
    local_dir = Path(args.local_dir or f"logs/experiments/{args.experiment}/nn")
    local_dir.mkdir(parents=True, exist_ok=True)
    local_file = local_dir / checkpoint_name

    # ``osmo workflow exec`` has no file transfer, so the pod uploads the file
    # to storage and we download it here. A fresh prefix per pull keeps an
    # earlier pull's object from being picked up as this one.
    transfer_uri = f"{args.uri.rstrip('/')}/{args.experiment}/{uuid4().hex}/"
    print(f"Pulling {workflow}/{task}:{remote_file} → {local_file} via {transfer_uri}")
    print("Uploaded transfer objects remain in storage; use a lifecycle rule on the --uri prefix to expire them.")

    snippet = (
        f"set -euo pipefail; if [ ! -s {_shell_quote(remote_file)} ]; then echo __CKPT_MISSING__; exit 3; fi; "
        f"osmo data upload {_shell_quote(transfer_uri)} {_shell_quote(remote_file)}; "
        f"echo __UPLOAD_OK__"
    )
    output = _osmo_exec(workflow, task, f"/bin/bash -lc {_shell_quote(snippet)}")
    if "__CKPT_MISSING__" in output:
        print(f"✗ Remote checkpoint missing: {remote_file}")
        return 1
    if "__UPLOAD_OK__" not in output:
        print("✗ Remote upload failed")
        print(output[:2000])
        return 1

    with tempfile.TemporaryDirectory(prefix="dex_ckpt_") as tmp:
        rc = subprocess.run(["osmo", "data", "download", transfer_uri, tmp]).returncode
        if rc != 0:
            print("✗ Local download failed")
            return rc
        candidates = sorted(Path(tmp).rglob(checkpoint_name))
        if not candidates:
            print(f"✗ {checkpoint_name} not found in the download")
            return 1
        shutil.copy2(candidates[-1], local_file)
    print(f"✓ Checkpoint saved to {local_file}")
    return 0


def run(args: argparse.Namespace) -> int:
    server = args.server
    cmd = args.server_command
    if cmd == "rsync":
        return run_rsync(server, args.local_path, args.remote_path)
    if cmd == "checkpoint_pull":
        return run_checkpoint_pull(server, args)

    client = DexScaleClient(server, timeout=30)
    try:
        if cmd == "restart":
            return run_restart(client, args.timeout, args.expected_revision, args.branch)
        if cmd == "lifecycle":
            _print_json(client.server_lifecycle())
            return 0
        if cmd == "status":
            return run_status(client)
        if cmd == "state":
            _print_json(client.server_state())
            return 0
        if cmd == "scripts":
            return run_scripts(client, args.name)
        if cmd == "errors":
            return run_errors(client)
        if cmd == "run":
            return run_run(client, args)
        if cmd == "discover":
            return run_discover(client)
        if cmd == "discover_ip":
            return run_discover_ip(client)
        if cmd == "add_path":
            _print_json(client.add_path(args.path))
            return 0
        if cmd == "remove_path":
            _print_json(client.remove_path(args.path))
            return 0
        if cmd == "list_paths":
            for path in client.list_paths().get("paths", []):
                print(path)
            return 0
        if cmd == "workers_add_path":
            _print_json(client.workers_add_path(args.path))
            return 0
        if cmd == "workers_remove_path":
            _print_json(client.workers_remove_path(args.path))
            return 0
        if cmd == "submit_to_workers":
            script_args = list(args.args)
            if script_args and script_args[0] == "--":
                script_args = script_args[1:]
            results = client.submit_to_workers(args.script, script_args)
            for r in results:
                print(f"  worker port {r['port']}: {r.get('status')} {r.get('error', '')}")
            return 0 if all(r.get("status") == 200 for r in results) else 1
    except DexScaleClientError as e:
        print(f"✗ {e}")
        return 1
    raise ValueError(f"unknown server command {cmd!r}")
