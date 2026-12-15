#!/usr/bin/env python3
"""
OSMO Port Forward & Server Manager

Manages port forwarding and remote execution for DexScaleServers on OSMO cluster.
Configuration is stored in osmo_dex_servers.json (auto-updated by 'refresh').

Run from the dex_scale repo root:

    python scripts/osmo/osmo_port_forward.py refresh [--workflow NAME ...]  # Add running workflows to the registry (existing ports are kept)
    python scripts/osmo/osmo_port_forward.py start [--workflow NAME ...]    # Start port forwards in background
    python scripts/osmo/osmo_port_forward.py reconcile [--fix] [--prune]    # Registry vs live tunnels: mismatch / unregistered / ghost / down
    python scripts/osmo/osmo_port_forward.py stop                     # Stop all port forwards
    python scripts/osmo/osmo_port_forward.py status                   # Check status of port forwards
    python scripts/osmo/osmo_port_forward.py ips                      # Get internal IPs of all servers
    python scripts/osmo/osmo_port_forward.py exec <server> <command>  # Run command on a server

Typical workflow:
    1. dex_scale osmo serve --pool <pool-name> --image <your-runtime-image>
    2. python scripts/osmo/osmo_port_forward.py refresh   # Auto-update osmo_dex_servers.json
    3. python scripts/osmo/osmo_port_forward.py start     # Port forward all servers
    4. dex_scale server status localhost:8000                          # Verify
    5. dex_scale server discover_ip localhost:8000                     # Get internal IP for DDP

Note: osmo workflow port-forward runs as a blocking process that maintains
      the connection. This script runs them in the background and tracks PIDs.
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

from dex_scale.utils.osmo_registry import registry_lock, registry_path

# Seconds to wait for ``osmo workflow port-forward`` to bind to its
# local port. The osmo CLI takes ~1–2s to authenticate + set up the
# SSH-like tunnel before it opens the local listener. 8s is generous
# enough to handle a slow auth round-trip without making startup
# feel sluggish.
_BIND_WAIT_SECONDS = 8.0


def _is_listening(port: int) -> bool:
    """Return True if a local TCP listener is accepting on ``port``.

    Uses ``connect_ex`` rather than parsing ``ss``/``lsof`` so it works
    without those tools and doesn't require root. A 0 return code from
    ``connect_ex`` on ``127.0.0.1:<port>`` means the kernel accepted
    the SYN → something's listening.

    Timeout is 1.0s — generous for localhost but needed because the
    osmo CLI's local accept queue occasionally takes >200ms to admit a
    new connection (probably because the upstream OSMO tunnel multiplexes
    through a single goroutine). A tighter 200ms timeout produced false
    negatives that broke the "PID alive but not bound → restart" check.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.0)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


_PENDING = "pending"


def _bind_state(pid: int, port: int, log_file: Path) -> str | None:
    """One non-blocking look at a tunnel: ``None`` = bound, ``_PENDING`` =
    still coming up, anything else = the failure to report."""
    # ``os.kill(pid, 0)`` raises ProcessLookupError when the pid is gone.
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        # osmo prints "Address already in use" / auth failures /
        # task-not-found before exiting; surface that line.
        tail = _log_tail_signal(log_file)
        return f"process exited before binding ({tail})" if tail else "process exited before binding"
    try:
        if _owns_listener(pid, port):
            return None
        if _is_listening(port):
            # Binding can finish between the process scan and the TCP probe.
            if _owns_listener(pid, port):
                return None
            return f"localhost:{port} is occupied by another process"
    except psutil.AccessDenied:
        return f"cannot verify listener ownership for PID {pid}"
    return _PENDING


def _timeout_message(log_file: Path, timeout: float) -> str:
    # Still alive but not bound — tunnel stuck in auth or the remote task
    # isn't accepting yet. Surface anything in the log.
    tail = _log_tail_signal(log_file)
    return f"timed out after {timeout:.0f}s ({tail})" if tail else f"timed out after {timeout:.0f}s"


def _wait_for_bind(pid: int, port: int, log_file: Path, timeout: float = _BIND_WAIT_SECONDS) -> str | None:
    """Poll for ``port`` to enter LISTEN state while ``pid`` is alive.

    Returns ``None`` on success, or a short error string on failure
    (process exited / timed out / address-in-use detected in the log).
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = _bind_state(pid, port, log_file)
        if state != _PENDING:
            return state
        time.sleep(0.15)
    return _timeout_message(log_file, timeout)


def _wait_for_binds(
    pending: dict[str, tuple[int, int, Path]], timeout: float = _BIND_WAIT_SECONDS
) -> dict[str, str | None]:
    """Wait for every tunnel in ``pending`` (name → (pid, port, log)) at once.

    The tunnels were all spawned before this call, so one shared deadline
    bounds the whole start at ``timeout`` instead of ``timeout`` per tunnel.
    Returns name → ``None`` (bound) or the failure string.
    """
    results: dict[str, str | None] = {}
    deadline = time.monotonic() + timeout
    while pending and time.monotonic() < deadline:
        for name, (pid, port, log_file) in list(pending.items()):
            state = _bind_state(pid, port, log_file)
            if state != _PENDING:
                results[name] = state
                del pending[name]
        if pending:
            time.sleep(0.15)
    for name, (_pid, _port, log_file) in pending.items():
        results[name] = _timeout_message(log_file, timeout)
    return results


def _tunnel_serves(port: int, timeout: float = 10.0) -> bool:
    """True if the DexScaleServer behind the local tunnel answers ``/health``.

    False means health is unknown, not that the forwarder is broken. An
    upstream gateway failure or slow request cannot justify killing it.
    """
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def _owns_listener(pid: int, port: int) -> bool:
    """Include the CLI's child: packaged OSMO runs through a bootloader."""
    try:
        process = psutil.Process(pid)
        processes = [process, *process.children(recursive=True)]
        return any(
            conn.status == psutil.CONN_LISTEN
            and conn.laddr.port == port
            and conn.laddr.ip in ("127.0.0.1", "0.0.0.0", "::1", "::")
            for owner in processes
            for conn in owner.connections(kind="tcp")
        )
    except psutil.NoSuchProcess:
        return False


def _forward_command(server: dict[str, str | int]) -> list[str]:
    return [
        "osmo",
        "workflow",
        "port-forward",
        "--port",
        f"{server['local_port']}:{server['remote_port']}",
        str(server["workflow_name"]),
        str(server["task_name"]),
    ]


def _matches_forward(pid: int, command: list[str] | None = None) -> bool:
    argv = psutil.Process(pid).cmdline()
    if not argv or Path(argv[0]).name not in ("osmo", "osmo-cli"):
        return False
    if argv[1:3] != ["workflow", "port-forward"]:
        return False
    return command is None or argv[1:] == command[1:]


def _log_tail_signal(log_file: Path, max_chars: int = 200) -> str | None:
    """Return the last meaningful error line from the log, or None.

    Looks for known osmo failure patterns first (Address already in
    use, auth errors, task not found) and falls back to the last
    non-blank line. Bounded length so error messages stay one-line.
    """
    if not log_file.exists():
        return None
    try:
        text = log_file.read_text(errors="replace")
    except OSError:
        return None
    if not text.strip():
        return None
    patterns = ["Address already in use", "Authentication", "Permission denied", "not found", "Forbidden", "Error"]
    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        if any(p in line for p in patterns):
            return line[:max_chars]
    # Fallback: last non-blank line.
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line:
            return line[:max_chars]
    return None


def _invocation() -> str:
    """Return ``python <path>`` for invoking this script from the user's cwd.

    Falls back to an absolute path if the script doesn't sit under the
    current working directory (e.g. running from someone else's
    checkout). The point is that every "Next:" / "Run …" hint we
    print can be copy-pasted verbatim.
    """
    script = Path(__file__).resolve()
    try:
        rel = script.relative_to(Path.cwd().resolve())
        return f"python {rel}"
    except ValueError:
        return f"python {script}"


def get_pid_dir():
    """Get directory for storing PID files."""
    pid_dir = Path.home() / ".osmo_port_forwards"
    pid_dir.mkdir(exist_ok=True)
    return pid_dir


def _write_config(path: Path, servers: list[dict]) -> None:
    """Publish complete JSON; failed serialization must preserve the registry."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as staging:
        staging_path = Path(staging.name)
        try:
            if path.exists():
                os.fchmod(staging.fileno(), path.stat().st_mode & 0o777)
            json.dump({"dex_servers": servers}, staging, indent=2)
            staging.write("\n")
            staging.flush()
            os.fsync(staging.fileno())
            os.replace(staging_path, path)
        finally:
            staging_path.unlink(missing_ok=True)


def load_config(config_path=None):
    """Load DexScaleServer configuration from JSON file."""
    config_file = registry_path() if config_path is None else Path(config_path)
    if not config_file.exists():
        print(f"Error: Config file not found: {config_file}")
        print("Discover your workflows: python scripts/osmo/osmo_port_forward.py refresh")
        sys.exit(1)

    with open(config_file, "r") as f:
        config = json.load(f)

    return config.get("dex_servers", [])


def start_port_forwards(servers, daemon=True) -> int:
    """
    Start port forwards for all configured servers.

    Args:
        servers: List of server configurations
        daemon: If True, run in background and return. If False, run in foreground.

    Returns:
        Zero when every configured forward started, one on any failure.
    """
    pid_dir = get_pid_dir()

    print(f"Starting {len(servers)} port forward(s)...\n")

    started = []
    existing = []
    # Daemon tunnels spawned this run, verified together after the loop so
    # the bind wait is paid once for the whole set rather than per tunnel.
    pending: dict[str, tuple[int, int, Path]] = {}
    pid_files: dict[str, Path] = {}

    for server in servers:
        name = server["name"]
        workflow = server["workflow_name"]
        local_port = server["local_port"]
        remote_port = server["remote_port"]
        cmd = _forward_command(server)

        # A stale PID can belong to another process, and refresh can change
        # the requested port. Verify identity before reuse or termination.
        pid_file = pid_dir / f"{name}.pid"
        if pid_file.exists():
            try:
                with open(pid_file) as f:
                    old_pid = int(f.read().strip())
                if not _matches_forward(old_pid, cmd):
                    print(f"[{name}] Refusing PID {old_pid}: it does not match the requested tunnel")
                    continue
                if _owns_listener(old_pid, local_port):
                    existing.append((name, old_pid, local_port))
                    continue
                else:
                    print(f"[{name}] PID {old_pid} alive but not listening; restarting")
                # Kill the half-dead process so the new spawn can claim the port.
                try:
                    os.kill(old_pid, signal.SIGTERM)
                    # Give it a beat to release the socket.
                    time.sleep(0.5)
                except ProcessLookupError:
                    pass
                pid_file.unlink()
            except (ProcessLookupError, psutil.NoSuchProcess, ValueError):
                pid_file.unlink(missing_ok=True)
            except (OSError, psutil.AccessDenied) as error:
                print(f"[{name}] Cannot verify tracked tunnel: {error}")
                continue

        if _is_listening(local_port):
            print(f"[{name}] Refusing occupied localhost:{local_port}; stop its listener or choose another local port")
            continue

        print(f"[{name}] localhost:{local_port} -> {workflow}:{remote_port}")
        print(f"  Command: {' '.join(cmd)}")

        try:
            # Start in background with output redirected to log file
            log_file = pid_dir / f"{name}.log"

            if daemon:
                # Fully detached background process
                with open(log_file, "w") as log:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,  # Detach from terminal
                        cwd=str(Path.home()),
                    )

                # Save PID
                with open(pid_file, "w") as f:
                    f.write(str(proc.pid))
                print(f"  spawned (PID: {proc.pid}), verifying bind below\n")
                pending[name] = (proc.pid, local_port, log_file)
                pid_files[name] = pid_file
            else:
                # Foreground - will be handled by signal handler
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                started.append((name, proc.pid, local_port))
                print(f"  ✓ Started (PID: {proc.pid})\n")

        except Exception as e:
            print(f"  ✗ Error: {e}\n")

    if existing:
        # Probe independently: a gateway flap must not cost N serial timeouts.
        with ThreadPoolExecutor(max_workers=min(32, len(existing))) as executor:
            health = executor.map(_tunnel_serves, (port for _, _, port in existing))
            for (name, pid, port), healthy in zip(existing, health):
                if healthy:
                    print(f"[{name}] Already running (PID: {pid})")
                    started.append((name, pid, port))
                else:
                    print(
                        f"[{name}] Health unknown: PID {pid} still owns localhost:{port}; "
                        "leaving it running. Retry after the gateway recovers.",
                        file=sys.stderr,
                    )

    if pending:
        # ``Popen`` returns as soon as ``execve`` succeeds — long before
        # osmo's local listener is bound. Without this check a failed bind
        # ("Address already in use", task not ready, auth error) shows as
        # ✓ Started here but ✗ unreachable in ``dex_scale status``.
        spawned = dict(pending)
        for name, err in _wait_for_binds(pending).items():
            pid, local_port, log_file = spawned[name]
            if err is None:
                print(f"  ✓ [{name}] listening on localhost:{local_port} (PID: {pid})")
                started.append((name, pid, local_port))
                continue
            print(f"  ✗ [{name}] {err}")
            print(f"    Log: {log_file}")
            # Don't leave a zombie behind or a stale PID file that
            # ``status`` would lie about.
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            pid_files[name].unlink(missing_ok=True)
        print()

    if not started:
        print("No port forwards confirmed healthy; existing tunnels were preserved")
        return 1

    if daemon:
        print("=" * 60)
        print("Port forwards started in background")
        print("=" * 60)
        print()
        for name, pid, port in started:
            print(f"{name}: http://localhost:{port} (PID: {pid})")
        print()
        print(f"Run '{_invocation()} status' to check status")
        print(f"Run '{_invocation()} stop' to stop all")
    else:
        # Foreground mode - keep running and handle Ctrl+C
        print("=" * 60)
        print("Port forwards running. Press Ctrl+C to stop all.")
        print("=" * 60)
        print()
        for name, pid, port in started:
            print(f"{name}: http://localhost:{port}")
        print()

        def signal_handler(sig, frame):
            print("\n\nStopping all port forwards...")
            for name, pid, _ in started:
                try:
                    os.kill(pid, signal.SIGTERM)
                    print(f"[{name}] Stopped")
                except:
                    pass
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)

        # Keep running
        try:
            while True:
                signal.pause()
        except:
            pass

    if len(started) != len(servers):
        print(f"Only {len(started)}/{len(servers)} port forwards started", file=sys.stderr)
        return 1
    return 0


def _find_orphan_port_forwards(tracked_pids: set) -> list[tuple[int, str]]:
    """Return (pid, cmdline) for any ``osmo workflow port-forward``
    processes that aren't in ``tracked_pids``.

    Orphans accumulate when a previous session deleted PID files
    without killing the underlying processes (e.g. a JSON refresh
    that renamed entries, or a script crash). They squat on local
    ports and break ``--force`` -less ``start`` of new tunnels with
    "Address already in use".

    Uses ``pgrep -af`` for portability across Linux distros without
    parsing ``/proc`` ourselves. If ``pgrep`` is unavailable, returns
    an empty list rather than failing — the caller treats orphan
    cleanup as best-effort.
    """
    try:
        result = subprocess.run(
            ["pgrep", "-af", "osmo workflow port-forward"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []
    orphans = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        # pgrep -af format: "<pid> <full command>"
        head, _, cmdline = line.partition(" ")
        try:
            pid = int(head)
        except ValueError:
            continue
        if pid in tracked_pids:
            continue
        orphans.append((pid, cmdline))
    return orphans


def stop_port_forwards(force: bool = False):
    """Stop all tracked port-forward processes.

    Args:
        force: If True, also sweep any untracked
            ``osmo workflow port-forward`` processes (orphans from
            prior sessions that the script lost track of). Default
            False to keep behavior conservative — users running other
            osmo port-forwards on the side shouldn't have them killed
            unless they opt in.
    """
    pid_dir = get_pid_dir()

    print("Stopping all OSMO port forwards...\n")

    pid_files = list(pid_dir.glob("*.pid"))

    if not pid_files and not force:
        print("No port forwards tracked")
        print("(For orphans from prior sessions, re-run with --force, or: pkill -f 'osmo workflow port-forward')")
        return

    stopped = 0
    tracked_pids: set = set()
    for pid_file in pid_files:
        name = pid_file.stem
        try:
            with open(pid_file) as f:
                pid = int(f.read().strip())
            tracked_pids.add(pid)

            # PID files outlive processes; a recycled PID must not kill a job.
            try:
                if not _matches_forward(pid):
                    print(f"[{name}] Refusing PID {pid}: it is not an OSMO port forward")
                    continue
                os.kill(pid, signal.SIGTERM)
                print(f"[{name}] Stopped (PID: {pid})")
                stopped += 1
            except (ProcessLookupError, psutil.NoSuchProcess):
                print(f"[{name}] Already stopped")
            except (PermissionError, psutil.AccessDenied) as error:
                print(f"[{name}] Cannot verify or stop PID {pid}: {error}")
                continue

            # Remove PID file
            pid_file.unlink()

        except (ValueError, FileNotFoundError) as e:
            print(f"[{name}] Error: {e}")

    # Orphan sweep — processes that no PID file tracks. Opt-in to
    # avoid killing osmo port-forwards the user might be running
    # outside this script.
    if force:
        orphans = _find_orphan_port_forwards(tracked_pids)
        for pid, cmdline in orphans:
            try:
                if not _matches_forward(pid):
                    continue
                os.kill(pid, signal.SIGTERM)
                print(f"[orphan PID {pid}] Stopped — {cmdline}")
                stopped += 1
            except (ProcessLookupError, psutil.NoSuchProcess):
                pass
            except (PermissionError, psutil.AccessDenied) as error:
                print(f"[orphan PID {pid}] Cannot verify or stop: {error}")

    print(f"\nStopped {stopped} port forward(s)")


def show_status():
    """Show status of all port forwards."""
    pid_dir = get_pid_dir()

    # Load config to get all configured servers
    config_path = registry_path()

    try:
        with open(config_path) as f:
            config = json.load(f)
        servers = config.get("dex_servers", [])
    except FileNotFoundError:
        print("Config file not found, showing tracked PIDs only\n")
        servers = []

    print("=" * 60)
    print("OSMO Port Forward Status")
    print("=" * 60)
    print()

    running = 0
    stopped = 0

    if servers:
        for server in servers:
            name = server["name"]
            pid_file = pid_dir / f"{name}.pid"
            log_file = pid_dir / f"{name}.log"

            print(f"[{name}]")
            print(f"  Workflow: {server['workflow_name']}")
            print(f"  Local Port: {server['local_port']}")

            if pid_file.exists():
                try:
                    with open(pid_file) as f:
                        pid = int(f.read().strip())

                    try:
                        if _matches_forward(pid, _forward_command(server)) and _owns_listener(
                            pid, server["local_port"]
                        ):
                            print(f"  Status: ✓ Running (PID: {pid})")
                            print(f"  URL: http://localhost:{server['local_port']}")
                            running += 1
                        else:
                            print(f"  Status: ✗ Tunnel not verified (PID: {pid})")
                            stopped += 1
                    except (OSError, psutil.Error):
                        print(f"  Status: ✗ Unavailable (PID: {pid})")
                        stopped += 1

                except (ValueError, FileNotFoundError):
                    print(f"  Status: ✗ Error reading PID")
                    stopped += 1
            else:
                print(f"  Status: ✗ Not started")
                stopped += 1

            if log_file.exists():
                print(f"  Log: {log_file}")

            print()
    else:
        # Just show tracked PIDs
        pid_files = list(pid_dir.glob("*.pid"))
        for pid_file in pid_files:
            name = pid_file.stem
            print(f"[{name}]")
            try:
                with open(pid_file) as f:
                    pid = int(f.read().strip())
                try:
                    if _matches_forward(pid):
                        print(f"  Status: Process alive (PID: {pid}); no mapping to verify its listener")
                    else:
                        print(f"  Status: ✗ PID {pid} is not an OSMO port forward")
                    stopped += 1
                except (OSError, psutil.Error):
                    print(f"  Status: ✗ Stopped")
                    stopped += 1
            except:
                print(f"  Status: ✗ Error")
                stopped += 1
            print()

    print(f"Summary: {running} running, {stopped} stopped")


def exec_on_server(server_name, command):
    """Execute a command on an osmo server via osmo workflow exec."""
    config_path = registry_path()
    servers = load_config(str(config_path))

    # Find server by name or index
    server = None
    for s in servers:
        if s["name"] == server_name or s["workflow_name"] == server_name:
            server = s
            break
    # Try numeric index
    if server is None:
        try:
            idx = int(server_name)
            if 0 <= idx < len(servers):
                server = servers[idx]
        except ValueError:
            pass

    if server is None:
        print(f"Error: Server '{server_name}' not found")
        print(f"Available servers: {', '.join(s['name'] for s in servers)}")
        sys.exit(1)

    workflow = server["workflow_name"]
    task = server["task_name"]
    cmd = ["osmo", "workflow", "exec", workflow, task, "--entry", command]
    print(f"[{server['name']}] Executing on {workflow}/{task}: {command}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout.strip())
    if result.stderr:
        print(result.stderr.strip(), file=sys.stderr)
    return result.returncode


def get_server_ips():
    """Get internal IP addresses of all configured servers."""
    config_path = registry_path()
    servers = load_config(str(config_path))

    print("=" * 60)
    print("OSMO Server Internal IPs")
    print("=" * 60)
    print()
    for server in servers:
        workflow = server["workflow_name"]
        task = server["task_name"]
        cmd = ["osmo", "workflow", "exec", workflow, task, "--entry", "hostname -i"]
        result = subprocess.run(cmd, capture_output=True, text=True)
        ip = result.stdout.strip() if result.returncode == 0 else "ERROR"
        print(f"  [{server['name']}] {workflow}: {ip}")
    print()


_WORKFLOW_NAME_PREFIX = "dex_server_run"


def _workflow_id(name: str) -> str:
    """Reduce a full workflow name to a stable, unique short id.

    OSMO names submitted workflows ``<template>-<N>``. Templates we
    use here all share the ``dex_server_run`` prefix:

      - ``dex_server_run-159``        → ``159``
      - ``dex_server_run_rdma-3``     → ``rdma-3``
      - ``dex_server_run_multi-3``    → ``multi-3``

    The auto-id alone (``3``) collides across templates; including the
    template suffix keeps entry names unambiguous so ``dex-server-3_0``
    can never refer to two different workflows. Earlier versions of
    this function returned just the trailing integer and silently
    overwrote PID files when two templates produced the same ID.

    Falls back to the full name when the prefix doesn't match — e.g.
    a future template named differently still gets a unique entry.
    """
    if name.startswith(_WORKFLOW_NAME_PREFIX):
        rest = name[len(_WORKFLOW_NAME_PREFIX) :].lstrip("-_")
        return rest or name
    return name


def _task_index(task_name: str) -> int:
    """Extract the ``_<N>`` index from a multi-task workflow task name.

    Multi-task workflow yaml names tasks ``dex-server_0``,
    ``dex-server_1``, … (see ``dex_server_run_multi.yaml``). The
    underscore-N convention is what lets us recover workflow grouping
    from the port-forward name later. Single-task workflows
    (``run-dex-server``) get task index 0.
    """
    base, _, suffix = task_name.rpartition("_")
    if base and suffix.isdigit():
        return int(suffix)
    return 0


def _query_workflow(workflow_name: str) -> dict:
    """Query one workflow without depending on the paginated discovery list."""
    cmd = ["osmo", "workflow", "query", workflow_name, "--format-type", "json"]
    last_error = "no output"
    for attempt in range(3):
        if attempt:
            time.sleep(2)
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        except (subprocess.TimeoutExpired, OSError) as error:
            last_error = str(error)
            continue
        if result.returncode != 0 or not result.stdout.strip():
            last_error = (result.stderr or result.stdout).strip()[:200] or f"rc={result.returncode}"
            continue
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as error:
            last_error = f"unparseable JSON: {error}"
            continue
        if isinstance(data, dict) and "status" in data:
            return data
        last_error = "query returned no workflow status"
    raise RuntimeError(f"could not query '{workflow_name}' (osmo workflow query: {last_error})")


def _list_workflow_tasks(workflow_name: str) -> list[str]:
    """Enumerate running server tasks; a failed query must not guess a topology."""
    data = _query_workflow(workflow_name)
    if data["status"] != "RUNNING":
        return []
    return _dex_server_tasks(data)


def _dex_server_tasks(query: dict) -> list[str]:
    """Running dex-server task names from a ``workflow query`` payload."""
    entries = list(query.get("tasks") or [])
    for group in query.get("groups") or []:
        entries.extend(group.get("tasks") or [])
    names = []
    for task in entries:
        if not isinstance(task, dict):
            continue
        name = task.get("name")
        if name and (name == "run-dex-server" or name.startswith("dex-server")):
            if task.get("status") == "RUNNING":
                names.append(name)
            else:
                print(f"Not registered: {name}: {task.get('status', 'UNKNOWN')}")
    return names


def _running_workflows(workflow_prefix: str) -> list[dict]:
    """Read a bounded running snapshot without paging a changing result set."""
    cmd = [
        "osmo",
        "workflow",
        "list",
        "--name",
        workflow_prefix,
        "--status",
        "RUNNING",
        "--format-type",
        "json",
        "--count",
        "1000",
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"OSMO workflow discovery failed: {error}") from error
    if result.returncode != 0:
        raise RuntimeError(f"Error querying osmo: {result.stderr}")
    try:
        workflows = json.loads(result.stdout)["workflows"]
    except (json.JSONDecodeError, KeyError) as error:
        raise RuntimeError(f"Invalid workflow list: {result.stdout[:200]}") from error
    if len(workflows) >= 1000:
        raise RuntimeError("OSMO workflow list reached its 1000-row limit; narrow the prefix; registry unchanged")
    return [wf for wf in workflows if wf["status"] == "RUNNING"]


def _next_free_port(used: set[int], start: int) -> int:
    port = start
    while port in used or _is_listening(port):
        port += 1
        if port > 65535:
            raise RuntimeError("No free local port remains for OSMO forwarding")
    return port


def refresh_config(
    workflow_prefix="dex_server_run",
    remote_port=9000,
    base_local_port=8000,
    workflows: list[str] | None = None,
    config_path: Path | None = None,
):
    """Discover running osmo workflows and add their tasks to osmo_dex_servers.json.

    Each running workflow may host multiple dex_server tasks (see
    ``dex_server_run_multi.yaml``). We enumerate tasks per workflow and
    emit one port-forward entry per task, named ``dex-server-<wf-id>_<task-idx>``
    so downstream tooling can tell which forwarded ports belong to the same
    OSMO workflow without re-querying osmo.

    Entries already in the file keep their local ports: a live fleet's forwards
    must not move because a new workflow appeared, and the pods behind those
    ports keep running whatever the registry says. Only (workflow, task) pairs
    not yet listed get a port, the first free one at or above ``base_local_port``.
    Entries whose workflow has stopped are left in place (pruning is a separate,
    explicit action). ``workflows`` restricts discovery to those names.
    """
    if config_path is None:
        config_path = registry_path()
    config_path = Path(config_path)

    print(f"Discovering running '{workflow_prefix}' workflows...")
    tasks_by_workflow: dict[str, list[str]] = {}
    try:
        if workflows:
            selected = []
            for name in dict.fromkeys(workflows):
                details = _query_workflow(name)
                if details["status"] != "RUNNING":
                    raise RuntimeError(f"Workflow '{name}' is {details['status']}, not RUNNING")
                selected.append({**details, "name": name})
                tasks_by_workflow[name] = _dex_server_tasks(details)
        else:
            selected = _running_workflows(workflow_prefix)
            if not selected:
                raise RuntimeError(f"No running workflows found matching '{workflow_prefix}'")
            # Enumerate every workflow before publishing a partial registry.
            for workflow in selected:
                tasks_by_workflow[workflow["name"]] = _list_workflow_tasks(workflow["name"])
        for workflow in selected:
            if not tasks_by_workflow[workflow["name"]]:
                print(f"Skipping {workflow['name']}: no RUNNING dex-server tasks")
    except RuntimeError as error:
        print(f"Error: {error}\nLeaving {config_path} untouched.", file=sys.stderr)
        sys.exit(1)

    with registry_lock(config_path):
        existing = load_config(str(config_path)) if config_path.exists() else []
        known = {(s["workflow_name"], s["task_name"]) for s in existing}
        used_ports = {int(s["local_port"]) for s in existing}

        added = []
        for wf in selected:
            wf_name = wf["name"]
            wf_id = _workflow_id(wf_name)
            # Sort by task index so dex-server_0 comes before dex-server_1
            # regardless of the query's ordering.
            for task in sorted(tasks_by_workflow[wf_name], key=_task_index):
                if (wf_name, task) in known:
                    continue
                port = _next_free_port(used_ports, base_local_port)
                used_ports.add(port)
                added.append(
                    {
                        "name": f"dex-server-{wf_id}_{_task_index(task)}",
                        "workflow_name": wf_name,
                        "task_name": task,
                        "local_port": port,
                        "remote_port": remote_port,
                        "description": f"Auto-discovered ({wf.get('pool', 'unknown')})",
                    }
                )

        servers = existing + added
        _write_config(Path(config_path), servers)

    print(f"\nUpdated {config_path}: {len(existing)} kept, {len(added)} added:")
    for s in added:
        print(f"  [{s['name']}] {s['workflow_name']}/{s['task_name']} -> localhost:{s['local_port']}")
    print(f"\nNext: {_invocation()} start")


def live_forwards() -> list[dict]:
    """One entry per running ``osmo workflow port-forward`` process on this machine.

    The tunnels are the ground truth for which pod answers on a local port; the
    registry can only describe them.
    """
    forwards = []
    for proc in psutil.process_iter(["pid", "cmdline"]):
        argv = proc.info["cmdline"] or []
        if not argv or Path(argv[0]).name not in ("osmo", "osmo-cli") or argv[1:3] != ["workflow", "port-forward"]:
            continue
        if "--port" not in argv or len(argv) < argv.index("--port") + 4:
            continue
        ports = argv[argv.index("--port") + 1]
        local_port, _, remote_port = ports.partition(":")
        workflow_name, task_name = argv[argv.index("--port") + 2 : argv.index("--port") + 4]
        if not _owns_listener(proc.info["pid"], int(local_port)):
            continue
        forwards.append(
            {
                "pid": proc.info["pid"],
                "workflow_name": workflow_name,
                "task_name": task_name,
                "local_port": int(local_port),
                "remote_port": int(remote_port),
            }
        )
    return sorted(forwards, key=lambda f: f["local_port"])


def _entry_for_forward(forward: dict) -> dict:
    return {
        "name": f"dex-server-{_workflow_id(forward['workflow_name'])}_{_task_index(forward['task_name'])}",
        "workflow_name": forward["workflow_name"],
        "task_name": forward["task_name"],
        "local_port": forward["local_port"],
        "remote_port": forward["remote_port"],
        "description": "Reconciled from a live port-forward",
    }


def _workflow_stopped(workflow_name: str) -> bool:
    """Confirm termination before pruning; list results are paginated/filtered."""
    try:
        status = str(_query_workflow(workflow_name)["status"]).upper()
    except (RuntimeError, OSError, ValueError) as error:
        print(f"Cannot verify workflow {workflow_name}; retaining registry row: {error}", file=sys.stderr)
        return False
    # OSMO composes terminal states (FAILED_CANCELED, ...); anything past RUNNING/PENDING is gone.
    return any(tag in status for tag in ("COMPLETED", "FAILED", "CANCEL"))


def reconcile_config(
    workflow_prefix: str = "dex_server_run",
    *,
    fix: bool = False,
    prune: bool = False,
    force_drop: list[str] | None = None,
    config_path: Path | None = None,
) -> int:
    """Compare the registry with the live tunnels and running workflows; optionally repair it.

    Disagreements are reported one line each:

    - ``MISMATCH``: the tunnel's workflow, task or remote port differs from the row
      destination. ``--fix`` rewrites the row to the tunnel.
    - ``DUPLICATE``: repeated port and destination; ``--fix`` keeps the first row.
    - ``UNREGISTERED``: a tunnel with no row. ``--fix`` adds one, keeping its port.
    - ``GHOST``: a row with no tunnel whose workflow is not running. ``--prune`` drops it.
    - ``DOWN``: a row with no tunnel whose workflow is running — the tunnel died;
      ``start --workflow <name>`` reopens it. Never removed.

    Returns 0 when the registry agrees with the tunnels (after any repair), 1 when
    disagreements remain.
    """

    def destination(row: dict[str, str | int]) -> tuple[str, str, int]:
        return str(row["workflow_name"]), str(row["task_name"]), int(row["remote_port"])

    def mismatches_tunnel(row: dict[str, str | int]) -> bool:
        tunnel = tunnels.get(int(row["local_port"]))
        return tunnel is None or destination(tunnel) != destination(row)

    if config_path is None:
        config_path = registry_path()
    config_path = Path(config_path)
    if force_drop and (fix or prune):
        print("--force_drop cannot be combined with --fix or --prune; registry unchanged", file=sys.stderr)
        return 1
    if not force_drop:
        try:
            running = {wf["name"] for wf in _running_workflows(workflow_prefix)}
        except RuntimeError as error:
            print(f"{error}; registry unchanged", file=sys.stderr)
            return 1
        tunnels = {f["local_port"]: f for f in live_forwards()}
        snapshot = load_config(str(config_path)) if config_path.exists() else []
        unserved = dict(tunnels)
        stopped = {}
        # Match live destinations first so stale duplicates cannot consume their tunnels.
        for row in sorted(snapshot, key=mismatches_tunnel):
            tunnel = unserved.pop(int(row["local_port"]), None)
            if tunnel is None and row["workflow_name"] not in running:
                stopped[row["workflow_name"]] = False
        for workflow in stopped:
            stopped[workflow] = _workflow_stopped(workflow)
    with registry_lock(config_path):
        registry = load_config(str(config_path)) if config_path.exists() else []
        if force_drop:
            requested = set(force_drop)
            missing = requested - {row["name"] for row in registry}
            if missing:
                print(f"Unknown registry name(s): {', '.join(sorted(missing))}; registry unchanged", file=sys.stderr)
                return 1
            kept = [row for row in registry if row["name"] not in requested]
            _write_config(config_path, kept)
            print(f"Dropped {len(registry) - len(kept)} registry row(s); tunnels and workflows unchanged.")
            return 0
        # A refresh may have replaced both rows and tunnels while workflow probes ran.
        tunnels = {f["local_port"]: f for f in live_forwards()}
        kept: list[dict] = []
        remaining = 0
        seen: set[tuple[int, str, str, int]] = set()
        for row in sorted(registry, key=mismatches_tunnel):
            port = int(row["local_port"])
            identity = (port, *destination(row))
            if identity in seen:
                print(
                    f"DUPLICATE    localhost:{port} {row['workflow_name']}/{row['task_name']}:{row['remote_port']}"
                    + (" — removed" if fix else " (--fix drops the duplicate)")
                )
                if not fix:
                    remaining += 1
                    kept.append(row)
                continue
            seen.add(identity)
            tunnel = tunnels.pop(port, None)
            if tunnel is None:
                workflow = row["workflow_name"]
                # A concurrently added row was not verified and must be retained.
                if workflow in running or not stopped.get(workflow, False):
                    print(
                        f"DOWN         localhost:{port} {row['workflow_name']}/{row['task_name']} "
                        f"— workflow running, no tunnel; run '{_invocation()} start --workflow {row['workflow_name']}'"
                    )
                    remaining += 1
                    kept.append(row)
                elif prune:
                    seen.remove(identity)
                    print(f"GHOST        localhost:{port} {row['workflow_name']}/{row['task_name']} — pruned")
                else:
                    print(
                        f"GHOST        localhost:{port} {row['workflow_name']}/{row['task_name']} — workflow not running (--prune drops it)"
                    )
                    remaining += 1
                    kept.append(row)
                continue
            if destination(tunnel) != destination(row):
                print(
                    f"MISMATCH     localhost:{port} registry {row['workflow_name']}/{row['task_name']}:{row['remote_port']} "
                    f"vs tunnel {tunnel['workflow_name']}/{tunnel['task_name']}:{tunnel['remote_port']}"
                    + (" — fixed" if fix else " (--fix rewrites the row)")
                )
                if fix:
                    kept.append(_entry_for_forward(tunnel))
                else:
                    remaining += 1
                    kept.append(row)
                continue
            kept.append(row)
        for port, tunnel in sorted(tunnels.items()):
            print(
                f"UNREGISTERED localhost:{port} {tunnel['workflow_name']}/{tunnel['task_name']}"
                + (" — added" if fix else " (--fix adds it)")
            )
            if fix:
                kept.append(_entry_for_forward(tunnel))
            else:
                remaining += 1

        kept.sort(key=lambda r: int(r["local_port"]))
        if (fix or prune) and kept != registry:
            _write_config(config_path, kept)
            print(f"Updated {config_path}: {len(kept)} entries")
        if remaining == 0:
            print(f"Registry agrees with {len(kept)} live tunnel(s).")
            return 0
        print(f"{remaining} disagreement(s) remain.")
        return 1


def _servers_for(servers: list[dict], workflows: list[str] | None) -> list[dict]:
    """Entries of the named workflows; all entries when no names are given."""
    if not workflows:
        return servers
    selected = [s for s in servers if s["workflow_name"] in workflows]
    missing = set(workflows) - {s["workflow_name"] for s in selected}
    if missing:
        print(
            f"Error: no registry entries for {', '.join(sorted(missing))}; "
            f"run '{_invocation()} refresh --workflow ...' first",
            file=sys.stderr,
        )
        sys.exit(1)
    return selected


def _parse_args(argv: list[str]) -> argparse.Namespace:
    inv = _invocation()
    parser = argparse.ArgumentParser(
        prog=inv,
        description="Port forwarding and remote execution for DexScaleServers on OSMO.",
        epilog=(
            "Typical workflow:\n"
            "  1. dex_scale osmo serve --pool ... --image YOUR_RUNTIME_IMAGE\n"
            f"  2. {inv} refresh   # add running workflows to the registry\n"
            f"  3. {inv} start     # port-forward every registered server\n"
            "  4. dex_scale server status localhost:8000      # Verify"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="action", required=True, metavar="<action>")

    p = sub.add_parser("refresh", help="Discover running workflows and add their tasks to the registry.")
    p.add_argument(
        "--prefix", default="dex_server_run", help="Workflow name prefix to discover (default: dex_server_run)."
    )
    p.add_argument(
        "--workflow", nargs="+", default=None, metavar="NAME", help="Only these workflow names; each must be running."
    )

    p = sub.add_parser("start", help="Start port forwards for registered servers.")
    p.add_argument(
        "--workflow",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Only servers of these workflows (default: all registered).",
    )

    p = sub.add_parser("reconcile", help="Compare the registry with the live tunnels and running workflows.")
    p.add_argument(
        "--prefix", default="dex_server_run", help="Workflow name prefix to consider running (default: dex_server_run)."
    )
    p.add_argument(
        "--fix", action="store_true", help="Rewrite rows to match their tunnel and add rows for unregistered tunnels."
    )
    p.add_argument("--prune", action="store_true", help="Drop rows with no tunnel whose workflow is not running.")
    p.add_argument(
        "--force_drop",
        nargs="+",
        metavar="NAME",
        help="Remove exact registry row names only; leave tunnels and workflows running.",
    )

    p = sub.add_parser("stop", help="Stop tracked forwards.")
    p.add_argument("--force", action="store_true", help="Also kill untracked osmo port-forward processes.")

    sub.add_parser("status", help="Check status of port forwards.")
    sub.add_parser("ips", help="Get internal IPs of all servers.")

    p = sub.add_parser("exec", help="Run a command on a server.")
    p.add_argument("server", help="Name from osmo_dex_servers.json or numeric index (0, 1, ...).")
    p.add_argument("command", nargs=argparse.REMAINDER, help="Command to run.")
    return parser.parse_args(argv)


def main():
    """Main entry point."""
    args = _parse_args(sys.argv[1:])

    if args.action == "refresh":
        refresh_config(workflow_prefix=args.prefix, workflows=args.workflow)

    elif args.action == "start":
        config_path = registry_path()
        servers = _servers_for(load_config(str(config_path)), args.workflow)
        if not servers:
            print("No servers configured")
            sys.exit(1)
        # Always run in daemon mode (background)
        sys.exit(start_port_forwards(servers, daemon=True))

    elif args.action == "reconcile":
        sys.exit(
            reconcile_config(workflow_prefix=args.prefix, fix=args.fix, prune=args.prune, force_drop=args.force_drop)
        )

    elif args.action == "stop":
        stop_port_forwards(force=args.force)

    elif args.action == "status":
        show_status()

    elif args.action == "ips":
        get_server_ips()

    elif args.action == "exec":
        if not args.command:
            print(f"Usage: {_invocation()} exec <server_name> <command>")
            sys.exit(1)
        sys.exit(exec_on_server(args.server, " ".join(args.command)))


if __name__ == "__main__":
    main()
