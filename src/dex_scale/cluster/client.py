# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""
HTTP client for communicating with DexScaleServer instances.

Thin wrapper around ``requests`` giving typed access to the DexScaleServer HTTP
API; every ``dex_scale`` command talks to servers through it.
"""

from __future__ import annotations

import argparse
import os
import pty
import re
import select
import shlex
import subprocess
import time
from typing import Any, Literal, Optional
from urllib.parse import quote, urlencode

import psutil
import requests
from pydantic import JsonValue

from dex_scale.utils.worker_requests import submit_script


class DexScaleClientError(Exception):
    """Raised when a DexScaleServer request fails."""

    def __init__(self, message: str, server: str, status_code: Optional[int] = None, payload: Optional[dict] = None):
        self.server = server
        self.status_code = status_code
        # Parsed JSON body of an HTTP error response (e.g. the per-GPU
        # ``unavailable`` map from a 409 on /workers/claim); {} otherwise.
        self.payload = payload or {}
        super().__init__(f"[{server}] {message}")


def started_process(result: dict[str, JsonValue], script_name: str) -> dict[str, JsonValue] | None:
    """Return a matching accepted script submission, including replies from older servers."""
    process = result.get("process", result)
    if result.get("status") == "error" or not isinstance(process, dict) or process.get("name") != script_name:
        return None
    return process


def unconfirmed_submission_hint(error: DexScaleClientError, script_name: str, server: str) -> str | None:
    """How to check a failed :meth:`DexScaleClient.run_script` submission whose outcome is unknown.

    Returns:
        ``None`` for a 4xx, a definite refusal. No reply or a server error leaves the outcome unknown:
        the server may have started the script before it failed, and it refuses a retry under the same
        name while that runs, so the hint names the ``dex_scale logs`` command to check first.
    """
    if error.status_code is not None and error.status_code < 500:
        return None
    return f"check before retrying: {shlex.join(['dex_scale', 'logs', script_name, '--servers', server])}"


def _live_osmo_forward(port: int) -> tuple[str, str] | None:
    """Resolve a local tunnel from its live listener, never a saved port mapping."""
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--port", action="append", default=[])
    parser.add_argument("workflow")
    parser.add_argument("task")
    matches = set()
    for process in psutil.process_iter(["cmdline"]):
        argv = process.info["cmdline"] or []
        try:
            start = argv.index("workflow")
        except ValueError:
            continue
        if argv[start + 1 : start + 2] != ["port-forward"]:
            continue
        if not any(os.path.basename(arg) == "osmo" for arg in argv[:start]):
            continue
        try:
            owners = [process, *process.children(recursive=True)]
            owns_port = False
            for owner in owners:
                # psutil 5.9 exposes connections(); 6+ renamed the public API.
                connections = getattr(owner, "net_connections", None) or owner.connections
                if any(
                    connection.status == psutil.CONN_LISTEN and connection.laddr.port == port
                    for connection in connections(kind="tcp")
                ):
                    owns_port = True
                    break
            if not owns_port:
                continue
            selection, unknown = parser.parse_known_args(argv[start + 2 :])
            if unknown:
                raise RuntimeError(f"Cannot interpret live OSMO forward PID {process.pid}: {unknown}")
            matches.add((selection.workflow, selection.task))
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
        except psutil.AccessDenied as exc:
            raise RuntimeError(f"Cannot verify OSMO listener ownership for PID {process.pid}") from exc
        except (argparse.ArgumentError, SystemExit) as exc:
            raise RuntimeError(f"Cannot interpret live OSMO forward PID {process.pid}") from exc
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous OSMO forwards for local port {port}: {sorted(matches)}")
    return next(iter(matches), None)


def _error_payload(response) -> Optional[dict]:
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _run_under_pty(argv: list[str], timeout: float) -> tuple[int, bytes]:
    """Run ``argv`` attached to a pseudo-terminal and capture its output.

    Some CLIs (notably ``osmo workflow exec``) assume they're attached to a
    terminal — they query the window size with a ``TIOCGWINSZ`` ioctl at
    startup. When the caller has no controlling tty (a headless agent, cron,
    CI, or a ``nohup``/``&`` background launch) that ioctl raises
    ``OSError: [Errno 25] Inappropriate ioctl for device`` and the command
    dies before doing any work. Allocating a PTY for the child's std streams
    makes the ioctl find a real terminal, so the command runs identically to
    an interactive shell.

    Returns ``(returncode, combined_stdout_stderr_bytes)``. Raises
    ``TimeoutError`` if the child doesn't exit within ``timeout`` seconds.
    """
    master_fd, slave_fd = pty.openpty()
    try:
        proc = subprocess.Popen(
            argv,
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
        )
    except Exception:
        os.close(master_fd)
        os.close(slave_fd)
        raise
    # Parent never writes to the child; close our copy of the slave end so the
    # read side sees EOF once the child exits and closes its end.
    os.close(slave_fd)

    output = bytearray()
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                proc.wait()
                raise TimeoutError
            ready, _, _ = select.select([master_fd], [], [], min(1.0, remaining))
            if not ready:
                # Nothing buffered; if the child has exited we're at EOF.
                if proc.poll() is not None:
                    break
                continue
            try:
                chunk = os.read(master_fd, 4096)
            except OSError:
                # EIO on the master fd is how a PTY reports the slave closed.
                break
            if not chunk:
                break
            output += chunk
    finally:
        os.close(master_fd)
    proc.wait()
    return proc.returncode, bytes(output)


class DexScaleClient:
    """
    HTTP client for a single DexScaleServer.

    Args:
        server: Address in ``host:port`` form (e.g. ``localhost:8000``).
        timeout: Default request timeout in seconds.
    """

    def __init__(self, server: str, timeout: int = 10):
        self.server = server
        self.base_url = f"http://{server}"
        self.timeout = timeout

    def _get(self, path: str, timeout: Optional[int] = None) -> dict:
        try:
            r = requests.get(f"{self.base_url}{path}", timeout=timeout or self.timeout)
            r.raise_for_status()
            return r.json()
        except requests.ConnectionError:
            raise DexScaleClientError("Connection refused", self.server)
        except requests.Timeout:
            raise DexScaleClientError("Request timed out", self.server)
        except requests.HTTPError as e:
            raise DexScaleClientError(str(e), self.server, e.response.status_code, _error_payload(e.response))
        except requests.JSONDecodeError as e:
            # A proxy error page answers 200 too; it is an unreadable reply, not a client bug.
            raise DexScaleClientError(f"Malformed reply: {e}", self.server) from e
        except requests.RequestException as e:
            # A body cut off mid-read, a redirect loop or a bad URL: still a failure of this server's request.
            raise DexScaleClientError(f"Request failed: {e}", self.server) from e

    def _post(self, path: str, data: Optional[dict] = None, timeout: float | None = None) -> dict:
        try:
            r = requests.post(
                f"{self.base_url}{path}",
                json=data,
                timeout=timeout or self.timeout,
            )
            r.raise_for_status()
            return r.json()
        except requests.ConnectionError:
            raise DexScaleClientError("Connection refused", self.server)
        except requests.Timeout:
            raise DexScaleClientError("Request timed out", self.server)
        except requests.HTTPError as e:
            raise DexScaleClientError(str(e), self.server, e.response.status_code, _error_payload(e.response))
        except requests.JSONDecodeError as e:
            # A proxy error page answers 200 too; it is an unreadable reply, not a client bug.
            raise DexScaleClientError(f"Malformed reply: {e}", self.server) from e
        except requests.RequestException as e:
            # A body cut off mid-read, a redirect loop or a bad URL: still a failure of this server's request.
            raise DexScaleClientError(f"Request failed: {e}", self.server) from e

    def _delete(self, path: str, timeout: Optional[int] = None) -> dict:
        try:
            r = requests.delete(f"{self.base_url}{path}", timeout=timeout or self.timeout)
            r.raise_for_status()
            return r.json()
        except requests.ConnectionError:
            raise DexScaleClientError("Connection refused", self.server)
        except requests.Timeout:
            raise DexScaleClientError("Request timed out", self.server)
        except requests.HTTPError as e:
            raise DexScaleClientError(str(e), self.server, e.response.status_code, _error_payload(e.response))
        except requests.JSONDecodeError as e:
            # A proxy error page answers 200 too; it is an unreadable reply, not a client bug.
            raise DexScaleClientError(f"Malformed reply: {e}", self.server) from e
        except requests.RequestException as e:
            # A body cut off mid-read, a redirect loop or a bad URL: still a failure of this server's request.
            raise DexScaleClientError(f"Request failed: {e}", self.server) from e

    # --- Query endpoints ---

    def health(self) -> dict:
        return self._get("/health")

    def server_state(self) -> dict:
        return self._get("/server/state")

    def network_preflight(self, action: str, **parameters: str | int) -> dict:
        """Run a bounded reachability check inside the server's network namespace."""
        try:
            return self._post("/network/preflight", {"action": action, **parameters}, timeout=60)
        except DexScaleClientError as error:
            if error.status_code == 404:
                raise DexScaleClientError(
                    "Server lacks rendezvous preflight support; update and restart the DexScaleServer "
                    "process, or use a launcher matching the server revision. No preflight was skipped.",
                    self.server,
                    404,
                ) from error
            raise

    def journal(self, name: str | None = None, limit: int = 100) -> dict:
        """Read lifecycle events, including failures after process cleanup."""

        query = {"limit": str(limit)}
        if name is not None:
            query["name"] = name
        return self._get("/journal?" + urlencode(query))

    def pool_status(self) -> dict:
        return self._get("/pool/status")

    def list_scripts(self) -> dict:
        return self._get("/scripts")

    def script_status(self, name: str) -> dict:
        return self._get(f"/scripts/{name}")

    def worker_logs(self, name: str, tail: int = 50, stream: str = "stdout") -> dict:
        """Read bounded per-slot worker diagnostics for a saved experiment."""
        return self._get(f"/scripts/{quote(name, safe='')}/worker_logs?tail={tail}&stream={stream}")

    def script_logs(self, name: str, tail: int = 50, stream: str = "stdout") -> dict:
        return self._get(f"/scripts/{name}/logs?tail={tail}&stream={stream}")

    def script_metrics(self, name: str) -> dict:
        return self._get(f"/scripts/{name}/metrics")

    def learner_status(self, name: str) -> dict:
        """Read a running experiment's learner by exact experiment or run name."""
        return self._get(f"/experiments/{quote(name, safe='')}/learner")

    def learner_control(
        self,
        name: str,
        phase: Literal[
            "prepare",
            "stop",
            "start",
            "complete",
            "abort",
            "modify",
            "resize",
            "rollout_add",
            "rollout_remove",
            "rollout_replace",
            "rollout_status",
            "rollout_operation",
        ],
        payload: dict[str, Any],
        *,
        timeout_seconds: float = 1000.0,
    ) -> dict:
        """Execute one lifecycle phase without retrying an uncertain outcome.

        Operators normally use ``dex_scale learner``: it prepares every node
        before stopping any learner, and starts all distributed peers together.
        """
        if phase not in (
            "prepare",
            "stop",
            "start",
            "complete",
            "abort",
            "modify",
            "resize",
            "rollout_add",
            "rollout_remove",
            "rollout_replace",
            "rollout_status",
            "rollout_operation",
        ):
            raise ValueError(f"Unknown learner lifecycle phase: {phase!r}")
        return self._post(
            f"/experiments/{quote(name, safe='')}/learner/{phase}",
            {**payload, "timeout_seconds": timeout_seconds},
            timeout=timeout_seconds + 5.0,
        )

    # --- Script management ---

    def run_script(
        self,
        script_path: str,
        args: Optional[list[str]] = None,
        name: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[str] = None,
        show_output: bool = True,
        shell: Optional[bool] = None,
    ) -> dict:
        """Dispatch a script to the dex_server's standalone-script runner.

        ``shell`` selects the interpreter on the remote side:

        - ``None`` (default): auto-detect — paths ending in ``.sh`` get
          shell mode; everything else runs through the Python interpreter.
        - ``True``: force shell mode. Required when ``script_path`` is
          a shell *interpreter* (``/bin/bash``, ``/bin/sh``) with an
          inline script passed via ``args=["-c", "..."]`` — these paths
          don't end in ``.sh`` so auto-detect misclassifies them as
          Python and the server tries to ``import /bin/bash`` (SyntaxError
          on the bash binary's bytes).
        - ``False``: force Python mode even for ``.sh`` paths (rare).
        """
        payload: dict[str, Any] = {
            "script_path": script_path,
            "args": args or [],
            "show_output": show_output,
        }
        if name:
            payload["name"] = name
        if env:
            payload["env"] = env
        if cwd:
            payload["cwd"] = cwd
        if shell is None:
            shell = script_path.endswith(".sh")
        if shell:
            payload["shell"] = True
        try:
            return self._post("/run", payload, timeout=60)
        except KeyboardInterrupt:
            command = ["dex_scale", "logs", name] if name else ["dex_scale", "status"]
            print(
                f"[{self.server}] Submission interrupted; acceptance is unknown. "
                f"Check before retrying: {shlex.join([*command, '--servers', self.server])}"
            )
            raise

    def startup_status(self, name: str) -> dict:
        """Read first-update confirmation without submitting or restarting a job."""
        return self._get(f"/scripts/{quote(name, safe='')}/startup")

    def stop_script(self, name: str, *, job_id: str | None = None) -> dict:
        suffix = f"?job_id={quote(job_id, safe='')}" if job_id is not None else ""
        return self._delete(f"/scripts/{quote(name, safe='')}{suffix}")

    def script_stop_status(self, name: str, job_id: str, *, timeout: float = 10) -> dict:
        return self._get(f"/scripts/{quote(name, safe='')}/stop?job_id={quote(job_id, safe='')}", timeout=timeout)

    def kill_all_scripts(self) -> dict:
        return self._post("/scripts/kill-all")

    # --- Worker claims ---

    def claim_workers(self, gpu_ids: list[int], job_name: str) -> dict:
        return self._post("/workers/claim", {"gpu_ids": gpu_ids, "job_name": job_name})

    def launch_experiment(self, payload: dict[str, JsonValue], *, timeout: float) -> dict[str, JsonValue]:
        """Submit once. A lost response is recovered by operation status, never replayed."""
        return self._post("/server/launch", payload, timeout=timeout)

    def launch_status(self, operation_id: str) -> dict[str, JsonValue]:
        """Read the durable acceptance record for a launch operation."""
        return self._get(f"/server/launch/{quote(operation_id, safe='')}")

    def cancel_pending_launch(self, job_name: str) -> dict:
        """Fence a never-submitted launch and release only its pending claims."""
        return self._post("/workers/cancel", {"job_name": job_name})

    def release_workers(self, job_name: str, *, gpu_ids: list[int] | None = None) -> dict:
        payload: dict[str, str | list[int]] = {"job_name": job_name}
        if gpu_ids is not None:
            payload["gpu_ids"] = gpu_ids
        return self._post("/workers/release", payload)

    def get_claims(self) -> dict:
        return self._get("/workers/claims")

    # --- Path management ---

    def add_path(self, path: str) -> dict:
        response = self._post("/server/add_path", {"path": path})
        if response.get("status") != "success":
            raise DexScaleClientError(f"add_path failed: {response}", self.server, payload=response)
        return response

    def remove_path(self, path: str, reload_modules: bool = True) -> dict:
        response = self._post("/server/remove_path", {"path": path, "reload_modules": reload_modules})
        if response.get("status") != "success":
            raise DexScaleClientError(f"remove_path failed: {response}", self.server, payload=response)
        return response

    def workers_add_path(self, path: str, reload_modules: bool = True) -> dict:
        """Add *path* to every worker's ``sys.path``.

        ``reload_modules=True`` (default) also drops stale ``None``
        sentinels from each worker's ``sys.modules`` and invalidates
        ``importlib``'s finder cache. Without this, a worker that
        previously hit ``ModuleNotFoundError`` for some module on the
        path being added continues to raise after the path is added,
        because Python caches the failure. Mirrors the symmetric
        ``reload_modules`` semantics on :meth:`workers_remove_path`.
        Set to False only if you have a reason to keep cached
        import state from prior runs intact.
        """
        return self._worker_path_request("add_path", path, reload_modules)

    def workers_remove_path(self, path: str, reload_modules: bool = True) -> dict:
        return self._worker_path_request("remove_path", path, reload_modules)

    def _worker_path_request(self, operation: str, path: str, reload_modules: bool) -> dict:
        response = self._post(f"/workers/{operation}", {"path": path, "reload_modules": reload_modules})
        results = response.get("results")
        if response.get("status") != "success" or not results:
            raise DexScaleClientError(f"{operation}: no successful worker results", self.server, payload=response)
        failed = [
            result
            for result in results
            if result.get("status") != "success" or result.get("response", {}).get("status") != "success"
        ]
        if failed:
            raise DexScaleClientError(
                f"{operation}: {len(failed)}/{len(results)} workers failed: {failed}", self.server, payload=response
            )
        return response

    # --- Worker pool ---

    def list_paths(self) -> dict:
        return self._get("/server/paths")

    def pool_start(self) -> dict:
        return self._post("/pool/start")

    def pool_restart(self) -> dict:
        return self._post("/pool/restart")

    def pool_stop(self) -> dict:
        """Ask the pool owner (``dex_scale serve``) to tear its workers down and exit."""
        return self._post("/pool/stop")

    def server_lifecycle(self) -> dict:
        return self._get("/server/lifecycle")

    def server_restart(self, operation_id: str, expected_revision: str | None, branch: str | None = None) -> dict:
        """Request idle server replacement once; inspect lifecycle to recover a lost reply."""
        return self._post(
            "/server/restart",
            {
                "operation_id": operation_id,
                "expected_revision": expected_revision,
                "branch": branch,
            },
        )

    def pool_stop(self) -> dict:
        """Tear down the worker pool. Used by single-job
        disaggregated workflows that want to shut down the server
        after their one experiment finishes.
        """
        return self._post("/pool/stop")

    def discover_workers(self) -> dict:
        return self._get("/workers/discover")

    def worker_detail(self, worker_port: int) -> dict:
        """One managed worker's info/status/paths, fetched by the server on its host."""
        return self._get(f"/workers/{worker_port}/detail")

    def run_evaluation(self, experiment_name: str, overrides: Optional[dict] = None) -> dict:
        """Evaluate an experiment's newest checkpoint on one of the server's idle workers."""
        return self._post(f"/experiments/{experiment_name}/eval", overrides or {})

    def record_clip(self, experiment_name: str, overrides: Optional[dict] = None) -> dict:
        """Queue an on-demand clip for the experiment's dormant recorder."""
        return self._post(f"/experiments/{experiment_name}/record", overrides or {})

    def eval_clip(self, run_name: str, filename: str) -> bytes:
        """One recorded evaluation clip (mp4 bytes) from the server's run directory."""
        r = requests.get(f"{self.base_url}/experiments/{run_name}/eval/clips/{filename}", timeout=self.timeout)
        if r.status_code != 200:
            raise DexScaleClientError(
                f"clip {run_name}/{filename}: HTTP {r.status_code}", self.server, status_code=r.status_code
            )
        return r.content

    def submit_to_workers(self, script_path: str, args: Optional[list[str]] = None) -> list[dict]:
        """Discover workers and submit a script to each one."""
        discovery = self.discover_workers()
        workers = discovery.get("workers", [])
        results = []
        for w in workers:
            port = w.get("port")
            if port:
                try:
                    r = submit_script(
                        f"http://localhost:{port}/submit",
                        json={
                            "script_path": script_path,
                            "args": args or [],
                            "modify_script": True,
                            "create_new_stage": True,
                            "show_output": True,
                        },
                        timeout=30,
                    )
                    results.append({"port": port, "status": r.status_code, "response": r.json()})
                except Exception as e:
                    results.append({"port": port, "status": "error", "error": str(e)})
        return results

    # --- OSMO helpers ---

    def discover_ip(self) -> str:
        """Resolve local OSMO tunnels from the process owning their listener.

        Persisted registries describe intended tunnels, not live routing evidence.
        Concrete remote hosts bypass local tunnel discovery.
        """
        host, port = self.server.rsplit(":", 1)
        entry = None
        if host in ("localhost", "127.0.0.1", "::1"):
            try:
                entry = _live_osmo_forward(int(port))
            except RuntimeError as exc:
                raise DexScaleClientError(str(exc), self.server) from exc

        if entry is not None:
            # OSMO-forwarded — ask the remote pod for its internal IP.
            #
            # ``osmo workflow exec`` runs interactively and probes the
            # terminal size at startup; run it under a PTY so it works from
            # headless callers (agents, cron, background launches) too —
            # without one it dies with ENOTTY before reaching the command.
            argv = [
                "osmo",
                "workflow",
                "exec",
                entry[0],
                entry[1],
                "--entry",
                "hostname -i",
            ]
            try:
                returncode, raw = _run_under_pty(argv, timeout=30)
            except TimeoutError:
                raise DexScaleClientError("osmo workflow exec timed out", self.server)
            except FileNotFoundError:
                raise DexScaleClientError(
                    "osmo CLI not found — cannot discover master IP",
                    self.server,
                )
            if returncode != 0:
                raise DexScaleClientError("osmo workflow exec failed", self.server)
            # PTY output carries the command's stdout (plus possible CLI
            # chrome / CR-LF line endings). hostname -i prints one or more
            # space-separated IPs; pull the first IPv4 we find.
            text = raw.decode(errors="replace")
            match = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", text)
            if not match:
                raise DexScaleClientError("Empty IP from osmo exec", self.server)
            return match.group(1)

        # No live OSMO tunnel. Local servers use 127.0.0.1
        # — this is the local multi-GPU case where both dex_servers
        # are processes on this very host.
        if host in ("localhost", "127.0.0.1", "::1"):
            return "127.0.0.1"

        # Concrete remote host with no forwarding indirection — the server
        # address IS the rendezvous address. This is the in-cluster launch
        # case (e.g. multi-node CI: the lead pod launches with raw peer pod
        # IPs), where the host that serves HTTP is the host the learner
        # rendezvous must bind/connect to.
        return host

    def __repr__(self) -> str:
        return f"DexScaleClient({self.server!r})"
