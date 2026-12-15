"""Idle-only server replacement, executed by the serve main thread."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

import dex_scale
from dex_scale.utils.build_info import repo_sha

if TYPE_CHECKING:
    from dex_scale.server.server import DexScaleServer

RESTART_ID = "DEX_SCALE_SERVER_RESTART_ID"


class ServerRestart:
    def __init__(self, server: DexScaleServer, command: list[str] | None) -> None:
        self.server = server
        self.command = command
        self.instance = uuid4().hex
        self.revision = repo_sha(dex_scale.__file__)
        self.operation_id = os.environ.get(RESTART_ID)
        self.branch = os.environ.get("DEX_SCALE_RESTART_BRANCH")
        self.target_revision = os.environ.get("DEX_SCALE_RESTART_REVISION")
        self.checkout: Path | None = None
        self.source_revision: str | None = None
        self.pending: tuple[str, str] | None = None
        self.ready = False
        self.lock = threading.Lock()
        self.mutations = 0
        self._revision_lock = threading.Lock()
        self._disk_revision: str | None = None
        self._revision_deadline = 0.0

    def revisions(self) -> dict[str, str | None]:
        """Loaded server revision and current checkout, without probing workers."""
        with self._revision_lock:
            if time.monotonic() >= self._revision_deadline:
                self._disk_revision = repo_sha(dex_scale.__file__, timeout=2)
                self._revision_deadline = time.monotonic() + 30
            return {"revision": self.revision, "disk_revision": self._disk_revision}

    def status(self) -> dict[str, str | bool | None]:
        ready = self.ready and self.pending is None
        if ready:
            ready = all(
                len(pool["workers"]) == pool["desired_count"] and all(worker["is_ready"] for worker in pool["workers"])
                for pool in self.server.get_worker_pool_status()["gpu_pools"].values()
            )
        return {
            "instance": self.instance,
            "revision": self.revision,
            "disk_revision": repo_sha(dex_scale.__file__),
            "operation_id": self.pending[0] if self.pending else self.operation_id,
            "target_revision": self.target_revision,
            "branch": self.branch,
            "restart_supported": self.command is not None,
            "ready": ready,
        }

    def request(self, operation_id: str, expected_revision: str | None, branch: str | None = None) -> str:
        """Reserve replacement only when no HTTP mutation or job can race it."""
        with self.lock:
            if self.command is None:
                raise ValueError("Server restart requires the dex_scale serve owner")
            if operation_id == self.operation_id:
                if self.revision is None or branch != self.branch or expected_revision not in (None, self.revision):
                    raise ValueError("This restart operation loaded a different revision")
                return self.revision
            if self.pending is not None:
                if (
                    self.pending[0] == operation_id
                    and branch == self.branch
                    and expected_revision in (None, self.pending[1])
                ):
                    return self.pending[1]
                raise ValueError("Another server restart is already pending")
            if self.mutations or not self.ready or self.server.shutdown_requested.is_set():
                raise ValueError("Server startup, shutdown or another mutation is in progress")
            if branch is None and (not expected_revision or repo_sha(dex_scale.__file__) != expected_revision):
                raise ValueError("DexScale checkout changed; inspect its revision before restarting")
            self.server.assert_restart_idle()
            revision = expected_revision
            if branch is not None:
                checkout = Path(self.git(Path(dex_scale.__file__).parent, "rev-parse", "--show-toplevel"))
                self.git(checkout, "check-ref-format", f"refs/heads/{branch}")
                if self.git(checkout, "status", "--porcelain", "--untracked-files=all"):
                    raise ValueError("DexScale checkout has local changes; commit or stash them before --branch")
                source = self.git(checkout, "rev-parse", "HEAD")
                remote_ref = f"refs/remotes/origin/{branch}"
                self.git(checkout, "fetch", "--no-tags", "origin", f"+refs/heads/{branch}:{remote_ref}")
                revision = self.git(checkout, "rev-parse", f"{remote_ref}^{{commit}}")
                if expected_revision is not None and expected_revision != revision:
                    raise ValueError(f"Branch resolves to {revision}, expected {expected_revision}")
                self.checkout, self.source_revision = checkout, source
            if revision is None:
                raise ValueError("A checkout revision is required")
            self.branch, self.target_revision = branch, revision
            self.pending = (operation_id, revision)
            return revision

    @staticmethod
    def git(checkout: Path, *args: str) -> str:
        """Run bounded Git operations without interactive credential prompts."""
        try:
            result = subprocess.run(
                ["git", "-C", str(checkout), *args],
                capture_output=True,
                text=True,
                timeout=60,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"DexScale Git operation failed: {exc}") from exc
        if result.returncode:
            raise ValueError(f"DexScale Git operation failed: {result.stderr.strip()}")
        return result.stdout.strip()

    def replace(self) -> None:
        """Drain the idle pool and reload Python without changing the launcher PID."""
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Server replacement must run on the main thread")
        if self.pending is None or self.command is None:
            raise RuntimeError("No server restart was accepted")
        self.server.stop_worker_pool(verify_exit=True)
        if self.checkout is not None:
            if (
                self.git(self.checkout, "status", "--porcelain", "--untracked-files=all")
                or self.git(self.checkout, "rev-parse", "HEAD") != self.source_revision
            ):
                raise RuntimeError("DexScale checkout changed after restart preparation; refusing checkout")
            # Pin the fetched commit without resetting or overwriting a local branch.
            self.git(self.checkout, "checkout", "--no-overwrite-ignore", "--detach", self.pending[1])
        env = os.environ.copy()
        env[RESTART_ID] = self.pending[0]
        env["DEX_SCALE_RESTART_REVISION"] = self.pending[1]
        env.pop("DEX_SCALE_RESTART_BRANCH", None)
        if self.branch is not None:
            env["DEX_SCALE_RESTART_BRANCH"] = self.branch
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(os.path.abspath(path) for path in sys.path))
        sys.stdout.flush()
        sys.stderr.flush()
        os.execve(self.command[0], self.command, env)
