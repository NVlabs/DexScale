"""Node-local process creation from one persistent CPU import parent."""

from __future__ import annotations

import atexit
import json
import os
import signal
import socket
import socketserver
import struct
import subprocess
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID, uuid4

from pydantic import BaseModel, JsonValue

from dex_scale.utils.warm_process import WARM_ENV, WarmProcess, warm_learner_imports

_local_broker: WarmBroker | None = None
_local_broker_lock = threading.Lock()


def learner_broker_address(env: dict[str, str]) -> str:
    """Reuse DexScaleServer's service, or own one for a standalone orchestrator.

    Standalone managers share the same service until their orchestrator exits,
    including across learner restarts. Failure never falls back to a cold child.
    """
    global _local_broker
    if WARM_ENV not in env:
        with _local_broker_lock:
            if _local_broker is None:
                _local_broker = WarmBroker()
                atexit.register(_local_broker.close)
            env[WARM_ENV] = _local_broker.address
    if not env[WARM_ENV]:
        raise ValueError("Learner broker address must not be empty")
    return env[WARM_ENV]


class StartRequest(BaseModel):
    command: list[str]
    env: dict[str, str]
    cwd: str


def _read(connection: socket.socket, count: int) -> bytes:
    result = bytearray()
    while len(result) < count:
        chunk = connection.recv(count - len(result))
        if not chunk:
            raise EOFError("Warm process connection closed")
        result.extend(chunk)
    return bytes(result)


def _send(connection: socket.socket, payload: dict[str, JsonValue], fds: Sequence[int] = ()) -> None:
    data = json.dumps(payload).encode()
    if len(data) > 4 * 1024 * 1024:
        raise ValueError("Warm process request exceeds 4 MiB")
    header = struct.pack("!I", len(data))
    sent = socket.send_fds(connection, [header], fds)
    connection.sendall(header[sent:])
    connection.sendall(data)


def _receive(connection: socket.socket) -> tuple[dict[str, JsonValue], list[int]]:
    header, fds, _, _ = socket.recv_fds(connection, 4, 3)
    try:
        header += _read(connection, 4 - len(header))
        count = struct.unpack("!I", header)[0]
        if count > 4 * 1024 * 1024:
            raise ValueError("Warm process request exceeds 4 MiB")
        payload = json.loads(_read(connection, count))
        if not isinstance(payload, dict):
            raise ValueError("Warm process request must be an object")
        return payload, fds
    except BaseException:
        for descriptor in fds:
            os.close(descriptor)
        raise


class WarmBroker:
    """Own the forkserver context so nested launchers never start cold parents."""

    def __init__(self) -> None:
        self.preload_pid = warm_learner_imports()
        self._directory = tempfile.TemporaryDirectory(prefix="dex-warm-")
        self.address = str(Path(self._directory.name) / "process.sock")
        self._lock = threading.Lock()
        self._starts = threading.Condition(self._lock)
        self._pending: set[str] = set()
        self._submitted: set[str] = set()
        self._closing = False
        self._children: dict[str, WarmProcess] = {}
        broker = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                descriptors = []
                self.request.settimeout(120)
                try:
                    payload, descriptors = _receive(self.request)
                    result = broker.handle_request(payload, descriptors)
                except Exception as exc:
                    result = {"error": str(exc)}
                finally:
                    for descriptor in descriptors:
                        os.close(descriptor)
                try:
                    _send(self.request, result)
                except (BrokenPipeError, ConnectionResetError):
                    # The creator sentinel still guards an accepted process.
                    return

        socketserver.ThreadingUnixStreamServer.request_queue_size = 128  # every rank proxy polls this socket
        self._server = socketserver.ThreadingUnixStreamServer(self.address, Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name="warm-processes", daemon=True)
        self._thread.start()

    def handle_request(self, payload: dict[str, JsonValue], descriptors: list[int]) -> dict[str, JsonValue]:
        identity = str(UUID(str(payload["id"])))
        if payload["action"] == "start":
            if len(descriptors) != 3:
                raise ValueError("Warm process requires stdout, stderr and creator descriptors")
            request = StartRequest.model_validate(payload["request"])
            with self._lock:
                if self._closing:
                    raise RuntimeError("Warm process service is shutting down")
                if identity in self._submitted:
                    raise ValueError("Warm process ID has already been submitted")
                self._submitted.add(identity)
                self._pending.add(identity)
            try:
                # Readiness can wait on imports or thread setup. Existing jobs
                # must remain observable while another child starts.
                process = WarmProcess(
                    request.command,
                    env=request.env,
                    cwd=request.cwd,
                    stdout=descriptors[0],
                    stderr=descriptors[1],
                    owner_fd=descriptors[2],
                )
                with self._lock:
                    self._children[identity] = process
            finally:
                with self._starts:
                    self._pending.remove(identity)
                    self._starts.notify_all()
        elif payload["action"] != "status":
            raise ValueError("Unknown warm process action")
        with self._lock:
            if identity in self._pending:
                raise RuntimeError("Warm process is still starting")
            process = self._children[identity]
            return {"pid": process.pid, "returncode": process.poll()}

    def close(self) -> None:
        with self._lock:
            self._closing = True
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        with self._starts:
            self._starts.wait_for(lambda: not self._pending)
            for process in self._children.values():
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass  # It exited between the status check and signal.
                    process.wait()
        self._directory.cleanup()


class RemoteWarmProcess:
    """Popen-compatible operations for a local server-owned Python child."""

    def __init__(
        self,
        command: list[str],
        *,
        env: dict[str, str],
        address: str,
        stdout: int = subprocess.PIPE,
        stderr: int = subprocess.PIPE,
    ) -> None:
        self.args = command
        self.address = address
        self.identity = str(uuid4())
        self._returncode: int | None = None
        self.stdout = self.stderr = None
        write_fds = []
        owner_fd, self._owner_write_fd = os.pipe()
        try:
            descriptors = []
            for name, stream in (("stdout", stdout), ("stderr", stderr)):
                if stream == subprocess.PIPE:
                    read_fd, write_fd = os.pipe()
                    setattr(self, name, os.fdopen(read_fd, "r", encoding="utf-8", errors="replace"))
                    write_fds.append(write_fd)
                    descriptors.append(write_fd)
                else:
                    descriptors.append(stream)
            result = self._request(
                {
                    "id": self.identity,
                    "action": "start",
                    "request": {
                        "command": command,
                        "env": env,
                        "cwd": os.getcwd(),
                    },
                },
                [*descriptors, owner_fd],
            )
            pid = result["pid"]
            if not isinstance(pid, int) or pid <= 0:
                raise ValueError("Warm process returned an invalid PID")
            self.pid = pid
        except BaseException:
            os.close(self._owner_write_fd)
            self._owner_write_fd = None
            for stream in (self.stdout, self.stderr):
                if stream is not None:
                    stream.close()
            raise
        finally:
            os.close(owner_fd)
            for descriptor in write_fds:
                os.close(descriptor)

    def _request(self, payload: dict[str, JsonValue], descriptors: Sequence[int] = ()) -> dict[str, JsonValue]:
        timeout = 120 if payload["action"] == "start" else 5
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(timeout)
            # Eight rank proxies polling one broker overflow its accept backlog now and then; a Unix-socket connect
            # then fails with EAGAIN/ECONNREFUSED instead of queueing (2026-10-10, 8-GPU pods). Retry within the
            # request's own timeout rather than killing the learner rank.
            deadline = time.monotonic() + timeout
            while True:
                try:
                    connection.connect(self.address)
                    break
                except (BlockingIOError, InterruptedError, ConnectionRefusedError) as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"warm broker at {self.address} refused connections for {timeout}s") from exc
                    time.sleep(0.02)
            _send(connection, payload, descriptors)
            result, fds = _receive(connection)
            for descriptor in fds:
                os.close(descriptor)
            if "error" in result:
                raise RuntimeError(f"Warm process request failed: {result['error']}")
            return result

    def poll(self) -> int | None:
        if self._returncode is None:
            result = self._request({"id": self.identity, "action": "status"})
            code = result["returncode"]
            if code is not None and not isinstance(code, int):
                raise ValueError("Warm process returned an invalid exit code")
            self._returncode = code
            if self._returncode is not None and self._owner_write_fd is not None:
                os.close(self._owner_write_fd)
                self._owner_write_fd = None
        return self._returncode

    @property
    def returncode(self) -> int | None:
        return self.poll()

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        while (code := self.poll()) is None:
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.args, timeout)
            time.sleep(0.25)  # a status poll per rank proxy; 20 Hz x 8 ranks saturated the broker's backlog
        return code

    def send_signal(self, sig: int) -> None:
        if self.poll() is None:
            os.kill(self.pid, sig)

    def terminate(self) -> None:
        self.send_signal(signal.SIGTERM)

    def kill(self) -> None:
        self.send_signal(signal.SIGKILL)
