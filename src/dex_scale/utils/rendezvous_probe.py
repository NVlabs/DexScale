"""Short-lived TCP listener for pre-launch, node-to-master reachability checks."""

from __future__ import annotations

import socket
import threading
import time
from uuid import uuid4


class RendezvousProbe:
    """Own the rendezvous port until preflight ends; expire abandoned probes."""

    def __init__(self, port: int, lifetime: float = 120.0) -> None:
        self.token = uuid4().hex
        self._socket = socket.create_server(('', port))
        self.port = self._socket.getsockname()[1]
        self._socket.settimeout(0.2)
        self._stop = threading.Event()
        self._deadline = time.monotonic() + lifetime
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        try:
            while not self._stop.is_set() and time.monotonic() < self._deadline:
                try:
                    connection, _ = self._socket.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if self._stop.is_set():
                        return
                    raise
                with connection:
                    connection.settimeout(2)
                    try:
                        connection.sendall((self.token + '\n').encode())
                    except OSError:
                        # A disconnected probe must not disable checks for other ranks.
                        continue
        finally:
            self._socket.close()

    def close(self) -> None:
        """Release the port before torchrun binds it."""
        self._stop.set()
        self._thread.join(timeout=3)
        if self._thread.is_alive():
            raise RuntimeError('Rendezvous probe did not release its listener')

    def __enter__(self) -> RendezvousProbe:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def probe_rendezvous(host: str, port: int, token: str) -> None:
    """Verify the master listener from the caller's network namespace."""
    with socket.create_connection((host, port), timeout=5) as connection:
        connection.settimeout(5)
        with connection.makefile('rb') as stream:
            actual = stream.readline(128).decode().strip()
    if actual != token:
        raise RuntimeError('Rendezvous probe identity mismatch; address reaches a different listener')
