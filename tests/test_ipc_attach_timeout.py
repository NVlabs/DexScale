"""An owner that accepts the attach connection but never answers must not hang the client."""
import threading
from multiprocessing.connection import Listener

import pytest
import torch

from dex_scale.utils.ipc import request_cuda_tensors

pytestmark = pytest.mark.replay_buffer


def test_attach_waits_a_bounded_time_for_the_export(tmp_path):
    address = str(tmp_path / "wedged_owner.sock")
    listener = Listener(address, family="AF_UNIX")
    accepted = []

    def accept_and_stall():
        conn = listener.accept()
        accepted.append(conn)                                # hold it open, send nothing
        threading.Event().wait(2.0)
        conn.close()

    thread = threading.Thread(target=accept_and_stall, daemon=True)
    thread.start()
    try:
        with pytest.raises(TimeoutError, match="sent no export within 0s"):
            request_cuda_tensors(address, torch.device("cpu"), timeout=0.2)
    finally:
        listener.close()
