"""Policy clients receive independent CUDA ownership on each attachment."""

import gc
import multiprocessing as mp
import os
import pickle
from multiprocessing.connection import Connection
from pathlib import Path
from uuid import uuid4

import pytest
import torch

from dex_scale.policy_sharing import SharedPolicy


class AliasedPolicy(torch.nn.Module):
    def __init__(self, device: str = "cuda:0") -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2, 4, device=device))
        self.weight_alias = self.weight
        self.register_buffer("offset", torch.ones(2, device=device))
        self.register_buffer("offset_alias", self.offset)


def _replace_policy_clients(name: str, pipe: Connection) -> None:
    torch.cuda.set_device(0)
    try:
        for _ in range(3):
            expected = pipe.recv()
            model = AliasedPolicy()
            client = SharedPolicy(name, {"policy": model}, torch.device("cuda:0"), is_owner=False)
            try:
                torch.testing.assert_close(model.weight, torch.full_like(model.weight, expected))
                state = client._shared_states["policy"]
                assert state["weight"].data_ptr() == state["weight_alias"].data_ptr()
                assert state["offset"].data_ptr() == state["offset_alias"].data_ptr()
                del state
            finally:
                client.close()
                assert client._frozen is None, "close must release the client's frozen synchronization state"
                del client, model
                gc.collect()
                torch.cuda.ipc_collect()
            pipe.send("closed")
    finally:
        pipe.close()


def _producer_shms() -> set[Path]:
    return set(Path("/dev/shm").glob(f"torch_{os.getpid()}_*"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA IPC requires CUDA")
@pytest.mark.parametrize("inference_policy", ["shared", "frozen"])
def test_repeated_policy_clients_get_independent_exports(monkeypatch, inference_policy: str) -> None:
    """Repeated clients preserve aliases and release only their own references."""
    torch.cuda.set_device(0)
    before = _producer_shms()
    exported: list[tuple] = []
    original = torch.UntypedStorage._share_cuda_

    def record_export(storage):
        handle = original(storage)
        exported.append(handle)
        return handle

    monkeypatch.setattr(torch.UntypedStorage, "_share_cuda_", record_export)
    name = f"policy_reattach_{uuid4().hex}"
    model = AliasedPolicy()
    owner = SharedPolicy(name, {"policy": model}, torch.device("cuda:0"), inference_policy=inference_policy)
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_replace_policy_clients, args=(name, child))
    try:
        # Discovery may be reused indefinitely; CUDA reference tickets may not.
        with owner.metadata_path.open("rb") as stream:
            metadata = pickle.load(stream)
        assert "address" in metadata["networks"]["policy"]
        assert not exported, "publishing discovery must not reserve an unclaimed CUDA reference"
        process.start()
        child.close()
        for iteration in range(3):
            with torch.no_grad():
                model.weight.fill_(iteration + 2)
            if iteration:
                owner.publish()
            else:
                torch.cuda.synchronize()
            # Frozen attachment reads the initial snapshot until the first save.
            expected = 1 if inference_policy == "frozen" and iteration == 0 else iteration + 2
            parent.send(expected)
            assert parent.poll(30), "policy client did not finish its attachment"
            assert parent.recv() == "closed"
            assert len(exported) == 2 * (iteration + 1), "each client must export both distinct storages once"
            assert owner._read_connection_count() == 0
        process.join(30)
        assert process.exitcode == 0
    finally:
        if process.pid is not None:
            if process.is_alive():
                process.terminate()
            process.join(10)
        child.close()
        parent.close()
        owner.close()
        owner.unlink()
        if inference_policy == "frozen":
            assert not Path(f"/dev/shm/{name}_rank0_frozen_state").exists(), "close left frozen state published"
            assert owner._frozen is None, "close must release the snapshot while the manager still exists"
    del owner, model
    gc.collect()
    torch.cuda.ipc_collect()
    assert _producer_shms() <= before, "detached policy clients left producer CUDA references behind"
