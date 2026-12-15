"""Each published rank's frozen snapshot has its own reader/writer guard."""

import pickle
from uuid import uuid4

import pytest
import torch

from dex_scale.policy_sharing.shared_policy import SharedPolicy


@pytest.mark.parametrize("client_mode", ["shared", "frozen"])
def test_frozen_clients_guard_the_selected_rank(
    monkeypatch: pytest.MonkeyPatch,
    client_mode: str,
) -> None:
    # Exercise real discovery, SHM and guards without exporting CUDA payloads.
    def publish_metadata(manager: SharedPolicy) -> None:
        manager.metadata_path.write_bytes(
            pickle.dumps(
                {
                    "device": str(manager.device),
                    "networks": {},
                    "inference_policy": "frozen",
                }
            )
        )
        manager.topology_path.write_bytes(pickle.dumps({0: "cpu:0", 1: "cpu:1"}))

    monkeypatch.setattr(SharedPolicy, "_create_ipc_handles", publish_metadata)
    name = f"frozen_ranks_{uuid4().hex}"
    owners = []
    clients = []
    try:
        for rank in range(2):
            owners.append(
                SharedPolicy(
                    name,
                    {},
                    torch.device(f"cpu:{rank}"),
                    is_owner=True,
                    local_rank=rank,
                    local_world_size=2,
                    inference_policy="frozen",
                )
            )
        for rank in range(2):
            clients.append(
                SharedPolicy(
                    name,
                    {},
                    torch.device(f"cpu:{rank}"),
                    is_owner=False,
                    inference_policy=client_mode,
                )
            )
        for rank in range(2):
            with clients[rank]._frozen.read_guard():
                assert not owners[rank]._frozen.publish({}, on_published=lambda: None)
                assert owners[1 - rank]._frozen.publish({}, on_published=lambda: None)
            assert owners[rank]._frozen.publish({}, on_published=lambda: None)

        clients.pop().close()
        peer = owners.pop()
        peer.close()
        peer.unlink()
        # Closing rank one must leave rank zero discoverable and guarded.
        clients.append(SharedPolicy(name, {}, torch.device("cpu:0"), is_owner=False))
        with clients[-1]._frozen.read_guard():
            assert not owners[0]._frozen.publish({}, on_published=lambda: None)
    finally:
        for client in reversed(clients):
            client.close()
        for owner in reversed(owners):
            owner.close()
            owner.unlink()
