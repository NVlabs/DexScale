"""Storage-identity IPC contract: tensors that share a storage on the owner
reattach as views of ONE opened storage — on any torch/CUDA build.

Guards the dextrah-teacher regression: the cuDNN LSTM flat-weight buffer is one
storage, but per-tensor opens on torch 2.5.x return distinct mappings, splitting
it and killing the alias. publish/attach_cuda_tensors open each storage once.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from dex_scale.utils.ipc import attach_cuda_tensors, publish_cuda_tensors

CUDA = torch.cuda.is_available()


@pytest.mark.skipif(not CUDA, reason="Requires CUDA")
def test_publish_dedups_flat_lstm_storage():
    m = nn.LSTM(64, 128, batch_first=True).cuda()
    m.flatten_parameters()                      # 4 weights → one flat buffer
    named = dict(m.named_parameters())
    payload = publish_cuda_tensors(named)
    assert len(payload["tensors"]) == len(named)           # every name recorded
    assert len(payload["storages"]) == 1                   # shared once
    assert {t["sid"] for t in payload["tensors"].values()} == set(payload["storages"])


@pytest.mark.skipif(not CUDA, reason="Requires CUDA")
def test_attach_opens_shared_storage_once(monkeypatch):
    """Force torch 2.5.x behavior (fresh mapping per open) and verify attach
    still gives all views of one storage by opening it exactly once."""
    dev = "cuda:0"
    storage_cls = type(torch.empty(0, dtype=torch.uint8, device=dev).untyped_storage())
    opens = {"n": 0}

    def fresh_mapping(cls, *handle):
        opens["n"] += 1
        return torch.empty(4096, dtype=torch.float32, device=dev).untyped_storage()

    monkeypatch.setattr(storage_cls, "_new_shared_cuda", classmethod(fresh_mapping))
    payload = {
        "storages": {111: ("fake_handle",)},
        "tensors": {
            "weight_ih_l0": {"sid": 111, "shape": (16, 16), "dtype": "torch.float32",
                             "storage_offset": 0,   "stride": (16, 1)},
            "weight_hh_l0": {"sid": 111, "shape": (16, 16), "dtype": "torch.float32",
                             "storage_offset": 256, "stride": (16, 1)},
        },
    }
    out = attach_cuda_tensors(payload, dev)
    assert opens["n"] == 1, "shared storage must be opened exactly once"
    assert (out["weight_ih_l0"].untyped_storage().data_ptr()
            == out["weight_hh_l0"].untyped_storage().data_ptr())
