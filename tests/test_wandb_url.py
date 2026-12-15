# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""The dashboard's W&B links come from ``get_wandb_url``; it must read the run URL
through the API wandb 0.29 still provides (``Run.url``, not ``Run.get_url()``)."""

from types import SimpleNamespace

import pytest

from dex_scale.utils import wandb_utils

wandb = pytest.importorskip("wandb")


def test_url_read_via_property(monkeypatch):
    run = SimpleNamespace(url="https://wandb.ai/e/p/runs/abc")
    monkeypatch.setattr(wandb_utils.wandb, "run", run)
    assert wandb_utils.get_wandb_url() == "https://wandb.ai/e/p/runs/abc"


def test_none_without_active_run(monkeypatch):
    monkeypatch.setattr(wandb_utils.wandb, "run", None)
    assert wandb_utils.get_wandb_url() is None


def test_installed_wandb_run_exposes_url():
    """Fails loudly if a wandb upgrade drops the property this code depends on."""
    assert isinstance(getattr(wandb.sdk.wandb_run.Run, "url"), property)
