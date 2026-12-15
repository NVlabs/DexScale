# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""The launch record reaches W&B as a file even when its config mirror is rejected."""

import types
from unittest.mock import MagicMock

import yaml

from dex_scale.utils import wandb_utils


def _fake_wandb(reject_nested_artifacts=True):
    fake = types.ModuleType("wandb")
    fake.run = object()
    fake.save = MagicMock()
    calls = []

    def _has_nested_artifact(value):  # W&B's rule: a nested STRING that starts with the artifact scheme
        if isinstance(value, dict):
            return any(_has_nested_artifact(v) for v in value.values())
        return isinstance(value, str) and value.startswith("wandb-artifact://")

    def update(payload, allow_val_change=False):
        if reject_nested_artifacts and _has_nested_artifact(payload):
            raise ValueError("Instances of wandb.Artifact can only be top level keys in a run's config")
        calls.append(payload)

    fake.config = types.SimpleNamespace(update=update)
    fake.calls = calls
    return fake


def test_record_is_saved_first_and_artifact_refs_are_mirrored_as_text(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "dex_scale_launch_config.yaml").write_text(
        yaml.safe_dump({"checkpoint": "wandb-artifact://example-entity/lift_runs/x:v0/nn/latest.pth", "seed": 42})
    )
    fake = _fake_wandb()
    monkeypatch.setattr(wandb_utils, "wandb", fake)
    wandb_utils.upload_run_config(str(tmp_path), "run", rank=0)
    fake.save.assert_called_once()
    assert (
        fake.calls
        and fake.calls[0]["dex_scale"]["checkpoint"]
        == "ref:wandb-artifact://example-entity/lift_runs/x:v0/nn/latest.pth"
    )
    assert "Uploaded launch config" in capsys.readouterr().out


def test_mirror_failure_does_not_cost_the_file(tmp_path, monkeypatch, capsys):
    run = tmp_path / "run"
    run.mkdir()
    (run / "dex_scale_launch_config.yaml").write_text(yaml.safe_dump({"seed": 42}))
    fake = _fake_wandb()
    fake.config = types.SimpleNamespace(update=MagicMock(side_effect=RuntimeError("mirror down")))
    monkeypatch.setattr(wandb_utils, "wandb", fake)
    wandb_utils.upload_run_config(str(tmp_path), "run", rank=0)
    fake.save.assert_called_once()
    out = capsys.readouterr().out
    assert "Uploaded launch config" in out and "mirror failed" in out
