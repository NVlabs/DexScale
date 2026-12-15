# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""A frozen policy-library snapshot (``wandb-artifact://.../nn/<file>``) reads like a local run
directory once ``localize_checkpoint`` has fetched it: play/eval find the run config beside ``nn/``
and local replay pins find the launch config above it. Artifact URI provenance instead
follows the source run, covered in test_revision_pins.py."""

import yaml

from dex_scale.utils import checkpoint_spec, revision_pins

SPEC = "wandb-artifact://example-entity/lift_runs/lift_v1:v2/nn/latest_run.pth"


def test_localize_passes_local_paths_through_and_hands_run_refs_to_dex_rl(monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    # Local paths never touch W&B; dex-rl ``wandb:`` run refs resolve through dex-rl's own downloader.
    assert checkpoint_spec.localize_checkpoint("logs/x/nn/latest.pth") == "logs/x/nn/latest.pth"
    resolver = Mock(return_value="/node/dex_rl_ckpt/nn/best_run.pth")
    monkeypatch.setitem(sys.modules, "dex_rl.utils.checkpoint", SimpleNamespace(resolve_checkpoint=resolver))
    assert checkpoint_spec.localize_checkpoint("wandb:example/p/run#best:adr50") == "/node/dex_rl_ckpt/nn/best_run.pth"
    resolver.assert_called_once_with("wandb:example/p/run#best:adr50")


def test_localize_uses_the_learner_deps_root_as_its_cache(monkeypatch, tmp_path):
    seen = {}

    def fake_resolve(spec, root):
        seen.update(spec=spec, root=root)
        return str(tmp_path / "wandb_artifacts" / "lift_v1-v2" / "nn" / "latest_run.pth")

    monkeypatch.setattr(checkpoint_spec, "resolve_checkpoint_spec", fake_resolve)
    monkeypatch.setenv(checkpoint_spec.CACHE_ROOT_ENV, str(tmp_path))
    assert checkpoint_spec.localize_checkpoint(SPEC).endswith("nn/latest_run.pth")
    assert seen == {"spec": SPEC, "root": str(tmp_path)}
    monkeypatch.delenv(checkpoint_spec.CACHE_ROOT_ENV)
    assert checkpoint_spec.default_cache_root() == "/tmp"


def test_recorded_dependencies_reads_the_launch_config_beside_a_localized_snapshot(tmp_path):
    root = tmp_path / "wandb_artifacts" / "lift_v1-v2"
    (root / "nn").mkdir(parents=True)
    (root / "nn" / "latest_run.pth").write_bytes(b"w")
    deps = [{"path": "dex", "branch": "develop", "resolved_commit": "abc1234"}]
    (root / revision_pins.LAUNCH_CONFIG).write_text(yaml.safe_dump({"resolved_dependencies": deps}))
    assert revision_pins.recorded_dependencies(str(root / "nn" / "latest_run.pth")) == deps


def test_recorded_dependencies_is_none_for_a_localized_snapshot_without_a_launch_config(tmp_path):
    root = tmp_path / "a-v0"
    (root / "nn").mkdir(parents=True)
    (root / "nn" / "latest_run.pth").write_bytes(b"w")
    assert revision_pins.recorded_dependencies(str(root / "nn" / "latest_run.pth")) is None
