"""Checkpoints record their consumed inputs as a ledger; a missing or changed record never stops a run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from dex_rl.core.modification import Modification
from dex_rl.utils.distributed import DistributedContext

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.lifecycle.modification import LiveLearnerModification, atomic_json


def learner(tmp_path: Path, **inputs: str) -> DexRLLearner:
    owner = DexRLLearner({"task": "asset-lineage-test", "logdir": str(tmp_path), **inputs})
    owner.run_name = "run"
    owner._asset_pins = {
        "objects": "hf://datasets/test/assets@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/objects/objects"
    }
    owner._asset_lineage = {}
    owner._exp = SimpleNamespace(algorithm="test", save_interval=3, to_dict=lambda: {})
    owner._dist_ctx = DistributedContext(device="cpu")
    owner.algo = SimpleNamespace(
        action_chunk_size=1,
        writes_rank_shards=False,
        completed_updates=7,
        global_transitions=lambda: None,
        prepare_checkpoint=lambda: None,
        checkpoint_state=lambda: {"weight": torch.ones(1)},
        apply_modification=Mock(),
    )
    owner._setup_checkpointing()
    return owner


def saved_extra(owner: DexRLLearner) -> dict:
    path = owner._checkpoint_manager.save_final(7, owner.algo)
    return torch.load(path, map_location="cpu", weights_only=True)["extra_state"]


def entry(ref: str, sha256: str) -> dict:
    return {"checkpoint": {"ref": ref, "file": Path(ref).name, "sha256": sha256}, "asset_pins": {}, "asset_lineage": {}}


@pytest.mark.parametrize(
    "restored", [{}, {"asset_lineage": {}}, {"asset_lineage": {"teacher": entry("t.pth", "b" * 64)}}]
)
def test_a_resume_keeps_the_restored_record_and_adds_this_launchs_inputs(tmp_path: Path, restored: dict) -> None:
    owner = learner(tmp_path)
    owner._asset_lineage = {"init_policy": entry("init.pth", "c" * 64)}
    # A checkpoint with pins but no lineage (live-swapped or older runs) resumes too.
    owner._check_extra_state({"asset_pins": owner._asset_pin_state(), **restored})
    expected = {**restored.get("asset_lineage", {}), "init_policy": entry("init.pth", "c" * 64)}
    assert saved_extra(owner)["asset_lineage"] == expected


@pytest.mark.parametrize("matching_pins, application_fails", [(False, False), (True, False), (True, True)])
def test_live_checkpoint_edit_applies_a_policy_trained_on_other_trees_and_records_the_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    matching_pins: bool,
    application_fails: bool,
) -> None:
    import wandb

    monkeypatch.setattr(wandb, "run", None)
    experiment = {"task_args": {}}
    monkeypatch.setenv("DEX_SCALE_LAUNCH_METADATA", json.dumps({"experiment": experiment}))
    owner = learner(tmp_path)
    owner.policy_manager = None
    pins = owner._asset_pin_state()
    if not matching_pins:
        pins["objects"] += "/other"
    swapped_lineage = {"teacher": entry("teacher.pth", "d" * 64)}
    checkpoint = {"extra_state": {"asset_pins": pins, "asset_lineage": swapped_lineage}}
    path = tmp_path / "input.pth"
    torch.save(checkpoint, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    owner.algo.prepare_modification = Mock(return_value=Modification({}, checkpoint, False))
    if application_fails:
        owner.algo.apply_modification.side_effect = RuntimeError("partial application failed")
    session = LearnerSession("modify", directory=tmp_path)
    generation = session.begin()
    session.publish_ready(generation)
    handler = LiveLearnerModification(owner, session=session, generation=generation)
    handler.mailbox.directory.mkdir(mode=0o700, exist_ok=True)
    atomic_json(
        handler.mailbox.request,
        {
            "operation_id": "edit",
            "experiment": experiment,
            "generations": {"node": generation},
            "checkpoint": str(path),
        },
    )
    try:
        if application_fails:
            with pytest.raises(RuntimeError, match="partial application failed"):
                handler.process(None)
        else:
            handler.process(None)
        result = json.loads((handler.mailbox.directory / "edit.json").read_text())
        assert result["ok"] is not application_fails
        owner.algo.apply_modification.assert_called_once()
        # The swap is recorded with the input's own pins, even when applying it failed part way.
        assert saved_extra(owner)["asset_lineage"] == {
            "live_checkpoint": {
                "checkpoint": {"ref": str(path), "file": "input.pth", "sha256": digest},
                "asset_pins": pins,
                "asset_lineage": swapped_lineage,
            }
        }
    finally:
        session.release_owner()


def test_a_run_without_trees_records_an_input_added_after_startup(tmp_path: Path) -> None:
    owner = learner(tmp_path)
    owner._asset_pins = {}
    owner._checkpoint_manager = None
    owner._setup_checkpointing()
    assert "extra_state" not in torch.load(
        owner._checkpoint_manager.save_final(7, owner.algo), map_location="cpu", weights_only=True
    )
    owner.checkpoint_input_applied("swap.pth", "e" * 64, {})
    assert saved_extra(owner) == {"asset_lineage": {"live_checkpoint": entry("swap.pth", "e" * 64)}}
