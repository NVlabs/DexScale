# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Tests for the per-run evaluation record contract (eval/eval.json)."""

import json
import os
import time

import pytest

from dex_scale.utils import eval_records
from dex_scale.utils.eval_records import EvalRecord


def _record(record_id="r1", iteration=100, success=0.5, status="ok", clips=()):
    return EvalRecord(
        record_id=record_id,
        checkpoint=f"/x/nn/last_run_ep_{iteration}_rew_1.0.pth",
        iteration=iteration,
        task="Isaac-Ant-Direct",
        num_envs=8,
        num_episodes=16,
        env_steps=4000,
        elapsed_s=12.5,
        ep_rew_mean=123.4,
        ep_len_mean=250.0,
        info_means={"in_success_region": success},
        success_key="in_success_region",
        success_rate=success,
        clips=list(clips),
        wandb_logged=False,
        status=status,
    )


def test_read_missing_file_is_empty_history(tmp_path):
    assert eval_records.read_eval_records(tmp_path) == []
    assert eval_records.eval_summary(tmp_path) is None


def test_append_then_read_roundtrip_preserves_order(tmp_path):
    eval_records.append_eval_record(tmp_path, _record("a", 100))
    eval_records.append_eval_record(tmp_path, _record("b", 200, success=0.75))
    records = eval_records.read_eval_records(tmp_path)
    assert [r["record_id"] for r in records] == ["a", "b"]
    assert records[1]["success_rate"] == 0.75
    payload = json.loads(eval_records.eval_file(tmp_path).read_text())
    assert payload["schema_version"] == eval_records.SCHEMA_VERSION
    assert not eval_records.eval_file(tmp_path).with_suffix(".json.tmp").exists()


def test_summary_exposes_latest_history_and_clips(tmp_path):
    eval_records.append_eval_record(tmp_path, _record("a", 100, success=0.2))
    eval_records.append_eval_record(tmp_path, _record("b", 200, success=0.6, clips=["b_0000.mp4"]))
    summary = eval_records.eval_summary(tmp_path)
    assert summary["count"] == 2
    assert summary["latest"]["record_id"] == "b"
    assert summary["clips"] == ["b_0000.mp4"]
    assert summary["success_key"] == "in_success_region"
    assert [h["iteration"] for h in summary["history"]] == [100, 200]
    assert [h["success_rate"] for h in summary["history"]] == [0.2, 0.6]


def test_schema_mismatch_is_loud(tmp_path):
    eval_records.eval_dir(tmp_path).mkdir(parents=True)
    eval_records.eval_file(tmp_path).write_text(json.dumps({"schema_version": 99, "records": []}))
    with pytest.raises(ValueError, match="schema_version"):
        eval_records.read_eval_records(tmp_path)


def test_checkpoint_iteration_parses_periodic_names_only():
    assert eval_records.checkpoint_iteration("nn/last_ant_ep_300_rew_12.5000.pth") == 300
    assert eval_records.checkpoint_iteration("nn/best_ant.pth") is None


def test_find_latest_checkpoint_by_mtime(tmp_path):
    assert eval_records.find_latest_checkpoint(tmp_path) is None
    nn = tmp_path / "nn"
    nn.mkdir()
    assert eval_records.find_latest_checkpoint(tmp_path) is None
    older = nn / "last_run_ep_100_rew_1.0.pth"
    newer = nn / "last_run_ep_200_rew_2.0.pth"
    older.write_bytes(b"x")
    newer.write_bytes(b"y")
    (nn / "best_run.pth").write_bytes(b"z")
    now = time.time()
    os.utime(older, (now - 100, now - 100))
    os.utime(newer, (now, now))
    assert eval_records.find_latest_checkpoint(tmp_path) == (str(newer), 200)


def test_new_record_id_carries_iteration():
    assert eval_records.new_record_id(42).startswith("iter42_")
    assert eval_records.new_record_id(None).startswith("eval_")


def test_record_ids_are_unique_within_a_second():
    ids = {eval_records.new_record_id(100) for _ in range(50)}
    assert len(ids) == 50 and all(i.startswith("iter100_") for i in ids)
