"""Own-run recovery agrees on bundle contents, not a mutable W&B reference or cache path."""

import hashlib
import json
import multiprocessing
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch.distributed as dist
from dex_rl.utils.recovery import RecoveredBundle

from dex_scale.learners.dex_rl import DexRLLearner


def _resume_rank(rank: int, root: str, scenario: str, elastic: bool, explicit: bool = False) -> None:
    backend = None
    if elastic:
        from dex_scale.elastic.collectives import ElasticCollectives
        native = Mock()
        native.unique_id.return_value = b"cpu-test-id"
        def initialize(_identifier, *, rank, size):
            native.rank, native.size = rank, size
        native.initialize.side_effect = initialize
        # Only NCCL allocation is substituted; membership and byte votes use real Gloo.
        with patch("dex_scale.elastic.collectives.NCCLCommunicator", return_value=native):
            backend = ElasticCollectives(store=dist.FileStore(f"{root}/store", 2), run_id="recovery",
                                         worker_id=f"w{rank}", device="cpu", timeout=timedelta(seconds=15))
            backend.transition(before=(), after=("w0", "w1"), generation=1)
    else:
        dist.init_process_group(
            "gloo", init_method=f"file://{root}/store", rank=rank, world_size=2, timeout=timedelta(seconds=15)
        )
    learner = DexRLLearner(
        {
            "task": "Ant",
            "distributed": True,
            "rank": rank,
            "resume_own_run": True,
            "wandb_entity": "e",
            "wandb_project": "p",
            "wandb_run_id": "same-mutable-run",
        }
    )
    if elastic:
        from dex_rl.utils.distributed import DistributedContext
        learner.collective_context = DistributedContext(device="cpu", global_rank=rank, world_size=2, backend=backend)
        learner.config["elastic_connection"] = {"generation": 1}
    # Even the same update can be overwritten with different checkpoint/sidecar bytes.
    digest = "b" * 64 if scenario == "changed" and rank == 1 else "a" * 64
    bundle = RecoveredBundle(f"/node-{rank}/cache/nn/latest.pth", 10, digest)
    if scenario == "absent" and rank == 1:
        bundle = None
    error = RuntimeError("download failed") if scenario == "error" and rank == 1 else None
    if explicit:
        learner.config["resume_own_run"] = False
        learner.config["checkpoint"] = "wandb:e/p/run"
        downloaded = Path(root, f"rank-{rank}.pth")
        downloaded.write_bytes(b"changed" if scenario == "changed" and rank == 1 else b"checkpoint")
        lookup = patch("dex_scale.learners.base.localize_checkpoint", return_value=str(downloaded), side_effect=error)
    else:
        lookup = patch("dex_scale.learners.base.own_run_checkpoint", return_value=bundle, side_effect=error)
    try:
        with lookup:
            try:
                path = learner._resume_spec()
                result = {"path": path, "restored": learner._restored_checkpoint}
            except RuntimeError as exc:
                result = {"error": str(exc)}
        Path(root, f"rank-{rank}.json").write_text(json.dumps(result))
    finally:
        if backend is not None:
            backend.close()
        else:
            dist.destroy_process_group()


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("scenario", ["same", "changed", "absent", "error"])
def test_initial_cohort_agrees_before_any_checkpoint_load(tmp_path: Path, scenario: str, elastic: bool) -> None:
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_resume_rank, args=(rank, str(tmp_path), scenario, elastic)) for rank in range(2)]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(30)
            assert process.exitcode == 0, "recovery vote hung or crashed"
        results = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
        if scenario == "same":
            assert [result["path"] for result in results] == [f"/node-{rank}/cache/nn/latest.pth" for rank in range(2)]
            assert {result["restored"] for result in results} == {f"10:{'a' * 64}"}
        else:
            assert all("error" in result for result in results)
            assert results[0]["error"] == results[1]["error"]
            assert (
                "download failed" in results[0]["error"]
                if scenario == "error"
                else "different resume" in results[0]["error"]
            )
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join(5)


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("scenario", ["same", "changed", "error"])
def test_mutable_remote_reference_agrees_on_downloaded_bytes(tmp_path: Path, scenario: str, elastic: bool) -> None:
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_resume_rank, args=(rank, str(tmp_path), scenario, elastic, True))
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(30)
            assert process.exitcode == 0, "explicit checkpoint vote hung or crashed"
        results = [json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2)]
        if scenario == "same":
            assert {result["restored"] for result in results} == {hashlib.sha256(b"checkpoint").hexdigest()}
            assert [result["path"] for result in results] == [str(tmp_path / f"rank-{rank}.pth") for rank in range(2)]
        else:
            assert all("error" in result for result in results)
            assert results[0]["error"] == results[1]["error"]
            assert ("download failed" if scenario == "error" else "different resume") in results[0]["error"]
    finally:
        for process in processes:
            if process.is_alive():
                process.kill()
            process.join(5)
