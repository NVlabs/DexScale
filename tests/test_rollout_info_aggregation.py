"""Scalar info averages contributions since the previous read."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.replay_buffers.shared_gpu_storage import SharedGPUStorage
from dex_scale.replay_buffers.shared_metadata import SharedMetadata


def test_adr_averages_contributing_horizons_and_omits_empty_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    # CPU arithmetic fixture; CUDA ordering is covered by the IPC aggregate tests.
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(synchronize=lambda: None))
    metadata = SharedMetadata(f"adr_metrics_{uuid4().hex}", 8)
    tensor = torch.zeros(4)
    writer = SimpleNamespace(
        role="writer",
        verbose=False,
        slot_manager=SimpleNamespace(metadata=metadata),
        _aggregate_shard_for_writer=lambda: 0,
        _get_shard_extra_tensor=lambda shard, name: tensor,
    )
    learner = SimpleNamespace(device="cpu", distributed=False, _elastic=None)

    def contribute(value: float) -> None:
        SharedGPUStorage.commit_scalar_aggregates(writer, {"info_adr_num_increments": torch.full((4,), value)})

    def read() -> float | None:
        with metadata:
            info = {"info_adr_num_increments": tensor.clone()}
            count = metadata.get_shard_contributions(0)
            tensor.zero_()
            metadata.reset_shard_contributions(0)
        metrics, _ = DexRLLearner._reduce_episode_metrics(
            learner, {"adr_num_increments": {"is_scalar_aggregate": True}}, info, count, (0, 0))
        return metrics.get("Info/adr_num_increments")

    try:
        contribute(20.0)
        contribute(40.0)
        contribute(40.0)
        assert read() == pytest.approx(100.0 / 3)
        assert read() is None
        # An update with only the lower-ADR rollout contributing reports 20.
        # There is no retained latest-value record of the other rollout here.
        contribute(20.0)
        assert read() == 20.0
    finally:
        metadata.close()
        metadata.unlink()
