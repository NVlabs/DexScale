"""Host config validation does not load learner tensor or algorithm code."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from dex_scale.cluster.config import NodeConfig
from dex_scale.replay_buffers.config import BufferConfig


def test_real_experiment_config_load_does_not_import_training_runtime() -> None:
    pytest.importorskip("dextrah")
    pytest.importorskip("fabrics_sim")
    root = Path(__file__).resolve().parents[1]
    script = """
import sys
from dex_scale.cluster.helpers import load_config
config = load_config(sys.argv[1])
assert config.tasks == ['Dextrah-KukaAllegro-Pose-Lift-Program']
assert config.get_per_node().buffer_args['learner_read'] == 'zero_copy'
assert 'torch' not in sys.modules
assert 'dex_rl' not in sys.modules
assert 'dex_scale.replay_buffers.tensor_store' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(root / "experiments/configs/dex.py")],
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("read", ["zero_copy", "copy_out"])
@pytest.mark.parametrize("locality", ["require", "prefer"])
@pytest.mark.parametrize("seed", [None, 0, 123])
def test_host_and_runtime_accept_the_same_mechanism_settings(read: str, locality: str, seed: int | None) -> None:
    options = {"learner_read": read, "claim_locality": locality, "seed": seed}
    node = NodeConfig(
        rollout_gpus=["cuda:0"],
        learner_gpus=["cuda:1"],
        envs_per_rollout=8,
        replay_buffer={"capacity_slots": 16, **options},
    )
    runtime = BufferConfig.from_dict(node.buffer_args)
    assert runtime.learner_read == read
    assert runtime.claim_locality == locality
    assert runtime.seed == seed
    assert runtime.round_slots == 8


@pytest.mark.parametrize(
    "options",
    [
        {"learner_read": "invalid"},
        {"claim_locality": "invalid"},
        {"seed": -1},
        {"seed": True},
        {"seed": 1.5},
        {"seed": "42"},
        {"unknown_setting": 1},
    ],
)
def test_host_and_runtime_reject_the_same_bad_mechanism_settings(options: dict) -> None:
    with pytest.raises((TypeError, ValueError)):
        NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:1"],
            envs_per_rollout=8,
            replay_buffer={"capacity_slots": 16, **options},
        )
    with pytest.raises((TypeError, ValueError)):
        BufferConfig.from_dict(options)


def test_runtime_still_constructs_and_validates_replay_plugins() -> None:
    resolved = BufferConfig(
        retention={"type": "dex_rl.buffers.retention.KeepKUses", "k": 2},
        learner_read="copy_out",
        window_mode="logical",
    )
    assert resolved.replay_rules().retention.k == 2
    with pytest.raises(ValueError, match="requires retaining replay"):
        BufferConfig(window_mode="logical")
    with pytest.raises(ValueError, match="legal_reads"):
        BufferConfig(retention={"type": "KeepUntilStale", "max_version_gap": 2}, learner_read="zero_copy")
    with pytest.raises((TypeError, ValueError)):
        BufferConfig(retention={"type": "KeepKUses", "k": 0})
