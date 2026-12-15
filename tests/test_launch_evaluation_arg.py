# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``ExperimentConfig.evaluation`` reaches the orchestrator as one ``--evaluation`` JSON arg."""

import json
from unittest.mock import patch

import pytest

pytest.importorskip("requests")

from dex_scale.cluster.config import EvaluationConfig
from dex_scale.orchestration.evaluation_manager import EvaluationSettings
from tests.test_cluster_commands import _test_config


@patch("dex_scale.cluster.commands.launch.run_setup")
@patch("dex_scale.cluster.commands.launch.DexScaleClient")
def test_launch_omits_evaluation_when_unset(MockClient, mock_setup):
    from dex_scale.cluster.commands.launch import _build_orchestrator_args

    args = _build_orchestrator_args(_test_config(), rank=0, world_size=1, master_addr="localhost")
    assert "--evaluation" not in args


@patch("dex_scale.cluster.commands.launch.run_setup")
@patch("dex_scale.cluster.commands.launch.DexScaleClient")
def test_launch_forwards_evaluation_settings_verbatim(MockClient, mock_setup):
    from dex_scale.cluster.commands.launch import _build_orchestrator_args

    config = _test_config(
        learner="dex_rl_ppo", rollout="dex_rl_ppo",
        evaluation=EvaluationConfig(
            every_checkpoints=3,
            num_envs=32,
            num_episodes=16,
            video_source="visualizer:kit",
            success_key="in_success_region",
            wandb=False,
        ),
    )
    args = _build_orchestrator_args(config, rank=0, world_size=1, master_addr="localhost")
    payload = args[args.index("--evaluation") + 1]
    settings = EvaluationSettings.from_json(payload)
    assert settings.every_checkpoints == 3
    assert settings.num_envs == 32 and settings.num_episodes == 16
    assert settings.video_source == "visualizer:kit"
    assert settings.success_key == "in_success_region"
    assert settings.wandb is False
    assert json.loads(payload)["gpu"] is None


def test_evaluation_config_rejects_bad_video_source_at_build_time():
    config = _test_config(learner="dex_rl_ppo", rollout="dex_rl_ppo", evaluation=EvaluationConfig(video_source="rgb_array"))
    with pytest.raises(ValueError, match="video_source"):
        config.build_evaluation_json()
