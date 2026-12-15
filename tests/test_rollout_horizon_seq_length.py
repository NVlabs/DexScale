"""Policy assembly refuses a horizon that the BPTT window does not tile.

With ``rollout_horizon`` 24 and ``seq_length`` 16 the per-window RNN snapshot
buffer held one window while the loop indexed a second, and every rollout
died on its first fill with ``IndexError: index 1 is out of bounds``; the
learner then waited forever for a block that never arrived.
"""

from types import SimpleNamespace

import pytest
from dex_rl.config_data import config_root
from dex_rl.utils.env import EnvInfo
from neural_blocks.utils.yaml_load import load_yaml

from dex_scale.rollouts.dex_rl import DexRLRollout


@pytest.mark.parametrize("horizon", [6, 8])
def test_rollout_assembly_requires_horizon_tiled_by_sequence(
    monkeypatch: pytest.MonkeyPatch,
    horizon: int,
) -> None:
    config_path = config_root() / "shadow_hand_lstm/dex_rl_ppo_cfg.yaml"
    cfg = load_yaml(str(config_path))
    cfg["critic"] = None
    cfg["rollout_horizon"] = horizon
    cfg["algo_cfg"]["seq_length"] = 4
    graph = cfg["policy"]["graph"]
    graph["encoder"].update(lstm_units=8, mlp_units=[8])
    graph["action_head"]["input_dim"] = 8
    graph["value_head"]["input_dim"] = 8
    rollout = DexRLRollout({"task": "stub", "device": "cpu", "envs_per_rollout": 2})
    rollout._cfg = cfg
    rollout.env = SimpleNamespace(obs_groups=None)
    monkeypatch.setattr(EnvInfo, "from_env", lambda *args, **kwargs: EnvInfo(obs_dim=2, action_dim=1, critic_obs_dim=0))

    if horizon == 6:
        with pytest.raises(ValueError, match="decision_horizon=6 must be divisible by decision_seq_length=4"):
            rollout.create_policy_wrapper()
        assert rollout.storage is None
    else:
        rollout.create_policy_wrapper()
        assert rollout.rollout_policy.decision_horizon == 8
        assert rollout.rollout_policy.decision_seq_length == 4
        assert rollout.rollout_policy.decision_snapshot_stride == 4
