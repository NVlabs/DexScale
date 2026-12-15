"""W&B records the algorithm config the learner runs, not only the YAML it loaded.

``_setup_wandb`` snapshots ``algorithm_config`` before ``create_policy``; dex-rl fills
``algo_cfg.replay`` / ``planner`` from the algorithm's table while the run config is
built, so a YAML that omits them would leave W&B without the rules in force.
"""
import copy
from types import SimpleNamespace
from unittest.mock import MagicMock

from dex_rl.config_data import config_root
import pytest

from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.utils import wandb_utils

pytestmark = [pytest.mark.replay_buffer]

ANT_YAML = config_root() / "ant" / "dex_rl_ppo_cfg.yaml"
ANT_ENV_INFO = {"obs_shape": (36,), "action_shape": (8,), "obs_groups": {"obs": ["policy"], "states": []},
                "obs_space_shapes": {"policy": (36,)}, "obs_shape_metadata": {"is_dict": False}}
PPO_RULES = {"sampling": "OldestFirst", "retention": "FreeAfterUse", "flow_control": "NoFlowControl"}


class FakeWandb:
    """The wandb surface the learner touches: init snapshots the config, config.update overlays it."""

    def __init__(self):
        self.run = None
        self.init_config = None
        self.live = None
        self.updates = []
        self.config = SimpleNamespace(update=self._update)
        self.Settings = lambda **kwargs: kwargs

    def init(self, *, config, **kwargs):
        self.init_config = copy.deepcopy(config)           # a snapshot: later edits to the dict never reach W&B
        self.live = copy.deepcopy(config)
        self.run = SimpleNamespace(url="https://wandb.test/run")

    def _update(self, config, allow_val_change=False):
        self.updates.append(allow_val_change)
        self.live.update(copy.deepcopy(config))

    def define_metric(self, *args, **kwargs):
        pass

    def log(self, *args, **kwargs):
        pass


def _wired_for_setup(fake: FakeWandb, monkeypatch, tmp_path) -> DexRLLearner:
    monkeypatch.setattr(wandb_utils, "wandb", fake)
    monkeypatch.setattr("dex_scale.utils.ipc.signal_ready", lambda name: name)
    learner = DexRLLearner({
        "task": "Isaac-Ant-Direct", "config": str(ANT_YAML), "algorithm": "ppo", "config_overrides": [],
        "envs_per_rollout": 8192, "policy_device": "cpu", "seed": 0, "use_buffer": False,
        "wandb_project": "dex_scale_tests", "run_name": "wandb_config", "logdir": str(tmp_path),
    })
    learner._discover_env_info = MagicMock(return_value=ANT_ENV_INFO)
    learner.get_networks_for_sharing = MagicMock(return_value=None)
    learner._dispatch_hooks_setup_complete = MagicMock()
    return learner


def test_setup_overlays_the_resolved_algorithm_config_on_the_wandb_run(monkeypatch, tmp_path):
    fake = FakeWandb()
    learner = _wired_for_setup(fake, monkeypatch, tmp_path)
    learner.setup()
    # The YAML states no replay rules or planner, so the init snapshot had none...
    assert not {"replay", "planner"} & set(fake.init_config["algo_cfg"])
    # ...and after create_policy the run config carries what the algorithm resolved.
    assert fake.live["algo_cfg"]["replay"] == PPO_RULES
    assert fake.live["algo_cfg"]["planner"] == "EpochPermutation"
    assert fake.live["algo_cfg"] == learner._exp.algo_cfg
    assert fake.updates == [True]                          # algo_cfg already existed: allow_val_change
    assert (tmp_path / "wandb_config" / "wandb_url.txt").read_text() == "https://wandb.test/run"


def test_overlay_is_rank_zero_only_and_needs_a_run(monkeypatch):
    fake = FakeWandb()
    monkeypatch.setattr(wandb_utils, "wandb", fake)
    wandb_utils.update_wandb_config({"algo_cfg": {"planner": "EpochPermutation"}})      # no run yet
    fake.init(config={"algo_cfg": {}})
    wandb_utils.update_wandb_config(None)
    wandb_utils.update_wandb_config({"algo_cfg": {"planner": "EpochPermutation"}}, rank=1)
    assert fake.updates == [] and fake.live == {"algo_cfg": {}}
    wandb_utils.update_wandb_config({"algo_cfg": {"planner": "EpochPermutation"}})
    assert fake.live == {"algo_cfg": {"planner": "EpochPermutation"}}
