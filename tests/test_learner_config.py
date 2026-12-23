"""Replacement settings change training without changing loaded rollouts."""

import copy
import hashlib
import json
from unittest.mock import Mock

import pytest
from dex_rl.config_data import config_root
import yaml

from dex_scale.learners.base import Learner
from dex_scale.learners.dex_rl import DexRLLearner
from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.orchestration.learner_manager import LearnerManager

pytestmark = pytest.mark.replay_buffer


def overlay(tmp_path, fields):
    path = tmp_path / "learner.yaml"
    path.write_text(yaml.safe_dump(fields))
    return str(path)


def dex_learner():
    learner = DexRLLearner.__new__(DexRLLearner)
    learner.config = {}
    learner.algorithm_config = {
        "policy": {"activation": "elu"},
        "rollout_horizon": 16,
        "algo_cfg": {"num_updates": 100, "normalization": {"obs": {"clip": 5}},
                     "optimizer": {"type": "torch.optim.Adam", "lr": 0.001}, "num_epochs": 4},
    }
    return learner


def test_dex_training_overlay_preserves_task_config_and_connection_contract(tmp_path):
    learner = dex_learner()
    original = copy.deepcopy(learner.algorithm_config)
    contract = learner.connection_config()
    path = overlay(tmp_path, {"algo_cfg": {"optimizer": {"lr": 0.0002}, "num_updates": 200}})
    learner._apply_learner_config(path)
    assert learner.algorithm_config["algo_cfg"]["optimizer"] == {"type": "torch.optim.Adam", "lr": 0.0002}
    assert learner.algorithm_config["algo_cfg"]["num_updates"] == 200
    assert learner.algorithm_config["algo_cfg"]["num_epochs"] == 4
    assert learner.connection_config() == contract
    assert original["algo_cfg"]["optimizer"]["lr"] == 0.001
    learner.algorithm_config["policy"]["activation"] = "relu"
    assert learner.connection_config() != contract


@pytest.mark.parametrize("algorithm", ["ppo", "sac"])
def test_shipped_yaml_task_arguments_then_overlay_reuse_native_config_validation(tmp_path, algorithm):
    from dex_rl.algos.registry import get_config_class

    config_path = config_root() / "ant" / f"dex_rl_{algorithm}_cfg.yaml"
    learner = DexRLLearner({
        "task": "Isaac-Ant-Direct", "config": str(config_path), "algorithm": algorithm,
        "policy_device": "cpu", "config_overrides": ["algo_cfg.num_updates=120"],
    })
    learner.algorithm_config = learner.load_algorithm_config()
    learner._apply_config_overrides()
    assert learner.algorithm_config['algo_cfg']['num_updates'] == 120
    contract = learner.connection_config()
    learner._apply_learner_config(overlay(tmp_path, {
        "algo_cfg": {"num_updates": 240, "optimizer": {"lr": 0.0002}},
    }))
    # Setup fingerprints declarations before the native parser materializes
    # algorithm defaults into the mutable configuration.
    assert learner.connection_config() == contract
    experiment = get_config_class(algorithm).from_dex_rl_cfg(
        learner.algorithm_config, task_id="Isaac-Ant-Direct", algorithm=algorithm,
        num_envs=8192, device="cpu", seed=42)
    assert experiment.num_updates == 240
    assert experiment.algo_cfg['optimizer']['lr'] == 0.0002


def shipped_learner(directory, algorithm, task):
    config_path = config_root() / directory / f"dex_rl_{algorithm}_cfg.yaml"
    learner = DexRLLearner({
        "task": task, "config": str(config_path), "algorithm": algorithm,
        "policy_device": "cpu", "config_overrides": [],
    })
    learner.algorithm_config = learner.load_algorithm_config()
    return learner


def test_micro_batch_overlay_is_a_field_dex_rl_reads_on_the_policy_and_the_critic(tmp_path):
    from dex_rl.algos.ppo.config import CriticConfig
    from dex_rl.algos.registry import get_config_class

    # This yaml has a critic block of its own: an overlay cannot introduce one.
    task = "Isaac-Reorient-Cube-Shadow-Direct"
    learner = shipped_learner("shadow_hand_ff", "ppo", task)
    contract = learner.connection_config()
    policy_micro = learner.algorithm_config["algo_cfg"]["minibatch_size"] // 2
    critic_micro = learner.algorithm_config["critic"]["minibatch_size"] // 2
    learner._apply_learner_config(overlay(tmp_path, {
        "algo_cfg": {"micro_batch_size": policy_micro},
        "critic": {"micro_batch_size": critic_micro},
    }))
    assert learner.connection_config() == contract
    # dex-rl refuses an algo_cfg key PPO does not read when it builds the run config, and a
    # critic key the block does not take when the critic parses its block.
    experiment = get_config_class("ppo").from_dex_rl_cfg(
        learner.algorithm_config, task_id=task, algorithm="ppo",
        num_envs=8192, device="cpu", seed=42)
    assert experiment.algo_cfg["micro_batch_size"] == policy_micro
    assert CriticConfig.from_dict(experiment.critic).micro_batch_size == critic_micro


def test_micro_batch_overlay_on_an_algorithm_without_micro_batches_is_refused_by_dex_rl(tmp_path):
    from dex_rl.algos.registry import get_config_class

    learner = shipped_learner("ant", "sac", "Isaac-Ant-Direct")
    learner._apply_learner_config(overlay(tmp_path, {"algo_cfg": {"micro_batch_size": 128}}))
    with pytest.raises(ValueError, match="does not read.*micro_batch_size"):
        get_config_class("sac").from_dex_rl_cfg(
            learner.algorithm_config, task_id="Isaac-Ant-Direct", algorithm="sac",
            num_envs=8192, device="cpu", seed=42)


@pytest.mark.parametrize("fields", [
    {"policy": {"activation": "relu"}}, {"rollout_horizon": 64},
    {"algo_cfg": {"normalization": {"obs": {"clip": 10}}}},
    {"algo_cfg": {"n_step": 4}}, {"algo_cfg": {"optimizr": {"lr": 0.001}}},
    {"buffer": {"window_mode": "trailing"}}, {"env": {"num_envs": 2048}},
    {"learner_gpus": ["cuda:1"]}, {"algo_cfg": {}},
])
def test_rollout_fields_and_unknown_paths_are_rejected(tmp_path, fields):
    with pytest.raises(ValueError, match="cannot change"):
        DexRLLearner.validate_learner_config(overlay(tmp_path, fields))


@pytest.mark.parametrize("fields", [None, ["algo_cfg"], 42, {3: "bad"}])
def test_overlay_requires_a_mapping_with_named_keys(tmp_path, fields):
    with pytest.raises(ValueError, match="mapping|strings"):
        DexRLLearner.validate_learner_config(overlay(tmp_path, fields))


def test_unknown_adapter_does_not_opt_into_training_overrides(tmp_path):
    with pytest.raises(ValueError, match="cannot change"):
        Learner.validate_learner_config(overlay(tmp_path, {"optimizer": {"lr": 0.1}}))


def test_overlay_cannot_introduce_an_absent_critic_component(tmp_path):
    learner = dex_learner()
    path = overlay(tmp_path, {"critic": {"optimizer": {"lr": 0.0002}}})
    with pytest.raises(ValueError, match="absent section 'critic'"):
        learner._apply_learner_config(path)
    assert "critic" not in learner.algorithm_config


def test_prepare_digest_compares_overlay_values_independently_of_yaml_order(tmp_path):
    manager = LearnerManager(task="test", envs_per_rollout=16, learner_gpus=["cuda:0"],
                             logdir=str(tmp_path), buffer_name="digest-probe", experiment_name="test",
                             learner="dex_rl")
    path = tmp_path / "learner.yaml"
    path.write_text("algo_cfg: {num_epochs: 4, num_updates: 200}\n")
    first = manager.validate_restart(checkpoint=None, fresh_start=True, learner_config=str(path))
    path.write_text("algo_cfg:\n  num_updates: 200\n  num_epochs: 4\n")
    assert manager.validate_restart(checkpoint=None, fresh_start=True, learner_config=str(path)) == first
    path.write_text("algo_cfg: {num_epochs: 8, num_updates: 200}\n")
    assert manager.validate_restart(checkpoint=None, fresh_start=True, learner_config=str(path)) != first


def test_manager_rejects_bad_learner_config_before_stopping_any_process(tmp_path):
    manager = LearnerManager(task="test", envs_per_rollout=16, learner_gpus=["cuda:0"],
                             logdir=str(tmp_path), buffer_name="config-probe", experiment_name="test",
                             learner="dex_rl")
    manager.stop = Mock()
    with pytest.raises(ValueError, match="cannot change"):
        manager.restart(fresh_start=True, learner_config=overlay(tmp_path, {"rollout_horizon": 4}))
    manager.stop.assert_not_called()
    path = overlay(tmp_path, {"algo_cfg": {"num_updates": 200}})
    manager.validate_restart(checkpoint=None, fresh_start=True, learner_config=path)
    manager.learner_config = path
    command = manager._build_command()
    assert command[:3] == [command[0], "-m", "dex_scale.runners.learner"]
    assert command[command.index("--learner_config") + 1] == path


def test_prepared_config_cannot_change_before_stop_or_after_process_spawn(tmp_path):
    manager = LearnerManager(task="test", envs_per_rollout=16, learner_gpus=["cuda:0"],
                             logdir=str(tmp_path), buffer_name="pinned-probe", experiment_name="test",
                             learner="dex_rl")
    manager.stop = Mock()
    manager.start = Mock()
    path = overlay(tmp_path, {"algo_cfg": {"num_updates": 200}})
    digest = manager.validate_restart(checkpoint=None, fresh_start=True, learner_config=path)
    learner = dex_learner()
    learner.config['learner_config_digest'] = digest
    overlay(tmp_path, {"algo_cfg": {"num_updates": 400}})
    with pytest.raises(ValueError, match="changed after preparation"):
        manager.restart(fresh_start=True, learner_config=path, expected_learner_config_digest=digest)
    with pytest.raises(ValueError, match="changed after preparation"):
        manager.start_replacement(fresh_start=True, learner_config=path, expected_learner_config_digest=digest)
    manager.stop.assert_not_called()
    manager.start.assert_not_called()
    with pytest.raises(ValueError, match="changed after preparation"):
        learner._apply_learner_config(path)
    assert learner.algorithm_config['algo_cfg']['num_updates'] == 100


def test_incompatible_replacement_fails_before_policy_or_storage_allocation(tmp_path, make_setup_stub):
    session = LearnerSession("config-fence", directory=tmp_path)
    generation = session.begin()
    session.publish_ready(generation, config_digest=hashlib.sha256(json.dumps({"policy": "old"}).encode()).hexdigest())
    session.invalidate(generation)
    session.finish(generation)
    session.release_owner()
    learner = make_setup_stub(
        _session=session, config={"run_name": "new"},
        load_algorithm_config=lambda: {"policy": "different"}, connection_config=lambda: {"policy": "different"},
        create_policy=Mock(), create_storage=Mock(),
    )
    try:
        with pytest.raises(ValueError, match="loaded rollout contract"):
            Learner.setup(learner)
        learner.create_policy.assert_not_called()
        learner.create_storage.assert_not_called()
        with session.attach() as endpoint:
            assert endpoint is None
    finally:
        session.invalidate(learner._connection_generation)
        session.finish(learner._connection_generation)
        session.release_owner()


def test_failed_replacement_keeps_previous_contract_for_next_attempt(tmp_path):
    session = LearnerSession("config-retry", directory=tmp_path)
    generation = session.begin()
    session.publish_ready(generation, config_digest="original")
    for _ in range(2):
        session.invalidate(generation)
        session.finish(generation)
        session.release_owner()
        generation = session.begin()
        assert session.read().config_digest == "original"
        with pytest.raises(ValueError, match="loaded rollout contract"):
            session.validate_config(generation, "incompatible")
        with pytest.raises(ValueError, match="loaded rollout contract"):
            session.publish_ready(generation, config_digest="incompatible")
        assert session.read().state == "starting"
    session.validate_config(generation, "original")
    session.publish_ready(generation, config_digest="original")
    session.release_owner()
