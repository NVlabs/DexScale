"""Independent implementations survive configuration and submission boundaries."""

import atexit
import json
import sys
from collections import UserDict
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock

import pytest

from dex_scale.cluster.config import ExperimentConfig, NodeConfig
from dex_scale.orchestration.single_task_orchestrator import SingleTaskOrchestrator


def config(**selection):
    return ExperimentConfig(
        name="roles", tasks=["Ant"],
        per_node=NodeConfig(rollout_gpus=["cuda:0"], learner_gpus=["cuda:1"], envs_per_rollout=4,
                         replay_buffer={"capacity_slots": 16}, learner_batch_slots=4),
        **selection,
    )


def test_explicit_roles_roundtrip():
    original = config(learner="custom_learner", rollout="custom_rollout")
    restored = ExperimentConfig.model_validate_json(original.model_dump_json())
    assert (restored.learner, restored.rollout) == ("custom_learner", "custom_rollout")


def test_unselected_role_keeps_the_default_implementation():
    selected = config(learner="custom")
    assert (selected.learner, selected.rollout) == ("custom", "dex_rl")


def test_cli_override_changes_only_the_selected_role():
    from dex_scale.cluster.helpers import apply_overrides

    original = config(learner="first", rollout="second")
    updated = apply_overrides(original, ["learner=replacement", "seed=7"])
    assert (updated.learner, updated.rollout, updated.seed) == ("replacement", "second", 7)
    assert (original.learner, original.rollout) == ("first", "second")


def test_sweep_selector_uses_the_same_override_boundary():
    from dex_scale.cluster.commands.sweep import _apply_trial_params

    updated = _apply_trial_params(config(), {"rollout": "custom"}, "trial")
    assert (updated.learner, updated.rollout, updated.name) == ("dex_rl", "custom", "trial")


@pytest.mark.parametrize("overrides", [["learner=null"], ["rollout="]])
def test_cli_override_rejects_empty_selection(overrides):
    from dex_scale.cluster.helpers import apply_overrides

    with pytest.raises(ValueError):
        apply_overrides(config(), overrides)


@pytest.mark.parametrize("mapping", [UserDict, MappingProxyType])
def test_mapping_inputs_cannot_bypass_role_validation(mapping):
    fields = config().model_dump()
    fields.update({"learner": "", "rollout": "dex_rl"})
    with pytest.raises(ValueError, match="non-empty registered name"):
        ExperimentConfig.model_validate(mapping(fields))


@pytest.mark.parametrize("role", ["learner", "rollout"])
@pytest.mark.parametrize("value", [None, "", " ", 3])
def test_invalid_explicit_names_are_rejected(role, value):
    with pytest.raises(ValueError, match="non-empty registered name"):
        config(**{role: value})


@pytest.mark.parametrize("mapping", [dict, UserDict, MappingProxyType])
def test_the_replaced_agent_selector_is_rejected_rather_than_dropped(mapping):
    """A config written against the old single `agent=` selector must fail loudly.

    Pydantic ignores unknown keys, so an `agent=` selector was silently dropped and both
    roles ran their defaults whatever it asked for; the mismatch surfaced much later at
    rollout setup with an error naming neither the key nor the config.
    """
    fields = config().model_dump()
    fields.pop("learner"), fields.pop("rollout")
    fields["agent"] = "dex_rl"
    with pytest.raises(ValueError, match="split into learner= and rollout="):
        ExperimentConfig.model_validate(mapping(fields))


def test_run_state_records_both_roles_and_keeps_learner_status(monkeypatch, tmp_path):
    monkeypatch.setattr(atexit, "register", lambda *args: None)
    owner = SingleTaskOrchestrator(
        task="Ant", total_envs=4, learner="custom_learner", rollout="custom_rollout",
        logdir=str(tmp_path), run_name="roles", envs_per_rollout=4,
    )
    monkeypatch.setattr(owner, "learner_status", lambda: {"state": "waiting"})
    owner._write_state_file()
    state = json.loads(owner._state_file_path().read_text())
    assert (state["learner_name"], state["rollout_name"]) == ("custom_learner", "custom_rollout")
    assert state["learner"] == {"state": "waiting"}


def test_rollout_runner_selects_registered_role_after_setup(monkeypatch, tmp_path):
    from dex_scale.rollouts import registry
    from dex_scale.runners import rollout as runner

    setup = tmp_path / "custom.py"
    setup.write_text('''
from dex_scale.rollouts import register_rollout
@register_rollout("setup_custom")
class CustomRollout:
    def __init__(self, config):
        self.config = config
    def setup(self):
        raise RuntimeError("selected custom rollout")
    def on_shutdown(self):
        pass
''')
    worker = SimpleNamespace(current_request=SimpleNamespace(reuse_sim=False), simulation_app=None,
                             p2p_context=None, begin_cleanup=Mock())
    monkeypatch.setattr(runner, "dex_scale_sim_worker", worker, raising=False)
    monkeypatch.setattr(sys, "argv", ["rollout", "--task", "Ant", "--envs_per_rollout", "4",
                                     "--worker_id", "1", "--buffer_name", "test_roles",
                                     "--setup_script", str(setup), "--rollout", "setup_custom"])
    try:
        with pytest.raises(RuntimeError, match="selected custom rollout"):
            runner.main()
    finally:
        registry._registry.classes.pop("setup_custom", None)


def test_default_roles_are_dex_rl():
    from dex_scale.utils.role_selection import resolve_roles

    selected = config()
    assert (selected.learner, selected.rollout) == resolve_roles() == ("dex_rl", "dex_rl")


@pytest.mark.parametrize("role", ["learner", "rollout"])
def test_removed_rl_games_selection_is_rejected(role):
    from dex_scale.learners import get_learner
    from dex_scale.rollouts import get_rollout

    get = get_learner if role == "learner" else get_rollout
    with pytest.raises(ValueError, match="rl_games_ppo"):
        get("rl_games_ppo")
