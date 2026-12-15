"""Record all node settings, not only the rank-zero orchestrator's argv."""

import json
from unittest.mock import Mock

import pytest
import yaml

from dex_scale.cluster.config import ExperimentConfig, NodeConfig
from dex_scale.utils import wandb_utils


def test_full_cohort_provenance_survives_file_and_wandb(tmp_path, monkeypatch):
    from dex_scale.cluster.launch_provenance import launch_metadata_env, write_launch_config

    cfg = ExperimentConfig(
        name="probe",
        tasks=["Task"],
        per_node=[
            NodeConfig(
                rollout_gpus=["cuda:0"],
                learner_gpus=["cuda:0"],
                envs_per_rollout=2,
                learner_batch_slots=2,
                replay_buffer={"capacity_slots": 2},
                rollout_stage="reuse",
                reload_modules=["task.reward"],
            ),
            NodeConfig(
                rollout_gpus=["cuda:1"],
                learner_gpus=["cuda:1"],
                envs_per_rollout=4,
                learner_batch_slots=4,
                replay_buffer={"capacity_slots": 4, "learner_batch_poll_interval_s": 0.025},
            ),
        ],
    )
    for key, value in launch_metadata_env(cfg, ["node0", "node1"]).items():
        monkeypatch.setenv(key, value)
    path = write_launch_config(tmp_path, "probe", {"rank": 0, "task_args": ["algorithm=ppo"]})
    saved = yaml.safe_load(path.read_text())
    assert saved["per_node"]["0"]["reload_modules"] == ["task.reward"]
    assert saved["per_node"]["1"]["replay_buffer"]["learner_batch_poll_interval_s"] == 0.025
    assert saved["rank"] == 0  # Preserve existing flat launch-file readers.
    from dex_scale.cluster.launch_provenance import discovered_task_checkouts

    # Recipe values and asset roots are resolved where the config loads: that host's task code is recorded.
    assert [dep["path"] for dep in saved["launch_host_dependencies"]] == discovered_task_checkouts()
    fake = Mock()
    monkeypatch.setattr(wandb_utils, "wandb", fake)
    wandb_utils.upload_run_config(str(tmp_path), "probe", rank=1)
    fake.config.update.assert_not_called()
    wandb_utils.upload_run_config(str(tmp_path), "probe")
    assert fake.config.update.call_args.args[0]["dex_scale"] == saved
    json.dumps(saved)  # The W&B config is JSON serializable.


def test_provenance_records_actual_checkout_even_without_setup(tmp_path, monkeypatch):
    import subprocess

    from dex_scale.cluster.launch_provenance import write_launch_config

    subprocess.run(['git', 'init', str(tmp_path)], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(tmp_path), '-c', 'user.name=Test',
                    '-c', 'user.email=test@example.test', '-c', 'commit.gpgsign=false',
                    'commit', '--allow-empty', '-m', 'probe'], check=True, capture_output=True)
    revision = subprocess.check_output(['git', '-C', str(tmp_path), 'rev-parse', 'HEAD'], text=True).strip()
    monkeypatch.setenv('DEX_SCALE_LAUNCH_METADATA', json.dumps({
        'dependencies': [{'path': str(tmp_path), 'branch': 'authored-branch', 'commit': None}]}))
    saved = yaml.safe_load(write_launch_config(tmp_path, 'probe', {}).read_text())
    declared = [d for d in saved['resolved_dependencies'] if not d.get('discovered')]  # task checkouts on this host are also recorded
    assert declared == [{
        'path': str(tmp_path), 'branch': 'authored-branch', 'commit': None,
        'resolved_commit': revision, 'dirty': False}]




def test_a_dependency_without_git_is_recorded_as_unknown_with_a_warning(tmp_path, monkeypatch, capsys):
    from dex_scale.cluster.launch_provenance import write_launch_config
    from dex_scale.utils.revision_pins import replay_pins

    # As a deploy image ships a repo: no .git.
    repo = tmp_path / "dex_ws" / "dex"
    repo.mkdir(parents=True)
    monkeypatch.setenv(
        "DEX_SCALE_LAUNCH_METADATA",
        json.dumps({"dependencies": [{"path": str(repo), "branch": "develop", "commit": None}]}),
    )
    saved = yaml.safe_load(write_launch_config(tmp_path, "probe", {}).read_text())
    declared = [d for d in saved["resolved_dependencies"] if not d.get("discovered")]
    assert declared == [
        {"path": str(repo), "branch": "develop", "commit": None, "resolved_commit": None, "dirty": None}
    ]
    assert f"{repo} is not a git checkout; its commit is not recorded" in capsys.readouterr().out
    # Kept in the record rather than dropped, so a replay refuses it instead of running the
    # recorder's own checkout.
    with pytest.raises(RuntimeError, match="dependency dex has no recorded commit"):
        replay_pins(declared, {})


def test_a_launch_host_on_other_task_code_is_named(tmp_path, monkeypatch, capsys):
    """Recipe values and asset roots follow the launch host's checkout; a different server checkout is warned."""
    import subprocess

    from dex_scale.cluster import launch_provenance

    repo = tmp_path / "fabrics-sim"
    repo.mkdir()
    for command in (["init", "-q"], ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "x"]):
        subprocess.run(["git", "-C", str(repo), *command], check=True)
    monkeypatch.setattr(launch_provenance, "discovered_task_checkouts", lambda: [])
    monkeypatch.setenv(launch_provenance._ENV_KEY, json.dumps({
        "dependencies": [{"path": str(repo), "branch": "develop", "commit": None}],
        "launch_host_dependencies": [{"path": "/launcher/fabrics-sim", "resolved_commit": "f" * 40, "dirty": False}],
    }))
    launch_provenance.write_launch_config(tmp_path / "logs", "probe", {"rank": 0})
    assert "the launch host built this config with fabrics-sim ffffffffffff" in capsys.readouterr().out


@pytest.mark.parametrize("nodes,presets,expected,warning", [
    ([{}], {"physics": "isaacsim_physx"}, {"physics": "isaacsim_physx"}, False),
    ([{}], {"physics": None}, {"physics": None}, True),
    ([{"physics": "isaacsim_physx"}, {"physics": "isaacsim_physx"}],
     {"physics": "isaacsim_physx"}, {"physics": "isaacsim_physx"}, False),
    ([{"physics": "isaacsim_physx"}, {"physics": "newton"}],
     {"physics": "isaacsim_physx"}, {"physics": None}, True),
    ([{"physics": {"0:0": "isaacsim_physx"}}, {"physics": {"0:0": "isaacsim_physx"}}],
     {"physics": "isaacsim_physx"}, {"physics": None}, True),
    ([{"physics": None}, {"physics": "newton"}], {}, {"physics": None}, True),
    ([{"physics": "isaacsim_physx"}, {"physics": "newton", "rollout_gpus": []}],
     {"physics": "isaacsim_physx"}, {"physics": "isaacsim_physx"}, False),
])
def test_playback_presets_need_every_collecting_node_to_agree(
    tmp_path, capsys, nodes, presets, expected, warning,
):
    from dex_scale.cluster.launch_provenance import record_playback_presets

    path = tmp_path / "run" / "dex_scale_launch_config.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump({"per_node": {
        str(i): {"rollout_gpus": ["cuda:0"], "tasks": None, **node} for i, node in enumerate(nodes)}}))
    record_playback_presets(tmp_path, "run", presets)
    assert yaml.safe_load(path.read_text())["playback"] == expected
    assert ("select physics explicitly" in capsys.readouterr().out) == warning


def test_embedded_orchestrators_record_no_playback_presets(tmp_path):
    from dex_scale.cluster.launch_provenance import record_playback_presets

    record_playback_presets(tmp_path, "run", {"physics": "isaacsim_physx"})
    assert not (tmp_path / "run").exists()
