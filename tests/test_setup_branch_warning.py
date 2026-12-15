"""Launch setup must explain when it undoes a previous branch selection."""

import subprocess
from pathlib import Path

import pytest

from dex_scale.cluster.commands.setup import _build_git_setup_script
from dex_scale.cluster.config import Dep, ExperimentConfig, NodeConfig


def git(directory: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True, stderr=subprocess.DEVNULL).strip()


@pytest.mark.parametrize(
    "current,override,warn,pinned",
    [
        ("synced", None, True, False),
        ("develop", None, False, False),
        ("develop", "synced", False, False),
        ("develop", None, False, True),
    ],
)
def test_checkout_warns_only_for_implicit_branch_replacement(tmp_path, current, override, warn, pinned):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    repo = tmp_path / "repo"
    subprocess.run(["git", "clone", str(remote), str(repo)], check=True, capture_output=True)
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.test")
    git(repo, "checkout", "-b", "develop")
    git(repo, "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-m", "init")
    git(repo, "branch", "synced")
    git(repo, "push", "origin", "develop", "synced")
    git(repo, "checkout", current)
    cfg = ExperimentConfig(
        name="probe",
        tasks=["Task"],
        deps_root=str(tmp_path),
        deps=[Dep(path="repo", branch="develop", **({"commit": git(repo, "rev-parse", "HEAD")} if pinned else {}))],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:0"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )
    result = subprocess.run(
        ["bash", "-c", _build_git_setup_script(cfg, branch_override=override)],
        text=True,
        capture_output=True,
        check=True,
    )
    assert ("WARNING:" in result.stderr) is warn
    if warn:
        assert "synced -> develop" in result.stderr
        assert "Dep.branch" in result.stderr
        assert "--skip_setup" in result.stderr
    assert git(repo, "branch", "--show-current") == ("" if pinned else override or "develop")


@pytest.mark.parametrize("pinned", [False, True])
def test_deleted_remote_branch_cannot_silently_use_stale_tip(tmp_path, pinned):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    repo = tmp_path / "repo"
    subprocess.run(["git", "clone", str(remote), str(repo)], check=True, capture_output=True)
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.test")
    git(repo, "checkout", "-b", "experiment")
    git(repo, "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-m", "init")
    revision = git(repo, "rev-parse", "HEAD")
    git(repo, "push", "origin", "experiment")
    # Delete on the remote without informing this checkout's tracking refs.
    git(remote, "update-ref", "-d", "refs/heads/experiment")
    cfg = ExperimentConfig(
        name="probe",
        tasks=["Task"],
        deps_root=str(tmp_path),
        deps=[Dep(path="repo", branch="experiment", commit=revision if pinned else None)],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:0"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )
    result = subprocess.run(["bash", "-c", _build_git_setup_script(cfg)], capture_output=True, text=True)
    assert (result.returncode == 0) is pinned
    assert git(repo, "rev-parse", "HEAD") == revision
    if pinned:
        assert git(repo, "branch", "--show-current") == ""


def test_a_dead_branch_on_a_later_dep_checks_out_nothing(tmp_path):
    """Deps run in order under `set -e`; a dead ref must not leave earlier repos moved.

    A branch deleted or renamed on the origin used to abort setup midway, so the pod kept the
    already-checked-out deps on their NEW branches while the rest stayed old — and a
    `launch --skip_setup` retry would then train on that half-repinned tree.
    """
    repos = {}
    for name in ("first", "second"):
        remote = tmp_path / f"{name}.git"
        subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
        repo = tmp_path / name
        subprocess.run(["git", "clone", str(remote), str(repo)], check=True, capture_output=True)
        git(repo, "config", "user.name", "Test")
        git(repo, "config", "user.email", "test@example.test")
        git(repo, "checkout", "-b", "develop")
        git(repo, "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-m", "init")
        git(repo, "branch", "live")
        git(repo, "push", "origin", "develop", "live")
        git(repo, "checkout", "develop")
        repos[name] = repo

    cfg = ExperimentConfig(
        name="probe",
        tasks=["Task"],
        deps_root=str(tmp_path),
        # "first" would move develop -> live; "second" names a branch nobody ever pushed.
        deps=[Dep(path="first", branch="live"), Dep(path="second", branch="deleted-yesterday")],
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:0"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )
    result = subprocess.run(["bash", "-c", _build_git_setup_script(cfg)], capture_output=True, text=True)
    assert result.returncode == 1, result.stdout
    assert "deleted-yesterday" in result.stderr
    assert "Nothing was checked out" in result.stderr
    # The decisive assertion: the first dep never moved.
    assert git(repos["first"], "rev-parse", "--abbrev-ref", "HEAD") == "develop"


def _bare_with_branches(tmp_path: Path, name: str, branches: tuple[str, ...]) -> Path:
    remote = tmp_path / f"{name}.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    git(remote, "symbolic-ref", "HEAD", f"refs/heads/{branches[0]}")  # a real origin has a live default branch
    seed = tmp_path / f"{name}-seed"
    subprocess.run(["git", "clone", str(remote), str(seed)], check=True, capture_output=True)
    git(seed, "config", "user.name", "Test")
    git(seed, "config", "user.email", "test@example.test")
    git(seed, "checkout", "-b", branches[0])
    git(seed, "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-m", "init")
    for b in branches[1:]:
        git(seed, "branch", b)
    git(seed, "push", "origin", *branches)
    return remote


def _config(tmp_path: Path, deps: list[Dep]) -> ExperimentConfig:
    return ExperimentConfig(
        name="probe",
        tasks=["Task"],
        deps_root=str(tmp_path),
        deps=deps,
        per_node=NodeConfig(
            rollout_gpus=["cuda:0"],
            learner_gpus=["cuda:0"],
            envs_per_rollout=1,
            learner_batch_slots=1,
            replay_buffer={"capacity_slots": 1},
        ),
    )


def test_an_uncloned_dep_with_a_dead_branch_is_refused_before_any_checkout(tmp_path):
    """The pre-flight asks the origin (`git ls-remote`) for a dep that is not cloned yet, so a dead
    branch on an uncloned later dep cannot abort after the earlier, cloned deps already moved."""
    first_remote = _bare_with_branches(tmp_path, "first", ("develop", "live"))
    first = tmp_path / "first"
    subprocess.run(["git", "clone", str(first_remote), str(first)], check=True, capture_output=True)
    git(first, "checkout", "develop")
    second_remote = _bare_with_branches(tmp_path, "second", ("develop",))

    dead = _config(
        tmp_path,
        [Dep(path="first", branch="live"), Dep(path="second", branch="deleted-yesterday", repo=str(second_remote))],
    )
    result = subprocess.run(["bash", "-c", _build_git_setup_script(dead)], capture_output=True, text=True)
    assert result.returncode == 1, result.stdout
    assert "deleted-yesterday" in result.stderr and "do not exist" in result.stderr
    assert git(first, "rev-parse", "--abbrev-ref", "HEAD") == "develop"  # first was not moved
    assert not (tmp_path / "second").exists()  # second was not cloned

    live = _config(
        tmp_path, [Dep(path="first", branch="live"), Dep(path="second", branch="develop", repo=str(second_remote))]
    )
    result = subprocess.run(["bash", "-c", _build_git_setup_script(live)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert git(first, "rev-parse", "--abbrev-ref", "HEAD") == "live"
    assert git(tmp_path / "second", "rev-parse", "--abbrev-ref", "HEAD") == "develop"


def test_an_unreachable_origin_is_reported_as_unreachable_and_checks_out_nothing(tmp_path):
    remote = _bare_with_branches(tmp_path, "repo", ("develop", "live"))
    repo = tmp_path / "repo"
    subprocess.run(["git", "clone", str(remote), str(repo)], check=True, capture_output=True)
    git(repo, "checkout", "develop")
    git(repo, "remote", "set-url", "origin", str(tmp_path / "gone.git"))  # the origin no longer answers
    cfg = _config(tmp_path, [Dep(path="repo", branch="live")])
    result = subprocess.run(["bash", "-c", _build_git_setup_script(cfg)], capture_output=True, text=True)
    assert result.returncode == 1, result.stdout
    assert "could not reach" in result.stderr and "do not exist" not in result.stderr
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "develop"


def test_a_dep_fetched_by_the_preflight_is_not_fetched_again_by_the_checkout(tmp_path):
    cfg = _config(tmp_path, [Dep(path="repo_a", branch="develop")])
    script = _build_git_setup_script(cfg)
    assert script.count("git fetch --prune origin") == 1  # the checkout body's fetch is conditional on the pre-flight's
    assert '[ -n "$DEX_SCALE_FETCHED_0" ] || git fetch --prune origin' in script


@pytest.mark.parametrize('valid', [False, True])
def test_uncloned_commit_pin_is_checked_before_other_checkouts(tmp_path, valid):
    first_remote = _bare_with_branches(tmp_path, 'first', ('develop', 'live'))
    first = tmp_path / 'first'
    subprocess.run(['git', 'clone', str(first_remote), str(first)], check=True, capture_output=True)
    second_remote = _bare_with_branches(tmp_path, 'second', ('develop',))
    revision = git(second_remote, 'rev-parse', 'develop') if valid else 'f' * 40
    if valid:
        seed = tmp_path / 'second-seed'
        git(seed, '-c', 'commit.gpgsign=false', 'commit', '--allow-empty', '-m', 'later')
        git(seed, 'push', 'origin', 'develop')
    cfg = _config(tmp_path, [
        Dep(path='first', branch='live'),
        Dep(path='second', branch='develop', commit=revision, repo=str(second_remote)),
    ])
    result = subprocess.run(['bash', '-c', _build_git_setup_script(cfg)], capture_output=True, text=True)
    if valid:
        assert result.returncode == 0, result.stderr
        assert git(first, 'branch', '--show-current') == 'live'
        assert git(tmp_path / 'second', 'rev-parse', 'HEAD') == revision
        assert git(tmp_path / 'second', 'branch', '--show-current') == ''
    else:
        assert result.returncode != 0
        assert git(first, 'branch', '--show-current') == 'develop'
        assert 'Nothing was checked out' in result.stderr
