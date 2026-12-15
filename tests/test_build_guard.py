"""A learner refuses a rollout that runs a different build.

The persistent dex_worker keeps the learner and rollout code it first imported, so after a
code change the rollout side can be older than the fresh learner process. The
rollout publishes the build it loaded with the env info; the learner compares.
"""
import importlib
import re
import subprocess
import sys
import uuid
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

import dex_scale.learners
from dex_scale.learners import Learner
from dex_scale.rollouts import Rollout
from dex_scale.utils import build_info
from dex_scale.utils.build_info import REPOS, build_hashes, check_builds_match, describe_builds, repo_sha
from dex_scale.utils.env_info_sharing import EnvInfoSharing

pytestmark = [pytest.mark.replay_buffer]

A = {"dex_scale": "a" * 40, "dex_rl": "b" * 40}
FINGERPRINT = re.compile(r"[0-9a-f]{40}(-[0-9a-f]{12})?(-runtime-[0-9a-f]{64})?")


def _has_revision(package: str) -> bool:
    # Located, not imported: build_hashes() fingerprints dex_rl only once this process imported it.
    spec = find_spec(package)
    assert spec is not None and spec.origin is not None, package
    return repo_sha(spec.origin) is not None


def needs_checkout(*packages: str) -> pytest.MarkDecorator:
    """Skip where one of these packages runs without a readable git revision: a wheel install
    or a deploy image without .git, where the guard compares nothing. The tests it marks assert
    the revision is present."""
    without = [package for package in packages if not _has_revision(package)]
    return pytest.mark.skipif(
        bool(without),
        reason=f"no readable git checkout for {', '.join(without)}: the guard compares nothing there",
    )


def test_matching_builds_pass_and_unknown_sides_are_not_compared():
    check_builds_match(A, dict(A))
    check_builds_match({}, A)                                   # a writer from before the field
    check_builds_match({"dex_scale": None, "dex_rl": None}, A)  # a wheel install knows no revision
    check_builds_match(A, {"dex_scale": A["dex_scale"], "dex_rl": None})


def test_mismatch_is_refused_naming_both_roles_and_the_fix():
    learner = {"dex_scale": "c" * 40, "dex_rl": A["dex_rl"]}
    with pytest.raises(RuntimeError) as err:
        check_builds_match(A, learner)
    text = str(err.value)
    assert "dex_scale: rollout runs aaaaaaaaaaaa, learner runs cccccccccccc" in text
    assert "dex_rl" not in text.split("\n")[1:][0] or "dex_rl:" not in text   # only the skewed repo is listed
    assert "dex_scale pool restart" in text


def test_an_edit_on_the_same_head_is_refused_and_told_apart():
    edited = {"dex_scale": A["dex_scale"] + "-0123456789ab", "dex_rl": A["dex_rl"]}
    with pytest.raises(RuntimeError) as err:
        check_builds_match(A, edited)
    assert "dex_scale: rollout runs aaaaaaaaaaaa, learner runs aaaaaaaaaaaa-0123456789ab" in str(err.value)


@needs_checkout("dex_scale")
def test_this_checkout_reports_its_own_revisions():
    hashes = build_hashes()
    assert set(hashes) == set(REPOS)
    assert hashes["dex_scale"] and FINGERPRINT.fullmatch(hashes["dex_scale"])


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                    "-c", "commit.gpgsign=false", "-c", f"core.hooksPath={repo}/nohooks", *args],
                   check=True, capture_output=True)


def test_fingerprint_is_head_plus_a_digest_of_uncommitted_edits(tmp_path):
    _git(tmp_path, "init", "-q")
    pkg = tmp_path / "pkg" / "__init__.py"
    pkg.parent.mkdir()
    pkg.write_text("x = 1\n")
    _git(tmp_path, "add", "pkg")
    _git(tmp_path, "commit", "-q", "-m", "one")
    clean = repo_sha(str(pkg))
    assert clean and len(clean) == 40

    pkg.write_text("x = 2\n")
    edited = repo_sha(str(pkg))
    assert edited.startswith(clean + "-") and FINGERPRINT.fullmatch(edited)
    pkg.write_text("x = 3\n")
    assert repo_sha(str(pkg)) not in (clean, edited)        # a different edit is a different build

    pkg.write_text("x = 1\n")
    (tmp_path / "untracked.py").write_text("y = 1\n")
    assert repo_sha(str(pkg)) == clean                       # untracked files are not covered


def _package_checkout(tmp_path, monkeypatch):
    _git(tmp_path, "init", "-q")
    pkg = tmp_path / "src" / "dex_scale" / "__init__.py"
    pkg.parent.mkdir(parents=True)
    pkg.write_text("value = 1\n")
    (tmp_path / "README.md").write_text("documentation\n")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "test"\n')
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "initial")
    monkeypatch.setattr(dex_scale, "__file__", str(pkg))
    monkeypatch.delitem(sys.modules, "dex_rl", raising=False)
    return pkg


def test_unrelated_checkout_changes_preserve_runtime_compatibility(tmp_path, monkeypatch):
    _package_checkout(tmp_path, monkeypatch)
    loaded = build_hashes()
    (tmp_path / "README.md").write_text("updated documentation\n")
    (tmp_path / "experiment.py").write_text("num_updates = 20\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "documentation and experiment")
    current = build_hashes()
    assert current != loaded  # Commit provenance remains distinct.
    check_builds_match(loaded, current)


@pytest.mark.parametrize("change", ["edit", "new_module", "delete", "resource", "manifest"])
def test_runtime_changes_still_refuse_reuse(tmp_path, monkeypatch, change):
    pkg = _package_checkout(tmp_path, monkeypatch)
    resource = pkg.parent / "defaults.yaml"
    resource.write_text("horizon: 16\n")
    loaded = build_hashes()
    if change == "edit":
        pkg.write_text("value = 2\n")
    elif change == "new_module":
        (pkg.parent / "new_module.py").write_text("value = 3\n")
    elif change == "delete":
        resource.unlink()
    elif change == "resource":
        resource.write_text("horizon: 32\n")
    elif change == "manifest":
        (tmp_path / "pyproject.toml").write_text('[project]\nname = "other"\n')
    with pytest.raises(RuntimeError, match="run different builds"):
        check_builds_match(loaded, build_hashes())


def test_python_cache_does_not_invalidate_loaded_code(tmp_path, monkeypatch):
    pkg = _package_checkout(tmp_path, monkeypatch)
    loaded = build_hashes()
    cache = pkg.parent / "__pycache__"
    cache.mkdir()
    (cache / "__init__.cpython-312.pyc").write_bytes(b"bytecode")
    check_builds_match(loaded, build_hashes())


@pytest.mark.parametrize("relative", ["configs/ant.yaml", "src/neural_blocks/block.py"])
def test_dex_rl_shared_runtime_roots_are_fingerprinted(tmp_path, monkeypatch, relative):
    pkg = _package_checkout(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "dex_rl", SimpleNamespace(__file__=str(pkg)))
    shared = tmp_path / relative
    shared.parent.mkdir(parents=True, exist_ok=True)
    shared.write_text("original\n")
    loaded = build_hashes()
    shared.write_text("changed\n")
    with pytest.raises(RuntimeError, match="dex_rl:"):
        check_builds_match(loaded, build_hashes())


def test_symlinked_package_directory_is_not_silently_ignored(tmp_path, monkeypatch):
    pkg = _package_checkout(tmp_path, monkeypatch)
    external = tmp_path / "external"
    external.mkdir()
    (external / "code.py").write_text("value = 1\n")
    (pkg.parent / "linked").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinked package directory"):
        build_hashes()


def test_an_unreadable_checkout_is_none_instead_of_raising(tmp_path):
    (tmp_path / ".git").write_text("gitdir: /nonexistent/main-repo/.git/worktrees/gone\n")
    pkg = tmp_path / "pkg" / "__init__.py"
    pkg.parent.mkdir()
    pkg.write_text("")
    assert repo_sha(str(pkg)) is None


@needs_checkout("dex_rl")
def test_dex_rl_is_fingerprinted_only_when_this_process_imported_it(monkeypatch):
    dex_scale.learners.get_learner("dex_rl")
    assert build_hashes()["dex_rl"]
    monkeypatch.delitem(sys.modules, "dex_rl")
    assert build_hashes()["dex_rl"] is None


def test_agents_fingerprint_the_loaded_build_once(monkeypatch):
    loaded = build_info.loaded_builds()
    assert loaded == build_hashes()
    assert build_info.loaded_builds() is loaded
    monkeypatch.setattr(build_info, "repo_sha", lambda _file: "f" * 40)   # the checkout on disk moved on
    assert build_hashes() != loaded and build_info.loaded_builds() is loaded


def test_importing_agents_runs_no_git(monkeypatch):
    """The fingerprint is taken on first use, not at import: the CLI, tests and
    tools import dex_scale.learners without shelling out."""
    def refuse(*args, **kwargs):
        raise AssertionError(f"subprocess at import: {args[0]}")
    monkeypatch.setattr(subprocess, "run", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    assert importlib.reload(dex_scale.learners) is dex_scale.learners
    monkeypatch.undo()
    assert build_info.loaded_builds() is build_info.loaded_builds()   # the reload only reset the cache


def _rollout_and_learner(name: str) -> tuple[SimpleNamespace, SimpleNamespace]:
    rollout = SimpleNamespace(
        config={"buffer_name": name, "config": "/cfg.yaml"},
        worker_id=0, task="task", _env_info_writer="0/test",
        prepare_env_info=lambda: None,
        get_env_info=lambda: {"obs_shape": (3,), "action_shape": (1,)},
    )
    from dex_scale.lifecycle.startup_phase import NullStartupPhase
    learner = SimpleNamespace(config={"buffer_name": name, "startup_timeout": 300.0},
                              _startup=NullStartupPhase())        # barrier off: node-local env_info wait
    EnvInfoSharing.expect_tasks(name, ["task"], {})                # the orchestrator's submitted collector tasks
    return rollout, learner


def test_rollout_publishes_and_learner_compares_the_loaded_build():
    # Without revisions too: every repo publishes None and the learner takes it unchecked.
    name = f"guard_{uuid.uuid4().hex[:8]}"
    rollout, learner = _rollout_and_learner(name)
    try:
        Rollout._share_env_info(rollout)
        assert Learner._discover_env_info(learner)["builds"] == build_info.loaded_builds()
    finally:
        EnvInfoSharing.cleanup(name)


@needs_checkout("dex_scale")
def test_a_learner_started_after_an_edit_refuses_the_rollout(monkeypatch):
    name = f"guard_{uuid.uuid4().hex[:8]}"
    rollout, learner = _rollout_and_learner(name)
    loaded = build_info.loaded_builds()
    edited = {**loaded, "dex_scale": loaded["dex_scale"].partition("-")[0] + "-0123456789ab"}
    try:
        Rollout._share_env_info(rollout)
        monkeypatch.setattr(build_info, "loaded_builds", lambda: edited)
        with pytest.raises(RuntimeError, match="run different builds"):
            Learner._discover_env_info(learner)
    finally:
        EnvInfoSharing.cleanup(name)


def test_builds_travel_with_the_env_info():
    name = f"guard_{uuid.uuid4().hex[:8]}"
    try:
        EnvInfoSharing.save_env_info(name, obs_shape=(3,), action_shape=(1,), config_path="/cfg.yaml",
                                     obs_shape_metadata={"is_dict": False}, builds=A)
        *_, extras, builds = EnvInfoSharing.try_load_env_info(name)
        assert builds == A and extras == {}
    finally:
        EnvInfoSharing.cleanup(name)


def test_log_line_says_which_repos_the_rollout_was_checked_on():
    assert describe_builds(A, A) == \
        "builds: learner dex_scale aaaaaaaaaaaa, dex_rl bbbbbbbbbbbb; rollout build matches on dex_scale, dex_rl"
    only_scale = describe_builds({"dex_scale": A["dex_scale"], "dex_rl": None}, A)   # an rl_games rollout
    assert only_scale.endswith("rollout build matches on dex_scale")
    for rollout, learner in (({}, A),                                                  # a worker predating the guard
                             (A, {"dex_scale": None, "dex_rl": None})):                # the learner's git failed
        line = describe_builds(rollout, learner)
        assert line.startswith("builds: learner dex_scale ") and "not checked" in line


@pytest.mark.parametrize("relative", [
    "src/dex_scale/README.md", "configs/README.md", "src/neural_blocks/README.md",
])
def test_markdown_inside_runtime_roots_does_not_invalidate_build(tmp_path, monkeypatch, relative):
    pkg = _package_checkout(tmp_path, monkeypatch)
    monkeypatch.setitem(sys.modules, "dex_rl", SimpleNamespace(__file__=str(pkg)))
    doc = tmp_path / relative
    doc.parent.mkdir(parents=True, exist_ok=True)
    doc.write_text("original documentation")
    loaded = build_hashes()
    doc.write_text("updated documentation")
    check_builds_match(loaded, build_hashes())
    doc.unlink()
    check_builds_match(loaded, build_hashes())


def test_status_fingerprint_never_refreshes_the_git_index(tmp_path):
    import os

    _git(tmp_path, 'init', '-q')
    module = tmp_path / 'module.py'
    module.write_text('x = 1\n')
    _git(tmp_path, 'add', 'module.py')
    _git(tmp_path, 'commit', '-qm', 'initial')
    before = (tmp_path / '.git/index').read_bytes()
    stamp = module.stat().st_mtime_ns + 2_000_000_000
    os.utime(module, ns=(stamp, stamp))
    assert repo_sha(str(module)) is not None
    assert (tmp_path / '.git/index').read_bytes() == before
    assert not (tmp_path / '.git/index.lock').exists()
