"""Exercise startup on a simulator-only base without network or GPU access."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
CommandRecord = dict[str, str | bool | list[str] | dict[str, str]]


def _start_workspace(
    tmp_path: Path,
    filename: str = "dex_server_run.yaml",
    cameras: str = "0",
    overrides: dict[str, str] | None = None,
    existing_repos: bool = False,
) -> tuple[subprocess.CompletedProcess[str], list[CommandRecord]]:
    commands = tmp_path / "bin"
    commands.mkdir()
    executable = commands / "mock-command"
    helper = ROOT / "tests/helpers/osmo_workspace_commands.py"
    executable.write_text(f"#!{sys.executable}\n" + helper.read_text())
    executable.chmod(0o755)
    for command in ("ibv_devinfo", "python", "uv", "git", "git-lfs", "dex_scale", "cat", "apt-get"):
        (commands / command).symlink_to(executable)

    venv_bin = tmp_path / "venv/bin"
    venv_bin.mkdir(parents=True)
    for command in ("python", "uv", "dex_scale"):
        (commands / command).rename(venv_bin / command)
    (venv_bin / "activate").write_text(f'export PATH={shlex.quote(str(venv_bin))}:"$PATH"\n')

    workspace = tmp_path / "workspace"
    (tmp_path / "isaaclab").mkdir()
    (tmp_path / "isaaclab/pyproject.toml").write_text('[project]\nname = "isaaclab"\n')
    (tmp_path / "isaaclab/uv.lock").write_text("version = 1\n")
    patch_script = workspace / "dex_scale/scripts/utils/install_isaaclab_patch.sh"
    patch_script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/utils/install_isaaclab_patch.sh", patch_script)
    if existing_repos:
        checkout = workspace / "dex-rl"
        (checkout / ".git").mkdir(parents=True)
        (checkout / "preserved.txt").write_text("existing checkout")

    script = tmp_path / "start_dex_server.sh"
    script.write_text((ROOT / "scripts/osmo/start_dex_server.sh").read_text().replace("/dex_ws", str(workspace)))
    source = (ROOT / "scripts/osmo" / filename).read_text()
    defaults = yaml.safe_load(source.split("default-values:", 1)[1])
    defaults["image"] = "registry.example.com/team/runtime:test"
    defaults["enable_cameras"] = cameras
    source = re.sub(r"{{\s*(\w+)\s*}}", lambda match: str(defaults[match[1]]), source)
    workflow = yaml.safe_load(source)["workflow"]
    task = workflow["groups"][0]["tasks"][0] if "groups" in workflow else workflow["tasks"][0]
    environment = {
        **os.environ,
        **task["environment"],
        "PATH": f"{commands}:/usr/bin:/bin",
        "OSMO_TEST_ROOT": str(tmp_path),
        "ISAACLAB_ROOT": str(tmp_path / "isaaclab"),
        "VIRTUAL_ENV": str(tmp_path / "venv"),
    }
    environment.pop("WANDB_ENTITY", None)
    environment.pop("DEX_SCALE_DEV_NCCL", None)
    environment.pop("NCCL_IB_DISABLE", None)
    environment.update(overrides or {})
    args = [arg.replace("/tmp/start_dex_server.sh", shlex.quote(str(script))) for arg in task["args"]]
    result = subprocess.run(["/bin/bash", *args], env=environment, text=True, capture_output=True, check=False)
    record = tmp_path / "commands.jsonl"
    calls = [json.loads(line) for line in record.read_text().splitlines()] if record.exists() else []
    return result, calls


def test_startup_uses_public_image_lab_path(tmp_path: Path) -> None:
    result, calls = _start_workspace(
        tmp_path,
        overrides={"ISAACLAB_ROOT": "", "ISAACLAB_PATH": str(tmp_path / "isaaclab")},
    )
    assert result.returncode == 0, result.stderr
    patches = [call["args"] for call in calls if call["args"][:1] == ["record-dex-patch"]]
    assert patches == [["record-dex-patch"]]
    stage_patches = [call for call in calls if "apply" in call["args"]]
    assert stage_patches
    assert all(call["args"][:2] == ["-C", str(tmp_path / "isaaclab")] for call in stage_patches)
    assert calls[-1]["command"] == "dex_scale"


@pytest.mark.parametrize("filename", ["dex_server_run.yaml", "dex_server_run_multi.yaml"])
@pytest.mark.parametrize("cameras", ["0", "1"])
def test_startup_populates_empty_workspace_before_serving(tmp_path: Path, filename: str, cameras: str) -> None:
    result, calls = _start_workspace(
        tmp_path,
        filename,
        cameras,
        {"DEX_RL_BRANCH": "test/custom-rl", "DEX_SCALE_BRANCH": "test/custom-scale"},
    )
    assert result.returncode == 0, result.stderr
    workspace = tmp_path / "workspace"
    clones = [call for call in calls if call["command"] == "git" and call["args"][0] == "clone"]
    assert {Path(call["args"][2]).name for call in clones} == {
        "fabrics-sim",
        "dex",
        "dex-rl",
        "dex_scale",
    }
    assert {Path(call["args"][2]).name: call["args"][1] for call in clones} == {
        "fabrics-sim": "https://github.com/NVlabs/Fabrics.git",
        "dex": "https://github.com/NVlabs/Dex.git",
        "dex-rl": "https://github.com/NVlabs/DexRL.git",
        "dex_scale": "https://github.com/NVlabs/DexScale.git",
    }
    checkouts = {
        Path(call["args"][1]).name: call["args"][3]
        for call in calls
        if call["command"] == "git" and "checkout" in call["args"]
    }
    assert checkouts == {
        "fabrics-sim": "release/1.1.0",
        "dex": "release/1.1.0",
        "dex-rl": "test/custom-rl",
        "dex_scale": "test/custom-scale",
    }
    installs = [call["args"] for call in calls if call["command"] in {"python", "uv"}]
    assert installs == [
        [
            "pip",
            "install",
            "-e",
            str(workspace / "fabrics-sim"),
            "-e",
            str(workspace / "dex-rl"),
            "-e",
            str(workspace / "dex"),
            "-e",
            str(workspace / "dex_scale"),
            "setuptools>=64,<80",
            "wandb>=0.29,<0.30",
        ],
    ]
    install_index = next(index for index, call in enumerate(calls) if call["command"] == "uv")
    dex_patch_index = next(index for index, call in enumerate(calls) if call["args"][:1] == ["record-dex-patch"])
    stage_patch_index = next(index for index, call in enumerate(calls) if "apply" in call["args"])
    assert install_index < dex_patch_index < stage_patch_index < len(calls) - 1
    assert calls[dex_patch_index]["args"] == ["record-dex-patch"]
    assert any(call["args"] == ["record-urdfpy-patch"] for call in calls)
    assert any(
        call["args"]
        == [
            "-C",
            str(tmp_path / "isaaclab"),
            "-c",
            f"safe.directory={tmp_path / 'isaaclab'}",
            "apply",
            "--reverse",
            "--check",
            str(workspace / "dex_scale/patches/isaaclab-stage-reuse.patch"),
        ]
        for call in calls
    )
    assert [call["command"] for call in calls[:3]] == ["ibv_devinfo", "ibv_devinfo", "cat"]
    assert not any("credential" in call["args"] for call in calls)
    assert [call["args"] for call in calls if call["command"] == "cat"] == [["/tmp/wandb/api-key"]]
    assert not (workspace / "dex/src/dextrah/assets/robot.usd").exists()
    server = calls[-1]
    assert server["command"] == "dex_scale"
    assert server["args"][:6] == ["serve", "--gpus", "0:1", "1:1", "2:1", "3:1"]
    assert ("--enable_cameras" in server["args"]) == (cameras == "1")
    assert "--viz" not in server["args"]
    assert server["cwd"] == str(workspace / "dex_scale")
    assert server["wandb_authenticated"]
    assert server["environment"] == {
        "DEX_SCALE_DEPS_ROOT": str(workspace),
        "PYTHONUNBUFFERED": "1",
        "NCCL_NET": "NCCL RDMA Plugin v8",
        "GLOO_SOCKET_IFNAME": "eth0",
    }
    assert "test-wandb-secret" not in result.stdout + result.stderr


def test_startup_requires_credentials_before_installing(tmp_path: Path) -> None:
    result, calls = _start_workspace(tmp_path, overrides={"OSMO_MISSING_CREDENTIAL": "/tmp/wandb/api-key"})
    assert result.returncode != 0
    assert "missing credential" in result.stderr
    assert not any(call["command"] in {"python", "uv", "dex_scale"} for call in calls)


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"NCCL_NET": "Socket"}, "requires NCCL_NET=NCCL RDMA Plugin v8"),
        ({"OSMO_PATCH_MISMATCH": "1"}, "use an image whose Isaac Lab matches this dex-scale revision"),
        ({"OSMO_DEX_PATCH_MISMATCH": "1"}, "Dex patch does not apply"),
        ({"OSMO_FAIL_INSTALL": "fabrics-sim"}, "package installation failed"),
    ],
)
def test_startup_refuses_to_serve_after_setup_failure(tmp_path: Path, overrides: dict[str, str], error: str) -> None:
    result, calls = _start_workspace(tmp_path, overrides=overrides)
    assert result.returncode != 0
    assert error in result.stderr
    assert not any(call["command"] == "dex_scale" for call in calls)


# "root" keeps the package at the checkout root, a layout startup does not serve.
@pytest.mark.parametrize("layout", ["none", "root"])
def test_startup_refuses_a_unified_checkout_without_the_src_package(tmp_path: Path, layout: str) -> None:
    result, calls = _start_workspace(tmp_path, overrides={"OSMO_DEXTRAH_LAYOUT": layout, "DEX_BRANCH": "test/unified"})

    assert result.returncode != 0
    unified = tmp_path / "workspace/dex"
    assert result.stderr.splitlines()[-1] == (
        f"dex at test/unified has no {unified / 'src/dextrah/__init__.py'}; rebase the branch "
        "onto release/1.1.0, where the package is under src/"
    )
    assert not any(call["command"] == "dex_scale" for call in calls)


def test_startup_reuses_an_existing_checkout_without_removing_it(tmp_path: Path) -> None:
    result, calls = _start_workspace(tmp_path, existing_repos=True)
    assert result.returncode == 0, result.stderr
    checkout = tmp_path / "workspace/dex-rl"
    assert (checkout / "preserved.txt").read_text() == "existing checkout"
    assert any(call["args"] == ["-C", str(checkout), "fetch", "origin"] for call in calls)
    assert not any(call["args"][:1] == ["clone"] and call["args"][-1] == str(checkout) for call in calls)


def _git(checkout: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=OSMO test",
            "-c",
            "user.email=osmo-test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-C",
            str(checkout),
            *args,
        ],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.strip()


def _workflow_default(key: str) -> str:
    # default-values is the workflow file's last top-level key, so everything after it is that map.
    source = (ROOT / "scripts/osmo/dex_server_run.yaml").read_text()
    return str(yaml.safe_load(source.split("default-values:", 1)[1])[key])


@pytest.fixture
def real_git_workspace(tmp_path: Path) -> tuple[Path, Path, str]:
    origin = tmp_path / "origin"
    origin.mkdir()
    # start_dex_server.sh checks dex-rl out on the workflow's dex_rl default unless a test overrides
    # DEX_RL_BRANCH, so the fixture origin is created on that branch (whatever it names).
    _git(origin, "init", f"--initial-branch={_workflow_default('dex_rl')}")
    (origin / "upstream.txt").write_text("original upstream")
    (origin / "local.txt").write_text("original local")
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "Initial fixture")
    original = _git(origin, "rev-parse", "HEAD")
    _git(origin, "tag", "fixture-pin")
    checkout = tmp_path / "workspace/dex-rl"
    _git(tmp_path, "clone", str(origin), str(checkout))
    (origin / "upstream.txt").write_text("updated upstream")
    _git(origin, "commit", "-am", "Advance fixture remote")
    return origin, checkout, original


def _real_git_overrides(checkout: Path) -> dict[str, str]:
    git = shutil.which("git")
    assert git is not None
    return {"OSMO_REAL_GIT": git, "OSMO_REAL_GIT_CHECKOUT": str(checkout)}


def test_startup_advances_existing_branch_and_preserves_local_work(
    tmp_path: Path, real_git_workspace: tuple[Path, Path, str]
) -> None:
    origin, checkout, _ = real_git_workspace
    (checkout / "local.txt").write_text("local edits")
    (checkout / "untracked.txt").write_text("local untracked file")

    result, _ = _start_workspace(tmp_path, overrides=_real_git_overrides(checkout))

    assert result.returncode == 0, result.stderr
    assert _git(checkout, "rev-parse", "HEAD") == _git(origin, "rev-parse", "HEAD")
    assert (checkout / "upstream.txt").read_text() == "updated upstream"
    assert (checkout / "local.txt").read_text() == "local edits"
    assert (checkout / "untracked.txt").read_text() == "local untracked file"


def test_startup_refuses_diverged_branch_without_losing_local_commits(
    tmp_path: Path, real_git_workspace: tuple[Path, Path, str]
) -> None:
    _, checkout, _ = real_git_workspace
    (checkout / "local.txt").write_text("local committed work")
    _git(checkout, "commit", "-am", "Local fixture commit")
    local_head = _git(checkout, "rev-parse", "HEAD")

    result, calls = _start_workspace(tmp_path, overrides=_real_git_overrides(checkout))

    assert result.returncode != 0
    assert _git(checkout, "rev-parse", "HEAD") == local_head
    assert (checkout / "local.txt").read_text() == "local committed work"
    assert not any(call["command"] == "dex_scale" for call in calls)


@pytest.mark.parametrize("revision", ["commit", "tag"])
def test_startup_preserves_explicit_commit_and_tag_pins(
    tmp_path: Path, real_git_workspace: tuple[Path, Path, str], revision: str
) -> None:
    _, checkout, original = real_git_workspace
    overrides = _real_git_overrides(checkout)
    overrides["DEX_RL_BRANCH"] = original if revision == "commit" else "fixture-pin"

    result, _ = _start_workspace(tmp_path, overrides=overrides)

    assert result.returncode == 0, result.stderr
    assert _git(checkout, "rev-parse", "HEAD") == original
    assert (checkout / "upstream.txt").read_text() == "original upstream"


@pytest.mark.parametrize("inherited_path", ["", "existing"])
def test_startup_exposes_unified_package_before_inherited_pythonpath(tmp_path: Path, inherited_path: str) -> None:
    existing = tmp_path / "existing"
    (existing / "dextrah").mkdir(parents=True)
    (existing / "dextrah/__init__.py").write_text("")
    original_pythonpath = str(existing) if inherited_path else ""

    result, calls = _start_workspace(tmp_path, overrides={"PYTHONPATH": original_pythonpath})

    assert result.returncode == 0, result.stderr
    unified = tmp_path / "workspace/dex"
    # Startup leaves payloads in the verified asset cache, never in the source checkout.
    assert not list(unified.rglob("robot.usd"))
    server_pythonpath = calls[-1]["pythonpath"]
    assert server_pythonpath == str(unified / "src") + (os.pathsep + str(existing) if inherited_path else "")
    imported = subprocess.run(
        [sys.executable, "-S", "-c", "import importlib.util; print(importlib.util.find_spec('dextrah').origin)"],
        cwd=tmp_path,
        env=os.environ | {"PYTHONPATH": server_pythonpath},
        text=True,
        capture_output=True,
        check=True,
    )
    assert Path(imported.stdout.strip()) == unified / "src/dextrah/__init__.py"


def test_startup_preserves_a_user_supplied_wandb_entity(tmp_path: Path) -> None:
    result, calls = _start_workspace(tmp_path, overrides={"WANDB_ENTITY": "custom-team"})
    assert result.returncode == 0, result.stderr
    assert calls[-1]["environment"]["WANDB_ENTITY"] == "custom-team"
