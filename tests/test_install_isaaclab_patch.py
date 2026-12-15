"""Exercise patch installation against ordinary source trees without Git metadata."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture
def patch_installation(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "dex scale"
    script = repo / "scripts/utils/install_isaaclab_patch.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(Path(__file__).parents[1] / "scripts/utils/install_isaaclab_patch.sh", script)
    patches = repo / "patches"
    patches.mkdir()
    (patches / "isaaclab-stage-reuse.patch").write_text(
        "diff --git a/source/first.py b/source/first.py\n"
        "--- a/source/first.py\n"
        "+++ b/source/first.py\n"
        "@@ -1 +1 @@\n"
        "-first_original\n"
        "+first_patched\n"
        "diff --git a/source/second.py b/source/second.py\n"
        "--- a/source/second.py\n"
        "+++ b/source/second.py\n"
        "@@ -1 +1 @@\n"
        "-second_original\n"
        "+second_patched\n"
    )
    lab = tmp_path / "Isaac Lab"
    (lab / "source").mkdir(parents=True)
    (lab / "source/first.py").write_text("first_original\n")
    (lab / "source/second.py").write_text("second_original\n")
    (lab / "isaaclab.sh").write_text(
        '#!/usr/bin/env bash\nprintf "%s|%s\\n" "$PWD" "$*" >> install.log\n'
        "if [[ -f fail_install ]]; then exit 19; fi\n"
    )
    return script, lab


def run_installer(script: Path, lab: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(script), *args, str(lab)],
        env={**os.environ, "HOME": str(lab.parent), "GIT_CONFIG_GLOBAL": str(lab.parent / ".gitconfig")},
        cwd=lab.parent,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_patch_only_applies_and_repeats_without_installing(patch_installation: tuple[Path, Path]) -> None:
    script, lab = patch_installation
    for message in ("Applied Isaac Lab runtime patch.", "already applied"):
        result = run_installer(script, lab, "--patch-only")
        assert result.returncode == 0, result.stderr
        assert message in result.stdout
        assert (lab / "source/first.py").read_text() == "first_patched\n"
        assert (lab / "source/second.py").read_text() == "second_patched\n"
        assert not (lab / "install.log").exists()
        assert not (lab.parent / ".gitconfig").exists()


def test_applies_from_arbitrary_cwd_without_git_and_can_repeat(patch_installation: tuple[Path, Path]) -> None:
    script, lab = patch_installation
    assert not (lab / ".git").exists()

    first = run_installer(script, lab)
    assert first.returncode == 0, first.stderr
    assert "Applied Isaac Lab runtime patch." in first.stdout
    assert (lab / "source/first.py").read_text() == "first_patched\n"
    assert (lab / "source/second.py").read_text() == "second_patched\n"

    second = run_installer(script, lab)
    assert second.returncode == 0, second.stderr
    assert "already applied" in second.stdout
    assert (lab / "install.log").read_text().splitlines() == [f"{lab}|--install"] * 2


@pytest.mark.parametrize("first_content", ["incompatible\n", "first_patched\n"])
@pytest.mark.parametrize("args", [(), ("--patch-only",)])
def test_incompatible_or_partial_patch_does_not_modify_or_install(
    patch_installation: tuple[Path, Path], first_content: str, args: tuple[str, ...]
) -> None:
    script, lab = patch_installation
    (lab / "source/first.py").write_text(first_content)

    result = run_installer(script, lab, *args)

    assert result.returncode != 0
    assert "sources do not match" in result.stderr
    assert (lab / "source/first.py").read_text() == first_content
    assert (lab / "source/second.py").read_text() == "second_original\n"
    assert not (lab / "install.log").exists()


def test_install_failure_propagates_and_retry_installs(patch_installation: tuple[Path, Path]) -> None:
    script, lab = patch_installation
    failure = lab / "fail_install"
    failure.touch()

    first = run_installer(script, lab)
    assert first.returncode == 19
    failure.unlink()

    second = run_installer(script, lab)
    assert second.returncode == 0, second.stderr
    assert "already applied" in second.stdout
    assert (lab / "install.log").read_text().splitlines() == [f"{lab}|--install"] * 2


def test_requires_source_root(patch_installation: tuple[Path, Path]) -> None:
    script, lab = patch_installation
    (lab / "isaaclab.sh").unlink()

    result = run_installer(script, lab)

    assert result.returncode != 0
    assert "must contain isaaclab.sh" in result.stderr
    assert (lab / "source/first.py").read_text() == "first_original\n"
    assert not (lab / "install.log").exists()
