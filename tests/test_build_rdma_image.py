"""Validate image-build orchestration without starting Docker."""

import os
import re
import subprocess
from pathlib import Path

import pytest


def test_help_prints_options_and_examples_without_shell_commands() -> None:
    result = subprocess.run(
        ["bash", str(Path(__file__).parents[1] / "docker/build_rdma_image.sh"), "--help"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 0, result.stderr
    for option in ("--base", "--tag", "--push", "--help"):
        assert option in result.stdout
    assert "./docker/build_rdma_image.sh --base <il-sim-image> --tag <rdma-image> --push" in result.stdout
    assert "set -euo" not in result.stdout
    assert "REPO_ROOT=" not in result.stdout


def test_hpcx_checksum_precedes_extraction_and_image_has_no_patch_layer() -> None:
    text = (Path(__file__).parents[1] / "docker/Dockerfile.rdma").read_text()
    assert re.search(r"^ARG HPCX_SHA256=[0-9a-f]{64}$", text, flags=re.M)
    assert re.search(
        r'curl -fsSL "\$HPCX_URL" -o (\S+) \\\n'
        r'\s*&& echo "\$HPCX_SHA256  \1" \| sha256sum -c - \\\n'
        r'\s*&& tar -xjf \1', text,
    )
    assert not re.search(r"^(COPY|ADD) ", text, flags=re.M)
    assert "install_isaaclab_patch" not in text


def test_requires_explicit_base_before_invoking_docker(tmp_path: Path) -> None:
    invoked = tmp_path / "docker.called"
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/bash\ntouch "$DOCKER_TEST_MARKER"\n')
    docker.chmod(0o755)
    environment = os.environ | {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "DOCKER_TEST_MARKER": str(invoked),
    }
    result = subprocess.run(
        ["bash", str(Path(__file__).parents[1] / "docker/build_rdma_image.sh"),
         "--tag", "local/test:patched"],
        env=environment, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0
    assert "--base" in result.stderr
    assert not invoked.exists()


@pytest.mark.parametrize("failure", ["", "build", "run"])
def test_builds_rdma_layer_and_verifies_before_push(tmp_path: Path, failure: str) -> None:
    commands = tmp_path / "docker.calls"
    docker = tmp_path / "docker"
    docker.write_text(
        "#!/usr/bin/env bash\n"
        'printf "%s\\0" "$@" >> "$DOCKER_TEST_LOG"\n'
        'printf "\\0" >> "$DOCKER_TEST_LOG"\n'
        'if [[ "$1" == "$DOCKER_TEST_FAIL_COMMAND" ]]; then exit 29; fi\n'
    )
    docker.chmod(0o755)
    repo = Path(__file__).parents[1]
    environment = os.environ | {
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "DOCKER_TEST_LOG": str(commands),
        "DOCKER_TEST_FAIL_COMMAND": failure,
    }
    result = subprocess.run(
        [
            "bash",
            str(repo / "docker/build_rdma_image.sh"),
            "--tag",
            "local/test:patched",
            "--base",
            "local/test:base",
            "--push",
        ],
        cwd=tmp_path,
        env=environment,
        text=True,
        capture_output=True,
        timeout=10,
    )
    calls = [call.decode().split("\0") for call in commands.read_bytes().split(b"\0\0") if call]
    assert calls[0] == [
        "build",
        "-f",
        str(repo / "docker/Dockerfile.rdma"),
        "--build-arg",
        "BASE_IMAGE=local/test:base",
        "-t",
        "local/test:patched",
        str(repo),
    ]
    if failure:
        assert result.returncode == 29
        assert [call[0] for call in calls] == (["build"] if failure == "build" else ["build", "run"])
    else:
        assert result.returncode == 0, result.stderr
        assert [call[0] for call in calls] == ["build", "run", "push"]
        assert calls[-1] == ["push", "local/test:patched"]

    if failure != "build":
        assert calls[1][:6] == ["run", "--rm", "--entrypoint", "/bin/bash", "local/test:patched", "-c"]
        verification = calls[1][6]
        assert "isaaclab" not in verification.lower()
        checked = subprocess.run(["bash", "-n"], input=verification, text=True, capture_output=True)
        assert checked.returncode == 0, checked.stderr


@pytest.mark.parametrize("plugin_state", ["healthy", "missing", "ldd_error", "unresolved"])
def test_verification_rejects_missing_or_unreadable_plugin(tmp_path: Path, plugin_state: str) -> None:
    """Execute the container verifier with isolated library paths and tool stubs."""
    tools = tmp_path / "bin"
    tools.mkdir()
    verification_file = tmp_path / "verification.sh"
    scripts = {
        "docker": '#!/bin/bash\nif [[ "$1" == run ]]; then printf "%s" "$7" > "$VERIFICATION_FILE"; fi\n',
        "id": "#!/bin/bash\necho 0\n",
        "ibv_devinfo": "#!/bin/bash\nexit 0\n",
        "ldconfig": "#!/bin/bash\nexit 0\n",
        "ldd": (
            '#!/bin/bash\nif [[ ! -f "$1" || "$PLUGIN_STATE" == ldd_error ]]; then\n'
            '  echo "ldd: cannot inspect plugin" >&2; exit 2\n'
            'elif [[ "$PLUGIN_STATE" == unresolved ]]; then\n'
            '  echo "libsharp_coll.so => not found"\n'
            'else\n  echo "libc.so.6 => /lib/libc.so.6"\nfi\n'
        ),
    }
    for name, script in scripts.items():
        executable = tools / name
        executable.write_text(script)
        executable.chmod(0o755)
    environment = os.environ | {
        "PATH": f"{tools}:{os.environ['PATH']}",
        "VERIFICATION_FILE": str(verification_file),
        "PLUGIN_STATE": plugin_state,
    }
    subprocess.run(
        ["bash", str(Path(__file__).parents[1] / "docker/build_rdma_image.sh"),
         "--base", "local/test:base", "--tag", "local/test:patched"],
        env=environment,
        check=True,
        capture_output=True,
        timeout=10,
    )
    plugin = tmp_path / "libnccl-net.so"
    if plugin_state != "missing":
        plugin.touch()
    provider = tmp_path / "mlx5.driver"
    provider.touch()
    verification = (
        verification_file.read_text()
        .replace("/opt/hpcx/nccl_rdma_sharp_plugin/lib/libnccl-net.so", str(plugin))
        .replace("/etc/libibverbs.d/mlx5.driver", str(provider))
    )
    result = subprocess.run(["bash", "-c", verification], env=environment, text=True, capture_output=True, timeout=10)

    assert (result.returncode == 0) == (plugin_state == "healthy"), result.stdout + result.stderr
    if plugin_state != "healthy":
        assert "FAIL:" in result.stdout
