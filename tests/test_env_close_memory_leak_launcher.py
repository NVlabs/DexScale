"""Interpreter selection for the leak probe, without launching a simulator."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("run_env_close_memory_leak.sh")


@pytest.mark.parametrize("selection", ["default", "name", "absolute"])
def test_probe_uses_selected_interpreter(tmp_path: Path, selection: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    interpreter = bin_dir / "python"
    interpreter.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\nexit 37\n')
    interpreter.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}")
    env.pop("DEX_PYTHON", None)
    if selection == "name":
        env["DEX_PYTHON"] = "python"
    elif selection == "absolute":
        env["DEX_PYTHON"] = str(interpreter)
    result = subprocess.run(
        ["/bin/bash", str(SCRIPT), "--cycles", "4"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 37, result.stderr
    assert result.stdout.splitlines() == [str(SCRIPT.with_name("test_env_close_memory_leak.py")), "--cycles", "4"]


def test_probe_rejects_missing_interpreter(tmp_path: Path) -> None:
    missing = str(tmp_path / "missing-python")
    result = subprocess.run(
        ["/bin/bash", str(SCRIPT)],
        env=dict(os.environ, DEX_PYTHON=missing),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert missing in result.stderr
    assert "DEX_PYTHON" in result.stderr
