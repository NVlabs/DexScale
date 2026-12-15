"""Run actual warm subprocesses without GPU or simulator work."""

import os
import subprocess
import sys
from pathlib import Path


def test_warm_process_identity_environment_cleanup_and_ddp():
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(root / "src")}
    result = subprocess.run(
        [sys.executable, str(root / "tests/helpers/warm_process_probe.py")],
        env=env,
        text=True,
        capture_output=True,
        timeout=75,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "warm process checks passed" in result.stdout
