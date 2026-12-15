#!/usr/bin/env bash
# Run the env-teardown leak test in the workspace venv.
#
# Usage:
#   tests/run_env_close_memory_leak.sh
#   tests/run_env_close_memory_leak.sh --task Isaac-Ant-Direct --cycles 4
#   tests/run_env_close_memory_leak.sh --task Dextrah-KukaAllegro-Pose-Lift-Program --cycles 4
#
# Exits non-zero when a cycle-over-cycle leak is detected, so it can gate CI.
set -eo pipefail

TEST_PY="$(cd "$(dirname "$0")" && pwd)/test_env_close_memory_leak.py"
PYTHON="${DEX_PYTHON:-python}"

if ! command -v "${PYTHON}" >/dev/null 2>&1; then
    echo "python not found at ${PYTHON}; set DEX_PYTHON to your interpreter" >&2
    exit 1
fi

exec "${PYTHON}" "${TEST_PY}" "$@"
