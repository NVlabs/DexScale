#!/bin/bash
#####################################################################################
# Add Path to DexScaleServer and All Workers
#
# This script adds a directory to sys.path for both:
# - DexScaleServer process (for orchestrator/learner imports)
# - All DexScaleSimWorker processes (for rollout imports)
#
# Usage:
#   ./add_path_to_all.sh <PATH> [DEX_SERVER_URL]
#
# Example:
#   ./add_path_to_all.sh /dex_ws/dex http://localhost:9000
#
#####################################################################################

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <PATH> [DEX_SERVER_URL]"
    echo ""
    echo "Example:"
    echo "  $0 /dex_ws/dex http://localhost:9000"
    exit 1
fi

PATH_TO_ADD="$1"
DEX_SERVER="${2:-http://localhost:9000}"

# Resolve absolute path
PATH_TO_ADD=$(realpath "${PATH_TO_ADD}")

# Detect Python executable
if [ -f "/workspace/isaaclab/_isaac_sim/python.sh" ]; then
    PYTHON="/workspace/isaaclab/_isaac_sim/python.sh"
elif [ -f "/isaac-sim/python.sh" ]; then
    PYTHON="/isaac-sim/python.sh"
else
    PYTHON="python3"
fi

echo "============================================================"
echo "Adding Path to DexScaleServer and Workers"
echo "============================================================"
echo "Path:       ${PATH_TO_ADD}"
echo "DexScaleServer:  ${DEX_SERVER}"
echo ""

# Step 1: Add to server
echo "Step 1: Adding path to DexScaleServer..."
SERVER_RESPONSE=$(curl -s -X POST "${DEX_SERVER}/server/add_path" \
    -H "Content-Type: application/json" \
    -d "{\"path\": \"${PATH_TO_ADD}\"}")

SERVER_STATUS=$(echo "${SERVER_RESPONSE}" | ${PYTHON} -c "import sys, json; print(json.load(sys.stdin).get('status', 'unknown'))" 2>/dev/null || echo "error")

if [ "${SERVER_STATUS}" = "success" ]; then
    echo "✓ Path added to server"
    echo "${SERVER_RESPONSE}" | ${PYTHON} -m json.tool
else
    echo "✗ Failed to add path to server"
    echo "${SERVER_RESPONSE}"
    exit 1
fi
echo ""

# Step 2: Add to all workers
echo "Step 2: Adding path to all workers..."
WORKER_RESPONSE=$(curl -s -X POST "${DEX_SERVER}/workers/add_path" \
    -H "Content-Type: application/json" \
    -d "{\"path\": \"${PATH_TO_ADD}\"}")

WORKER_STATUS=$(echo "${WORKER_RESPONSE}" | ${PYTHON} -c "import sys, json; print(json.load(sys.stdin).get('status', 'unknown'))" 2>/dev/null || echo "error")

if [ "${WORKER_STATUS}" = "success" ]; then
    echo "✓ Path added to workers"
    echo "${WORKER_RESPONSE}" | ${PYTHON} -m json.tool
else
    echo "✗ Failed to add path to workers"
    echo "${WORKER_RESPONSE}"
    exit 1
fi
echo ""

echo "============================================================"
echo "✓ Path Added Successfully"
echo "============================================================"
echo ""
echo "Path '${PATH_TO_ADD}' is now available in:"
echo "  - DexScaleServer process (for orchestrator/learner)"
echo "  - All DexScaleSimWorker processes (for rollouts)"
echo ""
echo "You can now:"
echo "  1. Import from this path in orchestrator scripts"
echo "  2. Submit rollout scripts that use packages from this path"
echo ""
