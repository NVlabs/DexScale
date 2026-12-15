#!/bin/bash
#####################################################################################
# Remove Path from DexScaleServer and All Workers
#
# This script removes a directory from sys.path for both:
# - DexScaleServer process (orchestrator/learner imports)
# - All DexScaleSimWorker processes (rollout imports)
#
# Usage:
#   ./remove_path_from_all.sh <PATH> [--reload-modules] [DEX_SERVER_URL]
#
# Options:
#   --reload-modules    Unload cached modules from this path
#
# Example:
#   ./remove_path_from_all.sh /dex_ws/dex --reload-modules http://localhost:9000
#
#####################################################################################

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <PATH> [--reload-modules] [DEX_SERVER_URL]"
    echo ""
    echo "Example:"
    echo "  $0 /dex_ws/dex --reload-modules http://localhost:9000"
    exit 1
fi

PATH_TO_REMOVE="$1"
shift

# Parse optional flags
RELOAD_MODULES="false"
DEX_SERVER="http://localhost:9000"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --reload-modules)
            RELOAD_MODULES="true"
            shift
            ;;
        http://*)
            DEX_SERVER="$1"
            shift
            ;;
        *)
            echo "Unknown argument: $1"
            exit 1
            ;;
    esac
done

# Detect Python executable
if [ -f "/workspace/isaaclab/_isaac_sim/python.sh" ]; then
    PYTHON="/workspace/isaaclab/_isaac_sim/python.sh"
elif [ -f "/isaac-sim/python.sh" ]; then
    PYTHON="/isaac-sim/python.sh"
else
    PYTHON="python3"
fi

echo "============================================================"
echo "Removing Path from DexScaleServer and Workers"
echo "============================================================"
echo "Path:           ${PATH_TO_REMOVE}"
echo "DexScaleServer:      ${DEX_SERVER}"
echo "Reload Modules: ${RELOAD_MODULES}"
echo ""

# Step 1: Remove from server
echo "Step 1: Removing path from DexScaleServer..."
SERVER_RESPONSE=$(curl -s -X POST "${DEX_SERVER}/server/remove_path" \
    -H "Content-Type: application/json" \
    -d "{\"path\": \"${PATH_TO_REMOVE}\", \"reload_modules\": ${RELOAD_MODULES}}")

SERVER_STATUS=$(echo "${SERVER_RESPONSE}" | ${PYTHON} -c "import sys, json; print(json.load(sys.stdin).get('status', 'unknown'))" 2>/dev/null || echo "error")

if [ "${SERVER_STATUS}" = "success" ]; then
    echo "✓ Path removed from server"
    echo "${SERVER_RESPONSE}" | ${PYTHON} -m json.tool
else
    echo "⚠️  Server removal status: ${SERVER_STATUS}"
    echo "${SERVER_RESPONSE}"
fi
echo ""

# Step 2: Remove from all workers
echo "Step 2: Removing path from all workers..."
WORKER_RESPONSE=$(curl -s -X POST "${DEX_SERVER}/workers/remove_path" \
    -H "Content-Type: application/json" \
    -d "{\"path\": \"${PATH_TO_REMOVE}\", \"reload_modules\": ${RELOAD_MODULES}}")

WORKER_STATUS=$(echo "${WORKER_RESPONSE}" | ${PYTHON} -c "import sys, json; print(json.load(sys.stdin).get('status', 'unknown'))" 2>/dev/null || echo "error")

if [ "${WORKER_STATUS}" = "success" ]; then
    echo "✓ Path removed from workers"
    echo "${WORKER_RESPONSE}" | ${PYTHON} -m json.tool
else
    echo "⚠️  Worker removal status: ${WORKER_STATUS}"
    echo "${WORKER_RESPONSE}"
fi
echo ""

echo "============================================================"
echo "✓ Path Removal Complete"
echo "============================================================"
