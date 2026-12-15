#!/bin/bash
#####################################################################################
# Run Path Management Tests
#
# This script starts a DexScaleServer (if not running) and executes the path management
# test suite.
#
# Usage:
#   ./run_path_tests.sh [OPTIONS]
#
# Options:
#   --no-integration    Skip integration tests (don't require workers)
#   --keep-server       Don't stop server after tests
#   --verbose           Enable verbose output
#   --help              Show this help message
#
# Example:
#   ./run_path_tests.sh --no-integration
#
#####################################################################################

set -euo pipefail

# Default options
SKIP_INTEGRATION=false
KEEP_SERVER=false
VERBOSE=""
SERVER_PID=""

# Detect Python executable
if [ -f "/workspace/isaaclab/_isaac_sim/python.sh" ]; then
    PYTHON="/workspace/isaaclab/_isaac_sim/python.sh"
elif [ -f "/isaac-sim/python.sh" ]; then
    PYTHON="/isaac-sim/python.sh"
else
    PYTHON="python3"
fi

# Function to display help
display_help() {
    head -n 20 "$0" | grep "^#" | cut -c 3-
    exit 0
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-integration)
            SKIP_INTEGRATION=true
            shift
            ;;
        --keep-server)
            KEEP_SERVER=true
            shift
            ;;
        --verbose)
            VERBOSE="-vv"
            shift
            ;;
        --help)
            display_help
            ;;
        *)
            echo "Unknown option: $1"
            display_help
            ;;
    esac
done

echo "============================================================"
echo "Path Management Test Suite"
echo "============================================================"
echo ""

# Check if DexScaleServer is already running
echo "Checking for DexScaleServer..."
if curl -s --max-time 2 http://localhost:9000/server/paths > /dev/null 2>&1; then
    echo "✓ DexScaleServer is already running"
    SERVER_WAS_RUNNING=true
else
    echo "Starting DexScaleServer..."
    SERVER_WAS_RUNNING=false
    
    # Start DexScaleServer in background
    cd "$(dirname "$0")/.."
    ${PYTHON} scripts/examples/simple/example_dex_server_pool.py > /tmp/dexserver_test.log 2>&1 &
    SERVER_PID=$!
    
    echo "  Server PID: ${SERVER_PID}"
    echo "  Log: /tmp/dexserver_test.log"
    
    # Wait for server to be ready
    echo "  Waiting for server to be ready..."
    MAX_WAIT=30
    ELAPSED=0
    while [ $ELAPSED -lt $MAX_WAIT ]; do
        if curl -s --max-time 2 http://localhost:9000/server/paths > /dev/null 2>&1; then
            echo "✓ DexScaleServer is ready"
            break
        fi
        sleep 1
        ELAPSED=$((ELAPSED + 1))
    done
    
    if [ $ELAPSED -ge $MAX_WAIT ]; then
        echo "✗ DexScaleServer failed to start within ${MAX_WAIT}s"
        echo "  Check log: /tmp/dexserver_test.log"
        exit 1
    fi
fi
echo ""

# Build pytest command
PYTEST_CMD="pytest tests/test_path_management.py ${VERBOSE}"

if [ "${SKIP_INTEGRATION}" = true ]; then
    PYTEST_CMD="${PYTEST_CMD} -m 'not integration'"
    echo "Running tests (skipping integration tests)..."
else
    echo "Running all tests..."
fi
echo ""

# Run tests
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${PROJECT_ROOT}"
${PYTHON} -m ${PYTEST_CMD}
TEST_EXIT_CODE=$?

echo ""
echo "============================================================"
if [ $TEST_EXIT_CODE -eq 0 ]; then
    echo "✓ All Tests Passed!"
else
    echo "✗ Some Tests Failed (exit code: ${TEST_EXIT_CODE})"
fi
echo "============================================================"
echo ""

# Stop server if we started it
if [ "${SERVER_WAS_RUNNING}" = false ] && [ "${KEEP_SERVER}" = false ]; then
    if [ -n "${SERVER_PID}" ]; then
        echo "Stopping DexScaleServer (PID: ${SERVER_PID})..."
        kill ${SERVER_PID} 2>/dev/null || true
        echo "✓ Server stopped"
    fi
fi

exit $TEST_EXIT_CODE

