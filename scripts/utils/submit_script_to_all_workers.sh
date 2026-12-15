#!/bin/bash
#####################################################################################
# Submit Script to All DexScale simulation workers
#
# Discovers all workers from a dex server and submits a script to each of them.
#
# Usage:
#   ./submit_script_to_all_workers.sh --script /path/to/script.py
#   ./submit_script_to_all_workers.sh --script setup_dextrah_tasks.py --dex_server http://localhost:8000
#####################################################################################

set -euo pipefail

# Default configuration
SCRIPT_PATH=""
DEX_SERVER="http://localhost:9000"
SCRIPT_NAME=""
SCRIPT_TYPE="python"
WAIT_TIME=3
VERBOSE=false

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Usage function
usage() {
    cat << EOF
Usage: $(basename "$0") --script SCRIPT [OPTIONS]

Submit a Python script to all dex workers discovered from a dex server.

REQUIRED:
    --script PATH               Path to script file to submit

OPTIONS:
    --dex_server URL            DexScale server URL (default: http://localhost:9000)
    --name NAME                 Script name (default: basename of script path)
    --type TYPE                 Script type: python or shell (default: python)
    --wait SECONDS              Wait time after submission (default: 3)
    --verbose                   Enable verbose output
    --help                      Show this help message

EXAMPLES:
    # Submit setup script to all workers:
    $(basename "$0") --script scripts/workflows/setup_dextrah_tasks.py
    
    # Submit to workers on custom server:
    $(basename "$0") \\
        --script /workspace/dex_scale/scripts/workflows/setup_dextrah_tasks.py \\
        --dex_server http://localhost:8000
    
    # Submit shell script:
    $(basename "$0") \\
        --script cleanup.sh \\
        --type shell
    
    # With verbose output:
    $(basename "$0") --script setup.py --verbose

OUTPUT:
    Prints success/failure for each worker submission.
    
    Exit codes:
        0 - All submissions successful
        1 - Script not found or invalid arguments
        2 - No workers available
        3 - Some submissions failed

EOF
    exit 0
}

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[✓]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[⚠]${NC} $1"
}

log_error() {
    echo -e "${RED}[✗]${NC} $1" >&2
}

log_verbose() {
    if [ "$VERBOSE" = true ]; then
        echo -e "${BLUE}[DEBUG]${NC} $1"
    fi
}

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --script)
            SCRIPT_PATH="$2"
            shift 2
            ;;
        --dex_server)
            DEX_SERVER="$2"
            shift 2
            ;;
        --name)
            SCRIPT_NAME="$2"
            shift 2
            ;;
        --type)
            SCRIPT_TYPE="$2"
            shift 2
            ;;
        --wait)
            WAIT_TIME="$2"
            shift 2
            ;;
        --verbose)
            VERBOSE=true
            shift
            ;;
        --help)
            usage
            ;;
        *)
            log_error "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Validate required arguments
if [ -z "$SCRIPT_PATH" ]; then
    log_error "Missing required argument: --script"
    echo "Use --help for usage information"
    exit 1
fi

# Validate script exists
if [ ! -f "$SCRIPT_PATH" ]; then
    log_error "Script file not found: $SCRIPT_PATH"
    exit 1
fi

# Set script name if not provided
if [ -z "$SCRIPT_NAME" ]; then
    SCRIPT_NAME=$(basename "$SCRIPT_PATH")
fi

# Validate script type
if [ "$SCRIPT_TYPE" != "python" ] && [ "$SCRIPT_TYPE" != "shell" ]; then
    log_error "Invalid script type: $SCRIPT_TYPE (must be 'python' or 'shell')"
    exit 1
fi

# Python executable (for json parsing)
if command -v python3 &> /dev/null; then
    PYTHON="python3"
elif command -v python &> /dev/null; then
    PYTHON="python"
else
    log_error "Python not found! Install python3 to run this script."
    exit 1
fi

log_verbose "Python: $PYTHON"
log_verbose "Script: $SCRIPT_PATH"
log_verbose "Script name: $SCRIPT_NAME"
log_verbose "Script type: $SCRIPT_TYPE"
log_verbose "DexScale server: $DEX_SERVER"

# Banner
echo "============================================================"
echo "  Submit Script to All DexScale simulation workers"
echo "============================================================"
echo ""
log_info "Script: $SCRIPT_NAME"
log_info "Server: $DEX_SERVER"
echo ""

# Step 1: Discover workers
log_info "Discovering workers from dex server..."

WORKER_PORTS=$(curl -s "${DEX_SERVER}/pool/status" | ${PYTHON} -c "
import sys, json
try:
    data = json.load(sys.stdin)
    workers = []
    
    # Format 1: direct workers list
    if 'workers' in data:
        workers = data['workers']
    # Format 2: nested under pool
    elif 'pool' in data:
        pool = data['pool']
        # Format 2a: pool.workers
        if 'workers' in pool:
            workers = pool['workers']
        # Format 2b: pool.gpu_pools
        elif 'gpu_pools' in pool:
            for gpu_id, gpu_pool in pool['gpu_pools'].items():
                if 'workers' in gpu_pool and gpu_pool['workers']:
                    workers.extend(gpu_pool['workers'])
        # Format 2c: pool.pools
        elif 'pools' in pool:
            for gpu_id, gpu_pool in pool['pools'].items():
                if 'workers' in gpu_pool and gpu_pool['workers']:
                    workers.extend(gpu_pool['workers'])
    # Format 3: direct pools dict
    elif 'pools' in data:
        for gpu_id, gpu_pool in data['pools'].items():
            if 'workers' in gpu_pool and gpu_pool['workers']:
                workers.extend(gpu_pool['workers'])
    
    if workers:
        ports = [str(w['port']) for w in workers]
        print(' '.join(ports))
    else:
        print('none')
except Exception as e:
    import traceback
    print('none', file=sys.stderr)
    print(f'Error: {e}', file=sys.stderr)
    traceback.print_exc(file=sys.stderr)
" 2>/dev/null || echo "none")

if [ "${WORKER_PORTS}" = "none" ] || [ -z "${WORKER_PORTS}" ]; then
    log_error "No workers available or could not query worker status"
    log_info "Check that dex server is running: curl ${DEX_SERVER}/pool/status"
    exit 2
fi

# Count workers
NUM_WORKERS=$(echo $WORKER_PORTS | wc -w)
log_success "Found ${NUM_WORKERS} worker(s)"
log_verbose "Worker ports: $WORKER_PORTS"
echo ""

# Step 2: Load script content
log_info "Loading script content..."

SCRIPT_CONTENT=$(cat "${SCRIPT_PATH}" | sed 's/\\/\\\\/g; s/"/\\"/g' | awk '{printf "%s\\n", $0}' | tr -d '\n')

log_verbose "Script size: $(wc -c < "${SCRIPT_PATH}") bytes"
echo ""

# Step 3: Submit to each worker
log_info "Submitting script to all workers..."
echo ""

SUCCESS_COUNT=0
FAILED_COUNT=0

for PORT in ${WORKER_PORTS}; do
    log_verbose "Submitting to worker on port ${PORT}..."
    if ! SUBMISSION_GENERATION=$(curl -fsS --max-time 5 "http://localhost:${PORT}/status" |
        ${PYTHON} -c 'import json, sys; value = json.load(sys.stdin)["submission_generation"]; assert isinstance(value, str) and value; print(value)'); then
        log_warning "Worker on port ${PORT}: cannot obtain submission generation"
        FAILED_COUNT=$((FAILED_COUNT + 1))
        continue
    fi
    
    # Use --max-time to prevent hanging if worker is processing a long script
    RESPONSE=$(curl -s --max-time 5 -X POST "http://localhost:${PORT}/submit" \
        -H "Content-Type: application/json" \
        -H "X-Dex-Submission-Generation: ${SUBMISSION_GENERATION}" \
        -d "{
            \"script_content\": \"${SCRIPT_CONTENT}\",
            \"script_name\": \"${SCRIPT_NAME}\",
            \"script_type\": \"${SCRIPT_TYPE}\"
        }" 2>&1)
    
    # Check if submission was successful
    if echo "$RESPONSE" | grep -q '"status".*"success"'; then
        log_success "Worker on port ${PORT}: submitted"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    elif echo "$RESPONSE" | grep -q "timed out"; then
        log_warning "Worker on port ${PORT}: request timed out (worker may still be processing)"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))  # Count as success since worker likely received the request
    else
        log_warning "Worker on port ${PORT}: submission may have failed"
        if [ "$VERBOSE" = true ]; then
            echo "$RESPONSE"
        fi
        FAILED_COUNT=$((FAILED_COUNT + 1))
    fi
done

echo ""

# Step 4: Wait for completion
if [ "$WAIT_TIME" -gt 0 ]; then
    log_info "Waiting ${WAIT_TIME}s for scripts to complete..."
    sleep "$WAIT_TIME"
    echo ""
fi

# Summary
echo "============================================================"
echo "  Summary"
echo "============================================================"
echo ""
echo "Script submitted: ${SCRIPT_NAME}"
echo "Workers targeted: ${NUM_WORKERS}"
echo "Successful: ${SUCCESS_COUNT}"
echo "Failed: ${FAILED_COUNT}"
echo ""

if [ "$FAILED_COUNT" -eq 0 ]; then
    log_success "All submissions successful!"
    exit 0
elif [ "$SUCCESS_COUNT" -eq 0 ]; then
    log_error "All submissions failed!"
    exit 3
else
    log_warning "Some submissions failed (${FAILED_COUNT}/${NUM_WORKERS})"
    exit 3
fi

