#!/bin/bash
#####################################################################################
# Helper script to submit shell scripts to dex server/worker
#
# Usage: ./submit_shell_script.sh <script_path> [port] [--show-output]
#####################################################################################

set -e

# Parse arguments
SCRIPT_PATH="$1"
PORT="${2:-8000}"
SHOW_OUTPUT="${3:-true}"

if [ -z "$SCRIPT_PATH" ]; then
    echo "Usage: $0 <script_path> [port] [--show-output]"
    echo "Example: $0 /path/to/setup.sh 8000"
    exit 1
fi

if [ ! -f "$SCRIPT_PATH" ]; then
    echo "Error: Script file not found: $SCRIPT_PATH"
    exit 1
fi

# Detect the Python executable for the submission client.
if [ -f "/workspace/isaaclab/_isaac_sim/python.sh" ]; then
    PYTHON="/workspace/isaaclab/_isaac_sim/python.sh"
elif [ -f "/isaac-sim/python.sh" ]; then
    PYTHON="/isaac-sim/python.sh"
elif command -v python3 &> /dev/null; then
    PYTHON="python3"
elif command -v python &> /dev/null; then
    PYTHON="python"
else
    echo "Error: No Python executable found"
    exit 1
fi

# Get script name
SCRIPT_NAME=$(basename "$SCRIPT_PATH")

# Read and escape the script content for JSON
# This properly handles all special characters
SCRIPT_CONTENT=$($PYTHON -c "
import json
import sys

with open('$SCRIPT_PATH', 'r') as f:
    content = f.read()
    
print(json.dumps(content))
")

# Create JSON payload
JSON_PAYLOAD=$(cat <<EOF
{
  "content": $SCRIPT_CONTENT,
  "name": "$SCRIPT_NAME",
  "type": "shell",
  "show_output": $SHOW_OUTPUT
}
EOF
)

# Submit to server
echo "Submitting $SCRIPT_NAME to http://localhost:$PORT/submit..."
echo ""

curl -X POST "http://localhost:$PORT/submit" \
  -H "Content-Type: application/json" \
  -d "$JSON_PAYLOAD" 

echo ""
echo "Done!"
