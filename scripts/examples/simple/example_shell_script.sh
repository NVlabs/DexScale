#!/bin/bash
# Example shell script that can be run via DexScaleServer

echo "==================================="
echo "Shell Script Execution Example"
echo "==================================="
echo ""

# Parse arguments
VERBOSE=false
NAME="World"

while [[ $# -gt 0 ]]; do
    case $1 in
        --verbose)
            VERBOSE=true
            shift
            ;;
        --name)
            NAME="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Main logic
echo "Hello, $NAME!"
echo ""

if [ "$VERBOSE" = true ]; then
    echo "[Verbose Mode]"
    echo "  - Script: $0"
    echo "  - PID: $$"
    echo "  - User: $USER"
    echo "  - PWD: $PWD"
    echo "  - Date: $(date)"
    echo ""
fi

# Do some work
echo "Running tasks..."
for i in {1..5}; do
    echo "  Task $i/5 complete"
    sleep 0.5
done

echo ""
echo "✓ Shell script completed successfully!"
echo "==================================="

