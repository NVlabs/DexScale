#!/bin/bash
#####################################################################################
# DexScale Installation Script
#
# This script installs DexScale (which provides the ``dex_scale`` command) and
# sets up one convenience alias:
# - isim: Isaac Sim Python interpreter
#
# Usage:
#   ./install.sh [OPTIONS]
#
# Options:
#   --dev                      Install in development mode (editable)
#   --skip-aliases             Don't add aliases to shell RC files
#   --isaac_python <PATH>      Path to Isaac Sim Python (auto-detect if not specified)
#   --help                     Display this help message
#
# Examples:
#   ./install.sh                    # Normal install
#   ./install.sh --dev              # Development install
#   ./install.sh --isaac_python /path/to/isaac/python.sh  # Custom Isaac Sim path
#
#####################################################################################

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default options
DEV_MODE=true
SKIP_ALIASES=false
ISAAC_PYTHON_OVERRIDE=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dev)
            DEV_MODE=true
            shift
            ;;
        --skip-aliases)
            SKIP_ALIASES=true
            shift
            ;;
        --isaac_python)
            ISAAC_PYTHON_OVERRIDE="$2"
            shift 2
            ;;
        --help)
            head -n 20 "$0" | grep "^#" | cut -c 3-
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            head -n 20 "$0" | grep "^#" | cut -c 3-
            exit 1
            ;;
    esac
done

echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}DexScale Installation${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""

# Get script directory (where install.sh is located)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Step 1: Make utility scripts executable
echo -e "${GREEN}[1/4] Setting up utility scripts...${NC}"
chmod +x scripts/utils/*.sh
echo "  ✓ Made scripts/utils/*.sh executable"
echo ""

# Step 2: Install package
echo -e "${GREEN}[2/4] Installing DexScale package...${NC}"
if [ "$DEV_MODE" = true ]; then
    echo "  Installing in development mode (editable)..."
    pip install -e .
else
    echo "  Installing package..."
    pip install .
fi
echo "  ✓ Package installed"
echo ""

# Step 3: Detect Isaac Sim installation
echo -e "${GREEN}[3/4] Detecting Isaac Sim installation...${NC}"
ISAAC_PYTHON=""

# Use override if provided
if [ -n "$ISAAC_PYTHON_OVERRIDE" ]; then
    if [ -f "$ISAAC_PYTHON_OVERRIDE" ]; then
        ISAAC_PYTHON="$ISAAC_PYTHON_OVERRIDE"
        echo "  ✓ Using specified Isaac Sim at: $ISAAC_PYTHON"
    else
        echo -e "  ${RED}✗ Specified Isaac Sim not found: $ISAAC_PYTHON_OVERRIDE${NC}"
        echo "  The isim alias will not be created"
    fi
# Auto-detect standard locations
elif [ -f "/workspace/isaaclab/_isaac_sim/kit/python/bin/python3" ]; then
    ISAAC_PYTHON="/workspace/isaaclab/_isaac_sim/kit/python/bin/python3"
    echo "  ✓ Found Isaac Sim at: $ISAAC_PYTHON"
elif [ -f "/isaac-sim/python.sh" ]; then
    ISAAC_PYTHON="/isaac-sim/python.sh"
    echo "  ✓ Found Isaac Sim at: $ISAAC_PYTHON"
else
    echo -e "  ${YELLOW}⚠ Isaac Sim not found at standard paths${NC}"
    echo "  The isim alias will not be created automatically"
    echo ""
    echo "  To add the isim alias manually, run one of:"
    echo "    ./install.sh --isaac_python /path/to/isaac-sim/python.sh"
    echo "    echo 'alias isim=\"/path/to/isaac-sim/python.sh\"' >> ~/.bashrc"
    ISAAC_PYTHON=""
fi
echo ""

# Step 4: Setup aliases
if [ "$SKIP_ALIASES" = false ]; then
    echo -e "${GREEN}[4/4] Setting up shell aliases...${NC}"
    
    # Determine which shell RC file to use
    SHELL_RC=""
    if [ -n "${BASH_VERSION:-}" ]; then
        SHELL_RC="$HOME/.bashrc"
    elif [ -n "${ZSH_VERSION:-}" ]; then
        SHELL_RC="$HOME/.zshrc"
    else
        # Try to detect from $SHELL
        case "$SHELL" in
            */bash)
                SHELL_RC="$HOME/.bashrc"
                ;;
            */zsh)
                SHELL_RC="$HOME/.zshrc"
                ;;
            *)
                echo -e "  ${YELLOW}⚠ Unknown shell: $SHELL${NC}"
                echo "  Please add aliases manually"
                SHELL_RC=""
                ;;
        esac
    fi
    
    if [ -n "$SHELL_RC" ]; then
        # Backup RC file
        if [ -f "$SHELL_RC" ]; then
            cp "$SHELL_RC" "${SHELL_RC}.backup"
            echo "  ✓ Backed up $SHELL_RC to ${SHELL_RC}.backup"
        fi
        
        # Add marker comments for easy removal
        MARKER_START="# >>> DexScale aliases >>>"
        MARKER_END="# <<< DexScale aliases <<<"
        
        # Remove old aliases if they exist
        if grep -q "$MARKER_START" "$SHELL_RC" 2>/dev/null; then
            echo "  Removing old DexScale aliases..."
            sed -i "/$MARKER_START/,/$MARKER_END/d" "$SHELL_RC"
        fi
        
        # Add new aliases
        if [ -n "$ISAAC_PYTHON" ]; then
            {
                echo ""
                echo "$MARKER_START"
                echo "# Isaac Sim Python interpreter"
                echo "alias isim='$ISAAC_PYTHON'"
                echo "$MARKER_END"
                echo ""
            } >> "$SHELL_RC"
        fi
        
        if [ -n "$ISAAC_PYTHON" ]; then
            echo "  ✓ Added the isim alias to $SHELL_RC"
            echo ""
            echo -e "${YELLOW}To use it in your current shell, run:${NC}"
            echo "  source $SHELL_RC"
            echo ""
            echo -e "${YELLOW}Or open a new terminal${NC}"
        else
            echo "  (no aliases to add — Isaac Sim not detected)"
        fi
    else
        echo -e "  ${YELLOW}⚠ Could not detect shell RC file${NC}"
        echo ""
        if [ -n "$ISAAC_PYTHON" ]; then
            echo "  Add this alias manually to your shell RC file:"
            echo ""
            echo "    # Isaac Sim Python interpreter"
            echo "    alias isim='$ISAAC_PYTHON'"
            echo ""
        fi
    fi
else
    echo -e "${GREEN}[4/4] Skipping alias setup (--skip-aliases)${NC}"
    echo ""
fi

# Summary
echo -e "${BLUE}============================================================${NC}"
echo -e "${GREEN}✓ Installation Complete!${NC}"
echo -e "${BLUE}============================================================${NC}"
echo ""
echo "Quick start:"
echo "  1. Source your shell RC file or open a new terminal"
if [ -n "$SHELL_RC" ]; then
    echo "     $ source $SHELL_RC"
fi
echo ""
if [ -n "$ISAAC_PYTHON" ]; then
    echo "  2. Start a DexScaleServer with workers (Isaac Sim interpreter):"
    echo "     $ isim -m dex_scale serve --gpus 0:1"
else
    echo -e "  ${YELLOW}Note: the 'isim' alias was not created (Isaac Sim not detected)${NC}"
    echo "  Add it manually or rerun with --isaac_python /path/to/isaac-sim/python.sh, then:"
    echo "     $ isim -m dex_scale serve --gpus 0:1"
fi
echo ""
echo "  3. Check the server and launch training:"
echo "     $ dex_scale status"
echo "     $ dex_scale launch experiments/configs/ant.py --servers localhost:9000 --set wandb.entity=YOUR_ENTITY"
echo "     $ dex_scale --help    # every command"
echo ""
echo "For more information, see:"
echo "  • README.md"
echo "  • docs/tutorials/README.md"
echo "  • docs/tutorials/http_api_basics.md"
echo ""

exit 0

