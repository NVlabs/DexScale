#!/usr/bin/env bash
# Fast checks for the replay-buffer feature set, without the full suite.
#   scripts/test_replay_buffer.sh          CPU tier (slot host, plugins, config surface, fuzz, races)
#   scripts/test_replay_buffer.sh --gpu    GPU tier (GPU data plane, cross-backing plugin parity)
#   scripts/test_replay_buffer.sh --all    both tiers, then the visualizer's laws (node)
# Runs from the repo root with the workspace venv on PATH; nothing here spawns Isaac Sim.
# The visualizer's own laws are `node tools/dex_scale_data_viz/test.cjs` (~20 s), kept out of the tier.
# Three import-time deprecations are expected (torch.jit.script_method, two isaaclab
# configclass): they fire while pytest imports its plugin chain, before any pytest or
# interpreter warning filter is in place, so they cannot be filtered away.
set -euo pipefail
cd "$(dirname "$0")/.."
python -c "import torch" 2>/dev/null || { echo "activate the Python environment used to install dex-scale first" >&2; exit 2; }
case "${1:-}" in
    --gpu) marker="replay_buffer and gpu" ;;
    --all) python -m pytest tests -m "replay_buffer" -p no:cacheprovider -q --no-header -o addopts="" -ra
           exec node tools/dex_scale_data_viz/test.cjs ;;
    "")    marker="replay_buffer and not gpu" ;;
    *)     echo "usage: scripts/test_replay_buffer.sh [--gpu|--all]" >&2; exit 2 ;;
esac
exec python -m pytest tests -m "$marker" -p no:cacheprovider -q --no-header -o addopts="" -ra
