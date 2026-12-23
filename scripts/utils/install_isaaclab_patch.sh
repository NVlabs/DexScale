#!/usr/bin/env bash
# Install the bundled runtime patch into an existing Isaac Lab source tree.
set -euo pipefail

if [[ $# -ne 2 || ${1-} != --patch-only ]]; then
    echo "Usage: $0 --patch-only ISAACLAB_SOURCE_ROOT" >&2
    echo "Install Lab's locked dependencies using the README first; this helper only patches source." >&2
    exit 2
fi
shift

isaaclab_source=$1
if [[ ! -f "$isaaclab_source/pyproject.toml" || ! -f "$isaaclab_source/uv.lock" ]]; then
    echo "Isaac Lab source root must contain pyproject.toml and uv.lock: $isaaclab_source" >&2
    exit 1
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd -- "$script_dir/../.." && pwd)
runtime_patch="$repo_root/patches/isaaclab-stage-reuse.patch"

# RDMA containers run as root over the image user's editable checkout.
if git -C "$isaaclab_source" -c safe.directory="$isaaclab_source" apply --reverse --check "$runtime_patch" 2>/dev/null; then
    echo "Isaac Lab runtime patch is already applied."
else
    if ! git -C "$isaaclab_source" -c safe.directory="$isaaclab_source" apply --check "$runtime_patch"; then
        echo "Isaac Lab sources do not match the runtime patch; no files were changed; use an image whose Isaac Lab matches this dex-scale revision." >&2
        exit 1
    fi
    git -C "$isaaclab_source" -c safe.directory="$isaaclab_source" apply "$runtime_patch"
    echo "Applied Isaac Lab runtime patch."
fi

# The existing editable install serves these sources. Dependency resolution is
# completed separately as described in the README, preserving the frozen lock and venv identity.
