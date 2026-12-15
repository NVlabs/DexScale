#!/bin/bash
# Prepare the application workspace on the simulator runtime, then start DexScaleServer.
set -euo pipefail

if [[ "${NCCL_NET-}" != 'NCCL RDMA Plugin v8' ]]; then
    echo 'OSMO requires NCCL_NET=NCCL RDMA Plugin v8; Socket fallback is prohibited.' >&2
    exit 1
fi
if [[ "${DEX_SCALE_DEV_NCCL:-0}" == 1 || "${NCCL_IB_DISABLE:-0}" != 0 ]]; then
    echo 'OSMO requires InfiniBand; DEX_SCALE_DEV_NCCL and NCCL_IB_DISABLE must not disable it.' >&2
    exit 1
fi
hca_prefix="${NCCL_IB_HCA:?Set NCCL_IB_HCA to the workflow HCA prefix}"

# Listing sysfs devices does not prove that this container can open their verbs
# contexts. Query matching devices and require an active InfiniBand link.
if ! hca_devices="$(ibv_devinfo -l)"; then
    echo 'InfiniBand device discovery failed; an RDMA-enabled OSMO worker is required.' >&2
    exit 1
fi
ib_ready=0
while read -r hca; do
    [[ "$hca" == "$hca_prefix"* ]] || continue
    if ! hca_info="$(ibv_devinfo -d "$hca")"; then
        continue
    fi
    port=''
    state=''
    while read -r field value rest; do
        case "$field" in
            port:) port="$value"; state='' ;;
            state:) state="$value" ;;
            link_layer:)
                if [[ "$state" == PORT_ACTIVE && "$value" == InfiniBand ]]; then
                    echo "InfiniBand ready: $hca:$port; NCCL_NET=$NCCL_NET"
                    ib_ready=1
                    break 2
                fi
                ;;
        esac
    done <<< "$hca_info"
done <<< "$hca_devices"
if [[ "$ib_ready" == 0 ]]; then
    echo "No accessible ACTIVE InfiniBand port matches NCCL_IB_HCA=$NCCL_IB_HCA; refusing to start DexScaleServer." >&2
    exit 1
fi

WANDB_API_KEY="$(cat /tmp/wandb/api-key)"
export WANDB_API_KEY
export DEX_SCALE_DEPS_ROOT=/dex_ws
export PYTHONUNBUFFERED=1
# Optional: `dex_scale osmo serve --hf_token` mounts the hf-token credential, which a cold fetch of
# an experiment's hf:// asset trees reads (dex_scale.runners.fetch_asset_trees, binding).
if [[ -f /tmp/hf-token/token ]]; then
    export HF_TOKEN_PATH=/tmp/hf-token/token
fi

# Simulator-only bases need LFS for the task assets and application checkouts.
if ! command -v git-lfs >/dev/null 2>&1; then
    apt-get update
    apt-get install -y --no-install-recommends git-lfs
fi
git lfs install
# Clone with pointer files only, then fetch every LFS object in one parallel pass:
# the smudge filter downloads serially during checkout, which dominated pod boot.
export GIT_LFS_SKIP_SMUDGE=1
git config --global lfs.concurrenttransfers 64
mkdir -p "$DEX_SCALE_DEPS_ROOT"

checkout_repo() {
    local repository=$1
    local checkout="$DEX_SCALE_DEPS_ROOT/$2"
    git config --global --add safe.directory "$checkout"
    if [[ ! -d "$checkout/.git" ]]; then
        git clone "$repository" "$checkout"
    else
        git -C "$checkout" fetch origin
    fi
    if [[ $# == 3 ]]; then
        git -C "$checkout" checkout "$3"
        # Existing local branches do not advance when their remote is fetched.
        # Leave explicit commit/tag pins alone and refuse divergent branch updates.
        if git -C "$checkout" show-ref --verify --quiet "refs/remotes/origin/$3"; then
            git -C "$checkout" merge --ff-only "refs/remotes/origin/$3"
        fi
    fi
    git -C "$checkout" lfs pull
}

checkout_repo https://github.com/NVlabs/Fabrics.git fabrics-sim \
    "${DEX_FABRICS_BRANCH:?Set DEX_FABRICS_BRANCH in the workflow}"

# Make unified tasks importable when launch skips dependency setup. The tree ships its own
# dex_tensors (src/dex_tensors), so no separate engine checkout is set up.
checkout_repo https://github.com/NVlabs/Dex.git dex \
    "${DEX_BRANCH:?Set DEX_BRANCH in the workflow}"
dextrah_import_root="$DEX_SCALE_DEPS_ROOT/dex/src"
if [[ ! -f "$dextrah_import_root/dextrah/__init__.py" ]]; then
    echo "dex at $DEX_BRANCH has no $dextrah_import_root/dextrah/__init__.py;" \
        "rebase the branch onto release/1.0.0, where the package is under src/" >&2
    exit 1
fi

checkout_repo https://github.com/NVlabs/DexRL.git dex-rl \
    "${DEX_RL_BRANCH:?Set DEX_RL_BRANCH in the workflow}"

checkout_repo https://github.com/NVlabs/DexScale.git dex_scale \
    "${DEX_SCALE_BRANCH:?Set DEX_SCALE_BRANCH in the workflow}"
# The public image declares its venv without placing its executables on PATH.
source "${VIRTUAL_ENV:?Set VIRTUAL_ENV in the image}/bin/activate"
# Resolve application dependencies together before patching the stock simulator.
uv pip install -e "$DEX_SCALE_DEPS_ROOT/fabrics-sim" \
    -e "$DEX_SCALE_DEPS_ROOT/dex-rl" -e "$DEX_SCALE_DEPS_ROOT/dex" \
    -e "$DEX_SCALE_DEPS_ROOT/dex_scale" "setuptools>=64,<80" "wandb>=0.29,<0.30"
(cd "$DEX_SCALE_DEPS_ROOT/fabrics-sim" && bash urdfpy_patch.sh)
isaaclab_source="${ISAACLAB_ROOT:-${ISAACLAB_PATH:?Set ISAACLAB_ROOT or ISAACLAB_PATH in the image}}"
bash "$DEX_SCALE_DEPS_ROOT/dex/scripts/apply_isaac_patches.sh"
bash "$DEX_SCALE_DEPS_ROOT/dex_scale/scripts/utils/install_isaaclab_patch.sh" --patch-only "$isaaclab_source"

export PYTHONPATH="$dextrah_import_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$DEX_SCALE_DEPS_ROOT/dex_scale"

read -r -a worker_gpus <<< "${DEX_GPU_CONFIG:?Set DEX_GPU_CONFIG to GPU:COUNT entries}"
worker_args=(--gpus "${worker_gpus[@]}" --http_port 9000 --cpu_threads_per_worker 8)
case "${DEX_ENABLE_CAMERAS:?Set DEX_ENABLE_CAMERAS to 0 or 1}" in
    0) ;;
    1) worker_args+=(--enable_cameras) ;;
    *) echo 'DEX_ENABLE_CAMERAS must be 0 or 1' >&2; exit 1 ;;
esac
exec dex_scale serve "${worker_args[@]}"
