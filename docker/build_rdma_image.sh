#!/bin/bash
#####################################################################################
# Build the RDMA userspace layer
#
# Adds InfiniBand userspace libraries to the public Isaac Lab image.
# See docker/README.md for the image reference and requirements.
#
# Usage:
#   ./docker/build_rdma_image.sh --base <image:tag> --tag <image:tag> [OPTIONS]
#
# Options:
#   --tag <image:tag>   Tag to build (required)
#   --base <image:tag>  Supplied Isaac Lab/Isaac Sim base image (required)
#   --push              Push after a successful build
#   --help              Display this help message
#
# Examples:
#   ./docker/build_rdma_image.sh --base <il-sim-image> --tag <rdma-image>
#   ./docker/build_rdma_image.sh --base <il-sim-image> --tag <rdma-image> --push
#####################################################################################
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOCKERFILE="${REPO_ROOT}/docker/Dockerfile.rdma"

TAG=""
BASE=""
PUSH=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)   TAG="${2:?--tag requires an image}"; shift 2 ;;
        --base)  BASE="${2:?--base requires an image}"; shift 2 ;;
        --push)  PUSH=true; shift 1 ;;
        --help)  awk 'NR == 1 {next} !/^#/ {exit} {sub(/^# ?/, ""); print}' "${BASH_SOURCE[0]}"; exit 0 ;;
        *) echo "Unknown option: $1 (try --help)" >&2; exit 1 ;;
    esac
done

if [ -z "$BASE" ] || [ -z "$TAG" ]; then
    echo "Error: --base and --tag are required. Example:" >&2
    echo "  $0 --base <il-sim-image> --tag <rdma-image>" >&2
    exit 1
fi

BUILD_ARGS=(--build-arg "BASE_IMAGE=${BASE}")

echo "Building ${TAG}"
echo "  base: ${BASE}"
docker build -f "$DOCKERFILE" "${BUILD_ARGS[@]}" -t "$TAG" "$REPO_ROOT"

# Verify what the image is for rather than trusting the build: a missing library
# here does not fail the build, it makes NCCL fall back to its internal plugin
# at runtime without an error.
echo "Verifying the RDMA stack..."
docker run --rm --entrypoint /bin/bash "$TAG" -c '
set -e
export LD_LIBRARY_PATH=/opt/hpcx/nccl_rdma_sharp_plugin/lib:${LD_LIBRARY_PATH:-}
plugin=/opt/hpcx/nccl_rdma_sharp_plugin/lib/libnccl-net.so
[ -f "$plugin" ] || { echo "  FAIL: RDMA plugin missing: $plugin"; exit 1; }
if ! dependencies=$(ldd "$plugin" 2>&1); then
    echo "  FAIL: could not inspect RDMA plugin dependencies: $dependencies"
    exit 1
fi
if grep -q "not found" <<< "$dependencies"; then
    echo "  FAIL: unresolved plugin dependencies: $dependencies"
    exit 1
fi
command -v ibv_devinfo >/dev/null || { echo "  FAIL: ibv_devinfo missing"; exit 1; }
[ -e /etc/libibverbs.d/mlx5.driver ] || { echo "  FAIL: mlx5 provider missing"; exit 1; }
[ "$(id -u)" -eq 0 ] || { echo "  FAIL: image does not run as root"; exit 1; }
ldconfig -p | grep -q libnccl-net && { echo "  FAIL: plugin is on the global path; it must stay opt-in"; exit 1; }
echo "  OK: plugin deps resolved and opt-in, mlx5 provider present, runs as root"
'

if [ "$PUSH" = true ]; then
    echo "Pushing ${TAG}"
    docker push "$TAG"
fi
