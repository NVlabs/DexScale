# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""``dex_scale cleanup`` — remove deps from cluster nodes."""

from __future__ import annotations

from dex_scale.cluster.client import DexScaleClient, DexScaleClientError
from dex_scale.cluster.config import ExperimentConfig
from dex_scale.cluster.output import print_status


def run_cleanup(config: ExperimentConfig, servers: list[str]):
    print()
    print(f"=== Cleaning up {config.name} ===")
    print()

    for i, server in enumerate(servers):
        client = DexScaleClient(server, timeout=30)
        print(f"[Node {i}] {server}")

        # Remove paths in reverse order (last added first)
        for dep in reversed(config.deps):
            path = config.resolve_dep_path(dep)

            try:
                client.workers_remove_path(path, reload_modules=True)
                print_status(f"  \033[32m✓ Removed {path} from workers\033[0m")
            except DexScaleClientError as e:
                print_status(f"  \033[33m! workers_remove_path {path}: {e}\033[0m")

            try:
                client.remove_path(path, reload_modules=True)
                print_status(f"  \033[32m✓ Removed {path} from server\033[0m")
            except DexScaleClientError as e:
                print_status(f"  \033[33m! remove_path {path}: {e}\033[0m")

        print()

    print("=== Cleanup complete ===")
    print()
