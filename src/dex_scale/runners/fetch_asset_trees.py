"""Fetch asset trees into this host's cache: ``python -m dex_scale.runners.fetch_asset_trees ROOT...``.

``dex_scale launch`` runs this on every server through the DexScaleServer's ``/run``, which
appends ``--dex_server_port``. Hugging Face reuses files already in its cache.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dex_scale.utils.asset_trees import fetch_asset_tree


def _fetch(root: str) -> Path:
    from fabrics_sim.utils.robot_trees import parse_pin

    # Validate before including a root in diagnostics: malformed URLs can carry credentials.
    parse_pin(root)
    try:
        return fetch_asset_tree(root)
    except Exception as error:
        raise RuntimeError(f"failed to fetch asset tree {root}") from error


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fetch pinned asset tree roots into this host's cache.")
    parser.add_argument("roots", nargs="+", help="pinned roots (hf://datasets/<org>/<repo>@<40-hex>/<folder>)")
    parser.add_argument("--dex_server_port", type=int, help="added by the DexScaleServer; unused")
    roots = parser.parse_args(argv).roots
    # Independent trees download concurrently; Hugging Face owns the shared cache locks.
    with ThreadPoolExecutor(max_workers=len(roots)) as pool:
        for root, directory in zip(roots, pool.map(_fetch, roots), strict=True):
            print(f"[fetch_asset_trees] {root} -> {directory}", flush=True)


if __name__ == "__main__":
    main()
