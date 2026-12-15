"""Executable entry point for the DexScale server and simulation-worker pool."""

import sys


def main() -> None:
    from dex_scale.cli import main as cli_main

    cli_main(["serve", *sys.argv[1:]])


if __name__ == "__main__":
    main()
