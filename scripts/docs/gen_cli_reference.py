#!/usr/bin/env python3
# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Generate the ``dex_scale`` command reference from its argparse tree.

The parser is the single source of truth for commands, flags, defaults and
help text; this script renders it into ``docs/cli_reference.md`` and into the
README section between the ``CLI_REFERENCE`` markers, so neither can drift
from the code. ``tests/test_cli.py`` fails when either is stale.

Usage:
    python scripts/docs/gen_cli_reference.py            # rewrite both files
    python scripts/docs/gen_cli_reference.py --check    # exit 1 if either is stale
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dex_scale.cli import build_parser

REPO = Path(__file__).resolve().parents[2]
OUTPUT = REPO / "docs" / "cli_reference.md"
README = REPO / "README.md"
README_START = "<!-- CLI_REFERENCE_START -->"
README_END = "<!-- CLI_REFERENCE_END -->"

HEADER = """# `dex_scale` command reference

Generated from the CLI's own argument parser by `scripts/docs/gen_cli_reference.py`;
do not edit by hand. `dex_scale <command> --help` shows the same text in the terminal.

Conventions: every multi-word flag and subcommand is spelled with underscores
(`--num_nodes`, `wait_ready`). `HOST:PORT` is a DexScaleServer address such as
`localhost:9000`. Commands that take `--servers` fall back to the servers found in
the local registry and `scripts/osmo/osmo_dex_servers.json` when it is omitted.

"""


def _subparsers(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            return dict(action.choices)
    return {}


def _clean(text: str | None) -> str:
    if not text or text is argparse.SUPPRESS:
        return ""
    return " ".join(text.split()).replace("|", "\\|")


def _default(action: argparse.Action) -> str:
    if action.default in (None, argparse.SUPPRESS, False, []) or action.required:
        return ""
    if action.default is True:
        return "on"
    return f"`{action.default}`"


def _argument_rows(parser: argparse.ArgumentParser) -> list[str]:
    rows = []
    for action in parser._actions:
        if isinstance(action, (argparse._HelpAction, argparse._VersionAction, argparse._SubParsersAction)):
            continue
        if action.option_strings:
            name = ", ".join(action.option_strings)
            if action.nargs != 0:
                name += f" {action.metavar or action.dest.upper()}"
        else:
            name = action.metavar or action.dest
            if action.nargs in ("?", "*"):
                name = f"[{name}]"
            elif action.nargs == "+":
                name = f"{name} ..."
        rows.append(f"| `{name}` | {_default(action)} | {_clean(action.help)} |")
    return rows


def _render(parser: argparse.ArgumentParser, path: tuple[str, ...], out: list[str]) -> None:
    children = _subparsers(parser)
    if path:
        depth = min(len(path), 2) + 1
        out.append(f"{'#' * depth} `dex_scale {' '.join(path)}`\n")
        summary = _clean(parser.description) or _clean(_help_of(parser))
        if summary:
            out.append(summary + "\n")
        if children:
            out.append("| Action | Purpose |\n|---|---|")
            for name, child in children.items():
                out.append(f"| `{name}` | {_clean(_help_of(child))} |")
            out.append("")
        rows = _argument_rows(parser)
        if rows:
            out.append("| Argument | Default | Meaning |\n|---|---|---|")
            out.extend(rows)
            out.append("")
    for name, child in children.items():
        _render(child, path + (name,), out)


_HELP: dict[int, str] = {}


def _help_of(parser: argparse.ArgumentParser) -> str:
    return _HELP.get(id(parser), "")


def _collect_help(parser: argparse.ArgumentParser) -> None:
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for choice in action._choices_actions:
                _HELP[id(action.choices[choice.dest])] = choice.help or ""
            for child in action.choices.values():
                _collect_help(child)


def render_body(heading_shift: int = 0) -> str:
    """The command table plus one section per command; ``heading_shift`` nests it deeper."""
    parser = build_parser()
    _collect_help(parser)
    out: list[str] = ["## Commands", "", "| Command | Purpose |", "|---|---|"]
    for name, child in _subparsers(parser).items():
        out.append(f"| [`{name}`](#dex_scale-{name}) | {_clean(_help_of(child))} |")
    out.append("")
    _render(parser, (), out)
    if heading_shift:
        out = [("#" * heading_shift + line) if line.startswith("#") else line for line in out]
    return "\n".join(out).rstrip("\n") + "\n"


def render() -> str:
    return HEADER + render_body()


def render_readme(readme: str) -> str:
    """``readme`` with the marked section replaced by the generated reference."""
    start = readme.index(README_START) + len(README_START)
    end = readme.index(README_END)
    body = (
        "\n_Generated by `scripts/docs/gen_cli_reference.py` from the CLI's argument parser; "
        "`dex_scale <command> --help` shows the same text. Flags and subcommands use underscores._\n\n"
        + render_body(heading_shift=1)
        + "\n"
    )
    return readme[:start] + body + readme[end:]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="Exit 1 if docs/cli_reference.md is stale.")
    args = ap.parse_args(argv)
    text = render()
    readme = README.read_text()
    new_readme = render_readme(readme)
    if args.check:
        stale = []
        if (OUTPUT.read_text() if OUTPUT.exists() else "") != text:
            stale.append(str(OUTPUT))
        if readme != new_readme:
            stale.append(str(README))
        if stale:
            print(f"stale: {', '.join(stale)}; run {Path(__file__).name} to regenerate.", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(text)
    README.write_text(new_readme)
    print(f"wrote {OUTPUT} and the README section")
    return 0


if __name__ == "__main__":
    sys.exit(main())
