#!/usr/bin/env python3
"""Validate documented CLI commands and configuration without launching processes."""

from __future__ import annotations

import contextlib
import io
import re
import shlex
from pathlib import Path

from dex_scale.cli import build_parser
from dex_scale.cluster.config import NodeConfig
from dex_scale.cluster.helpers import apply_overrides, load_config

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = "experiments/configs/ant_quickstart.py"
PAGES = (
    "elastic_learners.md",
    "PATH_MANAGEMENT.md",
    "PROFILING_GUIDE.md",
    "learner_lifecycle_design.md",
    "replay_windows.md",
    "getting-started/first-run.md",
    "reference/cheat-sheet.md",
    "guides/configuration.md",
    "guides/learner-lifecycle.md",
    "guides/physics-cameras.md",
    "guides/agent-workflows.md",
    "tutorial_add_algorithm.md",
    *(str(path.relative_to(ROOT / "docs")) for path in sorted((ROOT / "docs/tutorials").glob("*.md"))),
)


def main() -> None:
    """Check actual CLI parsing and the geometry of the documented PPO launch."""
    config = load_config(str(ROOT / EXAMPLE))
    layout = config.per_node
    assert isinstance(layout, NodeConfig), "The onboarding example needs one directly overridable layout"
    batch_rows = layout.learner_batch_slots * config.task_args["rollout_horizon"]
    minibatch = config.task_args["algo_cfg.minibatch_size"]
    assert batch_rows % minibatch == 0, "First-run minibatches must tile the training batch"
    assert config.wandb is None, "The first run must not require W&B credentials"
    assert len(layout.colocated_gpus) == 1, "The first run must fit its documented single-GPU topology"
    assert config.learner == config.rollout == "dex_rl", "The first run uses both DexRL implementations"

    parser = build_parser()
    count = 0
    pages = [ROOT / "README.md", *(ROOT / "docs" / page for page in PAGES)]
    for path in pages:
        page = str(path.relative_to(ROOT))
        markdown = path.read_text()
        blocks = re.findall(r"```bash\n(.*?)\n```", markdown, flags=re.S)
        if page == "docs/reference/cheat-sheet.md":
            blocks.extend(re.findall(r"(?<!`)`(dex_scale [^`\n]+)`(?!`)", markdown))
        for block in blocks:
            for line in block.replace("\\\n", " ").splitlines():
                argv = shlex.split(line, comments=True)
                if argv[:3] == ["python", "-m", "dex_scale"]:
                    argv = ["dex_scale", *argv[3:]]
                if not argv or argv[0] != "dex_scale":
                    continue
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        args = parser.parse_args(argv[1:])
                except SystemExit as exc:
                    if exc.code == 0:
                        count += 1
                        continue
                    raise ValueError(f"Invalid CLI example in {page}: {line.strip()}") from exc
                count += 1
                if args.command == "launch" and args.config == EXAMPLE and args.set:
                    updated = apply_overrides(config, args.set)
                    assert "algo_cfg" not in updated.task_args, "Dotted dex-rl keys must stay flat"
    print(f"Validated the first-run configuration and {count} documented CLI commands (no processes launched)")


if __name__ == "__main__":
    main()
