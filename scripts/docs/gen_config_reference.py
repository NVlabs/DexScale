#!/usr/bin/env python3
"""Generate the experiment field reference from source without importing the runtime."""

from __future__ import annotations

import argparse
import ast
import inspect
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/dex_scale/cluster/config.py"
OUTPUT = ROOT / "docs/reference/configuration.md"
CLASSES = (
    "ExperimentConfig",
    "NodeConfig",
    "EvaluationConfig",
    "WandbConfig",
    "Dep",
    "DepDataset",
    "OsmoDataset",
    "NodeSelectionMatch",
)

HEADER = """# Experiment configuration reference

Generated from `src/dex_scale/cluster/config.py` by
`scripts/docs/gen_config_reference.py`. Do not edit the field tables by hand.
Types and defaults describe the Python configuration surface; construction and
algorithm binding apply additional validation.

Read [Configure an experiment](../guides/configuration.md) for ownership,
override precedence and worked examples. `NodeConfig.replay_buffer` is a mapping;
its [mechanism keys](../replay_buffer.md#configuration) are validated separately.
Algorithm-specific `task_args` belong to the resolved DexRL task configuration.

`learner="dex_rl"` and `rollout="dex_rl"` select the two implementations
independently. `agent` is no longer accepted by `ExperimentConfig`.

`required` means no Python default. `factory: ...` identifies a value computed
when the configuration is constructed. Mutable defaults in Pydantic models are
handled by Pydantic. Derived dataclass fields are omitted from these input tables.

"""


def cell(value: str) -> str:
    """Keep Python type unions and literal values inside one Markdown table cell."""
    return "`" + value.replace("|", "\\|").replace("\n", " ") + "`"


def field_default(value: ast.expr | None) -> str | None:
    """Return a displayed default, or None for a derived dataclass field."""
    if value is None:
        return "required"
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id in {"field", "Field"}:
        keywords = {item.arg: item.value for item in value.keywords}
        if "init" in keywords and ast.literal_eval(keywords["init"]) is False:
            return None
        if "default_factory" in keywords:
            return "factory: " + ast.unparse(keywords["default_factory"])
        if "default" in keywords:
            return ast.unparse(keywords["default"])
        raise ValueError(f"Document the default expression explicitly: {ast.unparse(value)}")
    return ast.unparse(value)


def description(body: list[ast.stmt], index: int) -> str:
    """Read a field's first documentation paragraph, preserving Markdown inline code."""
    following = body[index + 1 : index + 2]
    if not following or not isinstance(following[0], ast.Expr):
        return ""
    value = following[0].value
    if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
        return ""
    paragraph = inspect.cleandoc(value.value).split("\n\n", 1)[0].split("\n- ", 1)[0]
    paragraph = re.sub(r":[a-z]+:`([^`]+)`", r"`\1`", paragraph)
    return " ".join(paragraph.split()).replace("``", "`").replace("|", "\\|")


def render() -> str:
    """Render public configuration input fields in their declaration order."""
    tree = ast.parse(SOURCE.read_text())
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    parts = [HEADER]
    for name in CLASSES:
        cls = classes[name]
        parts.append(f"## {name}\n\n[Source](../../src/dex_scale/cluster/config.py#L{cls.lineno}).\n")
        parts.append("| Field | Type | Default | Description |\n| --- | --- | --- | --- |")
        declarations = {
            node.target.id: index
            for index, node in enumerate(cls.body)
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
        }
        for index, node in enumerate(cls.body):
            if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
                continue
            if index != declarations[node.target.id]:
                continue
            default = field_default(node.value)
            if default is None:
                continue
            parts.append(
                f"| {cell(node.target.id)} | {cell(ast.unparse(node.annotation))} | {cell(default)} "
                f"| {description(cls.body, index)} |"
            )
        parts.append("")
    parts.append("""## Derived values and validation

`NodeConfig.colocated_gpus` is the intersection of rollout and learner GPUs.
`capacity_slots`, timeout fields and `buffer_args` are derived from
`replay_buffer`; do not pass them as separate constructor arguments.
`NodeConfig.total_envs` counts environments on a node; `shard_devices` lists the
learner GPU owners.

`ExperimentConfig.resolved_runner` chooses a single-task or multi-task
orchestrator when `runner` is unset. `world_size` is a node count: it follows
`node_selection.count`, then the length of a `per_node` list, otherwise one.
It is not the number of DDP learner ranks. An explicit `launch --servers` list
determines the launched node count; a shorter list uses only the first
`per_node` layouts, while more servers than layouts raises. Review both lists
together instead of relying on equal-length validation.

`deps_root`'s factory reads `DEX_SCALE_DEPS_ROOT` and otherwise
uses `/dex_ws`. CLI overrides apply after loading the authored config.

The host validates slot geometry, worker presets and mechanism keys at setup.
Checks that depend on the algorithm's granularity, TensorSpecs or resolved replay
rules finish at binding before collection. See [replay composition](../replay_buffer.md)
and [compatibility](compatibility.md) for host limits.
""")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the generated reference is stale.")
    args = parser.parse_args()
    rendered = render()
    if args.check:
        if not OUTPUT.exists() or OUTPUT.read_text() != rendered:
            print("Configuration reference is stale; run python scripts/docs/gen_config_reference.py")
            return 1
    else:
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(rendered)
        print(f"Wrote {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
