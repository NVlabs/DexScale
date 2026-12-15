"""Commit-pinned asset trees an experiment reads (``ExperimentConfig.asset_trees``).

Every server fetches its trees before launch; joining processes fetch them before construction.
References resolve against the run's explicit mapping only in its assembly copy. Hugging Face
owns the download cache; the complete root string is the portable content identity.
"""

from __future__ import annotations

import copy
import dataclasses
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dex_rl.config import TrainingRunConfig

_HF_FETCH_NEEDS = (
    "An hf:// fetch needs a Hugging Face token (HF_TOKEN, HF_TOKEN_PATH or `hf auth login`; `dex_scale osmo serve "
    "--hf_token` mounts the hf-token credential) with read access to "
    "the dataset holding the uncached tree"
)
#: The fabrics-sim reader functions this module calls; replay refuses a pinned fabrics-sim that lacks one.
FABRICS_TREE_MODULE = "fabrics_sim.utils.robot_trees"
FABRICS_TREE_API = ("parse_pin", "robot_tree_pins", "tree_dir")
# A fetch cause's message can name a URL with credentials (a proxy's userinfo) or a signed query.
_URL_USERINFO = re.compile(r"([a-z][a-z0-9+.-]*://)[^\s/@]+@", re.IGNORECASE)
_URL_QUERY = re.compile(r"(://[^\s?#'\"]*)\?[^\s'\")]+")
_TREE_SCHEME = "asset-tree:"  # dextrah treats any value in this scheme as a reference, malformed or not
_TREE_REFERENCE = "asset-tree://"


def asset_tree_fetch_context(root: str) -> str:
    """Explain the supported root scheme and requirements for a cold fetch."""
    if root.startswith("hf://"):
        return _HF_FETCH_NEEDS
    return "Asset trees support only commit-pinned hf:// roots; migrate this root to Hugging Face"


def fetch_asset_tree(root: str, *, tree: str | None = None, pinned_by: str | None = None) -> Path:
    """Return the pinned folder in Hugging Face's cache, fetching missing files."""
    from fabrics_sim.utils.robot_trees import parse_pin, tree_dir
    from httpx import TransportError
    from huggingface_hub.errors import HfHubHTTPError

    # Validate before diagnostics repeat a root: malformed values may contain credentials.
    parse_pin(root)
    try:
        return tree_dir(root)
    except (HfHubHTTPError, TransportError, OSError, ValueError) as error:
        label = f"asset tree {tree!r} ({root})" if tree is not None else f"asset tree {root}"
        source = f" for {pinned_by}" if pinned_by is not None else ""
        raise RuntimeError(
            f"{label}{source} could not be fetched. {asset_tree_fetch_context(root)} {_fetch_failure(error)}"
        ) from error


def _fetch_failure(error: Exception) -> str:
    """The cause as run records may keep it, without URL credentials.

    A Hub HTTP error's message can carry the signed download URL of a private file, so it is
    reported by status and request id only. Other messages keep their text with URL userinfo and
    query strings removed. The chained exception keeps the full message for logs.
    """
    from huggingface_hub.errors import HfHubHTTPError

    if isinstance(error, HfHubHTTPError):
        return f"{type(error).__name__}: HTTP {error.response.status_code} (request id {error.request_id})"
    message = _URL_QUERY.sub(r"\1?<redacted>", _URL_USERINFO.sub(r"\1<redacted>@", str(error)))
    return f"{type(error).__name__}: {message}"


def prepare_asset_trees(trees: Mapping[str, str], *, pinned_by: str) -> dict[str, str]:
    """Validate identities before fetching and return the run's portable pin mapping.

    No process state changes here, including when validation or a download fails.
    """
    if not trees:
        return {}
    check_asset_trees(trees, pinned_by=pinned_by)
    for tree, root in trees.items():
        fetch_asset_tree(root, tree=tree, pinned_by=pinned_by)
    return dict(trees)


def check_asset_trees(trees: Mapping[str, str], *, pinned_by: str) -> None:
    """Validate tree names and pinned roots without fetching anything.

    A fabrics tree must match the installed library's table, since its readers use that table.
    Nonempty mappings require Dex's checkpoint schema, even for a generic environment.
    """
    from fabrics_sim.utils.robot_trees import parse_pin, robot_tree_pins

    from dex_scale.integrations.dex.asset_inputs import validate_asset_trees

    validate_asset_trees(trees, source=pinned_by)
    declared_pins = robot_tree_pins()
    for tree, root in trees.items():
        parse_pin(root)
        pin = declared_pins.get(tree)
        if pin is not None and pin != root:
            raise ValueError(
                f"{pinned_by}: asset tree {tree!r} requests {root}, but fabrics-sim pins {pin}; "
                "resume on a checkout of its training commit"
            )


def merge_asset_trees(run: Mapping[str, str], added: Mapping[str, str], *, source: str) -> dict[str, str]:
    """``run`` extended by ``added``: a new name joins, a shared name must keep its root.

    Raises:
        ValueError: ``added`` pins a tree of ``run`` to another root, naming the tree and both roots.
    """
    for tree, root in added.items():
        if tree in run and run[tree] != root:
            raise ValueError(
                f"{source}: asset tree {tree!r} is pinned to {root}, but this run reads it at {run[tree]}; "
                "one run reads each tree at one version"
            )
    return {**run, **added}


def asset_tree_paths(trees: Mapping[str, str]) -> dict[str, str]:
    """Local paths used in the simulator construction fingerprint, never in checkpoint pins.

    The shared ``tree_dir`` reader memoizes each full pin, so prepared roots reuse their paths.
    """
    return {tree: str(fetch_asset_tree(root, tree=tree)) for tree, root in trees.items()}


def checkpoint_asset_trees(checkpoint: str) -> dict[str, str]:
    """Fetch the trees a checkpoint was saved with: its recorded pins, else its launch record's.

    The pins are what the saving learner bound, so they win when a run's assets were swapped
    after launch; a differing launch record is reported. Read metadata on the meta device so
    this does not allocate its policy or optimizer tensors.
    """
    extra = checkpoint_extra_state(checkpoint)
    launched = run_asset_trees(checkpoint)
    if "asset_pins" not in extra:
        return prepare_asset_trees(launched, pinned_by=checkpoint)
    from dex_scale.integrations.dex.asset_inputs import checkpoint_pins

    pins = checkpoint_pins(extra, source=checkpoint)
    if launched and launched != pins:
        print(f"[asset trees] {checkpoint}: using its recorded asset_pins, which differ from its launch record's")
    return prepare_asset_trees(pins, pinned_by=checkpoint)


def checkpoint_extra_state(checkpoint: str) -> dict[str, Any]:
    """A checkpoint's ``extra_state``, read on the meta device (no policy or optimizer tensors)."""
    import torch

    # Only Torch's zip serialization supports mmap; generic legacy checkpoints still have metadata.
    state = torch.load(checkpoint, map_location="meta", mmap=zipfile.is_zipfile(checkpoint), weights_only=False)
    return dict(state.get("extra_state") or {}) if isinstance(state, Mapping) else {}


def lineage_entry(ref: str, file: str, sha256: str, extra_state: Mapping[str, Any]) -> dict[str, Any]:
    """One ``asset_lineage`` entry: an input checkpoint's identity and the asset record it carried.

    The form dextrah's checkpoint readers take. An input that recorded no pins or lineage
    contributes empty ones; the entry is a record, nothing here refuses on it.
    """
    return {
        "checkpoint": {"ref": ref, "file": file, "sha256": sha256},
        "asset_pins": dict(extra_state.get("asset_pins") or {}),
        "asset_lineage": dict(extra_state.get("asset_lineage") or {}),
    }


def record_input_checkpoints(exp: TrainingRunConfig, dist_ctx: Any) -> tuple[TrainingRunConfig, dict[str, Any]]:
    """Resolve the run's input checkpoints once and record what they were, for the checkpoint ledger.

    Returns ``exp`` for assembly, naming each resolved local file, and the ``asset_lineage`` of
    the consumed inputs (a teacher only when the algorithm consumes one). Recording is best
    effort: an input that cannot be resolved or read is left out with a warning, keeps its
    original reference for assembly and never stops the run here. The hash describes the file
    when it was read; a local file replaced later is not tracked.
    """
    import hashlib

    from dex_rl.algos.registry import algorithm_requires_teacher
    from dex_rl.utils.checkpoint import resolve_checkpoint

    fields = {"init_policy": "init_policy_ckpt"}
    if algorithm_requires_teacher(exp.algorithm):
        fields["teacher"] = "teacher_ckpt"
    resolved: dict[str, str] = {}
    lineage: dict[str, Any] = {}
    for role, field in fields.items():
        ref = getattr(exp, field, None)
        if not ref:
            continue
        try:
            # A failed lookup leaves the reference to assembly: a DAgger learner reads its teacher
            # only when weight surgery runs, so a restart must not depend on reaching it here.
            path = resolve_checkpoint(ref, dist_ctx=dist_ctx)
            resolved[field] = path
            with open(path, "rb") as stream:
                sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
            lineage[role] = lineage_entry(ref, Path(path).name, sha256, checkpoint_extra_state(path))
        except Exception as error:  # noqa: BLE001 - the ledger is best effort
            print(f"[asset_lineage] {role} {ref} is not recorded: {error}", flush=True)
    if not resolved:
        return exp, lineage
    assembly = copy.copy(exp)
    for field, path in resolved.items():
        setattr(assembly, field, path)
    return assembly, lineage


def split_tree_reference(reference: str) -> tuple[str, str]:
    """``asset-tree://<tree>/<relpath>`` -> ``(tree, relpath)``, refusing a malformed or escaping one.

    Raises:
        ValueError: The reference has no tree or path, an empty, ``.`` or ``..`` segment, or one of
            ``\\ ? #`` or NUL.
    """
    body = reference[len(_TREE_REFERENCE) :] if reference.startswith(_TREE_REFERENCE) else None
    tree, separator, relative = (body or "").partition("/")
    if (
        body is None
        or tree in ("", ".", "..")
        or not separator
        or any(character in body for character in ("\\", "?", "#", "\x00"))
        or any(part in ("", ".", "..") for part in relative.split("/"))
    ):
        raise ValueError(f"invalid asset tree reference {reference!r}")
    return tree, relative


def resolve_tree_references(value: Any, trees: Mapping[str, str]) -> Any:
    """A copy of ``value`` resolving tree references against this run's explicit pins.

    Raises:
        ValueError: If a reference is malformed or names a tree the run does not pin.
    """
    if isinstance(value, str) and value.startswith(_TREE_SCHEME):
        tree, relative = split_tree_reference(value)
        if tree not in trees:
            raise ValueError(f"{value} names asset tree {tree!r}, which this run does not pin; it pins {sorted(trees)}")
        return str(fetch_asset_tree(trees[tree], tree=tree) / relative)
    if isinstance(value, Mapping):
        return {key: resolve_tree_references(item, trees) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(resolve_tree_references(item, trees) for item in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        resolved = {
            field.name: resolve_tree_references(getattr(value, field.name), trees)
            for field in dataclasses.fields(value)
            if _has_reference(getattr(value, field.name))
        }
        return dataclasses.replace(value, **resolved) if resolved else value
    return value


def with_tree_paths(exp: TrainingRunConfig, trees: Mapping[str, str]) -> TrainingRunConfig:
    """``exp`` for assembly: a shallow copy whose fields hold resolved files instead of tree references.

    The original keeps its references, so the recorded run config stays portable. ``exp`` itself
    is returned when no field holds a reference.
    """
    resolved = {
        field.name: resolve_tree_references(getattr(exp, field.name), trees)
        for field in dataclasses.fields(exp)
        if _has_reference(getattr(exp, field.name))
    }
    if not resolved:
        return exp
    assembly = copy.copy(exp)
    for name, value in resolved.items():
        setattr(assembly, name, value)
    return assembly


def run_asset_trees(checkpoint: str) -> dict[str, str]:
    """The asset trees a local ``checkpoint``'s run was launched with, from its launch record (``{}`` without)."""
    import json

    from dex_scale.utils.revision_pins import local_launch_record

    record = local_launch_record(checkpoint) or {}
    return json.loads(record["asset_trees"]) if record.get("asset_trees") else {}


def _has_reference(value: Any) -> bool:
    if isinstance(value, str):
        return value.startswith(_TREE_SCHEME)
    if isinstance(value, Mapping):
        return any(_has_reference(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_reference(item) for item in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(_has_reference(getattr(value, field.name)) for field in dataclasses.fields(value))
    return False
