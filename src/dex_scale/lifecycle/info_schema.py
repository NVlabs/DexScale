"""Append-only scalar reporting declarations, committed at a cohort boundary.

Replay and policy declarations never pass through this channel. Collectors keep
producing the established fields until their request is acknowledged: waiting
for schema admission before publishing replay would deadlock an empty shard.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from typing import TYPE_CHECKING, TypedDict
from uuid import uuid4

from dex_scale.lifecycle.learner_session import LearnerSession
from dex_scale.lifecycle.modification import atomic_json
from dex_scale.utils.aggregates import InfoSpecs, merge_metric_specs

if TYPE_CHECKING:
    from dex_scale.replay_buffers import SharedGPUStorage
    from dex_scale.replay_buffers.slot_buffer import SharedSlotBuffer


def normalize_specs(specs: InfoSpecs) -> InfoSpecs:
    """Canonicalize the JSON shape representation before comparing declarations."""
    return {name: {**spec, "shape": tuple(spec.get("shape", ()))} for name, spec in specs.items()}


def extend_info_schema(current: InfoSpecs, proposed: InfoSpecs) -> InfoSpecs:
    """Permit only new scalar reports; existing meanings and payloads are fixed."""
    current, proposed = normalize_specs(current), normalize_specs(proposed)
    for name, spec in proposed.items():
        if "report_as" in spec and (not isinstance(spec["report_as"], dict)
                                    or not {"name", "divide_by"} <= spec["report_as"].keys()):
            raise ValueError(f"Info field {name!r}: reporting requires a name and divisor")
        if "presence_count" in spec and ("report_as" not in spec
                                        or spec["presence_count"] != spec["report_as"]["divide_by"]):
            raise ValueError(f"Info field {name!r}: presence count differs from its reporting divisor")
        if name in current:
            if current[name] != spec:
                raise ValueError(f"Info field {name!r} changes an existing declaration")
        elif not spec.get("is_scalar_aggregate") or spec["shape"] != ():
            raise ValueError(f"Info field {name!r}: admission can add scalar logging fields only")
        elif spec.get("dtype") not in {"float32", "float64", "float16", "int32", "int64", "bool"}:
            raise ValueError(f"Info field {name!r}: unsupported dtype {spec.get('dtype')!r}")
    # Also checks missing divisors and colliding output names.
    merged = merge_metric_specs([current, proposed])
    divisors = {spec["report_as"]["divide_by"] for spec in merged.values() if "report_as" in spec}
    for name in proposed.keys() - current.keys():
        spec = proposed[name]
        if "report_as" not in spec and name not in divisors:
            raise ValueError(f"Info field {name!r}: new scalar reports require a contribution divisor")
    return merged


class InfoSchemaMailbox:
    """Node-local proposals and receipts, isolated by allocation generation."""

    def __init__(self, session: LearnerSession, generation: str) -> None:
        self.session = session
        self.generation = generation
        self.directory = session.path.parent / f"{session.path.stem}-info-{generation}"

    def submit(self, specs: InfoSpecs) -> str:
        self.directory.mkdir(mode=0o700, exist_ok=True)
        operation = uuid4().hex
        path = self.directory / f"request-{operation}.json"
        atomic_json(path, specs)
        try:
            self.session.request_info_schema(self.generation)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return operation

    def requests(self) -> dict[str, InfoSpecs]:
        requests = {}
        for path in self.directory.glob("request-*.json"):
            try:
                requests[path.stem.removeprefix("request-")] = json.loads(path.read_text())
            except FileNotFoundError:
                continue  # A preceding commit's receipt writer removed it.
        return requests

    def finish(self, operation: str, *, specs: InfoSpecs, error: str | None) -> None:
        atomic_json(self.directory / f"result-{operation}.json", {"specs": specs, "error": error})
        (self.directory / f"request-{operation}.json").unlink(missing_ok=True)

    def result(self, operation: str) -> InfoSpecs | None:
        path = self.directory / f"result-{operation}.json"
        try:
            result = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        path.unlink()
        if result["error"] is not None:
            raise ValueError(f"Info schema admission refused: {result['error']}")
        return normalize_specs(result["specs"])


class SchemaMessage(TypedDict, total=False):
    node: str
    revision: int
    shard: int
    specs: InfoSpecs
    requests: dict[str, InfoSpecs]
    error: str | None
    reserved: list[str]


class LearnerInfoSchema:
    """Prepare on every learner, then publish without replacing any existing tensor."""

    def __init__(self, storage: SharedGPUStorage, reader: SharedSlotBuffer,
                 specs: InfoSpecs, mailbox: InfoSchemaMailbox) -> None:
        self.storage = storage
        self.reader = reader
        self.specs = normalize_specs(specs)
        self.mailbox = mailbox
        self.revision = 0
        self.force = True  # Joiners and survivors must agree before the first batch.
        self.hold: str | None = None
        self.held: str | None = None
        self.acknowledge_hold: Callable[[str, InfoSpecs], None] | None = None

    def pending(self, revision: int) -> int:
        if self.hold is not None:
            return 2
        return int(self.force or revision > self.revision)

    def hold_at_boundary(self) -> None:
        if self.hold is not None and self.hold != self.held:
            assert self.acknowledge_hold is not None
            self.acknowledge_hold(self.hold, self.specs)
            self.held = self.hold

    def process(self, gather: Callable[[SchemaMessage], list[SchemaMessage]]) -> None:
        local: SchemaMessage = {"node": self.mailbox.generation, "revision": self.revision,
                 "shard": self.storage.shard_index,
                 "specs": self.specs, "requests": {}, "error": None,
                 "reserved": sorted(self.storage.tensor_store.extra_tensors.keys()
                                    - {f"info_{name}" for name in self.specs})}
        try:
            endpoint = self.mailbox.session.read()
            if endpoint is None or endpoint.generation != self.mailbox.generation:
                raise RuntimeError("Info schema allocation generation changed")
            local["revision"] = endpoint.info_revision
            local["requests"] = self.mailbox.requests()
        except Exception as error:
            local["error"] = str(error)
        records = gather(local)
        errors = [record["error"] for record in records if record["error"]]
        if errors:
            raise RuntimeError(f"Could not read Info schema proposals: {errors}")
        schema = merge_metric_specs([normalize_specs(record["specs"]) for record in records])
        requests = {}
        reserved = set()
        for record in records:
            reserved.update(record["reserved"])
            for operation, specs in record["requests"].items():
                requests[(record["node"], operation)] = specs
        rejected = {}
        for identity, specs in sorted(requests.items()):
            try:
                collisions = [name for name in specs if f"info_{name}" in reserved]
                if collisions:
                    raise ValueError(f"Info fields collide with training storage: {sorted(collisions)}")
                schema = extend_info_schema(schema, specs)
            except ValueError as error:
                rejected[identity] = str(error)

        prepared, error = {}, None
        try:
            prepared = self.storage.tensor_store.prepare_info_tensors(schema)
        except Exception as exc:
            error = str(exc)
        errors = [item["error"] for item in gather({"error": error}) if item["error"]]
        if errors:
            # Nothing has been exported yet; successful peers drop their allocations.
            raise RuntimeError(f"Info schema allocation failed before commit: {errors}")

        # A commit failure fences the cohort, rather than letting different
        # reduction layouts continue. Receipts follow every owner's commit.
        error = None
        try:
            self.storage.tensor_store.publish_info_tensors(prepared)
            self.reader.extend_info_specs(schema)
        except Exception as exc:
            error = str(exc)
        errors = [item["error"] for item in gather({"error": error}) if item["error"]]
        if errors:
            raise RuntimeError(f"Info schema commit failed; cohort must stop: {errors}")
        self.specs.clear()
        self.specs.update(schema)
        self.revision = max(record["revision"] for record in records if record["node"] == local["node"])
        self.force = False
        # One rank per node writes receipts; all owners there have committed.
        local_rank = self.storage.shard_index
        node_ranks = [record for record in records if record["node"] == local["node"]]
        error = None
        try:
            if local_rank == min(record["shard"] for record in node_ranks):
                for identity in requests:
                    if identity[0] == local["node"]:
                        self.mailbox.finish(identity[1], specs=schema, error=rejected.get(identity))
        except Exception as exc:
            error = str(exc)
        errors = [item["error"] for item in gather({"error": error}) if item["error"]]
        if errors:
            raise RuntimeError(f"Info schema receipt publication failed: {errors}")
        print(f"[Learner] Info schema committed: {len(schema)} fields", flush=True)
