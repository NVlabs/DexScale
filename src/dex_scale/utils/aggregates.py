"""Generic scalar-aggregate processing — algorithm-agnostic.

Any learner or rollout can attach ``report_as`` metadata to a scalar-aggregate
``info_tensor_specs`` entry to have :func:`plan_reported_aggregates`
emit a derived mean metric for it::

    specs[NUMERATOR_KEY] = {
        "shape": (), "dtype": "float64", "is_scalar_aggregate": True,
        "report_as": {"name": OUTPUT_METRIC_NAME, "divide_by": DIVISOR_KEY},
    }
    specs[DIVISOR_KEY] = {
        "shape": (), "dtype": "float64", "is_scalar_aggregate": True,
    }

The learner walks the specs after a horizon completes, ``defer``-registers
each numerator + divisor into a single batched cross-rank all_reduce, then
resolves the derived metric (and suppresses the raw ``info_*`` keys from
default forwarding so they don't double-count).
"""
from __future__ import annotations

import math
from typing import Callable, List, Mapping, Optional, Set, Tuple, TypedDict

import torch

# (metric_name, numerator_index, divisor_index) into the deferred reduce.
ReportPlan = List[Tuple[str, int, int]]


class InfoReport(TypedDict):
    name: str
    divide_by: str


class InfoTensorSpec(TypedDict, total=False):
    shape: tuple[int, ...]
    dtype: str
    is_scalar_aggregate: bool
    report_as: InfoReport
    presence_count: str


InfoSpecs = dict[str, InfoTensorSpec]


def plan_reported_aggregates(
    info_specs: Mapping[str, Mapping],
    experiences: Mapping[str, Optional[torch.Tensor]],
    defer: Callable[[Optional[torch.Tensor]], int],
    info_prefix: str = "info_",
) -> Tuple[ReportPlan, Set[str]]:
    """Stage ``report_as`` numerator/divisor sums for one batched reduce.

    ``defer(tensor_or_none) -> int`` stages a local scalar and returns its
    slot in the pending all_reduce. Returns ``(plan, suppress)``: ``plan`` is
    ``[(name, numer_idx, div_idx), ...]`` the caller resolves as
    ``reduced[numer_idx] / reduced[div_idx]`` (when the divisor is positive);
    ``suppress`` is the raw ``info_*`` keys to skip in the generic fan-out.
    """
    plan: ReportPlan = []
    suppress: Set[str] = set()

    for key in sorted(info_specs):
        spec = info_specs[key]
        report = spec.get("report_as")
        if not report:
            continue
        numer_key = f"{info_prefix}{key}"
        div_key = f"{info_prefix}{report['divide_by']}"
        plan.append((
            report["name"],
            defer(experiences.get(numer_key)),
            defer(experiences.get(div_key)),
        ))
        suppress.add(numer_key)
        suppress.add(div_key)

    return plan, suppress


def reduce_info_metrics(
    info_plan: List[Tuple[str, int]],
    reduced: List[float],
    num_contrib: int,
    raw_contrib: int,
    *,
    count_indices: dict[str, int] | None = None,
) -> dict[str, float]:
    """Report only metrics with contributions in this reporting interval.

    Per-field count slots take precedence over horizon counts: sampled payloads
    can exist without fresh rollout reports. An absent field is omitted, while
    a contributed zero is reported normally.
    """
    out: dict[str, float] = {}
    if count_indices is not None or raw_contrib > 0:
        for name, idx in info_plan:
            divisor = reduced[count_indices[name]] if count_indices is not None else num_contrib
            if divisor > 0:
                out[name] = reduced[idx] / divisor
    return out


def check_reduced_contributions(
    reduced: List[float],
    idx_contrib: int,
    *,
    rank: int,
    world_size: int,
    local: List[float],
) -> int:
    """Return the all-reduced contribution count as an int, or raise with context.

    Report the local layout to help distinguish collective misalignment from
    invalid input or transport failures; a non-finite result alone does not
    establish the cause.
    """
    value = reduced[idx_contrib]
    if not math.isfinite(value):
        raise RuntimeError(
            f"all_reduce of episode metrics returned a non-finite contribution "
            f"count {value!r} on rank {rank}/{world_size}: {len(local)} slots staged "
            f"locally, local contributions={local[idx_contrib]!r}, "
            f"local slots={local}, reduced={reduced}"
        )
    return int(round(value))


def merge_metric_specs(rank_specs: list[dict]) -> dict:
    """One deterministic reporting schema, including metrics absent on a node."""
    merged = {}
    for specs in rank_specs:
        for name, spec in specs.items():
            report = spec.get("report_as")
            if report and report["divide_by"] not in specs:
                raise ValueError(f"Metric {name} is missing divisor {report['divide_by']}")
            if name in merged and merged[name] != spec:
                raise ValueError(f"Conflicting distributed metric declaration: {name}")
            merged[name] = spec
    # Derived reports suppress their source and divisor from generic forwarding.
    # Reserve every remaining generic output before checking derived names, so
    # a field introduced by another node cannot silently overwrite a report.
    suppressed = set()
    for name, spec in merged.items():
        report = spec.get("report_as")
        if report:
            suppressed.update((name, report["divide_by"]))
    outputs = {f"Info/{name}" for name in merged if name not in suppressed}
    for spec in merged.values():
        report = spec.get("report_as")
        if report:
            if report["name"] in outputs:
                raise ValueError(f"Duplicate metric report name: {report['name']}")
            outputs.add(report["name"])
    return {name: merged[name] for name in sorted(merged)}
