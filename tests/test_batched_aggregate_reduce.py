"""The batched post-aggregate reduce (one stacked all_reduce) must stay
numerically identical to the old per-metric reduce. Multi-rank is simulated
as the SUM of identical-rank locals — what ``all_reduce(SUM)`` produces.
"""
from __future__ import annotations

import torch

from dex_scale.utils.aggregates import plan_reported_aggregates


def _specs():
    # success_rate = ep_success_count / ep_count (the report_as contract).
    return {
        "ep_success_count": {
            "report_as": {"name": "Episode/success_rate", "divide_by": "ep_count"},
        },
        "ep_count": {},
    }


def _experiences():
    return {
        "info_ep_success_count": torch.tensor([3.0, 5.0]),   # numer, sum=8
        "info_ep_count": torch.tensor([4.0, 6.0]),           # div,   sum=10
        "info_lift_reward": torch.full((16, 8), 2.0),        # per-env [T,N]
        "info_finger_curl": torch.tensor([1.0] * 16),        # scalar agg [T]
    }


def _batched(info_specs, experiences, world_size, num_contrib_local):
    """Mirror of the learner's deferred single-reduce path."""
    pending = []

    def _defer(t):
        local = (torch.zeros(()) if t is None
                 else t.float().sum().to(torch.float32))
        pending.append(local)
        return len(pending) - 1

    idx_contrib = _defer(torch.tensor(float(num_contrib_local)))
    plan, suppress = plan_reported_aggregates(info_specs, experiences, _defer)
    info_plan = [
        (f"Info/{k[5:]}", _defer(v.float().mean()))
        for k, v in experiences.items()
        if k.startswith("info_") and isinstance(v, torch.Tensor) and k not in suppress
    ]

    stacked = torch.stack(pending)
    reduced = (stacked * world_size).tolist()  # all_reduce(SUM) of equal ranks

    out = {}
    num_contrib = max(int(round(reduced[idx_contrib])), 1)
    for name, n_idx, d_idx in plan:
        if reduced[d_idx] > 0:
            out[name] = reduced[n_idx] / reduced[d_idx]
    for name, idx in info_plan:
        out[name] = reduced[idx] / num_contrib
    return out


def _old(info_specs, experiences, world_size, num_contrib_local):
    """The pre-fix per-metric reduce, for equivalence."""
    def _gsum(t):
        local = (torch.zeros(()) if t is None else t.float().sum())
        return (local * world_size).item()

    num_contrib = max(int(num_contrib_local * world_size), 1)
    out, suppress = {}, set()
    for key, spec in info_specs.items():
        rep = spec.get("report_as")
        if not rep:
            continue
        nk, dk = f"info_{key}", f"info_{rep['divide_by']}"
        sv, dv = _gsum(experiences.get(nk)), _gsum(experiences.get(dk))
        if dv > 0:
            out[rep["name"]] = sv / dv
        suppress |= {nk, dk}
    for k, v in experiences.items():
        if k.startswith("info_") and isinstance(v, torch.Tensor) and k not in suppress:
            out[f"Info/{k[5:]}"] = _gsum(v.float().mean()) / num_contrib
    return out


def test_batched_matches_old_single_rank():
    s, e = _specs(), _experiences()
    assert _batched(s, e, 1, 1) == _old(s, e, 1, 1)


def test_batched_matches_old_multi_rank():
    s, e = _specs(), _experiences()
    b, o = _batched(s, e, 4, 1), _old(s, e, 4, 1)
    assert set(b) == set(o)
    for k in b:
        assert b[k] == o[k], k


def test_known_values():
    """success_rate = 8/10; lift mean = 2.0; world_size cancels in ratios."""
    out = _batched(_specs(), _experiences(), world_size=4, num_contrib_local=1)
    assert out["Episode/success_rate"] == 0.8
    # num_contrib = 1*4 = 4; lift per-rank mean = 2.0 → 4*2.0/4 = 2.0
    assert out["Info/lift_reward"] == 2.0
    assert out["Info/finger_curl"] == 1.0


def test_zero_divisor_omits_derived_metric():
    s = _specs()
    e = dict(_experiences())
    e["info_ep_count"] = torch.tensor([0.0, 0.0])
    out = _batched(s, e, 1, 1)
    assert "Episode/success_rate" not in out


def test_plan_suppresses_raw_report_keys():
    plan, suppress = plan_reported_aggregates(_specs(), _experiences(), lambda t: 0)
    assert suppress == {"info_ep_success_count", "info_ep_count"}
    assert plan[0][0] == "Episode/success_rate"
