"""Explicit placements preserve survivors through local and remote resizing."""

import pytest

from dex_scale.elastic import Node, Placement, ResizePlan, Topology


def test_explicit_growth_across_servers_preserves_collectors_and_surviving_learners():
    initial = ResizePlan.initial(Node("local", ("0:0", "0:1", "1:0"), ("cuda:0",))).after
    local = ResizePlan.for_server(initial, "local", ["cuda:5"]).after
    remote = ResizePlan.for_server(local, "gpu-b:8000", ["cuda:0", "cuda:2"]).after
    grown = ResizePlan.for_server(remote, "gpu-c:8000", ["cuda:1"]).after
    assert len(grown.collectors) == 3
    assert len(grown.learners) == 5
    assert {p.node for p in grown.learners} == {"local", "gpu-b:8000", "gpu-c:8000"}
    assert grown.collectors == initial.collectors
    assert grown.learners[:2] == local.learners
    shrunk = ResizePlan.for_server(grown, "local", ["cuda:0"], shrink=True)
    assert shrunk.after.learners == grown.learners[1:]
    assert shrunk.after.collectors == initial.collectors
    assert [shrunk.after.rank(p.worker_id) for p in shrunk.after.learners] == list(range(4))
    regrown = ResizePlan.for_server(shrunk.after, "local", ["cuda:0"])
    assert regrown.joining[0].worker_id != initial.learners[0].worker_id
    assert ResizePlan.from_dict(regrown.to_dict()) == regrown


@pytest.mark.parametrize("collectors,learners", [((), ("cuda:0",)), (("0:0",), ())])
def test_initial_job_requires_both_roles(collectors, learners):
    with pytest.raises(ValueError, match="collectors and learners"):
        ResizePlan.initial(Node("local", collectors, learners))


def test_initial_placement_uses_every_configured_slot_without_a_second_count():
    node = Node("local", ("0:0", "0:1", "1:0"), ("cuda:5", "cuda:2"))
    plan = ResizePlan.initial(node)
    assert plan.before == Topology(0, (), ())
    assert tuple(p.slot for p in plan.after.collectors) == node.collectors
    assert tuple(p.slot for p in plan.after.learners) == node.learners
    assert len({p.worker_id for p in plan.joining}) == 5


@pytest.mark.parametrize("after_ids", [("b", "a"), ("new", "a", "b"), ("a", "new", "b")])
def test_manual_plan_rejects_reordered_survivors_before_reservation(after_ids):
    workers = {name: Placement(name, "learner", "a", f"cuda:{i}") for i, name in enumerate(("a", "b", "new"))}
    before = Topology(1, (), (workers["a"], workers["b"]))
    after = Topology(2, (), tuple(workers[name] for name in after_ids))
    with pytest.raises(ValueError, match="ordered survivors"):
        ResizePlan(before, after)


def test_explicit_gpus_add_then_remove_only_the_listed_learners():
    first = Placement("first", "learner", "a", "cuda:0")
    second = Placement("second", "learner", "a", "cuda:1")
    remote = Placement("remote", "learner", "b", "cuda:0")
    current = Topology(7, (), (first, second, remote))
    plan = ResizePlan.for_server(current, "a", ["cuda:5"])
    assert plan.after.generation == 8
    assert plan.after.learners[:3] == current.learners
    assert not plan.leaving
    assert len(plan.joining) == 1 and plan.joining[0].slot == "cuda:5"
    assert ResizePlan.for_server(plan.after, "a", ["cuda:5"]).after is plan.after
    shrunk = ResizePlan.for_server(plan.after, "a", ["cuda:1"], shrink=True)
    assert shrunk.leaving == (second,)
    assert shrunk.after.learners == (first, remote, plan.joining[0])
    with pytest.raises(ValueError, match="No learner"):
        ResizePlan.for_server(shrunk.after, "a", ["cuda:1"], shrink=True)
