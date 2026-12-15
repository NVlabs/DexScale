"""Check pristine physical properties across native environment reconstruction.

    python scripts/utils/probe_native_property_reuse.py --physics isaacsim_physx --device cuda:0
    python scripts/utils/probe_native_property_reuse.py --physics newton_mjwarp --device cuda:0
    python scripts/utils/probe_native_property_reuse.py --physics newton_mjwarp --native_actuators --device cuda:0

This is a bounded correctness probe, not a performance measurement. Property
readback and collection checks deliberately synchronize outside training.
"""

from __future__ import annotations

import argparse
import gc
import json
import traceback
import weakref
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--physics", choices=("newton_mjwarp", "isaacsim_physx"), required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=10)
parser.add_argument("--cycles", type=int, default=3)
parser.add_argument("--native_actuators", action="store_true")
parser.add_argument("--output", type=Path, help="Write the complete JSON result, including constructor values")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.native_actuators and args.physics != "newton_mjwarp":
    parser.error("--native_actuators requires Newton physics")
if not 2 <= args.cycles <= 4 or not 1 <= args.num_envs <= 16 or not 2 <= args.steps <= 30:
    parser.error("bounded probe requires 2–4 cycles, 1–16 environments and 2–30 steps")
args.headless = True
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab.envs.mdp.events import randomize_actuator_gains, randomize_rigid_body_mass  # noqa: E402
from isaaclab.managers import EventTermCfg, SceneEntityCfg  # noqa: E402
from isaaclab_tasks.core.locomotion.ant.ant_direct_env import AntEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from probe_hot_sim_identity import HotReuseMonitor, disposable_refs, entity_refs, sim_identity  # noqa: E402

from dex_scale.utils.sim_lifecycle import clear_process_caches, full_teardown  # noqa: E402


def make_cfg():
    cfg = parse_env_cfg(
        "Isaac-Ant-Direct", device=args.device, num_envs=args.num_envs, overrides=(f"physics={args.physics}",)
    )
    cfg.seed = 42
    cfg.sim.enable_stage_reuse = True
    if args.native_actuators:
        from isaaclab.actuators import IdealPDActuatorCfg

        cfg.sim.use_newton_actuators = True
        cfg.scene.robot.actuators = {
            "body": IdealPDActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=12.0,
                damping=3.0,
                armature=0.05,
                actuator_effort_limit=15.0,
                joint_effort_limit=15.0,
            )
        }
    else:
        # Inherited values expose drift that explicit authored gains would hide.
        cfg.scene.robot.actuators["body"].stiffness = None
        cfg.scene.robot.actuators["body"].damping = None
    return cfg


def read_properties(robot):
    values = {
        name: getattr(robot.data, name).torch.detach().cpu().clone()
        for name in ("body_mass", "body_inertia", "joint_stiffness", "joint_damping")
    }
    if args.native_actuators:
        from isaaclab.actuators.newton import read_group_parameter

        for name in ("kp", "kd"):
            values[f"native_{name}"] = read_group_parameter(robot.actuators, "body", "controller", name).cpu().clone()
    if args.physics == "isaacsim_physx":
        import warp as wp

        values["rigid_material"] = wp.to_torch(robot.root_view.get_material_properties()).cpu().clone()
    return values


def persistent_identity(sim):
    # A fixed number of identities and addresses; no USD or object graph walk.
    result = sim_identity(sim, include_graph_buffers=False)
    result.update(context=id(sim), stage=id(sim.stage), clone_plan=id(sim.get_clone_plan()))
    if args.physics == "newton_mjwarp":
        from isaaclab_newton.physics import NewtonManager

        model = NewtonManager.get_model()
        result["property_addresses"] = {
            name: getattr(model, name).ptr
            for name in ("body_mass", "body_inertia", "joint_target_ke", "joint_target_kd")
        }
        if args.native_actuators:
            result["native_gain_addresses"] = [
                (actuator.drive.kp.ptr, actuator.drive.kd.ptr) for actuator in model.actuators
            ]
    return result


def check_properties(actual, expected, label):
    assert actual.keys() == expected.keys(), label
    for name, value in actual.items():
        torch.testing.assert_close(value, expected[name], rtol=1e-5, atol=1e-7, msg=f"{label}: {name}")


def exercise_mass_terms(env, baseline):
    """Two actual event terms must retain their distinct, sequential baselines."""
    asset_cfg = SceneEntityCfg("robot")
    mass_baselines = []
    cumulative = 1.0
    refs = {}
    for index, factor in enumerate((2.0, 3.0)):
        params = {"asset_cfg": asset_cfg, "operation": "scale", "mass_distribution_params": (factor, factor)}
        term = randomize_rigid_body_mass(EventTermCfg(func=randomize_rigid_body_mass, mode="reset", params=params), env)
        term(env, None, **params)
        torch.testing.assert_close(term.default_mass.cpu(), baseline["body_mass"] * cumulative)
        torch.testing.assert_close(term.default_inertia.cpu(), baseline["body_inertia"] * cumulative)
        mass_baselines.append(term.default_mass.cpu().tolist())
        refs[f"mass_term_{index}"] = weakref.ref(term)
        cumulative *= factor
    torch.testing.assert_close(env.robot.data.body_mass.torch.cpu(), baseline["body_mass"] * cumulative)
    torch.testing.assert_close(env.robot.data.body_inertia.torch.cpu(), baseline["body_inertia"] * cumulative)
    return mass_baselines, refs


def mutate_properties(env, baseline):
    robot = env.robot
    robot.set_masses_index(masses=(baseline["body_mass"] * 1.5).to(env.device))
    robot.set_inertias_index(inertias=(baseline["body_inertia"] * 1.75).to(env.device))
    robot.write_joint_stiffness_to_sim_index(stiffness=(baseline["joint_stiffness"] + 7.0).to(env.device))
    robot.write_joint_damping_to_sim_index(damping=(baseline["joint_damping"] + 0.7).to(env.device))
    if args.native_actuators:
        params = {
            "asset_cfg": SceneEntityCfg("robot"),
            "operation": "abs",
            "stiffness_distribution_params": (23.0, 23.0),
            "damping_distribution_params": (5.0, 5.0),
        }
        term = randomize_actuator_gains(EventTermCfg(func=randomize_actuator_gains, mode="reset", params=params), env)
        term(env, None, **params)
    expected = {
        "body_mass": baseline["body_mass"] * 1.5,
        "body_inertia": baseline["body_inertia"] * 1.75,
        "joint_stiffness": baseline["joint_stiffness"] + 7.0,
        "joint_damping": baseline["joint_damping"] + 0.7,
    }
    if args.native_actuators:
        expected.update(
            native_kp=torch.full_like(baseline["native_kp"], 23.0),
            native_kd=torch.full_like(baseline["native_kd"], 5.0),
        )
    if args.physics == "isaacsim_physx":
        import warp as wp

        material = baseline["rigid_material"].clone()
        material[..., :2].mul_(0.5).add_(0.123)
        material[..., 2].add_(0.05).clamp_(max=1.0)
        robot.root_view.set_material_properties(
            wp.from_torch(material),
            indices=wp.array(list(range(robot.num_instances)), dtype=wp.uint32, device="cpu"),
        )
        expected["rigid_material"] = material
    check_properties(read_properties(robot), expected, "public mutation")
    return expected


def run_cycle(index, sim, baseline, previous):
    monitor = HotReuseMonitor(sim.stage) if index else None
    try:
        cfg = make_cfg()
        if index:
            with sim.reuse_stage():
                env = AntEnv(cfg)
        else:
            env = AntEnv(cfg)
        sim = env.sim
        constructor = read_properties(env.robot)
        if baseline is None:
            baseline = constructor
        else:
            check_properties(constructor, baseline, "constructor before env.reset")
        if args.native_actuators:
            assert env.robot._has_newton_actuators
            torch.testing.assert_close(constructor["native_kp"], torch.full_like(constructor["native_kp"], 12.0))
            torch.testing.assert_close(constructor["native_kd"], torch.full_like(constructor["native_kd"], 3.0))
        if previous is not None:
            assert persistent_identity(sim) == previous, "construction replaced native physics or graph storage"
        for env_id in (0, args.num_envs - 1):
            assert sim.stage.GetPrimAtPath(f"/World/envs/env_{env_id}").IsValid()
        env.reset()
        action = torch.zeros(env.action_space.shape, device=env.device)
        for _ in range(args.steps):
            obs, *_ = env.step(action)
            assert torch.isfinite(obs["policy"]).all(), "nonfinite observation before property mutation"
        identity = persistent_identity(sim)
        if previous is not None:
            assert identity == previous, "stepping replaced native physics or graph storage"
        mass_baselines, term_refs = exercise_mass_terms(env, baseline)
        mutated = mutate_properties(env, baseline)
        # Apply the queued Newton ModelFlags, exercising derived solver properties
        # before the next reconstruction restores and notifies those properties.
        obs, *_ = env.step(action)
        assert torch.isfinite(obs["policy"]).all(), "nonfinite observation after property mutation"
        check_properties(read_properties(env.robot), mutated, "mutation after physics step")
        assert persistent_identity(sim) == identity, "property mutation replaced native physics storage"
        refs = disposable_refs(entity_refs(env))
        refs.update(env=weakref.ref(env), scene=weakref.ref(env.scene), **term_refs)
        env.detach()
        clear_process_caches()
        assert persistent_identity(sim) == identity, "detach changed retained physics"
        env = obs = action = None
        gc.collect()
        alive = [name for name, ref in refs.items() if ref() is not None]
        record = {
            "cycle": index,
            "physics": args.physics,
            "native_actuators": args.native_actuators,
            "constructor_before_reset": {name: value.tolist() for name, value in constructor.items()},
            "sequential_mass_term_baselines": mass_baselines,
            "mutated_properties": {name: value.tolist() for name, value in mutated.items()},
            "identity": identity,
            "alive": alive,
        }
        if monitor is not None:
            record["monitor"] = monitor.result()
            assert not monitor.calls, f"reuse rebuilt physics: {monitor.calls}"
            assert monitor.world_resync_count == 0, "reuse resynchronized scene prims"
        assert not alive, f"old environment/view owners survived: {alive}"
        print(
            "PROPERTY_REUSE_CYCLE "
            + json.dumps(
                {
                    "cycle": index,
                    "alive": alive,
                    "restored_properties": list(constructor),
                    "sequential_mass_factors": [1.0, 2.0],
                    "native_identity_preserved": True,
                }
            ),
            flush=True,
        )
        return sim, baseline, identity, record
    finally:
        if monitor is not None:
            monitor.close()


report = {"physics": args.physics, "native_actuators": args.native_actuators, "passed": False, "cycles": []}
try:
    sim = baseline = previous = None
    for index in range(args.cycles):
        sim, baseline, previous, record = run_cycle(index, sim, baseline, previous)
        report["cycles"].append(record)
    report["passed"] = True
    print("PROPERTY_REUSE_PASSED", flush=True)
except BaseException:
    report["error"] = traceback.format_exc()
    traceback.print_exc()
    print("PROPERTY_REUSE_FAILED", flush=True)
    raise
finally:
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    full_teardown(app=app)
    app.close()
