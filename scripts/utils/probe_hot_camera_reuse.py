"""Bounded RGB-camera adoption probe; run one backend at a time.

    python scripts/utils/probe_hot_camera_reuse.py --physics newton_mjwarp \
        --camera_renderer newton_warp --device cuda:1
    python scripts/utils/probe_hot_camera_reuse.py --physics isaacsim_physx \
        --camera_renderer isaac_rtx --device cuda:1

Only physics initialization and its graph capture are forbidden during adoption.
Fresh camera render products, image buffers and sensor-read graphs are expected.
Add --native_actuators --permute_articulation with Newton to exercise retained
actuator telemetry and joint/body ordering storage in the physics graph.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import traceback
import weakref
from types import SimpleNamespace

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--physics", choices=("newton_mjwarp", "isaacsim_physx"), required=True)
parser.add_argument("--camera_renderer", choices=("newton_warp", "isaac_rtx"), required=True)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=8)
parser.add_argument("--cycles", type=int, default=3)
parser.add_argument("--streaming_gui", action="store_true", help="Exercise Kit borrowing the scene camera")
parser.add_argument("--native_actuators", action="store_true")
parser.add_argument("--permute_articulation", action="store_true")
parser.add_argument("--unregistered_camera", action="store_true",
                    help="Keep the camera on a nested environment owner, outside InteractiveScene")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.camera_renderer == "newton_warp" and args.physics != "newton_mjwarp":
    parser.error("newton_warp rendering requires Newton physics")
if (args.native_actuators or args.permute_articulation) and args.physics != "newton_mjwarp":
    parser.error("graph buffer handoff options require Newton physics")
if not 2 <= args.cycles <= 4 or not 1 <= args.num_envs <= 16 or not 2 <= args.steps <= 30:
    parser.error("bounded probe requires 2–4 cycles, 1–16 environments and 2–30 steps")
args.headless = not args.streaming_gui
args.enable_cameras = args.camera_renderer == "isaac_rtx" or args.streaming_gui
if args.streaming_gui:
    args.visualizer = "kit"
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.sim import PinholeCameraCfg  # noqa: E402
from isaaclab_tasks.core.locomotion.ant.ant_direct_env import AntEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from probe_hot_sim_identity import (  # noqa: E402
    HotReuseMonitor,
    disposable_refs,
    entity_refs,
    identity_changes,
    sim_identity,
)

from dex_scale.utils.env_reuse import SimBuild  # noqa: E402
from dex_scale.utils.sim_lifecycle import (  # noqa: E402
    clear_process_caches,
    create_or_adopt_env,
    full_teardown,
    release_environment,
)


class CameraAntEnv(AntEnv):
    def _setup_scene(self):
        super()._setup_scene()
        camera = self.scene.sensors["probe_camera"]
        if args.unregistered_camera:
            self.camera_holder = SimpleNamespace(camera=camera)
            del self.scene.sensors["probe_camera"]
        else:
            self.probe_camera = camera


def make_cfg():
    if args.camera_renderer == "newton_warp":
        from isaaclab_newton.renderers import NewtonWarpRendererCfg

        renderer_cfg = NewtonWarpRendererCfg()
    else:
        from isaaclab_isaacsim.renderers import IsaacRtxRendererCfg

        renderer_cfg = IsaacRtxRendererCfg()
    cfg = parse_env_cfg(
        "Isaac-Ant-Direct", device=args.device, num_envs=args.num_envs, overrides=(f"physics={args.physics}",)
    )
    cfg.sim.enable_stage_reuse = True
    if args.streaming_gui:
        from isaaclab_visualizers.kit import KitVisualizerCfg

        cfg.sim.visualizer_cfgs = [
            KitVisualizerCfg(streaming_view=True, streaming_envs=list(range(args.num_envs)), dock_position="RIGHT")
        ]
    if args.native_actuators:
        from isaaclab.actuators import IdealPDActuatorCfg

        cfg.sim.use_newton_actuators = True
        cfg.scene.robot.actuators = {
            "body": IdealPDActuatorCfg(
                joint_names_expr=[".*"],
                stiffness=0.0,
                damping=0.1,
                armature=0.05,
                actuator_effort_limit=15.0,
                joint_effort_limit=15.0,
            )
        }
    if args.permute_articulation:
        cfg.scene.robot.joint_ordering = (
            "right_back_foot",
            "right_back_leg",
            "left_back_foot",
            "left_back_leg",
            "front_right_foot",
            "front_right_leg",
            "front_left_foot",
            "front_left_leg",
        )
        cfg.scene.robot.body_ordering = (*cfg.scene.robot.joint_ordering, "torso")
    pitch = math.atan2(1.5, 3.0)
    cfg.scene.probe_camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ProbeCamera",
        offset=CameraCfg.OffsetCfg(
            pos=(-3.0, 0.0, 2.0), rot=(0.0, math.sin(pitch / 2), 0.0, math.cos(pitch / 2)), convention="world"
        ),
        spawn=PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.955, clipping_range=(0.1, 30.0)),
        width=64,
        height=64,
        data_types=["rgb"],
        renderer_cfg=renderer_cfg,
    )
    return cfg


def run_cycle(index, sim, previous):
    monitor = HotReuseMonitor(sim.stage) if index else None
    try:
        cfg = make_cfg()
        env = create_or_adopt_env(
            reuse_sim=index > 0,
            reuse_build=SimBuild(
                "Isaac-Ant-Direct:camera-probe",
                {"num_envs": args.num_envs, "camera_size": 64,
                 "unregistered_camera": args.unregistered_camera},
                {
                    "physics": args.physics,
                    "renderer": args.camera_renderer,
                    "device": args.device,
                    "native_actuators": args.native_actuators,
                    "permute_articulation": args.permute_articulation,
                },
            ),
            build_env=lambda: CameraAntEnv(cfg),
            app=app,
        )
        sim = env.sim
        camera = env.camera_holder.camera if args.unregistered_camera else env.probe_camera
        if args.unregistered_camera:
            assert camera not in env.scene.sensors.values()
            assert camera.is_initialized, "nested camera was not initialized by the native view registry"
        if args.streaming_gui:
            assert len(sim.visualizers) == 1
            assert sim.visualizers[0]._camera_sensor is camera
            assert not sim.visualizers[0]._camera_is_owned
        obs, _ = env.reset()
        initial = obs["policy"].clone()
        efforts = []
        for step in range(args.steps):
            action = torch.as_tensor(env.action_space.sample(), device=args.device)
            if args.native_actuators and step < 2:
                action.fill_(0.3 if step == 0 else -0.3)
            obs, *_ = env.step(action)
            if args.native_actuators and step < 2:
                import warp as wp

                effort = wp.to_torch(env.robot.actuators._applied_effort)
                assert torch.isfinite(effort).all()
                efforts.append(float(effort.mean()))
                effort = None
        action = None
        if args.native_actuators:
            assert env.robot._has_newton_actuators
            assert efforts[0] > 0 and efforts[1] < 0, f"native effort telemetry failed to follow commands: {efforts}"
        if args.permute_articulation:
            assert env.robot.data.has_joint_ordering and env.robot.data.has_body_ordering
        sim.render()
        camera.update(env.step_dt, force_recompute=True)
        rgb_proxy = camera.data.output["rgb"]
        rgb = rgb_proxy.torch
        assert tuple(rgb.shape) == (args.num_envs, 64, 64, 3), rgb.shape
        assert torch.isfinite(rgb).all() and rgb.float().std() > 0, "camera produced an empty image"
        assert not torch.allclose(initial, obs["policy"]), "physics did not advance"
        identity = sim_identity(sim, env=env)
        if args.native_actuators or args.permute_articulation:
            assert identity["graph_buffers"], "graph handoff probe retained no raw buffers"
        if previous is not None:
            assert not identity_changes(previous, identity), "native physics or captured buffers changed"
        refs = disposable_refs(entity_refs(env))
        refs.update(
            env=weakref.ref(env),
            scene=weakref.ref(env.scene),
            rgb_proxy=weakref.ref(rgb_proxy),
            rgb_torch=weakref.ref(rgb),
            rgb_warp=weakref.ref(rgb_proxy.warp),
        )
        world_paths = tuple(
            str(prim.GetPath()) for prim in sim.stage.Traverse() if str(prim.GetPath()).startswith("/World")
        )
        render_context_id = id(sim.render_context)
        release_environment(env)
        clear_process_caches()
        assert not identity_changes(identity, sim_identity(sim)), "release changed native physics"
        assert id(sim.render_context) == render_context_id
        assert world_paths == tuple(
            str(prim.GetPath()) for prim in sim.stage.Traverse() if str(prim.GetPath()).startswith("/World")
        )
        rgb = rgb_proxy = camera = obs = initial = env = None
        gc.collect()
        alive = [name for name, ref in refs.items() if ref() is not None]
        record = {
            "cycle": index,
            "physics": args.physics,
            "renderer": args.camera_renderer,
            "unregistered_camera": args.unregistered_camera,
            "alive": alive,
            "graph_buffer_count": len(identity["graph_buffers"]),
            "native_effort_means": efforts,
        }
        if monitor is not None:
            record["monitor"] = monitor.result()
        print("CAMERA_REUSE_CYCLE " + json.dumps(record), flush=True)
        assert not alive, f"old camera/view owners survived: {alive}"
        if monitor is not None:
            assert not monitor.calls, f"adoption rebuilt physics/scene: {monitor.calls}"
            assert monitor.world_resync_count == 0, "adoption resynchronized a scene prim"
        return sim, identity
    finally:
        if monitor is not None:
            monitor.close()


try:
    sim = previous = None
    for index in range(args.cycles):
        sim, previous = run_cycle(index, sim, previous)
    print("CAMERA_REUSE_PASSED", flush=True)
except BaseException:
    traceback.print_exc()
    print("CAMERA_REUSE_FAILED", flush=True)
    raise
finally:
    full_teardown(app=app)
    app.close()
