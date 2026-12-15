"""Compare native Ant reward/episode edits through the persistent-worker lifecycle.

Runs four builds of four environments for twelve steps each, on PhysX:
original, edited reuse, reverted reuse, and edited fresh. No training runs.
Use the native Isaac Lab stage-reuse patch and select an idle GPU explicitly::

    python scripts/utils/probe_runtime_parameter_reuse.py --device cuda:1 --output /tmp/runtime-reuse.json

The JSON passed field and process exit code indicate success. The probe measures small repeatable reuse/fresh observation differences;
rewards must match exactly. This exercises the
same create/adopt/detach functions used by persistent workers, without HTTP.
"""

import argparse
import gc
import json
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from dex_scale.utils.env_reuse import SimBuild, environment_fingerprint  # noqa: E402
from dex_scale.utils.sim_lifecycle import create_or_adopt_env, full_teardown, release_environment  # noqa: E402

results = []
passed = False


def run(label: str, weight: float, duration: float, reuse: bool) -> None:
    cfg = parse_env_cfg("Isaac-Ant", device=args.device, num_envs=4, overrides=("physics=isaacsim_physx",))
    cfg.seed = 42
    cfg.sim.enable_stage_reuse = True
    cfg.sim.use_newton_actuators = False
    cfg.rewards.alive.weight = weight
    cfg.episode_length_s = duration
    build = SimBuild(
        "Isaac-Ant",
        environment_fingerprint(
            {"env": {"rewards": {"alive": {"weight": weight}}, "episode_length_s": duration}},
            num_envs=4,
            seed=42,
            overrides=[],
        ),
        {"physics": "isaacsim_physx", "device": args.device},
    )
    decisions = []
    env = create_or_adopt_env(
        reuse_sim=reuse,
        reuse_build=build,
        build_env=lambda: ManagerBasedRLEnv(cfg),
        app=app,
        seed=42,
        on_decision=decisions.append,
    )
    env.reset(seed=42)
    record = {
        "label": label,
        "weight": weight,
        "duration": duration,
        "decision": decisions[-1],
        "context": id(env.sim),
        "stage": id(env.sim.stage),
        "prims": sum(1 for _ in env.sim.stage.Traverse()),
        "bodies": env.scene["robot"].num_bodies,
        "max_episode_length": env.max_episode_length,
        "steps": [],
        "timeouts": [],
        "logs": [],
    }
    action = torch.zeros((4, env.action_manager.total_action_dim), device=env.device)
    for step in range(1, 13):
        obs, reward, terminated, truncated, extras = env.step(action)
        record["steps"].append({"obs": obs["policy"].detach().cpu().tolist(), "reward": reward.detach().cpu().tolist()})
        if truncated.any():
            record["timeouts"].append(step)
        if terminated.any():
            raise AssertionError(f"{label}: unexpected fall at {step}")
        if "log" in extras and "Episode_Reward/alive" in extras["log"]:
            value = float(extras["log"]["Episode_Reward/alive"])
            if value:
                record["logs"].append(value)
    release_environment(env)
    del env
    gc.collect()
    results.append(record)
    args.output.write_text(json.dumps({"runs": results}, indent=2))


try:
    run("original", 0.5, 0.2, False)
    run("edited_reuse", 1.0, 0.1, True)
    run("reverted_reuse", 0.5, 0.2, True)
    run("edited_fresh", 1.0, 0.1, False)
    original, edited, reverted, fresh = results
    for row in (edited, reverted):
        assert row["decision"] == "adopted retained simulation", row["decision"]
        for key in ("context", "stage", "prims", "bodies"):
            assert row[key] == original[key], (key, row[key], original[key])
    assert original["timeouts"] == reverted["timeouts"] == [12]
    assert edited["timeouts"] == fresh["timeouts"] == [6, 12]
    assert abs(edited["logs"][0] / original["logs"][0] - 2) < 1e-5
    assert abs(reverted["logs"][0] - original["logs"][0]) < 1e-6
    # Before the shorter episode ends, the two fresh builds and the two reused
    # builds each agree exactly, isolating the observed discrepancy to reuse.
    for left, right in ((original, fresh), (edited, reverted)):
        for x, y in zip(left["steps"][:5], right["steps"][:5], strict=True):
            torch.testing.assert_close(torch.tensor(x["obs"]), torch.tensor(y["obs"]), rtol=0, atol=0)
    comparisons = []
    for a, b in ((edited, fresh), (original, reverted)):
        max_obs_delta = 0.0
        for x, y in zip(a["steps"], b["steps"], strict=True):
            delta = (torch.tensor(x["obs"]) - torch.tensor(y["obs"])).abs().max().item()
            max_obs_delta = max(max_obs_delta, delta)
            # Bound the observed reuse/fresh discrepancy without assuming its cause.
            torch.testing.assert_close(torch.tensor(x["obs"]), torch.tensor(y["obs"]), rtol=0, atol=1e-3)
            torch.testing.assert_close(torch.tensor(x["reward"]), torch.tensor(y["reward"]), rtol=0, atol=0)
        comparisons.append({"runs": [a["label"], b["label"]], "max_observation_delta": max_obs_delta})
    args.output.write_text(json.dumps({"passed": True, "comparisons": comparisons, "runs": results}, indent=2))
    passed = True
    print("RUNTIME_REUSE_COMPARISON_PASSED", flush=True)
except BaseException:
    failure = traceback.format_exc()
    print(failure, flush=True)
    args.output.write_text(json.dumps({"passed": False, "error": failure, "runs": results}, indent=2))
    raise
finally:
    full_teardown(app=app)
    app.close(exit_code=0 if passed else 1)
