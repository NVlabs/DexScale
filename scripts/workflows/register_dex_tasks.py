"""
Setup script to import Dex custom tasks (for dex_rl).

Registers the Kuka-Allegro lift program tasks (Dextrah-KukaAllegro-Pose-Lift-Program and its
distillation variants) in the gym registry.

Usage:
    python run_single_task_orchestrator.py \\
        --task Dextrah-KukaAllegro-Pose-Lift-Program \\
        --rollout_setup_script scripts/workflows/register_dex_tasks.py \\
        ...
"""

import sys
import os

print("[Setup] Importing Dex custom tasks...")
print(f"[Setup] Python: {sys.executable}")
print(f"[Setup] PID: {os.getpid()}")

# Raise loudly on ImportError instead of swallowing it. The whole point
# of this script is to register Dextrah's gym entry points; if dextrah
# isn't importable, every downstream step that depends on the task
# being registered will fail with a confusing ``NameNotFound`` from
# gym.spec. Surfacing the real cause (the missing dependency) here
# saves a chase down ``register_task`` → ``configs`` → ``gym.spec``.
#
# If you hit this on an OSMO node, check that your experiment config
# declares ``deps=[Dep(path="dex", ...), ...]`` — without
# it, ``dex_scale setup`` never installs dextrah on the remote and
# this import will always fail.
try:
    import dextrah.envs.kuka_allegro.lift.gym_setup
except ImportError as e:
    raise ImportError(
        f"Could not import dextrah.envs.kuka_allegro.lift.gym_setup: {e}. "
        f"This script's only job is to register the Dex gym "
        f"entry points; failing fast so the downstream task lookup "
        f"doesn't surface a misleading NameNotFound. Check that your "
        f"ExperimentConfig declares "
        f"deps=[Dep(path='dex', ...), ...]. "
        f"sys.path[:5]={sys.path[:5]!r}"
    ) from e
print("[Setup] ✓ Imported dextrah.envs.kuka_allegro.lift.gym_setup")
print("[Setup] Dex tasks setup complete!")
