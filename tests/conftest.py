import os

import pytest

# The suite shares its host with other concurrent suites, and torch, OpenMP and the BLAS
# libraries size their thread pools to every core of it by default. Cap them here, before
# NumPy or Torch is first imported, so spawned workers inherit the cap. Variables the
# environment already sets (CI's) are kept; DEX_TEST_THREADS raises the cap.
_TEST_THREADS = int(os.environ.get("DEX_TEST_THREADS", "4"))
if _TEST_THREADS < 1:
    raise ValueError(f"DEX_TEST_THREADS must be a positive thread count, got {_TEST_THREADS}")
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_name, str(_TEST_THREADS))

import torch  # noqa: E402 -- after the cap: the BLAS libraries read it when they load

torch.set_num_threads(_TEST_THREADS)
torch.set_num_interop_threads(_TEST_THREADS)

# Exclude the env-close memory-leak probe from pytest collection: it is a
# standalone script (argv parsed and AppLauncher booted at module import,
# launched via tests/run_env_close_memory_leak.sh), so collecting it aborts
# the whole session with an argparse SystemExit before any test runs.
collect_ignore = ["test_env_close_memory_leak.py"]


@pytest.fixture
def make_setup_stub():
    """A ``SimpleNamespace`` that ``Learner.setup(stub)`` can drive end to end.

    Every collaborator setup() touches has a no-op default here; a test overrides
    only what it observes. The fleet startup phase is the null object (barrier off),
    the same thing setup() installs when nothing turns the barrier on.
    """
    from types import SimpleNamespace
    from dex_scale.lifecycle.startup_phase import NullStartupPhase

    def _make(**overrides):
        base = dict(
            _session=None, config={}, local_rank=0, local_world_size=1, rank=0, world_size=1,
            distributed=False, device="cpu", storage=None, policy_manager=None, env_info=None, _hooks=[],
            _startup=NullStartupPhase(),
            load_algorithm_config=lambda: {}, connection_config=lambda: {},
            _apply_config_overrides=lambda: None, _discover_env_info=lambda: {}, _print_env_info=lambda: None,
            create_policy=lambda env_info: None, create_storage=lambda env_info: None,
            _on_buffer_ready=lambda: None, get_networks_for_sharing=lambda: None,
            _seed_extras=lambda env_info: None, _init_distributed=lambda: None,
            _dispatch_hooks_setup_complete=lambda: None,
        )
        base.update(overrides)
        stub = SimpleNamespace(**base)
        # setup() asks the learner for its resume spec; the stub answers with its configured checkpoint.
        if "_resume_spec" not in overrides:
            stub._resume_spec = lambda: stub.config.get("checkpoint")
        return stub

    return _make
