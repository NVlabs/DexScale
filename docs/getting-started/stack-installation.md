# Install the stack

Choose the machine's role before installing packages. **DexRL trains a policy;
DexScale adds independently managed workers, learners and experiment control.**
Both use the simulator environment selected by your workspace.

## Choose an installation path

| Starting point | Install | Continue with |
| --- | --- | --- |
| New GPU development machine | The standalone simulator and package environment | [Create a workspace](#create-a-workspace), then the package checks below |
| Working Isaac Lab environment; local training | DexRL (including its `neural_blocks` package), plus the task's dependencies | [DexRL installation](/dex-rl/installation.md) |
| Working local training; persistent/distributed execution | DexScale and its compatible native Isaac Lab patch | [DexScale runtime installation](/dex-scale/getting-started/installation.md) |
| Laptop or login node controlling an existing GPU server | DexScale's CLI and declared package dependencies | [Remote client setup](/dex-scale/getting-started/installation.md#control-a-remote-server) |

A local first experiment can use one GPU machine for both the control and runtime
roles. A remote client does not start Isaac Sim; the server must have the complete
runtime. DexScale currently declares Torch as a package dependency even for the
client role.

## Create a workspace

Follow the [standalone installation instructions](../../README.md#installation)
to create a Python environment, install the pinned Isaac Sim and Isaac Lab runtime,
clone DexRL and DexScale from GitHub, and apply the native Isaac Lab patch.
For Dex robot tasks, use the optional Dex installation section in the same guide.
Keep the environment active when installing packages and running commands.

Follow the [native-patch instructions](/dex-scale/getting-started/installation.md#apply-the-native-isaac-lab-patch)
before starting persistent workers; a simulator installation alone is insufficient.

## Know which layer you are installing

| Layer | What it provides | Where to verify it |
| --- | --- | --- |
| Driver, CUDA-enabled Torch, simulator | GPU execution, simulation and rendering dependencies | The selected workspace/image and simulator environment |
| Isaac Lab | Task/environment construction and simulation integration | The task runs in the active environment; the DexScale worker path also needs the recorded native patch |
| `neural_blocks` (bundled with DexRL) | Composable model blocks and `BlockGraph` used by DexRL policies | [DexRL installation](/dex-rl/installation.md#verify-imports-before-training) and [model configuration](/dex-rl/configuration.md) |
| DexRL → `dex_rl` | Learning algorithms, policies, replay rules, training and evaluation | [DexRL installation](/dex-rl/installation.md), then a local Ant run |
| DexScale → `dex_scale` | Worker service, shared storage, learners and experiment controls | [Runtime checks](/dex-scale/getting-started/installation.md#check-the-environment), then a distributed Ant run |
| Task-specific packages and assets | Robot/task registration, assets and optional model dependencies | The selected task's installation guide; Ant avoids Dextrah-specific assets |

The Python distribution names are `dex_rl` and `dexscale`;
DexRL includes the `neural_blocks` package. Their import names appear in the table. Editable installs point at checked-out
source. Run training commands from the checkout named by the tutorial, using
the same active interpreter that passed installation checks.

## Verify setup in stages

1. **Interpreter:** `python -c 'import sys; print(sys.executable)'` identifies
   the environment that will start the process.
2. **Package resolution:** use the import-location checks in the
   [DexRL installation guide](/dex-rl/installation.md#verify-imports-before-training).
   They should point to the intended workspace.
3. **GPU/runtime:** on GPU machines, check `nvidia-smi` and run
   `python -c 'import torch; print(torch.cuda.is_available())'` in the active
   environment; CUDA availability should be `True`. For persistent workers,
   complete the additional [DexScale runtime checks](/dex-scale/getting-started/installation.md#check-the-environment),
   including the native patch and loaded build.
4. **Training:** complete the [local Ant quickstart](/dex-rl/quickstart.md).
   If using DexScale, complete its [first experiment](/dex-scale/getting-started/first-run.md)
   to exercise environment discovery and shared-storage attachment.

| Failure occurs at | Resolve before proceeding |
| --- | --- |
| Clone or image access | Public GitHub clone access / image-registry access for the selected runtime |
| Package lookup | Active interpreter, editable paths and missing dependencies |
| Simulator startup | Compatible GPU/runtime dependencies and task assets |
| Worker readiness or learner attachment | Native patch, matching loaded builds and host-specific runtime configuration |
| Training or evaluation | Task schema, resolved algorithm/model config, checkpoint and batch geometry |

**Next:** [follow the learning path](/overview/learning-path.md#2-train-a-local-policy-with-dexrl)
or open the [cheat sheets](/overview/cheat-sheets.md) after setup is complete.
