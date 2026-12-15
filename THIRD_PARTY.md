# Third-party source and dependencies

`patches/isaaclab-stage-reuse.patch` contains modified Isaac Lab source and context
under BSD-3-Clause at the revision recorded in
`patches/isaaclab-stage-reuse.json`. Its copyright, source and NVIDIA modifications
are identified in `NOTICE`; the license is retained in `licenses/isaaclab/LICENSE`.
These terms are separate from the root NVIDIA license governing DexScale code.

The Python dependencies declared in `pyproject.toml` are installed separately.
Simulator and task dependencies are described in the README installation steps;
robot assets and model checkpoints are not bundled with this software.
