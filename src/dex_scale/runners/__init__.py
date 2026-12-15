# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# This work is made available under the NVIDIA License. See the LICENSE file in the
# repository root for its terms.

"""Process entry points that DexScale starts for itself.

Each module here is launched as ``python -m dex_scale.runners.<name>`` by the
dex_server (orchestrators), the orchestrator (learner), the worker pool
(workers) or the ``dex_scale`` CLI (``serve``, ``rollout``). They are not
user-facing commands; use ``dex_scale --help`` for those.
"""
