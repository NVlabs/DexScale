"""Missing local parents participate in the same pre-load vote as recovery lookups."""
from unittest.mock import Mock

import pytest

from dex_scale.learners.dex_rl import DexRLLearner


@pytest.mark.parametrize("peer_error", [None, "checkpoint missing on peer"])
def test_parent_presence_uses_the_active_collective_context(tmp_path, peer_error):
    path = tmp_path / "parent.pth"
    path.write_bytes(b"checkpoint")
    learner = DexRLLearner({"task": "Ant", "checkpoint": str(path)})
    context = Mock()
    context.all_gather_object.side_effect = lambda vote: [vote, (peer_error, str(path))]
    learner.collective_context = context
    if peer_error:
        with pytest.raises(RuntimeError, match="checkpoint missing on peer"):
            learner._resume_spec()
    else:
        assert learner._resume_spec() == str(path)
    context.all_gather_object.assert_called_once()


def test_missing_parent_is_voted_before_loading(tmp_path):
    learner = DexRLLearner({"task": "Ant", "checkpoint": str(tmp_path / "missing")})
    context = Mock()
    context.all_gather_object.side_effect = lambda vote: [vote, (None, learner.config["checkpoint"])]
    learner.collective_context = context
    with pytest.raises(RuntimeError, match="not found on this learner rank"):
        learner._resume_spec()
    assert "not found" in context.all_gather_object.call_args.args[0][0]
