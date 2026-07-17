from types import SimpleNamespace

from fusion.aggregation import fuse_belief
from utils.config import AggregationMode


def _agent():
    return SimpleNamespace(agent_id=0, trust_map={0: 1.0, 1: 0.5}, reputation_map={1: 0.2})


def test_fusion_umean_and_trust_and_rep():
    agent = _agent()
    local = {(0, 0): 1.0}
    msg = SimpleNamespace(sender_id=1, payload={(0, 0): 0.0}, provenance={1})
    b_umean = fuse_belief(agent, local, [msg], AggregationMode.UMEAN)
    b_trust = fuse_belief(agent, local, [msg], AggregationMode.TRUST)
    b_rep = fuse_belief(agent, local, [msg], AggregationMode.REPUTATION)
    assert 0.0 <= b_umean[(0, 0)] <= 1.0
    assert 0.0 <= b_trust[(0, 0)] <= 1.0
    assert 0.0 <= b_rep[(0, 0)] <= 1.0
