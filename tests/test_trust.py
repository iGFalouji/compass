from types import SimpleNamespace

from comms.trust import decay_trust, update_trust
from utils.config import TrustConfig


def test_trust_decay_and_bounds():
    agent = SimpleNamespace(agent_id=0, mc_steps=20, trust_map={0: 1.0, 1: 0.9})
    decay_trust(agent)
    assert 0.5 <= agent.trust_map[1] <= 0.9

    cfg = TrustConfig()
    update_trust(agent, 1, position_error=100.0, cfg=cfg)
    assert 0.0 <= agent.trust_map[1] <= 1.0
