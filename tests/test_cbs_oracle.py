from planner.cbs_oracle import solve_episode_with_timing
import numpy as np


class _Grid:
    size = 5
    cells = np.zeros((5, 5), dtype=np.int8)


class _A:
    def __init__(self, aid, pos, goal):
        self.agent_id = aid
        self.position = pos
        self.goal = goal


def test_cbs_oracle_returns_timing_or_timeout():
    grid = _Grid()
    agents = [_A(0, (0, 0), (0, 4)), _A(1, (0, 4), (0, 0))]
    _, t, infeasible = solve_episode_with_timing(grid, agents, timeout_s=1.0)
    assert t >= 0.0
    assert isinstance(infeasible, bool)
