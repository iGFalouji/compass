"""Four termination conditions for each agent.

References: outlines_2.tex §2.2 (q_i(t)).
"""

from __future__ import annotations

from env.agent import Agent
from env.grid import Grid
from utils.config import AgentStatus


def check_success(agent: Agent) -> bool:
    """Condition 1: agent reached its goal cell."""
    return agent.position == agent.goal


def check_crash_obstacle(agent: Agent, grid: Grid) -> bool:
    """Condition 2a: agent is on an obstacle cell."""
    r, c = agent.position
    return not grid.is_free(r, c)


def check_crash_agent(agent: Agent, all_agents: list[Agent]) -> bool:
    """Condition 2b: agent occupies the same cell as another active agent."""
    for other in all_agents:
        if other.agent_id == agent.agent_id:
            continue
        if other.status in (AgentStatus.ACTIVE, AgentStatus.SUCCESS):
            if other.position == agent.position:
                return True
    return False


def check_stuck(agent: Agent, patience: int) -> bool:
    """Condition 3: last `patience` actions are all 'stay'."""
    if len(agent.action_history) < patience:
        return False
    return all(a == "stay" for a in agent.action_history[-patience:])


def check_horizon(step: int, horizon: int) -> bool:
    """Condition 4: episode horizon reached."""
    return step >= horizon


def evaluate_termination(
    agent: Agent,
    all_agents: list[Agent],
    grid: Grid,
    step: int,
    horizon: int,
    stuck_patience: int,
) -> AgentStatus:
    """Evaluate all four conditions in priority order. Returns new status.

    Priority: success > crash > stuck > horizon > active (no change).
    """
    if not agent.is_active:
        return agent.status

    if check_success(agent):
        return AgentStatus.SUCCESS

    if check_crash_obstacle(agent, grid) or check_crash_agent(agent, all_agents):
        return AgentStatus.CRASH

    if check_stuck(agent, stuck_patience):
        return AgentStatus.STUCK

    if check_horizon(step, horizon):
        return AgentStatus.STUCK  # horizon exhaustion counted as stuck

    return AgentStatus.ACTIVE
