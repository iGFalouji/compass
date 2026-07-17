"""COMPASS PettingZoo ParallelEnv — the central simulation controller.

Goal
----
Orchestrate the complete per-step execution pipeline for all agents in
a deterministic, reproducible episode.  Wraps the grid environment,
agent state, communication, fusion, planning, and termination modules
into a single PettingZoo-compatible ParallelEnv interface.

Per-Step Pipeline
-----------------
1. Sense        sensors.sense_local()  + sensors.sense_agents()
2. Trust update hungarian.match_detections() → trust.update_trust()
3. Trust decay  trust.decay_trust() on all agents
4. Receive      channel.deliver_messages()  (Regime A or B)
5. Reputation   trust.compute_reputation()  (Regime B only)
6. Fuse         aggregation.fuse_belief()   per aggregation mode
7. Plan         planner.astar()             per active agent
8. COLREG       colreg.resolve_colreg()     conflict resolution
9. Act          movement.execute_moves()    simultaneous execution
10. Terminate   termination.evaluate_termination() per agent

Classes
-------
CompassEnv(ParallelEnv)
    __init__(cfg, spec)  — initialise from CompassConfig + EpisodeSpec.
    reset()              — seed-deterministic reset; returns (obs, infos).
    step(actions=None)   — execute one pipeline cycle; returns PettingZoo
                           5-tuple (obs, rewards, terms, truncs, infos).
                           When actions=None, autonomous A* planning is used.
    Properties: possible_agents, all_agents, is_done, step_count,
                total_messages, get_grid().

References
----------
outlines_2.tex §2 (agent model), §3 (comms), §4 (fusion), §6 (experiment).
PettingZoo ParallelEnv API: https://pettingzoo.farama.org/api/parallel/
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
from pettingzoo import ParallelEnv
from gymnasium import spaces

from env.grid import Grid, CELL_OBSTACLE
from env.agent import Agent, create_agents_from_scenario, DIRECTION_NAMES
from env.termination import evaluate_termination
from sim.sensors import sense_local, sense_agents
from sim.movement import execute_moves
from comms.channel import deliver_messages, count_messages_sent
from comms.trust import update_trust, decay_trust, compute_reputation
from fusion.aggregation import (
    fuse_belief, fuse_neighbour_state, update_belief_history, update_local_history,
    AggregationMode,
)
from fusion.hungarian import match_detections, match_position_sets
from planner.astar import _build_obstacle_set
from planner.sa_star import solve_step
from planner.colreg import resolve_colreg
from planner.cbs_oracle import solve_episode_with_timing
from utils.config import CompassConfig, AgentStatus
from utils.seeds import EpisodeSpec, _derive_child_seed, _make_episode_seed


def _expand_composition(
    template: dict[str, float],
    fleet_size: int,
    rng: np.random.Generator,
    randomise_slots: bool,
) -> list[str]:
    """Sample one archetype per fleet slot from a probability distribution.

    ``template`` maps archetype ids to (non-negative) probabilities;
    they are renormalised internally so callers don't have to.  For
    each of the ``fleet_size`` slots an archetype is drawn independently
    using ``rng`` — keep ``rng`` deterministic across replays so the
    realised composition is reproducible from the episode seed.

    ``randomise_slots`` is retained for signature compatibility but is a
    no-op: probabilistic sampling already produces an unordered slot
    sequence for every scenario.
    """
    del randomise_slots  # see docstring
    if fleet_size <= 0:
        return []
    archetypes = list(template.keys())
    weights = np.array([float(template[a]) for a in archetypes], dtype=float)
    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError("Composition probabilities sum to 0; cannot sample agents")
    probs = weights / total
    indices = rng.choice(len(archetypes), size=fleet_size, p=probs)
    return [archetypes[int(i)] for i in indices]


class CompassEnv(ParallelEnv):
    """Multi-agent cooperative perception environment.

    Each step executes the full pipeline for all agents simultaneously.
    The environment is driven by an EpisodeSpec that fixes the random
    seed, scenario, regime, aggregation mode, fleet size, and TTL.
    """

    metadata = {"name": "compass_v1", "render_modes": ["human"]}

    def __init__(self, cfg: CompassConfig, spec: EpisodeSpec):
        self.cfg = cfg
        self.spec = spec

        # Derived config shortcuts
        self.grid_size = cfg.environment.grid_size
        self.horizon = cfg.environment.episode_horizon
        self.stuck_patience = cfg.termination.stuck_patience
        self.reverse_penalty = cfg.planner.reverse_penalty_factor
        self.regime = spec.regime if spec.regime in ("A", "B") else "A"
        self.is_oracle = (spec.architecture == "cbs" or spec.aggregation in {"ORACLE", "CBS"})
        self.agg_mode = AggregationMode.SELF if self.is_oracle else AggregationMode(spec.aggregation)
        self.ttl_payload = spec.ttl_payload if spec.ttl_payload > 0 else 1
        self.ttl_tm = cfg.communication.ttl_tm
        if self.regime == "A" and self.agg_mode == AggregationMode.REPUTATION:
            raise ValueError("Regime A supports SELF/SELF_OCCLUDED/UMEAN/TRUST only")

        # Scenario
        self.scenario_key = spec.scenario_key
        scen_cfg = cfg.scenarios[self.scenario_key]
        self.scenario_template = scen_cfg.composition
        self.sigma_override = scen_cfg.sigma_override

        # Will be set in reset()
        self.grid: Optional[Grid] = None
        self._agents: list[Agent] = []
        self.step_count: int = 0
        self._rng: Optional[np.random.Generator] = None
        self._prev_detections: dict[int, list] = {}
        self._total_messages: int = 0
        # Conflict pairs detected this step — exposed to renderer
        self.last_conflict_pairs: list[tuple[int, int]] = []
        # Planned vs. resolved per-agent actions this step (populated in step())
        self.last_planned_actions: dict[int, str] = {}
        self.last_resolved_actions: dict[int, str] = {}
        # Oracle: precomputed CBS/A* plans (populated in reset() when is_oracle=True)
        self._oracle_plans: dict[int, list[str]] = {}
        self._oracle_planning_time_s: float = 0.0
        self._oracle_infeasible: bool = False

        # PettingZoo interface
        n = spec.fleet_size
        self.possible_agents = [f"agent_{i}" for i in range(n)]
        self.agents = list(self.possible_agents)

    # ── PettingZoo interface ───────────────────────────────────────────────

    def observation_space(self, agent: str) -> spaces.Space:
        n = self.grid_size
        return spaces.Dict({
            "position": spaces.MultiDiscrete([n, n]),
            "goal": spaces.MultiDiscrete([n, n]),
            "belief_map_size": spaces.Discrete(n * n + 1),
        })

    def action_space(self, agent: str) -> spaces.Space:
        return spaces.Discrete(9)  # 8 directions + stay

    # ── Reset ──────────────────────────────────────────────────────────────

    def reset(
        self, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        # ── World RNG: grid + composition + placements ─────────────────────
        # Seeded only from (experiment, seed_index) so that every condition
        # that shares the same seed_index sees an identical map and agent
        # placements, regardless of sigma, aggregation mode, TTL, or N.
        # Three independent child streams prevent fleet-size-dependent
        # RNG consumption from polluting the grid or position draws.
        world_seed = self.spec.seed  # = _make_seed(experiment, seed_index)
        grid_rng = np.random.default_rng(
            _derive_child_seed(world_seed, "grid")
        )
        comp_rng = np.random.default_rng(
            _derive_child_seed(world_seed, f"comp|{self.spec.fleet_size}")
        )
        pos_rng = np.random.default_rng(
            _derive_child_seed(world_seed, f"pos|{self.spec.fleet_size}")
        )

        # ── Episode RNG: sigma draws + in-episode sensing noise ────────────
        # Reproducible for (experiment, sigma, fleet_size, seed_index).
        # Aggregation mode and TTL are excluded so mode/TTL comparisons
        # share identical noise realisations.
        ep_seed = _make_episode_seed(
            self.spec.experiment, self.spec.sigma,
            self.spec.fleet_size, self.spec.seed_index,
        )
        self._rng = np.random.default_rng(seed if seed is not None else ep_seed)

        # Generate grid
        self.grid = Grid(
            self.grid_size,
            self.cfg.environment.obstacle_density,
            grid_rng,
        )

        randomise_slots = self.spec.experiment in {"E3", "E4"}
        self.scenario_composition = _expand_composition(
            self.scenario_template,
            self.spec.fleet_size,
            comp_rng,
            randomise_slots=randomise_slots,
        )
        n_agents = len(self.scenario_composition)
        starts = self.grid.sample_positions(n_agents, pos_rng)
        goals = self.grid.sample_positions(n_agents, pos_rng)

        # Ensure starts/goals are on free cells
        for pos in starts + goals:
            self.grid.clear_cell(*pos)

        self._agents = create_agents_from_scenario(
            self.scenario_composition,
            self.cfg.archetypes,
            starts, goals,
            self.sigma_override,
        )
        # sigma semantics (``EpisodeSpec.sigma_assignment`` from YAML ``SigmaMatrix``):
        # - ``fixed``  — every agent uses ``spec.sigma`` (same value).
        # - ``sample`` — each agent draws sigma_i ~ Uniform(0, spec.sigma).
        if not self.is_oracle:
            if self.spec.sigma_assignment == "fixed":
                for agent in self._agents:
                    agent.sigma = float(self.spec.sigma)
            else:
                if self.spec.sigma <= 0:
                    for agent in self._agents:
                        agent.sigma = 0.0
                else:
                    for agent in self._agents:
                        agent.sigma = float(self._rng.uniform(0.0, float(self.spec.sigma)))

        # Init trust maps
        all_ids = [a.agent_id for a in self._agents]
        for a in self._agents:
            a.init_trust(all_ids, self.cfg.trust.neutral_prior)

        self.step_count = 0
        self._prev_detections = {a.agent_id: [] for a in self._agents}
        self._total_messages = 0
        self.last_conflict_pairs = []
        self.last_planned_actions = {}
        self.last_resolved_actions = {}
        self.agents = list(self.possible_agents)
        self._oracle_planning_time_s = 0.0
        self._oracle_infeasible = False

        # ── Oracle: precompute full-information CBS plans ──────────────────
        if self.is_oracle:
            self._oracle_plans = self._compute_oracle_plans()

        obs = self._build_observations()
        infos = {name: {} for name in self.agents}
        return obs, infos

    # ── Step ───────────────────────────────────────────────────────────────

    def step(
        self, actions: Optional[dict[str, int]] = None
    ) -> tuple[dict, dict, dict, dict, dict]:
        """Execute one full step: Sense → Receive → Fuse → Broadcast → Plan → Act.

        If *actions* is None, the environment plans autonomously via A*.
        If *actions* is provided, it maps agent names → action indices (0..8).
        """
        self.step_count += 1

        # ── Oracle fast-path ──────────────────────────────────────────────
        if self.is_oracle:
            return self._step_oracle()

        # ── 1. SENSE ──────────────────────────────────────────────────────
        local_perceptions: dict[int, dict] = {}
        agent_detections: dict[int, list] = {}
        for agent in self._agents:
            if not agent.is_active:
                continue
            local_perceptions[agent.agent_id] = sense_local(
                agent, self.grid, self._rng
            )
            agent_detections[agent.agent_id] = sense_agents(
                agent, self._agents, self.grid, self._rng
            )
            update_local_history(agent, local_perceptions[agent.agent_id])
            local_full: dict[tuple[int, int], float] = dict(local_perceptions[agent.agent_id])
            for _, det_pos in agent_detections[agent.agent_id]:
                local_full[det_pos] = 1.0
            agent.current_local_perception = local_full

        # ── 2. RECEIVE (communication) ────────────────────────────────────
        # Spec §3.5: messages are received BEFORE trust is updated — the
        # trust signal comes from comparing a sender j's self-report (and
        # reported object positions) against agent i's own detection of j.
        received = deliver_messages(
            self._agents, self.regime, self.ttl_payload,
            self.ttl_tm, rng=self._rng,
            grid_size=self.grid_size,
        )
        self._total_messages += count_messages_sent(self._agents, received)

        # ── 3. OBJECT ASSOCIATION + TRUST UPDATE (spec §2.5, §2.7, §3.5) ──
        # For every inbound message m from sender j:
        #   (a) Primary signal: i's own detection of j vs j's self-report
        #       pos_noisy.  This is the error used to update TM_i^j.
        #   (b) Secondary: Hungarian match of i's detected dynamic-agent
        #       cells vs j's payload cells with value ≥ 0.5, producing
        #       additional error samples for the same (i, j) pair.
        delta_max = self.cfg.hungarian.delta_max_cells
        for receiver in self._agents:
            if not receiver.is_active:
                continue
            rid = receiver.agent_id
            inbox = received.get(rid, [])
            my_dets = agent_detections.get(rid, [])
            my_positions_by_id: dict[int, tuple[int, int]] = {
                other_id: pos for other_id, pos in my_dets
            }
            my_positions_list: list[tuple[int, int]] = [
                pos for _, pos in my_dets
            ]

            errors_by_sender: dict[int, list[float]] = {}
            for msg in inbox:
                j = msg.sender_id
                # (a) Primary: if i detects j, compare to j's self-report.
                if j in my_positions_by_id:
                    ip = my_positions_by_id[j]
                    jp = msg.pos_noisy
                    err = float(np.hypot(ip[0] - jp[0], ip[1] - jp[1]))
                    errors_by_sender.setdefault(j, []).append(err)
                # (b) Secondary: Hungarian over dynamic-object cells.
                reported_positions = [
                    cell for cell, v in msg.payload.items() if v >= 0.5
                ]
                if my_positions_list and reported_positions:
                    matches = match_position_sets(
                        my_positions_list, reported_positions, delta_max,
                    )
                    for _, _, err_d in matches:
                        errors_by_sender.setdefault(j, []).append(float(err_d))

            for j, errs in errors_by_sender.items():
                avg_err = float(sum(errs) / max(1, len(errs)))
                update_trust(receiver, j, avg_err, self.cfg.trust)

            self._prev_detections[rid] = my_dets

        # ── 4. TRUST DECAY ────────────────────────────────────────────────
        for agent in self._agents:
            if agent.is_active:
                decay_trust(agent, self.cfg.trust.neutral_prior)

        # ── 5. REPUTATION (Regime B) ──────────────────────────────────────
        # Spec §2.6: RP_i^k uses only neighbours N_i(t) = {j : dist ≤ Cr_i}.
        if self.regime == "B":
            from comms.channel import _in_comms_range  # local import
            for agent in self._agents:
                if not agent.is_active:
                    continue
                neighbours = [
                    other for other in self._agents
                    if other.agent_id != agent.agent_id
                    and other.is_active
                    and _in_comms_range(agent, other)
                ]
                compute_reputation(
                    agent, neighbours, self.cfg.trust.neutral_prior
                )

        # ── 6. FUSE (occupancy + neighbour state §4.5) ────────────────────
        for agent in self._agents:
            if not agent.is_active:
                continue
            aid = agent.agent_id
            belief = fuse_belief(
                agent,
                agent.current_local_perception,
                received.get(aid, []),
                self.agg_mode,
            )
            neighbour_state = fuse_neighbour_state(
                agent,
                agent_detections.get(aid, []),
                received.get(aid, []),
                self.agg_mode,
            )
            # Augment B_i with fused neighbour positions so SA* plans
            # around vessels that i has not directly detected yet (§4.5).
            for _, ns in neighbour_state.items():
                pos = ns["position"]
                if 0 <= pos[0] < self.grid.size and 0 <= pos[1] < self.grid.size:
                    belief[pos] = 1.0
            agent.belief_map = belief
            agent.fused_neighbours = neighbour_state
            # B^so_i(t): static-occupancy layer of B_i(t) for BH_i.
            # Exclude detected dynamic-agent positions (spec §3.3:
            # "Dynamic obstacles are not stored in LH_i or BH_i").
            # Do NOT restrict to FoV — in Regime B the fused belief may
            # contain static obstacles from received B_j payloads outside
            # the agent's own sensing cone and those must be retained.
            detected_dynamic = {
                det_pos for _, det_pos in agent_detections.get(aid, [])
            }
            static_belief = {
                k: v for k, v in belief.items()
                if k not in detected_dynamic
            }
            update_belief_history(agent, static_belief)

        # ── 7. PLAN (A*) + COLREG ────────────────────────────────────────
        if actions is not None:
            # External actions provided (for RL or oracle)
            planned: dict[int, str] = {}
            for agent in self._agents:
                name = f"agent_{agent.agent_id}"
                if name in actions and agent.is_active:
                    planned[agent.agent_id] = DIRECTION_NAMES[actions[name]]
                else:
                    planned[agent.agent_id] = "stay"
        else:
            # Autonomous A* planning on belief map — no ground-truth leak (spec §2.3)
            # Per §2.3: Regime A uses L_i(t) + LH_i(t); Regime B uses B_i(t) + BH_i(t)
            # Inactive (crashed/succeeded) agents are detectable via sense_agents(),
            # so no ground-truth occupied_set is needed here.
            planned = {}
            for agent in self._agents:
                if not agent.is_active:
                    planned[agent.agent_id] = "stay"
                    continue
                # Build perceived obstacles from belief map + history
                if self.regime == "A":
                    history = agent.local_history
                else:
                    history = agent.belief_history
                planner_map = (
                    agent.current_local_perception
                    if self.regime == "A"
                    else agent.belief_map
                )
                belief_obstacles = _build_obstacle_set(planner_map, history)
                path, step_time_s = solve_step(
                    grid_size=self.grid_size,
                    start=agent.position,
                    goal=agent.goal,
                    belief_obstacles=belief_obstacles,
                    occupied=None,  # no ground-truth leak
                    prev_move=agent.prev_move,
                    reverse_penalty=self.reverse_penalty,
                )
                agent.planner_times.append(step_time_s)
                planned[agent.agent_id] = path[0] if path else "stay"

        # COLREG resolution — also capture conflict pairs for visualisation
        resolved, self.last_conflict_pairs = resolve_colreg(
            self._agents, planned, self.grid_size, return_conflicts=True
        )
        self.last_planned_actions = dict(planned)
        self.last_resolved_actions = dict(resolved)

        # ── 8. ACT (movement + collision) ─────────────────────────────────
        execute_moves(self._agents, resolved, self.grid)

        # ── 9. TERMINATION ────────────────────────────────────────────────
        for agent in self._agents:
            if not agent.is_active:
                continue
            new_status = evaluate_termination(
                agent, self._agents, self.grid,
                self.step_count, self.horizon, self.stuck_patience,
            )
            if new_status != AgentStatus.ACTIVE:
                agent.status = new_status
                agent.termination_step = self.step_count

        # ── Build return values ───────────────────────────────────────────
        obs = self._build_observations()
        rewards = {f"agent_{a.agent_id}": self._reward(a) for a in self._agents}
        terms = {f"agent_{a.agent_id}": a.status == AgentStatus.SUCCESS for a in self._agents}
        truncs = {
            f"agent_{a.agent_id}": a.status in (AgentStatus.CRASH, AgentStatus.STUCK)
            for a in self._agents
        }
        infos = {
            f"agent_{a.agent_id}": {
                "status": a.status.value,
                "position": a.position,
                "goal": a.goal,
                "step": self.step_count,
            }
            for a in self._agents
        }

        # Remove terminated agents from active list
        self.agents = [
            f"agent_{a.agent_id}" for a in self._agents if a.is_active
        ]

        return obs, rewards, terms, truncs, infos

    # ── Helpers ────────────────────────────────────────────────────────────

    def _compute_oracle_plans(self) -> dict[int, list[str]]:
        """Compute CBS plans for all agents (oracle mode only).

        Noise semantics (§5.2, owner-updated 2026-04-24):
        The centralised control room is assumed to have *trusted* sea
        charts.  Static obstacles are therefore **never** corrupted.
        Only **dynamic agent positions** are perturbed by per-axis
        uniform integer noise ``U[-σ_int, +σ_int]``
        (σ_int = round(oracle_noise)) at planning time, clamped to
        grid bounds; if a perturbed cell lands on an obstacle we fall
        back to the true position.  CBS then computes the joint plan on
        this noisy snapshot while execution occurs on the true state —
        modelling imperfect AIS/radar fleet tracking without chart
        corruption.

        Returns dict mapping agent_id → list[action_str].
        """
        sigma = self.spec.oracle_noise
        planning_grid = self.grid
        planning_agents = self._agents          # default: use real agents

        if sigma > 0.0 and self._rng is not None:
            # Static obstacles are assumed known by central control and are not corrupted.
            # Dynamic agent positions get U[-sigma_int, +sigma_int] uniform integer noise.
            n = self.grid_size
            sigma_int = int(round(sigma))
            import types

            proxy_agents: list = []
            for a in self._agents:
                if sigma_int > 0:
                    pr = a.position[0] + int(self._rng.integers(-sigma_int, sigma_int + 1))
                    pc = a.position[1] + int(self._rng.integers(-sigma_int, sigma_int + 1))
                else:
                    pr, pc = a.position
                pr = max(0, min(n - 1, pr))
                pc = max(0, min(n - 1, pc))
                # Ensure noisy start is free on the true map
                if self.grid.cells[pr, pc] == CELL_OBSTACLE:
                    pr, pc = a.position          # fall back to true pos
                proxy = types.SimpleNamespace(
                    agent_id=a.agent_id,
                    position=(pr, pc),
                    goal=a.goal,
                )
                proxy_agents.append(proxy)

            planning_grid = self.grid
            planning_agents = proxy_agents

        plans, planning_time_s, infeasible = solve_episode_with_timing(
            planning_grid,
            planning_agents,
            timeout_s=self.cfg.oracle.timeout_s,
        )
        self._oracle_planning_time_s = planning_time_s
        self._oracle_infeasible = infeasible
        if plans is not None and not infeasible:
            return plans

        # CBS fallback: independent A* on the noisy grid
        obstacles: set[tuple[int, int]] = {
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if planning_grid.cells[r, c] == CELL_OBSTACLE
        }
        fallback: dict[int, list[str]] = {}
        for a in planning_agents:
            path, _ = solve_step(
                grid_size=self.grid_size,
                start=a.position,
                goal=a.goal,
                belief_obstacles=obstacles,
                occupied=None,
            )
            fallback[a.agent_id] = path if path else ["stay"]
        return fallback

    def _step_oracle(self) -> tuple[dict, dict, dict, dict, dict]:
        """Oracle step: execute pre-computed CBS plan, skip sensing/fusion.

        CBS guarantees conflict-free plans, so COLREG is also bypassed.
        Termination checks still run as normal.
        """
        oracle_idx = self.step_count - 1  # step_count already incremented by caller
        planned: dict[int, str] = {}
        for agent in self._agents:
            if not agent.is_active:
                planned[agent.agent_id] = "stay"
                continue
            plan = self._oracle_plans.get(agent.agent_id, [])
            planned[agent.agent_id] = plan[oracle_idx] if oracle_idx < len(plan) else "stay"

        self.last_planned_actions = dict(planned)
        self.last_resolved_actions = dict(planned)
        self.last_conflict_pairs = []
        execute_moves(self._agents, planned, self.grid)

        # Termination
        for agent in self._agents:
            if not agent.is_active:
                continue
            new_status = evaluate_termination(
                agent, self._agents, self.grid,
                self.step_count, self.horizon, self.stuck_patience,
            )
            if new_status != AgentStatus.ACTIVE:
                agent.status = new_status
                agent.termination_step = self.step_count

        obs = self._build_observations()
        rewards = {f"agent_{a.agent_id}": self._reward(a) for a in self._agents}
        terms = {f"agent_{a.agent_id}": a.status == AgentStatus.SUCCESS for a in self._agents}
        truncs = {
            f"agent_{a.agent_id}": a.status in (AgentStatus.CRASH, AgentStatus.STUCK)
            for a in self._agents
        }
        infos = {
            f"agent_{a.agent_id}": {
                "status": a.status.value,
                "position": a.position,
                "goal": a.goal,
                "step": self.step_count,
            }
            for a in self._agents
        }
        self.agents = [
            f"agent_{a.agent_id}" for a in self._agents if a.is_active
        ]
        return obs, rewards, terms, truncs, infos

    def _build_observations(self) -> dict[str, dict]:
        obs = {}
        for agent in self._agents:
            name = f"agent_{agent.agent_id}"
            obs[name] = {
                "position": np.array(agent.position, dtype=np.int32),
                "heading": agent.heading,
                "goal": np.array(agent.goal, dtype=np.int32),
                "status": agent.status.value,
                "belief_map": dict(agent.belief_map),
                "trust_map": dict(agent.trust_map),
            }
        return obs

    @staticmethod
    def _reward(agent: Agent) -> float:
        if agent.status == AgentStatus.SUCCESS:
            return 1.0
        elif agent.status == AgentStatus.CRASH:
            return -1.0
        elif agent.status == AgentStatus.STUCK:
            return -0.5
        return 0.0

    # ── Accessors for metrics ──────────────────────────────────────────────

    @property
    def all_agents(self) -> list[Agent]:
        return self._agents

    @property
    def total_messages(self) -> int:
        return self._total_messages

    @property
    def oracle_planning_time_s(self) -> float:
        return self._oracle_planning_time_s

    @property
    def oracle_infeasible(self) -> bool:
        return self._oracle_infeasible

    @property
    def is_done(self) -> bool:
        return all(not a.is_active for a in self._agents)

    def get_grid(self) -> Grid:
        return self.grid
