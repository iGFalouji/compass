"""Visualise CompassEnv episodes with the grid renderer.

Goal
----
Interactive / headless entry-point that runs CompassEnv episodes and
produces annotated MP4 videos.  Supports single-episode mode and a
**triplet mode** (``--triplet``) that generates three matched videos
from the same seed / map / starts / goals / obstacles:

  1. Decentralised  (the regime + aggregation specified by the user)
  2. Oracle clean   (centralised, σ = 0)
  3. Oracle noisy   (centralised, σ = ``--oracle-noise``, default 1.0)

Usage
-----
    # Single episode (default)
    python src/run_visual_compass.py

    # Triplet — matched decentralised / oracle / oracle-noisy
    python src/run_visual_compass.py --triplet --scenario S4 --seed 7

    # Local Pygame window (requires display)
    python src/run_visual_compass.py --show

    # Remote web viewer on port 5000
    python src/run_visual_compass.py --web --port 5000

References
----------
sim/renderer.py (CompassRenderer), sim/web_renderer.py (CompassWebRenderer),
env/custom_environment.py (CompassEnv).
"""

from __future__ import annotations

import argparse
import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

from utils.config import load_config
from utils.seeds import EpisodeSpec
from env.custom_environment import CompassEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-22s  %(levelname)-7s  %(message)s",
)
logger = logging.getLogger(__name__)


def _build_spec(args, *, aggregation: str | None = None,
                oracle_noise: float = 0.0) -> EpisodeSpec:
    """Build an EpisodeSpec from CLI arguments.

    If *aggregation* is given it overrides the CLI value (used by triplet
    mode to switch between the user's aggregation and ORACLE).
    """
    arch = "cbs" if (aggregation or args.aggregation) == "ORACLE" else "decentralised"
    return EpisodeSpec(
        architecture=arch,
        experiment=args.experiment,
        scenario=args.scenario,
        regime=args.regime,
        aggregation=aggregation or args.aggregation,
        ttl_payload=args.ttl,
        fleet_size=args.n,
        sigma=args.sigma,
        seed_index=0,
        oracle_noise=oracle_noise,
        seed=args.seed,
        sigma_assignment="fixed" if arch == "cbs" else "sample",
    )


def _run_episode(cfg, spec, args, *, output_path: str | None = None):
    """Run and render one episode to MP4.

    Returns
    -------
    trajectories : dict[int, list[tuple[int,int]]]
        Full position sequence per agent (including initial position).
    grid : Grid
        The ground-truth grid used for this episode (obstacles, size).
    agent_info : list[tuple[int, str, tuple, tuple]]
        (agent_id, archetype_id, start, goal) for every agent.
    """
    grid_size = cfg.environment.grid_size
    save_video = not args.no_video

    if args.web:
        from sim.web_renderer import CompassWebRenderer
        renderer = CompassWebRenderer(
            grid_size=grid_size, port=args.port,
            output_path=output_path or args.output,
            fps=args.fps, cell_px=args.cell_px,
            save_video=save_video,
        )
    else:
        from sim.renderer import CompassRenderer
        renderer = CompassRenderer(
            grid_size=grid_size,
            output_path=output_path or args.output,
            fps=args.fps, cell_px=args.cell_px,
            save_video=save_video, show=args.show,
        )

    renderer.set_metadata({
        "experiment": spec.experiment,
        "regime": spec.regime,
        "scenario": spec.scenario,
        "aggregation": spec.aggregation,
        "ttl_payload": spec.ttl_payload,
        "fleet_size": spec.fleet_size,
        "sigma": spec.sigma,
        "oracle_noise": spec.oracle_noise,
        "seed_index": spec.seed_index,
        "seed": spec.seed,
        "grid_size": grid_size,
    })

    env = CompassEnv(cfg, spec)
    env.reset()

    # Capture initial state for trajectory recording
    agent_info = [
        (a.agent_id, a.archetype_id, a.position, a.goal)
        for a in env.all_agents
    ]
    trajectories: dict[int, list[tuple[int, int]]] = {
        a.agent_id: [a.position] for a in env.all_agents
    }

    try:
        while not env.is_done and env.step_count < env.horizon:
            env.step(actions=None)
            renderer.render_frame(env)
            for a in env.all_agents:
                trajectories[a.agent_id].append(a.position)
            if args.delay > 0:
                time.sleep(args.delay)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        renderer.close()
        logger.info("Done — %s: %d steps", spec.tag, env.step_count)

    return trajectories, env.grid, agent_info


def _plot_triplet_paths(
    grid,
    agent_info: list[tuple[int, str, tuple, tuple]],
    traj_dec: dict[int, list],
    traj_oracle: dict[int, list],
    traj_noisy: dict[int, list],
    sigma: float,
    output_path: str,
    *,
    title: str = "",
    traj_noisy2: dict[int, list] | None = None,
    sigma2: float = 2.0,
) -> None:
    """Overlay final paths of all four modes on the obstacle map.

    Colour encodes agent archetype (consistent with the video renderer):
      A1 → deep blue, A5 → orange, A7 → purple.
    Line style encodes the execution mode:
      solid    — Oracle clean (σ=0)    centralised, conflict-free CBS plan
      dashed   — Decentralised         cooperative perception + A* + COLREG
      dotted   — Oracle noisy (σ=σ)    CBS on perturbed positions (moderate)
      dash-dot — Oracle noisy (σ=σ2)   CBS on perturbed positions (severe)

    Start position: triangle-up marker (▲).
    Goal position:  star marker (★).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import matplotlib.lines as mlines
    import numpy as np

    # Archetype colour map (RGB 0-1) — mirrors renderer.py
    ARCH_COLOR = {
        "A1": (31 / 255, 119 / 255, 180 / 255),   # deep blue
        "A5": (255 / 255, 127 / 255,  14 / 255),   # orange
        "A7": (148 / 255, 103 / 255, 189 / 255),   # purple
    }
    ARCH_LABEL = {"A1": "A1 High-cap", "A5": "A5 Legacy", "A7": "A7 EMCON"}

    gs = grid.size
    obstacle_cells = grid.cells  # numpy array (gs × gs), 1 = obstacle

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, gs - 0.5)
    ax.set_ylim(gs - 0.5, -0.5)   # row 0 at top
    ax.set_facecolor("#f4f4f4")

    # Draw obstacle cells as dark squares
    for r in range(gs):
        for c in range(gs):
            if obstacle_cells[r, c] == 1:
                ax.add_patch(
                    mpatches.Rectangle(
                        (c - 0.5, r - 0.5), 1.0, 1.0,
                        linewidth=0, facecolor="#444444",
                    )
                )

    # Helper to convert (row, col) trajectory to (x, y) arrays
    def _xy(traj):
        rows = [p[0] for p in traj]
        cols = [p[1] for p in traj]
        return cols, rows   # x = col, y = row

    mode_styles: list = [
        (traj_oracle, "-",   2.0, "Oracle σ=0"),
        (traj_dec,    "--",  1.5, "Decentralised"),
        (traj_noisy,  ":",   1.5, f"Oracle σ={sigma:.1f}"),
    ]
    if traj_noisy2 is not None:
        mode_styles.append((traj_noisy2, "-.", 1.5, f"Oracle σ={sigma2:.1f}"))

    # Track which archetypes actually appear for the legend
    seen_archs: set[str] = set()

    for agent_id, arch_id, start, goal in agent_info:
        color = ARCH_COLOR.get(arch_id, (0.5, 0.5, 0.5))
        seen_archs.add(arch_id)

        for traj, ls, lw, _label in mode_styles:
            path = traj.get(agent_id)
            if not path:
                continue
            xs, ys = _xy(path)
            ax.plot(xs, ys, linestyle=ls, linewidth=lw, color=color,
                    alpha=0.85, zorder=3)

        # Start and goal markers — drawn once per agent, on top
        ax.plot(start[1], start[0], marker="^", markersize=9,
                color=color, zorder=5, markeredgecolor="white",
                markeredgewidth=0.8)
        ax.plot(goal[1], goal[0], marker="*", markersize=12,
                color=color, zorder=5, markeredgecolor="white",
                markeredgewidth=0.8)

    # ── Legends ───────────────────────────────────────────────────────────
    # Line-style legend (modes)
    mode_handles = [
        mlines.Line2D([], [], color="black", linestyle=ls, linewidth=lw,
                      label=label)
        for _, ls, lw, label in mode_styles
    ]
    # Marker legend (start / goal)
    mode_handles += [
        mlines.Line2D([], [], marker="^", color="black", linestyle="none",
                      markersize=8, label="Start"),
        mlines.Line2D([], [], marker="*", color="black", linestyle="none",
                      markersize=10, label="Goal"),
    ]
    leg_mode = ax.legend(
        handles=mode_handles, loc="upper right",
        fontsize=8, title="Mode", title_fontsize=8,
        framealpha=0.85,
    )
    ax.add_artist(leg_mode)

    # Colour legend (archetypes)
    arch_handles = [
        mpatches.Patch(color=ARCH_COLOR[a], label=ARCH_LABEL[a])
        for a in sorted(seen_archs)
        if a in ARCH_COLOR
    ]
    ax.legend(
        handles=arch_handles, loc="lower right",
        fontsize=8, title="Archetype", title_fontsize=8,
        framealpha=0.85,
    )

    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    subtitle_parts = [
        "Solid=Oracle σ=0",
        "Dashed=Decentralised",
        f"Dotted=Oracle σ={sigma:.1f}",
    ]
    if traj_noisy2 is not None:
        subtitle_parts.append(f"Dash-dot=Oracle σ={sigma2:.1f}")
    ax.set_title(
        f"Paths — {title}\n" + " · ".join(subtitle_parts),
        fontsize=9,
    )

    from pathlib import Path
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Path plot saved: %s", output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise CompassEnv episodes (single or triplet)."
    )
    parser.add_argument("--config", default="configs/experiment.yaml",
                        help="Path to experiment YAML config.")
    parser.add_argument("--experiment", default="E1", help="Experiment id (E1-E4).")
    parser.add_argument("--scenario", default="S1", help="Scenario id (S1–S8).")
    parser.add_argument("--regime", default="A", choices=["A", "B"],
                        help="Communication regime.")
    parser.add_argument("--aggregation", default="TRUST",
                        help="Fusion aggregation mode.")
    parser.add_argument("--ttl", type=int, default=1,
                        help="TTL for payload messages (Regime B).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Episode seed.")
    parser.add_argument("--n", type=int, default=5, choices=[5, 20, 50],
                        help="Fleet size N.")
    parser.add_argument("--sigma", type=float, default=0.0, choices=[0.0, 1.0, 2.0],
                        help="Noise sigma.")

    # Triplet mode
    parser.add_argument("--triplet", action="store_true",
                        help="Generate 3 matched videos: decentralised + "
                             "oracle (σ=0) + oracle (σ=oracle-noise).")
    parser.add_argument("--oracle-noise", type=float, default=1.0,
                        help="σ for the noisy-oracle video (default 1.0).")

    # Rendering options
    parser.add_argument("--show", action="store_true",
                        help="Open a local Pygame window (requires display).")
    parser.add_argument("--web", action="store_true",
                        help="Start Flask MJPEG web viewer.")
    parser.add_argument("--port", type=int, default=5000,
                        help="Port for --web mode (default 5000).")
    parser.add_argument("--no-video", action="store_true",
                        help="Disable MP4 recording.")
    parser.add_argument("--output", default=None,
                        help="Custom output path for MP4 (default: results/videos/).")
    parser.add_argument("--fps", type=float, default=10.0,
                        help="Video frame rate.")
    parser.add_argument("--cell-px", type=int, default=24,
                        help="Pixels per grid cell (default 24 → 1200px for 50-cell grid).")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Seconds to sleep between steps (slow-motion playback).")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.triplet:
        from pathlib import Path
        base_dir = Path("results/videos/triplet")
        tag = f"{args.experiment}_{args.scenario}_s{args.seed}_{args.regime}_N{args.n}_sig{args.sigma}"

        # 1. Decentralised
        logger.info("=== Triplet 1/3: Decentralised (%s) ===", args.aggregation)
        spec_dec = _build_spec(args)
        out_dec = str(base_dir / f"{tag}_decentral_{args.aggregation}.mp4")
        traj_dec, grid, agent_info = _run_episode(cfg, spec_dec, args, output_path=out_dec)

        # 2. Oracle clean (σ = 0)
        logger.info("=== Triplet 2/3: Oracle clean (σ=0) ===")
        spec_oracle = _build_spec(args, aggregation="ORACLE", oracle_noise=0.0)
        out_oracle = str(base_dir / f"{tag}_oracle_sig0.0.mp4")
        traj_oracle, _, _ = _run_episode(cfg, spec_oracle, args, output_path=out_oracle)

        # 3. Oracle noisy (σ = oracle_noise)
        sigma = args.oracle_noise
        logger.info("=== Triplet 3/4: Oracle noisy (σ=%.1f) ===", sigma)
        spec_noisy = _build_spec(args, aggregation="ORACLE", oracle_noise=sigma)
        out_noisy = str(base_dir / f"{tag}_oracle_sig{sigma:.1f}.mp4")
        traj_noisy, _, _ = _run_episode(cfg, spec_noisy, args, output_path=out_noisy)

        # 4. Oracle noisy severe (σ = 2.0) — always included for comparison
        sigma2 = 2.0
        traj_noisy2 = None
        if sigma2 != sigma:
            logger.info("=== Triplet 4/4: Oracle noisy severe (σ=%.1f) ===", sigma2)
            spec_noisy2 = _build_spec(args, aggregation="ORACLE", oracle_noise=sigma2)
            out_noisy2 = str(base_dir / f"{tag}_oracle_sig{sigma2:.1f}.mp4")
            traj_noisy2, _, _ = _run_episode(cfg, spec_noisy2, args, output_path=out_noisy2)

        # 5. Path overlay plot
        out_plot = str(base_dir / f"{tag}_paths.png")
        _plot_triplet_paths(
            grid, agent_info,
            traj_dec, traj_oracle, traj_noisy,
            sigma, out_plot,
            title=f"{args.experiment}/{args.scenario} · seed={args.seed} · Regime {args.regime} · N={args.n} · σ={args.sigma}",
            traj_noisy2=traj_noisy2,
            sigma2=sigma2,
        )

        logger.info("Triplet complete — 4 videos + 1 plot in %s", base_dir)
    else:
        spec = _build_spec(args)
        grid_size = cfg.environment.grid_size
        logger.info("Episode: %s", spec.tag)
        logger.info("Grid: %dx%d, render: %s", grid_size, grid_size,
                     "web" if args.web else ("show" if args.show else "headless"))
        _run_episode(cfg, spec, args)  # single mode — discard return values


if __name__ == "__main__":
    main()
