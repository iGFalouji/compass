"""Grid-based episode renderer for the CompassEnv pipeline.

Goal
----
Render 50×50 grid episodes as annotated MP4 videos suitable for
conference presentation (beamer / large display).

Visual features
---------------
- Ship-shaped polygon icons per archetype; each archetype has a distinct
  colour that is used consistently for the icon, FoV cone, trail, goal
  flag, and trust bar.
- Agent trails — every position the agent passed through is drawn as a
  fading polyline in the agent's own colour so you can immediately see
  who went where.
- Crashed agents are rendered as a red ✕ and *stay at their crash
  location* for the rest of the episode.  Their trail remains visible.
- Inactive (success / stuck) agents also remain visible with a status
  badge and their trail intact.
- Goal flags — each goal cell shows a flag pole with the agent's colour
  and a label showing "ID(arch)" (e.g. "2(A7)").
- Communication-range rings — a dashed circle at cr_cells radius around
  every communicating-capable active agent.
- Conflict-zone highlights — cells involved in a COLREG conflict this
  step are highlighted with a semi-transparent orange overlay.
- FoV cones drawn for active agents only.
- Trust bars below each active agent.
- Message lines drawn between agents that received a message this step.
- HUD: step counter, regime, aggregation mode, scenario, N, sigma.

Output resolution: 1200×1200 px (24 px/cell for a 50-cell grid) at
10 FPS — crisp on a 1080p projector.

Classes
-------
CompassRenderer
    Headless Pygame-based renderer.  Call render_frame(env) each step
    and close() to finalise the MP4.

References
----------
outlines_2.tex §2.1 (archetypes), §3 (comms), §6 (experiment).
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import imageio.v2 as imageio
import numpy as np
import pygame

from env.agent import Agent, DIRECTION_DELTAS

logger = logging.getLogger(__name__)

# ── Colour palette ─────────────────────────────────────────────────────────────

_BG_COLOUR           = (245, 245, 245)   # off-white background
_OBSTACLE_COLOUR     = (55,  55,  55)    # near-black obstacles
_GRID_LINE_COLOUR    = (210, 210, 210)   # light grid lines
_TEXT_COLOUR         = (20,  20,  20)    # HUD / label text
_TEXT_LIGHT          = (255, 255, 255)   # label on dark backgrounds

# Per-archetype colours — used for EVERY visual element of that agent.
# A1 (high-cap) = deep blue, A5 (legacy) = orange, A7 (EMCON/silent) = purple
_ARCHETYPE_COLOURS: dict[str, tuple[int, int, int]] = {
    "A1": ( 31, 119, 180),   # matplotlib "C0" blue
    "A5": (255, 127,  14),   # matplotlib "C1" orange
    "A7": (148, 103, 189),   # matplotlib "C4" purple
}
_DEFAULT_AGENT_COLOUR = (44, 160, 44)    # green fallback

# Status badge colours (used only for the final badge, not the trail)
_CRASH_COLOUR   = (214,  39,  40)   # red
_SUCCESS_COLOUR = ( 44, 160,  44)   # green
_STUCK_COLOUR   = (255, 187,  59)   # amber

# Overlay alphas
_FOV_ALPHA       = 45   # FoV cone fill
_TRAIL_ALPHA     = 180  # trail line opacity (0-255)
_COMMS_ALPHA     = 55   # comms ring fill
_CONFLICT_ALPHA  = 90   # conflict cell highlight
_ENCOUNTER_ALPHA = 60   # COLREG encounter-region fill

# Comms ring fill / stroke
_COMMS_FILL   = (100, 180, 255, _COMMS_ALPHA)
_COMMS_STROKE = (100, 180, 255, 200)

# Conflict cell
_CONFLICT_COLOUR = (255, 140, 0, _CONFLICT_ALPHA)   # orange

# Message / communication links
_MSG_LINE_COLOUR = (41, 128, 185, 110)

# Rock obstacle colours
_ROCK_BASE      = ( 90,  85,  80)   # warm dark grey
_ROCK_HIGHLIGHT = (140, 132, 125)   # lighter grey for lit face
_ROCK_SHADOW    = ( 28,  25,  22)   # near-black shadow

# Life bar
_LIFE_BAR_BG  = (180, 180, 180)   # grey background track
_LIFE_SUCCESS = ( 46, 204, 113)   # green  — reached goal
_LIFE_DEAD    = (214,  39,  40)   # red    — crashed
_LIFE_STUCK   = (241, 196,  15)   # amber  — stuck

# Heading angle map (degrees from grid-north, clockwise)
_HEADING_ANGLES: dict[str, float] = {
    "N":   0,  "NE":  45, "E":  90, "SE": 135,
    "S": 180,  "SW": 225, "W": 270, "NW": 315,
    "stay": 0,
}

# Trail fade: keep up to this many positions per agent
_TRAIL_MAX_LEN = 200

# ── Rock polygon helper ────────────────────────────────────────────────────────

def _rock_polygon(
    cx: float, cy: float, r: float, seed: int
) -> list[tuple[int, int]]:
    """Procedural irregular rock polygon centred at (cx, cy) with radius r.

    Uses a seeded RNG so the same cell always produces the same rock shape
    across frames.
    """
    rng = np.random.default_rng(seed)
    n_verts = int(rng.integers(7, 12))
    base_angles = np.linspace(0, 2 * math.pi, n_verts, endpoint=False)
    angle_jitter = rng.uniform(-0.28, 0.28, n_verts)
    angles = base_angles + angle_jitter
    radii  = r * rng.uniform(0.55, 0.95, n_verts)
    return [
        (int(cx + float(rad) * math.cos(float(ang))),
         int(cy + float(rad) * math.sin(float(ang))))
        for ang, rad in zip(angles, radii)
    ]


# ── Ship polygon helper ────────────────────────────────────────────────────────

def _ship_polygon(
    cx: float, cy: float,
    half_w: float, half_h: float,
    heading_deg: float,
    archetype_id: str,
) -> list[tuple[int, int]]:
    """Return a rotated ship-outline polygon in screen coordinates.

    Archetype shapes
    ----------------
    A1 (high-cap, large) — classic merchant hull: wide body, bow cut
    A5 (legacy / small)  — compact rounded hull with pointed bow
    A7 (EMCON / silent)  — narrow elongated stealth hull

    The polygon is defined in local coords (bow pointing up/north = 0°)
    then rotated by heading_deg and translated to (cx, cy).
    """
    # Local-frame vertices — bow points up (+y_local)
    if archetype_id == "A1":
        # Wide merchant-style hull: rectangular stern, chamfered bow
        pts = [
            ( 0,          half_h),          # bow tip
            ( half_w*0.6, half_h*0.55),      # bow port shoulder
            ( half_w,     half_h*0.1),       # port mid
            ( half_w,    -half_h*0.7),       # port stern corner
            (-half_w,    -half_h*0.7),       # starboard stern corner
            (-half_w,     half_h*0.1),       # starboard mid
            (-half_w*0.6, half_h*0.55),      # bow starboard shoulder
        ]
    elif archetype_id == "A5":
        # Compact coastal vessel: ellipse-ish, blunter bow
        pts = [
            ( 0,          half_h),
            ( half_w*0.7, half_h*0.5),
            ( half_w,     0),
            ( half_w*0.6,-half_h*0.8),
            (-half_w*0.6,-half_h*0.8),
            (-half_w,     0),
            (-half_w*0.7, half_h*0.5),
        ]
    else:
        # A7 or unknown: narrow stealth hull
        pts = [
            ( 0,          half_h),
            ( half_w*0.4, half_h*0.3),
            ( half_w*0.4,-half_h*0.85),
            (-half_w*0.4,-half_h*0.85),
            (-half_w*0.4, half_h*0.3),
        ]

    # Rotate by heading_deg (grid-north = 0°, clockwise positive)
    # Screen convention: x right, y down; grid-north = up → angle_rad measured
    # from screen-up, clockwise.
    angle_rad = math.radians(heading_deg)
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

    result = []
    for lx, ly in pts:
        # Rotate CW: x' = lx*cos + ly*sin,  y' = -lx*sin + ly*cos
        # (ly points up-screen, so flip y for screen coords)
        rx =  lx * cos_a + ly * sin_a
        ry = -lx * sin_a + ly * cos_a   # ly points up → -ry for screen
        result.append((int(cx + rx), int(cy - ry)))
    return result


class CompassRenderer:
    """Render CompassEnv episodes to MP4 with maritime visualisation."""

    def __init__(
        self,
        grid_size: int = 50,
        output_path: Optional[str | Path] = None,
        fps: float = 10.0,
        cell_px: int = 24,
        save_video: bool = True,
        show: bool = False,
    ):
        pygame.init()
        self.grid_size = grid_size
        self.cell_px   = cell_px
        self.size      = grid_size * cell_px   # e.g. 1200 px
        self.fps       = fps
        self.save_video = save_video
        self.show      = show

        # Surfaces
        if show:
            self.screen = pygame.display.set_mode((self.size, self.size))
            pygame.display.set_caption("COMPASS Episode Viewer")
        else:
            self.screen = pygame.Surface((self.size, self.size))

        # Transparent overlay: FoV cones, comms rings, conflict cells, messages
        self.overlay = pygame.Surface((self.size, self.size), pygame.SRCALPHA)

        # Trail surface: drawn once and accumulated (persistent between frames)
        self._trail_surf = pygame.Surface((self.size, self.size), pygame.SRCALPHA)
        self._trail_surf.fill((0, 0, 0, 0))

        # Fonts
        self._font_sm = pygame.font.SysFont(
            "dejavusansmono", max(cell_px // 2, 9))
        self._font_lg = pygame.font.SysFont(
            "dejavusansmono", max(cell_px * 2 // 3, 11))
        self._font_xs = pygame.font.SysFont(
            "dejavusansmono", max(cell_px // 3, 7))

        # Per-agent trail: list of (row, col) visited
        self._trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
        # Track last drawn trail length to append only new segments
        self._trail_drawn_len: dict[int, int] = defaultdict(int)

        # Video writer (imageio-ffmpeg backend; writes RGB MP4 directly)
        self.video_writer = None
        self.video_path: Optional[Path] = None
        self.frame_count = 0
        self._metadata: dict = {}

        if save_video:
            self.video_path = (
                Path(output_path) if output_path else self._auto_path()
            )
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            self.video_writer = imageio.get_writer(
                str(self.video_path),
                fps=fps,
                codec="libx264",
                quality=8,
                macro_block_size=1,
            )
            logger.info("Video writer initialised: %s (%dx%d @ %.0f fps)",
                        self.video_path, self.size, self.size, fps)

    # ── Public API ─────────────────────────────────────────────────────────

    def render_frame(self, env) -> None:
        """Draw one annotated frame from a live CompassEnv instance."""
        grid   = env.get_grid()
        agents = env.all_agents
        # Conflict pairs detected in this step (may be empty list if env
        # does not expose them — graceful fallback)
        conflict_pairs: list[tuple[int, int]] = getattr(
            env, "last_conflict_pairs", []
        )
        # stuck_patience from spec; default 20 matches config
        stuck_patience: int = getattr(
            getattr(env, "spec", None), "stuck_patience", 20
        )

        # 1. Record trail positions (all agents, every step)
        for a in agents:
            self._trails[a.agent_id].append(a.position)

        # 2. Static background layers
        self.screen.fill(_BG_COLOUR)
        self.overlay.fill((0, 0, 0, 0))

        self._draw_grid_lines()
        self._draw_obstacles(grid)

        # 3. Accumulated trails (drawn on trail surface, composited below agents)
        self._update_trail_surface(agents)

        # 4. Transparent overlays: conflict cells, encounter regions, FoV,
        #    comms rings, and message links.
        self._draw_conflict_cells(agents, conflict_pairs)
        self._draw_encounter_regions(agents)
        self._draw_fov_cones(agents)
        self._draw_comms_rings(agents)
        self._draw_comms_links(agents)

        # 5. Composite trail surface first, then overlay
        self.screen.blit(self._trail_surf, (0, 0))
        self.screen.blit(self.overlay, (0, 0))

        # 6. Goals (above grid, below ships)
        self._draw_goals(agents)

        # 7. Ships and status badges (topmost layer before HUD)
        self._draw_agents(agents)

        # 8. Life bars + HUD
        self._draw_life_bars(agents, env.step_count, env.horizon, stuck_patience)
        self._draw_hud(env)

        # 9. Display / record
        if self.show:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    pygame.quit()
                    raise SystemExit
            pygame.display.flip()

        if self.save_video and self.video_writer:
            frame = pygame.surfarray.array3d(self.screen)
            frame = np.transpose(frame, (1, 0, 2))
            self.video_writer.append_data(frame)
            self.frame_count += 1

    def set_metadata(self, meta: dict) -> None:
        self._metadata = meta

    def close(self) -> None:
        """Release video writer and write JSON sidecar + manifest."""
        if self.video_writer:
            try:
                self.video_writer.close()
            except Exception:
                pass
            self.video_writer = None
            logger.info("Video closed: %d frames → %s",
                        self.frame_count, self.video_path)
            print(f"Video saved: {self.video_path} ({self.frame_count} frames)")

            if self.video_path and self._metadata:
                self._metadata.update({
                    "video":        str(self.video_path),
                    "video_file":   self.video_path.name,
                    "total_frames": self.frame_count,
                    "resolution":   f"{self.size}x{self.size}",
                    "fps":          self.fps,
                    "timestamp":    datetime.now().isoformat(),
                })
                sidecar = self.video_path.with_suffix(".json")
                sidecar.write_text(
                    json.dumps(self._metadata, indent=2, default=str))
                manifest = self.video_path.parent / "videos_index.jsonl"
                with manifest.open("a") as fh:
                    fh.write(json.dumps(self._metadata, default=str) + "\n")

    # ── Coordinate helpers ─────────────────────────────────────────────────

    def _cell_rect(self, r: int, c: int) -> pygame.Rect:
        return pygame.Rect(
            c * self.cell_px, r * self.cell_px,
            self.cell_px, self.cell_px,
        )

    def _cell_centre(self, r: int, c: int) -> tuple[int, int]:
        return (
            c * self.cell_px + self.cell_px // 2,
            r * self.cell_px + self.cell_px // 2,
        )

    def _agent_colour(self, a: Agent) -> tuple[int, int, int]:
        """Read archetype colour from the yaml-defined render properties.

        Precedence:
          1. ``agent.archetype.colour`` (hex string in experiment.yaml).
          2. Hardcoded ``_ARCHETYPE_COLOURS`` palette (legacy fallback).
          3. ``_DEFAULT_AGENT_COLOUR``.
        """
        hex_col = getattr(a, "render_colour", None) or getattr(a.archetype, "colour", None)
        if isinstance(hex_col, str) and hex_col.startswith("#") and len(hex_col) == 7:
            try:
                return (
                    int(hex_col[1:3], 16),
                    int(hex_col[3:5], 16),
                    int(hex_col[5:7], 16),
                )
            except ValueError:
                pass
        return _ARCHETYPE_COLOURS.get(a.archetype_id, _DEFAULT_AGENT_COLOUR)

    # ── Static layer drawing ───────────────────────────────────────────────

    def _draw_grid_lines(self) -> None:
        for i in range(self.grid_size + 1):
            px = i * self.cell_px
            pygame.draw.line(
                self.screen, _GRID_LINE_COLOUR, (px, 0), (px, self.size))
            pygame.draw.line(
                self.screen, _GRID_LINE_COLOUR, (0, px), (self.size, px))

    def _draw_obstacles(self, grid) -> None:
        """Draw each obstacle cell as a seeded procedural rock shape."""
        cp = self.cell_px
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                if grid.cells[r, c] != 0:
                    cx, cy = self._cell_centre(r, c)
                    seed   = r * 10007 + c    # deterministic per cell
                    radius = cp * 0.44
                    # Drop shadow (offset down-right)
                    pygame.draw.polygon(
                        self.screen, _ROCK_SHADOW,
                        _rock_polygon(cx + 2, cy + 2, radius, seed))
                    # Main rock body
                    pygame.draw.polygon(
                        self.screen, _ROCK_BASE,
                        _rock_polygon(cx, cy, radius, seed))
                    # Specular highlight (smaller, up-left offset)
                    pygame.draw.polygon(
                        self.screen, _ROCK_HIGHLIGHT,
                        _rock_polygon(cx - 1, cy - 1, radius * 0.52, seed + 1))

    # ── Trail drawing ──────────────────────────────────────────────────────

    def _update_trail_surface(self, agents: list[Agent]) -> None:
        """Append only new trail segments since last draw (incremental)."""
        cp = self.cell_px
        for a in agents:
            trail = self._trails[a.agent_id]
            drawn = self._trail_drawn_len[a.agent_id]
            colour = self._agent_colour(a)
            trail_colour = (*colour, _TRAIL_ALPHA)

            # Draw newly added segments
            for i in range(max(1, drawn), len(trail)):
                x0, y0 = self._cell_centre(*trail[i - 1])
                x1, y1 = self._cell_centre(*trail[i])
                pygame.draw.line(self._trail_surf, trail_colour,
                                 (x0, y0), (x1, y1), max(cp // 10, 2))
                # Small filled circle at each waypoint
                pygame.draw.circle(self._trail_surf, trail_colour,
                                   (x1, y1), max(cp // 12, 1))

            self._trail_drawn_len[a.agent_id] = len(trail)

    # ── Transparent overlay drawing ────────────────────────────────────────

    def _draw_conflict_cells(
        self,
        agents: list[Agent],
        conflict_pairs: list[tuple[int, int]],
    ) -> None:
        """Draw a continuous circle around agents involved in a COLREG conflict."""
        if not conflict_pairs:
            return
        by_id = {a.agent_id: a for a in agents}
        seen: set[int] = set()
        radius_px = int(self.cell_px * 1.6)  # ~1.6 cells — visible circle
        for aid_a, aid_b in conflict_pairs:
            for aid in (aid_a, aid_b):
                if aid not in seen and aid in by_id:
                    cx, cy = self._cell_centre(*by_id[aid].position)
                    # Semi-transparent filled circle
                    pygame.draw.circle(
                        self.overlay, _CONFLICT_COLOUR, (cx, cy), radius_px)
                    # Solid orange stroke
                    pygame.draw.circle(
                        self.overlay, (255, 100, 0, 220), (cx, cy), radius_px, 2)
                    seen.add(aid)
            # Draw a connecting line between the two conflicting agents
            if aid_a in by_id and aid_b in by_id:
                ca = self._cell_centre(*by_id[aid_a].position)
                cb = self._cell_centre(*by_id[aid_b].position)
                pygame.draw.line(
                    self.overlay, (255, 100, 0, 160), ca, cb, 2)

    def _draw_encounter_regions(self, agents: list[Agent]) -> None:
        """Filled semi-transparent disc at each active agent's COLREG
        encounter radius (archetype property, default 3 cells).  Drawn
        in the agent's archetype colour.
        """
        for a in agents:
            if not a.is_active:
                continue
            cx, cy = self._cell_centre(*a.position)
            radius = int(a.encounter_radius_cells * self.cell_px)
            colour = self._agent_colour(a)
            if radius > 0:
                pygame.draw.circle(
                    self.overlay, (*colour, _ENCOUNTER_ALPHA), (cx, cy), radius)
                pygame.draw.circle(
                    self.overlay, (*colour, 180), (cx, cy), radius, 1)

    def _draw_fov_cones(self, agents: list[Agent]) -> None:
        """Draw filled FoV cone for each active agent."""
        for a in agents:
            if not a.is_active:
                continue
            cx, cy    = self._cell_centre(*a.position)
            radius_px = a.dov_cells * self.cell_px
            heading   = _HEADING_ANGLES.get(a.heading, 0)
            colour    = self._agent_colour(a)
            cone_col  = (*colour, _FOV_ALPHA)

            # Pygame arc: 0° = right, CCW. Grid-north = screen-up = pg 90°
            pg_centre = 90 - heading
            half      = a.fov_deg / 2.0
            n_pts     = max(int(a.fov_deg / 3), 8)
            pts       = [(cx, cy)]
            for i in range(n_pts + 1):
                deg = (pg_centre - half) + (a.fov_deg * i / n_pts)
                rad = math.radians(deg)
                pts.append((
                    int(cx + radius_px * math.cos(rad)),
                    int(cy - radius_px * math.sin(rad)),
                ))
            if len(pts) >= 3:
                pygame.draw.polygon(self.overlay, cone_col, pts)

    def _draw_comms_rings(self, agents: list[Agent]) -> None:
        """Draw a dashed circle at cr_cells radius for communicating agents."""
        for a in agents:
            if not a.is_active or not a.can_communicate or a.cr_cells == 0:
                continue
            cx, cy   = self._cell_centre(*a.position)
            radius   = a.cr_cells * self.cell_px
            colour   = self._agent_colour(a)

            # Dashed ring only — no fill, so FoV cones remain readable
            n_dashes  = 24
            dash_frac = 0.55   # fraction of each segment that is drawn
            for i in range(n_dashes):
                a0 = 2 * math.pi * i / n_dashes
                a1 = 2 * math.pi * (i + dash_frac) / n_dashes
                pts = []
                steps = max(int(a.fov_deg / n_dashes), 4)
                for s in range(steps + 1):
                    ang = a0 + (a1 - a0) * s / steps
                    pts.append((
                        int(cx + radius * math.cos(ang)),
                        int(cy - radius * math.sin(ang)),
                    ))
                if len(pts) >= 2:
                    pygame.draw.lines(
                        self.overlay, (*colour, 200), False, pts, 2)

    def _draw_comms_links(self, agents: list[Agent]) -> None:
        """Directed Bézier arcs from sender → receiver with arrowheads.

        For each message received this step:
          - A quadratic Bézier arc in the sender's archetype colour.
          - A filled arrowhead at the receiver end.
          - Three expanding radio-pulse rings at the sender, animated by
            frame_count so they appear to travel outward each step.
        """
        positions = {a.agent_id: a.position for a in agents}
        arch_col  = {a.agent_id: self._agent_colour(a) for a in agents}

        # Collect unique (sender, receiver) pairs from all inboxes
        links: set[tuple[int, int]] = set()
        for a in agents:
            for msg in a.inbox:
                sid = getattr(msg, "sender_id", None)
                if sid is not None and sid in positions:
                    links.add((sid, a.agent_id))

        for sender_id, recv_id in links:
            sx, sy = self._cell_centre(*positions[sender_id])
            rx, ry = self._cell_centre(*positions[recv_id])
            col = arch_col.get(sender_id, (100, 100, 200))

            # Quadratic Bézier control point: perpendicular offset for a curve
            mx, my     = (sx + rx) / 2.0, (sy + ry) / 2.0
            dx, dy     = rx - sx, ry - sy
            dist       = math.hypot(dx, dy) or 1.0
            perp_x     = -dy / dist
            perp_y     =  dx / dist
            offset     = min(dist * 0.28, self.cell_px * 1.8)
            cpx, cpy   = mx + perp_x * offset, my + perp_y * offset

            # Rasterise Bézier as line segments
            n_steps = max(int(dist / 4), 10)
            prev = (sx, sy)
            for i in range(1, n_steps + 1):
                t  = i / n_steps
                t1 = 1.0 - t
                bx = int(t1 * t1 * sx + 2 * t1 * t * cpx + t * t * rx)
                by = int(t1 * t1 * sy + 2 * t1 * t * cpy + t * t * ry)
                pygame.draw.line(self.overlay, (*col, 210), prev, (bx, by), 2)
                prev = (bx, by)

            # Filled arrowhead at receiver end (tangent at t ≈ 1)
            t  = 0.96
            t1 = 1.0 - t
            tip_x = t1 * t1 * sx + 2 * t1 * t * cpx + t * t * rx
            tip_y = t1 * t1 * sy + 2 * t1 * t * cpy + t * t * ry
            arrow_ang = math.atan2(ry - tip_y, rx - tip_x)
            ah = self.cell_px * 0.38
            head_pts = [
                (rx, ry),
                (int(rx - ah * math.cos(arrow_ang - 0.45)),
                 int(ry - ah * math.sin(arrow_ang - 0.45))),
                (int(rx - ah * math.cos(arrow_ang + 0.45)),
                 int(ry - ah * math.sin(arrow_ang + 0.45))),
            ]
            pygame.draw.polygon(self.overlay, (*col, 235), head_pts)

            # Expanding radio-pulse rings at sender (animated by frame count)
            phase = (self.frame_count % 20) / 20.0
            for k in range(3):
                ring_frac = (phase + k / 3.0) % 1.0
                ring_r = int(ring_frac * self.cell_px * 1.4)
                alpha  = int(200 * (1.0 - ring_frac))
                if ring_r > 1:
                    pygame.draw.circle(
                        self.overlay, (*col, alpha), (sx, sy), ring_r, 1)

    # ── Goal flags ─────────────────────────────────────────────────────────

    def _draw_goals(self, agents: list[Agent]) -> None:
        """Draw a flag at each agent's goal coloured by archetype.

        Label format: "ID(arch)" e.g. "2(A7)".
        """
        cp = self.cell_px
        for a in agents:
            gr, gc = a.goal
            cx, cy = self._cell_centre(gr, gc)
            colour = self._agent_colour(a)

            # Flag pole
            pole_top = cy - cp * 3 // 4
            pygame.draw.line(
                self.screen, colour,
                (cx, cy), (cx, pole_top), max(cp // 10, 1))

            # Flag triangle
            flag_pts = [
                (cx,               pole_top),
                (cx + cp // 2,     pole_top + cp // 5),
                (cx,               pole_top + cp * 2 // 5),
            ]
            pygame.draw.polygon(self.screen, colour, flag_pts)

            # Label: "ID(arch)"
            label = f"{a.agent_id}({a.archetype_id})"
            surf  = self._font_xs.render(label, True, colour)
            # Place to the right of the pole, slightly above base
            self.screen.blit(surf, (cx + 2, cy - surf.get_height()))

    # ── Agent ships ────────────────────────────────────────────────────────

    def _draw_agents(self, agents: list[Agent]) -> None:
        """Draw ship polygons, status badges, and ID labels for all agents."""
        cp = self.cell_px

        # Draw inactive agents first (below active ones)
        for a in agents:
            if a.is_active:
                continue
            self._draw_inactive_agent(a, cp)

        # Then active agents on top
        for a in agents:
            if not a.is_active:
                continue
            self._draw_active_agent(a, cp)

    def _draw_active_agent(self, a: Agent, cp: int) -> None:
        """Ship polygon + heading indicator + ID label for active agents."""
        cx, cy  = self._cell_centre(*a.position)
        colour  = self._agent_colour(a)
        heading = _HEADING_ANGLES.get(a.heading, 0)

        # Ship hull
        half_w = cp * 0.38
        half_h = cp * 0.52
        pts = _ship_polygon(cx, cy, half_w, half_h, heading, a.archetype_id)
        pygame.draw.polygon(self.screen, colour, pts)
        pygame.draw.polygon(self.screen, _TEXT_LIGHT, pts, max(cp // 18, 1))

        # ID label centred on ship
        id_surf = self._font_xs.render(str(a.agent_id), True, _TEXT_COLOUR)
        self.screen.blit(id_surf,
                         (cx - id_surf.get_width() // 2,
                          cy - id_surf.get_height() // 2))

    def _draw_inactive_agent(self, a: Agent, cp: int) -> None:
        """Crash explosion or status badge for finished agents.

        Crashed agents → persistent jagged explosion starburst.
        Stuck agents   → amber circle badge + anchor icon above.
        Success agents → green circle badge.
        All            → archetype tag above the icon.
        """
        cx, cy = self._cell_centre(*a.position)
        sv = a.status.value if hasattr(a.status, "value") else str(a.status)

        if sv == "crash":
            self._draw_crash_explosion(cx, cy, cp)
            badge_col = _CRASH_COLOUR
        elif sv == "stuck":
            badge_col = _STUCK_COLOUR
            r = cp // 3
            pygame.draw.circle(self.screen, badge_col, (cx, cy), r)
            pygame.draw.circle(self.screen, _TEXT_LIGHT, (cx, cy), r, 1)
            # Anchor icon above the badge
            self._draw_anchor_icon(cx, cy - r - cp // 3, cp)
        else:   # success
            badge_col = _SUCCESS_COLOUR
            mark      = "✓"
            r = cp // 3
            pygame.draw.circle(self.screen, badge_col, (cx, cy), r)
            pygame.draw.circle(self.screen, _TEXT_LIGHT, (cx, cy), r, 1)
            sym = self._font_sm.render(mark, True, _TEXT_LIGHT)
            self.screen.blit(sym, (cx - sym.get_width() // 2,
                                   cy - sym.get_height() // 2))

        # Archetype tag above the icon
        r   = cp // 3
        tag = self._font_xs.render(a.archetype_id, True, badge_col)
        self.screen.blit(tag, (cx - tag.get_width() // 2,
                               cy - r - tag.get_height() - 1))

    def _draw_anchor_icon(self, cx: int, cy: int, cp: int) -> None:
        """Draw a simple anchor silhouette centred at (cx, cy).

        The anchor is drawn entirely with Pygame primitives:
          - Ring at the top (anchor ring)
          - Vertical shaft
          - Horizontal crossbar
          - Two curved flukes at the bottom (as arc-polygon)
        """
        col = _STUCK_COLOUR
        lw  = max(cp // 9, 1)
        r   = max(cp // 6, 4)    # total icon half-height

        # Anchor ring (top)
        ring_r = max(r // 4, 2)
        pygame.draw.circle(self.screen, col, (cx, cy - r + ring_r), ring_r, lw)

        # Vertical shaft
        shaft_top = cy - r + ring_r * 2
        shaft_bot = cy + r
        pygame.draw.line(self.screen, col,
                         (cx, shaft_top), (cx, shaft_bot), lw)

        # Horizontal crossbar (1/3 down from top)
        bar_y   = cy - r // 2
        bar_len = r
        pygame.draw.line(self.screen, col,
                         (cx - bar_len, bar_y), (cx + bar_len, bar_y), lw)

        # Left fluke (curved via short arc polygon)
        for side in (-1, 1):
            fluke_pts = []
            base_x = cx + side * r * 0.6
            for i in range(6):
                t   = i / 5.0
                fx  = cx + side * (r * 0.2 + t * r * 0.5)
                fy  = shaft_bot - int(r * 0.5 * math.sin(t * math.pi))
                fluke_pts.append((int(fx), int(fy)))
            fluke_pts.append((cx + side * r * 0.6, shaft_bot))
            fluke_pts.append((cx, shaft_bot))
            if len(fluke_pts) >= 3:
                pygame.draw.polygon(self.screen, col, fluke_pts)

    def _draw_crash_explosion(self, cx: int, cy: int, cp: int) -> None:
        """Jagged starburst explosion icon — drawn at crash site every frame."""
        n_rays  = 8
        outer_r = cp * 0.48
        inner_r = cp * 0.20

        # Yellow-orange outer glow starburst
        glow_pts = []
        for i in range(n_rays * 2):
            ang = math.pi * i / n_rays - math.pi / 2
            r   = outer_r if i % 2 == 0 else inner_r
            glow_pts.append((int(cx + r * math.cos(ang)),
                              int(cy + r * math.sin(ang))))
        pygame.draw.polygon(self.screen, (255, 200, 50), glow_pts)

        # Red inner starburst (rotated half a ray for visual depth)
        red_pts = []
        offset  = math.pi / (n_rays * 2)
        for i in range(n_rays * 2):
            ang = math.pi * i / n_rays - math.pi / 2 + offset
            r   = outer_r * 0.65 if i % 2 == 0 else inner_r * 0.85
            red_pts.append((int(cx + r * math.cos(ang)),
                             int(cy + r * math.sin(ang))))
        pygame.draw.polygon(self.screen, _CRASH_COLOUR, red_pts)

        # Bold X cross in near-black
        cross_r = int(cp * 0.22)
        lw      = max(cp // 7, 2)
        pygame.draw.line(self.screen, (15, 15, 15),
                         (cx - cross_r, cy - cross_r),
                         (cx + cross_r, cy + cross_r), lw)
        pygame.draw.line(self.screen, (15, 15, 15),
                         (cx + cross_r, cy - cross_r),
                         (cx - cross_r, cy + cross_r), lw)

    # ── Life bars ──────────────────────────────────────────────────────────

    def _draw_life_bars(
        self,
        agents: list[Agent],
        step: int,
        horizon: int,
        stuck_patience: int = 20,
    ) -> None:
        """Time-remaining bar below every agent (active and inactive).

        Active (normal)
            Fills from right to left as time runs out:
            green (full) → yellow (≤50% remaining) → red (≤25% remaining).

        Active (going-stuck)
            When the agent has been issuing 'stay' actions, the bar
            transitions green → yellow → red as the stuck counter rises.
            The stuck warning overrides the horizon-based colour once the
            agent is visibly stalling.

        Crashed
            Fully red — frozen at crash location.

        Stuck (terminal)
            Fully red — signals episode-ending deadlock.

        Success
            Fully green.
        """
        cp    = self.cell_px
        bar_w = cp - 4
        bar_h = max(cp // 7, 3)
        y_off = cp // 2 + 3
        for a in agents:
            cx, cy = self._cell_centre(*a.position)
            x0 = cx - bar_w // 2
            y0 = cy + y_off
            # Background track
            pygame.draw.rect(self.screen, _LIFE_BAR_BG, (x0, y0, bar_w, bar_h))

            if a.is_active:
                # ── horizon fraction (time remaining) ─────────────────────
                time_frac = max(0.0, (horizon - step) / max(horizon, 1))

                # ── stuck progress fraction ────────────────────────────────
                # Count how many of the last stuck_patience actions are 'stay'
                recent = list(getattr(a, "action_history", []))[-stuck_patience:]
                n_stay = sum(1 for act in recent if act == "stay")
                stuck_frac = n_stay / max(stuck_patience, 1)

                if stuck_frac >= 0.05:   # agent is stalling → override colour
                    # Bar fills from full to empty as stuck_frac rises
                    frac    = max(0.0, 1.0 - stuck_frac)
                    fill_w  = max(1, int(bar_w * frac))
                    if stuck_frac >= 0.75:
                        bar_col = _LIFE_DEAD          # imminent deadlock: red
                    elif stuck_frac >= 0.40:
                        bar_col = (230, 120,  20)     # orange
                    else:
                        bar_col = (241, 196,  15)     # yellow
                else:
                    # Normal time-remaining gradient
                    frac = time_frac
                    if frac > 0.5:
                        r_c = int(255 * (1.0 - frac) * 2)
                        g_c = 200
                    else:
                        r_c = 220
                        g_c = int(200 * frac * 2)
                    bar_col = (r_c, g_c, 30)
                    fill_w  = max(1, int(bar_w * frac))
            else:
                sv = a.status.value if hasattr(a.status, "value") else str(a.status)
                if sv == "crash":
                    bar_col, fill_w = _LIFE_DEAD,    bar_w
                elif sv == "success":
                    bar_col, fill_w = _LIFE_SUCCESS, bar_w
                else:   # stuck terminal
                    bar_col, fill_w = _LIFE_DEAD,    bar_w   # full red

            pygame.draw.rect(self.screen, bar_col, (x0, y0, fill_w, bar_h))
            pygame.draw.rect(self.screen, (90, 90, 90), (x0, y0, bar_w, bar_h), 1)

    # ── HUD ────────────────────────────────────────────────────────────────

    def _draw_hud(self, env) -> None:
        """Top-left HUD: step, regime, mode, scenario, N, sigma."""
        lines = [
            f"Step {env.step_count}/{env.horizon}",
            f"Regime {env.spec.regime}  {env.spec.aggregation}",
            f"{env.spec.experiment}/{env.spec.scenario}  N={env.spec.fleet_size}  σ={env.spec.sigma}",
            f"msgs={env.total_messages}",
        ]
        y = 4
        for text in lines:
            surf = self._font_lg.render(text, True, _TEXT_COLOUR)
            bg   = pygame.Surface(
                (surf.get_width() + 8, surf.get_height() + 2),
                pygame.SRCALPHA)
            bg.fill((255, 255, 255, 175))
            self.screen.blit(bg, (2, y))
            self.screen.blit(surf, (6, y))
            y += surf.get_height() + 2

        # Legend: archetype colour key — bottom-left corner
        self._draw_legend()

    def _draw_legend(self) -> None:
        """Small archetype colour legend in the bottom-left corner."""
        cp    = self.cell_px
        items = [
            ("A1", "High-cap"),
            ("A5", "Legacy"),
            ("A7", "EMCON"),
        ]
        x0 = 4
        y0 = self.size - len(items) * (cp // 2 + 3) - 4
        for arch, label in items:
            colour = _ARCHETYPE_COLOURS.get(arch, _DEFAULT_AGENT_COLOUR)
            sq_r   = pygame.Rect(x0, y0, cp // 2, cp // 2)
            pygame.draw.rect(self.screen, colour, sq_r)
            txt = self._font_xs.render(f" {arch} {label}", True, _TEXT_COLOUR)
            bg  = pygame.Surface(
                (txt.get_width() + 2, txt.get_height()), pygame.SRCALPHA)
            bg.fill((255, 255, 255, 160))
            self.screen.blit(bg, (x0 + cp // 2 + 2, y0))
            self.screen.blit(txt, (x0 + cp // 2 + 2, y0))
            y0 += cp // 2 + 3

    # ── Utility ────────────────────────────────────────────────────────────

    @staticmethod
    def _auto_path() -> Path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Path("results") / "videos" / f"episode_{ts}.mp4"
