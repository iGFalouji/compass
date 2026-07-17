"""Discrete 8-compass COLREG encounter helpers.

Exposes :func:`classify_rule` (Rule 13/14/15/fallback) and the geometric
predicates ``is_on_starboard`` / ``is_overtaker`` used by
:func:`planner.colreg.rules._give_way_agent` to decide which vessel
must keep out of the way.

Row-down grid convention
------------------------
Rows increase southwards; columns increase eastwards.  A unit heading
vector points (dr, dc) where N=(−1,0), E=(0,1), S=(1,0), W=(0,−1).
A vessel's *starboard* direction is 90° clockwise from its heading,
which in (dr, dc) notation maps to ``(dc, -dr)``:

* Heading N=(−1,0) → starboard (0,1)=E  ✓
* Heading E=(0,1)  → starboard (1,0)=S  ✓
* Heading S=(1,0)  → starboard (0,−1)=W ✓
* Heading W=(0,−1) → starboard (−1,0)=N ✓
"""

from __future__ import annotations

import math
from typing import Literal

from env.agent import Agent, DIRECTION_DELTAS

EncounterRule = Literal[
    "Rule15_Crossing", "Rule14_HeadOn", "Rule13_Overtaking", "Fallback_Index",
]

HEADING_DEG = {
    "N": 0, "NE": 45, "E": 90, "SE": 135,
    "S": 180, "SW": 225, "W": 270, "NW": 315, "stay": 0,
}


def heading_deg(agent: Agent) -> int:
    return HEADING_DEG.get(agent.heading, 0)


def heading_vector(agent: Agent) -> tuple[int, int]:
    return DIRECTION_DELTAS.get(agent.heading, (0, 0))


def relative_heading_deg(a: Agent, b: Agent) -> float:
    """Relative course angle in [-180, 180)."""
    delta = (heading_deg(b) - heading_deg(a) + 180) % 360 - 180
    return float(delta)


def distance_cells(a: Agent, b: Agent) -> float:
    dr = a.position[0] - b.position[0]
    dc = a.position[1] - b.position[1]
    return math.sqrt(dr * dr + dc * dc)


def encounter_radius_between(a: Agent, b: Agent) -> int:
    """Pairwise encounter radius = max of the two agents' configs."""
    ra = int(getattr(a.archetype, "encounter_radius_cells", 3))
    rb = int(getattr(b.archetype, "encounter_radius_cells", 3))
    return max(ra, rb)


def within_encounter_region(a: Agent, b: Agent) -> bool:
    return distance_cells(a, b) <= encounter_radius_between(a, b)


def is_on_starboard(a: Agent, b: Agent) -> bool:
    """True if ``b`` lies on ``a``'s starboard side.

    Starboard of heading (dr, dc) is the unit vector (dc, -dr).  A point
    is on the starboard side when the dot-product of the relative
    position with the starboard vector is strictly positive.
    """
    dr, dc = heading_vector(a)
    s_r, s_c = dc, -dr
    rel_r = b.position[0] - a.position[0]
    rel_c = b.position[1] - a.position[1]
    return (s_r * rel_r + s_c * rel_c) > 0


def is_overtaker(a: Agent, b: Agent) -> bool:
    """True if ``a`` is overtaking ``b`` (approaching from astern).

    ``a`` is behind ``b`` iff the relative position vector (b - a)
    has positive component along b's heading (i.e. a is in b's
    rear-half plane) AND the heading angles are similar (< 22.5° off
    after the 180° wrap-around defined by Rule 13).
    """
    rel = abs(relative_heading_deg(a, b))
    if rel <= 157.5:
        return False
    bdr, bdc = heading_vector(b)
    ab_r = b.position[0] - a.position[0]
    ab_c = b.position[1] - a.position[1]
    # a is behind b when (b-a) projects positively onto b's heading.
    return (bdr * ab_r + bdc * ab_c) > 0


def classify_rule(a: Agent, b: Agent) -> EncounterRule:
    rel = abs(relative_heading_deg(a, b))
    if 165 <= rel <= 195:
        return "Rule14_HeadOn"
    if rel > 157.5:
        return "Rule13_Overtaking"
    if rel < 90:
        return "Rule15_Crossing"
    return "Fallback_Index"
