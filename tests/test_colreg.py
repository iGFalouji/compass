from types import SimpleNamespace

from planner.colreg.rules import cascade_direction


def test_colreg_cascade_reaches_stay_when_blocked():
    action, tried = cascade_direction(
        "E",
        occupied_cells={(1, 2), (0, 2), (2, 2), (2, 1)},
        agent_pos=(1, 1),
        grid_size=3,
    )
    assert action == "stay"
    assert "stay" in tried
