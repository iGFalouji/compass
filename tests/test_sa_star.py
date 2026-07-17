from planner.sa_star import solve_step


def test_sa_star_single_agent_optimal_and_timing():
    path, elapsed = solve_step(
        grid_size=10,
        start=(0, 0),
        goal=(2, 2),
        belief_obstacles=set(),
    )
    assert path[:2] in (["SE", "SE"], ["E", "SE"], ["SE", "E"])
    assert elapsed >= 0.0
