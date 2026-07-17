"""M3 — Encounter Safety Rate (§7.2)."""

from __future__ import annotations

from metrics._common import chebyshev


def m3_encounter_safety(result, d_enc: int = 3, d_safe: int = 2) -> float:
    """Fraction of encounter time-steps at which d ≥ d_safe.

    An encounter is any pair with ``d ≤ d_enc`` on a given step.
    ``d_enc`` defaults to 3 to match the archetype encounter radius.
    """
    n_encounters = 0
    n_safe = 0
    ids = list(result.paths.keys())
    max_t = max(len(p) for p in result.paths.values())
    for t in range(max_t):
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                pa = result.paths[a][min(t, len(result.paths[a]) - 1)]
                pb = result.paths[b][min(t, len(result.paths[b]) - 1)]
                d = chebyshev(pa, pb)
                if d <= d_enc:
                    n_encounters += 1
                    if d >= d_safe:
                        n_safe += 1
    return n_safe / n_encounters if n_encounters > 0 else 1.0
