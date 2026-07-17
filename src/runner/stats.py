"""Statistical tests for COMPASS experiment analysis.

Goal
----
Provide all inferential and effect-size statistics described in the
paper.  Functions are stateless and operate on raw numpy arrays so they
can be applied to any metric from the Parquet output table.

Functions
---------
kruskal_wallis(*groups) -> (statistic, p_value)
    Non-parametric one-way test (H statistic, p value).
    Use when comparing ≥3 independent groups on a single metric.
dunn_posthoc(groups, labels, alpha) -> pd.DataFrame
    Dunn pairwise post-hoc with Bonferroni correction.
    Returns DataFrame of adjusted p-values; marks significant pairs.
cohens_d(a, b) -> float
    Standardised mean difference (pooled std); effect size for two groups.
cliffs_delta(a, b) -> float
    Non-parametric effect size in [−1, +1]; avoids normality assumption.
bootstrap_ci(data, statistic, n_resamples, confidence, method) -> (lo, hi)
    Bootstrap confidence interval; method='BCa' (bias-corrected accelerated)
    with n_resamples=10,000 and confidence=0.95 as paper defaults.
    Returns (lower_bound, upper_bound) tuple.

Usage
-----
    stat, p = kruskal_wallis(group_A, group_B, group_C)
    if p < 0.05:
        dunn_posthoc([group_A, group_B, group_C], ['A','B','C'])
    ci = bootstrap_ci(group_A, np.mean)

References
----------
outlines_2.tex §7.1 (statistical analysis protocol).
Conover (1999) Practical Nonparametric Statistics, 3rd ed.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import stats


def kruskal_wallis(*groups: np.ndarray) -> tuple[float, float]:
    """Run Kruskal-Wallis H-test across groups.

    Returns (H-statistic, p-value).
    """
    valid = [g for g in groups if len(g) > 0]
    if len(valid) < 2:
        return 0.0, 1.0
    stat, p = stats.kruskal(*valid)
    return float(stat), float(p)


def dunn_posthoc(
    groups: list[np.ndarray],
    labels: Optional[list[str]] = None,
    alpha: float = 0.05,
) -> dict[tuple[str, str], dict]:
    """Dunn's test for pairwise comparisons after Kruskal-Wallis.

    Returns dict of (group_a, group_b) → {z, p, significant}.
    Uses Bonferroni correction.
    """
    if labels is None:
        labels = [str(i) for i in range(len(groups))]

    # Combine all data and compute ranks
    all_data = np.concatenate(groups)
    all_ranks = stats.rankdata(all_data)

    # Split ranks back
    cum = 0
    group_ranks = []
    for g in groups:
        group_ranks.append(all_ranks[cum:cum + len(g)])
        cum += len(g)

    N = len(all_data)
    k = len(groups)
    n_comparisons = k * (k - 1) // 2

    results: dict[tuple[str, str], dict] = {}
    for i in range(k):
        for j in range(i + 1, k):
            ni, nj = len(groups[i]), len(groups[j])
            mean_ri = np.mean(group_ranks[i])
            mean_rj = np.mean(group_ranks[j])

            # Variance term
            var = (N * (N + 1) / 12.0) * (1.0 / ni + 1.0 / nj)
            if var <= 0:
                continue
            z = (mean_ri - mean_rj) / np.sqrt(var)
            p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
            p_adj = min(p * n_comparisons, 1.0)  # Bonferroni

            results[(labels[i], labels[j])] = {
                "z": float(z),
                "p_raw": float(p),
                "p_adjusted": float(p_adj),
                "significant": p_adj < alpha,
            }

    return results


def cohens_d(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Cohen's d effect size (pooled std)."""
    na, nb = len(group_a), len(group_b)
    if na < 2 or nb < 2:
        return 0.0
    mean_a, mean_b = np.mean(group_a), np.mean(group_b)
    var_a, var_b = np.var(group_a, ddof=1), np.var(group_b, ddof=1)
    pooled_std = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2))
    if pooled_std < 1e-10:
        return 0.0
    return float((mean_a - mean_b) / pooled_std)


def cliffs_delta(group_a: np.ndarray, group_b: np.ndarray) -> float:
    """Cliff's δ non-parametric effect size.

    δ = (#{a > b} - #{a < b}) / (n_a × n_b)
    """
    na, nb = len(group_a), len(group_b)
    if na == 0 or nb == 0:
        return 0.0
    more = 0
    less = 0
    for a in group_a:
        for b in group_b:
            if a > b:
                more += 1
            elif a < b:
                less += 1
    return float((more - less) / (na * nb))


def bootstrap_ci(
    data: np.ndarray,
    statistic=np.mean,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    method: str = "bca",
    rng: Optional[np.random.Generator] = None,
) -> tuple[float, float]:
    """Bootstrap confidence interval (BCa or percentile).

    Returns (lower, upper) bounds.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    n = len(data)
    if n < 2:
        val = statistic(data) if n > 0 else 0.0
        return (val, val)

    # Generate bootstrap samples
    boot_stats = np.empty(n_resamples)
    for i in range(n_resamples):
        sample = rng.choice(data, size=n, replace=True)
        boot_stats[i] = statistic(sample)

    alpha = 1 - confidence

    if method == "percentile":
        lo = np.percentile(boot_stats, 100 * alpha / 2)
        hi = np.percentile(boot_stats, 100 * (1 - alpha / 2))
        return (float(lo), float(hi))

    # BCa method
    theta_hat = statistic(data)

    # Bias correction
    z0 = stats.norm.ppf(np.mean(boot_stats < theta_hat))

    # Acceleration (jackknife)
    jackknife = np.empty(n)
    for i in range(n):
        jack_sample = np.delete(data, i)
        jackknife[i] = statistic(jack_sample)
    jack_mean = np.mean(jackknife)
    num = np.sum((jack_mean - jackknife) ** 3)
    denom = 6.0 * (np.sum((jack_mean - jackknife) ** 2) ** 1.5)
    a_hat = num / denom if abs(denom) > 1e-10 else 0.0

    # Adjusted percentiles
    z_alpha_lo = stats.norm.ppf(alpha / 2)
    z_alpha_hi = stats.norm.ppf(1 - alpha / 2)

    def _adj(z_val):
        numer = z0 + z_val
        if not np.isfinite(numer) or not np.isfinite(a_hat):
            return z_val
        denom = 1 - a_hat * numer
        if abs(denom) < 1e-10:
            return z_val
        return z0 + numer / denom

    p_lo = float(stats.norm.cdf(_adj(z_alpha_lo)))
    p_hi = float(stats.norm.cdf(_adj(z_alpha_hi)))
    if not np.isfinite(p_lo) or not np.isfinite(p_hi):
        lo = np.percentile(boot_stats, 100 * alpha / 2)
        hi = np.percentile(boot_stats, 100 * (1 - alpha / 2))
        return (float(lo), float(hi))
    p_lo = min(max(p_lo, 0.0), 1.0)
    p_hi = min(max(p_hi, 0.0), 1.0)
    if p_hi < p_lo:
        p_lo, p_hi = p_hi, p_lo

    lo = np.percentile(boot_stats, 100 * p_lo)
    hi = np.percentile(boot_stats, 100 * p_hi)
    return (float(lo), float(hi))
