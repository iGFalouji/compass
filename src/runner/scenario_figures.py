"""Per-scenario plotly figures (IEEE single-column format) + per-seed aggregates.

After a sweep finishes, :func:`generate_scenario_figures` walks the
run-level ``metrics.parquet`` and emits a rich plot catalogue per
``(experiment, scenario, seed_index)`` cell, plus a separate
``aggregated_by_seed/seed{NNN}/`` bundle per seed_index that overlays
all scenarios sharing that seed.

Output layout
-------------

::

    <output_root>/<run_id>/
        E1_S1_seed000/
            data.parquet                       # rows used for these plots
            data_aggregated.parquet            # mean/std per condition
            *.pdf  *.png                       # IEEE single-column figures
        E1_S1_seed001/...
        E1_Baseline-E1_seed000/...             # CBS oracle rows
        ...
        aggregated_by_seed/
            seed000/
                data.parquet
                data_aggregated.parquet
                *.pdf  *.png
            seed001/...

Plot catalogue (per scenario seed, when the data supports it)
-------------------------------------------------------------

* Box + violin: metric by aggregation mode
* Lines: metric vs sigma, one trace per mode (with shaded ±SD bands)
* Lines: metric vs fleet size N, per mode
* Heatmap: mode × sigma → mean(metric)
* Bar chart: mean ± 95% bootstrap CI per (mode, ttl) condition
* ECDF overlay per mode
* Scatter: PE vs NSR coloured by mode, sized by N
* Radar/polar: normalised multi-metric profile per mode
* Faceted small-multiples: metric vs sigma, faceted by N
* Dual-axis: NSR + COR by mode (cooperation vs cost)
* CCR heatmap (mode × regime)  — IEEE Fig 2 inspiration

Format
------

IEEE single-column: 3.5 in × 2.5 in equivalent (525 × 375 px).  PDFs
are vector via kaleido; PNGs are 2× scaled (1050 × 750) for poster
preview.  Fonts are Times-family at 9 pt, matching IEEE submission
templates.

Dependencies: ``plotly``, ``kaleido`` (0.2.1 pinned in pyproject), and
``pandas``.  ``statsmodels`` is used for ECDF (with a numpy fallback).

CLI
---

``python -m runner.scenario_figures --run-root <path> [--output <dir>]``

The CLI reads ``<run-root>/metrics.parquet`` and writes plot trees
under ``<output>/<basename(run-root)>/``.  Defaults to
``<run-root>/plotly_figures``.  On the university server, point
``--output`` at ``/data-project/marine/compass/plotly_figures``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
    import plotly.express as px
    import plotly.io as pio
    _PLOTLY_OK = True
except Exception as _exc:  # pragma: no cover
    _PLOTLY_OK = False
    _PLOTLY_IMPORT_ERROR = _exc

_LOG = logging.getLogger(__name__)


# ── IEEE single-column dimensions ───────────────────────────────────────────
# A single-column figure is ~3.5" wide.  The pixel canvas is 525 × 375
# (1.5×) which kaleido renders at scale=2 to give a ~1050×750-pixel PNG
# and a clean vector PDF that drops directly into a single column.
IEEE_WIDTH_PX = 525
IEEE_HEIGHT_PX = 375
EXPORT_SCALE = 2

PLOTLY_TEMPLATE = "plotly_white"
FONT_FAMILY = "Times New Roman, Times, serif"
FONT_SIZE = 9

# Mode colour palette stable across plots.
MODE_COLORS = {
    "SELF":       "#1f77b4",
    "UMEAN":      "#2ca02c",
    "TRUST":      "#ff7f0e",
    "REPUTATION": "#9467bd",
    "CBS":        "#d62728",
}

# Metrics catalogue for per-metric panels: (column, axis label).
# Missing columns are skipped silently.
_METRICS: list[tuple[str, str]] = [
    ("M1_NSR",          "Navigation success rate"),
    ("M2_PE_mean",      "Path efficiency"),
    ("M3_ESR",          "Encounter safety rate"),
    ("M4_CCR",          "Collective coverage"),
    ("M5_BMA_mean",     "Belief-map accuracy (F1)"),
    ("M6_BMC_mean",     "Belief-map coverage"),
    ("M7_ENT_mean",     "Belief entropy"),
    ("M8_CV",           "Consensus variation"),
    ("M9_COR",          "Communication overhead"),
    ("M11_CRep",        "Cross-reputation diff"),
    ("M12_SRep",        "Self-reputation stability"),
    ("M13_SPL",         "Success-weighted path length"),
    ("M14_CC_mean",     "Connected components"),
    ("M15_MSI",         "Map-sharing index"),
    ("M16_RR",          "Reversal rate"),
    ("M17_PL_dec",      "Planning latency dec (s)"),
    ("M17_PL_CBS",      "Planning latency CBS (s)"),
    ("M18_IPD",         "Intra-fleet path divergence"),
    ("crash_rate",      "Crash rate"),
    ("stuck_rate",      "Stuck rate"),
    ("D1_TA",           "Trust accuracy diff"),
    ("D3_EBU",          "Effective belief utilisation"),
    ("D4_CUR",          "Communication utility"),
    ("D5_NR_proxy",     "Network reach proxy"),
]

# Headline metrics used in the radar / scatter plots.  Higher = better
# unless flagged in HEADLINE_LOWER.  Normalisation: per-cell min-max
# across the grouping (mode), so the radar always spans 0..1.
HEADLINE_METRICS = [
    "M1_NSR", "M2_PE_mean", "M3_ESR", "M5_BMA_mean", "M13_SPL",
]
HEADLINE_LOWER = {"crash_rate", "stuck_rate", "M9_COR",
                  "M16_RR", "M17_PL_dec", "M18_IPD"}


# ── Helpers ─────────────────────────────────────────────────────────────────

def _check_plotly() -> bool:
    if not _PLOTLY_OK:
        _LOG.warning(
            "[scenario-figs] plotly/kaleido import failed: %s — skipping",
            _PLOTLY_IMPORT_ERROR,
        )
    return _PLOTLY_OK


def _ieee_layout(fig: "go.Figure", title: str = "") -> "go.Figure":
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        font=dict(family=FONT_FAMILY, size=FONT_SIZE, color="#222"),
        title=dict(text=title, font=dict(size=FONT_SIZE + 1),
                   x=0.5, xanchor="center", y=0.98),
        margin=dict(l=55, r=20, t=35, b=45),
        legend=dict(font=dict(size=FONT_SIZE - 1), bgcolor="rgba(255,255,255,0.7)",
                    bordercolor="#ccc", borderwidth=0.5),
        width=IEEE_WIDTH_PX, height=IEEE_HEIGHT_PX,
        plot_bgcolor="white",
    )
    fig.update_xaxes(showline=True, linewidth=0.7, linecolor="#444",
                     mirror=True, gridcolor="#eee", zerolinecolor="#ccc")
    fig.update_yaxes(showline=True, linewidth=0.7, linecolor="#444",
                     mirror=True, gridcolor="#eee", zerolinecolor="#ccc")
    return fig


# Disable kaleido entirely after the first hard failure.  This protects
# against systems where kaleido's subprocess hangs (notably some Windows
# installs); subsequent calls fall back to HTML so the run still
# produces inspectable figures and the data parquets.
_KALEIDO_BROKEN = False


def _save(fig: "go.Figure", base: Path) -> None:
    """Write fig as a per-plot folder containing the PDF + PNG pair.

    For ``base = .../E1_S1_seed000/M1_NSR_violin_by_mode``, writes::

        .../E1_S1_seed000/M1_NSR_violin_by_mode/
            M1_NSR_violin_by_mode.pdf
            M1_NSR_violin_by_mode.png

    Each plot lives in its own folder so the PDF and PNG of the same
    figure stay together.  HTML fallback is used when kaleido fails.
    """
    global _KALEIDO_BROKEN
    plot_dir = base               # treat the basename as the folder
    plot_dir.mkdir(parents=True, exist_ok=True)
    pdf = plot_dir / f"{base.name}.pdf"
    png = plot_dir / f"{base.name}.png"
    html = plot_dir / f"{base.name}.html"

    if not _KALEIDO_BROKEN:
        try:
            pio.write_image(
                fig, str(pdf), engine="kaleido",
                width=IEEE_WIDTH_PX, height=IEEE_HEIGHT_PX, scale=EXPORT_SCALE,
            )
            pio.write_image(
                fig, str(png), engine="kaleido",
                width=IEEE_WIDTH_PX, height=IEEE_HEIGHT_PX, scale=EXPORT_SCALE,
            )
            return
        except Exception as exc:  # pragma: no cover
            _LOG.warning(
                "[scenario-figs] kaleido failed for %s (%s) — "
                "falling back to HTML-only output for the rest of this run",
                base, exc,
            )
            _KALEIDO_BROKEN = True
    # Fallback: HTML.  Inspectable in any browser; never hangs.
    try:
        fig.write_html(str(html), include_plotlyjs="cdn", full_html=False)
    except Exception as exc:  # pragma: no cover
        _LOG.warning("[scenario-figs] HTML fallback failed for %s: %s", base, exc)


def _bootstrap_ci(values: np.ndarray, n_resamples: int = 2000,
                  alpha: float = 0.05, rng: np.random.Generator | None = None
                  ) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean.  Cheap version for plotting."""
    if len(values) < 2:
        v = float(values[0]) if len(values) else 0.0
        return v, v
    rng = rng or np.random.default_rng(0)
    means = rng.choice(values, size=(n_resamples, len(values)), replace=True).mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return lo, hi


def _has_col(df: pd.DataFrame, *cols: str) -> bool:
    return all(c in df.columns for c in cols)


def _aggregate_table(df: pd.DataFrame, group_cols: list[str],
                     metric_cols: list[str]) -> pd.DataFrame:
    """Compute mean/std/count for each metric over the grouping."""
    metric_cols = [c for c in metric_cols if c in df.columns]
    if not metric_cols:
        return pd.DataFrame()
    agg = df.groupby(group_cols)[metric_cols].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{stat}" for m, stat in agg.columns]
    return agg.reset_index()


# ── Plot builders ───────────────────────────────────────────────────────────

def _box_violin_by_mode(df: pd.DataFrame, metric: str, label: str,
                        out_base: Path) -> None:
    if not _has_col(df, metric, "aggregation"):
        return
    sub = df[[metric, "aggregation"]].dropna()
    if sub.empty:
        return
    modes = sorted(sub["aggregation"].unique())
    fig = go.Figure()
    for mode in modes:
        vals = sub.loc[sub["aggregation"] == mode, metric].to_numpy()
        if len(vals) == 0:
            continue
        fig.add_trace(go.Violin(
            y=vals, name=str(mode), box_visible=True, meanline_visible=True,
            line=dict(color=MODE_COLORS.get(str(mode), "#444"), width=1),
            fillcolor=MODE_COLORS.get(str(mode), "#aaa"),
            opacity=0.45, points="outliers", marker=dict(size=3),
            showlegend=False,
        ))
    fig.update_layout(yaxis_title=label, xaxis_title="aggregation mode")
    _ieee_layout(fig, title=f"{metric} distribution by mode")
    _save(fig, out_base)


def _lines_metric_vs_x(df: pd.DataFrame, metric: str, label: str,
                       x_col: str, x_label: str, out_base: Path) -> None:
    if not _has_col(df, metric, x_col, "aggregation"):
        return
    sub = df[[metric, x_col, "aggregation"]].dropna()
    if sub.empty or sub[x_col].nunique() < 2:
        return
    fig = go.Figure()
    for mode, g in sub.groupby("aggregation"):
        agg = (g.groupby(x_col)[metric]
                 .agg(["mean", "std", "count"]).reset_index().sort_values(x_col))
        x = agg[x_col].astype(float).to_numpy()
        m = agg["mean"].to_numpy()
        s = agg["std"].fillna(0).to_numpy()
        color = MODE_COLORS.get(str(mode), "#444")
        # Shaded ±SD band
        fig.add_trace(go.Scatter(
            x=np.concatenate([x, x[::-1]]),
            y=np.concatenate([m + s, (m - s)[::-1]]),
            fill="toself", fillcolor=color, opacity=0.15,
            line=dict(width=0), hoverinfo="skip", showlegend=False,
        ))
        fig.add_trace(go.Scatter(
            x=x, y=m, mode="lines+markers", name=str(mode),
            line=dict(color=color, width=1.6),
            marker=dict(size=5, color=color),
        ))
    fig.update_layout(xaxis_title=x_label, yaxis_title=label)
    _ieee_layout(fig, title=f"{metric} vs {x_label} (mean ± SD)")
    _save(fig, out_base)


def _heatmap_mode_x(df: pd.DataFrame, metric: str, label: str,
                    x_col: str, x_label: str, out_base: Path) -> None:
    if not _has_col(df, metric, x_col, "aggregation"):
        return
    sub = df[[metric, x_col, "aggregation"]].dropna()
    if sub.empty:
        return
    pivot = sub.pivot_table(values=metric, index="aggregation",
                            columns=x_col, aggfunc="mean")
    if pivot.size == 0:
        return
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=[str(c) for c in pivot.columns],
        y=[str(r) for r in pivot.index],
        colorscale="Viridis",
        colorbar=dict(title=dict(text=label, font=dict(size=FONT_SIZE - 1)),
                      thickness=10, len=0.85),
        hovertemplate=("mode=%{y}<br>" + x_label + "=%{x}<br>"
                       + metric + "=%{z:.3f}<extra></extra>"),
    ))
    fig.update_layout(xaxis_title=x_label, yaxis_title="mode")
    _ieee_layout(fig, title=f"{metric}: mode × {x_label}")
    _save(fig, out_base)


def _bar_with_ci(df: pd.DataFrame, metric: str, label: str,
                 out_base: Path) -> None:
    """Mean ± 95% bootstrap CI per (mode × ttl) condition."""
    if not _has_col(df, metric, "aggregation"):
        return
    sub = df[[metric, "aggregation"] + (["ttl_payload"] if "ttl_payload" in df.columns else [])
             ].dropna(subset=[metric, "aggregation"])
    if sub.empty:
        return
    has_ttl = "ttl_payload" in sub.columns and sub["ttl_payload"].nunique() > 1
    fig = go.Figure()
    if has_ttl:
        for ttl, g in sub.groupby("ttl_payload"):
            modes = sorted(g["aggregation"].unique())
            means, errs_lo, errs_hi = [], [], []
            for mode in modes:
                vals = g.loc[g["aggregation"] == mode, metric].to_numpy()
                m = float(vals.mean()) if len(vals) else 0.0
                lo, hi = _bootstrap_ci(vals)
                means.append(m); errs_lo.append(m - lo); errs_hi.append(hi - m)
            fig.add_trace(go.Bar(
                x=modes, y=means,
                error_y=dict(type="data", symmetric=False,
                             array=errs_hi, arrayminus=errs_lo, thickness=0.8),
                name=f"TTL={int(ttl)}",
                marker=dict(line=dict(width=0.5, color="#222")),
            ))
        fig.update_layout(barmode="group")
    else:
        modes = sorted(sub["aggregation"].unique())
        means, errs_lo, errs_hi, colors = [], [], [], []
        for mode in modes:
            vals = sub.loc[sub["aggregation"] == mode, metric].to_numpy()
            m = float(vals.mean()) if len(vals) else 0.0
            lo, hi = _bootstrap_ci(vals)
            means.append(m); errs_lo.append(m - lo); errs_hi.append(hi - m)
            colors.append(MODE_COLORS.get(str(mode), "#888"))
        fig.add_trace(go.Bar(
            x=modes, y=means, marker_color=colors,
            error_y=dict(type="data", symmetric=False,
                         array=errs_hi, arrayminus=errs_lo, thickness=0.8),
            showlegend=False, marker=dict(line=dict(width=0.5, color="#222")),
        ))
    fig.update_layout(xaxis_title="aggregation mode", yaxis_title=label)
    _ieee_layout(fig, title=f"{metric} mean ± 95% CI")
    _save(fig, out_base)


def _ecdf_per_mode(df: pd.DataFrame, metric: str, label: str,
                   out_base: Path) -> None:
    if not _has_col(df, metric, "aggregation"):
        return
    sub = df[[metric, "aggregation"]].dropna()
    if sub.empty:
        return
    fig = go.Figure()
    for mode, g in sub.groupby("aggregation"):
        vals = np.sort(g[metric].to_numpy())
        if len(vals) < 2:
            continue
        y = np.arange(1, len(vals) + 1) / len(vals)
        fig.add_trace(go.Scatter(
            x=vals, y=y, mode="lines", name=str(mode),
            line=dict(color=MODE_COLORS.get(str(mode), "#444"), width=1.5,
                      shape="hv"),
        ))
    fig.update_layout(xaxis_title=label, yaxis_title="cumulative probability")
    _ieee_layout(fig, title=f"{metric} ECDF by mode")
    _save(fig, out_base)


def _facet_metric_vs_sigma_by_n(df: pd.DataFrame, metric: str, label: str,
                                out_base: Path) -> None:
    needed = ["sigma", "fleet_size", "aggregation", metric]
    if not _has_col(df, *needed):
        return
    sub = df[needed].dropna()
    if sub.empty or sub["sigma"].nunique() < 2 or sub["fleet_size"].nunique() < 2:
        return
    agg = (sub.groupby(["fleet_size", "sigma", "aggregation"])[metric]
              .mean().reset_index())
    fig = px.line(
        agg, x="sigma", y=metric, color="aggregation",
        facet_col="fleet_size", markers=True,
        color_discrete_map=MODE_COLORS,
        category_orders={"aggregation": list(MODE_COLORS.keys())},
    )
    fig.for_each_annotation(lambda a: a.update(text=a.text.replace("fleet_size=", "N=")))
    fig.update_layout(yaxis_title=label, legend_title="mode")
    _ieee_layout(fig, title=f"{metric} vs sigma, faceted by N")
    fig.update_layout(width=IEEE_WIDTH_PX, height=IEEE_HEIGHT_PX)
    _save(fig, out_base)


def _scatter_pe_nsr(df: pd.DataFrame, out_base: Path) -> None:
    needed = ["M1_NSR", "M2_PE_mean", "aggregation"]
    if not _has_col(df, *needed):
        return
    sub = df[needed + (["fleet_size"] if "fleet_size" in df.columns else [])].dropna()
    if sub.empty:
        return
    fig = px.scatter(
        sub, x="M1_NSR", y="M2_PE_mean", color="aggregation",
        size="fleet_size" if "fleet_size" in sub.columns else None,
        size_max=12, opacity=0.75,
        color_discrete_map=MODE_COLORS,
        category_orders={"aggregation": list(MODE_COLORS.keys())},
    )
    fig.update_layout(xaxis_title="NSR", yaxis_title="PE")
    _ieee_layout(fig, title="PE vs NSR (size = N)")
    _save(fig, out_base)


def _radar_modes(df: pd.DataFrame, out_base: Path) -> None:
    """Normalised multi-metric radar, one trace per aggregation mode."""
    cols = [c for c in HEADLINE_METRICS if c in df.columns]
    if "aggregation" not in df.columns or len(cols) < 3:
        return
    means = df.groupby("aggregation")[cols].mean(numeric_only=True)
    if means.empty:
        return
    # Per-metric min-max normalisation; flip lower-is-better.
    norm = means.copy()
    for c in cols:
        col = norm[c]
        rng = col.max() - col.min()
        if rng <= 1e-12:
            norm[c] = 0.5
        else:
            norm[c] = (col - col.min()) / rng
        if c in HEADLINE_LOWER:
            norm[c] = 1.0 - norm[c]
    fig = go.Figure()
    for mode in norm.index:
        r = norm.loc[mode, cols].tolist() + [norm.loc[mode, cols[0]]]
        theta = cols + [cols[0]]
        fig.add_trace(go.Scatterpolar(
            r=r, theta=theta, fill="toself",
            name=str(mode), opacity=0.45,
            line=dict(color=MODE_COLORS.get(str(mode), "#444"), width=1.4),
        ))
    fig.update_layout(
        polar=dict(radialaxis=dict(range=[0, 1], visible=True,
                                    tickfont=dict(size=FONT_SIZE - 2))),
    )
    _ieee_layout(fig, title="Headline metric profile (normalised)")
    _save(fig, out_base)


def _dual_axis_nsr_cor(df: pd.DataFrame, out_base: Path) -> None:
    if "aggregation" not in df.columns:
        return
    sub = df[[c for c in ["aggregation", "M1_NSR", "M9_COR"] if c in df.columns]].dropna()
    if sub.empty or "M1_NSR" not in sub.columns or "M9_COR" not in sub.columns:
        return
    agg = sub.groupby("aggregation").mean(numeric_only=True).reset_index()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=agg["aggregation"], y=agg["M1_NSR"], name="NSR",
        marker_color="#1f77b4", yaxis="y",
    ))
    fig.add_trace(go.Scatter(
        x=agg["aggregation"], y=agg["M9_COR"], name="COR",
        mode="lines+markers", marker=dict(size=7, color="#d62728"),
        line=dict(color="#d62728", width=1.6), yaxis="y2",
    ))
    fig.update_layout(
        xaxis_title="aggregation mode",
        yaxis=dict(title=dict(text="NSR", font=dict(color="#1f77b4")),
                   tickfont=dict(color="#1f77b4")),
        yaxis2=dict(title=dict(text="COR", font=dict(color="#d62728")),
                    tickfont=dict(color="#d62728"),
                    overlaying="y", side="right", showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1),
    )
    _ieee_layout(fig, title="Cooperation vs cost: NSR / COR by mode")
    _save(fig, out_base)


def _heatmap_mode_regime(df: pd.DataFrame, metric: str, label: str,
                         out_base: Path) -> None:
    if not _has_col(df, metric, "aggregation", "regime"):
        return
    sub = df[[metric, "aggregation", "regime"]].dropna()
    if sub.empty or sub["regime"].nunique() < 2:
        return
    pivot = sub.pivot_table(values=metric, index="aggregation",
                            columns="regime", aggfunc="mean")
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=[str(c) for c in pivot.columns],
        y=[str(r) for r in pivot.index],
        colorscale="RdYlGn",
        colorbar=dict(title=dict(text=label, font=dict(size=FONT_SIZE - 1)),
                      thickness=10, len=0.85),
        hovertemplate="mode=%{y}<br>regime=%{x}<br>" + metric +
                      "=%{z:.3f}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="regime", yaxis_title="mode")
    _ieee_layout(fig, title=f"{metric}: mode × regime")
    _save(fig, out_base)


def _bar_scenario_means(df: pd.DataFrame, metric: str, label: str,
                        out_base: Path) -> None:
    """For aggregated-by-seed plots: bar of metric mean per scenario."""
    if not _has_col(df, metric, "scenario"):
        return
    sub = df[[metric, "scenario"]].dropna()
    if sub.empty or sub["scenario"].nunique() < 2:
        return
    agg = (sub.groupby("scenario")[metric]
              .agg(["mean", "std", "count"]).reset_index()
              .sort_values("scenario"))
    fig = go.Figure(go.Bar(
        x=agg["scenario"], y=agg["mean"],
        error_y=dict(type="data", array=agg["std"].fillna(0), thickness=0.8),
        marker=dict(color="#4c72b0", line=dict(width=0.5, color="#222")),
        showlegend=False,
    ))
    fig.update_layout(xaxis_title="scenario", yaxis_title=label,
                      xaxis_tickangle=-30)
    _ieee_layout(fig, title=f"{metric} mean ± SD across scenarios")
    _save(fig, out_base)


# ── Per-condition (single-episode) plots ───────────────────────────────────


def _sigma_tag(value: float) -> str:
    """Mirror of runner.paths._sigma_tag for condition folder names."""
    iv = int(value)
    return f"sigma{iv}" if float(iv) == float(value) else f"sigma{value}"


def _condition_folder_name(row: pd.Series) -> str:
    """Replicate :func:`runner.paths.condition_folder_name` from a row."""
    n = f"N{int(row['fleet_size']):02d}"
    is_cbs = (str(row.get("architecture", "")).lower() == "cbs"
              or str(row.get("aggregation", "")) == "CBS")
    sigma_val = float(row.get("sigma", 0.0))
    if is_cbs and "sigma" in row.index:
        # CBS rows store oracle noise in the same sigma column when written by the runner.
        sigma_val = float(row.get("sigma", 0.0))
    mode = "CBS" if is_cbs else str(row.get("aggregation", "SELF"))
    ttl = "ttlNA" if is_cbs else f"ttl{int(row.get('ttl_payload', 1))}"
    return f"{n}_{_sigma_tag(sigma_val)}_mode{mode}_{ttl}"


def _episode_folder_name(row: pd.Series) -> str:
    return (
        f"{row['experiment']}_{row['scenario']}"
        f"_seed{int(row['seed_index']):03d}"
    )


def _load_episode_result(source_root: Path, row: pd.Series):
    """Locate and unpickle ``episode_result.pkl`` for *row*; ``None`` on miss."""
    import pickle
    candidates = [
        source_root / _episode_folder_name(row) / _condition_folder_name(row)
                    / "metrics" / "episode_result.pkl",
    ]
    if "condition_dir" in row.index and isinstance(row["condition_dir"], str):
        candidates.insert(0, Path(row["condition_dir"]) / "metrics" / "episode_result.pkl")
    for path in candidates:
        if path.exists():
            try:
                with path.open("rb") as fh:
                    return pickle.load(fh)
            except Exception as exc:  # pragma: no cover
                _LOG.warning("[scenario-figs] could not unpickle %s: %s", path, exc)
                return None
    return None


def _plot_trajectories(result, out_base: Path) -> None:
    """Per-agent paths overlaid on the obstacle grid (single episode)."""
    paths = getattr(result, "paths", None)
    grid = getattr(result, "grid_obstacle_mask", None)
    if paths is None or grid is None:
        return
    n = grid.shape[0]
    fig = go.Figure()
    obs_r, obs_c = np.where(grid != 0)
    if len(obs_r):
        fig.add_trace(go.Scatter(
            x=obs_c.tolist(), y=obs_r.tolist(), mode="markers",
            marker=dict(symbol="square", size=4, color="#444"),
            name="obstacle", hoverinfo="skip", showlegend=False,
        ))
    palette = px.colors.qualitative.Dark24
    statuses = getattr(result, "statuses", {}) or {}
    starts = getattr(result, "starts", {}) or {}
    goals = getattr(result, "goals", {}) or {}
    for i, aid in enumerate(sorted(paths.keys())):
        pth = paths[aid]
        if not pth:
            continue
        ys = [p[0] for p in pth]
        xs = [p[1] for p in pth]
        col = palette[i % len(palette)]
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="lines",
            line=dict(color=col, width=1.4),
            name=f"A{aid} ({statuses.get(aid, '?')})",
            opacity=0.85,
        ))
        if aid in starts:
            sr, sc = starts[aid]
            fig.add_trace(go.Scatter(
                x=[sc], y=[sr], mode="markers", showlegend=False,
                marker=dict(symbol="triangle-up", size=8, color=col,
                            line=dict(color="white", width=0.6)),
                hoverinfo="skip",
            ))
        if aid in goals:
            gr, gc = goals[aid]
            fig.add_trace(go.Scatter(
                x=[gc], y=[gr], mode="markers", showlegend=False,
                marker=dict(symbol="star", size=10, color=col,
                            line=dict(color="white", width=0.6)),
                hoverinfo="skip",
            ))
    fig.update_layout(
        xaxis=dict(range=[-0.5, n - 0.5], title="column"),
        yaxis=dict(range=[n - 0.5, -0.5], title="row",
                   scaleanchor="x", scaleratio=1),
        legend=dict(font=dict(size=FONT_SIZE - 2)),
    )
    _ieee_layout(fig, title="Agent trajectories (▲ start · ★ goal)")
    _save(fig, out_base)


def _plot_agent_matrix(matrix_dict: dict, title: str, label: str,
                       out_base: Path, colorscale: str = "Viridis") -> None:
    """Heatmap of a per-agent×agent map (e.g. trust, reputation)."""
    if not matrix_dict:
        return
    aids = sorted(matrix_dict.keys())
    n = len(aids)
    if n == 0:
        return
    z = np.full((n, n), np.nan, dtype=float)
    for i, ai in enumerate(aids):
        inner = matrix_dict[ai] or {}
        for j, aj in enumerate(aids):
            v = inner.get(aj)
            if v is None:
                continue
            try:
                z[i, j] = float(v)
            except (TypeError, ValueError):
                continue
    if np.isnan(z).all():
        return
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"A{a}" for a in aids], y=[f"A{a}" for a in aids],
        colorscale=colorscale, zmin=0.0, zmax=1.0,
        colorbar=dict(title=dict(text=label, font=dict(size=FONT_SIZE - 1)),
                      thickness=10, len=0.85),
        hovertemplate="i=%{y}<br>j=%{x}<br>" + label + "=%{z:.3f}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="target agent j", yaxis_title="owner i")
    _ieee_layout(fig, title=title)
    _save(fig, out_base)


def _plot_per_agent_status(result, out_base: Path) -> None:
    statuses = getattr(result, "statuses", None)
    term = getattr(result, "termination_steps", None)
    if not statuses:
        return
    aids = sorted(statuses.keys())
    status_vals = [statuses[a] for a in aids]
    term_vals = [int((term or {}).get(a, 0)) for a in aids]
    color_map = {"success": "#2ca02c", "crash": "#d62728",
                 "stuck": "#ff7f0e", "active": "#1f77b4"}
    colors = [color_map.get(s, "#888") for s in status_vals]
    fig = go.Figure(go.Bar(
        x=[f"A{a}" for a in aids], y=term_vals,
        marker=dict(color=colors, line=dict(width=0.5, color="#222")),
        text=status_vals, textposition="outside",
        textfont=dict(size=FONT_SIZE - 2),
        hovertemplate="agent=%{x}<br>status=%{text}<br>termination_step=%{y}<extra></extra>",
        showlegend=False,
    ))
    fig.update_layout(xaxis_title="agent", yaxis_title="termination step")
    _ieee_layout(fig, title="Per-agent status & termination step")
    _save(fig, out_base)


def _plot_per_agent_reversals(result, out_base: Path) -> None:
    rev = getattr(result, "n_reversals", None)
    if not rev:
        return
    aids = sorted(rev.keys())
    counts = [int(rev[a]) for a in aids]
    fig = go.Figure(go.Bar(
        x=[f"A{a}" for a in aids], y=counts,
        marker=dict(color="#9467bd", line=dict(width=0.5, color="#222")),
        showlegend=False,
    ))
    fig.update_layout(xaxis_title="agent", yaxis_title="n reversals")
    _ieee_layout(fig, title="Per-agent reversal count")
    _save(fig, out_base)


def _plot_belief_map_final(result, out_base: Path, agent_id: int = 0) -> None:
    """Heatmap of one agent's final belief; cells outside belief stay NaN."""
    belief = (getattr(result, "belief_maps_final", None) or {}).get(agent_id)
    grid = getattr(result, "grid_obstacle_mask", None)
    if not belief or grid is None:
        return
    n = grid.shape[0]
    z = np.full((n, n), np.nan, dtype=float)
    for (r, c), v in belief.items():
        if 0 <= r < n and 0 <= c < n:
            try:
                z[r, c] = float(v)
            except (TypeError, ValueError):
                pass
    if np.isnan(z).all():
        return
    fig = go.Figure(go.Heatmap(
        z=z, colorscale="Greys", zmin=0.0, zmax=1.0,
        colorbar=dict(title=dict(text="P(occupied)", font=dict(size=FONT_SIZE - 1)),
                      thickness=10, len=0.85),
        hovertemplate="row=%{y}<br>col=%{x}<br>P=%{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        xaxis=dict(range=[-0.5, n - 0.5], title="column"),
        yaxis=dict(range=[n - 0.5, -0.5], title="row",
                   scaleanchor="x", scaleratio=1),
    )
    _ieee_layout(fig, title=f"Belief map B_{agent_id}(T)")
    _save(fig, out_base)


def _plot_metric_scorecard(row: pd.Series, out_base: Path) -> None:
    """Horizontal bar of the headline metrics for this single episode."""
    metrics = [c for c, _ in _METRICS if c in row.index]
    pairs = []
    for m in metrics:
        v = row[m]
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if pd.isna(v):
            continue
        pairs.append((m, v))
    if not pairs:
        return
    pairs.sort(key=lambda kv: kv[1])
    names = [p[0] for p in pairs]
    vals = [p[1] for p in pairs]
    fig = go.Figure(go.Bar(
        x=vals, y=names, orientation="h",
        marker=dict(color="#4c72b0", line=dict(width=0.5, color="#222")),
        showlegend=False,
        hovertemplate="%{y}=%{x:.3f}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="value", yaxis_title="metric")
    _ieee_layout(fig, title="Episode metric scorecard")
    fig.update_layout(height=max(IEEE_HEIGHT_PX, len(pairs) * 14))
    _save(fig, out_base)


def _emit_per_condition_panels(row: pd.Series, source_root: Path,
                               out_dir: Path) -> None:
    """Emit single-episode plots for one (scenario, condition) row."""
    # Always write the row + its scorecard, even when episode_result.pkl is absent.
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_parquet(out_dir / "data.parquet", index=False)
    _plot_metric_scorecard(row, out_dir / "scorecard")

    result = _load_episode_result(source_root, row)
    if result is None:
        return
    _plot_trajectories(result, out_dir / "trajectories")
    _plot_agent_matrix(getattr(result, "trust_maps_final", None) or {},
                       title="Final trust map TM_i^j",
                       label="trust",
                       out_base=out_dir / "trust_heatmap")
    _plot_agent_matrix(getattr(result, "reputation_maps_final", None) or {},
                       title="Final reputation map RP_i^j",
                       label="reputation",
                       out_base=out_dir / "reputation_heatmap",
                       colorscale="Cividis")
    _plot_per_agent_status(result, out_dir / "per_agent_status")
    _plot_per_agent_reversals(result, out_dir / "per_agent_reversals")
    _plot_belief_map_final(result, out_dir / "belief_map_final", agent_id=0)


# ── Top-level orchestrators ────────────────────────────────────────────────

def _save_data_tables(df: pd.DataFrame, out_dir: Path) -> None:
    """Persist the rows + an aggregated summary used by these plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "data.parquet", index=False)
    metric_cols = [c for c, _ in _METRICS]
    group_cols = [c for c in
                  ["experiment", "scenario", "regime", "aggregation",
                   "fleet_size", "sigma", "ttl_payload"]
                  if c in df.columns]
    if group_cols:
        agg = _aggregate_table(df, group_cols, metric_cols)
        if not agg.empty:
            agg.to_parquet(out_dir / "data_aggregated.parquet", index=False)


def _emit_metric_panels(df: pd.DataFrame, out_dir: Path,
                        metrics: list[tuple[str, str]]) -> None:
    """Emit the per-metric plot suite into *out_dir*."""
    for metric, label in metrics:
        if metric not in df.columns or df[metric].dropna().empty:
            continue
        _box_violin_by_mode(df, metric, label, out_dir / f"{metric}_violin_by_mode")
        _lines_metric_vs_x(df, metric, label, "sigma", "sigma",
                           out_dir / f"{metric}_vs_sigma_by_mode")
        _lines_metric_vs_x(df, metric, label, "fleet_size", "fleet size N",
                           out_dir / f"{metric}_vs_N_by_mode")
        _heatmap_mode_x(df, metric, label, "sigma", "sigma",
                        out_dir / f"{metric}_heatmap_mode_sigma")
        _heatmap_mode_x(df, metric, label, "fleet_size", "fleet size N",
                        out_dir / f"{metric}_heatmap_mode_N")
        _heatmap_mode_regime(df, metric, label,
                             out_dir / f"{metric}_heatmap_mode_regime")
        _bar_with_ci(df, metric, label, out_dir / f"{metric}_bar_ci")
        _ecdf_per_mode(df, metric, label, out_dir / f"{metric}_ecdf")
        _facet_metric_vs_sigma_by_n(df, metric, label,
                                    out_dir / f"{metric}_facet_sigma_by_N")


def _emit_summary_panels(df: pd.DataFrame, out_dir: Path) -> None:
    """Cross-metric summary plots (radar, scatter, dual-axis)."""
    _scatter_pe_nsr(df, out_dir / "_summary_scatter_PE_vs_NSR")
    _radar_modes(df, out_dir / "_summary_radar_headline")
    _dual_axis_nsr_cor(df, out_dir / "_summary_NSR_COR_dual")


def _emit_seed_aggregate_panels(df: pd.DataFrame, out_dir: Path,
                                metrics: list[tuple[str, str]]) -> None:
    """Plots when aggregating across scenarios at fixed seed_index."""
    # Per-metric: scenario bars + ECDF + violin by mode (already varied here).
    for metric, label in metrics:
        if metric not in df.columns or df[metric].dropna().empty:
            continue
        _bar_scenario_means(df, metric, label,
                            out_dir / f"{metric}_bar_by_scenario")
        _box_violin_by_mode(df, metric, label,
                            out_dir / f"{metric}_violin_by_mode")
        _ecdf_per_mode(df, metric, label,
                       out_dir / f"{metric}_ecdf")
        _heatmap_mode_x(df, metric, label, "scenario", "scenario",
                        out_dir / f"{metric}_heatmap_mode_scenario")
    _emit_summary_panels(df, out_dir)


def _load_metrics_dataframe(
    run_root: Path, parquet_path: Path | None = None
) -> pd.DataFrame | None:
    """Load the metrics dataframe with three-level fallback.

    1. ``parquet_path`` (if given) or ``<run_root>/metrics.parquet``.
    2. Concatenation of every ``<run_root>/*/*/metrics/metrics.parquet``
       (the per-episode parquets the runner writes inside each condition
       folder).  This covers runs where the top-level aggregation step
       never ran (e.g. interrupted sweeps, older runs predating the
       aggregator).
    3. Read ``<run_root>/episodes.jsonl`` (one JSON record per episode).

    Returns ``None`` if all three paths fail.
    """
    candidate = parquet_path or (run_root / "metrics.parquet")
    if candidate.exists():
        _LOG.info("[scenario-figs] using %s", candidate)
        return pd.read_parquet(candidate)

    # Fallback 1: glob per-condition parquets.
    pattern = "*/*/metrics/metrics.parquet"
    leaves = sorted(run_root.glob(pattern))
    if leaves:
        _LOG.info(
            "[scenario-figs] %s missing; concatenating %d per-condition "
            "parquets under %s",
            candidate, len(leaves), run_root,
        )
        frames = []
        for p in leaves:
            try:
                frames.append(pd.read_parquet(p))
            except Exception as exc:  # pragma: no cover
                _LOG.warning("[scenario-figs]   skipped %s: %s", p, exc)
        if frames:
            df = pd.concat(frames, ignore_index=True)
            # Cache the master parquet for faster reruns.
            try:
                df.to_parquet(run_root / "metrics.parquet", index=False)
                _LOG.info(
                    "[scenario-figs] wrote master metrics.parquet "
                    "(%d rows) for future runs", len(df),
                )
            except Exception as exc:  # pragma: no cover
                _LOG.warning("[scenario-figs] could not cache master parquet: %s", exc)
            return df

    # Fallback 2: episodes.jsonl
    jsonl = run_root / "episodes.jsonl"
    if jsonl.exists():
        _LOG.info("[scenario-figs] reading %s", jsonl)
        try:
            return pd.read_json(jsonl, lines=True)
        except Exception as exc:  # pragma: no cover
            _LOG.warning("[scenario-figs] %s parse failed: %s", jsonl, exc)

    _LOG.warning(
        "[scenario-figs] no metrics found under %s "
        "(looked for metrics.parquet, %s, episodes.jsonl)",
        run_root, pattern,
    )
    return None


def generate_scenario_figures(
    parquet_path: Path | str,
    output_root: Path | str,
    *,
    metrics: Iterable[tuple[str, str]] | None = None,
) -> dict[str, int]:
    """Generate the full plot tree from a sweep's metrics.

    Parameters
    ----------
    parquet_path
        Path to a run-level ``metrics.parquet``.  If the file does not
        exist, the function auto-discovers per-episode parquets under
        ``parent(parquet_path)/*/*/metrics/metrics.parquet`` and
        concatenates them, then falls back to ``episodes.jsonl``.
    output_root
        Directory under which ``E{ex}_{scen}_seed{NNN}/`` and
        ``aggregated_by_seed/seed{NNN}/`` are written.

    Returns
    -------
    counts : dict
        ``{"scenarios": int, "seed_aggregates": int}``.
    """
    if not _check_plotly():
        return {"scenarios": 0, "seed_aggregates": 0}

    parquet_path = Path(parquet_path)
    output_root = Path(output_root)
    run_root = parquet_path.parent if parquet_path.suffix == ".parquet" else parquet_path

    df = _load_metrics_dataframe(run_root, parquet_path)
    if df is None or df.empty:
        return {"scenarios": 0, "seed_aggregates": 0}

    # source_root is where condition folders + episode_result.pkl files live
    source_root = run_root
    metric_list = list(metrics) if metrics is not None else _METRICS

    scen_count = seed_count = 0

    # ── Per-(experiment, scenario, seed_index) + per-condition nesting ─────
    if _has_col(df, "experiment", "scenario", "seed_index"):
        groups = df.groupby(["experiment", "scenario", "seed_index"])
        for (ex, sc, si), sub in groups:
            folder = f"{ex}_{sc}_seed{int(si):03d}"
            out_dir = output_root / folder
            _save_data_tables(sub, out_dir)
            _emit_metric_panels(sub, out_dir, metric_list)
            _emit_summary_panels(sub, out_dir)
            # Per-condition (single-episode) plot bundle inside each
            # condition subfolder, mirroring the source layout:
            #   <out_dir>/N{N:02d}_sigma{s}_mode{M}_ttl{t}/
            #     scorecard/, trajectories/, trust_heatmap/, ...
            for _, row in sub.iterrows():
                cond = _condition_folder_name(row)
                _emit_per_condition_panels(row, source_root, out_dir / cond)
            scen_count += 1
            _LOG.info("[scenario-figs] %s -> %s", folder, out_dir)

    # ── Aggregated by seed_index across all scenarios ───────────────────────
    if _has_col(df, "seed_index"):
        agg_root = output_root / "aggregated_by_seed"
        for si, sub in df.groupby("seed_index"):
            out_dir = agg_root / f"seed{int(si):03d}"
            _save_data_tables(sub, out_dir)
            _emit_seed_aggregate_panels(sub, out_dir, metric_list)
            seed_count += 1
            _LOG.info("[scenario-figs] aggregated_by_seed/seed%03d -> %s",
                      int(si), out_dir)

    return {"scenarios": scen_count, "seed_aggregates": seed_count}


# ── CLI ─────────────────────────────────────────────────────────────────────

def _cli(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(
        description="Generate IEEE-format plotly figures from a sweep's metrics.parquet.",
    )
    p.add_argument(
        "--run-root", required=True,
        help="Run directory containing metrics.parquet "
             "(e.g. /data-project/marine/compass/results/experiments/20260424-180014).",
    )
    p.add_argument(
        "--parquet", default=None,
        help="Override path to metrics.parquet (default: <run-root>/metrics.parquet).",
    )
    p.add_argument(
        "--output", default=None,
        help="Output root for figures.  Defaults to "
             "/data-project/marine/compass/plotly_figures/<basename(run-root)> "
             "if the default parent exists, else <run-root>/plotly_figures.",
    )
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    run_root = Path(args.run_root)
    parquet = Path(args.parquet) if args.parquet else (run_root / "metrics.parquet")

    if args.output is not None:
        output_root = Path(args.output)
    else:
        default_parent = Path("/data-project/marine/compass/plotly_figures")
        if default_parent.parent.exists():
            output_root = default_parent / run_root.name
        else:
            output_root = run_root / "plotly_figures"

    counts = generate_scenario_figures(parquet, output_root)
    print(f"[scenario-figs] {counts['scenarios']} scenario(s) + "
          f"{counts['seed_aggregates']} seed-aggregate(s) under {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = ["generate_scenario_figures"]
