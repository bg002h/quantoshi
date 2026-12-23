"""Custom Time Axis callbacks — section 5 error cases encoded here.

See docs/superpowers/specs/2026-04-13-custom-time-axis-design.md §5.
"""
from __future__ import annotations

import logging
import math
import time
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, html, no_update
from dash.exceptions import PreventUpdate

import _app_ctx
from colors import (
    DIM_TEXT, MODEL_TRACE_COLORS, TRACE_WIDTH, FALLBACK_MODEL_GRAY,
    UI_FONT_SM, TODAY_LINE_COLOR, HALVING_LINE_COLOR, HALVING_PAST_OPACITY,
    SCATTER_POINT, PLOT_BG_COLOR, MC_LEGEND_BG_ALPHA,
    HALVING_FUTURE_OPACITY, TRACE_WIDTH_HALVING, CHART_FONT_LEGEND,
)
from engines import custom_fit as cf
from callbacks.coerce import _ci_or, _cf_or
from tab_defaults import BUBBLE
from figures.common import (
    _HALVING_EPOCHS, _LOG_MINOR, _today_line_shapes, apply_zoom_lock,
    _base_layout, _apply_sans_typography, _apply_watermark, _get_model_color,
    _get_palette, _MC_LEGEND_POS, _hex_alpha,
)
from layout.common import _bands_to_qs
from _custom_time_presets import CAL_PRESET_BY_KEY, BLK_PRESET_BY_KEY

_LOG = logging.getLogger("custom_time")
_CAP_DATE = date(2016, 1, 1)
_T_PLOT_POINTS = 400


def _eval_fit_on_range(r, t_min: float, t_max: float):
    """Re-evaluate a FitResult's curves on an extended t range using stored
    slope/intercept params. Used to extrapolate fit lines out to whatever
    the bub-xrange upper bound requests, not just 1.1 × data.max().

    Returns (t_plot, y_plot) with the same shape as the FitResult
    (np.ndarray for PL/BM-floor/Exp, dict{q: np.ndarray} for QR).
    """
    # Fit's own t-range from training — do NOT extrapolate backward below
    # this. Log-log fits (PL / QR / BM-floor) produce extreme log-space
    # predictions at t ≪ data.min (a steep slope × huge |log10(t)| blows up
    # the y-range), and Plotly's log-y auto-range then stretches to include
    # them, crushing the actual price data into an invisible strip. Users
    # experience this as "selecting log Y does nothing / breaks the chart"
    # and it's weighting-dependent because unweighted and inv_sqrt_t
    # produce steeper slopes than inv_t / log_density.
    fit_t_min = (float(r.t_plot[0])
                 if r.t_plot is not None and len(r.t_plot)
                 else 1e-6)
    if r.name == "Exp":
        # Exponential is linear in t — backward extrapolation stays bounded,
        # so we can honour the user's full xrange.
        t_plot = np.linspace(t_min, t_max, _T_PLOT_POINTS)
    elif r.name == "Gomp":
        # Gompertz saturates on both sides; safe to extend within the fit's
        # own data t-range plus a 10% cushion on the left.
        lo = max(t_min, fit_t_min * 0.9)
        hi = max(t_max, lo * 2)
        t_plot = np.linspace(lo, hi, _T_PLOT_POINTS)
        K = r.params.get("K"); r_ = r.params.get("r"); t0 = r.params.get("t0")
        if K is None or r_ is None or t0 is None:
            return r.t_plot, r.y_plot
        y_plot = K * np.exp(-np.exp(-r_ * (t_plot - t0)))
        return t_plot, y_plot
    elif r.name.startswith("HybPPL"):
        # Like the log-log models: never extrapolate backward past the fit's
        # t_min (the damped term diverges toward t0). Forward is unbounded.
        lo = max(t_min, fit_t_min)
        hi = max(t_max, lo * 2)
        t_plot = np.logspace(np.log10(lo), np.log10(hi), _T_PLOT_POINTS)
        if "W_cal" not in (r.params or {}):
            return r.t_plot, r.y_plot
        return t_plot, cf.hybppl_eval(r.params, t_plot)
    else:
        # Log-log models: floor at the fit's t_min so we never extrapolate
        # backward past the data. Forward extrapolation (future projections)
        # is unconstrained.
        lo = max(t_min, fit_t_min)
        hi = max(t_max, lo * 2)
        t_plot = np.logspace(np.log10(lo), np.log10(hi), _T_PLOT_POINTS)

    if isinstance(r.y_plot, dict):
        slopes = r.params.get("slopes", {})
        intercepts = r.params.get("intercepts", {})
        log_t = np.log10(t_plot)
        y_plot = {q: slopes[q] * log_t + intercepts[q] for q in r.y_plot}
        return t_plot, y_plot

    slope = r.params.get("slope")
    intercept = r.params.get("intercept")
    if slope is None or intercept is None:
        # fit_support failure or similar — return the stored arrays unchanged
        return r.t_plot, r.y_plot
    if r.name == "Exp":
        y_plot = slope * t_plot + intercept
    else:
        y_plot = slope * np.log10(t_plot) + intercept
    return t_plot, y_plot


# ──────────────────────────────────────────────────────────────────────────
# Clientside: toggle cta-body visibility from the Activate checklist
# ──────────────────────────────────────────────────────────────────────────
_app_ctx.app.clientside_callback(
    "function(v) { return (v && v.length) ? {} : {display:'none'}; }",
    Output("cta-body", "style"),
    Input("cta-active", "value"),
)

# Clientside: toggle cta-t0-cal-wrap ↔ cta-t0-blk-wrap on scale radio
_app_ctx.app.clientside_callback(
    """
    function(scale) {
        var show = {};
        var hide = {display: 'none'};
        var isCal = (scale === 'calendar');
        return [isCal ? show : hide, isCal ? hide : show];
    }
    """,
    Output("cta-t0-cal-wrap", "style"),
    Output("cta-t0-blk-wrap", "style"),
    Input("cta-scale", "value"),
)

# Clientside: reveal custom date picker when dropdown == "custom"
_app_ctx.app.clientside_callback(
    "function(v) { return (v === 'custom') ? {} : {display:'none'}; }",
    Output("cta-t0-cal-custom-wrap", "style"),
    Input("cta-t0-cal", "value"),
)
_app_ctx.app.clientside_callback(
    "function(v) { return (v === 'custom') ? {} : {display:'none'}; }",
    Output("cta-t0-blk-custom-wrap", "style"),
    Input("cta-t0-blk", "value"),
)

# Clientside: when Custom Time Axis is active in calendar mode AND the chosen
# t₀ is before 2010, drop the bub-xrange slider's min so the user can pan
# back to t₀ year AND push the left handle's value to the new min so the
# server callback (which reads bub-xrange.value as Input, not .min) actually
# re-fires. When deactivating with a left handle currently below 2010, snap
# it back to 2010 so the standard bubble view doesn't break. Runs clientside
# so no server round-trip on state transitions.
_app_ctx.app.clientside_callback(
    """
    function(active, scale, cal_preset, cal_custom, current_value) {
        var DEFAULT_MIN = 2010;
        var MAX_YR = 2080;
        var PRESET_YEARS = {
            whitepaper: 2008, genesis: 2009, optimal: 2009,
            nls: 2009, pizza: 2010, mtgox: 2010, parity: 2011
        };
        var NU = window.dash_clientside.no_update;

        var effective_min = DEFAULT_MIN;
        var is_active = active && active.indexOf && active.indexOf("yes") !== -1;
        if (is_active && scale === "calendar") {
            var t0_year = null;
            if (cal_preset === "custom" && cal_custom) {
                var yr = parseInt(String(cal_custom).slice(0, 4), 10);
                if (!isNaN(yr)) t0_year = yr;
            } else if (PRESET_YEARS[cal_preset] !== undefined) {
                t0_year = PRESET_YEARS[cal_preset];
            }
            if (t0_year !== null && t0_year < DEFAULT_MIN) {
                effective_min = t0_year;
            }
        }

        // Build marks every 10 years from floor(effective_min/10)*10 to MAX_YR
        var start = Math.floor(effective_min / 10) * 10;
        var marks = {};
        for (var y = start; y <= MAX_YR; y += 10) {
            if (y >= effective_min) {
                var suffix = String(y % 100);
                if (suffix.length < 2) suffix = "0" + suffix;
                marks[String(y)] = "'" + suffix;
            }
        }

        // Push value[0] to match the new effective min when activating, and
        // snap it back to DEFAULT_MIN when deactivating a previously-extended
        // slider. Leave value untouched otherwise so user's manual adjustments
        // stick.
        var new_value = NU;
        if (current_value && current_value.length === 2) {
            var lo = current_value[0];
            var hi = current_value[1];
            if (effective_min < DEFAULT_MIN) {
                // Activating with pre-2010 t₀ — pull left handle to new min
                // unless user already dragged it below the new effective_min
                // (in which case respect their choice).
                if (lo > effective_min) {
                    new_value = [effective_min, hi];
                }
            } else {
                // Deactivating OR activating with a post-2010 t₀ — if the
                // slider's left handle is currently below 2010, snap it up.
                if (lo < DEFAULT_MIN) {
                    new_value = [DEFAULT_MIN, Math.max(hi, DEFAULT_MIN)];
                }
            }
        }
        return [effective_min, marks, new_value];
    }
    """,
    Output("bub-xrange", "min"),
    Output("bub-xrange", "marks"),
    Output("bub-xrange", "value", allow_duplicate=True),
    Input("cta-active", "value"),
    Input("cta-scale", "value"),
    Input("cta-t0-cal", "value"),
    Input("cta-t0-cal-custom", "date"),
    State("bub-xrange", "value"),
    prevent_initial_call=True,
)


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

def _resolve_t0(scale, cal_preset, cal_custom, blk_preset, blk_custom):
    """Return (t0_value, error_msg). t0_value is None when error_msg is set."""
    if scale == "calendar":
        if cal_preset == "custom":
            if not cal_custom:
                return None, "Enter a date to fit."
            ts = pd.Timestamp(cal_custom).date()
            if ts >= _CAP_DATE:
                return None, "Custom t\u2080 must be before 2016-01-01."
            return ts.isoformat(), None
        return CAL_PRESET_BY_KEY[cal_preset][0].isoformat(), None

    # block mode
    if cf._BLOCKS is None:
        return None, ("\u26a0 Block mode unavailable: "
                      "BitcoinBlocksDaily.csv missing.")
    if blk_preset == "custom":
        if blk_custom is None:
            return None, "Enter a block number to fit."
        if cf._BLOCK_CAP is not None and int(blk_custom) > cf._BLOCK_CAP:
            return None, (f"Custom block must be \u2264 {cf._BLOCK_CAP} "
                          f"(before 2016).")
        return int(blk_custom), None
    return BLK_PRESET_BY_KEY[blk_preset][0], None


_HALVING_INTERVAL = 210_000


def _halving_marks(scale: str, t0_label: str):
    """[(x, year, estimated)] for every halving on this axis. Calendar:
    known dates, then 4-yearly estimates (figures.common._HALVING_EPOCHS).
    Block: exact heights 210,000·k — estimated only in that the date (and so
    the year label) of a not-yet-mined halving is projected at 144/day."""
    if scale == "calendar":
        t0_ts = pd.Timestamp(t0_label)
        return [((dt - t0_ts).days / 365.25, dt.year, est)
                for dt, est in _HALVING_EPOCHS]
    t0_blk = int(t0_label)
    last = float(cf._BLOCKS[-1]) if cf._BLOCKS is not None else 0.0
    out = []
    for k in range(1, 34):                      # subsidy ends at k = 33
        h = _HALVING_INTERVAL * k
        dt = cf.block_height_to_date(h)
        yr = dt.year if dt is not None else None
        if k <= 4:                              # mined: use the real date
            yr = _HALVING_EPOCHS[k - 1][0].year
        if yr is None:
            continue
        out.append((float(h - t0_blk), yr, h > last))
    return out


def _x_for_year(scale: str, t0_label: str, year: float):
    """Axis x for 1 Jan of `year` (block axis: via the block map; before it
    starts, genesis height 0)."""
    if scale == "calendar":
        t0_ts = pd.Timestamp(t0_label)
        return float(year) - (t0_ts.year + (t0_ts.dayofyear - 1) / 365.25)
    h = cf.date_to_block_height(f"{int(year)}-01-01")
    return (0.0 if h is None else h) - int(t0_label)


def _inactive_outputs(trigger, tick):
    """Outputs while the CTA is off. Only the act of switching it off bumps
    bub-redraw-tick (so update_bubble writes the standard figure back);
    any other input changing while it is off — a Tab-1 display control,
    the palette — is already redrawn by update_bubble itself, so bumping
    again would build the standard figure twice."""
    if trigger == "cta-active":
        return no_update, "Standard view restored.", (tick or 0) + 1
    return no_update, no_update, no_update


def _auto_y_range(traces, x_vis, ylog: bool, pad_frac: float = 0.05):
    """[lo, hi] for the y axis covering every trace point with x in x_vis
    (log10 units on a log axis), padded by pad_frac of the span. None when
    no point is in the window."""
    ys = []
    for tr in traces:
        if tr.x is None or tr.y is None:
            continue
        x = np.asarray(tr.x, float)
        y = np.asarray(tr.y, float)
        m = (x >= x_vis[0]) & (x <= x_vis[1]) & np.isfinite(y)
        if ylog:
            m &= y > 0
        if m.any():
            ys.append(np.log10(y[m]) if ylog else y[m])
    if not ys:
        return None
    v = np.concatenate(ys)
    lo, hi = float(v.min()), float(v.max())
    if hi > lo:
        pad = pad_frac * (hi - lo)
    elif ylog:
        pad = 0.1
    else:   # flat series: pad 10% of its level, or 1 when it sits at 0
        pad = abs(hi) * 0.1 if hi != 0 else 1.0
    lo, hi = lo - pad, hi + pad
    if not ylog and v.min() >= 0:
        lo = max(lo, 0.0)
    return [lo, hi]


def _build_figure(results: dict, scale: str, t0_label: str,
                   xscale: str = "log", yscale: str = "log",
                   xrange=None, yrange=None, auto_y=True,
                   show_legend: bool = True, show_data: bool = True,
                   pt_size: int = 3, pt_alpha: float = 0.5,
                   show_today: bool = False, show_halvings: bool = False,
                   minor_grid: bool = False,
                   chart_zoom=None, palette: str = "default",
                   legend_pos: str = "outside") -> go.Figure:
    """Build the Custom Time Axis figure. Uses the numeric `t` (years since
    t₀ or block offset) as the x-axis so log scaling works correctly.
    Honors the Tab 1 Axes & Range panel (on both axes — the block axis maps
    the year range through the block map) and the Display settings that
    apply to a fit-only chart: legend, data points (size/alpha), today line,
    halving lines, minor grid, chart zoom (None = leave Plotly's default).
    Styled like the standard bubble chart: active palette's model colours
    and today line, _base_layout + sans typography, legend position, and
    the watermark (moved left when the legend sits bottom-right).
    """
    fig = go.Figure()
    if cf._DATES is None or cf._PRICES is None:
        return fig

    # Hover templates match the standard bubble tab format (see
    # figures/common.py:_HOVER_FMT_USD). customdata[0] = date string in
    # calendar mode, or (blockheight, date_str) in block mode.
    if scale == "calendar":
        _hover_scatter = (
            "<b>%{fullData.name}</b><br>%{customdata[0]}<br>"
            "$%{y:,.0f}<extra></extra>")
        _hover_line = _hover_scatter  # fit lines also show date + USD
    else:
        _hover_scatter = (
            "<b>%{fullData.name}</b><br>block %{x:,.0f}<br>"
            "%{customdata[0]}<br>$%{y:,.0f}<extra></extra>")
        # Fit lines: date from the block map ("~" = projected at 144/day).
        _hover_line = _hover_scatter

    # x values for the price scatter: years since t₀ OR raw block offset
    if scale == "calendar":
        t0_ts = pd.Timestamp(t0_label)
        x_scatter_all = (
            (cf._DATES - t0_ts).days.values.astype(float) / 365.25)
        date_strs_all = cf._DATES.strftime("%Y-%m-%d").values
    else:
        t0_ts = None
        x_scatter_all = (cf._BLOCKS - int(t0_label)).astype(float)
        date_strs_all = cf._DATES.strftime("%Y-%m-%d").values

    # On log-x, points with x <= 0 vanish; mask them so the legend count
    # matches what the user actually sees, and drop them from the scatter
    # so Plotly doesn't log-warn.
    if xscale == "log":
        vis_mask = x_scatter_all > 0
    else:
        vis_mask = np.ones_like(x_scatter_all, dtype=bool)
    x_scatter = x_scatter_all[vis_mask]
    p_scatter = cf._PRICES[vis_mask]
    d_scatter = date_strs_all[vis_mask]
    hidden_n = int((~vis_mask).sum())

    scatter_label = f"Price (n={len(p_scatter):,})"
    if hidden_n:
        scatter_label += f" [−{hidden_n:,} before t\u2080]"
    if show_data:
        fig.add_trace(go.Scatter(
            x=x_scatter, y=p_scatter, mode="markers",
            marker=dict(size=pt_size, color=SCATTER_POINT, opacity=pt_alpha),
            name=scatter_label,
            customdata=[[d] for d in d_scatter],
            hovertemplate=_hover_scatter,
        ))

    # Determine the t range the fit lines should cover. We want the lines
    # to extrapolate BACKWARD to cover whatever bub-xrange[0] points at
    # (e.g. user drags slider to 2005 when t₀ is earlier) AND forward to
    # bub-xrange[1] (e.g. 2080).
    t_min_data = float(x_scatter.min()) if len(x_scatter) else 1.0 / 365.25
    t_max_data = float(x_scatter_all.max()) if len(x_scatter_all) else 1.0
    t_max_ext = t_max_data * 1.1
    t_min_ext = t_min_data
    if scale == "calendar" and xrange is not None and len(xrange) == 2:
        t0_ts_ext = pd.Timestamp(t0_label)
        t0_dy = t0_ts_ext.year + (t0_ts_ext.dayofyear - 1) / 365.25
        xrange_lo = float(xrange[0]) - t0_dy
        xrange_hi = float(xrange[1]) - t0_dy
        if xrange_hi > t_max_ext:
            t_max_ext = xrange_hi
        # Backward extrapolation: extend t_min_ext to whichever is lower,
        # xrange_lo or t_min_data. Negative xrange_lo (user panned left of
        # t₀) is accepted here; _eval_fit_on_range clamps log-log models to
        # a tiny positive floor internally, while Exp (linear-t) can accept
        # any real t. The log-x axis clamp below still snaps the AXIS
        # lower bound to a positive value, so negative-t regions of the
        # fit line simply get clipped off-canvas in log-x mode.
        if xrange_lo < t_min_data:
            t_min_ext = xrange_lo
    elif scale == "block" and xrange is not None and len(xrange) == 2:
        # Year range → block offsets through the block map.
        xrange_lo = _x_for_year(scale, t0_label, xrange[0])
        xrange_hi = _x_for_year(scale, t0_label, xrange[1])
        if xrange_hi > t_max_ext:
            t_max_ext = xrange_hi
        if xrange_lo < t_min_data:
            t_min_ext = xrange_lo

    pal_p = {"palette": palette or "default"}
    colors = {name: _get_model_color(key, pal_p) for name, key in (
        ("PL", "pl"), ("QR", "qr"), ("BM floor", "bub"), ("Exp", "exp"),
        ("Gomp", "gomp"), ("HybPPL", "hybppl"),
        # Same hue as HybPPL; told apart by dash pattern (see _DASHES).
        ("HybPPL 0\u00b71u", "hybppl"),
    )}
    _DASHES = {"HybPPL 0\u00b71u": "dash"}

    # Pre-compute per-t_plot date strings for calendar mode so each fit
    # trace's hover tooltip shows the date corresponding to that x position.
    def _dates_for_t(t_plot_arr):
        if scale == "calendar":
            ts = t0_ts + pd.to_timedelta(t_plot_arr * 365.25, unit="D")
            return [[d.strftime("%Y-%m-%d")] for d in ts]
        return [[d] for d in cf.block_heights_to_date_strings(
            np.asarray(t_plot_arr, float) + int(t0_label))]

    for r in results.values():
        if r is None:
            continue
        color = colors.get(r.name, FALLBACK_MODEL_GRAY)
        label_n = f"{r.n_samples:,}"
        # R² shown when finite; BM-floor is NaN by design (support line sits
        # below mean so vs-mean R² is misleading), QR is NaN because each
        # quantile is a separate fit with no single-quantity R².
        r2_str = ""
        if r.r2 is not None and np.isfinite(r.r2):
            r2_str = f", R\u00b2={r.r2:.3f}"
        # Exp slope is translation-invariant (log(p) = a + b·t → shifting t
        # by Δ only changes a). Annotate so users don't expect the slope to
        # move when they drag t₀.
        name_suffix = ""
        if r.name == "Exp":
            name_suffix = " \u00b7 slope is t\u2080-invariant"
        # Re-evaluate the fit on the extended t range so the curves extend
        # out to whatever bub-xrange requests (e.g. 2080).
        t_plot_ext, y_plot_ext = _eval_fit_on_range(r, t_min_ext, t_max_ext)
        trace_customdata = _dates_for_t(t_plot_ext)
        if isinstance(y_plot_ext, dict):
            # QR: per-quantile slopes live in r.params["slopes"][q]
            slopes = r.params.get("slopes", {}) if r.params else {}
            for q, y in y_plot_ext.items():
                slope_q = slopes.get(q)
                slope_str = (f", b={slope_q:.3f}" if slope_q is not None
                              and np.isfinite(slope_q) else "")
                fig.add_trace(go.Scatter(
                    x=t_plot_ext, y=10 ** y, mode="lines",
                    line=dict(color=color, width=TRACE_WIDTH),
                    name=f"{r.name} Q{int(q*100)}% (n={label_n}{slope_str})",
                    legendgroup=r.name,
                    customdata=trace_customdata,
                    hovertemplate=_hover_line,
                ))
        else:
            slope = r.params.get("slope") if r.params else None
            slope_str = (f", b={slope:.3f}" if slope is not None
                          and np.isfinite(slope) else "")
            fig.add_trace(go.Scatter(
                x=t_plot_ext, y=10 ** y_plot_ext, mode="lines",
                line=dict(color=color, width=TRACE_WIDTH,
                          dash=_DASHES.get(r.name)),
                name=f"{r.name} (n={label_n}{slope_str}{r2_str}){name_suffix}",
                customdata=trace_customdata,
                hovertemplate=_hover_line,
            ))

    yaxis_cfg = dict(type=yscale, tickprefix="$")
    if not auto_y and yrange is not None and len(yrange) == 2:
        # bub-yrange is in log10 price units — apply directly when log,
        # or convert to linear price range when linear.
        if yscale == "log":
            yaxis_cfg["range"] = list(yrange)  # log axes take log-space range
        else:
            yaxis_cfg["range"] = [10 ** yrange[0], 10 ** yrange[1]]

    xaxis_title = ("Year" if scale == "calendar"
                    else f"Block time (t\u2080 = block {int(t0_label):,})")
    xaxis_cfg = dict(title=xaxis_title)

    # Block axis: x stays block offsets from t₀, but the ticks mark the
    # block height of each 1 January (cf.year_block_heights — exact within
    # the block map, 144/day beyond it), so humans read calendar years.
    # Hover keeps the block number.
    if scale == "block":
        t0_blk = int(t0_label)
        if xrange is not None and len(xrange) == 2:
            yr_lo, yr_hi = int(xrange[0]), int(xrange[1])
        else:
            yr_lo = int(cf._DATES[0].year)
            yr_hi = int(cf._DATES[-1].year) + 1 + int(
                max(float(t_max_ext) + t0_blk - float(cf._BLOCKS[-1]), 0.0)
                / (144 * 365.25))
        span = max(yr_hi - yr_lo, 1)
        step = 1 if span <= 10 else (2 if span <= 20 else
                                      (5 if span <= 60 else 10))
        first = ((yr_lo + step - 1) // step) * step
        ticks = [(y, h - t0_blk) for y, h in
                 cf.year_block_heights(range(first, yr_hi + 1, step))
                 if h - t0_blk <= float(t_max_ext)
                 and (xscale != "log" or h - t0_blk > 0)]
        if ticks:
            xaxis_cfg["tickvals"] = [v for _, v in ticks]
            xaxis_cfg["ticktext"] = [str(y) for y, _ in ticks]

    # Calendar-year tick labels: the underlying x values are numeric
    # years-since-t₀ so log-log works, but we relabel the ticks to show
    # calendar years (2010, 2020, 2030, ...) matching the standard bubble
    # chart's convention (figures/bubble.py:410-414).
    if scale == "calendar":
        t0_ts_tk = pd.Timestamp(t0_label)
        t0_dy_tk = t0_ts_tk.year + (t0_ts_tk.dayofyear - 1) / 365.25
        # Determine the calendar year range to tick over
        if xrange is not None and len(xrange) == 2:
            tick_yr_lo = int(xrange[0])
            tick_yr_hi = int(xrange[1])
        else:
            tick_yr_lo = int(t0_dy_tk) + 1
            tick_yr_hi = int(pd.Timestamp.today().year) + 5
        span = max(tick_yr_hi - tick_yr_lo, 1)
        step = 1 if span <= 10 else (2 if span <= 20 else
                                      (5 if span <= 60 else 10))
        first = ((tick_yr_lo + step - 1) // step) * step
        tick_years = list(range(first, tick_yr_hi + 1, step))
        tick_vals = [float(y) - t0_dy_tk for y in tick_years]
        tick_labels = [str(y) for y in tick_years]
        # Log-x can't display non-positive ticks; drop them
        if xscale == "log":
            positive = [(v, lbl) for v, lbl in zip(tick_vals, tick_labels)
                         if v > 0]
            tick_vals = [p[0] for p in positive]
            tick_labels = [p[1] for p in positive]
        if tick_vals:
            xaxis_cfg["tickvals"] = tick_vals
            xaxis_cfg["ticktext"] = tick_labels

    # Always honor bub-xrange (calendar-year integers) in calendar mode.
    # Linear mode: apply [x_lo, x_hi] directly, even if x_lo < 0.
    # Log mode: if x_lo ≤ 0 (e.g. t₀ is after the slider's lower year),
    # clamp to the smallest visible data point so the axis still covers
    # the user's intended range instead of decaying into an empty decade.
    xaxis_cfg["type"] = xscale
    x_vis = None   # visible [lo, hi] in x units when pinned by bub-xrange
    if xrange is not None and len(xrange) == 2:
        x_lo = _x_for_year(scale, t0_label, xrange[0])
        x_hi = _x_for_year(scale, t0_label, xrange[1])
        if x_hi > 0 and x_hi > x_lo:
            if xscale == "log":
                # Respect x_lo when positive (user may be panning BACKWARD
                # past the first data point — the fit line extrapolates
                # there via t_min_ext). Only floor when x_lo ≤ 0, since
                # log-x can't cross zero; fall back to the smallest visible
                # data point or a 1-day minimum.
                if x_lo > 0:
                    effective_lo = x_lo
                else:
                    effective_lo = (
                        float(x_scatter.min()) if len(x_scatter) > 0
                        else 1.0 / 365.25)
                if effective_lo < x_hi:
                    xaxis_cfg["range"] = [
                        math.log10(effective_lo), math.log10(x_hi)]
                    x_vis = (effective_lo, x_hi)
            else:
                xaxis_cfg["range"] = [x_lo, x_hi]
                x_vis = (x_lo, x_hi)
    if x_vis is None:   # autorange: data extent + fit-line extension
        x_vis = (float(x_scatter.min()) if len(x_scatter) else 0.0,
                 float(t_max_ext))
    xlog = xscale == "log"

    # Auto Y: fit the points inside the visible x window. Plotly's own
    # autorange spans every point in every trace — the 2010 data and the
    # fit lines extended past the window — so narrowing the year range
    # never tightened y. (The standard chart's clientside Auto Y writes
    # bub-yrange from the standard models' grids, which don't apply here.)
    if auto_y:
        yr = _auto_y_range(fig.data, x_vis, yscale == "log")
        if yr is not None:
            yaxis_cfg["range"] = yr

    # Today line + halving lines (Display toggles). y spans the plot in
    # paper space so it works on log and linear y; labels are data-x on
    # the axis (log10 on a log axis) and paper-y at the top.
    shapes, annots = [], []
    if show_today:
        today = pd.Timestamp.today().normalize()
        if scale == "calendar":
            x_today = (today - pd.Timestamp(t0_label)).days / 365.25
        else:
            h = cf.date_to_block_height(today)
            x_today = None if h is None else h - int(t0_label)
        if (x_today is not None and x_vis[0] <= x_today <= x_vis[1]
                and (not xlog or x_today > 0)):
            shapes.extend(_today_line_shapes(
                x_today, 0, 1,
                _get_palette(pal_p).get("today_line", TODAY_LINE_COLOR),
                glow=True, yref="paper"))
    if show_halvings:
        for x_h, yr, est in _halving_marks(scale, t0_label):
            if not (x_vis[0] <= x_h <= x_vis[1]) or (xlog and x_h <= 0):
                continue
            shapes.append(dict(
                type="line", x0=x_h, x1=x_h, y0=0, y1=1, yref="paper",
                line=dict(color=HALVING_LINE_COLOR, width=TRACE_WIDTH_HALVING,
                          dash="dash" if est else "solid"),
                opacity=HALVING_FUTURE_OPACITY if est else HALVING_PAST_OPACITY,
            ))
            annots.append(dict(
                x=math.log10(x_h) if xlog else x_h, xref="x",
                y=0.985, yref="paper", text=str(yr), showarrow=False,
                yanchor="top", xanchor="center",
                font=dict(size=CHART_FONT_LEGEND, color=HALVING_LINE_COLOR),
            ))
    if minor_grid:
        yaxis_cfg["minor"] = (dict(_LOG_MINOR) if yscale == "log"
                              else dict(showgrid=True))

    # Standard chart template (figures/bubble.py): _base_layout, then our
    # axis settings, legend position, sans typography, watermark.
    layout = _base_layout(
        title=f"Custom Time Axis \u2014 t\u2080 = {t0_label}",
        xlabel=xaxis_cfg.pop("title", ""), ylabel="")
    layout["xaxis"].update(xaxis_cfg)
    layout["yaxis"].update(yaxis_cfg)
    layout["showlegend"] = show_legend
    if legend_pos != "outside" and legend_pos in _MC_LEGEND_POS:
        pos = _MC_LEGEND_POS[legend_pos]
        layout["legend"].update(
            x=pos["x"], y=pos["y"],
            xanchor=pos["xanchor"], yanchor=pos["yanchor"],
            bgcolor=_hex_alpha(PLOT_BG_COLOR, MC_LEGEND_BG_ALPHA),
        )
    layout["shapes"] = shapes
    layout["annotations"] = annots
    _apply_sans_typography(layout)
    fig.update_layout(layout)
    _apply_watermark(fig, pos=("bottom-left" if legend_pos == "bottom-right"
                               else "bottom-right"))
    if chart_zoom is not None:
        apply_zoom_lock(fig, bool(chart_zoom))
    return fig


# ──────────────────────────────────────────────────────────────────────────
# Main server callback
# ──────────────────────────────────────────────────────────────────────────

@callback(
    Output("bubble-graph", "figure", allow_duplicate=True),
    Output("cta-status", "children"),
    Output("bub-redraw-tick", "data"),
    Input("cta-active", "value"),
    Input("cta-scale", "value"),
    Input("cta-t0-cal", "value"),
    Input("cta-t0-cal-custom", "date"),
    Input("cta-t0-blk", "value"),
    Input("cta-t0-blk-custom", "value"),
    Input("cta-weighting", "value"),
    Input("cta-models", "value"),
    # Tab 1 Axes & Range — re-fit when the user tweaks them via Input
    Input("bub-xscale", "value"),
    Input("bub-yscale", "value"),
    Input("bub-xrange", "value"),
    Input("bub-yrange", "value"),
    Input("bub-auto-y", "value"),
    # Tab 1 Display — legend / data / today / halvings / minor grid / zoom,
    # plus point size + alpha, so the custom figure honors the same
    # controls as the standard bubble chart.
    Input("bub-toggles", "value"),
    Input("bub-ptsize", "value"),
    Input("bub-ptalpha", "value"),
    Input("bub-legend-pos", "value"),
    Input("palette-store", "data"),
    # Tab 1 Projection Quantiles — QR fit uses the user's selection.
    Input("bub-qs", "value"),
    Input("bub-qs-mode", "value"),
    Input("bub-qs-adv", "value"),
    State("bub-redraw-tick", "data"),
    State("snapshot-pending", "data"),
    prevent_initial_call=True,
)
def custom_time_callback(active, scale, cal_preset, cal_custom,
                          blk_preset, blk_custom, weighting, models,
                          bub_xscale, bub_yscale, bub_xrange, bub_yrange,
                          bub_auto_y, bub_toggles, bub_ptsize, bub_ptalpha,
                          bub_legend_pos, palette_key,
                          bub_qs, bub_qs_mode, bub_qs_adv, tick,
                          snapshot_pending=False):
    """Route Custom Time Axis state changes to the bubble figure.

    On activate: computes a fresh custom figure.
    On deactivate: bumps the redraw tick so update_bubble re-fires and writes
        the standard figure back. Status is updated in-place.
    On error: preserves the previous figure via no_update, writes an error
        message to cta-status.
    """
    # Snapshot gate — see spec 2026-04-24-single-redraw-per-snapshot.
    # This callback shares Output("bubble-graph","figure") with update_bubble
    # and fires on the same bub-* Inputs, so it must honor the same gate.
    if snapshot_pending:
        return no_update, no_update, no_update
    try:
        # 1. Deactivate → bump tick, preserve figure, restore status
        if not active or "yes" not in active:
            from dash import ctx
            return _inactive_outputs(ctx.triggered_id, tick)

        # 2. Module readiness (block-mode only)
        if scale == "block" and cf._BLOCKS is None:
            return (no_update,
                    ("\u26a0 Block mode unavailable: "
                     "BitcoinBlocksDaily.csv missing."),
                    no_update)

        # 3. Input validity
        if not models:
            return no_update, "Select at least one model to fit.", no_update

        # Guard: picker is on "custom" but no value yet
        if scale == "calendar" and cal_preset == "custom" and not cal_custom:
            return no_update, "Enter a date to fit.", no_update
        if scale == "block" and blk_preset == "custom" and blk_custom is None:
            return no_update, "Enter a block number to fit.", no_update

        t0, err = _resolve_t0(scale, cal_preset, cal_custom,
                               blk_preset, blk_custom)
        if err:
            return no_update, err, no_update

        # 4. Build fit input
        t_start = time.perf_counter()
        fi = cf.build_fit_input(scale=scale, t0=t0, weighting=weighting)

        # 5. Run each selected model
        # Resolve the user's Projection Quantiles selection for QR:
        # default mode → bub-qs band names → float pairs via _bands_to_qs;
        # advanced mode → bub-qs-adv is already a list of floats.
        if bub_qs_mode and "advanced" in bub_qs_mode:
            qr_quantiles = tuple(sorted(bub_qs_adv or [])) or None
        else:
            bands = _bands_to_qs(bub_qs or [])
            qr_quantiles = tuple(bands) if bands else None

        results = {}
        if "pl" in models:
            results["pl"] = cf.fit_pl(fi)
        if "qr" in models:
            if qr_quantiles:
                results["qr"] = cf.fit_qr(fi, quantiles=qr_quantiles)
            else:
                # User deselected every quantile — skip QR rather than fit
                # the default 9-quantile set against a list they've cleared.
                results["qr"] = None
        if "bm_floor" in models:
            results["bm_floor"] = cf.fit_bm_floor(fi)
        if "exp" in models:
            results["exp"] = cf.fit_exp(fi)
        if "gomp" in models:
            results["gomp"] = cf.fit_gomp(fi)
        if "hybppl" in models:
            results["hybppl"] = cf.fit_hybppl(fi)
        if "hybppl_0_1u" in models:
            results["hybppl_0_1u"] = cf.fit_hybppl(fi, log_osc=False)

        elapsed_ms = int((time.perf_counter() - t_start) * 1000)
        if elapsed_ms > 5000:
            _LOG.warning("custom_fit slow: %dms params=%s",
                          elapsed_ms,
                          {"scale": scale, "t0": t0, "weighting": weighting})

        # 6. Build figure + status (honor Tab 1 Axes & Range panel)
        auto_y = bool(bub_auto_y and "yes" in bub_auto_y)
        toggles = bub_toggles or []
        show_legend = "show_legend" in toggles
        fig = _build_figure(
            results, scale, str(t0),
            xscale=bub_xscale or "log",
            yscale=bub_yscale or "log",
            xrange=bub_xrange,
            yrange=bub_yrange,
            auto_y=auto_y,
            show_legend=show_legend,
            show_data="show_data" in toggles,
            pt_size=max(2, _ci_or(bub_ptsize, BUBBLE["pt_size"], 1, 20)),
            pt_alpha=_cf_or(bub_ptalpha, BUBBLE["pt_alpha"], 0.1, 1.0),
            show_today="show_today" in toggles,
            show_halvings="show_halvings" in toggles,
            minor_grid="minor_grid" in toggles,
            chart_zoom="chart_zoom" in toggles,
            palette=palette_key or "default",
            legend_pos=bub_legend_pos or "outside",
        )
        sample_counts = [r.n_samples for r in results.values() if r is not None]
        total_n = max(sample_counts, default=0)
        skipped = sum(1 for r in results.values() if r is None)
        status_parts = [
            f"Fit on {total_n:,} samples from t\u2080={t0}.",
            f"{elapsed_ms}ms.",
        ]
        if skipped:
            status_parts.append(f"{skipped} model(s) skipped (see legend).")
        # Surface any FitResult.note diagnostics so the user sees why
        # weighting was degraded, why QR fell back to 3 quantiles, etc.
        notes = [f"{r.name}: {r.note}" for r in results.values()
                  if r is not None and r.note]
        if notes:
            status_parts.append("\u00b7 " + " \u00b7 ".join(notes))
        return fig, " ".join(status_parts), no_update

    except Exception as exc:
        _LOG.error("custom_fit crash: %s", exc, exc_info=True)
        return (no_update,
                f"\u26a0 Internal error: {type(exc).__name__}",
                no_update)


# ══════════════════════════════════════════════════════════════════════════
# $1M Projection Table Modal
# ══════════════════════════════════════════════════════════════════════════

# Live-fit helpers removed 2026-04-14: the projection table is now a
# static JSON produced by tools/build_projection_table.py (rebuilt monthly
# via daily_update.sh). The modal reads _projection_table.json instead of
# running 96 fits per click.


from pathlib import Path as _Path
_PROJECTION_JSON_PATH = (
    _Path(_app_ctx.__file__).resolve().parent / "_projection_table.json"
)


def _load_projection_blob():
    """Load the pre-computed projection table from _projection_table.json.
    Returns None if the file is missing or unreadable — the UI will fall
    back to a 'not available' message."""
    import json
    try:
        return json.loads(_PROJECTION_JSON_PATH.read_text())
    except Exception as exc:
        _LOG.warning("projection table JSON missing/unreadable: %s", exc)
        return None


def _fmt_b(b_val):
    if b_val is None:
        return "\u2014"
    if not np.isfinite(b_val):
        return "\u2014"
    return f"{b_val:.3f}"


def _build_projection_table():
    """Render the pre-computed projection table as Dash components. Reads
    from btc_web/_projection_table.json (rebuilt monthly by
    tools/build_projection_table.py via daily_update.sh). Falls back to
    a 'data unavailable' message if the JSON is missing."""
    blob = _load_projection_blob()
    if blob is None:
        return html.Div([
            html.P(
                "\u26a0 Projection table data not available "
                "(btc_web/_projection_table.json missing or unreadable). "
                "Run `python3 tools/build_projection_table.py --force` on "
                "dev and deploy to regenerate.",
                style={"color": DIM_TEXT, "fontSize": UI_FONT_SM},
            ),
        ])

    generated_at = blob.get("generated_at", "unknown")
    target_usd = blob.get("target_price_usd", 1_000_000)
    models = blob.get("models", [])

    tables = []
    for weighting in blob.get("weightings", []):
        wlbl = weighting.get("label", "?")
        header = [html.Th("t\u2080 preset")]
        for mname in models:
            header.append(html.Th(f"{mname} \u2014 b"))
            header.append(html.Th(f"{mname} \u2014 ${target_usd // 1_000_000}M"))

        body_rows = []
        for row in weighting.get("rows", []):
            lbl = row.get("preset_label", "?")
            cells = [html.Td(lbl)]
            row_cells = row.get("cells", {})
            for mname in models:
                cell = row_cells.get(mname, {"b": None, "date": "\u2014"})
                b_str = _fmt_b(cell.get("b"))
                date_str = cell.get("date", "\u2014")
                cells.append(html.Td(b_str, style={
                    "fontFamily": "monospace", "fontSize": "0.85em"}))
                cells.append(html.Td(date_str, style={
                    "fontFamily": "monospace", "fontSize": "0.85em"}))
            body_rows.append(html.Tr(cells))

        table = dbc.Table(
            [html.Thead(html.Tr(header)), html.Tbody(body_rows)],
            bordered=True, hover=True, responsive=True, size="sm",
            className="mb-4",
        )
        tables.append(html.Div([
            html.H6(f"Weighting: {wlbl}",
                     style={"marginTop": "12px", "marginBottom": "6px"}),
            table,
        ]))

    # Generated-at header (top of body)
    gen_display = generated_at.replace("T", " ").split("+")[0]
    header_div = html.Div([
        html.P([
            html.B("Table generated: "),
            html.Code(gen_display, style={"fontSize": UI_FONT_SM}),
            html.Span(" UTC", style={"fontSize": UI_FONT_SM, "color": DIM_TEXT}),
            html.Span(" \u00b7 refreshed monthly via daily_update.sh",
                       style={"fontSize": UI_FONT_SM, "color": DIM_TEXT,
                              "marginLeft": "8px"}),
        ], style={"marginBottom": "4px"}),
        html.P([
            "Each cell shows the fit's log-log ",
            html.B("exponent (b)"), " and the projected calendar ",
            html.B(f"month Bitcoin price crosses ${target_usd:,} USD"),
            " by solving log\u2081\u2080(price) against the stored slope/"
            "intercept. BM floor uses the 20-percentile support line; QR "
            "uses the median (Q50%) line; Exp is linear-t so it is ",
            html.Em("both"), " t\u2080- and weighting-invariant by design.",
        ], style={"fontSize": UI_FONT_SM, "color": DIM_TEXT}),
        html.P([
            html.Small([
                "Legend: ",
                html.Code("YYYY-MM"), " projected month \u00b7 ",
                html.Code(">YYYY"), " projection past year \u00b7 ",
                html.Code("<2010"), " fit already above target pre-2010 \u00b7 ",
                html.Code("\u2014"), " degenerate/failed fit.",
            ]),
        ], style={"color": DIM_TEXT}),
    ])
    return [header_div] + tables


@callback(
    Output("cta-proj-modal", "is_open"),
    Output("cta-proj-modal-body", "children"),
    Input("cta-open-proj-modal", "n_clicks"),
    Input("cta-proj-modal-close", "n_clicks"),
    State("cta-proj-modal", "is_open"),
    prevent_initial_call=True,
)
def toggle_projection_modal(open_clicks, close_clicks, is_open):
    """Open the modal on button click (computing the table lazily); close
    on the close button. Computation is ~5s for the full 6×4×4 grid, so
    wrap the body in dcc.Loading (already done in layout)."""
    from dash import ctx
    trigger = ctx.triggered_id
    if trigger == "cta-open-proj-modal":
        try:
            body = _build_projection_table()
        except Exception as exc:
            _LOG.error("projection table build failed: %s", exc, exc_info=True)
            body = html.Pre(f"Failed to build table: {type(exc).__name__}: {exc}")
        return True, body
    if trigger == "cta-proj-modal-close":
        return False, no_update
    return no_update, no_update
