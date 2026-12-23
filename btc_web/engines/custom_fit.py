"""Custom Time Axis — fit engine.

Pure functions on cached numpy arrays. No Dash dependencies.
See docs/superpowers/specs/2026-04-13-custom-time-axis-design.md section 3.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import scipy.stats

_LOG = logging.getLogger("custom_fit")

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_PRICE_CSV = _REPO_ROOT / "BitcoinPricesDaily.csv"
_BLOCK_CSV = _REPO_ROOT / "BitcoinBlocksDaily.csv"


# ──────────────────────────────────────────────────────────────────────────
# Data classes
# ──────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FitInput:
    t: np.ndarray            # user-chosen scale (years or raw block-units)
    price: np.ndarray        # aligned with t
    weighting: str           # "none" | "inv_t" | "inv_sqrt_t" | "log_density"
    # t-units per year: 1.0 on the calendar axis, BLOCKS_PER_YEAR on the
    # block axis. Only models with a fixed-period term (HybPPL's calendar
    # oscillator) need it, to keep their frequency bounds meaningful.
    units_per_year: float = 1.0


@dataclass
class FitResult:
    name: str
    params: dict
    t_plot: np.ndarray
    y_plot: Union[np.ndarray, dict]     # array for PL/Exp/BM-floor, dict for QR
    n_samples: int
    r2: float
    elapsed_ms: float
    note: Optional[str] = None


# ──────────────────────────────────────────────────────────────────────────
# Cached price + block arrays (loaded once per worker at import time)
# ──────────────────────────────────────────────────────────────────────────

_DATES: Optional[pd.DatetimeIndex] = None
_PRICES: Optional[np.ndarray] = None
_BLOCKS: Optional[np.ndarray] = None
_BLOCK_CAP: Optional[int] = None
_BLOCK_MAP_LOADED: bool = False

# Nominal block rate (one per 10 min). On the block axis HybPPL's "calendar"
# oscillator is fitted in these block-years, so a halving (210,000 blocks)
# is ~3.99 of them.
BLOCKS_PER_YEAR = 365.25 * 144


def _load_price_arrays_once() -> None:
    """Load dates + prices directly from BitcoinPricesDaily.csv.
    Cached for the lifetime of the worker."""
    global _DATES, _PRICES
    if _DATES is not None:
        return
    if not _PRICE_CSV.exists():
        raise RuntimeError(
            f"custom_fit: {_PRICE_CSV} missing. Run update_prices.py first.")
    df = pd.read_csv(_PRICE_CSV)
    # DatetimeIndex (not Series) so (_DATES - t0).days returns a TimedeltaIndex
    _DATES = pd.DatetimeIndex(pd.to_datetime(df["Date"], format="%m/%d/%y"))
    _PRICES = df["Price"].to_numpy(dtype=np.float64)
    # Defense-in-depth: cached arrays are read across every fit request, so
    # make them immutable to catch accidental in-place mutation.
    _PRICES.setflags(write=False)
    _LOG.info("custom_fit: loaded %d price rows", len(_PRICES))


def _load_block_array_once() -> None:
    """Load block heights from BitcoinBlocksDaily.csv and compute the 2016 cap.

    Raises RuntimeError on alignment failure (misaligned = data corruption or
    stale block CSV). The module-level wrapper at the bottom of this file
    catches Exception and leaves `_BLOCKS = None`, so in practice this
    downgrades alignment errors to "block mode unavailable, calendar works".
    That is the safer prod default: a daily price-update row ahead of the
    block CSV shouldn't crash the whole app. Ops: if /health reports
    block_map_loaded=false, rerun `tools/build_block_map.py --append`.
    """
    global _BLOCKS, _BLOCK_CAP, _BLOCK_MAP_LOADED
    if _DATES is None:
        _load_price_arrays_once()
    if not _BLOCK_CSV.exists():
        _LOG.error(
            "custom_fit: block map missing at %s; block mode disabled",
            _BLOCK_CSV,
        )
        return
    df = pd.read_csv(_BLOCK_CSV, parse_dates=["date"])
    # Hard-fail on alignment failure — data corruption per spec §5 case P
    if len(df) != len(_DATES):
        raise RuntimeError(
            f"custom_fit: block/price row count mismatch: "
            f"{len(df)} vs {len(_DATES)} — data corruption, refusing to load."
        )
    if not (df["date"].values == _DATES.values).all():
        raise RuntimeError(
            "custom_fit: block/price dates not aligned row-for-row — "
            "data corruption, refusing to load."
        )
    _BLOCKS = df["blockheight"].to_numpy(dtype=np.int64)
    _BLOCKS.setflags(write=False)  # read-only; prevents accidental mutation
    # Compute _BLOCK_CAP from the last row on or before 2015-12-31
    cap_mask = df["date"] <= pd.Timestamp("2015-12-31")
    if cap_mask.any():
        _BLOCK_CAP = int(df.loc[cap_mask, "blockheight"].iloc[-1])
    _BLOCK_MAP_LOADED = True
    _LOG.info(
        "custom_fit: loaded %d block rows, cap=%s", len(df), _BLOCK_CAP)


# Eager-load at module import so _BLOCK_CAP is available when layout/custom_time.py
# reads it, and so /health reports block_map_loaded:true from the first request.
try:
    _load_price_arrays_once()
    _load_block_array_once()
except Exception as _exc:  # noqa: BLE001
    _LOG.error("custom_fit eager load failed: %s", _exc)


def date_to_block_height(ts) -> Optional[float]:
    """Block height at a date: interpolated between daily closes inside the
    block map (exact on the day), extrapolated at the nominal 144 blocks/day
    after its last day, None before it starts (not guessed)."""
    if _DATES is None or _BLOCKS is None:
        return None
    dd = float((pd.Timestamp(ts) - _DATES[0]).days)
    if dd < 0:
        return None
    last = float((_DATES[-1] - _DATES[0]).days)
    if dd <= last:
        days = (_DATES - _DATES[0]).days.values.astype(np.float64)
        return float(np.interp(dd, days, _BLOCKS.astype(np.float64)))
    return float(_BLOCKS[-1]) + 144.0 * (dd - last)


def block_height_to_date(h: float) -> Optional[pd.Timestamp]:
    """Inverse of date_to_block_height (None before the block map)."""
    if _DATES is None or _BLOCKS is None or h < float(_BLOCKS[0]):
        return None
    if h <= float(_BLOCKS[-1]):
        days = (_DATES - _DATES[0]).days.values.astype(np.float64)
        dd = float(np.interp(h, _BLOCKS.astype(np.float64), days))
        return _DATES[0] + pd.Timedelta(days=round(dd))
    return _DATES[-1] + pd.Timedelta(
        days=round((h - float(_BLOCKS[-1])) / 144.0))


def block_heights_to_date_strings(heights) -> list:
    """Vectorised block_height_to_date for hover text: "YYYY-MM-DD" inside
    the block map, "~YYYY-MM-DD" when projected past it (144/day), "—"
    before it starts."""
    h = np.asarray(heights, float)
    if _DATES is None or _BLOCKS is None:
        return ["\u2014"] * len(h)
    blocks = _BLOCKS.astype(np.float64)
    days = (_DATES - _DATES[0]).days.values.astype(np.float64)
    past = h <= blocks[-1]
    dd = np.where(past, np.interp(h, blocks, days),
                  days[-1] + (h - blocks[-1]) / 144.0)
    ts = _DATES[0] + pd.to_timedelta(np.round(dd), unit="D")
    out = []
    for hi, p_, t in zip(h, past, ts):
        if hi < blocks[0]:
            out.append("\u2014")
        else:
            out.append(("" if p_ else "~") + t.strftime("%Y-%m-%d"))
    return out


def year_block_heights(years) -> list:
    """[(year, block height on 1 Jan of that year)] for the block axis's
    calendar markers (see date_to_block_height). Years before the block map
    starts are skipped."""
    out = []
    for y in years:
        h = date_to_block_height(f"{int(y)}-01-01")
        if h is not None:
            out.append((int(y), h))
    return out


def build_fit_input(scale: str, t0, weighting: str) -> FitInput:
    """Build a FitInput for the given scale + t0 + weighting.

    Calendar: t = (dates - t0).days / 365.25
    Block:    t = blocks - t0_block
    """
    if _DATES is None:
        _load_price_arrays_once()
        _load_block_array_once()
    assert _DATES is not None and _PRICES is not None

    if scale == "calendar":
        t0_ts = pd.Timestamp(t0)
        t_raw = (_DATES - t0_ts).days.values.astype(np.float64) / 365.25
    elif scale == "block":
        if _BLOCKS is None:
            raise RuntimeError(
                "block map unavailable; cannot build block-mode FitInput")
        t_raw = (_BLOCKS - int(t0)).astype(np.float64)
        return FitInput(t=t_raw, price=_PRICES, weighting=weighting,
                        units_per_year=BLOCKS_PER_YEAR)
    else:
        raise ValueError(f"unknown scale {scale!r}")
    return FitInput(t=t_raw, price=_PRICES, weighting=weighting)


# ──────────────────────────────────────────────────────────────────────────
# Weight computer
# ──────────────────────────────────────────────────────────────────────────

def _compute_weights(t_positive: np.ndarray,
                      mode: str) -> tuple[np.ndarray, bool]:
    """Return (weights, degraded_flag). Weights normalized to mean=1.0.
    `degraded=True` when KDE fell back to uniform due to small-n or failure."""
    n = len(t_positive)
    if mode == "none":
        return np.ones(n), False
    if n < 30:
        return np.ones(n), True
    try:
        if mode == "inv_t":
            w = 1.0 / t_positive
        elif mode == "inv_sqrt_t":
            w = 1.0 / np.sqrt(t_positive)
        elif mode == "log_density":
            log_t = np.log10(t_positive)
            kde = scipy.stats.gaussian_kde(log_t)  # Scott's rule default
            dens = kde(log_t)
            w = 1.0 / np.maximum(dens, 1e-9)
        else:
            # Unknown mode → uniform fallback with no degradation flag
            return np.ones(n), False
    except Exception as exc:
        _LOG.warning("custom_fit weight compute failed: %s", exc)
        return np.ones(n), True
    # Normalize to mean=1
    w = w * (n / w.sum())
    return w, False


# ──────────────────────────────────────────────────────────────────────────
# Fit functions
# ──────────────────────────────────────────────────────────────────────────

_T_PLOT_POINTS = 400
_QR_FULL = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
_QR_REDUCED = (0.25, 0.50, 0.75)


def fit_pl(fi: FitInput) -> Optional[FitResult]:
    """Power Law — closed-form OLS on log-log. Supports weighting."""
    t0 = time.perf_counter()
    mask = fi.t > 0
    t = fi.t[mask]
    price = fi.price[mask]
    n = len(t)
    if n < 3:
        return None
    log_t = np.log10(t)
    log_p = np.log10(price)
    weights, degraded = _compute_weights(t, fi.weighting)

    if fi.weighting == "none":
        res = scipy.stats.linregress(log_t, log_p)
        slope, intercept = float(res.slope), float(res.intercept)
        r2 = float(res.rvalue ** 2)
    else:
        # np.polyfit uses w as sqrt-of-weights per the loss Σ w[j]² · r[j]²
        slope, intercept = np.polyfit(
            log_t, log_p, 1, w=np.sqrt(weights))
        slope = float(slope)
        intercept = float(intercept)
        pred = slope * log_t + intercept
        wbar = (weights * log_p).sum() / weights.sum()
        ss_res = (weights * (log_p - pred) ** 2).sum()
        ss_tot = (weights * (log_p - wbar) ** 2).sum()
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    t_plot = np.logspace(
        np.log10(max(t.min(), 1e-6)),
        np.log10(t.max() * 1.1), _T_PLOT_POINTS,
    )
    y_plot = slope * np.log10(t_plot) + intercept
    note = "weighting degraded (n<30)" if degraded else None
    return FitResult(
        name="PL",
        params={"slope": slope, "intercept": intercept},
        t_plot=t_plot, y_plot=y_plot,
        n_samples=n, r2=r2,
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        note=note,
    )


def fit_exp(fi: FitInput) -> Optional[FitResult]:
    """Exponential — closed-form OLS on log-linear. Uses ALL samples (no t>0 mask)."""
    t0 = time.perf_counter()
    n = len(fi.t)
    if n < 3:
        return None
    log_p = np.log10(fi.price)
    res = scipy.stats.linregress(fi.t, log_p)
    slope = float(res.slope)
    intercept = float(res.intercept)
    t_plot = np.linspace(fi.t.min(), fi.t.max() * 1.1, _T_PLOT_POINTS)
    y_plot = slope * t_plot + intercept
    return FitResult(
        name="Exp",
        params={"slope": slope, "intercept": intercept},
        t_plot=t_plot, y_plot=y_plot,
        n_samples=n, r2=float(res.rvalue ** 2),
        elapsed_ms=(time.perf_counter() - t0) * 1000,
    )


def fit_gomp(fi: FitInput) -> Optional[FitResult]:
    """Gompertz — non-linear curve_fit on log10(price) = K·exp(-exp(-r·(t-t0))).

    Uses DE for robust global search, then curve_fit polish. Fitting happens
    in a normalised t-space (t/t_scale ∈ [0, 1]) so the r-parameter is
    always on a unit scale regardless of whether the panel's x axis is
    calendar years (t ~ O(10)) or raw block offsets (t ~ O(10⁵)). Without
    this, block-mode fits snap to a near-step function at t₀ because the
    natural r range in raw blocks is ~10⁻⁵ — far below the years-scale
    lower bound of 0.05. Stored params are converted back to raw-t units
    so downstream code (`_eval_fit_on_range`) can use them directly.

    Honors fi.weighting via _compute_weights (same pattern as fit_pl).
    """
    import scipy.optimize as sopt
    t0_wall = time.perf_counter()
    mask = fi.t > 0  # Gompertz model is defined for t>0 only
    t = fi.t[mask]
    price = fi.price[mask]
    n = len(t)
    if n < 10:
        return None
    log_p = np.log10(price)
    weights, degraded = _compute_weights(t, fi.weighting)

    # Normalise t for fitting so bounds are scale-free.
    t_scale = max(float(t.max()), 1.0)
    t_n = t / t_scale

    def _model(tt_n, K, r_n, t0_n):
        return K * np.exp(-np.exp(-r_n * (tt_n - t0_n)))

    # Bounds in NORMALISED space:
    #   K    in [3, 12]      — saturation log10 price ($1k - $1T)
    #   r_n  in [0.5, 50]    — normalised growth rate; 50/t_scale covers
    #                          sub-second transitions in either mode
    #   t0_n in [0.001, 1.0] — inflection anywhere inside data range
    bounds_lo = [3.0, 0.5, 0.001]
    bounds_hi = [12.0, 50.0, 1.0]

    def _objective(params):
        pred = _model(t_n, *params)
        if fi.weighting != "none":
            return float(np.sum(weights * (log_p - pred) ** 2))
        return float(np.sum((log_p - pred) ** 2))

    bounds = list(zip(bounds_lo, bounds_hi))
    try:
        res = sopt.differential_evolution(
            _objective, bounds, maxiter=2000, seed=42,
            tol=1e-12, polish=True, popsize=20, workers=1,
        )
        popt = res.x
    except Exception as e:
        _LOG.warning("fit_gomp DE failed: %s", e)
        return None

    sigma = None
    if fi.weighting != "none":
        sigma = np.where(weights > 0,
                         1.0 / np.sqrt(np.maximum(weights, 1e-12)),
                         np.inf)
    try:
        popt, _ = sopt.curve_fit(_model, t_n, log_p, p0=popt,
                                 bounds=(bounds_lo, bounds_hi),
                                 sigma=sigma, maxfev=10000)
    except Exception:
        pass  # keep DE result

    K, r_n, t0_n = float(popt[0]), float(popt[1]), float(popt[2])
    # Convert back to raw-t units:  r · t  ≡  r_n · (t / t_scale)
    # so  r = r_n / t_scale  and  t0 = t0_n · t_scale.
    r = r_n / t_scale
    t0 = t0_n * t_scale

    pred_train = K * np.exp(-np.exp(-r * (t - t0)))
    if fi.weighting != "none":
        wbar = (weights * log_p).sum() / weights.sum()
        ss_res = (weights * (log_p - pred_train) ** 2).sum()
        ss_tot = (weights * (log_p - wbar) ** 2).sum()
    else:
        ss_res = float(np.sum((log_p - pred_train) ** 2))
        ss_tot = float(np.sum((log_p - log_p.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # Plot curve (re-extended at render time by _eval_fit_on_range)
    lo = max(float(t.min()), 1e-3)
    hi = float(t.max()) * 1.1
    t_plot = np.logspace(np.log10(lo), np.log10(hi), _T_PLOT_POINTS)
    y_plot = K * np.exp(-np.exp(-r * (t_plot - t0)))

    note = "weighting degraded (n<30)" if degraded else None
    return FitResult(
        name="Gomp",
        params={"K": K, "r": r, "t0": t0},
        t_plot=t_plot, y_plot=y_plot,
        n_samples=n, r2=r2,
        elapsed_ms=(time.perf_counter() - t0_wall) * 1000,
        note=note,
    )


# HybPPL: log10 p = A + B·log10(t) + C1·t^-D·cos(W_log·ln t + PHI1)
#                  + C2·cos(W_cal·t + PHI2)
# Same form and DE bounds as tools/fit_hybppl.py, except A and B are widened
# because a user-chosen t0 moves them far from the 2009-07-25 values.
_HYB_BOUNDS = [
    (-6.0, 6.0),       # A
    (0.5, 10.0),       # B
    (0.01, 3.0),       # C1
    (2.0, 40.0),       # W_log (rad per unit ln t)
    (-np.pi, np.pi),   # PHI1
    (0.01, 2.0),       # D
    (0.0, 2.0),        # C2
    (0.5, 10.0),       # W_cal (rad per year-equivalent)
    (-np.pi, np.pi),   # PHI2
]
_HYB_KEYS = ("A", "B", "C1", "W_log", "PHI1", "D", "C2", "W_cal", "PHI2")
_HYB_T_MIN_YEARS = 1.0   # fit window starts 1 yr after t0, as in fit_hybppl.py
_HYB_DE_POINTS = 400


def _hyb_log10_years(ty, A, B, C1, W_log, PHI1, D, C2, W_cal, PHI2):
    """HybPPL in year-equivalent t. Broadcasts over a (k, 1) parameter
    column against a (n,) t row for vectorised DE."""
    ts = np.maximum(ty, 0.1)
    return (A + B * np.log10(ts)
            + C1 * ts ** (-D) * np.cos(W_log * np.log(ts) + PHI1)
            + C2 * np.cos(W_cal * ts + PHI2))


def hybppl_eval(params: dict, t) -> np.ndarray:
    """Evaluate a fit_hybppl result's log10 price at raw-axis t."""
    ty = np.asarray(t, float) / params["units_per_year"]
    return _hyb_log10_years(ty, *(params[k] for k in _HYB_KEYS))


# log_osc=False drops the damped log-periodic term (production cfg_0_1u):
# only these _HYB_KEYS indices are free; the rest are pinned at 0 so
# hybppl_eval needs no second code path (C1 = 0 zeroes the term).
_HYB_FREE_0_1U = (0, 1, 6, 7, 8)   # A, B, C2, W_cal, PHI2


def fit_hybppl(fi: FitInput, log_osc: bool = True) -> Optional[FitResult]:
    """HybPPL — damped log-periodic + undamped fixed-period oscillator on a
    power law, fitted by vectorised differential evolution + least-squares
    polish. log_osc=False fits the 0·1u variant (power law + undamped
    fixed-period oscillator only).

    Fitting runs in year-equivalent units (t / fi.units_per_year) so the
    fixed-period oscillator's frequency bounds mean the same thing on the
    calendar and block axes; on the block axis it is a block-periodic
    (halving-locked) term. Samples earlier than one year-equivalent after
    t0 are dropped (the damped term diverges as t -> 0), matching the
    production HybPPL fit. Honors fi.weighting via _compute_weights.
    """
    import scipy.optimize as sopt
    t0_wall = time.perf_counter()
    upy = float(fi.units_per_year)
    mask = fi.t >= _HYB_T_MIN_YEARS * upy
    t = fi.t[mask]
    price = fi.price[mask]
    n = len(t)
    if n < 50:
        return None
    ty = t / upy
    log_p = np.log10(price)
    weights, degraded = _compute_weights(ty, fi.weighting)
    sqrt_w = np.sqrt(weights)

    # The global DE search runs on a ~_HYB_DE_POINTS subsample (the daily
    # series is heavily oversampled for 9 smooth parameters); least-squares
    # then polishes on every sample. On real data this lands on the same
    # optimum as a full-data DE (cost equal to 1e-6) in ~1 s instead of ~20 s
    # — the callback is synchronous.
    stride = max(1, n // _HYB_DE_POINTS)
    ty_s, lp_s, w_s = ty[::stride], log_p[::stride], weights[::stride]

    free = tuple(range(len(_HYB_KEYS))) if log_osc else _HYB_FREE_0_1U
    bounds = [_HYB_BOUNDS[i] for i in free]

    def _full(p_free):
        """Free-parameter vector (or (k, S) population) → all 9, pinned = 0."""
        p_free = np.asarray(p_free, float)
        out = np.zeros((len(_HYB_KEYS),) + p_free.shape[1:])
        out[list(free)] = p_free
        return out

    def _objective(pop):
        # vectorized=True: pop is (k, S); return (S,) costs.
        pred = _hyb_log10_years(ty_s[None, :],
                                *(p[:, None] for p in _full(pop)))
        return np.sum(w_s * (lp_s - pred) ** 2, axis=1)

    def _resid(p):
        return sqrt_w * (log_p - _hyb_log10_years(ty, *_full(p)))

    try:
        res = sopt.differential_evolution(
            _objective, bounds, maxiter=1000, seed=42, tol=1e-6,
            polish=False, popsize=15, vectorized=True, updating="deferred",
        )
        pfree = res.x
        lo, hi = zip(*bounds)
        ls = sopt.least_squares(_resid, pfree, bounds=(lo, hi))
        if ls.success and ls.cost * 2 <= float(np.sum(_resid(pfree) ** 2)):
            pfree = ls.x
    except Exception as e:
        _LOG.warning("fit_hybppl failed: %s", e)
        return None
    popt = _full(pfree)

    params = {k: float(v) for k, v in zip(_HYB_KEYS, popt)}
    params["units_per_year"] = upy
    params["slope"] = params["B"]          # legend's b=

    pred = _hyb_log10_years(ty, *popt)
    wbar = (weights * log_p).sum() / weights.sum()
    ss_res = float((weights * (log_p - pred) ** 2).sum())
    ss_tot = float((weights * (log_p - wbar) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    t_plot = np.logspace(np.log10(t.min()), np.log10(t.max() * 1.1),
                         _T_PLOT_POINTS)
    y_plot = hybppl_eval(params, t_plot)
    period = 2 * np.pi / params["W_cal"]
    unit = "yr" if upy == 1.0 else "block-yr"
    note_parts = [
        f"cycle period {period:.2f} {unit}",
        "weighting degraded (n<30)" if degraded else None,
    ]
    return FitResult(
        name="HybPPL" if log_osc else "HybPPL 0\u00b71u", params=params,
        t_plot=t_plot, y_plot=y_plot,
        n_samples=n, r2=r2,
        elapsed_ms=(time.perf_counter() - t0_wall) * 1000,
        note=" | ".join(p for p in note_parts if p),
    )


def fit_qr(fi: FitInput,
            quantiles: Optional[tuple] = None) -> Optional[FitResult]:
    """Quantile Regression — statsmodels QuantReg per-quantile.

    `quantiles`: explicit list of floats in (0, 1). When None, the default is
    `_QR_FULL` for n≥30 or `_QR_REDUCED` for 10≤n<30. When the caller passes
    their own list (e.g. from the Projection Quantiles panel), we respect it.

    Weighting is applied via multinomial resampling because statsmodels.QuantReg
    does not accept sample weights. Approximate but unbiased in expectation.
    """
    import statsmodels.api as sm
    t0 = time.perf_counter()
    mask = fi.t > 0
    t = fi.t[mask]
    price = fi.price[mask]
    n = len(t)
    if n < 10:
        return None
    auto_reduced = False
    if quantiles is None:
        if n >= 30:
            quantiles = _QR_FULL
        else:
            quantiles = _QR_REDUCED
            auto_reduced = True

    log_t = np.log10(t)
    log_p = np.log10(price)

    if fi.weighting != "none":
        weights, degraded = _compute_weights(t, fi.weighting)
        rng = np.random.default_rng(0)
        probs = weights / weights.sum()
        idx = rng.choice(n, size=5 * n, replace=True, p=probs)
        log_t_fit = log_t[idx]
        log_p_fit = log_p[idx]
        resample_note = "QR weighted via resampling (approximate)"
    else:
        log_t_fit = log_t
        log_p_fit = log_p
        resample_note = None
        degraded = False

    X = sm.add_constant(log_t_fit)
    slopes: dict = {}
    intercepts: dict = {}
    try:
        for q in quantiles:
            mdl = sm.QuantReg(log_p_fit, X).fit(q=q, max_iter=10000)
            intercept, slope = mdl.params
            slopes[q] = float(slope)
            intercepts[q] = float(intercept)
    except Exception as exc:
        elapsed = (time.perf_counter() - t0) * 1000
        return FitResult(
            name="QR", params={}, t_plot=np.array([]), y_plot={},
            n_samples=n, r2=float("nan"), elapsed_ms=elapsed,
            note=f"Fit failed: {type(exc).__name__}",
        )

    t_plot = np.logspace(
        np.log10(max(t.min(), 1e-6)),
        np.log10(t.max() * 1.1), _T_PLOT_POINTS,
    )
    log_t_plot = np.log10(t_plot)
    y_plot: dict = {}
    for q in quantiles:
        y_plot[q] = slopes[q] * log_t_plot + intercepts[q]

    note_parts = [
        resample_note,
        "weighting degraded (n<30)" if degraded else None,
        "reduced quantiles (n<30)" if auto_reduced else None,
    ]
    note = " | ".join(p for p in note_parts if p) or None

    return FitResult(
        name="QR",
        params={"slopes": slopes, "intercepts": intercepts},
        t_plot=t_plot, y_plot=y_plot,
        n_samples=n, r2=float("nan"),
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        note=note,
    )


# ──────────────────────────────────────────────────────────────────────────
# BM-floor — feature-local implementation (weight-aware)
# ──────────────────────────────────────────────────────────────────────────
# This replaces the earlier shim into tools/model_toolkit/support.py::
# fit_support(). We implement the same algorithm here directly so the
# user's weighting choice propagates all the way through:
#
#   1. OLS (optionally weighted) on log_t / log_p → residuals
#   2. Bottom 20th percentile filter (weighted percentile when weights
#      are non-uniform) → pick "support" subset
#   3. QuantReg q=0.50 on the support subset (weighted via multinomial
#      resampling, same approach as fit_qr)
#
# The unweighted path is numerically equivalent to `fit_support`, so
# pre-existing projections don't shift for weighting=none.

def _weighted_percentile(values: np.ndarray, weights: np.ndarray,
                          pct: float) -> float:
    """Return the `pct`-th percentile (0-100) of `values` under `weights`.
    Implemented via sorted cumulative-weight interpolation."""
    if len(values) == 0:
        return float("nan")
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum = np.cumsum(w_sorted)
    target = (pct / 100.0) * cum[-1]
    return float(np.interp(target, cum, v_sorted))


def fit_bm_floor(fi: FitInput) -> Optional[FitResult]:
    """BM-floor: bottom-20th-percentile support line via OLS→filter→QR.

    Feature-local implementation. The earlier version delegated to
    tools/model_toolkit/support.py::fit_support via a shim, which didn't
    accept sample weights. Rewritten here so the user's weighting choice
    actually drives the fit end-to-end.
    """
    import statsmodels.api as sm
    t0 = time.perf_counter()
    mask = fi.t > (1.0 / 365.25)  # log-safe: drop t ≤ 1 day
    t = fi.t[mask]
    price = fi.price[mask]
    n = len(t)
    if n < 50:
        return None

    log_t = np.log10(t)
    log_p = np.log10(price)

    try:
        weights, degraded = _compute_weights(t, fi.weighting)

        # Step 1: (weighted) OLS for residuals
        if fi.weighting == "none":
            ols = scipy.stats.linregress(log_t, log_p)
            slope_ols = float(ols.slope)
            intercept_ols = float(ols.intercept)
        else:
            slope_ols, intercept_ols = np.polyfit(
                log_t, log_p, 1, w=np.sqrt(weights))
            slope_ols = float(slope_ols)
            intercept_ols = float(intercept_ols)
        residuals = log_p - (intercept_ols + slope_ols * log_t)

        # Step 2: bottom-20th-percentile filter (weighted percentile)
        if fi.weighting == "none":
            cutoff = float(np.percentile(residuals, 20))
        else:
            cutoff = _weighted_percentile(residuals, weights, 20)
        support_mask = residuals <= cutoff
        n_support = int(support_mask.sum())
        if n_support < 5:
            return FitResult(
                name="BM floor", params={},
                t_plot=np.array([]), y_plot=np.array([]),
                n_samples=n, r2=float("nan"),
                elapsed_ms=(time.perf_counter() - t0) * 1000,
                note="support subset too small",
            )

        log_t_sup = log_t[support_mask]
        log_p_sup = log_p[support_mask]
        w_sup = weights[support_mask]

        # Step 3: QuantReg q=0.50 on the support subset
        if fi.weighting == "none":
            X = sm.add_constant(log_t_sup)
            res = sm.QuantReg(log_p_sup, X).fit(q=0.50, max_iter=10000)
        else:
            # Weighted via multinomial resampling (5×n draws, seeded for
            # determinism — matches fit_qr's weighting strategy).
            rng = np.random.default_rng(0)
            probs = w_sup / w_sup.sum()
            idx = rng.choice(n_support, size=5 * n_support,
                              replace=True, p=probs)
            X = sm.add_constant(log_t_sup[idx])
            res = sm.QuantReg(log_p_sup[idx], X).fit(q=0.50, max_iter=10000)

        intercept = float(res.params[0])
        slope = float(res.params[1])
    except Exception as exc:
        return FitResult(
            name="BM floor", params={},
            t_plot=np.array([]), y_plot=np.array([]),
            n_samples=n, r2=float("nan"),
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            note=f"Fit failed: {type(exc).__name__}",
        )

    # R² is not meaningful for a support line: it sits BELOW the data
    # mean by construction, so 1 − ss_res/ss_tot goes deeply negative.
    # Report NaN; UI shows "—" instead of a misleading number.
    r2 = float("nan")

    t_plot = np.logspace(
        np.log10(max(t.min(), 1e-6)),
        np.log10(t.max() * 1.1), _T_PLOT_POINTS,
    )
    y_plot = slope * np.log10(t_plot) + intercept
    note_parts = [
        "weighting degraded (n<30)" if degraded else None,
        ("QR on support: weighted via resampling (approximate)"
          if fi.weighting != "none" else None),
    ]
    note = " | ".join(p for p in note_parts if p) or None
    return FitResult(
        name="BM floor",
        params={"slope": slope, "intercept": intercept},
        t_plot=t_plot, y_plot=y_plot,
        n_samples=n, r2=r2,
        elapsed_ms=(time.perf_counter() - t0) * 1000,
        note=note,
    )
