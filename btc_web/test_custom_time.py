"""Unit tests for btc_web/engines/custom_fit.py and _custom_time_presets.py."""
from __future__ import annotations

import math
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "btc_web"))
sys.path.insert(0, str(_ROOT))

from engines import custom_fit as cf  # noqa: E402
from _custom_time_presets import (  # noqa: E402
    CAL_PRESETS, BLK_PRESETS, CAL_PRESET_BY_KEY, BLK_PRESET_BY_KEY,
)


# ──────────────────────────────────────────────────────────────────────────
# _compute_weights
# ──────────────────────────────────────────────────────────────────────────

def test_compute_weights_none_returns_ones():
    t = np.linspace(1.0, 10.0, 100)
    w, degraded = cf._compute_weights(t, "none")
    assert np.allclose(w, 1.0)
    assert degraded is False


def test_compute_weights_inv_t_monotone_and_mean_one():
    t = np.linspace(1.0, 10.0, 100)
    w, degraded = cf._compute_weights(t, "inv_t")
    assert w[0] > w[-1]  # early > late
    assert abs(w.mean() - 1.0) < 1e-9
    assert degraded is False


def test_compute_weights_inv_sqrt_t_mean_one():
    t = np.linspace(1.0, 10.0, 100)
    w, _ = cf._compute_weights(t, "inv_sqrt_t")
    assert abs(w.mean() - 1.0) < 1e-9


def test_compute_weights_log_density_mean_one():
    rng = np.random.default_rng(0)
    t = rng.uniform(1.0, 100.0, 500)
    w, degraded = cf._compute_weights(t, "log_density")
    assert abs(w.mean() - 1.0) < 1e-6
    assert degraded is False


def test_compute_weights_small_n_falls_back_to_uniform():
    t = np.linspace(1.0, 5.0, 20)
    w, degraded = cf._compute_weights(t, "log_density")
    assert np.allclose(w, 1.0)
    assert degraded is True


def test_compute_weights_unknown_mode_returns_uniform():
    t = np.linspace(1.0, 10.0, 100)
    w, _ = cf._compute_weights(t, "nonsense_mode")
    assert np.allclose(w, 1.0)


# ──────────────────────────────────────────────────────────────────────────
# fit_pl
# ──────────────────────────────────────────────────────────────────────────

def _synth_pl(slope=5.0, intercept=-1.5, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.5, 16.0, n)
    log_p = slope * np.log10(t) + intercept + rng.normal(0, 0.05, n)
    return t, 10 ** log_p


def test_fit_pl_recovers_slope():
    t, p = _synth_pl(slope=5.73, intercept=-1.20)
    fi = cf.FitInput(t=t, price=p, weighting="none")
    r = cf.fit_pl(fi)
    assert r is not None
    assert abs(r.params["slope"] - 5.73) < 0.05
    assert abs(r.params["intercept"] - (-1.20)) < 0.1
    assert r.r2 > 0.99
    assert r.n_samples > 100


def test_fit_pl_returns_none_when_insufficient_samples():
    fi = cf.FitInput(
        t=np.array([1.0, 2.0]), price=np.array([10.0, 20.0]),
        weighting="none",
    )
    assert cf.fit_pl(fi) is None


def test_fit_pl_drops_t_le_zero():
    """Regression: PL must drop exactly the t ≤ 0 rows (not one fewer, not
    one more). A broken mask that kept a single negative-t row would still
    yield a valid fit but fail this equality check."""
    t = np.linspace(-5.0, 10.0, 100)  # half negative
    p = np.where(t > 0, 10 ** (3.0 * np.log10(np.abs(t) + 0.01)), 1.0)
    fi = cf.FitInput(t=t, price=p, weighting="none")
    r = cf.fit_pl(fi)
    assert r is not None
    expected_n = int((t > 0).sum())
    assert r.n_samples == expected_n, (
        f"fit_pl kept {r.n_samples} samples but mask says {expected_n}")


def test_fit_pl_weighted_differs_from_unweighted():
    t, p = _synth_pl()
    r_none = cf.fit_pl(cf.FitInput(t=t, price=p, weighting="none"))
    r_inv = cf.fit_pl(cf.FitInput(t=t, price=p, weighting="inv_t"))
    assert r_none.params["slope"] != r_inv.params["slope"]


# ──────────────────────────────────────────────────────────────────────────
# fit_exp
# ──────────────────────────────────────────────────────────────────────────

def test_fit_exp_recovers_and_keeps_negative_t():
    rng = np.random.default_rng(0)
    n = 500
    t = np.linspace(-5.0, 10.0, n)
    log_p = 0.35 * t + 2.0 + rng.normal(0, 0.05, n)
    fi = cf.FitInput(t=t, price=10 ** log_p, weighting="none")
    r = cf.fit_exp(fi)
    assert r is not None
    assert abs(r.params["slope"] - 0.35) < 0.02
    assert abs(r.params["intercept"] - 2.0) < 0.1
    assert r.n_samples == n  # no mask


def test_fit_exp_returns_none_when_insufficient_samples():
    fi = cf.FitInput(
        t=np.array([1.0, 2.0]), price=np.array([10.0, 20.0]),
        weighting="none",
    )
    assert cf.fit_exp(fi) is None


# ──────────────────────────────────────────────────────────────────────────
# fit_gomp
# ──────────────────────────────────────────────────────────────────────────

def test_fit_gomp_recovers_params():
    """Synthesize a noisy Gompertz curve; fit recovers K, r, t0 within bounds."""
    rng = np.random.default_rng(0)
    K_true, r_true, t0_true = 7.0, 0.3, 8.0
    t = np.linspace(1.0, 20.0, 500)
    log_p = K_true * np.exp(-np.exp(-r_true * (t - t0_true))) + rng.normal(0, 0.05, len(t))
    fi = cf.FitInput(t=t, price=10 ** log_p, weighting="none")
    r = cf.fit_gomp(fi)
    assert r is not None
    assert r.name == "Gomp"
    # K should be within a reasonable neighbourhood
    assert abs(r.params["K"] - K_true) < 0.5
    assert r.r2 > 0.95


def test_fit_gomp_returns_none_when_insufficient_samples():
    fi = cf.FitInput(
        t=np.linspace(1.0, 3.0, 5), price=np.array([100.0]*5),
        weighting="none",
    )
    assert cf.fit_gomp(fi) is None


def test_fit_gomp_drops_t_le_zero():
    rng = np.random.default_rng(0)
    n = 200
    t = np.linspace(-2.0, 15.0, n)  # includes negatives and zero
    log_p = 7.0 * np.exp(-np.exp(-0.3 * (np.maximum(t, 0.1) - 8.0))) + rng.normal(0, 0.05, n)
    fi = cf.FitInput(t=t, price=10 ** log_p, weighting="none")
    r = cf.fit_gomp(fi)
    assert r is not None
    # Only t > 0 samples kept
    assert r.n_samples == int(np.sum(t > 0))


# ──────────────────────────────────────────────────────────────────────────
# fit_hybppl
# ──────────────────────────────────────────────────────────────────────────

def _hyb_log10(t, A, B, C1, W_log, PHI1, D, C2, W_cal, PHI2):
    ts = np.maximum(t, 0.1)
    return (A + B * np.log10(ts)
            + C1 * ts ** (-D) * np.cos(W_log * np.log(ts) + PHI1)
            + C2 * np.cos(W_cal * ts + PHI2))


_HYB_TRUE = (-1.15, 5.06, 0.69, 7.43, 1.44, 0.71, 0.23, 1.73, -1.93)


def _hyb_synth(t_years, noise=0.03, seed=0):
    rng = np.random.default_rng(seed)
    return 10 ** (_hyb_log10(t_years, *_HYB_TRUE)
                  + rng.normal(0, noise, len(t_years)))


def test_fit_hybppl_recovers_calendar_oscillator():
    t = np.arange(0.0, 16.0, 1 / 365.25)
    fi = cf.FitInput(t=t, price=_hyb_synth(t), weighting="none")
    r = cf.fit_hybppl(fi)
    assert r is not None
    assert r.name == "HybPPL"
    assert r.r2 > 0.95
    # Halving-cycle oscillator recovered (period ≈ 3.6 yr)
    assert abs(r.params["W_cal"] - _HYB_TRUE[7]) < 0.15
    assert abs(r.params["B"] - _HYB_TRUE[1]) < 0.5
    # Legend's b= reads params["slope"]
    assert r.params["slope"] == r.params["B"]


def test_fit_hybppl_drops_first_year_equivalent():
    t = np.arange(-1.0, 12.0, 1 / 365.25)
    fi = cf.FitInput(t=t, price=_hyb_synth(np.maximum(t, 0.1)),
                     weighting="none")
    r = cf.fit_hybppl(fi)
    assert r is not None
    assert r.n_samples == int(np.sum(t >= 1.0))


def test_fit_hybppl_returns_none_when_insufficient_samples():
    fi = cf.FitInput(t=np.linspace(1.0, 3.0, 20),
                     price=np.full(20, 100.0), weighting="none")
    assert cf.fit_hybppl(fi) is None


def test_fit_hybppl_block_units_equivalent_to_years():
    """Same data on a block axis (units_per_year blocks per year) gives the
    same curve: fitting happens in year-equivalent units."""
    t = np.arange(0.0, 16.0, 1 / 365.25)
    price = _hyb_synth(t)
    upy = cf.BLOCKS_PER_YEAR
    r_cal = cf.fit_hybppl(cf.FitInput(t=t, price=price, weighting="none"))
    r_blk = cf.fit_hybppl(cf.FitInput(t=t * upy, price=price,
                                      weighting="none", units_per_year=upy))
    assert r_cal is not None and r_blk is not None
    assert abs(r_cal.r2 - r_blk.r2) < 1e-3
    # Stored period is in year-equivalents either way
    assert abs(r_cal.params["W_cal"] - r_blk.params["W_cal"]) < 0.05
    tt = np.array([2.0, 8.0, 15.0, 25.0])
    y_cal = cf.hybppl_eval(r_cal.params, tt)
    y_blk = cf.hybppl_eval(r_blk.params, tt * upy)
    assert np.max(np.abs(y_cal - y_blk)) < 0.05


def test_fit_hybppl_eval_matches_y_plot():
    t = np.arange(0.0, 14.0, 1 / 365.25)
    r = cf.fit_hybppl(cf.FitInput(t=t, price=_hyb_synth(t), weighting="none"))
    assert np.allclose(cf.hybppl_eval(r.params, r.t_plot), r.y_plot)


def test_fit_hybppl_weighted_runs():
    t = np.arange(0.0, 14.0, 1 / 365.25)
    r = cf.fit_hybppl(cf.FitInput(t=t, price=_hyb_synth(t),
                                  weighting="inv_t"))
    assert r is not None and np.isfinite(r.r2)


def test_fit_hybppl_0_1u_has_no_log_oscillator():
    """PL + one undamped calendar oscillator (production cfg_0_1u form)."""
    t = np.arange(0.0, 16.0, 1 / 365.25)
    ty = np.maximum(t, 0.1)
    rng = np.random.default_rng(1)
    log_p = (-1.2 + 5.1 * np.log10(ty) + 0.25 * np.cos(1.75 * ty - 2.0)
             + rng.normal(0, 0.03, len(t)))
    r = cf.fit_hybppl(cf.FitInput(t=t, price=10 ** log_p, weighting="none"),
                      log_osc=False)
    assert r is not None
    assert r.name == "HybPPL 0\u00b71u"
    assert r.params["C1"] == 0.0
    assert abs(r.params["W_cal"] - 1.75) < 0.05
    assert abs(r.params["C2"] - 0.25) < 0.03
    assert r.r2 > 0.95
    assert np.allclose(cf.hybppl_eval(r.params, r.t_plot), r.y_plot)


def test_build_fit_input_block_mode_sets_units_per_year(monkeypatch):
    monkeypatch.setattr(cf, "_BLOCKS", np.arange(len(cf._PRICES)) * 144)
    fi = cf.build_fit_input(scale="block", t0=0, weighting="none")
    assert fi.units_per_year == cf.BLOCKS_PER_YEAR
    assert cf.build_fit_input(scale="calendar", t0="2009-07-25",
                              weighting="none").units_per_year == 1.0


# ──────────────────────────────────────────────────────────────────────────
# fit_qr
# ──────────────────────────────────────────────────────────────────────────

def test_fit_qr_recovers_median_slope():
    t, p = _synth_pl(slope=5.5, n=500)
    fi = cf.FitInput(t=t, price=p, weighting="none")
    r = cf.fit_qr(fi)
    assert r is not None
    assert 0.50 in r.y_plot
    assert abs(r.params["slopes"][0.50] - 5.5) < 0.15


def test_fit_qr_reduced_quantiles_when_n_between_10_and_30():
    rng = np.random.default_rng(0)
    n = 20
    t = np.linspace(1.0, 15.0, n)
    p = 10 ** (3.0 * np.log10(t) + rng.normal(0, 0.05, n))
    fi = cf.FitInput(t=t, price=p, weighting="none")
    r = cf.fit_qr(fi)
    assert r is not None
    assert set(r.y_plot.keys()) == {0.25, 0.50, 0.75}


def test_fit_qr_returns_none_when_n_below_10():
    t = np.linspace(1.0, 5.0, 5)
    p = 10 ** (3.0 * np.log10(t))
    fi = cf.FitInput(t=t, price=p, weighting="none")
    assert cf.fit_qr(fi) is None


# ──────────────────────────────────────────────────────────────────────────
# fit_bm_floor
# ──────────────────────────────────────────────────────────────────────────

def test_fit_bm_floor_returns_valid_result():
    t = np.linspace(0.5, 15.0, 500)
    rng = np.random.default_rng(0)
    log_p = 5.5 * np.log10(t) + 0.5 + rng.uniform(-0.1, 0.6, 500)
    p = 10 ** log_p
    fi = cf.FitInput(t=t, price=p, weighting="none")
    r = cf.fit_bm_floor(fi)
    assert r is not None
    assert "slope" in r.params
    assert "intercept" in r.params
    assert r.n_samples > 100


def test_fit_bm_floor_skips_when_n_lt_50():
    t = np.linspace(1.0, 10.0, 30)
    p = 10 ** (3.0 * np.log10(t))
    fi = cf.FitInput(t=t, price=p, weighting="none")
    assert cf.fit_bm_floor(fi) is None


def test_fit_bm_floor_weighting_changes_params():
    """Regression for the feature-local rewrite: weighting must actually
    propagate through the OLS residual step, percentile filter, and QR
    fit. Previously fit_bm_floor delegated to tools/model_toolkit/support
    which ignored sample weights entirely."""
    t = np.linspace(0.5, 15.0, 500)
    rng = np.random.default_rng(0)
    log_p = 5.5 * np.log10(t) + 0.5 + rng.uniform(-0.1, 0.6, 500)
    p = 10 ** log_p

    r_none = cf.fit_bm_floor(cf.FitInput(t=t, price=p, weighting="none"))
    r_inv_t = cf.fit_bm_floor(cf.FitInput(t=t, price=p, weighting="inv_t"))
    r_inv_sqrt_t = cf.fit_bm_floor(
        cf.FitInput(t=t, price=p, weighting="inv_sqrt_t"))
    r_log_density = cf.fit_bm_floor(
        cf.FitInput(t=t, price=p, weighting="log_density"))

    # All four return finite params (no crashes, no NaN slope)
    for r in (r_none, r_inv_t, r_inv_sqrt_t, r_log_density):
        assert r is not None
        assert math.isfinite(r.params["slope"])
        assert math.isfinite(r.params["intercept"])

    # Weighted fits must differ from unweighted (not character-for-character
    # identical — that would mean the weighting path is broken).
    assert r_none.params["slope"] != r_inv_t.params["slope"], (
        "1/t weighting produced identical BM-floor slope to unweighted — "
        "weighting path is broken")
    assert r_none.params["slope"] != r_log_density.params["slope"], (
        "log_density weighting produced identical BM-floor slope to "
        "unweighted — weighting path is broken")


# ──────────────────────────────────────────────────────────────────────────
# build_fit_input / cached arrays
# ──────────────────────────────────────────────────────────────────────────

def test_build_fit_input_calendar_later_t0_produces_negative_t():
    """Calendar mode with t0=2015-01-01 should have early rows with negative t."""
    fi = cf.build_fit_input(
        scale="calendar", t0="2015-01-01", weighting="none")
    assert fi.t[0] < 0  # 2010-07-17 vs 2015-01-01 → negative
    assert fi.t[-1] > 10  # latest row well past 2015
    assert fi.weighting == "none"


def test_build_fit_input_block_mode_uses_raw_offset(monkeypatch):
    fake_blocks = np.arange(0, 5000, dtype=np.int64) * 2
    fake_prices = np.linspace(1.0, 1000.0, len(fake_blocks))
    fake_dates = pd.DatetimeIndex(
        pd.date_range("2010-07-17", periods=len(fake_blocks)))
    monkeypatch.setattr(cf, "_BLOCKS", fake_blocks)
    monkeypatch.setattr(cf, "_PRICES", fake_prices)
    monkeypatch.setattr(cf, "_DATES", fake_dates)
    fi = cf.build_fit_input(scale="block", t0=1000, weighting="inv_t")
    assert fi.t[0] == -1000  # first block (0) minus t0=1000
    assert fi.weighting == "inv_t"


# ──────────────────────────────────────────────────────────────────────────
# Preset drift guards
# ──────────────────────────────────────────────────────────────────────────

def test_cal_presets_all_before_2016():
    for key, d, _ in CAL_PRESETS:
        assert d < date(2016, 1, 1), f"preset {key} is on/after 2016"


def test_preset_counts_frozen():
    assert len(CAL_PRESETS) == 7
    assert len(BLK_PRESETS) == 6


def test_presets_are_tuples_not_lists():
    assert isinstance(CAL_PRESETS, tuple)
    assert isinstance(BLK_PRESETS, tuple)
    for entry in CAL_PRESETS:
        assert isinstance(entry, tuple)
    for entry in BLK_PRESETS:
        assert isinstance(entry, tuple)


def test_preset_lookup_dicts_populated():
    assert CAL_PRESET_BY_KEY["optimal"][0] == date(2009, 7, 25)
    assert BLK_PRESET_BY_KEY["block_0"][0] == 0


# ──────────────────────────────────────────────────────────────────────────
# Duplicate-t regression (block-mode forward-fill semantics)
# ──────────────────────────────────────────────────────────────────────────

def test_duplicate_t_values_fit_ok():
    """Block mode produces duplicate-t rows for days with no new blocks;
    all fits must handle them cleanly — AND must not silently dedup them.
    Asserting n_samples == len(t) catches a hypothetical future refactor
    that `pd.DataFrame.drop_duplicates('t')` or similar."""
    t = np.array([1.0] * 20 + list(np.linspace(2.0, 20.0, 60)))
    rng = np.random.default_rng(0)
    p = 10 ** (5.0 * np.log10(t) + rng.normal(0, 0.05, len(t)))
    fi = cf.FitInput(t=t, price=p, weighting="none")
    n_expected = len(t)  # all t > 0 so no mask drops

    r_pl = cf.fit_pl(fi)
    assert r_pl is not None and math.isfinite(r_pl.r2)
    assert r_pl.n_samples == n_expected, "fit_pl silently deduped"

    r_exp = cf.fit_exp(fi)
    assert r_exp is not None and math.isfinite(r_exp.r2)
    assert r_exp.n_samples == n_expected, "fit_exp silently deduped"

    r_qr = cf.fit_qr(fi)
    assert r_qr is not None
    assert r_qr.n_samples == n_expected, "fit_qr silently deduped"

    r_bm = cf.fit_bm_floor(fi)
    assert r_bm is not None
    assert r_bm.n_samples == n_expected, "fit_bm_floor silently deduped"


def test_hybppl_extends_forward_and_reaches_figure():
    """_eval_fit_on_range extrapolates HybPPL with its own params (no backward
    extension past the fit window) and _build_figure draws one trace."""
    from app import app  # noqa: F401  (registers _app_ctx.app first)
    from callbacks import custom_time as ct
    t = np.arange(0.0, 14.0, 1 / 365.25)
    r = cf.fit_hybppl(cf.FitInput(t=t, price=_hyb_synth(t), weighting="none"))
    t_ext, y_ext = ct._eval_fit_on_range(r, 0.01, 40.0)
    assert t_ext[0] == pytest.approx(r.t_plot[0])
    assert t_ext[-1] == pytest.approx(40.0)
    assert np.allclose(y_ext, cf.hybppl_eval(r.params, t_ext))
    fig = ct._build_figure({"hybppl": r}, "calendar", "2009-07-25",
                           xscale="log", yscale="log", xrange=None,
                           yrange=None, auto_y=True, show_legend=True)
    names = [tr.name for tr in fig.data if tr.name and tr.name.startswith("HybPPL")]
    assert len(names) == 1 and "b=" in names[0] and "R\u00b2=" in names[0]
    # 0·1u shares HybPPL's hue; a dash pattern tells them apart
    r01 = cf.fit_hybppl(cf.FitInput(t=t, price=_hyb_synth(t), weighting="none"),
                        log_osc=False)
    fig = ct._build_figure({"hybppl": r, "hybppl_0_1u": r01}, "calendar",
                           "2009-07-25", show_legend=True)
    tr = {t_.name.split(" (")[0]: t_ for t_ in fig.data
          if t_.name and t_.name.startswith("HybPPL")}
    assert set(tr) == {"HybPPL", "HybPPL 0\u00b71u"}
    assert tr["HybPPL"].line.color == tr["HybPPL 0\u00b71u"].line.color
    assert tr["HybPPL 0\u00b71u"].line.dash == "dash"
    assert tr["HybPPL"].line.dash in (None, "solid")


# ──────────────────────────────────────────────────────────────────────────
# Block axis: calendar-year tick markers
# ──────────────────────────────────────────────────────────────────────────

def test_year_block_heights_exact_in_data_and_144_per_day_after():
    d, b = cf._DATES, cf._BLOCKS
    yr = 2020
    i = int(np.flatnonzero(d == pd.Timestamp(f"{yr}-01-01"))[0])
    out = dict(cf.year_block_heights([yr, d[-1].year + 2]))
    assert out[yr] == pytest.approx(float(b[i]))
    future = pd.Timestamp(f"{d[-1].year + 2}-01-01")
    assert out[d[-1].year + 2] == pytest.approx(
        float(b[-1]) + 144 * (future - d[-1]).days)


def test_year_block_heights_skips_years_before_block_map():
    first = cf._DATES[0]
    yrs = [first.year - 1, first.year + 1]
    assert [y for y, _ in cf.year_block_heights(yrs)] == [first.year + 1]


def test_block_axis_shows_year_markers_and_block_time_title():
    from app import app  # noqa: F401
    from callbacks import custom_time as ct
    fi = cf.build_fit_input("block", 0, "none")
    r = cf.fit_pl(fi)
    fig = ct._build_figure({"pl": r}, "block", "100000", show_legend=True)
    xa = fig.layout.xaxis
    assert xa.title.text.startswith("Block time")
    labels = list(xa.ticktext)
    assert all(lbl.isdigit() and len(lbl) == 4 for lbl in labels)
    assert "2020" in labels  # every tick step (1/2/5/10) divides 2020
    # tick positions are block offsets from t0 = 100000, increasing
    vals = list(xa.tickvals)
    assert vals == sorted(vals)
    heights = dict(cf.year_block_heights([int(lbl) for lbl in labels]))
    assert vals[0] == pytest.approx(heights[int(labels[0])] - 100000)
    # no ticks past the fit lines' right end
    assert vals[-1] <= max(fig.data[-1].x)


# ──────────────────────────────────────────────────────────────────────────
# Inherited Tab-1 display settings
# ──────────────────────────────────────────────────────────────────────────

def _ct():
    from app import app  # noqa: F401
    from callbacks import custom_time as ct
    return ct


def _pl_result(scale, t0):
    return {"pl": cf.fit_pl(cf.build_fit_input(scale, t0, "none"))}


def test_display_show_data_and_point_style():
    ct = _ct()
    r = _pl_result("calendar", "2009-07-25")
    fig = ct._build_figure(r, "calendar", "2009-07-25", show_data=False)
    assert not any(tr.name and tr.name.startswith("Price") for tr in fig.data)
    fig = ct._build_figure(r, "calendar", "2009-07-25", pt_size=7, pt_alpha=0.8)
    sc = [tr for tr in fig.data if tr.name.startswith("Price")][0]
    assert sc.marker.size == 7 and sc.marker.opacity == 0.8


def test_display_today_line_calendar_and_block():
    ct = _ct()
    today = pd.Timestamp.today().normalize()
    fig = ct._build_figure(_pl_result("calendar", "2009-07-25"), "calendar",
                           "2009-07-25", show_today=True)
    xs = {round(s.x0, 3) for s in fig.layout.shapes}
    assert round((today - pd.Timestamp("2009-07-25")).days / 365.25, 3) in xs
    fig = ct._build_figure(_pl_result("block", 0), "block", "0",
                           show_today=True)
    xs = [s.x0 for s in fig.layout.shapes]
    assert any(abs(x - cf.date_to_block_height(today)) < 1 for x in xs)


def test_display_halvings_block_axis_exact_heights():
    ct = _ct()
    fig = ct._build_figure(_pl_result("block", 0), "block", "100000",
                           show_halvings=True, xrange=[2011, 2040])
    lines = [s for s in fig.layout.shapes if s.line.dash in ("solid", "dash")]
    xs = sorted(s.x0 for s in lines)
    assert xs[:4] == [210000 * k - 100000 for k in (1, 2, 3, 4)]
    last_blk = float(cf._BLOCKS[-1])
    for s in lines:
        assert (s.line.dash == "dash") == (s.x0 + 100000 > last_blk)
    labels = [a.text for a in fig.layout.annotations]
    assert labels[:4] == ["2012", "2016", "2020", "2024"]


def test_display_halvings_calendar_axis():
    ct = _ct()
    fig = ct._build_figure(_pl_result("calendar", "2011-01-01"), "calendar",
                           "2011-01-01", show_halvings=True,
                           xrange=[2011, 2030])
    xs = sorted(round(s.x0, 4) for s in fig.layout.shapes)
    t0 = pd.Timestamp("2011-01-01")
    assert round((pd.Timestamp("2016-07-09") - t0).days / 365.25, 4) in xs
    # log-x annotation x is log10(t)
    a = [a for a in fig.layout.annotations if a.text == "2016"][0]
    assert a.x == pytest.approx(np.log10((pd.Timestamp("2016-07-09") - t0).days / 365.25))


def test_display_block_axis_honours_year_range_and_xscale():
    ct = _ct()
    r = _pl_result("block", 0)
    fig = ct._build_figure(r, "block", "0", xscale="linear", xrange=[2015, 2035])
    lo = cf.date_to_block_height("2015-01-01")
    hi = cf.date_to_block_height("2035-01-01")
    assert list(fig.layout.xaxis.range) == pytest.approx([lo, hi])
    assert fig.layout.xaxis.type == "linear"
    pl = [tr for tr in fig.data if tr.name.startswith("PL")][0]
    assert max(pl.x) >= hi * 0.999
    fig = ct._build_figure(r, "block", "0", xscale="log", xrange=[2015, 2035])
    assert fig.layout.xaxis.type == "log"
    assert list(fig.layout.xaxis.range) == pytest.approx(
        [np.log10(lo), np.log10(hi)])


def test_display_minor_grid_and_zoom_lock():
    ct = _ct()
    r = _pl_result("calendar", "2009-07-25")
    fig = ct._build_figure(r, "calendar", "2009-07-25", minor_grid=True)
    assert fig.layout.yaxis.minor.showgrid is True
    off = ct._build_figure(r, "calendar", "2009-07-25", chart_zoom=False)
    on = ct._build_figure(r, "calendar", "2009-07-25", chart_zoom=True)
    assert off.layout.dragmode != on.layout.dragmode


# ──────────────────────────────────────────────────────────────────────────
# Standard-chart look: palette, typography, watermark, hover dates
# ──────────────────────────────────────────────────────────────────────────

def test_style_follows_palette_and_standard_layout():
    ct = _ct()
    import theme
    from colors import SCATTER_POINT
    from figures.common import _get_model_color
    r = _pl_result("calendar", "2009-07-25")
    r["hybppl"] = cf.fit_hybppl(cf.build_fit_input("calendar", "2009-07-25", "none"))
    fig = ct._build_figure(r, "calendar", "2009-07-25", palette="cb-brian")
    by = {t.name.split(" (")[0]: t for t in fig.data}
    assert by["PL"].line.color == _get_model_color("pl", {"palette": "cb-brian"})
    assert by["HybPPL"].line.color == _get_model_color("hybppl", {"palette": "cb-brian"})
    assert by["PL"].line.color != _get_model_color("pl", {"palette": "default"})
    assert by["Price"].marker.color == SCATTER_POINT
    assert fig.layout.paper_bgcolor == theme.PLOT_BG_COLOR
    assert fig.layout.yaxis.tickprefix == "$"
    assert len(fig.layout.images) == 1                     # watermark logo
    assert any(a.text == "quantoshi.xyz" for a in fig.layout.annotations)


def test_style_legend_position_moves_watermark():
    ct = _ct()
    r = _pl_result("calendar", "2009-07-25")
    fig = ct._build_figure(r, "calendar", "2009-07-25", legend_pos="bottom-right")
    assert fig.layout.legend.xanchor == "right"
    assert fig.layout.images[0].xanchor == "left"


def test_block_axis_fit_hover_shows_dates():
    ct = _ct()
    t0 = 100000
    r = _pl_result("block", 0)
    fig = ct._build_figure(r, "block", str(t0), xrange=[2012, 2035])
    pl = [t for t in fig.data if t.name.startswith("PL")][0]
    assert "%{customdata[0]}" in pl.hovertemplate
    last = float(cf._BLOCKS[-1])
    for x, (d,) in zip(pl.x, pl.customdata):
        h = x + t0
        if h <= last:
            assert d == cf.block_height_to_date(h).strftime("%Y-%m-%d")
        else:
            assert d.startswith("~")
    assert any(d.startswith("~") for (d,) in pl.customdata)


def test_inactive_cta_only_bumps_redraw_on_deactivate():
    ct = _ct()
    from dash import no_update
    assert ct._inactive_outputs("cta-active", 4) == (
        no_update, "Standard view restored.", 5)
    for trig in ("bub-ptsize", "palette-store", "bub-toggles", "bub-xrange"):
        assert ct._inactive_outputs(trig, 4) == (no_update,) * 3


# ──────────────────────────────────────────────────────────────────────────
# Auto Y: fit the visible x window, not every point Plotly holds
# ──────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("scale,t0", [("calendar", "2009-07-25"), ("block", 0)])
def test_auto_y_fits_visible_window(scale, t0):
    ct = _ct()
    r = _pl_result(scale, t0)
    fig = ct._build_figure(r, scale, str(t0), xrange=[2020, 2027], auto_y=True)
    lo, hi = fig.layout.yaxis.range
    # 2020-2027: BTC ≥ ~$4k, PL ≤ ~$1M; 2010 data ($0.05) must not count
    assert 3.3 < lo < 4.0 and 5.0 < hi < 6.3, (lo, hi)
    # every in-window point fits inside
    for tr in fig.data:
        x, y = np.asarray(tr.x, float), np.asarray(tr.y, float)
        x_lo = ct._x_for_year(scale, str(t0), 2020)
        x_hi = ct._x_for_year(scale, str(t0), 2027)
        m = (x >= x_lo) & (x <= x_hi)
        assert np.all(np.log10(y[m]) >= lo) and np.all(np.log10(y[m]) <= hi)


def test_auto_y_linear_scale_and_manual_override():
    ct = _ct()
    r = _pl_result("calendar", "2009-07-25")
    fig = ct._build_figure(r, "calendar", "2009-07-25", yscale="linear",
                           xrange=[2020, 2027], auto_y=True)
    lo, hi = fig.layout.yaxis.range
    assert 0 <= lo < 10_000 and 100_000 < hi < 2_000_000, (lo, hi)
    fig = ct._build_figure(r, "calendar", "2009-07-25", xrange=[2020, 2027],
                           auto_y=False, yrange=[1, 7])
    assert list(fig.layout.yaxis.range) == [1, 7]
