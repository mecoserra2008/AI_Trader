"""H-REP-D3SE-BN / H-REP-D3SE-BN-CAL: the live D3 jump gate's frozen BTC state (M4b self-excitation + M5 release terms)
applied to Binance 1m klines of the D3 pool's alts.

Live comparator: src/ai_trader/live/gates.py (gates-v1): M4B_THETA :76, M5_RELEASE :78, THRESHOLD :83, LM_THR_5M :84,
POOL :85, PROXY :88, HISTORY_DAYS :89, five_minute :213, self_series :230, ratio_now :253, FlowCache.minutes :371-375
(the live window holds the UTC days from today - 90 to now), replay :653.

Per coin and 5m bin b (bin open), on UTC day D:
  window   the minutes of days [D - 90, D] (the live FlowCache window), 5m grid by gates.five_minute (a minute is valid
           when its Binance row survives the filler rule and n_trades > 0; the window's first 1m return is undefined, as
           live).
  state    self_series_x (an exact mirror of gates.self_series that also returns the LM z; checked equal in D-REPL2-0) on
           the window; ratio = release multiplier + self_abs / mu; the liquidation term is 0 (no Binance liquidation
           stream; for a pool symbol with no cluster minute this is exactly the live state). elevated = ratio >= THRESHOLD.
  outcome  y_b = Lee-Mykland 5m jump of bin b (|r / f| / sigma_bv > 4.3046), the gate's own definition.
  ok       finite z (five valid minutes and a spot vol), mu finite > 0, ratio finite, bin-open minute valid (GATEAUD's rule).
Everything at bin b uses bars before b only (point in time); releases come from the pre-published schedule.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.live import gates as G

from . import common as C

WINDOW_DAYS = G.HISTORY_DAYS


def self_series_x(bin_ts: np.ndarray, r5: np.ndarray, name: str = "flow5m") -> dict:
    """gates.self_series line for line, plus z (lm_detect's standardised return)."""
    from ai_trader.research.ws05_tails import Series, lm_detect

    s = lm_detect(Series(f"{name}_flow5m", bin_ts, r5, 288))
    y = (s.jump & np.isfinite(s.z)).astype(float)
    lsig = np.log(s.sig)
    vh = np.where(bin_ts % G.H_MS == 0, lsig, np.nan)
    vh = pl.Series(vh).fill_nan(None).forward_fill().to_numpy().astype(float)
    valid = np.isfinite(s.z) & np.isfinite(vh)
    cs = np.concatenate([[0.0], np.cumsum(np.where(valid, vh, 0.0))])[:-1]
    cn = np.concatenate([[0], np.cumsum(valid)])[:-1]
    vbar = np.where(cn > 0, cs / np.maximum(cn, 1), vh)
    mu = np.exp(G.A0 + G.B_F * np.log(s.f) + G.B_V * (vh - vbar))
    e1, e2 = G._lf(y, G.KAPPA1), G._lf(y, G.KAPPA2)
    return {"ts": bin_ts, "y": y, "mu": mu, "e1": e1, "e2": e2, "self_abs": G.ALPHA1 * e1 + G.ALPHA2 * e2, "f": s.f, "vh": vh,
            "vbar": vbar, "z": s.z}


def grid5(m1: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """minute table (minute, close, valid) -> (bin_ts, r5, bin-open minute valid, minutes present)."""
    mn = m1["minute"].to_numpy().astype(np.int64)
    cl = m1["close"].to_numpy().astype(float)
    vd = m1["valid"].to_numpy().astype(bool)
    bt, r5 = G.five_minute(mn, cl, np.where(vd, 20, 0), int(mn[-1]))
    vm = np.isin(bt // C.MIN, mn[vd])
    return bt.astype(np.int64), r5, vm, mn


def release_mult(bt: np.ndarray, releases: np.ndarray) -> np.ndarray:
    r0, r1 = G.release_marks(bt, releases)
    return np.exp(G.M5_RELEASE[0] * r0 + G.M5_RELEASE[1] * r1)


def build(m1: pl.DataFrame, releases: np.ndarray, lo_ms: int, hi_ms: int, sym: str = "X", *, window_days: int | None = WINDOW_DAYS,
          min_rows: int = 288 * 5) -> pl.DataFrame:
    """Per 5m bin opening in [lo_ms, hi_ms): bin_ms, day, y, mu, ratio, rel, self_rel, lam, z_ok, ok, elevated.
    window_days None = one expanding series (used only to compare with gates.replay on the gate cache)."""
    empty = pl.DataFrame(schema={"bin_ms": pl.Int64, "day": pl.Int64, "y": pl.Float64, "mu": pl.Float64, "ratio": pl.Float64,
                                 "rel": pl.Float64, "self_rel": pl.Float64, "lam": pl.Float64, "ok": pl.Boolean, "elevated": pl.Boolean})
    if m1.height < min_rows:
        return empty
    bt, r5, vm, mn = grid5(m1)
    rel = release_mult(bt, releases)
    parts = []
    if window_days is None:
        chunks = [(0, len(bt), int(lo_ms), int(hi_ms))]
    else:
        chunks = []
        d0 = max(int(lo_ms), int(bt[0]) // C.DAY * C.DAY)
        for D in range(d0 // C.DAY * C.DAY, int(hi_ms), C.DAY):
            w0 = D - window_days * C.DAY
            i0 = int(np.searchsorted(bt, w0))
            i1 = int(np.searchsorted(bt, D + C.DAY))
            if i1 <= i0:
                continue
            # live: atx needs >= 5 days of rows in the window before the day (gates.jump_states)
            if int(np.searchsorted(mn, D // C.MIN)) - int(np.searchsorted(mn, w0 // C.MIN)) < min_rows:
                continue
            chunks.append((i0, i1, D, D + C.DAY))
    for i0, i1, a, b in chunks:
        r = r5[i0:i1].copy()
        if window_days is not None and i0 > 0:
            r[0] = np.nan                      # the window's first 1m return is undefined in the live cache
        ss = self_series_x(bt[i0:i1], r, sym)
        tb = bt[i0:i1]
        j = (tb >= a) & (tb < b)
        if not j.any():
            continue
        mu = ss["mu"][j]
        with np.errstate(divide="ignore", invalid="ignore"):
            self_rel = np.where(mu > 0, ss["self_abs"][j] / np.where(mu > 0, mu, 1.0), np.nan)
        rl = rel[i0:i1][j]
        ratio = rl + self_rel
        z_ok = np.isfinite(ss["z"][j])
        ok = z_ok & np.isfinite(mu) & (mu > 0) & np.isfinite(ratio) & vm[i0:i1][j]
        parts.append(pl.DataFrame({"bin_ms": tb[j], "y": ss["y"][j], "mu": mu, "ratio": ratio, "rel": rl, "self_rel": self_rel, "ok": ok}))
    if not parts:
        return empty
    p = pl.concat(parts)
    return p.with_columns((pl.col("bin_ms") // C.DAY * C.DAY).alias("day"), (pl.col("mu") * pl.col("ratio")).alias("lam"),
                          (pl.col("ratio") >= G.THRESHOLD).alias("elevated")).select(empty.columns)


def day_agg(p: pl.DataFrame, sym: str) -> pl.DataFrame:
    """Day sums over ok bins by (elevated, release-driven): n, y, mu, lam. Release-driven = release multiplier > 1."""
    return (p.filter(pl.col("ok")).with_columns((pl.col("rel") > 1.0).alias("rel_on"))
            .group_by("day", "elevated", "rel_on").agg(pl.len().alias("n"), pl.col("y").sum(), pl.col("mu").sum(), pl.col("lam").sum())
            .with_columns(pl.lit(sym).alias("symbol")).sort("day", "elevated", "rel_on"))


def state_counts(p: pl.DataFrame, lo: int, hi: int) -> dict:
    """Gate STATE only (no outcome): valid bins, elevated bins, share, episodes, days, sum mu (elevated / all)."""
    q = p.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi) & pl.col("ok"))
    if q.height == 0:
        return {"valid_bins": 0}
    el = q.filter(pl.col("elevated"))
    e = q.sort("bin_ms")["elevated"].to_numpy().astype(int)
    ep = int(((e[1:] == 1) & (e[:-1] == 0)).sum() + (e[0] == 1))
    return {"valid_bins": int(q.height), "elevated_bins": int(el.height), "share_elevated": float(el.height / q.height), "episodes": ep,
            "days": int(q["day"].n_unique()), "release_elevated_bins": int(el.filter(pl.col("rel") > 1.0).height),
            "sum_mu_elevated": float(el["mu"].sum()), "sum_mu_all": float(q["mu"].sum()), "sum_lam_elevated": float(el["lam"].sum()),
            "mean_ratio_elevated": float(el["ratio"].mean()) if el.height else None}


def seg_stats(agg: pl.DataFrame, lo: int, hi: int, *, thr: float = G.THRESHOLD, n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """The registered statistics on day-aggregated rows (gateaud.d3.part_stats's estimator and bootstrap):
    R_el = sum y / sum mu over elevated ok bins, UTC-day cluster bootstrap; calibration = sum y / sum lam (CAL arm)."""
    q = agg.filter((pl.col("day") >= lo) & (pl.col("day") < hi))
    el, ne = q.filter(pl.col("elevated")), q.filter(~pl.col("elevated"))
    out: dict = {"window": [lo, hi], "valid_bins": int(q["n"].sum()), "elevated_bins": int(el["n"].sum()), "days": int(q["day"].n_unique()),
                 "symbols": int(q["symbol"].n_unique()) if q.height else 0}
    if el.height == 0 or el["mu"].sum() <= 0:
        out.update({"ratio_el": None, "lb95": None, "ub95": None, "p_le1": 1.0, "pass": False, "fail_up": False,
                    "cal": None, "cal_lb95": None, "cal_ub95": None, "p_cal_ge1": 1.0, "cal_pass": False, "cal_fail": False})
        return out
    r = float(el["y"].sum() / el["mu"].sum())
    draws = cluster_boot(el, "y", "mu", n_boot, seed)
    lb, ub = float(np.quantile(draws, 0.05)), float(np.quantile(draws, 0.95))
    p_le1 = float((1 + np.sum(draws <= 1.0)) / (len(draws) + 1))
    p_le_thr = float((1 + np.sum(draws <= thr)) / (len(draws) + 1))
    cal = float(el["y"].sum() / el["lam"].sum())
    cd = cluster_boot(el, "y", "lam", n_boot, seed)
    clb, cub = float(np.quantile(cd, 0.05)), float(np.quantile(cd, 0.95))
    p_cal = float((1 + np.sum(cd >= 1.0)) / (len(cd) + 1))
    p_cal_opp = float((1 + np.sum(cd <= 1.0)) / (len(cd) + 1))
    r_ne = float(ne["y"].sum() / ne["mu"].sum()) if ne.height and ne["mu"].sum() > 0 else None
    out.update({"ratio_el": r, "lb95": lb, "ub95": ub, "p_le1": p_le1, "p_le_threshold": p_le_thr, "p_opp_ge_threshold":
                float((1 + np.sum(draws >= thr)) / (len(draws) + 1)),
                "jumps_el": int(el["y"].sum()), "sum_mu_el": float(el["mu"].sum()), "sum_lam_el": float(el["lam"].sum()),
                "days_el": int(el["day"].n_unique()), "ratio_non_el": r_ne, "jumps_non_el": int(ne["y"].sum()),
                "sum_mu_non_el": float(ne["mu"].sum()), "relative_risk": (r / r_ne) if r_ne else None,
                "pass": bool(lb > 1.0 and r >= thr), "fail_up": bool(ub < thr),
                "cal": cal, "cal_lb95": clb, "cal_ub95": cub, "p_cal_ge1": p_cal, "p_cal_le1": p_cal_opp,
                "cal_pass": bool(cub < 1.0), "cal_fail": bool(clb > 1.0)})
    comp = []
    for name, cond in (("self_driven", ~pl.col("rel_on")), ("release_driven", pl.col("rel_on"))):
        g = el.filter(cond)
        if g.height and g["mu"].sum() > 0:
            comp.append({"group": name, "bins": int(g["n"].sum()), "ratio": float(g["y"].sum() / g["mu"].sum()), "jumps": int(g["y"].sum()),
                         "cal": float(g["y"].sum() / g["lam"].sum())})
    out["by_component"] = comp
    per = []
    for (s,), g in el.group_by("symbol"):
        if g["mu"].sum() > 0:
            per.append({"symbol": s, "bins": int(g["n"].sum()), "jumps": int(g["y"].sum()), "ratio": float(g["y"].sum() / g["mu"].sum()),
                        "cal": float(g["y"].sum() / g["lam"].sum())})
    out["per_symbol"] = sorted(per, key=lambda x: x["symbol"])
    return out


def cluster_boot(el: pl.DataFrame, num: str, den: str, n_boot: int, seed: int) -> np.ndarray:
    """Day-cluster bootstrap draws over the days that hold elevated bins (as part_stats: groups = elevated bins' days)."""
    d = el.group_by("day").agg(pl.col(num).sum().alias("a"), pl.col(den).sum().alias("b")).sort("day")
    draws = C.cluster_boot_ratio(d["a"].to_numpy(), d["b"].to_numpy(), d["day"].to_numpy(), n_boot=n_boot, seed=seed)
    return draws[np.isfinite(draws)]


def releases_ms() -> np.ndarray:
    from ai_trader.research.gateaud.d3 import releases_ms as r

    return r()
