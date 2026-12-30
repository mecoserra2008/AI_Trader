"""REP-SUNGAP-FUT data and statistic (frozen at the premise commit).

Per market (trendsr.data code; YM injected as futpanel does): the yfinance daily frame through trendsr.data.load_px (duplicates,
weekend rows and non-positive closes removed) with trendsr.data.roll_frame(code, 'cal')'s accepted roll flags and its bad-open
rule (open missing, <= 0, equal to the close or outside [low, high]). Rows are classified by the calendar step to the previous
row:

  weekend  previous row a Friday, this row the Monday after it (3 days): g = ln(open_Mon / close_Fri)  (the Friday close is
           the day's settlement on yfinance before 2025-07; D-FUTOPEN-QA);
  weekday  previous row the previous calendar day, this row Tuesday .. Friday: the weekday gap gw = ln(open / close_prev) (the
           control: post-settlement trading plus the 17:00-18:00 ET break) and the weekday daily return r = ln(close /
           close_prev) (23 Globex hours: the house hour is mean(r^2) / 23);
  holiday  any other step (long weekends, mid-week closures): reported arm only.

Excluded rows: an accepted roll on the row, a D-FUT-ROLL missed-window candidate session on the row, a bad open (gaps only),
and market-years flagged by the open-type screen (weekday-gap share of weekday r^2 > PIT_SHARE: a pit open or a stale open,
D-FUTOPEN-QA). A weekend's week = the ISO week of its Monday; weekday rows carry their own ISO week (Tue-Fri share the
Monday's), so a week cluster holds a weekend gap and the weekday returns and gaps that follow it.

Statistic (per era): W_m = mean(g^2) / (mean(r^2) / 23), W_wd_m = mean(gw^2) / (mean(r^2) / 23), net_m = W_m - W_wd_m; the
pooled W = mean over eligible primary markets of W_m (equal weights). Week-cluster bootstrap: the era's ISO weeks resampled
with replacement (the same draws for every market), every statistic recomputed from week totals; lb95 / ub95 = 5th / 95th
percentiles; p = centred percentile p of H0 W <= 4 (tfrisk.stats.p_upper); analytic companion: delta method on week totals.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research.wkcarry import common as C

ROLL_JSON = C.ROOT / "data" / "research" / "ideation13" / "D-FUT-ROLL.json"


def universe_spec(code: str):
    from ai_trader.research.trendsr import data as D

    return C.YM_SPEC if code == "YM" else D.UNIVERSE[code]


def _with_ym(code: str):
    """Context: YM injected into an in-memory copy of trendsr.data.UNIVERSE (as futpanel / ideation13 do)."""
    import contextlib

    from ai_trader.research.trendsr import data as D

    @contextlib.contextmanager
    def cm():
        if code != "YM":
            yield
            return
        old = D.UNIVERSE
        D.UNIVERSE = dict(old) | {"YM": C.YM_SPEC}
        try:
            yield
        finally:
            D.UNIVERSE = old

    return cm()


def missed_candidates() -> dict[str, set]:
    d = json.loads(ROLL_JSON.read_text(encoding="utf-8"))
    return {k: {m["cand"] for m in v.get("missed_list", [])} for k, v in d["markets"].items()}


def market_frame(code: str, cands: dict[str, set] | None = None) -> pd.DataFrame | None:
    """Per row: date, open, high, low, close, step (calendar days to the previous row), kind, g / gw / r, flags."""
    from ai_trader.research.trendsr import data as D

    tk = universe_spec(code)[0]
    if tk is None or tk.upper() in C.EXCLUDED:
        return None
    raw = D.load_px(tk)
    if raw is None:
        return None
    with _with_ym(code):
        rf = D.roll_frame(code, "cal")
    if rf is None:
        return None
    cands = missed_candidates() if cands is None else cands
    d = raw[["open", "high", "low", "close"]].astype(float).copy()
    d = d.join(rf[["roll"]], how="left")
    d["roll"] = d["roll"].fillna(False).astype(bool)
    d["cand"] = [x.strftime("%Y-%m-%d") in cands.get(code, set()) for x in d.index]
    o, c, hi, lo = d.open, d.close, d.high, d.low
    d["bad_open"] = ~np.isfinite(o) | (o <= 0) | (o == c) | (o > hi * 1.0001) | (o < lo * 0.9999)
    prev_date = pd.Series(d.index, index=d.index).shift(1)
    d["step"] = (pd.Series(d.index, index=d.index) - prev_date).dt.days
    wd = d.index.day_of_week
    pwd = prev_date.dt.day_of_week
    d["kind"] = np.where((d.step == 3) & (wd == 0) & (pwd == 4), "weekend",
                         np.where((d.step == 1) & (wd >= 1) & (wd <= 4), "weekday", np.where(d.step.notna(), "holiday", "first")))
    pc = c.shift(1)
    d["gap"] = np.log(o / pc)
    d["r"] = np.log(c / pc)
    d["excl"] = d.roll | d.cand
    iso = d.index.isocalendar()
    d["week"] = (iso.year.astype(int) * 100 + iso.week.astype(int)).to_numpy()
    d["year"] = d.index.year
    d["code"] = code
    return d


def open_type_screen(d: pd.DataFrame) -> pd.DataFrame:
    """Per market-year: weekday rows, weekday-gap share of weekday r^2 (open-type screen), Monday rows with open == Friday
    close (stale fill), bad-open Mondays, roll-excluded rows."""
    w = d[(d.kind == "weekday") & ~d.excl & ~d.bad_open & np.isfinite(d.gap) & np.isfinite(d.r)]
    m = d[d.kind == "weekend"]
    pc = d.close.shift(1)
    out = []
    for y in sorted(d.year.unique()):
        wy, my = w[w.year == y], m[m.year == y]
        s2 = float((wy.r ** 2).sum())
        out.append({"year": int(y), "weekday_rows": int(len(wy)), "gap_share": float((wy.gap ** 2).sum() / s2) if s2 > 0 else None,
                    "mondays": int(len(my)), "monday_open_eq_fri_close": int((my.open == pc.reindex(my.index)).sum()),
                    "monday_bad_open": int(my.bad_open.sum()), "monday_roll_excl": int(my.excl.sum())})
    return pd.DataFrame(out)


def flagged_years(d: pd.DataFrame) -> set[int]:
    sc = open_type_screen(d)
    return {int(r.year) for r in sc.itertuples() if r.gap_share is not None and r.weekday_rows >= 50 and r.gap_share > C.PIT_SHARE}


def rows_for(d: pd.DataFrame, lo: str, hi: str, drop_years: set[int] | None = None) -> dict[str, pd.DataFrame]:
    """The era's usable rows: weekend gaps, weekday gaps / returns, holiday gaps (arm)."""
    x = d[(d.index >= lo) & (d.index < hi) & ~d.excl]
    if drop_years:
        x = x[~x.year.isin(sorted(drop_years))]
    wk = x[(x.kind == "weekend") & ~x.bad_open & np.isfinite(x.gap)]
    wd = x[(x.kind == "weekday") & np.isfinite(x.r)]
    wdg = wd[~wd.bad_open & np.isfinite(wd.gap)]
    hol = x[(x.kind == "holiday") & ~x.bad_open & np.isfinite(x.gap)]
    return {"weekend": wk, "weekday": wd, "weekday_gap": wdg, "holiday": hol}


# ============================================================================================ week totals and the statistic
def week_totals(parts: dict[str, dict[str, pd.DataFrame]], weeks: np.ndarray, hol: bool = False) -> dict[str, np.ndarray]:
    """Arrays (M markets x K weeks): sum g^2, n g, sum r^2, n r, sum gw^2, n gw (and holiday g^2, n)."""
    idx = {w: i for i, w in enumerate(weeks)}
    M, K = len(parts), len(weeks)
    T = {k: np.zeros((M, K)) for k in ("g2", "ng", "r2", "nr", "w2", "nw", "h2", "nh")}
    for i, (_code, p) in enumerate(parts.items()):
        for key, col, src, val in (("g2", "ng", "weekend", "gap"), ("r2", "nr", "weekday", "r"), ("w2", "nw", "weekday_gap", "gap"),
                                   ("h2", "nh", "holiday", "gap")):
            f = p[src]
            if len(f) == 0:
                continue
            j = np.array([idx[w] for w in f.week.to_numpy()])
            v = f[val].to_numpy(float)
            np.add.at(T[key][i], j, v * v)
            np.add.at(T[col][i], j, 1.0)
    return T


def _ratios(T: dict[str, np.ndarray], w: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """W, W_wd, W_hol per market for week weights w (K,) or (B, K)."""
    def s(k):
        return T[k] @ w.T if w is not None else T[k].sum(axis=1)

    hour = s("r2") / s("nr") / C.HOURS_PER_DAY
    with np.errstate(invalid="ignore", divide="ignore"):
        W = (s("g2") / s("ng")) / hour
        Wwd = (s("w2") / s("nw")) / hour
        Wh = (s("h2") / s("nh")) / hour
    return {"W": W, "Wwd": Wwd, "Wh": Wh, "hour": hour}


def p_upper(boot: np.ndarray, point: float, h0: float) -> float:
    from ai_trader.research.tfrisk.stats import p_upper as _p

    return _p(np.asarray(boot, float), float(point), float(h0))


def norm_sf(z: float) -> float:
    from ai_trader.research.tfrisk.stats import norm_sf as _n

    return _n(z)


def delta_se(T: dict[str, np.ndarray], R: dict[str, np.ndarray], use: np.ndarray, net: bool = False) -> float | None:
    """Delta-method SE of the pooled mean of W_m (or of W_m - W_wd_m) with week-cluster totals."""
    K = T["g2"].shape[1]
    if K < 3 or not use.any():
        return None
    u = np.zeros(K)
    M = int(use.sum())
    for i in np.flatnonzero(use):
        Gs, Gn, Rs, Rn = T["g2"][i].sum(), T["ng"][i].sum(), T["r2"][i].sum(), T["nr"][i].sum()
        uW = T["g2"][i] / Gs - T["ng"][i] / Gn - T["r2"][i] / Rs + T["nr"][i] / Rn
        u += R["W"][i] * uW / M
        if net:
            Ws, Wn = T["w2"][i].sum(), T["nw"][i].sum()
            uD = T["w2"][i] / Ws - T["nw"][i] / Wn - T["r2"][i] / Rs + T["nr"][i] / Rn
            u -= R["Wwd"][i] * uD / M
    return float(np.sqrt(K / (K - 1) * np.sum(u ** 2)))


def era_stat(parts: dict[str, dict[str, pd.DataFrame]], n_boot: int = C.N_BOOT, seed: int = C.SEED, min_weekends: int = C.MIN_WEEKENDS,
             min_markets: int = C.MIN_MARKETS, bar: float = C.W_BAR, net_bar: float = C.NET_BAR) -> dict:
    """Pooled W over markets with >= min_weekends weekend gaps, week-cluster bootstrap, the registered era rule."""
    weeks = np.array(sorted({int(w) for p in parts.values() for f in p.values() for w in f.week.to_numpy()}))
    codes = list(parts)
    if len(weeks) == 0:
        return {"markets": codes, "eligible": [], "verdict": "inconclusive", "why": "no rows"}
    T = week_totals(parts, weeks)
    R = _ratios(T)
    n_g = T["ng"].sum(axis=1)
    use = (n_g >= min_weekends) & np.isfinite(R["W"]) & np.isfinite(R["Wwd"])
    per = {c: {"W": float(R["W"][i]), "W_wd": float(R["Wwd"][i]), "net": float(R["W"][i] - R["Wwd"][i]),
               "W_holiday": float(R["Wh"][i]) if np.isfinite(R["Wh"][i]) else None, "weekends": int(n_g[i]),
               "weekday_r": int(T["nr"][i].sum()), "weekday_gaps": int(T["nw"][i].sum()), "holiday_gaps": int(T["nh"][i].sum()),
               "eligible": bool(use[i])} for i, c in enumerate(codes)}
    out = {"weeks": int(len(weeks)), "markets": codes, "eligible": [c for c, u in zip(codes, use) if u], "per_market": per}
    if use.sum() < min_markets:
        return out | {"verdict": "inconclusive", "why": f"fewer than {min_markets} markets with >= {min_weekends} weekends", "pass": False, "fail": False}
    W = float(np.mean(R["W"][use]))
    net = float(np.mean((R["W"] - R["Wwd"])[use]))
    rng = np.random.default_rng(seed)
    K = len(weeks)
    Wb = np.empty(n_boot)
    Nb = np.empty(n_boot)
    Mb = np.empty((n_boot, int(use.sum())))
    for s0 in range(0, n_boot, 250):
        s1 = min(n_boot, s0 + 250)
        w = np.stack([np.bincount(rng.integers(0, K, K), minlength=K) for _ in range(s1 - s0)]).astype(float)
        Rb = _ratios(T, w)
        Wm = Rb["W"][use].T
        Mb[s0:s1] = Wm
        Wb[s0:s1] = np.nanmean(Wm, axis=1)
        Nb[s0:s1] = np.nanmean((Rb["W"] - Rb["Wwd"])[use].T, axis=1)
    lb, ub = float(np.nanpercentile(Wb, 5)), float(np.nanpercentile(Wb, 95))
    nlb, nub = float(np.nanpercentile(Nb, 5)), float(np.nanpercentile(Nb, 95))
    p = p_upper(Wb, W, bar)
    p_net = p_upper(Nb, net, net_bar)
    se = delta_se(T, R, use)
    se_n = delta_se(T, R, use, net=True)
    p_an = norm_sf((W - bar) / se) if se else None
    pn_an = norm_sf((net - net_bar) / se_n) if se_n else None
    ok = bool(lb > bar and W >= bar and p < 0.05 and net >= net_bar)
    fail = bool(ub < bar or nub < net_bar)
    for j, c in enumerate([c for c, u in zip(codes, use) if u]):
        per[c] |= {"lb95": float(np.nanpercentile(Mb[:, j], 5)), "ub95": float(np.nanpercentile(Mb[:, j], 95)),
                   "p": p_upper(Mb[:, j], per[c]["W"], bar)}
    return out | {"W": W, "lb95": lb, "ub95": ub, "p": p, "p_an": p_an, "se_an": se, "net": net, "net_lb95": nlb, "net_ub95": nub,
                  "p_net": p_net, "p_net_an": pn_an, "W_wd": float(np.mean(R["Wwd"][use])), "n_boot": n_boot,
                  "pass": ok, "fail": fail, "verdict": "supports" if ok else ("contradicts" if fail else "inconclusive")}


def build_parts(codes, lo: str, hi: str, cands=None, screen: bool = True) -> tuple[dict, dict]:
    parts, flags = {}, {}
    cands = missed_candidates() if cands is None else cands
    for c in codes:
        d = market_frame(c, cands)
        if d is None:
            flags[c] = "no data"
            continue
        fy = flagged_years(d) if screen else set()
        flags[c] = sorted(fy)
        parts[c] = rows_for(d, lo, hi, fy)
    return parts, flags


# ============================================================================================ ES / NQ 1h exact arm
def es_nq_exact(code: str, lo: str, hi: str) -> dict:
    """Exact weekend gap on ES / NQ 1h (data/raw/ext): ln(open of the Sunday 18:00 ET bar / close of the Friday 16:00 ET bar)
    over hour variance = mean r^2 of 1h bars Monday .. Friday (bar opens 18:00 Sun .. 16:00 Fri ET, excluding the reopen bar);
    weekday break control: ln(open of the 18:00 ET bar / close of the same day's 16:00 ET bar), Monday .. Thursday."""
    from zoneinfo import ZoneInfo

    NY = ZoneInfo("America/New_York")
    h = pd.read_parquet(C.ROOT / "data" / "raw" / "ext" / f"{code}_F_1h.parquet")
    h["ny"] = h["ts"].dt.tz_convert(NY)
    h = h.set_index("ny").sort_index()
    h = h[(h.index >= pd.Timestamp(lo, tz=NY)) & (h.index < pd.Timestamp(hi, tz=NY))]
    r = np.log(h.close / h.open)
    hr, wd = h.index.hour, h.index.day_of_week
    body = ~((wd == 6) & (hr == 18)) & (wd <= 4) | ((wd == 6) & (hr > 18))
    hour = float(np.nanmean(r[body] ** 2))
    g, gw, wk = [], [], []
    closes = h.close
    for t in h.index[(wd == 6) & (hr == 18)]:
        f = pd.Timestamp((t - pd.Timedelta(days=2)).date(), tz=NY) + pd.Timedelta(hours=16)
        if f in closes.index:
            g.append(np.log(h.loc[t, "open"] / closes.loc[f]))
            wk.append(t)
    for t in h.index[(wd <= 3) & (hr == 18)]:
        f = pd.Timestamp(t.date(), tz=NY) + pd.Timedelta(hours=16)
        if f in closes.index:
            gw.append(np.log(h.loc[t, "open"] / closes.loc[f]))
    g, gw = np.array(g), np.array(gw)
    out = {"weekends": int(len(g)), "weekday_breaks": int(len(gw)), "hour_var": hour}
    if len(g) >= 5:
        out |= {"W": float(np.mean(g ** 2) / hour), "W_break": float(np.mean(gw ** 2) / hour) if len(gw) else None}
        rng = np.random.default_rng(C.SEED + 7)
        b = np.array([np.mean(g[rng.integers(0, len(g), len(g))] ** 2) / hour for _ in range(2000)])
        out |= {"lb95": float(np.percentile(b, 5)), "ub95": float(np.percentile(b, 95))}
    return out
