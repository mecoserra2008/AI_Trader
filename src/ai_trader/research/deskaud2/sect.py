"""H-AUD-SECT: do the live same-bet rule's sector labels mark common risk beyond BTC beta?

Panel: hourly closes of the labelled crypto perps (effective live sector, config/sectors.yaml overrides > sectors, not
'other', not BTC) and BTCUSDT. Lake Bybit 1h last bars first (as of C.AS_OF); hours the lake lacks are filled from the
Bybit 5m klines data/research/dcx/raw/k5 (2024-12-01 .. 2026-12-18): the hour's close = the close of the 5m bar opening at
hh:55 (the 1h kline's close), missing if that bar is missing. r_h = ln(c_h / c_{h-1}) when both closes exist.

At each Monday origin o (index i = the bar opening at o):
  classification   the live btc_corr (crates/atx/src/live.rs:994-1035): Pearson of the 719 returns of the bars opening
                   in [o - 720 h, o) against BTC's, pairwise complete; < 300 pairs = unknown = btc_beta (fail closed);
                   corr > 0.7 = btc_beta (crates/at-risk/src/live.rs:650). A coin needs 720 h of history at o.
  beta             OLS slope of the coin's returns on BTC's over the same 719 returns (pairwise complete).
  residual         e_h = r_h - beta r_btc,h over the 720 returns of the bars opening in [o, o + 720 h).
  eligible coin    labelled, non-btc_beta, >= 300 finite outcome returns.
  pair statistic   Pearson of the two residual series (>= 300 complete hours); WITHIN = same effective sector.
  co-stop (arm)    hours with |z_btc| < 1 where both legs move > 2 sd the same way (sd = trailing 720 h return sd at o).
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import polars as pl

from . import common as C

K5 = C.ROOT / "data" / "research" / "dcx" / "raw" / "k5"
IS = (C.ms(2021, 1, 1), C.ms(2026, 5, 26))      # Monday origins 2021-01-04 .. 2026-05-25 (windows end <= 2026-06-24)
HO = (C.ms(2026, 7, 1), C.ms(2026, 11, 29))     # Monday origins 2026-07-06 .. 2026-11-23 (21)
LATER = (C.ms(2027, 1, 1), C.ms(2027, 6, 29))   # IP-1 later read: 2027-01-04 .. 2027-06-28 (label-clean origins)
BAR = 0.05                                      # H1: Delta > 0.05
LAG = 5                                         # NW lag in weekly origins (720 h windows overlap about 4.3 weeks)
MIN_PAIR = 300
B_PERM = 2000
MIN_SECTOR_PAIRS = 30                           # per-sector arm: within pairs pooled over the segment's origins
START = datetime(2020, 9, 1, tzinfo=C.UTC)


def labelled(sectors: dict[str, str] | None = None) -> dict[str, str]:
    m = sectors or C.effective_sectors()
    return {s: v for s, v in m.items() if v not in C.IGNORE_SECTORS and s != C.BTC and v}


def k5_hourly(sym: str) -> pl.DataFrame:
    """(ts = hour open in ms, close) from the 5m klines: the close of the bar opening at hh:55."""
    p = K5 / f"{sym}.parquet"
    if not p.is_file():
        return pl.DataFrame({"ts": [], "close": []}, schema={"ts": pl.Int64, "close": pl.Float64})
    d = pl.read_parquet(p, columns=["ts", "close"])
    d = d.filter(((pl.col("ts") % C.H1) == 55 * 60_000) & (pl.col("close") > 0))
    return d.select((pl.col("ts") - 55 * 60_000).alias("ts"), "close")


def lake_hourly(symbols: list[str], as_of: datetime = C.AS_OF) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", as_of, symbols=symbols, start=START, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                         columns=["symbol", "event_ts", "close"])
    return b.filter(pl.col("close") > 0).select("symbol", pl.col("event_ts").dt.epoch("ms").alias("ts"), "close")


def load_panel(sectors: dict[str, str] | None = None, as_of: datetime = C.AS_OF, end_ms: int = C.DATA_END) -> dict:
    lab = labelled(sectors)
    syms = [C.BTC] + sorted(lab)
    lk = lake_hourly(syms, as_of)
    t0, t1 = C.ms(2020, 9, 1), end_ms - C.H1
    ts = np.arange(t0, t1 + C.H1, C.H1, dtype=np.int64)
    R = np.full((len(ts), len(syms)), np.nan)
    src = {}
    for j, s in enumerate(syms):
        cl = np.full(len(ts), np.nan)
        g = lk.filter(pl.col("symbol") == s)
        n_lake = 0
        if g.height:
            idx = (g["ts"].to_numpy() - t0) // C.H1
            ok = (idx >= 0) & (idx < len(ts))
            cl[idx[ok]] = g["close"].to_numpy()[ok]
            n_lake = int(ok.sum())
        k = k5_hourly(s)
        n_k5 = 0
        if k.height:
            idx = (k["ts"].to_numpy() - t0) // C.H1
            ok = (idx >= 0) & (idx < len(ts))
            fill = ok.copy()
            fill[ok] = ~np.isfinite(cl[idx[ok]])
            cl[idx[fill]] = k["close"].to_numpy()[fill]
            n_k5 = int(fill.sum())
        lr = np.full(len(ts), np.nan)
        lr[1:] = np.log(cl[1:] / cl[:-1])
        R[:, j] = lr
        src[s] = {"lake_hours": n_lake, "k5_fill_hours": n_k5}
    fin = np.isfinite(R)
    first = np.where(fin.any(0), fin.argmax(0), len(ts))
    sec = np.array(["btc"] + [lab[s] for s in syms[1:]], dtype=object)
    return {"symbols": syms, "sectors": sec, "ts": ts, "R": R, "first": first, "source": src}


# ---------------------------------------------------------------------- pairwise-complete moments
def pair_corr(X: np.ndarray, min_n: int = MIN_PAIR) -> tuple[np.ndarray, np.ndarray]:
    """Pearson correlation matrix of the columns of X on pairwise-complete rows, and the pair counts (NaN if < min_n)."""
    M = np.isfinite(X).astype(float)
    X0 = np.where(M > 0, X, 0.0)
    n = M.T @ M
    Sx = X0.T @ M                    # Sx[i, j] = sum of x_i over rows where j is present (and i)
    Sxx = (X0 * X0).T @ M
    Sxy = X0.T @ X0
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = Sxy - Sx * Sx.T / n
        vi = Sxx - Sx * Sx / n
        vj = vi.T
        r = cov / np.sqrt(vi * vj)
    r[n < min_n] = np.nan
    return r, n


def _corr_beta(W: np.ndarray, y: np.ndarray, min_n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pearson with y, OLS slope on y, pair counts and the coin's own sd (ddof 1), each on pairwise-complete rows."""
    ok = np.isfinite(W) & np.isfinite(y)[:, None]
    n = ok.sum(0).astype(float)
    Xz = np.where(ok, W, 0.0)
    Yz = np.where(ok, y[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = Xz.sum(0) / n, Yz.sum(0) / n
        dx = np.where(ok, W - mx, 0.0)
        dy = np.where(ok, y[:, None] - my, 0.0)
        sxy, sxx, syy = (dx * dy).sum(0), (dx * dx).sum(0), (dy * dy).sum(0)
        r = sxy / np.sqrt(sxx * syy)
        b = sxy / syy
    r[n < min_n] = np.nan
    return r, b, n, None


def origin_block(P: dict, o: int, counts_only: bool = False) -> dict | None:
    """Everything one origin contributes: eligible coins, their labels, the upper-triangle pair residual correlations,
    within flags, and co-stop counts per pair."""
    ts, R = P["ts"], P["R"]
    i = int(np.searchsorted(ts, o))
    if i >= len(ts) or ts[i] != o or i - C.CORR_W < 0:
        return None
    W = R[i - C.CORR_W + 1:i]
    O = R[i:min(i + C.CORR_W, len(ts))]
    yb = W[:, 0]
    r, b, n, _ = _corr_beta(W[:, 1:], yb, C.CORR_MIN_OBS)
    hist = P["first"][1:] <= i - C.CORR_W
    known = np.isfinite(r)
    beta_cl = ~known | (r > C.CORR_THR)
    nout = np.isfinite(O[:, 1:]).sum(0)
    elig = hist & ~beta_cl & (nout >= MIN_PAIR)
    counts = {"labelled_with_history": int(hist.sum()), "btc_beta": int((hist & beta_cl).sum()), "unknown": int((hist & ~known).sum()),
              "eligible": int(elig.sum())}
    js = np.flatnonzero(elig) + 1
    if len(js) < 2:
        return {"origin": int(o), "counts": counts, "n": int(len(js))}
    if counts_only:   # premise: label pair counts, no outcome value computed
        labs = P["sectors"][js]
        iu, ju = np.triu_indices(len(js), 1)
        w = labs[iu] == labs[ju]
        return {"origin": int(o), "counts": counts, "n": int(len(js)), "pairs_within": int(w.sum()), "pairs_cross": int((~w).sum()),
                "labs": labs.astype(str)}
    E = O[:, js] - b[js - 1][None, :] * O[:, [0]]
    rc, nc = pair_corr(E, MIN_PAIR)
    iu, ju = np.triu_indices(len(js), 1)
    rp = rc[iu, ju]
    labs = P["sectors"][js]
    within = labs[iu] == labs[ju]
    # co-stop arm (descriptive): sd from the trailing window, ddof 1
    sd = np.nanstd(W[:, js], axis=0, ddof=1)
    sdb = float(np.nanstd(yb, ddof=1))
    zb = O[:, 0] / sdb
    calm = np.isfinite(zb) & (np.abs(zb) < 1.0)
    Z = O[:, js] / sd[None, :]
    pres = np.isfinite(Z) & calm[:, None]
    U = ((np.where(np.isfinite(Z), Z, 0.0) > 2.0) & pres).astype(float)
    D = ((np.where(np.isfinite(Z), Z, 0.0) < -2.0) & pres).astype(float)
    co = (U.T @ U + D.T @ D)[iu, ju]
    den = (pres.astype(float).T @ pres.astype(float))[iu, ju]
    ok = np.isfinite(rp)
    return {"origin": int(o), "counts": counts, "n": int(len(js)), "syms": [P["symbols"][j] for j in js], "labs": labs.astype(str),
            "iu": iu[ok], "ju": ju[ok], "r": rp[ok], "within": within[ok], "co": co[ok], "den": den[ok],
            "pairs_dropped_short": int((~ok).sum())}


def blocks(P: dict, lo: int, hi: int, counts_only: bool = False) -> list[dict]:
    return [b for b in (origin_block(P, int(o), counts_only) for o in C.mondays(lo, hi)) if b is not None]


# ---------------------------------------------------------------------- statistics
def ratio_diff(aW, nW, aC, nC, lag: int = LAG) -> dict:
    """Pooled Delta = sum aW / sum nW - sum aC / sum nC over origins, NW SE on the linearised per-origin terms,
    one-sided p of Delta > 0 from Student-t with T - 1 df."""
    aW, nW, aC, nC = (np.asarray(v, float) for v in (aW, nW, aC, nC))
    T = len(aW)
    if T < 3 or nW.sum() <= 0 or nC.sum() <= 0:
        return {"delta": float("nan"), "se": float("nan"), "origins": int(T), "pairs_within": int(nW.sum()), "pairs_cross": int(nC.sum())}
    mW, mC = aW.sum() / nW.sum(), aC.sum() / nC.sum()
    d = float(mW - mC)
    u = (aW - mW * nW) / nW.sum() - (aC - mC * nC) / nC.sum()
    se = math.sqrt(max(C.nw_lrv(u, lag), 0.0) * T)
    return {"delta": d, "se": se, "mean_within": float(mW), "mean_cross": float(mC), "origins": int(T),
            "origins_with_within": int((nW > 0).sum()), "pairs_within": int(nW.sum()), "pairs_cross": int(nC.sum()), "df": int(T - 1)}


def rule(st: dict, bar: float = BAR) -> dict:
    """Registered segment rule: supports iff Delta > 0.05 and the one-sided 95 % lower bound > 0; contradicts iff the
    one-sided 95 % upper bound < 0.05. p (analytic, for Holm / deflation) = t_sf(Delta / SE, T - 1) when Delta > 0.05,
    else 1. The 95 % bounds use the Student-t quantile with T - 1 df."""
    from scipy import stats

    d, se, df = st.get("delta"), st.get("se"), st.get("df", 0)
    if d is None or se is None or not (math.isfinite(d) and math.isfinite(se)) or se <= 0:
        return {"verdict": "inconclusive", "p": 1.0, "lb95": None, "ub95": None}
    q = float(stats.t.ppf(0.95, df)) if df > 0 else 1.645
    lb, ub = d - q * se, d + q * se
    p = C.t_sf(d / se, df) if d > bar else 1.0
    p_opp = 1.0 - C.t_sf((d - bar) / se, df)   # P-value of Delta < 0.05
    v = "supports" if (d > bar and lb > 0) else ("contradicts" if ub < bar else "inconclusive")
    return {"verdict": v, "p": float(p), "p_opp_bar": float(p_opp), "lb95": float(lb), "ub95": float(ub), "t_q95": q}


def aggregate(bl: list[dict], sector: str | None = None) -> dict:
    """Per-origin sums (all pairs, or the within-s / cross-with-a-leg-in-s pairs of one sector)."""
    aW, nW, aC, nC, coW, dW, coC, dC = ([] for _ in range(8))
    for b in bl:
        if "r" not in b:
            aW.append(0.0), nW.append(0.0), aC.append(0.0), nC.append(0.0), coW.append(0.0), dW.append(0.0), coC.append(0.0), dC.append(0.0)
            continue
        w = b["within"]
        if sector is None:
            mw, mc = w, ~w
        else:
            li, lj = b["labs"][b["iu"]] == sector, b["labs"][b["ju"]] == sector
            mw, mc = w & li, ~w & (li | lj)
        aW.append(float(b["r"][mw].sum())), nW.append(float(mw.sum())), aC.append(float(b["r"][mc].sum())), nC.append(float(mc.sum()))
        coW.append(float(b["co"][mw].sum())), dW.append(float(b["den"][mw].sum())), coC.append(float(b["co"][mc].sum())), dC.append(float(b["den"][mc].sum()))
    st = ratio_diff(aW, nW, aC, nC)
    rw = sum(coW) / sum(dW) if sum(dW) > 0 else None
    rc = sum(coC) / sum(dC) if sum(dC) > 0 else None
    st["costop"] = {"rate_within": rw, "rate_cross": rc, "ratio": (rw / rc) if (rw is not None and rc) else None,
                    "events_within": sum(coW), "events_cross": sum(coC)}
    return st


def permutation(bl: list[dict], observed: float, B: int = B_PERM, seed: int = C.SEED) -> dict:
    """Label-permutation null within origins: sector labels shuffled among each origin's eligible coins (independently per
    origin and draw); pooled Delta* per draw; p = (1 + #{Delta* >= observed}) / (1 + B). Tests Delta > 0 (robustness)."""
    rng = np.random.default_rng(seed)
    AW, NW, AC, NC = np.zeros(B), np.zeros(B), np.zeros(B), np.zeros(B)
    for b in bl:
        if "r" not in b or len(b["r"]) == 0:
            continue
        _, codes = np.unique(b["labs"], return_inverse=True)      # integer label codes (memory: no string arrays)
        codes = codes.astype(np.int16)
        n = len(codes)
        perms = np.stack([codes[rng.permutation(n)] for _ in range(B)])   # same draw sequence as before
        r = b["r"]
        for a in range(0, B, 200):                                         # chunks of draws bound memory
            L = perms[a:a + 200]
            w = L[:, b["iu"]] == L[:, b["ju"]]
            AW[a:a + 200] += w @ r
            NW[a:a + 200] += w.sum(1)
            AC[a:a + 200] += (~w) @ r
            NC[a:a + 200] += (~w).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = AW / NW - AC / NC
    d = d[np.isfinite(d)]
    return {"B": int(len(d)), "p": float((1 + (d >= observed).sum()) / (1 + len(d))) if len(d) else None,
            "null_mean": float(d.mean()) if len(d) else None, "null_sd": float(d.std()) if len(d) else None,
            "null_p95": float(np.quantile(d, 0.95)) if len(d) else None}


def segment(bl: list[dict], perm: bool = True) -> dict:
    st = aggregate(bl)
    out = {"pooled": st, "rule": rule(st)}
    if perm and math.isfinite(st.get("delta", float("nan"))):
        out["permutation"] = permutation(bl, st["delta"])
    secs = sorted({s for b in bl if "labs" in b for s in b["labs"]})
    per = {}
    for s in secs:
        a = aggregate(bl, s)
        if a.get("pairs_within", 0) >= MIN_SECTOR_PAIRS and math.isfinite(a.get("delta", float("nan"))):
            per[s] = {"delta": a["delta"], "se": a["se"], "pairs_within": a["pairs_within"], "pairs_cross": a["pairs_cross"],
                      "origins_with_within": a["origins_with_within"], **rule(a)}
    ph = C.holm({s: v["p"] for s, v in per.items()})
    for s in per:
        per[s]["p_holm"] = ph[s]
    out["per_sector"] = per
    cnt = [b["counts"] for b in bl]
    out["counts"] = {"origins": len(bl), "eligible_mean": float(np.mean([c["eligible"] for c in cnt])) if cnt else 0,
                     "eligible_max": int(max([c["eligible"] for c in cnt])) if cnt else 0,
                     "btc_beta_share": float(np.sum([c["btc_beta"] for c in cnt]) / max(1, np.sum([c["labelled_with_history"] for c in cnt]))),
                     "pairs_dropped_short": int(sum(b.get("pairs_dropped_short", 0) for b in bl))}
    return out


def pair_counts(bl: list[dict]) -> dict:
    """Counts only (premise; blocks built with counts_only=True): origins, eligible coins, within and cross label pairs
    before the 300-hour pair filter. No correlation value is computed."""
    from collections import Counter

    sec = Counter()
    for b in bl:
        for s in b.get("labs", []):
            sec[str(s)] += 1
    return {"origins": len(bl), "origins_with_pairs": sum(1 for b in bl if b.get("pairs_within", 0) + b.get("pairs_cross", 0) > 0),
            "origins_with_within": sum(1 for b in bl if b.get("pairs_within", 0) > 0),
            "eligible_mean": float(np.mean([b["counts"]["eligible"] for b in bl])) if bl else 0.0,
            "eligible_max": int(max([b["counts"]["eligible"] for b in bl])) if bl else 0,
            "btc_beta_share": float(sum(b["counts"]["btc_beta"] for b in bl) / max(1, sum(b["counts"]["labelled_with_history"] for b in bl))),
            "pairs_within": sum(b.get("pairs_within", 0) for b in bl), "pairs_cross": sum(b.get("pairs_cross", 0) for b in bl),
            "coin_origins_by_sector": dict(sorted(sec.items()))}
