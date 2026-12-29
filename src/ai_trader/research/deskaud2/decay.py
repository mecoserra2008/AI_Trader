"""H-AUD-DECAY: does the decay-adjusted 24 h funding cost (desk/xs.py decay_24h_pct, DESKFIX 12ced86) still overstate the
payer's realised 24 h funding at decile extremes, on a venue that did not produce it (Binance USDT-M)?

Comparator: src/ai_trader/desk/xs.py:43 FUNDING_PHI_8H = 0.85; :193-198 decay_cost(last, mu, interval_h, hours) =
sum_{j=1..n} mu + 0.85^(j interval_h / 8) (last - mu), n = round(hours / interval_h); :201-231 funding_stats: window =
prints with event_ts in (as_of - 90 d, as_of] known at as_of, last = the newest, mu = the window mean, interval_h = the
ticker's interval (else the spacing of the last two prints), decay_24h_pct = 100 x decay_cost(last, mu, interval_h, 24).
The function is imported, not re-implemented.

The formula went live on 2026-12-29 07:35 UTC: only pre-fix origins can be scored historically, by computing it on past
origins. The live printed field is scored by the later read H-AUD-DECAY-L.

Origins (READAUD H-AUD-FREAD rules, on Binance data/research/relx/binance_funding): every 00:00 UTC settlement t with
>= 90 days of prints before it; read-out from prints with ts <= t and calc_ts <= t + 60 s; pct = mid-rank of the last print
in the window (3 decimals, desk/xs.py pct_rank); interval_h = spacing of the last two prints. ELIGIBLE: pct >= 0.90 or
<= 0.10; last != 0; one spacing among the prints in [t - 7 d, t + 7 d] (no interval switch); all 24 / interval_h settlements
in (t, t + 24 h] present. Payer s = sign(last). EXPECTED = s x decay_cost(last, mu, interval_h, 24); EXPECTED <= 0 is
dropped and counted. REALISED = s x sum of the rates settled in (t, t + 24 h]. y = ln(REALISED / EXPECTED), REALISED <= 0
gives -inf (lowest rank).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from . import common as C

BN = C.ROOT / "data" / "research" / "relx" / "binance_funding"
THR = math.log(0.8)
HI = math.log(1.25)
WIN90 = 90 * C.DAY
WIN7 = 7 * C.DAY
B_BOOT = 2000
KNOWN_LAG = 60_000


def series(sym: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = pl.read_parquet(BN / f"{sym}.parquet", columns=["ts", "calc_ts", "rate"]).sort("ts")
    ts = (d["ts"].to_numpy().astype(np.int64) // 60_000) * 60_000      # settlement minute
    return ts, d["calc_ts"].to_numpy().astype(np.int64), d["rate"].to_numpy().astype(float)


def symbols() -> list[str]:
    return sorted(p.stem for p in BN.glob("*.parquet"))


def build(sym: str, counts_only: bool = False) -> pl.DataFrame:
    from ai_trader.desk.xs import decay_cost, pct_rank

    ts, kt, r = series(sym)
    if len(ts) < 10:
        return pl.DataFrame()
    last_ts = int(ts[-1])
    idx = np.flatnonzero((ts % C.DAY == 0) & (ts - ts[0] >= WIN90))
    rows = []
    for i in idx:
        t = int(ts[i])
        if kt[i] > t + KNOWN_LAG:
            continue
        lo = np.searchsorted(ts, t - WIN90, "right")
        w = r[lo:i + 1]
        last = float(r[i])
        pct = round(pct_rank(w, last), 3)
        iv = (ts[i] - ts[i - 1]) / C.H1 if i > 0 else float("nan")
        mu = float(np.mean(w))
        j7 = np.searchsorted(ts, t - WIN7, "left")
        k7 = np.searchsorted(ts, t + WIN7, "right")
        k24 = np.searchsorted(ts, t + C.DAY, "right")
        sp = np.diff(ts[j7:k7])
        switch = (len(np.unique(sp)) > 1) if len(sp) else True
        full7 = t + WIN7 <= last_ts
        n24_exp = int(round(24 / iv)) if iv > 0 else -1
        n24_act = int(k24 - i - 1)
        row = {"symbol": sym, "t": t, "pct": pct, "last": last, "mu": mu, "interval_h": iv, "switch": bool(switch),
               "full7": bool(full7), "n24_exp": n24_exp, "n24_act": n24_act}
        row["decay24"] = decay_cost(last, mu, iv, 24.0) if iv > 0 else float("nan")   # known at t (not an outcome)
        if not counts_only:
            row["real24"] = float(np.sum(r[i + 1:k24]))
        rows.append(row)
    return pl.DataFrame(rows)


def segment_of(t: np.ndarray, last_ts: np.ndarray | None = None) -> np.ndarray:
    t = np.asarray(t, np.int64)
    s = np.full(len(t), "", dtype=object)
    s[t + C.DAY <= C.CUT] = "IS"
    s[t >= C.CUT] = "HO"
    return s


def eligible(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter(((pl.col("pct") >= 0.90) | (pl.col("pct") <= 0.10)) & (pl.col("last") != 0) & ~pl.col("switch") & pl.col("full7")
                     & (pl.col("n24_act") == pl.col("n24_exp")) & pl.col("interval_h").is_finite() & (pl.col("interval_h") > 0))


def values(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, int]:
    """y and the Monday-anchored week cluster; rows with EXPECTED <= 0 dropped (count returned)."""
    s = np.sign(df["last"].to_numpy())
    exp_ = s * df["decay24"].to_numpy()
    real = s * df["real24"].to_numpy()
    ok = exp_ > 0
    y = np.full(int(ok.sum()), -np.inf)
    rr, ee = real[ok], exp_[ok]
    pos = rr > 0
    y[pos] = np.log(rr[pos] / ee[pos])
    return y, C.week_of(df["t"].to_numpy()[ok]), int((~ok).sum())


def boot_median(y: np.ndarray, g: np.ndarray, B: int = B_BOOT, seed: int = C.SEED) -> np.ndarray:
    """Cluster bootstrap of the median: resample whole clusters with replacement."""
    ug, inv = np.unique(g, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    ys = y[order]
    starts = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(ug)))]
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        k = rng.integers(0, len(ug), size=len(ug))
        out[b] = np.median(np.concatenate([ys[starts[c]:starts[c + 1]] for c in k]))
    return out


def test(y: np.ndarray, g: np.ndarray, B: int = B_BOOT) -> dict:
    """Registered: p_reg = (1 + #{median* >= ln 0.8}) / (1 + B); supports iff median < ln 0.8 and p_reg < 0.05; contradicts
    iff the 90 % bootstrap interval lies inside [ln 0.8, ln 1.25]. Companion (analytic, for deflation): the week-clustered
    t-test of share(y < ln 0.8) > 0.5 (equivalent to median < ln 0.8), one-sided normal p."""
    n = len(y)
    if n < 30:
        return {"n": int(n), "verdict": "inconclusive", "p_reg": None, "p_companion": None}
    med = float(np.median(y))
    dr = boot_median(y, g, B)
    p_reg = float((1 + (dr >= THR).sum()) / (1 + B))
    p_opp = float((1 + (dr <= THR).sum()) / (1 + B))
    ci = [float(np.quantile(dr, 0.05)), float(np.quantile(dr, 0.95))]
    ind = (y < THR).astype(float)
    ug, inv = np.unique(g, return_inverse=True)
    e = ind - ind.mean()
    s = np.bincount(inv, weights=e)
    G = len(s)
    se = math.sqrt(G / (G - 1) * float(s @ s)) / n if G > 1 else float("nan")
    z = (ind.mean() - 0.5) / se if se > 0 else float("nan")
    p_comp = C.norm_sf(z) if math.isfinite(z) else None
    inside = ci[0] > THR and ci[1] < HI
    v = "supports" if (med < THR and p_reg < 0.05) else ("contradicts" if inside else "inconclusive")
    return {"n": int(n), "clusters": int(G), "median": med, "ratio_median": float(math.exp(med)) if math.isfinite(med) else 0.0,
            "ci90": ci, "p_reg": p_reg, "p_opp": p_opp, "share_below_thr": float(ind.mean()), "share_se": se, "z_companion": z,
            "p_companion": p_comp, "share_nonpositive_real": float(np.mean(~np.isfinite(y))), "verdict": v}
