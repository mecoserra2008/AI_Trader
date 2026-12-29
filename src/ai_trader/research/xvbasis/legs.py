"""MEC-RV4-LEG (XVBASIS primary): when a cross-venue gap closes, how much of it is the Bybit perp's mid moving?

Events: REP-RV4-XV7's frozen spikes (data/research/microrep/xv_events.parquet, rebuilt exactly from xv_minutes in the premise
with microrep.common.xv_events): b = 1e4 ln(mid_venue / mid_Bybit-perp) on the 1-minute tape, |b_t - med_t| >= 3 MAD and
>= 5 bp (trailing 60 min, >= 30 valid), events > 60 min apart per venue-coin, b_{t+60} valid. Six XV7 venues (OKX, Coinbase,
Hyperliquid, Deribit, Bybit spot, Upbit); Binance descriptive (the pilot venue).

Legs at minute t + h (h = 5 / 15 / 60; 60 registered):
  relative (registered primary; common.consensus_legs): consensus = the median of b_k over the venues k in {bn, ok, cb, hl,
    up, db} other than the spiking venue that are valid at both t and t + h (>= 3); C_by_rel = Bybit's move toward the venue
    relative to that consensus, in bp. The common market move cancels (the premise pilot: the absolute leg's event sd is
    the 60-minute market move, 97-189 bp on Binance spikes, power 0.08-0.19).
  absolute (the ideation's formula; arm; common.legs): C_by = -sign(e0) x 1e4 ln(mid_by,t+h / mid_by,t), e0 = -exc.
Registered statistic: per part (A < 2026-12-08 <= B), the event-level mean C_by_rel at h = 60 pooled over the six venues;
coin-day cluster bootstrap (2,000 draws) and the CR1 companion (microrep.common.seg_test with h0 = 1 bp, material = 2 bp):
a part passes iff p(mean > 1 bp) < 0.05 and mean >= 2 bp; contradicts iff p(mean < 2 bp) < 0.05; overall supports iff both
parts pass, contradicts iff either contradicts. Arms (reported): per venue (Holm over six), the absolute leg, consensus >= 2
venues, h = 5 / 15 min, Bybit share S = sum C_by / sum closure over spikes with closure > 2 bp (relative and absolute),
Bybit-rich (exc < 0) vs Bybit-cheap (exc > 0) spikes, per-coin persistence of S (Spearman A vs B), the R cost of a spike-time
entry (leg / sigma_1h, sigma_1h = sd of the previous 168 hourly Bybit log returns on the tape, >= 72 valid), tick-bound
coins excluded, UTC-day clusters.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from ai_trader.research.xvbasis import common as C


def grids() -> tuple[int, int, dict[str, dict[str, np.ndarray]]]:
    """Per coin: full-minute arrays over [XV_START, XV_END) of mid_by (NaN unless by_ok) and b_v per venue (float64)."""
    t0, t1 = C.ms(C.XV_START), C.ms(C.XV_END)
    n = (t1 - t0) // C.MIN
    df = pl.read_parquet(C.MREP / "xv_minutes.parquet")
    G: dict[str, dict[str, np.ndarray]] = {}
    for coin in C.COINS:
        d = df.filter(pl.col("coin") == coin)
        i = ((d["ms"].to_numpy() - t0) // C.MIN).astype(np.int64)
        k = (i >= 0) & (i < n)
        g = {}
        mb = np.full(n, np.nan)
        mb[i[k]] = np.where(d["by_ok"].to_numpy(), d["mid_by"].to_numpy(), np.nan)[k]
        g["mid_by"] = mb
        for v in ("bn", *C.VENUES_XV7):
            a = np.full(n, np.nan)
            a[i[k]] = d[f"b_{v}"].cast(pl.Float64).fill_null(np.nan).to_numpy()[k]
            g[v] = a
        G[coin] = g
    del df
    return t0, n, G


def sigma_1h(lm_by: np.ndarray, i: np.ndarray, lags: int = 24 * C.SIG_WIN_D, min_obs: int = C.SIG_MIN_OBS) -> np.ndarray:
    """sd (bp) of the hourly Bybit log returns ending at i - 60 (k - 1), k = 1..lags (all before or at the spike minute)."""
    out = np.full(len(i), np.nan)
    for e, ii in enumerate(i):
        a = ii - 60 * np.arange(0, lags + 1)
        if a[-1] < 0:
            a = a[a >= 0]
        if len(a) < 2:
            continue
        x = lm_by[a]
        r = 1e4 * (x[:-1] - x[1:])
        r = r[np.isfinite(r)]
        if len(r) >= min_obs:
            out[e] = float(np.std(r, ddof=1))
    return out


def event_legs(venues=None, save: bool = True) -> pl.DataFrame:
    """Legs of every stored spike (venues None = all; the premise computes the Binance pilot only and saves nothing)."""
    E = pl.read_parquet(C.MREP / "xv_events.parquet")
    if venues is not None:
        E = E.filter(pl.col("venue").is_in(list(venues)))
    t0, n, G = grids()
    rows = []
    for (v, coin), g in E.group_by(["venue", "coin"], maintain_order=True):
        i = ((g["ms"].to_numpy() - t0) // C.MIN).astype(np.int64)
        gg = G[coin]
        b, mb = gg[v], gg["mid_by"]
        rec = {"venue": [v] * len(i), "coin": [coin] * len(i), "ms": g["ms"].to_numpy(), "exc_bp": g["exc_bp"].to_numpy(), "R": g["R"].to_numpy(),
               "part": g["part"].to_list(), "day": g["day"].to_numpy()}
        for h in C.LEG_H:
            j = i + h
            okj = j < n
            jj = np.where(okj, j, 0)
            L = C.legs(g["exc_bp"].to_numpy(), b[i], np.where(okj, b[jj], np.nan), mb[i], np.where(okj, mb[jj], np.nan))
            for k, a in L.items():
                rec[f"{k}_{h}"] = a
            K = [k for k in C.CONSENSUS_VENUES if k != v]
            Bt = np.column_stack([gg[k][i] for k in K])
            Bh = np.column_stack([np.where(okj, gg[k][jj], np.nan) for k in K])
            R = C.consensus_legs(g["exc_bp"].to_numpy(), b[i], np.where(okj, b[jj], np.nan), Bt, Bh)
            for k in ("C_by_rel", "C_v_rel", "n_consensus"):
                rec[f"{k}_{h}"] = R[k]
            R2 = C.consensus_legs(g["exc_bp"].to_numpy(), b[i], np.where(okj, b[jj], np.nan), Bt, Bh, min_n=2)
            rec[f"C_by_rel2_{h}"] = R2["C_by_rel"]
        with np.errstate(invalid="ignore", divide="ignore"):
            lm = np.log(mb)
        rec["sig1h_bp"] = sigma_1h(lm, i)
        rows.append(pl.DataFrame(rec))
    L = pl.concat(rows).sort(["venue", "coin", "ms"])
    if save:
        L.write_parquet(C.guard(C.OUT / "leg_events.parquet"))
    return L


def _seg(L: pl.DataFrame, col: str, seed: int, cluster=("coin", "day")) -> dict:
    out = {}
    for i, p in enumerate(("A", "B")):
        sub = L.filter((pl.col("part") == p) & pl.col(col).is_finite())
        g = sub.group_by(list(cluster)).agg(pl.col(col).sum().alias("s"), pl.len().alias("n"))
        r = C.seg_test(g["s"].to_numpy(), g["n"].to_numpy(), C.H0_LEG, C.MATERIAL_LEG, seed=seed + i)
        r.update(events=sub.height, median_bp=float(sub[col].median()) if sub.height else None)
        out[p] = r
    v, seg = C.overall(out)
    out.update(verdict=v, segment_verdicts=seg, pass_=all(out[p]["pass"] for p in ("A", "B")), contra=any(out[p]["contra"] for p in ("A", "B")),
               decisive_p=max((out[p]["p_gt"] if out[p]["p_gt"] is not None else 1.0) for p in ("A", "B")),
               decisive_p_analytic=max((out[p]["p_gt_analytic"] if out[p].get("p_gt_analytic") is not None else 1.0) for p in ("A", "B")))
    return out


def _share(L: pl.DataFrame, col: str = "C_by_rel_60", h: int = 60) -> dict:
    out = {}
    for p in ("A", "B"):
        q = L.filter(pl.col("part") == p)
        out[p] = C.bybit_share(q[col].to_numpy(), q[f"closure_{h}"].to_numpy())
    return out


PRIMARY_COL = "C_by_rel_60"


def run() -> dict:
    pr = C.gate()
    L = event_legs()
    X = L.filter(pl.col("venue").is_in(C.VENUES_XV7))
    # mechanics: closure at 60 min equals R x |exc| (the published event's own closure); relative legs add up to it
    chk = np.abs(X["closure_60"].to_numpy() - X["R"].to_numpy() * np.abs(X["exc_bp"].to_numpy()))
    fin = np.isfinite(X["C_by_rel_60"].to_numpy())
    chk2 = np.abs((X["C_by_rel_60"] + X["C_v_rel_60"] - X["closure_60"]).to_numpy()[fin])
    pooled = _seg(X, PRIMARY_COL, C.SEED)
    venues = {v: _seg(X.filter(pl.col("venue") == v), PRIMARY_COL, C.SEED + 10 * (k + 1)) for k, v in enumerate(C.VENUES_XV7)}
    hp = C.holm({v: venues[v]["decisive_p"] for v in C.VENUES_XV7})
    hpa = C.holm({v: venues[v]["decisive_p_analytic"] for v in C.VENUES_XV7})
    for k, v in enumerate(C.VENUES_XV7):
        Xv = X.filter(pl.col("venue") == v)
        venues[v].update(holm=hp[v], holm_analytic=hpa[v], passes_after_holm=bool(venues[v]["pass_"] and hp[v] is not None and hp[v] < 0.05),
                         share_S=_share(Xv), share_S_abs=_share(Xv, "C_by_60"), absolute=_seg(Xv, "C_by_60", C.SEED + 600 + k))
    absolute = _seg(X, "C_by_60", C.SEED + 50)
    cons2 = _seg(X, "C_by_rel2_60", C.SEED + 60)
    horizons = {h: _seg(X, f"C_by_rel_{h}", C.SEED + 100 + h) for h in C.LEG_H if h != 60}
    horizons_abs = {h: _seg(X, f"C_by_{h}", C.SEED + 150 + h) for h in C.LEG_H if h != 60}
    rich = _seg(X.filter(pl.col("exc_bp") < 0), PRIMARY_COL, C.SEED + 200)        # venue cheap = Bybit rich
    cheap = _seg(X.filter(pl.col("exc_bp") > 0), PRIMARY_COL, C.SEED + 210)       # venue rich = Bybit cheap
    day_cl = _seg(X, PRIMARY_COL, C.SEED + 300, cluster=("day",))
    tick_bound = list(pr["f_ticks"]["tick_bound"])
    no_tick = _seg(X.filter(~pl.col("coin").is_in(tick_bound)), PRIMARY_COL, C.SEED + 400)
    # per-coin persistence of S (VAR; descriptive)
    sc = {}
    for coin in C.COINS:
        s = _share(X.filter(pl.col("coin") == coin))
        sc[coin] = {p: s[p]["S"] for p in ("A", "B")} | {"nA": s["A"]["n"], "nB": s["B"]["n"]}
    ok = [c for c in C.COINS if sc[c]["A"] is not None and sc[c]["B"] is not None and sc[c]["nA"] >= 10 and sc[c]["nB"] >= 10]
    sp = float(spearmanr([sc[c]["A"] for c in ok], [sc[c]["B"] for c in ok]).statistic) if len(ok) >= 5 else None
    # R cost of a spike-time entry at a 1h sigma (VAR; descriptive)
    rc = {}
    for col in (PRIMARY_COL, "C_by_60"):
        rc[col] = {}
        for p in ("A", "B"):
            s = X.filter((pl.col("part") == p) & pl.col("sig1h_bp").is_finite() & (pl.col("sig1h_bp") > 0) & pl.col(col).is_finite())
            r = (s[col] / s["sig1h_bp"]).to_numpy()
            rc[col][p] = {"n": len(r), "mean_R_per_sigma1h": float(np.mean(r)) if len(r) else None, "median_R_per_sigma1h": float(np.median(r)) if len(r) else None,
                          "median_sigma1h_bp": float(s["sig1h_bp"].median()) if s.height else None}
    B = L.filter(pl.col("venue") == "bn")
    binance = {"relative": _seg(B, PRIMARY_COL, C.SEED + 500), "absolute": _seg(B, "C_by_60", C.SEED + 510)}
    vl = {}
    for p in ("A", "B"):
        q = X.filter((pl.col("part") == p) & pl.col("C_by_rel_60").is_finite())
        vl[p] = {"events_with_consensus": q.height, "events": int((X["part"] == p).sum()), "mean_C_v_rel_60": float(q["C_v_rel_60"].mean()),
                 "mean_closure_60_on_consensus_events": float(q["closure_60"].mean()), "mean_closure_60_all": float(X.filter(pl.col("part") == p)["closure_60"].mean()),
                 "coins_with_consensus": sorted(q["coin"].unique().to_list())}
    out = {k: pooled[k] for k in ("verdict", "segment_verdicts", "pass_", "contra", "decisive_p", "decisive_p_analytic")} | {
        "pooled": pooled, "venues": venues, "absolute_arm": absolute, "consensus_ge2_arm": cons2, "horizons": horizons, "horizons_absolute": horizons_abs,
        "share_S": _share(X), "share_S_abs": _share(X, "C_by_60"), "bybit_rich": rich, "bybit_cheap": cheap, "day_clusters": day_cl,
        "tick_bound_coins": tick_bound, "excluding_tick_bound": no_tick, "per_coin_S": sc, "per_coin_S_spearman": sp, "per_coin_S_n": len(ok),
        "R_cost": rc, "binance_descriptive": binance, "venue_leg": vl,
        "mechanics": {"events": X.height, "max_abs_closure_minus_R_exc_bp": float(np.nanmax(chk)), "share_within_0.01bp": float(np.nanmean(chk <= 0.01)),
                      "max_abs_rel_legs_minus_closure_bp": float(np.max(chk2)) if len(chk2) else None}}
    C.save("res_leg.json", out)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({"verdict": r["verdict"], "A": {k: r["pooled"]["A"][k] for k in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "events")},
                                 "B": {k: r["pooled"]["B"][k] for k in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "events")},
                                 "share_S": r["share_S"], "venues": {v: [r["venues"][v]["verdict"], r["venues"][v]["A"]["mean"], r["venues"][v]["B"]["mean"]] for v in C.VENUES_XV7},
                                 "mechanics": r["mechanics"]}), indent=1))
