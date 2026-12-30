"""REP-RV4-LEG-3S (XVLEG primary): on H-RV4's 20 Bybit perp / spot pairs, how much of a 3 s basis spike does the perp give back?

Events: H-RV4's frozen spikes (data/research/untested2/rv4_events.parquet, 5,142; rebuilt exactly in the premise with the
frozen untested2.flow3s.rv4): b = ln mid_perp - ln mid_spot on usable 3 s candles (book_cov >= 0.5), z against the trailing
1-day mean / sd, |z| >= 3, declustered 60 min, b at +60 min usable; exc = b - mu (> 0 = perp rich). Part A < 2026-12-03 <= B.

Prices (extracted in the premise, one lake flow_3s UTC day at a time via Lake.read_asof, into event_prices.parquet; sha256
pinned in premise.json): the perp and spot usable 3 s mids at the event candle i and i + 100 / 300 / 1,200 candles (5 / 15 /
60 min); the same mids at tau0 (the first minute boundary at or after the event candle's close; the 3 s candle ending at
tau0) and tau0 + 5 / 15 / 60 min; RELX's Binance USDT-M 1m close of the same coin at tau0 and tau0 + h (the close of the
kline opening one minute earlier); the same at placebo anchors 120 min earlier (pilot only).

Legs:
  relative (registered primary; common.ps_rel_legs): from tau0 to tau0 + h, the Bybit perp's move toward its spot relative
    to the Binance perp's move over the same minute-aligned interval: C_perp_rel = -sign(exc) x (1e4 dln perp - 1e4 dln bn);
    the spot's relative leg C_spot_rel; C_perp_rel + C_spot_rel = the basis closure over [tau0, tau0 + h]. The common market
    move cancels (the premise's placebo pilot: the absolute 60-minute leg's event sd is the coin's hourly return).
  absolute (the ideation's formula; arm; common.ps_legs): from the event candle t: C_perp = -sign(exc) x 1e4 ln(perp(t + h) /
    perp(t)), C_spot, closure = R x |exc| at h = 60 (mechanics check).
Registered statistic: per part, the event-level mean C_perp_rel at h = 60 over the 18 pairs with Binance klines; pair-day
cluster bootstrap (2,000 draws) and the CR1 companion (seg_test with h0 = 0.5 bp, material = 1 bp) and the perp share
S = sum C_perp_rel / sum closure over events whose [tau0, tau0 + 60] closure exceeds 2 bp. A part passes iff p(mean > 0.5)
< 0.05, mean >= 1 bp and S >= 0.25; contradicts iff p(mean < 1 bp) < 0.05. Supports iff both parts pass; contradicts iff
either contradicts; else inconclusive.
"""

from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from ai_trader.research.xvleg import common as C

PRIMARY_COL = "C_perp_rel_60"
T0 = C.ms(C.RV4_START)


# ============================================================================ price extraction (premise step e)
def anchors(E: pl.DataFrame) -> dict[str, np.ndarray]:
    """Global 3 s indices (from RV4_START) and Binance times per event for every price read."""
    t = E["ms"].to_numpy().astype(np.int64)
    i = (t - T0) // C.S3
    tau = C.tau0(t)
    j0 = (tau - C.S3 - T0) // C.S3                          # the 3 s candle ending at tau0
    out = {"i": i, "tau0": tau, "j0": j0}
    pl_shift = C.PLACEBO_MIN * 20
    for h, k in C.LEG_H.items():
        out[f"i_{h}"] = i + k
        out[f"j_{h}"] = j0 + 20 * h
        out[f"pi_{h}"] = i - pl_shift + k
        out[f"pj_{h}"] = j0 - pl_shift + 20 * h
    out["pi"] = i - pl_shift
    out["pj0"] = j0 - pl_shift
    return out


IDX_COLS = ["i", "j0", "pi", "pj0"] + [f"{p}_{h}" for p in ("i", "j", "pi", "pj") for h in C.LEG_H]


def _day_mids(lake, day, perps: list[str], spots: list[str]) -> dict[tuple[str, str], np.ndarray]:
    """One UTC day of flow_3s (Lake.read_asof on the day partition, as of AS_OF): usable mids on the day's 28,800-candle grid."""
    from ai_trader.research.untested2.flow3s import DayPart

    out = {}
    for cat, syms in (("linear", perps), ("spot", spots)):
        part = DayPart(lake, day, cat)
        if not part.exists():
            continue
        for k in range(0, len(syms), 8):
            df = part.read_asof("flow_3s", C.AS_OF, symbols=syms[k:k + 8], start=day, end=day + timedelta(days=1),
                                filters={"venue": "bybit", "category": cat}, columns=["symbol", "event_ts", "mid", "book_cov", "known_ts"])
            if df.height == 0:
                continue
            df = df.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ms")).sort(["symbol", "ms"])
            for (s,), g in df.group_by(["symbol"], maintain_order=True):
                g = g.unique("ms", keep="last", maintain_order=True)
                idx = ((g["ms"].to_numpy() - C.ms(day)) // C.S3).astype(np.int64)
                m = g["mid"].cast(pl.Float64).fill_null(np.nan).to_numpy()
                c = g["book_cov"].cast(pl.Float64).fill_null(0.0).to_numpy()
                u = np.where(np.isfinite(m) & (m > 0) & (c >= 0.5), m, np.nan)
                a = np.full(28_800, np.nan)
                ok = (idx >= 0) & (idx < 28_800)
                a[idx[ok]] = u[ok]
                out[(cat, s)] = a
            del df
    return out


def extract_prices(E: pl.DataFrame | None = None, save: bool = True) -> pl.DataFrame:
    """Event prices at every anchor (no leg is computed here). One lake day at a time; each request filled from its day."""
    from ai_trader.research.trendcost.data import BinanceMinutes, lake

    E = pl.read_parquet(C.U2 / "rv4_events.parquet") if E is None else E
    A = anchors(E)
    pairs = E["pair"].to_list()
    perp = np.array([C.PERP_OF[p] for p in pairs])
    spot = np.array(pairs)
    vals = {f"{leg}_{c}": np.full(E.height, np.nan) for c in IDX_COLS for leg in ("p", "s")}
    allidx = np.concatenate([A[c] for c in IDX_COLS])
    d_lo, d_hi = int(allidx.min() // 28_800), int(allidx.max() // 28_800)
    lk = lake()
    perps = sorted(set(perp.tolist()))
    spots = sorted(set(spot.tolist()))
    log = []
    for dd in range(d_lo, d_hi + 1):
        day = C.RV4_START + timedelta(days=dd)
        need = {c: (A[c] // 28_800) == dd for c in IDX_COLS}
        if not any(v.any() for v in need.values()):
            continue
        M = _day_mids(lk, day, perps, spots)
        n_fill = 0
        for c in IDX_COLS:
            k = np.flatnonzero(need[c])
            if len(k) == 0:
                continue
            loc = A[c][k] - dd * 28_800
            for leg, names in (("p", perp), ("s", spot)):
                cat = "linear" if leg == "p" else "spot"
                for e, nm, li in zip(k, names[k], loc, strict=True):
                    a = M.get((cat, nm))
                    if a is not None:
                        vals[f"{leg}_{c}"][e] = a[li]
                        n_fill += 1
        log.append({"day": str(day.date()), "series": len(M), "filled": n_fill})
        C.log("day", day.date(), len(M), n_fill)
        del M
    out = {"pair": pairs, "ms": E["ms"].to_numpy(), "exc_bp": E["exc_bp"].to_numpy(), "R": E["R"].to_numpy(), "z": E["z"].to_numpy(),
           "part": E["part"].to_list(), "tau0": A["tau0"]} | vals
    bn = {f"bn_{x}": np.full(E.height, np.nan) for x in ["t0"] + [f"t{h}" for h in C.LEG_H] + ["pt0"] + [f"pt{h}" for h in C.LEG_H]}
    for p in sorted(set(pairs)):
        if p not in C.BINANCE_OF:
            continue
        k = np.flatnonzero(np.array(pairs) == p)
        B = BinanceMinutes(C.BINANCE_OF[p])
        tau = A["tau0"][k]
        sh = C.PLACEBO_MIN * C.MIN
        bn["bn_t0"][k] = B.price_at(tau)
        bn["bn_pt0"][k] = B.price_at(tau - sh)
        for h in C.LEG_H:
            bn[f"bn_t{h}"][k] = B.price_at(tau + h * C.MIN)
            bn[f"bn_pt{h}"][k] = B.price_at(tau - sh + h * C.MIN)
    P = pl.DataFrame(out | bn).with_columns((pl.col("ms") // C.DAY).alias("day"))
    if save:
        P.write_parquet(C.guard(C.OUT / "event_prices.parquet"))
        C.save("extract_log.json", log)
    return P


# ============================================================================ legs from the stored prices
def legs_frame(P: pl.DataFrame, placebo: bool = False) -> pl.DataFrame:
    """Every leg column (relative from tau0, absolute from t) at h = 5 / 15 / 60; placebo=True reads the placebo anchors."""
    g = lambda c: P[c].to_numpy()  # noqa: E731
    exc = g("exc_bp")
    pre = "p" if placebo else ""
    rec = {"pair": P["pair"].to_list(), "ms": g("ms"), "exc_bp": exc, "R": g("R"), "part": P["part"].to_list(), "day": g("day")}
    i0 = f"{pre}i" if placebo else "i"
    j0 = "pj0" if placebo else "j0"
    b0 = "bn_pt0" if placebo else "bn_t0"
    for h in C.LEG_H:
        ih, jh, bh = (f"pi_{h}", f"pj_{h}", f"bn_pt{h}") if placebo else (f"i_{h}", f"j_{h}", f"bn_t{h}")
        A = C.ps_legs(exc, g(f"p_{i0}"), g(f"p_{ih}"), g(f"s_{i0}"), g(f"s_{ih}"))
        rec[f"C_perp_{h}"], rec[f"C_spot_{h}"], rec[f"closure_{h}"] = A["C_perp"], A["C_spot"], A["closure"]
        Rl = C.ps_rel_legs(exc, g(f"p_{j0}"), g(f"p_{jh}"), g(f"s_{j0}"), g(f"s_{jh}"), g(b0), g(bh))
        rec[f"C_perp_rel_{h}"], rec[f"C_spot_rel_{h}"], rec[f"closure_tau_{h}"] = Rl["C_perp_rel"], Rl["C_spot_rel"], Rl["closure"]
        Bm = C.ps_legs(exc, g(f"p_{j0}"), g(f"p_{jh}"), g(f"s_{j0}"), g(f"s_{jh}"))
        rec[f"C_perp_tau_{h}"] = Bm["C_perp"]                # absolute perp leg on the minute-aligned interval
        with np.errstate(invalid="ignore", divide="ignore"):
            rec[f"bn_move_{h}"] = 1e4 * np.log(g(bh) / g(b0))
            rec[f"by_move_tau_{h}"] = 1e4 * np.log(g(f"p_{jh}") / g(f"p_{j0}"))
    # closure lost between the event candle and tau0 (the minute alignment), sign(exc) x 1e4 (b_t - b_tau0)
    with np.errstate(invalid="ignore", divide="ignore"):
        bt = np.log(g(f"p_{i0}")) - np.log(g(f"s_{i0}"))
        btau = np.log(g(f"p_{j0}")) - np.log(g(f"s_{j0}"))
    rec["closure_pre_tau"] = np.sign(exc) * 1e4 * (bt - btau)
    return pl.DataFrame(rec).with_columns((pl.col("pair") + "_" + pl.col("day").cast(pl.Utf8)).alias("pd"))


def _seg(L: pl.DataFrame, col: str, seed: int, cluster: str = "pd", share_col: str | None = None, closure_col: str = "closure_tau_60") -> dict:
    out = {}
    for k, p in enumerate(("A", "B")):
        sub = L.filter((pl.col("part") == p) & pl.col(col).is_finite())
        r = C.seg_rule(sub[col].to_numpy(), sub[cluster].to_numpy(), C.H0_LEG, C.MAT_LEG, seed + k)
        r["median_bp"] = float(sub[col].median()) if sub.height else None
        r["sd_bp"] = float(sub[col].std()) if sub.height > 1 else None
        if share_col is not None:
            sh = C.perp_share(sub[share_col].to_numpy(), sub[closure_col].to_numpy())
            r["share_S"] = sh
            r["pass_mean"] = r["pass"]
            r["pass"] = bool(r["pass"] and sh["S"] is not None and sh["S"] >= C.S_BAR)
        out[p] = r
    v, seg = C.overall(out)
    out.update(verdict=v, segment_verdicts=seg, pass_=all(out[p]["pass"] for p in ("A", "B")), contra=any(out[p]["contra"] for p in ("A", "B")),
               decisive_p=max((out[p]["p_gt"] if out[p].get("p_gt") is not None else 1.0) for p in ("A", "B")),
               decisive_p_analytic=max((out[p]["p_gt_analytic"] if out[p].get("p_gt_analytic") is not None else 1.0) for p in ("A", "B")))
    return out


def run() -> dict:
    pr = C.gate()
    f = C.OUT / "event_prices.parquet"
    if C.sha256_file(f) != pr["e_prices"]["event_prices_sha256"]:
        raise SystemExit("XVLEG: event_prices.parquet changed since the premise (RB-1)")
    P = pl.read_parquet(f)
    L = legs_frame(P)
    L.write_parquet(C.guard(C.OUT / "leg3s_events.parquet"))
    Lb = L.filter(pl.col("pair").is_in(list(C.BINANCE_OF)))
    # mechanics: absolute closure at 60 min equals R x |exc|; relative legs add up to the tau0 closure
    fin = np.isfinite(L["closure_60"].to_numpy())
    chk = np.abs(L["closure_60"].to_numpy()[fin] - (L["R"].to_numpy() * np.abs(L["exc_bp"].to_numpy()))[fin])
    f2 = np.isfinite(Lb["C_perp_rel_60"].to_numpy())
    chk2 = np.abs((Lb["C_perp_rel_60"] + Lb["C_spot_rel_60"] - Lb["closure_tau_60"]).to_numpy()[f2])
    primary = _seg(Lb, PRIMARY_COL, C.SEED, share_col=PRIMARY_COL)
    off = Lb.filter(pl.col("pair").is_in(list(C.OFF_TAPE)))
    on = Lb.filter(~pl.col("pair").is_in(list(C.OFF_TAPE)))
    arms = {
        "off_tape_pairs": _seg(off, PRIMARY_COL, C.SEED + 10, share_col=PRIMARY_COL),
        "on_tape_pairs": _seg(on, PRIMARY_COL, C.SEED + 20, share_col=PRIMARY_COL),
        "horizons": {h: _seg(Lb, f"C_perp_rel_{h}", C.SEED + 30 + h, share_col=f"C_perp_rel_{h}", closure_col=f"closure_tau_{h}") for h in (5, 15)},
        "absolute_from_t": _seg(L, "C_perp_60", C.SEED + 100, share_col="C_perp_60", closure_col="closure_60"),
        "absolute_from_t_horizons": {h: _seg(L, f"C_perp_{h}", C.SEED + 110 + h, share_col=f"C_perp_{h}", closure_col=f"closure_{h}") for h in (5, 15)},
        "absolute_tau": _seg(Lb, "C_perp_tau_60", C.SEED + 200, share_col="C_perp_tau_60"),
        "perp_rich": _seg(Lb.filter(pl.col("exc_bp") > 0), PRIMARY_COL, C.SEED + 300, share_col=PRIMARY_COL),
        "perp_cheap": _seg(Lb.filter(pl.col("exc_bp") < 0), PRIMARY_COL, C.SEED + 310, share_col=PRIMARY_COL),
        "day_clusters": _seg(Lb.with_columns(pl.col("day").cast(pl.Utf8).alias("dd")), PRIMARY_COL, C.SEED + 400, cluster="dd", share_col=PRIMARY_COL),
    }
    tb = pr["e_prices"]["tick_bound_pairs"]
    arms["excluding_tick_bound"] = _seg(Lb.filter(~pl.col("pair").is_in(tb)), PRIMARY_COL, C.SEED + 500, share_col=PRIMARY_COL)
    xa = L.filter(pl.col("pair") == "XAUTUSDT")
    arms["xaut_absolute"] = _seg(xa, "C_perp_60", C.SEED + 600, share_col="C_perp_60", closure_col="closure_60")
    # per-pair S persistence A -> B (pairs with >= 10 qualifying spikes per part)
    sc = {}
    for p in sorted(set(Lb["pair"].to_list())):
        q = Lb.filter(pl.col("pair") == p)
        s = {pp: C.perp_share(q.filter(pl.col("part") == pp)[PRIMARY_COL].to_numpy(), q.filter(pl.col("part") == pp)["closure_tau_60"].to_numpy()) for pp in ("A", "B")}
        sc[p] = {"A": s["A"]["S"], "B": s["B"]["S"], "nA": s["A"]["n"], "nB": s["B"]["n"],
                 "mean_A": float(q.filter(pl.col("part") == "A")[PRIMARY_COL].mean() or np.nan), "mean_B": float(q.filter(pl.col("part") == "B")[PRIMARY_COL].mean() or np.nan)}
    ok = [p for p in sc if sc[p]["A"] is not None and sc[p]["B"] is not None and sc[p]["nA"] >= 10 and sc[p]["nB"] >= 10]
    arms["per_pair_S"] = sc
    arms["per_pair_S_spearman"] = float(spearmanr([sc[p]["A"] for p in ok], [sc[p]["B"] for p in ok]).statistic) if len(ok) >= 5 else None
    arms["per_pair_S_n"] = len(ok)
    desc = {}
    for p in ("A", "B"):
        q = Lb.filter((pl.col("part") == p) & pl.col(PRIMARY_COL).is_finite())
        desc[p] = {"events": q.height, "pairs": q["pair"].n_unique(), "mean_closure_tau_60": float(q["closure_tau_60"].mean()),
                   "mean_C_spot_rel_60": float(q["C_spot_rel_60"].mean()), "mean_closure_pre_tau": float(q["closure_pre_tau"].mean()),
                   "mean_closure_60_from_t": float(q["closure_60"].mean())}
    out = {k: primary[k] for k in ("verdict", "segment_verdicts", "pass_", "contra", "decisive_p", "decisive_p_analytic")} | {
        "primary": primary, "arms": arms, "describe": desc,
        "mechanics": {"events": L.height, "events_with_binance": Lb.height, "max_abs_closure60_minus_R_exc_bp": float(chk.max()) if len(chk) else None,
                      "max_abs_rel_legs_minus_closure_bp": float(chk2.max()) if len(chk2) else None}}
    C.save("res_leg3s.json", out)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({"verdict": r["verdict"], "A": {k: r["primary"]["A"].get(k) for k in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "events", "share_S")},
                                 "B": {k: r["primary"]["B"].get(k) for k in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "events", "share_S")},
                                 "mechanics": r["mechanics"]}), indent=1))
