"""DBTFUND data: Deribit hourly interest prints from the lake, the 8h values built from them, the input files the frozen
FCAP-2 feature builder reads, and the two panels (FCAP-2 8h origins; READAUD 00:00 origins).

REP-FCAP-DBT reuses fcap.fcap2.perp_features / design / walk unchanged, with its inputs swapped (as repl.fcapbn does):
- funding file <ent>.parquet: ts = the 8h grid point T, rate = F8(T) (common.build_f8); fundr.data.r8_series then returns
  F8 itself (interval 8 h);
- bars file <ent>.parquet, funding-only (the registered F1-lite): one synthetic hourly row per hour (close 1.0, no OI) so
  the 4h grid covers every hour up to T_END. Constant close and missing OI make r24z, tsign and the OI terms constant, so
  the standardised logistic gives them no weight: the model is pct, in_side and dpct24 (Deribit has no OI in the lake and
  its 1h price bars end 2026-10-10, D-DBT-FUND-QA);
- the price arm (descriptive) uses the lake's Deribit perpetual 1h closes instead (grid ends with the bars).
REP-FREAD-DBT reuses readaud.fread.origins / origin_features / eligible / arm_values / test_median on the series (T, F8).
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from . import common as C

IN_FUND = C.OUT / "in" / "funding"
IN_BARS = C.OUT / "in" / "bars"           # synthetic (funding-only F1-lite)
IN_BARS_PX = C.OUT / "in" / "bars_px"     # Deribit perpetual 1h closes (price arm)
PERP = {"BTC": "BTC-PERPETUAL", "ETH": "ETH-PERPETUAL"}


def lake():
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    return lk


def funding_1h(ent: str, as_of=C.AS_OF, series: str = "perp_funding_1h", lk=None) -> tuple[np.ndarray, np.ndarray]:
    """(event_ts ms, value) of a Deribit hourly series, rows with known_ts < as_of, one row per event_ts (last kept)."""
    lk = lk or lake()
    d = lk.read_asof("alt_series", as_of, symbols=[ent], filters={"source": "deribit", "series_id": series}, columns=["event_ts", "value", "known_ts"])
    d = d.filter(pl.col("known_ts") < as_of).sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
    return d["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), d["value"].cast(pl.Float64).to_numpy()


def deribit_bars(ent: str, as_of=C.AS_OF, lk=None) -> pl.DataFrame:
    lk = lk or lake()
    b = lk.read_asof("bars", as_of, symbols=[PERP[ent]], filters={"venue": "deribit", "freq": "1h"}, columns=["event_ts", "close", "known_ts"])
    b = b.filter(pl.col("known_ts") < as_of).sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
    return b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("close").cast(pl.Float64))


def write_inputs(ent: str, T: np.ndarray, F: np.ndarray, t_end: int, fund_dir=IN_FUND, bars_dir=IN_BARS, px: pl.DataFrame | None = None,
                 px_dir=IN_BARS_PX) -> dict:
    """The frozen builder's two inputs for one coin (funding up to t_end; synthetic hourly bars whose 4h blocks close at
    every grid point up to t_end; optionally the Deribit closes)."""
    k = T <= t_end
    f = pl.DataFrame({"ts": T[k], "rate": F[k]})
    f.write_parquet(C.guard(fund_dir / f"{ent}.parquet"))
    h0 = int(T[0]) - 4 * C.H1
    hrs = np.arange(h0, t_end, C.H1, dtype=np.int64)
    b = pl.DataFrame({"ts": hrs, "close": np.ones(len(hrs)), "oi": pl.Series([None] * len(hrs), dtype=pl.Float64)})
    b.write_parquet(C.guard(bars_dir / f"{ent}.parquet"))
    out = {"funding_rows": f.height, "bar_rows": b.height, "first": C.iso(T[0]), "last": C.iso(T[k][-1])}
    if px is not None:
        p = px.filter(pl.col("ts") + C.H1 <= t_end).with_columns(pl.lit(None, dtype=pl.Float64).alias("oi"))
        p.write_parquet(C.guard(px_dir / f"{ent}.parquet"))
        out["px_rows"] = p.height
    return out


# ---------------------------------------------------------------------------------------------- FCAP-2 (frozen, patched)
def _patch(alt, by1h, refits, is_win, ho_win):
    from ai_trader.research.fcap import common as FCC
    from ai_trader.research.fcap import data as FD

    keep = (FD.ALTF, FD.BY1H, FCC.F2_REFITS, FCC.F2_IS, FCC.F2_HO)
    FD.ALTF, FD.BY1H = alt, by1h
    FCC.F2_REFITS, FCC.F2_IS, FCC.F2_HO = list(refits), tuple(is_win), tuple(ho_win)
    return keep


def _unpatch(keep) -> None:
    from ai_trader.research.fcap import common as FCC
    from ai_trader.research.fcap import data as FD

    FD.ALTF, FD.BY1H, FCC.F2_REFITS, FCC.F2_IS, FCC.F2_HO = keep


def fcap_panel(ents=C.ENTS, alt=IN_FUND, by1h=IN_BARS) -> pl.DataFrame:
    from ai_trader.research.fcap import fcap2 as F2

    keep = _patch(alt, by1h, C.REFITS, C.FCAP_IS, C.FCAP_HO)
    try:
        rows = []
        for e in ents:
            r = F2.perp_features(e)
            if r.height:
                rows.append(r)
            gc.collect()
    finally:
        _unpatch(keep)
    return pl.concat(rows).sort("t", "sym") if rows else pl.DataFrame()


def fcap_walk(P: pl.DataFrame, refits=C.REFITS, is_win=C.FCAP_IS, ho_win=C.FCAP_HO, pin_rule: bool = True) -> dict:
    from ai_trader.research.fcap import fcap2 as F2

    keep = _patch(IN_FUND, IN_BARS, refits, is_win, ho_win)
    try:
        return F2.walk(P, pin_rule)
    finally:
        _unpatch(keep)


def origin_d(P: pl.DataFrame, refits=C.REFITS, is_win=C.FCAP_IS, ho_win=C.FCAP_HO, by_sym: bool = False) -> pl.DataFrame:
    """Per-origin mean Brier gain d = Markov - model (both sides summed per coin-origin), recomputed with fcap2.walk's own
    refit logic (repl.fcapbn.origin_d's construction); its DM is checked against walk's. by_sym keeps one row per coin-origin."""
    import warnings

    from sklearn.linear_model import LogisticRegression

    from ai_trader.research.fcap import fcap2 as F2

    t = P["t"].to_numpy()
    seg = C.fcap_segment(t, is_win, ho_win)
    R = list(refits) + [ho_win[1] + 1]
    bm, bk = np.zeros(len(t)), np.zeros(len(t))
    ok_all = np.zeros(len(t), bool)
    for side in ("bottom", "top"):
        X, y = F2.design(P, side, True)
        cur = X[:, 1] > 0.5
        pm, pk = np.full(len(t), np.nan), np.full(len(t), np.nan)
        for r0, r1 in zip(R[:-1], R[1:], strict=True):
            tr = t + F2.HZ * 4 * C.H1 <= r0
            te = (t >= r0) & (t < r1) & (seg != "")
            if te.sum() == 0:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lr = LogisticRegression(C=1.0, max_iter=3000).fit((X[tr] - mu) / sd, y[tr])
            pm[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
            p1 = y[tr & cur].mean() if (tr & cur).any() else y[tr].mean()
            pk[te] = np.where(cur[te], p1, y[tr & ~cur].mean())
        ok = np.isfinite(pm)
        bm[ok] += (pm[ok] - y[ok]) ** 2
        bk[ok] += (pk[ok] - y[ok]) ** 2
        ok_all |= ok
    df = pl.DataFrame({"t": t[ok_all], "sym": P["sym"].to_numpy()[ok_all], "seg": seg[ok_all], "d": (bk - bm)[ok_all],
                       "bm": bm[ok_all], "bk": bk[ok_all]})
    if by_sym:
        return df.sort("t", "sym")
    return df.group_by("t").agg(pl.col("d").mean(), pl.col("seg").first()).sort("t")


# ---------------------------------------------------------------------------------------------- READAUD (frozen)
def fread_origins(series: dict[str, tuple[np.ndarray, np.ndarray]], seg_fn=C.fread_segment, counts_only: bool = False) -> tuple[pl.DataFrame | None, dict]:
    from ai_trader.research.readaud import fread as F

    rows = []
    cnt = {"origins": {"IS": 0, "HO": 0}, "extreme": {"IS": 0, "HO": 0}}
    for ent, (ts, r) in series.items():
        o = F.origins(ts)
        if not len(o):
            continue
        seg = seg_fn(ts[o])
        keep = seg != ""
        o, seg = o[keep], seg[keep]
        if not len(o):
            continue
        f = F.origin_features(ts, r, o, realised=not counts_only)
        ext = (f["pct"] >= F.DECILE_HI) | (f["pct"] <= F.DECILE_LO)
        for sg in ("IS", "HO"):
            m = seg == sg
            cnt["origins"][sg] += int(m.sum())
            cnt["extreme"][sg] += int((m & ext).sum())
        if counts_only:
            continue
        d = {"symbol": [ent] * len(o), "t": ts[o], "seg": list(seg)}
        d.update(f)
        rows.append(pl.DataFrame(d))
    return (pl.concat(rows, how="vertical_relaxed") if rows else None), cnt


def fread_test(el: pl.DataFrame, arm: str, seg: str) -> dict:
    """readaud.fread.test_median on one segment / arm, with repl2b.freadbn's week-sign companion and the lb95 / ub95 order
    statistics of the bootstrap medians (the same draws: readaud.common.boot_median, B 2,000, READAUD's seed)."""
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.repl2b.freadbn import week_sign_p

    y, g = F.arm_values(el.filter(pl.col("seg") == seg), arm)
    r = F.test_median(y, g)
    if len(y) >= 30:
        draws = RC.boot_median(y, g, B=F.B_BOOT)
        r["lb95"] = float(np.quantile(draws, 0.05, method="lower"))
        r["ub95"] = float(np.quantile(draws, 0.95, method="higher"))
        r["week_sign"] = week_sign_p(y, g, F.THR)
    return r
