"""IDEATION-12 exact checks (block IDEATION12-D in research/hypotheses.yaml, registered 942612d before any check ran).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name ideation12chk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ideation12.dchecks [rescale fundmark
        sweep sweeprule liqcov xvcoinc spotleg ctrflag latefeeds xsv4 deribitret]

Each check writes data/research/ideation12/<D-id>.json with result / bug / premise / rate / rate_text / fix_class / impact.
Read-only on every input; nothing live is written, no process is touched, the exchange is never called.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from . import common as C

ROOT = C.ROOT
R = ROOT / "data" / "research"
IS0, CUT, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")
BUDGET_PEG = 10.8e-4                       # stress.base_budget for a peg entry: maker 2.0 + peg slip 1.3 + taker 5.5 + slip 2.0 bp
LIQUID_TAKER_BP = 6.0                      # 5.5 taker + 0.5 bp (the ideation's liquid taker leg)
V1C_COINS = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
V1CP_COINS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ZECUSDT", "XRPUSDT", "HYPEUSDT")


def segs(idx) -> dict[str, np.ndarray]:
    idx = pd.DatetimeIndex(idx)
    return {"IS": np.asarray((idx >= IS0) & (idx < CUT)), "HO": np.asarray((idx >= CUT) & (idx <= END))}


def den_frac(e: np.ndarray, s: np.ndarray) -> np.ndarray:
    """R unit as a fraction of the entry notional: (|entry - stop| + entry x 10.8 bp) / entry."""
    return (np.abs(e - s) + e * BUDGET_PEG) / e


def er_fund() -> pl.DataFrame:
    return pl.read_parquet(R / "v1ccost" / "er_fund.parquet")


# ================================================================================================ book exposures
def vol_lev(W: pd.DataFrame, kinds: pd.Series) -> pd.DataFrame:
    """bookx.book.vol_scale's leverage (TGT / floored trailing sd, lagged one day), returned instead of applied."""
    from ai_trader.research.bookx import book as B

    out = {}
    for k, win in B.WIN.items():
        cols = kinds.index[kinds == k]
        if len(cols) == 0:
            continue
        X = W[cols]
        s = X.rolling(win, min_periods=win // 2).std().shift(1)
        med = s.expanding(min_periods=1).median()
        allv = X.expanding(min_periods=win // 2).std().shift(1)
        sf = np.fmax(np.fmax(s, 0.25 * med), 0.5 * allv.fillna(0.0))
        lev = B.TGT / sf.where(sf > 0)
        out.update({c: lev[c] for c in cols})
    return pd.DataFrame(out)[W.columns]


def books() -> dict:
    """v1c (bookv1.v1c.books('v1b')) and the v1c' backtest replica (forward_prime.compose_prime on the stored streams), with
    each stream's book exposure X_i(d) = e_k L_k w_ik lev_i(d)."""
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookv1 import forward_prime as FP
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookv1 import v1c as V1C
    from ai_trader.research.bookx import book as B
    from ai_trader.research.bookx import streams as ST

    bk = V1C.books("v1b")
    stored = pd.read_parquet(R / "bookv1" / "book_daily_v1c.parquet")
    col = "v1c"
    s1 = stored[col] if col in stored.columns else stored.iloc[:, 0]
    j = pd.concat([bk["v1c"], s1], axis=1, join="inner").dropna()
    chk_v1c = float(np.max(np.abs(j.iloc[:, 0] - j.iloc[:, 1]))) if len(j) else None
    Wall, meta = ST.load()
    sids_p = [FP.sid(c) for c in V1CP_COINS if FP.sid(c) in Wall.columns] + [SP.FUT]
    Wp = Wall[sids_p].loc[:BT.END]
    Vp = B.vol_scale(Wp, B.kind_of(meta.loc[sids_p]))
    bkp = FP.compose_prime(Vp)
    W, V, meta1 = BT.load_v()
    levs = vol_lev(W, B.kind_of(meta1))
    levp = vol_lev(Wp, B.kind_of(meta.loc[sids_p]))
    # check: lev x W == V wherever W is finite
    m = np.isfinite(W.to_numpy())
    lev_chk = float(np.nanmax(np.abs((levs.to_numpy() * W.to_numpy() - V.to_numpy())[m]))) if m.any() else None
    cl = SP.clusters("v1")
    out = {"v1c": {"book": bk["v1c"], "X": {}, "check_v1c_vs_stored": chk_v1c, "lev_check": lev_chk},
           "v1cp": {"book": bkp["v1cp"], "X": {}, "missing_slots": [c for c in V1CP_COINS if FP.sid(c) not in Wall.columns]}}
    for s, w in cl[SP.CRYPTO].items():
        out["v1c"]["X"][s] = bk["e_CRYPTO"] * bk["L_CRYPTO"] * w * levs[s].reindex(bk.index)
    out["v1c"]["X"][SP.FUT] = bk["e_FUT"] * bk["L_FUT"] * levs[SP.FUT].reindex(bk.index)
    for c in V1CP_COINS:
        s = FP.sid(c)
        if s in levp.columns:
            out["v1cp"]["X"][s] = bkp["e_CRYPTO"] * bkp["L_CRYPTO"] * (1.0 / FP.N_SLOTS) * levp[s].reindex(bkp.index)
    out["v1cp"]["X"][SP.FUT] = bkp["e_FUT"] * bkp["L_FUT"] * levp[SP.FUT].reindex(bkp.index)
    return out


def _day_index(t_ms) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(t_ms, np.int64) // C.DAY * C.DAY, unit="ms")


def costaud_taker_slip() -> dict[str, float]:
    import glob

    out = {}
    for f in glob.glob(str(R / "costaud" / "meas" / "full" / "taker" / "*.parquet")):
        d = pl.read_parquet(f, columns=["symbol", "slip"]).filter(pl.col("slip").is_finite())
        if d.height:
            out[str(d["symbol"][0])] = float(d["slip"].mean())
    return out


def _seg_summary(book: pd.Series, drag: pd.Series) -> dict:
    from ai_trader.research.bookx import book as B

    out = {}
    for k, msk in segs(book.index).items():
        b = book[msk].fillna(0.0)
        d = drag.reindex(b.index).fillna(0.0)
        out[k] = {"days": int(msk.sum()), "annual_drag_pct": float(d.mean() * 365 * 100), "sharpe_booked": B.sharpe(b.to_numpy()),
                  "sharpe_net": B.sharpe((b - d).to_numpy()), "annual_return_pct": float(b.mean() * 365 * 100)}
        out[k]["sharpe_change"] = out[k]["sharpe_net"] - out[k]["sharpe_booked"]
    return out


def d_v1c_rescale() -> dict:
    from ai_trader.research.bookv1 import spec as SP

    BK = books()
    tr = pl.read_parquet(R / "pktaud" / "er_trades.parquet").filter(pl.col("spec") == "A")
    slip = costaud_taker_slip()
    res = {"id": "D-V1C-RESCALE", "result": "descriptive", "bug": False, "checks": {"v1c_vs_stored_max_abs": BK["v1c"]["check_v1c_vs_stored"],
                                                                                  "lev_x_W_minus_V_max_abs": BK["v1c"]["lev_check"]},
           "v1cp_missing_slots": BK["v1cp"]["missing_slots"], "books": {}}
    if BK["v1c"]["check_v1c_vs_stored"] is None or BK["v1c"]["check_v1c_vs_stored"] > 1e-12:
        res.update(result="mismatch", rate=None, rate_text="composed v1c differs from book_daily_v1c.parquet", fix_class=None)
        C.save("D-V1C-RESCALE.json", res)
        return res
    tot_legs, tot_resized = 0, 0
    for name, coins in (("v1c", V1C_COINS), ("v1cp", V1CP_COINS)):
        bk = BK[name]
        idx = bk["book"].index
        drag_a = pd.Series(0.0, index=idx)
        drag_b = pd.Series(0.0, index=idx)
        turn = pd.Series(0.0, index=idx)
        per_coin = {}
        for c in coins:
            s = f"WS16|spec_a|{c}"
            if s not in bk["X"]:
                continue
            X = bk["X"][s].fillna(0.0)
            dX = X.diff().abs().fillna(0.0)
            t = tr.filter(pl.col("symbol") == c)
            legs = t.height
            resized = 0
            ta = np.zeros(len(idx))
            day_ms = pd.DatetimeIndex(idx).values.astype("datetime64[ms]").astype(np.int64)
            for e, st, xm, ex in zip(t["entry_ms"].to_numpy(), t["stop"].to_numpy(), t["exit_ms"].to_numpy(), t["entry"].to_numpy(), strict=True):
                n = 1.0 / den_frac(np.array([ex]), np.array([st]))[0]
                a = np.searchsorted(day_ms, e, "right")       # first day boundary strictly after the entry
                b = np.searchsorted(day_ms, xm, "left")       # boundaries strictly before the exit
                if b > a:
                    ta[a:b] += n * dX.to_numpy()[a:b]
                    resized += int(np.any(dX.to_numpy()[a:b] > 0))
            leg_b = (5.5 + slip.get(c, np.nan)) if np.isfinite(slip.get(c, np.nan)) else np.nan
            drag_a += pd.Series(ta * LIQUID_TAKER_BP / 1e4, index=idx)
            drag_b += pd.Series(ta * (leg_b if np.isfinite(leg_b) else LIQUID_TAKER_BP) / 1e4, index=idx)
            turn += pd.Series(ta, index=idx)
            per_coin[c] = {"legs": legs, "legs_resized": resized, "taker_leg_b_bp": leg_b,
                           "turnover_IS_per_year": float(ta[segs(idx)["IS"]].sum() / max(segs(idx)["IS"].sum() / 365, 1e-9)),
                           "turnover_HO_per_year": float(ta[segs(idx)["HO"]].sum() / max(segs(idx)["HO"].sum() / 365, 1e-9))}
            tot_legs += legs
            tot_resized += resized
        rel = {}
        for s, X in bk["X"].items():
            if s.startswith("WS16"):
                continue
            Xf = X.fillna(0.0)
            for k, msk in segs(idx).items():
                xs = Xf[msk]
                rel.setdefault(s, {})[k] = {"sum_abs_dX_per_year_over_mean_X": float(xs.diff().abs().sum() / max(abs(xs.mean()), 1e-12) / max(msk.sum() / 365, 1e-9))}
        res["books"][name] = {"leg_a_6bp": _seg_summary(bk["book"], drag_a), "leg_b_measured": _seg_summary(bk["book"], drag_b),
                              "ws16_capital_turnover": {k: float(turn[m].sum() / max(m.sum() / 365, 1e-9)) for k, m in segs(idx).items()},
                              "per_coin": per_coin, "not_costed_relative_turnover": rel}
    worst = max(res["books"][b]["leg_b_measured"][k]["annual_drag_pct"] for b in res["books"] for k in ("IS", "HO"))
    res.update(rate=tot_resized / max(tot_legs, 1), rate_text=f"{tot_resized} / {tot_legs} WS16 spec A legs resized at least once (v1c + v1c')",
               max_annual_drag_pct_leg_b=worst, fix_class="user-decision" if worst > 0.5 else None,
               impact="rebalance band only if the drag exceeds 0.5 % a year" + (" (exceeded)" if worst > 0.5 else " (not exceeded)"))
    C.save("D-V1C-RESCALE.json", res)
    return res


def d_v1c_fundmark() -> dict:
    from ai_trader.research.v1ccost import common as VC
    from ai_trader.research.v1ccost import fund as FU

    BK = books()
    t = er_fund().filter(pl.col("spec") == "A")
    t = t.with_columns((pl.col("F_R") - pl.col("F_R_entrypx")).alias("dF_R"))
    out = {"id": "D-V1C-FUNDMARK", "result": "descriptive", "bug": False, "per_trade": {}, "books": {}}
    for k in ("IS", "HO"):
        q = t.filter(pl.col("seg") == k)
        out["per_trade"][k] = {"n": q.height, "mean_dF_R": float(q["dF_R"].mean()),
                               "mean_dF_R_long": float(q.filter(pl.col("side") == 1)["dF_R"].mean()),
                               "mean_dF_R_short": float(q.filter(pl.col("side") == -1)["dF_R"].mean()),
                               "mean_F_R": float(q["F_R"].mean()), "mean_F_R_entrypx": float(q["F_R_entrypx"].mean())}
    worst = 0.0
    for name, coins in (("v1c", V1C_COINS), ("v1cp", V1CP_COINS)):
        bk = BK[name]
        idx = bk["book"].index
        d = pd.Series(0.0, index=idx)
        n_tr = 0
        for c in coins:
            s = f"WS16|spec_a|{c}"
            if s not in bk["X"]:
                continue
            q = t.filter(pl.col("symbol") == c)
            n_tr += q.height
            X = bk["X"][s].fillna(0.0)
            xd = _day_index(q["exit_ms"].to_numpy())
            xv = X.reindex(xd).fillna(0.0).to_numpy()
            add = pd.Series(-xv * q["dF_R"].to_numpy(), index=xd).groupby(level=0).sum()
            d = d.add(add.reindex(idx).fillna(0.0), fill_value=0.0)
        summ = _seg_summary(bk["book"], -d)        # -d = drag (a positive drag lowers the book)
        out["books"][name] = {"trades": n_tr, "annual_change_pct": {k: -summ[k]["annual_drag_pct"] for k in summ}, "segments": summ}
        worst = max(worst, max(abs(summ[k]["annual_drag_pct"]) for k in summ))
    # settlement window difference: settlements exactly at a stop exit's exit_ms (AUD-ER-FUND excludes them; the books include them)
    syms = sorted(set(V1C_COINS) | set(V1CP_COINS))
    tw = t.filter(pl.col("symbol").is_in(syms))
    nd = 0
    for c in syms:
        q = tw.filter((pl.col("symbol") == c) & (pl.col("why") == "stop"))
        if q.height == 0:
            continue
        f = FU.funding_table([c], C.AS_OF_DT)
        ts = set(f["t"].to_list())
        nd += sum(1 for x, w in zip(q["exit_ms"].to_list(), q["why"].to_list(), strict=True) if x in ts and VC.window_end(x, w) != x)
    big = int((t["dF_R"].abs() > 0.005).sum())
    out.update(window_differs_settlements=nd, rate=big / max(t.height, 1), rate_text=f"{big} / {t.height} spec A trades with |dF_R| > 0.005 R",
               max_abs_annual_change_pct=worst, fix_class="user-decision" if worst > 0.25 else None,
               impact="disclosure for the Fc / FcP reads" + (" (above 0.25 % a year)" if worst > 0.25 else " not needed (below 0.25 % a year)"))
    C.save("D-V1C-FUNDMARK.json", out)
    return out


SWEEP_BP = {"liquid": (0.60, 0.74), "mid": (0.44, 1.09), "illiquid": (0.50, 0.84)}    # per average fill, Part A / Part B (EXECCOST)
LAG_BP = (0.43, 0.46)                                                                 # AUD-PEGT at the recorded posting time, A / B


def d_v1c_sweep() -> dict:
    BK = books()
    t = er_fund()
    nf = 1.0 / den_frac(t["entry"].to_numpy(), t["stop"].to_numpy())
    tiers = t["tier"].to_list()
    out = {"id": "D-V1C-SWEEP", "result": "descriptive", "bug": False, "arms": {}}
    for arm, j in (("partB_primary", 1), ("partA_arm", 0)):
        sw = np.array([SWEEP_BP.get(x, SWEEP_BP["illiquid"])[j] for x in tiers])
        dR = -(sw + LAG_BP[j]) / 1e4 * nf
        tt = t.with_columns(pl.Series("dR", dR))
        a = {}
        for k in ("IS", "HO"):
            q = tt.filter(pl.col("seg") == k)
            a[k] = {"n": q.height, "mean_dR": float(q["dR"].mean()), "mean_R": float(q["R"].mean()),
                    "share_of_mean_R": float(q["dR"].mean() / q["R"].mean()) if q["R"].mean() else None,
                    "by_spec": {s: float(q.filter(pl.col("spec") == s)["dR"].mean()) for s in ("A", "B")}}
        bks = {}
        for name, coins in (("v1c", V1C_COINS), ("v1cp", V1CP_COINS)):
            bk = BK[name]
            idx = bk["book"].index
            d = pd.Series(0.0, index=idx)
            for c in coins:
                s = f"WS16|spec_a|{c}"
                if s not in bk["X"]:
                    continue
                q = tt.filter((pl.col("symbol") == c) & (pl.col("spec") == "A"))
                ed = _day_index(q["entry_ms"].to_numpy())
                xv = bk["X"][s].fillna(0.0).reindex(ed).fillna(0.0).to_numpy()
                d = d.add(pd.Series(xv * q["dR"].to_numpy(), index=ed).groupby(level=0).sum().reindex(idx).fillna(0.0), fill_value=0.0)
            summ = _seg_summary(bk["book"], -d)
            bks[name] = {k: -summ[k]["annual_drag_pct"] for k in summ}
        a["book_annual_change_pct"] = bks
        out["arms"][arm] = a
        if arm == "partB_primary":
            big = int((np.abs(dR) > 0.005).sum())
            worst = max(abs(a[k]["mean_dR"]) for k in ("IS", "HO"))
            out.update(rate=big / len(dR), rate_text=f"{big} / {len(dR)} WS16 trades with |dR| > 0.005 R (Part B costs)", max_abs_mean_dR=worst,
                       fix_class="user-decision" if worst > 0.01 else None)
    out["impact"] = "book disclosure only if the mean |dR| exceeds 0.01 R" + (" (exceeded)" if out["fix_class"] else " (not exceeded)")
    C.save("D-V1C-SWEEP.json", out)
    return out


# ================================================================================================ D-SWEEP-RULE
SR_DAYS = ("2026-11-18", "2026-12-09", "2026-12-16")
SR_CLASSES = ("liquid", "mid", "illiquid", "tradfi_stock_etf")


def _cls_expr():
    return (pl.when((pl.col("cls") == "tradfi") & pl.col("stype").is_in(["stock", "ETF"])).then(pl.lit("tradfi_stock_etf"))
            .when((pl.col("cls") == "crypto") & (pl.col("tier") == 0)).then(pl.lit("liquid"))
            .when((pl.col("cls") == "crypto") & (pl.col("tier") == 1)).then(pl.lit("mid"))
            .when((pl.col("cls") == "crypto") & (pl.col("tier") == 2)).then(pl.lit("illiquid")).otherwise(pl.lit(None)).alias("klass"))


def peg_rule(a: dict, dec: np.ndarray, tick: np.ndarray, touch: bool, W: int = 300) -> dict:
    """execcost.common.peg_sim's window and limit logic (skip 0, W 300), fill rule switchable: queue-safe (strictly through)
    or touch (at or through). Returns per side stacked: i, side, filled, w, lim, f (local indices)."""
    from ai_trader.research.costaud import common as CC

    n = len(a["mid"])
    ok = dec + W + 3 < n
    dec, tick = dec[ok], tick[ok]
    I0 = dec[:, None] + 1 + np.arange(W)[None, :]
    cov = a["present"][I0].mean(axis=1)
    keep = (cov >= 0.8) & np.isfinite(tick) & (tick > 0)
    dec, tick = dec[keep], tick[keep]
    I = dec[:, None] + 1 + np.arange(W)[None, :]
    Ic = np.minimum(I, n - 1)
    out = {k: [] for k in ("i", "side", "filled", "w", "lim", "f")}
    for side in (1, -1):
        prev = Ic - 1
        b, s_ = CC.touch_arrays(a["mid"][prev], a["spread_bps"][prev], tick[:, None])
        lim = b if side > 0 else s_
        pu = a["usable"][prev] & (I < n)
        x = a["low"][Ic] if side > 0 else a["high"][Ic]
        eps = tick[:, None] * 1e-6
        with np.errstate(invalid="ignore"):
            if touch:
                hit = pu & np.isfinite(x) & ((x <= lim + eps) if side > 0 else (x >= lim - eps))
            else:
                hit = pu & np.isfinite(x) & ((x < lim - eps) if side > 0 else (x > lim + eps))
        filled = hit.any(axis=1)
        w = np.where(filled, hit.argmax(axis=1), -1)
        out["i"].append(dec)
        out["side"].append(np.full(len(dec), side, np.int8))
        out["filled"].append(filled)
        out["w"].append(w.astype(np.int32))
        out["lim"].append(np.where(filled, lim[np.arange(len(dec)), np.maximum(w, 0)], np.nan))
        out["f"].append(np.where(filled, dec + 1 + np.maximum(w, 0), -1))
    return {k: np.concatenate(v) for k, v in out.items()}


def sweep_picks() -> list[dict]:
    """The registered symbol-days: per fixed day and class, the lower-median symbol by filled peg rows (ties alphabetical)."""
    PF = pl.scan_parquet(R / "execcost" / "peg_flags.parquet").with_columns(_cls_expr())
    picks = []
    for dstr in SR_DAYS:
        dnum = int(datetime.fromisoformat(dstr).replace(tzinfo=UTC).timestamp() // 86400)
        cnt = (PF.filter((pl.col("day") == dnum) & pl.col("filled") & pl.col("klass").is_not_null())
               .group_by("klass", "symbol").agg(pl.len().alias("n")).collect())
        for k in SR_CLASSES:
            g = cnt.filter(pl.col("klass") == k).sort(["n", "symbol"])
            if g.height == 0:
                continue
            j = (g.height - 1) // 2
            picks.append({"day": dstr, "dnum": dnum, "klass": k, "symbol": g["symbol"][j], "filled_rows": int(g["n"][j]), "symbols_in_class": g.height})
    return picks


def sweep_pick(k: int) -> dict:
    """One registered symbol-day in its own process (memory): rows to sweeprule/rows_<k>.parquet, reproduction to repro_<k>.json."""
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.execcost import common as EC

    PF = pl.scan_parquet(R / "execcost" / "peg_flags.parquet").with_columns(_cls_expr())
    day0 = C.ms(CC.DAY0)
    picks = [sweep_picks()[k]]
    inst_lf = pl.scan_parquet(M.INSTR).filter(pl.col("category") == "linear")
    EV = pl.scan_parquet(R / "execcost" / "events_peg_symbols.parquet")
    PX = pl.scan_parquet(R / "execcost" / "pegx.parquet")
    rows, repro = [], []
    for pk in picks:
        sym, dstr = pk["symbol"], pk["day"]
        d0 = datetime.fromisoformat(dstr).replace(tzinfo=UTC)
        st0 = d0 - timedelta(hours=1)                  # the 00:00 decision's candle sits in the previous day's file
        files = [CC.C3 / f"{(d0 - timedelta(days=1)).date().isoformat()}.parquet", CC.C3 / f"{dstr}.parquet",
                 CC.C3 / f"{(d0 + timedelta(days=1)).date().isoformat()}.parquet"]
        files = [f for f in files if f.is_file()]
        d = M.load_sym(sym, start=st0, end=d0 + timedelta(days=1, hours=1), files=files)
        if d.height == 0:
            repro.append({**pk, "ok": False, "why": "no c3 rows"})
            continue
        a = M.arrays(d)
        del d
        off = (C.ms(st0) - day0) // CC.S3
        inst = (inst_lf.filter(pl.col("symbol") == sym).select("symbol", "symbol_type", "tick_size", "known_ts").collect()
                .with_columns(pl.col("known_ts").dt.epoch("ms").alias("k_ms")).sort("k_ms"))
        _, tick = M.sym_meta(inst, sym, a["ms"])
        C.log("sweeprule", sym, dstr, pk["klass"], len(a["mid"]))
        pf = PF.filter((pl.col("symbol") == sym) & (pl.col("day") == pk["dnum"])).select("i", "side", "filled", "w", "f").collect()
        dec = np.unique(pf["i"].to_numpy() - off)
        dec = dec[(dec >= 0)]
        ev = EV.filter(pl.col("symbol") == sym).select("g", "sign").collect().sort("g")
        evg, evs = ev["g"].to_numpy().astype(np.int64), ev["sign"].to_numpy()
        px = PX.filter((pl.col("symbol") == sym) & pl.col("i").is_in((dec + off).tolist())).select("i", "side", "mark60").collect()
        for rule in ("queue", "touch"):
            P = peg_rule(a, dec, tick[dec], touch=(rule == "touch"))
            gi = P["i"] + off
            gf = np.where(P["f"] >= 0, P["f"] + off, -1)
            jf = np.where(P["f"] >= 0, P["f"] + 20, 0)
            okm = (P["f"] >= 0) & (jf < len(a["mid"]))
            jfc = np.minimum(jf, len(a["mid"]) - 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                mk = np.where(okm & a["usable"][jfc], P["side"] * 1e4 * np.log(a["mid"][jfc] / P["lim"]), np.nan)
            an = EC.annotate(evg, evs, gi, P["side"], gf)
            df = pl.DataFrame({"symbol": sym, "day": dstr, "klass": pk["klass"], "rule": rule, "i": gi, "side": P["side"], "filled": P["filled"],
                               "w": P["w"], "f": gf, "mark60": mk, "adv": an["fill_adv"]})
            rows.append(df)
            if rule == "queue":
                j = df.join(pf.with_columns(pl.col("side").cast(pl.Int8)), on=["i", "side"], how="inner", suffix="_pf")
                jm = df.join(px.with_columns(pl.col("side").cast(pl.Int8)), on=["i", "side"], how="inner")
                mdiff = (jm["mark60"] - jm["mark60_right"]).abs() if jm.height else pl.Series([], dtype=pl.Float64)
                mdiff = mdiff.filter(mdiff.is_not_nan()) if len(mdiff) else mdiff
                repro.append({**pk, "rows_sim": df.height, "rows_flags": pf.height, "joined": j.height,
                              "filled_equal": bool((j["filled"] == j["filled_pf"]).all()) if j.height else False,
                              "w_equal": bool((j["w"] == j["w_pf"]).all()) if j.height else False,
                              "mark60_max_abs_diff_vs_pegx": float(mdiff.max()) if len(mdiff) else None,
                              "ok": bool(j.height == pf.height == df.height and (j["filled"] == j["filled_pf"]).all() and (j["w"] == j["w_pf"]).all())})
        del a
        gc.collect()
    if rows:
        pl.concat(rows).write_parquet(C.guard(C.OUT / "sweeprule" / f"rows_{k}.parquet"))
    C.save(f"sweeprule/repro_{k}.json", repro)
    return {"k": k, "repro": repro}


def d_sweep_rule() -> dict:
    from ai_trader.research.execcost import common as EC

    picks = sweep_picks()
    repro, rows = [], []
    for k in range(len(picks)):
        repro += C.load(f"sweeprule/repro_{k}.json")
        f = C.OUT / "sweeprule" / f"rows_{k}.parquet"
        if f.is_file():
            rows.append(pl.read_parquet(f))
    D = pl.concat(rows)
    D.write_parquet(C.guard(C.OUT / "sweeprule_rows.parquet"))
    rep_ok = all(r.get("ok") for r in repro)

    def summ(q: pl.DataFrame) -> dict:
        f = q.filter(pl.col("filled"))
        share = float(f["adv"].mean()) if f.height else None
        fm = f.filter(pl.col("mark60").is_finite())
        s, h, na, no = EC.within_parts(fm["mark60"].to_numpy(), fm["adv"].to_numpy(), (fm["symbol"] + "|" + fm["day"]).to_numpy())
        Dv = float(s.sum() / h.sum()) if h.sum() > 0 else None
        return {"decisions": q.height, "fills": f.height, "fill_rate": f.height / max(q.height, 1), "sweep_share": share, "D_bp": Dv,
                "per_fill_cost_bp": (share * Dv) if (share is not None and Dv is not None) else None, "clusters": len(h),
                "mean_mark60_adv": float(fm.filter(pl.col("adv"))["mark60"].mean()) if fm.filter(pl.col("adv")).height else None,
                "mean_mark60_other": float(fm.filter(~pl.col("adv"))["mark60"].mean()) if fm.filter(~pl.col("adv")).height else None}

    res = {"id": "D-SWEEP-RULE", "picks": picks, "reproduction": repro, "rules": {}, "registered_symbol_days": 12, "symbol_days_run": len(picks),
           "note": "2026-11-18 has no tiered crypto peg rows in execcost peg_flags (only TradFi): 9 symbol-days, no substitution"}
    for rule in ("queue", "touch"):
        q = D.filter(pl.col("rule") == rule)
        res["rules"][rule] = {"pooled": summ(q), **{k: summ(q.filter(pl.col("klass") == k)) for k in SR_CLASSES}}
    Q = D.filter(pl.col("rule") == "queue").select("symbol", "day", "i", "side", pl.col("filled").alias("fq"))
    T = D.filter(pl.col("rule") == "touch").join(Q, on=["symbol", "day", "i", "side"], how="left")
    to = T.filter(pl.col("filled") & ~pl.col("fq").fill_null(False))
    res["touch_only"] = {"fills": to.height, "share_of_touch_fills": to.height / max(T.filter(pl.col("filled")).height, 1),
                         "sweep_share": float(to["adv"].mean()) if to.height else None,
                         "mean_mark60": float(to.filter(pl.col("mark60").is_finite())["mark60"].mean()) if to.height else None}
    pq_, pt_ = res["rules"]["queue"]["pooled"]["per_fill_cost_bp"], res["rules"]["touch"]["pooled"]["per_fill_cost_bp"]
    conf = pq_ is not None and pt_ is not None and np.sign(pq_) == np.sign(pt_) and abs(pt_) >= 0.5 * abs(pq_)
    res.update(result="descriptive" if rep_ok else "mismatch", bug=False, premise=("confirmed" if conf else "moved") if rep_ok else None,
               rate=res["touch_only"]["share_of_touch_fills"], rate_text=f"{to.height} / {T.filter(pl.col('filled')).height} touch fills are touch-only",
               fix_class=None, impact="SWEEP premise: per-fill term sizing")
    C.save("D-SWEEP-RULE.json", res)
    return res


# ================================================================================================ D-LIQ-COV-PEG
def d_liq_cov_peg() -> dict:
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.liqcost import common as LC
    from ai_trader.research.liqcost import data as LD

    day0 = C.ms(CC.DAY0)
    P = (pl.scan_parquet(R / "execcost" / "peg_flags.parquet").filter(pl.col("filled")).with_columns(_cls_expr())
         .select("symbol", "f", "part", "klass").collect())
    P = P.with_columns(((day0 + 3000 * pl.col("f")) // C.MIN).alias("minute"))
    hours = LD.covered_hours(LD.liq_prints())
    hs = np.array(sorted(set(int(h) for h in hours)), np.int64)
    t0, t1 = LC.LIQ_START // C.MIN, LC.AS_OF // C.MIN
    slim = pl.scan_parquet(LC.LIQGATE / "flow1m_slim.parquet")
    z = np.load(R / "infraud" / "masks.npz")
    nm = 74_880
    live = np.unpackbits(z["live"])[:nm].astype(bool)
    upl = np.unpackbits(z["up_linear"])[:nm].astype(bool)
    i0 = C.ms(datetime(2026, 11, 7, tzinfo=UTC)) // C.MIN
    lab, inf = [], []
    for (sym,), g in P.group_by(["symbol"], maintain_order=True):
        mm = g["minute"].to_numpy().astype(np.int64)
        fm = (slim.filter((pl.col("symbol") == sym) & pl.col("close").is_not_null() & (pl.col("close") > 0) & (pl.col("minute") >= t0) & (pl.col("minute") < t1))
              .select("minute").collect()["minute"].to_numpy().astype(np.int64))
        cov = np.sort(fm[np.isin(fm * C.MIN // C.H1 * C.H1, hs)]) if len(fm) else np.zeros(0, np.int64)
        inside = (mm >= t0) & (mm < t1)
        c = np.isin(mm, cov)
        lab.append(pl.DataFrame({"symbol": sym, "part": g["part"], "klass": g["klass"], "label": np.where(~inside, "outside", np.where(c, "covered", "uncovered"))}))
        k = mm - i0
        okk = (k >= 0) & (k < nm)
        v = np.zeros(len(mm), bool)
        v[okk] = live[k[okk]] & upl[k[okk]]
        inf.append(v)
    L = pl.concat(lab).with_columns(pl.Series("infraud_up", np.concatenate(inf)))

    def sh(q):
        ins = q.filter(pl.col("label") != "outside")
        return {"fills": q.height, "outside_window": int((q["label"] == "outside").sum()), "inside": ins.height,
                "covered": int((ins["label"] == "covered").sum()), "covered_share": float((ins["label"] == "covered").mean()) if ins.height else None,
                "infraud_up_share": float(q["infraud_up"].mean()) if q.height else None}

    res = {"id": "D-LIQ-COV-PEG", "pooled": sh(L), "by_part": {p: sh(L.filter(pl.col("part") == p)) for p in sorted(L["part"].unique().to_list())},
           "by_class": {k: sh(L.filter(pl.col("klass") == k)) for k in SR_CLASSES},
           "by_part_class": {f"{p}|{k}": sh(L.filter((pl.col("part") == p) & (pl.col("klass") == k))) for p in sorted(L["part"].unique().to_list()) for k in SR_CLASSES},
           "covered_hours": len(hs)}
    ins = L.filter(pl.col("label") != "outside")
    unc = int((ins["label"] == "uncovered").sum())
    conf = all((v["covered_share"] or 0) >= 0.70 for v in res["by_part"].values())
    res.update(result="descriptive", bug=False, premise="confirmed" if conf else "moved", rate=unc / max(ins.height, 1),
               rate_text=f"{unc} / {ins.height} fills inside the liquidation window are in uncovered minutes", fix_class=None,
               impact="MEC-SWEEP-LIQ coverage")
    C.save("D-LIQ-COV-PEG.json", res)
    return res


# ================================================================================================ D-XV-COINC
def session_intents() -> list[dict]:
    out = []
    for d in sorted((ROOT / "data" / "sessions").glob("S2026*")):
        f = d / "intents.jsonl"
        if not f.is_file():
            continue
        dec_ms = None
        sub = d / "submitted.json"
        if sub.is_file():
            try:
                u = json.loads(sub.read_text(encoding="utf-8"))
                if u.get("decided_at"):
                    dec_ms = int(datetime.fromisoformat(str(u["decided_at"]).replace("Z", "+00:00")).timestamp() * 1000)
            except (json.JSONDecodeError, ValueError, OSError):
                pass
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(r, dict) or not r.get("symbol") or r.get("side") not in ("long", "short", "buy", "sell"):
                continue
            side = 1 if r["side"] in ("long", "buy") else -1
            g = (r.get("gate") or {}).get("decision")
            out.append({"session": d.name, "symbol": r["symbol"], "side": side, "t": dec_ms if dec_ms is not None else r.get("ts_ms"),
                        "t_src": "decided_at" if dec_ms is not None else "ts_ms", "gate": g})
    return out


def d_xv_coinc() -> dict:
    from ai_trader.research.microrep import common as MC

    L = pl.read_parquet(R / "xvbasis" / "leg_events.parquet", columns=["venue", "coin", "ms", "exc_bp", "C_by_rel_60"])
    t0, t1 = C.ms(MC.XV_START), C.ms(MC.XV_END)
    sets = {}
    rows = []
    for coin in MC.COINS:
        f = R / "costaud" / "meas" / "full" / "taker" / f"{coin}USDT.parquet"
        if f.is_file():
            t = pl.read_parquet(f, columns=["t"])["t"].to_numpy().astype(np.int64)
            t = t[(t >= t0) & (t < t1)]
            for s in (1, -1):
                rows.append(pl.DataFrame({"set": "a_costaud_taker", "coin": coin, "side": np.full(len(t), s, np.int8), "t": t}))
    tr = pl.read_parquet(R / "pktaud" / "er_trades.parquet", columns=["symbol", "side", "entry_ms"])
    for coin in MC.COINS:
        q = tr.filter((pl.col("symbol") == f"{coin}USDT") & (pl.col("entry_ms") >= t0) & (pl.col("entry_ms") < t1))
        if q.height:
            rows.append(pl.DataFrame({"set": "b_ws16_entries", "coin": coin, "side": q["side"].cast(pl.Int8), "t": q["entry_ms"].cast(pl.Int64)}))
    si = session_intents()
    sset = {f"{c}USDT": c for c in MC.COINS}
    si_in = [r for r in si if r["symbol"] in sset and r["t"] is not None and t0 <= int(r["t"]) < t1]
    for gate_arm in ("all", "pass"):
        q = [r for r in si_in if gate_arm == "all" or r["gate"] == "pass"]
        if q:
            rows.append(pl.DataFrame({"set": f"c_ai_intents_{gate_arm}", "coin": [sset[r["symbol"]] for r in q], "side": np.array([r["side"] for r in q], np.int8),
                                      "t": np.array([int(r["t"]) for r in q], np.int64)}))
    Dc = pl.concat(rows)
    out = {"id": "D-XV-COINC", "window": [C.iso(t0), C.iso(t1)], "sets": {}}
    for win_name, hi in (("60min", 60 * C.MIN), ("5min", 5 * C.MIN)):
        for (setn,), g in Dc.group_by(["set"], maintain_order=True):
            res_v = {}
            any_in = np.zeros(g.height, bool)
            any_adv = np.zeros(g.height, bool)
            adv_cost = []
            for v in (*MC.VENUES_XV7, "bn"):
                ins = np.zeros(g.height, bool)
                adv = np.zeros(g.height, bool)
                cst = []
                for coin in MC.COINS:
                    m = (g["coin"] == coin).to_numpy()
                    if not m.any():
                        continue
                    e = L.filter((pl.col("venue") == v) & (pl.col("coin") == coin)).sort("ms")
                    if e.height == 0:
                        continue
                    em = e["ms"].to_numpy().astype(np.int64)
                    es = np.sign(e["exc_bp"].to_numpy())
                    ec = e["C_by_rel_60"].to_numpy()
                    tt = g["t"].to_numpy()[m]
                    ss = g["side"].to_numpy()[m]
                    lo = np.searchsorted(em, tt - hi, "left")
                    hi_ = np.searchsorted(em, tt - C.MIN, "right")
                    ii = np.flatnonzero(m)
                    for k in range(len(tt)):
                        if hi_[k] > lo[k]:
                            ins[ii[k]] = True
                            sl = slice(lo[k], hi_[k])
                            a = ss[k] * es[sl] < 0
                            if a.any():
                                adv[ii[k]] = True
                                cst.append(float(np.nanmean(ec[sl][a])))
                res_v[v] = {"inside": int(ins.sum()), "adverse": int(adv.sum()), "adverse_share": float(adv.mean()) if g.height else None,
                            "mean_C_by_rel_60_adverse_bp": float(np.nanmean(cst)) if cst else None}
                if v != "bn":
                    any_in |= ins
                    any_adv |= adv
                    adv_cost += cst
            out["sets"].setdefault(setn, {})[win_name] = {"decisions": g.height, "inside_any_xv7": int(any_in.sum()), "adverse_any_xv7": int(any_adv.sum()),
                                                          "adverse_share_xv7": float(any_adv.mean()) if g.height else None,
                                                          "mean_C_by_rel_60_adverse_bp": float(np.nanmean(adv_cost)) if adv_cost else None, "by_venue": res_v}
    a60 = out["sets"]["a_costaud_taker"]["60min"]
    out["ai_intents_time_source"] = dict(Counter(r["t_src"] for r in si_in))
    out.update(result="descriptive", bug=False, premise="confirmed" if a60["adverse_share_xv7"] >= 0.01 else "moved", rate=a60["adverse_share_xv7"],
               rate_text=f"{a60['adverse_any_xv7']} / {a60['decisions']} COSTAUD taker decision-sides inside an adverse 60-min XV7 spike window",
               fix_class=None, impact="XVLEG materiality (MEC-XV-ENTRY, MON-XV-NOCHASE)")
    C.save("D-XV-COINC.json", out)
    return out


# ================================================================================================ D-SPOTLEG-BE
SPOT_MAKER_BP, SPOT_TAKER_BP = 10.0, 10.0          # Bybit public VIP0 spot schedule (0.10 % / 0.10 %): USER INPUT to confirm


def _peg_taker_means(peg_dir: Path, taker_dir: Path, fee_gap: float) -> dict[str, dict]:
    import glob

    out = {}
    for f in glob.glob(str(peg_dir / "*.parquet")):
        d = pl.read_parquet(f, columns=["symbol", "filled", "slip_fill", "chase"])
        c = np.where(d["filled"].to_numpy(), d["slip_fill"].to_numpy(), d["chase"].to_numpy() + fee_gap)
        c = c[np.isfinite(c)]
        if len(c):
            out.setdefault(str(d["symbol"][0]), {})["peg"] = float(np.mean(c))
    for f in glob.glob(str(taker_dir / "*.parquet")):
        d = pl.read_parquet(f, columns=["symbol", "slip"]).filter(pl.col("slip").is_finite())
        if d.height:
            out.setdefault(str(d["symbol"][0]), {})["taker"] = float(d["slip"].mean())
    return out


def d_spotleg_be() -> dict:
    import yaml

    fees = yaml.safe_load((ROOT / "config" / "fees.yaml").read_text(encoding="utf-8"))["classes"]["crypto"]
    pm, pt = float(fees["maker_bps"]), float(fees["taker_bps"])
    perp = _peg_taker_means(R / "costaud" / "meas" / "full" / "peg", R / "costaud" / "meas" / "full" / "taker", pt - pm)
    spot = _peg_taker_means(R / "costrep" / "spot" / "peg", R / "costrep" / "spot" / "taker", SPOT_TAKER_BP - SPOT_MAKER_BP)
    spool = {k: float(np.mean([v[k] for v in spot.values() if k in v])) for k in ("peg", "taker")}
    t = er_fund().filter(pl.col("side") == 1)
    syms = t["symbol"].to_list()
    have = [s in spot and "peg" in spot[s] and "taker" in spot[s] for s in syms]
    rest = np.array([((spot.get(s, {}).get("peg", spool["peg"]) - perp.get(s, {}).get("peg", np.nan) - pm)
                      + (spot.get(s, {}).get("taker", spool["taker"]) - perp.get(s, {}).get("taker", np.nan) - pt)) for s in syms])
    nf = 1.0 / den_frac(t["entry"].to_numpy(), t["stop"].to_numpy())
    dC = (SPOT_MAKER_BP + SPOT_TAKER_BP + rest) / 1e4 * nf
    t = t.with_columns(pl.Series("dC_R", dC), pl.Series("rest_R", rest / 1e4 * nf), pl.Series("nf", nf), pl.Series("spot_book", have),
                       (pl.col("F_R") - pl.Series(dC)).alias("margin"))
    rng = np.random.default_rng(C.SEED)

    def seg(q: pl.DataFrame) -> dict:
        q = q.filter(pl.col("dC_R").is_finite())
        if q.height == 0:
            return {"n": 0}
        wk = q["week"].to_numpy()
        uw, inv = np.unique(wk, return_inverse=True)
        sm = np.bincount(inv, weights=q["margin"].to_numpy())
        cn = np.bincount(inv)
        bs = []
        for _ in range(2000):
            k = rng.integers(0, len(uw), len(uw))
            bs.append(sm[k].sum() / cn[k].sum())
        fstar = (q["F_R"].mean() - q["rest_R"].mean()) / (2 * q["nf"].mean() / 1e4)
        return {"n": q.height, "share_F_gt_dC": float((q["F_R"] > q["dC_R"]).mean()), "mean_F_R": float(q["F_R"].mean()), "mean_dC_R": float(q["dC_R"].mean()),
                "mean_margin": float(q["margin"].mean()), "band90": [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))],
                "breakeven_spot_fee_bp_per_side": float(fstar), "symbols": sorted(q["symbol"].unique().to_list())}

    res = {"id": "D-SPOTLEG-BE", "fees_bp": {"perp_maker": pm, "perp_taker": pt, "spot_maker": SPOT_MAKER_BP, "spot_taker": SPOT_TAKER_BP,
                                             "spot_fee_source": "Bybit public VIP0 schedule (user decision: confirm the account's spot fees)"},
           "slips_bp": {"perp": perp, "spot": spot, "spot_pooled": spool}, "segments": {}}
    for k in ("IS", "HO"):
        q = t.filter(pl.col("seg") == k)
        res["segments"][k] = {"primary_spot_book": seg(q.filter(pl.col("spot_book"))), "arm_other_coins_pooled_spot": seg(q.filter(~pl.col("spot_book")))}
    ho = res["segments"]["HO"]["primary_spot_book"]
    res.update(result="descriptive", bug=False, premise="confirmed" if ho.get("mean_margin", -1) > 0 else "moved", rate=ho.get("share_F_gt_dC"),
               rate_text=f"HO long trades (spot-book coins) with F_R > dC_R: share {ho.get('share_F_gt_dC')} of {ho.get('n')}",
               fix_class="user-decision", impact="SPOTCOST premise; the spot-fee input is the user's (public VIP0 assumed)")
    C.save("D-SPOTLEG-BE.json", res)
    return res


# ================================================================================================ D-XS-CTRFLAG
def d_xs_ctrflag() -> dict:
    from ai_trader.research.microrep.premise import xs_files

    files = xs_files(datetime(2025, 1, 1, tzinfo=UTC), datetime(2026, 12, 29, 20, tzinfo=UTC))
    P = defaultdict(list)
    for t, rel in files:
        try:
            d = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        tm = int(t.timestamp() * 1000)
        for tok in d.get("tokens", []):
            if tok.get("asset_class") != "crypto":
                continue
            b = (tok.get("basis_bp") or {}).get("mark_index")
            if b is None:
                continue
            P[tok["symbol"]].append((tm, float(b)))
    rows = []
    for s, v in P.items():
        v.sort()
        tt = np.array([x[0] for x in v], np.int64)
        bb = np.array([x[1] for x in v])
        lo = np.searchsorted(tt, tt - 7 * C.DAY, "left")
        hi = np.searchsorted(tt, tt, "left")
        for k in range(len(tt)):
            w = bb[lo[k]:hi[k]]
            if len(w) >= 50:
                sd = float(np.std(w, ddof=1))
                rows.append((s, int(tt[k]), float(bb[k]), bool(abs(bb[k]) >= 25), float(abs(bb[k] - float(np.median(w))) / max(sd, 1e-9))))
    D = pl.DataFrame(rows, schema={"symbol": pl.Utf8, "t": pl.Int64, "b": pl.Float64, "flat": pl.Boolean, "z": pl.Float64}, orient="row")
    flat_share = float(D["flat"].mean())
    k = float(np.quantile(D["z"].to_numpy(), 1 - flat_share)) if flat_share > 0 else None

    def desc(flag: pl.Series) -> dict:
        q = D.with_columns(flag.alias("fl"))
        byc = q.group_by("symbol").agg(pl.col("fl").sum().alias("n")).sort("n", descending=True)
        tot = int(q["fl"].sum())
        per_snap = q.group_by("t").agg(pl.col("fl").sum())["fl"].to_numpy()
        return {"flags": tot, "share": float(q["fl"].mean()), "coins_flagged": int((byc["n"] > 0).sum()),
                "top5_share": float(byc["n"].head(5).sum() / max(tot, 1)), "top5": byc.head(5).to_dicts(), "median_flags_per_snapshot": float(np.median(per_snap)),
                "overlap_with_flat": float(q.filter(pl.col("flat"))["fl"].mean()) if q["flat"].sum() else None}

    res = {"id": "D-XS-CTRFLAG", "snapshots": len(files), "coins": len(P), "evaluable_prints": D.height, "first": C.iso(D["t"].min()), "last": C.iso(D["t"].max()),
           "flat": desc(D["flat"]), "k_matched": k, "centred_k_matched": desc(D["z"] >= k) if k else None, "centred_k_2_01": desc(D["z"] >= 2.01)}
    res.update(result="descriptive", bug=False, rate=res["centred_k_matched"]["share"] if k else None,
               rate_text=f"centred flags {res['centred_k_matched']['flags'] if k else 0} / {D.height} evaluable prints (k {k})", fix_class=None,
               impact="queue-4 parameters (desk)")
    C.save("D-XS-CTRFLAG.json", res)
    return res


# ================================================================================================ D-LATE-FEEDS
def d_late_feeds() -> dict:
    import yaml

    from ai_trader.research.ideation11 import dchecks as I11
    from ai_trader.research.ideation11.common import duck, q

    now = time.time()
    days7 = [(datetime.now(UTC) - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 8)]
    feeds = {}
    xs = sorted((ROOT / "research" / "desk").glob("20??-??-??/*/xs.json"))
    xs_days = I11._dir_days(xs, lambda p: p.parent.parent.name)
    last = max((p.stat().st_mtime for p in xs[-200:]), default=0)
    feeds["xs_archive"] = {"last_write": C.iso(int(last * 1000)), "hours_since": (now - last) / 3600, "bytes_per_day_med7": float(np.median([xs_days.get(d, 0) for d in days7]))}
    xv = sorted((ROOT / "data" / "journal" / "xvenue").glob("*.jsonl"))
    xv_days = {p.stem: p.stat().st_size for p in xv}
    last = max((p.stat().st_mtime for p in xv), default=0)
    feeds["xvenue_journal"] = {"last_write": C.iso(int(last * 1000)), "hours_since": (now - last) / 3600, "bytes_per_day_med7": float(np.median([xv_days.get(d, 0) for d in days7])),
                               "first_file": xv[0].stem if xv else None}
    for name, cat in (("flow_3s_linear", "linear"), ("flow_3s_spot", "spot")):
        root = C.LAKE / "flow_3s" / "venue=bybit" / f"category={cat}"
        ds = sorted(root.glob("date=*"))
        byd = {d.name[5:]: sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) for d in ds[-9:]}
        last = max((f.stat().st_mtime for f in ds[-1].rglob("*") if f.is_file()), default=0) if ds else 0
        ar = sorted((C.ARCHIVE / "flow_3s" / "venue=bybit" / f"category={cat}").glob("date=*"))
        feeds[name] = {"last_write": C.iso(int(last * 1000)), "hours_since": (now - last) / 3600, "lake_first_date": ds[0].name[5:] if ds else None,
                       "lake_last_date": ds[-1].name[5:] if ds else None, "lake_dates": len(ds), "bytes_per_day_med7": float(np.median([byd.get(d, 0) for d in days7])),
                       "archive_first": ar[0].name[5:] if ar else None, "archive_last": ar[-1].name[5:] if ar else None, "archive_dates": len(ar)}
    ss = sorted((ROOT / "data" / "sessions").glob("S2026*"))
    last = max((p.stat().st_mtime for p in ss[-20:]), default=0)
    feeds["session_files"] = {"newest": ss[-1].name if ss else None, "hours_since": (now - last) / 3600,
                              "per_day_last7": {d: sum(1 for p in ss if p.name[1:9] == d.replace("-", "")) for d in days7}}
    con = duck("250MB")
    for name, glob_, extra in (("deribit_svi", "alt_series/**/*.parquet", "AND source = 'deribit_svi'"),
                               ("bars_btc_eth_1h", "bars/venue=bybit/**/*.parquet", "AND symbol IN ('BTCUSDT','ETHUSDT') AND freq = '1h' AND price_type = 'last'")):
        try:
            r = con.execute(f"SELECT max(known_ts), max(event_ts), count(*) FROM read_parquet('{q(C.LAKE)}/{glob_}', hive_partitioning = true, union_by_name = true) "
                            f"WHERE known_ts >= now() - INTERVAL 5 DAY {extra}").fetchone()
            kt = r[0]
            feeds[name] = {"last_known_ts": str(kt), "last_event_ts": str(r[1]), "rows_5d": int(r[2]), "hours_since": (now - kt.timestamp()) / 3600 if kt is not None else None}
        except Exception as e:  # noqa: BLE001 - reported
            feeds[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}", "hours_since": None}
    mst = ROOT / "data" / "research" / "lateread2" / "mstape_2027"
    feeds["mstape_2027_extraction"] = {"exists": mst.is_dir(), "hours_since": None, "note": "user decision (TFREP / data gap 4); not written by any loop"}
    du = shutil.disk_usage(ROOT)
    lake_tot, lake_by, _ = I11._tree_bytes_by_mtime_day(C.LAKE)
    growth = {"lake_mtime_bytes_med7": float(np.median([lake_by.get(d, 0) for d in days7])), "xvenue_med7": feeds["xvenue_journal"]["bytes_per_day_med7"],
              "xs_archive_med7": feeds["xs_archive"]["bytes_per_day_med7"]}
    per_day = sum(growth.values())
    floor = 20e9
    dtf = (du.free - floor) / per_day if per_day > 0 else None
    floor_date = (datetime.now(UTC) + timedelta(days=dtf)).date().isoformat() if dtf is not None and dtf >= 0 else ("already below" if dtf is not None else None)
    st = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")).get("storage", {})
    min_days = st.get("flow_3s_min_days")
    reads = {"MEC-RV4-LEG-L": ("2027-02-01", "2027-02-03", "xvenue_journal"), "TRT-BASISCTR-L": ("2027-02-01", "2027-02-03", "xs_archive"),
             "REP-AS1-SPOT-L": ("2027-02-01", "2027-02-03", "flow_3s_spot"), "AUD-PEGT-L": ("2027-02-01", "2027-02-03", "flow_3s_linear"),
             "MEC-TFOPEN-SLIP-L": ("2027-03-01", "2027-03-02", "mstape_2027_extraction"), "SURF-POOL-L": ("2027-07-01", "2027-07-02", "deribit_svi")}
    risk = {}
    for rid, (dend, rdate, feed) in reads.items():
        h = feeds.get(feed, {}).get("hours_since")
        stale = h is None or h > 24
        floor_hit = isinstance(floor_date, str) and (floor_date == "already below" or floor_date <= dend)
        pruned = None
        if feed.startswith("flow_3s") and min_days:
            first_needed = datetime(2026, 12, 31, tzinfo=UTC)
            pruned = (first_needed + timedelta(days=int(min_days))).date().isoformat() < rdate
        risk[rid] = {"data_end": dend, "read_date": rdate, "feed": feed, "stale": stale, "floor_before_data_end": floor_hit,
                     "lake_prunable_before_read": pruned, "at_risk": bool(stale or floor_hit or pruned)}
    live = [k for k, v in feeds.items() if v.get("hours_since") is not None and v["hours_since"] <= 24]
    res = {"id": "D-LATE-FEEDS", "feeds": feeds, "disk": {"free_gb": du.free / 1e9, "lake_gb": lake_tot / 1e9, "floor_gb": floor / 1e9, "growth_bytes_per_day": growth,
                                                           "growth_gb_per_day": per_day / 1e9, "days_to_floor": dtf, "floor_date": floor_date},
           "flow_3s_min_days": min_days, "reads_at_risk": risk}
    res.update(result="descriptive", bug=False, rate=len(live) / len(feeds), rate_text=f"{len(live)} / {len(feeds)} feeds written in the last 24 hours",
               premise="confirmed" if not any(v["at_risk"] for v in risk.values()) else "moved",
               fix_class="user-decision" if any(v["at_risk"] for v in risk.values()) else None,
               impact="LATEREAD2 premise; data gap 1 (disk) and gap 4 (MSTAPE) are the user's")
    C.save("D-LATE-FEEDS.json", res)
    return res


# ================================================================================================ D-XSV4-PIN
XSV4_W = {"v4_seed0.pt": "787be7ca6d62addf", "v4_seed1.pt": "f48f2e522071e6c3", "v4_seed2.pt": "ea6c25fcf6921131"}
XSV4_TRAINED = "2026-11-16T00:35:52.339895+00:00"


def d_xsv4_pin() -> dict:
    bad = Counter()
    ids = Counter()
    hours = []
    per_day = {}
    n = 0
    examples = []
    for f in sorted((ROOT / "data" / "journal" / "live_xs_v4").glob("20??-??-??.jsonl")):
        k = 0
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                bad["unparsable"] += 1
                continue
            n += 1
            k += 1
            mdl = r.get("model") or {}
            fails = []
            if (mdl.get("weights_sha256") or {}) != XSV4_W:
                fails.append("weights")
            if mdl.get("spec_trained_at") != XSV4_TRAINED:
                fails.append("trained_at")
            if not all((mdl.get("code_sha256_ok") or {}).values()) or not mdl.get("code_sha256_ok"):
                fails.append("code_sha")
            try:
                S = datetime.fromisoformat(r["S"])
                a = datetime.fromisoformat(r["as_of"])
                nc = datetime.fromisoformat(r["newest_close"])
            except (KeyError, ValueError, TypeError):
                fails.append("timestamps")
                S = None
            if S is not None:
                if S.minute or S.second or S.microsecond:
                    fails.append("S_not_on_hour")
                if r.get("id") != "xs4-" + S.astimezone(UTC).strftime("%Y%m%dT%H"):
                    fails.append("id")
                if nc != S:
                    fails.append("newest_close")
                if not (S <= a < S + timedelta(hours=1)):
                    fails.append("as_of_window")
                hours.append(int(S.timestamp()) // 3600)
            ids[r.get("id")] += 1
            for x in fails:
                bad[x] += 1
            if fails and len(examples) < 5:
                examples.append({"id": r.get("id"), "fails": fails})
        per_day[f.stem] = k
    hs = np.unique(np.array(hours, np.int64))
    span = int(hs[-1] - hs[0] + 1) if len(hs) else 0
    gaps = np.diff(hs) - 1 if len(hs) > 1 else np.zeros(0)
    res = {"id": "D-XSV4-PIN", "lines": n, "days": len(per_day), "fail_counts": dict(bad), "examples": examples, "duplicate_ids": sum(v - 1 for v in ids.values() if v > 1),
           "hours_with_line": len(hs), "span_hours": span, "missing_hours": int(span - len(hs)), "longest_gap_h": int(gaps.max()) if len(gaps) else 0,
           "first_S": C.iso(hs[0] * 3600_000) if len(hs) else None, "last_S": C.iso(hs[-1] * 3600_000) if len(hs) else None, "lines_per_day": per_day}
    nbad = sum(v for k, v in bad.items())
    ok = nbad == 0
    cover = len(hs) / max(span, 1)
    res.update(result="match" if ok else "mismatch", bug=not ok, rate=nbad / max(n, 1), rate_text=f"{nbad} check failures over {n} lines; {len(hs)} / {span} hours covered",
               hour_coverage=cover, premise="confirmed" if ok and cover >= 0.9 else "moved", fix_class=None, impact="AUDIT3 premise (AUD-XSV4-Q90)")
    C.save("D-XSV4-PIN.json", res)
    return res


# ================================================================================================ D-DERIBIT-REC-RET
def d_deribit_rec_ret() -> dict:
    root = R / "deribit_rec"
    try:
        stj = json.loads((root / "status.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        stj = {}
    keep = int(stj.get("retention_days") or 60)
    by = defaultdict(lambda: defaultdict(int))
    for ds in ("trades", "tob", "fwd"):
        p = root / ds
        if not p.is_dir():
            continue
        with os.scandir(p) as it:
            for e in it:
                if not e.is_dir():
                    continue
                try:
                    datetime.strptime(e.name, "%Y-%m-%d")
                except ValueError:
                    continue
                with os.scandir(e.path) as it2:
                    by[e.name][ds] += sum(f.stat().st_size for f in it2 if f.is_file())
    days = sorted(by)
    rows = []
    for d in days:
        dd = datetime.strptime(d, "%Y-%m-%d").date()
        prune = dd + timedelta(days=keep + 1)
        rows.append({"day": d, "bytes": int(sum(by[d].values())), "by_dataset": dict(by[d]), "prune_date": prune.isoformat()})
    reg = C.registry_patch()

    def txt(hid):
        h = reg.get(hid) or {}
        return {k: h.get(k) for k in ("title", "statement", "test") if h.get(k)}

    before = {}
    for lab, dt_ in (("before_2027-01-25_D-TCAL-3", "2027-01-25"), ("before_2027-01-27_AUD-SVIX-INPUT", "2027-01-27")):
        sel = [r for r in rows if r["prune_date"] <= dt_]
        before[lab] = {"days": len(sel), "first": sel[0]["day"] if sel else None, "last": sel[-1]["day"] if sel else None, "bytes": int(sum(r["bytes"] for r in sel))}
    n27 = before["before_2027-01-27_AUD-SVIX-INPUT"]["days"]
    res = {"id": "D-DERIBIT-REC-RET", "retention_days": keep, "retention_source": "status.json" if stj.get("retention_days") else "default 60",
           "status_excerpt": {k: stj.get(k) for k in ("ts", "free_gb", "min_free_gb", "retention_days") if k in stj}, "days_on_disk": len(rows),
           "first_day": days[0] if days else None, "last_day": days[-1] if days else None, "total_bytes": int(sum(r["bytes"] for r in rows)),
           "pruned_before": before, "rows": rows, "registry_text": {"D-TCAL-3": txt("D-TCAL-3"), "AUD-SVIX-INPUT": txt("AUD-SVIX-INPUT")}}
    res.update(result="descriptive", bug=False, rate=n27 / max(len(rows), 1), rate_text=f"{n27} / {len(rows)} recorder days pruned before 2027-01-27",
               fix_class="user-decision" if n27 else None, impact="data gap 3 (archive before pruning is the user's decision)")
    C.save("D-DERIBIT-REC-RET.json", res)
    return res


RUNS = {"sweeppick": None, "rescale": d_v1c_rescale, "fundmark": d_v1c_fundmark, "sweep": d_v1c_sweep, "sweeprule": d_sweep_rule, "liqcov": d_liq_cov_peg,
        "xvcoinc": d_xv_coinc, "spotleg": d_spotleg_be, "ctrflag": d_xs_ctrflag, "latefeeds": d_late_feeds, "xsv4": d_xsv4_pin, "deribitret": d_deribit_rec_ret}

if __name__ == "__main__":
    if sys.argv[1:2] == ["sweeppick"]:
        print(sweep_pick(int(sys.argv[2]))["repro"])
        sys.exit(0)
    for k in sys.argv[1:] or [x for x in RUNS if RUNS[x]]:
        t0 = time.time()
        try:
            r = RUNS[k]()
            C.log(k, r.get("result"), r.get("premise"), r.get("rate_text"), f"{time.time() - t0:.0f}s")
        except Exception as e:  # noqa: BLE001 - reported per check, the others still run
            import traceback

            traceback.print_exc()
            C.log(k, "ERROR", type(e).__name__, str(e)[:300])
        gc.collect()
