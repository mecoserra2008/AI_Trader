"""IDEATION-13 exact checks other than D-V11-PARAM (block IDEATION13-D in research/hypotheses.yaml, registered c2bb962
before any check ran).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name ideation13chk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ideation13.dchecks [speca futroll tfqa
        tailx60 dbtfund futrv futohlc allperp opthash lkcal v11cap debias3]

Each check writes data/research/ideation13/<D-id>.json with result / premise / rate / rate_text / fix_class / impact.
Read-only on every input; nothing live is written, no process is touched, the exchange is never called.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import polars as pl

from . import common as C

R = C.R
V1C_COINS = ("BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT")
NBRS = ("zoo_ew|theta@0.8", "zoo_ew|theta@1.2", "zoo_ew|stop_k@0.8", "zoo_ew|stop_k@1.2", "zoo_ew|bpd@0.8", "zoo_ew|bpd@1.2")
CUT_MS = C.ms(datetime(2026, 7, 1, tzinfo=UTC))
COMMON8 = ("ADAUSDT", "AVAXUSDT", "BTCUSDT", "DOGEUSDT", "ETHUSDT", "LINKUSDT", "SOLUSDT", "XRPUSDT")


def q(a, ps=(0.10, 0.50, 0.90)) -> dict:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {f"p{round(p * 100):02d}": float(np.quantile(a, p)) for p in ps} if len(a) else {}


# ================================================================================================ D-SPECA-PCTL
def _ws16() -> pl.DataFrame:
    from ai_trader.research import stress as S

    cols = ["variant", "symbol", "side", "entry_ts", "entry", "stop", "exit", "why", "kind", "seg", "tier", "exec"]
    t = (pl.scan_parquet(str(R / "ws16" / "trades" / "*.parquet")).select(cols)
         .filter((pl.col("exec") == "base") & (pl.col("why") != "end")).collect())
    t = t.with_columns(pl.col("variant").cast(pl.Categorical), pl.col("symbol").cast(pl.Categorical))
    r = S.r_net(t)
    return t.select("variant", "symbol", "entry_ts", "seg").with_columns(pl.Series("R", r), pl.col("entry_ts").dt.date().alias("day"))


def _rank(vals: dict, k: str, by_desc: bool = True) -> float:
    v = np.array(list(vals.values()), float)
    x = vals[k]
    better = (v > x).sum() if by_desc else (v < x).sum()
    ties = (v == x).sum() - 1
    return float(better + 1 + 0.5 * ties)


def d_speca_pctl() -> dict:
    from ai_trader.research import trend_spec as T

    t = _ws16()
    d0, d1 = t["day"].min(), t["day"].max()
    days = np.arange(np.datetime64(d0, "D"), np.datetime64(d1, "D") + 1)
    is_days = days < np.datetime64("2026-07-01")
    variants = sorted(t["variant"].unique().to_list())
    out: dict = {"n_trades_base_closed": t.height, "variants": len(variants), "days": [str(d0), str(d1)],
                 "funding": "not charged (stored trades carry no funding column)"}
    sets = {"six": V1C_COINS, "all23": tuple(sorted(t["symbol"].unique().to_list())),
            # post hoc, disclosed: the 256 perturbed variants exist on 8 coins only (zoo_ew and 41 others on 23), so the
            # registered 23- and six-coin comparisons are not like for like; these two sets are the like-for-like arms
            "common8": COMMON8, "common_six4": tuple(c for c in V1C_COINS if c in COMMON8)}
    out["coins"] = {k: len(v) for k, v in sets.items()}
    per = {}
    for sk, coins in sets.items():
        tt = t.filter(pl.col("symbol").is_in(list(coins)))
        g = tt.group_by("variant", "seg").agg(pl.col("R").mean().alias("m"), pl.len().alias("n"))
        dd = tt.group_by("variant", "day").agg(pl.col("R").sum().alias("s"))
        res = {}
        for v in variants:
            row = {}
            for seg, lab in (("llm_in_sample", "IS"), ("clean_holdout", "HO")):
                x = g.filter((pl.col("variant") == v) & (pl.col("seg") == seg))
                row[f"meanR_{lab}"] = float(x["m"][0]) if x.height else float("nan")
                row[f"n_{lab}"] = int(x["n"][0]) if x.height else 0
            dv = dd.filter(pl.col("variant") == v)
            arr = np.zeros(len(days))
            if dv.height:
                ix = np.searchsorted(days, dv["day"].to_numpy().astype("datetime64[D]"))
                np.add.at(arr, ix, dv["s"].to_numpy())
            for lab, m in (("IS", is_days), ("HO", ~is_days)):
                a = arr[m]
                row[f"sharpe_{lab}"] = float(a.mean() / a.std(ddof=1) * math.sqrt(365)) if a.std(ddof=1) > 0 else float("nan")
            res[v] = row
        per[sk] = res
        hood = ("zoo_ew", *NBRS)
        z = res["zoo_ew"]
        s = {}
        for metric in ("meanR_IS", "sharpe_IS", "meanR_HO", "sharpe_HO"):
            vals7 = {v: res[v][metric] for v in hood}
            valsA = {v: res[v][metric] for v in variants if np.isfinite(res[v][metric])}
            s[metric] = {"zoo_ew": z[metric], "rank_in_7": _rank(vals7, "zoo_ew"), "rank_in_298": _rank(valsA, "zoo_ew"), "n_ranked": len(valsA),
                         "neighbours": {v: res[v][metric] for v in NBRS}, "nbr_median": float(np.median([res[v][metric] for v in NBRS])),
                         "all_median": float(np.median(list(valsA.values()))), "pct_of_298_below": float(np.mean(np.array(list(valsA.values())) < z[metric]))}
        s["h_meanR"] = 1.0 - s["meanR_IS"]["nbr_median"] / z["meanR_IS"]
        s["h_sharpe"] = 1.0 - s["sharpe_IS"]["nbr_median"] / z["sharpe_IS"]
        s["nbrs_below_meanR_IS"] = int(sum(res[v]["meanR_IS"] < z["meanR_IS"] for v in NBRS))
        s["n_trades_zoo"] = {"IS": z["n_IS"], "HO": z["n_HO"]}
        # walk-forward re-selection (expanding, yearly from 2021)
        wf = {}
        for pool_name, pool in (("hood7", hood), ("all298", tuple(variants))):
            picks, parts = {}, []
            for y in range(2021, 2027):
                past = tt.filter((pl.col("entry_ts").dt.year() < y) & pl.col("variant").is_in(list(pool)))
                mm = past.group_by("variant").agg(pl.col("R").mean().alias("m"), pl.len().alias("n"))
                mm = mm.sort(["m", "variant"], descending=[True, False])
                best = mm["variant"][0]
                picks[y] = best
                parts.append(tt.filter((pl.col("entry_ts").dt.year() == y) & (pl.col("variant") == best)))
            w = pl.concat(parts)
            zz = tt.filter((pl.col("entry_ts").dt.year() >= 2021) & (pl.col("variant") == "zoo_ew"))
            row = {"picks": {str(k): v for k, v in picks.items()}, "zoo_ew_picked": int(sum(v == "zoo_ew" for v in picks.values()))}
            for lab, seg in (("IS", "llm_in_sample"), ("HO", "clean_holdout")):
                a, b = w.filter(pl.col("seg") == seg), zz.filter(pl.col("seg") == seg)
                ma, mb = float(a["R"].mean()) if a.height else float("nan"), float(b["R"].mean()) if b.height else float("nan")
                wdays = days[(days >= np.datetime64("2021-01-01")) & ((days < np.datetime64("2026-07-01")) if lab == "IS" else (days >= np.datetime64("2026-07-01")))]
                na, sa = T.day_grid(a, a["R"].to_numpy(), wdays)
                nb_, sb = T.day_grid(b, b["R"].to_numpy(), wdays)
                idx = T.boot_idx(len(wdays), 2000, 54.0, C.SEED)
                Ba = sa[idx].sum(1) / np.maximum(na[idx].sum(1), 1)
                Bb = sb[idx].sum(1) / np.maximum(nb_[idx].sum(1), 1)
                dd_ = Ba - Bb
                row[lab] = {"wf_meanR": ma, "zoo_meanR": mb, "diff": ma - mb, "n_wf": a.height, "n_zoo": b.height,
                            "ci95": [float(np.quantile(dd_, 0.025)), float(np.quantile(dd_, 0.975))], "se": float(dd_.std(ddof=1))}
            wf[pool_name] = row
        s["walk_forward"] = wf
        s["h_walk_forward_hood7"] = 1.0 - wf["hood7"]["IS"]["wf_meanR"] / wf["hood7"]["IS"]["zoo_meanR"]
        out[sk] = s
    out["per_variant"] = per
    p = out["all23"]
    out["h_C"] = {"primary_all23_meanR_nbr_median": p["h_meanR"], "six_meanR": out["six"]["h_meanR"], "all23_sharpe": p["h_sharpe"],
                  "six_sharpe": out["six"]["h_sharpe"], "all23_walk_forward_hood7": p["h_walk_forward_hood7"],
                  "posthoc_common8_meanR": out["common8"]["h_meanR"], "posthoc_common8_sharpe": out["common8"]["h_sharpe"],
                  "posthoc_common_six4_meanR": out["common_six4"]["h_meanR"], "posthoc_common8_walk_forward_hood7": out["common8"]["h_walk_forward_hood7"]}
    out["coverage_note"] = "perturbed variants (256) cover 8 coins; zoo_ew and 41 base variants cover 23"
    out.update({"result": "descriptive", "premise": None, "fix_class": None, "rate": p["nbrs_below_meanR_IS"] / 6,
                "rate_text": f"{p['nbrs_below_meanR_IS']} / 6 neighbours below zoo_ew's IS mean R (23 coins)",
                "impact": f"h_C = {p['h_meanR']:.3f} (23 coins, IS mean R {p['meanR_IS']['zoo_ew']:.3f} vs neighbour median "
                          f"{p['meanR_IS']['nbr_median']:.3f}); six coins {out['six']['h_meanR']:.3f}; rank {p['meanR_IS']['rank_in_7']} of 7, "
                          f"{p['meanR_IS']['rank_in_298']} of {p['meanR_IS']['n_ranked']}"})
    C.save("D-SPECA-PCTL.json", out)
    return out


# ================================================================================================ D-FUT-ROLL
def _detector(code: str):
    """roll_frame('cal') detector internals for one tier-F code on its full load_px index: overnight log gap x, ex-ante
    sigma sg, window mask, accepted roll flags (exactly as trendsr.data.roll_frame)."""
    from ai_trader.research.trendsr import data as D

    tk, cls, tier, ccy, mult, tick, months, anchor = D.UNIVERSE[code]
    d = D.load_px(tk)
    c = d.close.astype(float).copy()
    o = d.open.astype(float).copy()
    hi, lo = d.high.astype(float), d.low.astype(float)
    bad_o = ~np.isfinite(o) | (o <= 0) | (o == c) | (o > hi * 1.0001) | (o < lo * 0.9999)
    o = o.where(~bad_o, c)
    lg = np.log(o / c.shift(1))
    lg[bad_o] = np.nan
    x = lg.to_numpy()
    win = D._expiry_windows(d.index, months, anchor)
    s2 = np.full(len(x), np.nan)
    var = np.nan
    for i in range(len(x)):
        s2[i] = var
        xi = x[i]
        if np.isfinite(xi) and not win[i]:
            var = xi * xi if not np.isfinite(var) else 0.97 * var + 0.03 * xi * xi
    sg = np.sqrt(s2)
    f = D.roll_frame(code, mode="cal")
    roll = f["roll"].reindex(d.index).fillna(False).to_numpy(bool)
    return d.index, x, sg, win, roll, months, anchor


def d_fut_roll() -> dict:
    from ai_trader.research.trendsr import data as D

    from . import v11param as VP

    off = VP.load_official()
    dates, names = off["dates"], off["names"]
    nav_prev = pd.Series(off["nav"], index=dates).shift(1)
    inst = pd.DataFrame(off["inst_usd"], index=dates, columns=names).div(nav_prev, axis=0)
    inst = inst.iloc[int(off["t0"]):]
    IS0, IS1 = VP.IS0, VP.IS1
    is_inst = inst.loc[IS0:IS1]
    sleeve_is = float(is_inst.to_numpy().sum())
    out = {"sleeve_IS_pnl_navfrac_sum": sleeve_is, "markets": {}}
    tot = {"windows": 0, "accepted": 0, "missed": 0, "multi_flag": 0, "missed_z_gt2": 0, "pnl_cand": 0.0, "pnl_window": 0.0,
           "windows_IS": 0, "missed_IS": 0, "pnl_cand_IS": 0.0, "pnl_window_IS": 0.0}
    for code in names:
        if D.UNIVERSE[code][2] != "F":
            continue
        idx, x, sg, win, roll, months, anchor = _detector(code)
        wi = np.flatnonzero(win)
        groups = np.split(wi, np.flatnonzero(np.diff(wi) > 1) + 1) if len(wi) else []
        m_is_pnl = float(is_inst[code].sum()) if code in is_inst else 0.0
        mk = {"months": months, "anchor": anchor, "windows": 0, "accepted": 0, "missed": 0, "multi_flag": 0, "missed_z_gt2": 0,
              "pnl_cand_IS": 0.0, "pnl_window_IS": 0.0, "pnl_cand_all": 0.0, "pnl_window_all": 0.0, "IS_pnl": m_is_pnl, "per_year": {},
              "missed_list": []}
        col = inst[code] if code in inst else pd.Series(dtype=float)
        for g in groups:
            gd = idx[g]
            if gd[-1] < IS0:
                continue
            mk["windows"] += 1
            nflag = int(roll[g].sum())
            yr = str(gd[len(g) // 2].year)
            py = mk["per_year"].setdefault(yr, {"expected": 0, "accepted": 0})
            py["expected"] += 1
            in_is = gd[-1] <= IS1
            if in_is:
                tot["windows_IS"] += 1
            if nflag >= 1:
                mk["accepted"] += 1
                py["accepted"] += 1
                if nflag >= 2:
                    mk["multi_flag"] += 1
                continue
            mk["missed"] += 1
            z = np.abs(x[g]) / sg[g]
            z = np.where(np.isfinite(z), z, 0.0)
            j = int(np.argmax(z))
            cand = gd[j]
            pc = float(col.get(cand, 0.0)) if len(col) else 0.0
            pw = float(col.reindex(gd).fillna(0.0).sum()) if len(col) else 0.0
            mk["pnl_cand_all"] += pc
            mk["pnl_window_all"] += pw
            if in_is:
                tot["missed_IS"] += 1
                mk["pnl_cand_IS"] += pc
                mk["pnl_window_IS"] += pw
            if z[j] > 2.0:
                mk["missed_z_gt2"] += 1
            mk["missed_list"].append({"cand": str(cand.date()), "z": float(z[j]), "gap": float(x[g][j]) if np.isfinite(x[g][j]) else None, "pnl": pc})
        mk["share_cand_of_own_IS"] = mk["pnl_cand_IS"] / m_is_pnl if m_is_pnl else None
        mk["missed_list"] = sorted(mk["missed_list"], key=lambda r: -abs(r["pnl"]))[:5]
        for k in ("windows", "accepted", "missed", "multi_flag", "missed_z_gt2"):
            tot[k] += mk[k]
        tot["pnl_cand"] += mk["pnl_cand_all"]
        tot["pnl_window"] += mk["pnl_window_all"]
        tot["pnl_cand_IS"] += mk["pnl_cand_IS"]
        tot["pnl_window_IS"] += mk["pnl_window_IS"]
        out["markets"][code] = mk
    out["total"] = tot
    share = tot["pnl_cand_IS"] / sleeve_is if sleeve_is else float("nan")
    out["share_cand_IS_of_sleeve"] = share
    out["share_window_IS_of_sleeve"] = tot["pnl_window_IS"] / sleeve_is if sleeve_is else float("nan")
    flag_mk = [c for c, m in out["markets"].items() if m["missed"] >= 3 and m["share_cand_of_own_IS"] is not None and abs(m["share_cand_of_own_IS"]) > 0.20]
    out["markets_over_20pct"] = flag_mk
    fix = bool(abs(share) > 0.05 or flag_mk)
    out.update({"result": "descriptive", "bug": bool(tot["missed_z_gt2"] > 0), "premise": "confirmed" if abs(share) < 0.05 else "moved",
                "fix_class": "user-decision" if fix else None, "rate": tot["missed_IS"] / max(tot["windows_IS"], 1),
                "rate_text": f"{tot['missed_IS']} / {tot['windows_IS']} expected IS roll windows without an accepted roll (tier F)",
                "impact": f"P&L on missed-window candidate sessions {share * 100:+.2f} % of sleeve IS P&L (whole windows "
                          f"{out['share_window_IS_of_sleeve'] * 100:+.2f} %); markets over 20 % of own P&L with >= 3 misses: {flag_mk}"})
    C.save("D-FUT-ROLL.json", out)
    return out


# ================================================================================================ D-V11-CAP
def d_v11_cap() -> dict:
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import run as RR

    from . import v11param as VP

    off = VP.load_official()
    dates, names = off["dates"], off["names"]
    fr, _meta = RR.futures_frames("cal", "FS")
    nav = off["nav"]
    N = off["N"]
    art = {"GC": "to 2023", "HG": "to 2023", "SI": "all years", "PL": "all years", "PA": "all years", "6A": "2020+", "6B": "2020+",
           "6C": "2020+", "6J": "2020+", "6M": "2020+"}
    res = {"markets": {}, "artefact_flags": art, "note": "contracts at NAV X = N_t x X / nav_t (truncation ignored); ADV = median volume of the previous 20 sessions"}
    seg_is = (dates >= VP.IS0) & (dates <= VP.IS1)
    seg_ho = dates >= VP.CUT
    agg = {X: {"pos_days": 0, "pos_over": 0, "trade_days": 0, "trade_over": 0} for X in (1e8, 1e9)}
    for k, n in enumerate(names):
        if D.UNIVERSE[n][2] != "F":
            continue
        v = fr[n]["volume"].astype(float).where(lambda s: s > 0)
        adv = v.rolling(20, min_periods=10).median().shift(1).reindex(dates).ffill().to_numpy()
        mk = {}
        for X in (1e8, 1e9):
            pos = np.abs(N[:, k]) * X / np.where(nav > 0, nav, np.nan)
            trd = np.abs(np.diff(np.r_[0.0, N[:, k]])) * X / np.where(nav > 0, nav, np.nan)
            row = {}
            for lab, m in (("IS", seg_is), ("HO", seg_ho)):
                ok = m & np.isfinite(adv) & (adv > 0) & (pos > 0)
                okt = m & np.isfinite(adv) & (adv > 0) & (trd > 0)
                sp = pos[ok] / adv[ok]
                st = trd[okt] / adv[okt]
                row[lab] = {"days_pos": int(ok.sum()), "pos_adv_p50": float(np.median(sp)) if len(sp) else None,
                            "pos_adv_p95": float(np.quantile(sp, 0.95)) if len(sp) else None, "share_pos_over_1pct": float(np.mean(sp > 0.01)) if len(sp) else None,
                            "trade_adv_p50": float(np.median(st)) if len(st) else None, "trade_adv_p95": float(np.quantile(st, 0.95)) if len(st) else None,
                            "share_trade_over_1pct": float(np.mean(st > 0.01)) if len(st) else None}
                if lab == "IS":
                    agg[X]["pos_days"] += int(ok.sum())
                    agg[X]["pos_over"] += int((sp > 0.01).sum())
                    agg[X]["trade_days"] += int(okt.sum())
                    agg[X]["trade_over"] += int((st > 0.01).sum())
            mk[f"{X:.0e}"] = row
        res["markets"][n] = mk
    res["sleeve_IS"] = {f"{X:.0e}": {**a, "share_pos_over_1pct": a["pos_over"] / max(a["pos_days"], 1),
                                     "share_trade_over_1pct": a["trade_over"] / max(a["trade_days"], 1)} for X, a in agg.items()}
    top = sorted(((n, m["1e+09"]["IS"]["pos_adv_p95"] or 0.0) for n, m in res["markets"].items()), key=lambda r: -r[1])[:8]
    res["top_p95_pos_adv_1bn"] = top
    a9 = res["sleeve_IS"]["1e+09"]
    res.update({"result": "descriptive", "premise": None, "fix_class": None, "rate": a9["share_pos_over_1pct"],
                "rate_text": f"{a9['pos_over']} / {a9['pos_days']} IS market-days with |position| > 1 % of ADV at USD 1bn (tier F)",
                "impact": f"USD 100m: {res['sleeve_IS']['1e+08']['share_pos_over_1pct'] * 100:.1f} % of market-days above 1 % ADV; USD 1bn "
                          f"{a9['share_pos_over_1pct'] * 100:.1f} %; trades above 1 % ADV at 1bn {a9['share_trade_over_1pct'] * 100:.1f} %"})
    C.save("D-V11-CAP.json", res)
    return res


# ================================================================================================ D-TF-1H-QA
def d_tf_1h_qa() -> dict:
    from ai_trader.research.costaud.premise import session_of
    from ai_trader.storage.lake import Lake

    d = R / "eq" / "klines" / "1h"
    info = pd.read_csv(R / "eq" / "instruments_info.csv")
    stype = dict(zip(info["symbol"], info["symbolType"], strict=False))
    is0, is1, ho1 = C.ms(datetime(2026, 4, 1, tzinfo=UTC)), CUT_MS, C.ms(datetime(2026, 12, 2, tzinfo=UTC))
    rows = []
    sess_missing = {}
    for p in sorted(d.glob("*.parquet")):
        sym = p.stem
        k = pl.read_parquet(p).sort("t")
        t = k["t"].to_numpy().astype(np.int64)
        o, h, l, c, v, to = (k[x].to_numpy().astype(float) for x in ("o", "h", "l", "c", "v", "turnover"))
        dup = np.r_[False, np.diff(t) == 0]
        flat = (o == h) & (h == l) & (l == c) & (v == 0)
        # runs of flat bars >= 3
        filler = np.zeros(len(t), bool)
        i = 0
        while i < len(t):
            if flat[i]:
                j = i
                while j + 1 < len(t) and flat[j + 1]:
                    j += 1
                if j - i + 1 >= 3:
                    filler[i:j + 1] = True
                i = j + 1
            else:
                i += 1
        incons = (h < np.maximum(o, c) * (1 - 1e-7)) | (l > np.minimum(o, c) * (1 + 1e-7))
        valid = ~dup & ~filler & ~incons
        grid = np.arange(t.min(), t.max() + 1, C.H1, dtype=np.int64) if len(t) else np.array([], np.int64)
        miss = np.setdiff1d(grid, t)
        if len(miss):
            for s_ in session_of(miss):
                sess_missing[s_] = sess_missing.get(s_, 0) + 1
        rows.append({"sym": sym, "type": stype.get(sym, "?"), "bars": len(t), "first": C.iso(t.min()) if len(t) else None, "last": C.iso(t.max()) if len(t) else None,
                     "dup": int(dup.sum()), "missing_hours": int(len(miss)), "flat": int(flat.sum()), "filler": int(filler.sum()),
                     "zero_turnover": int((to == 0).sum()), "inconsistent": int(incons.sum()),
                     "valid_IS": int((valid & (t >= is0) & (t < is1)).sum()), "valid_HO": int((valid & (t >= is1) & (t < ho1)).sum())})
    df = pd.DataFrame(rows)
    ok200 = int(((df.valid_IS >= 600) & (df.valid_HO >= 600)).sum())
    lk = Lake()
    lk.con.execute("SET memory_limit = '500MB'")
    lk.con.execute("SET threads = 1")
    lb = lk.read_asof("bars", C.AS_OF_DT, symbols=df.sym.tolist(), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                      columns=["symbol", "event_ts"])
    lake = {}
    if lb.height:
        g = lb.group_by("symbol").agg(pl.len().alias("n"), pl.col("event_ts").min().alias("a"), pl.col("event_ts").max().alias("b"))
        lake = {r["symbol"]: {"bars": int(r["n"]), "first": str(r["a"]), "last": str(r["b"])} for r in g.iter_rows(named=True)}
    res = {"symbols": len(df), "bars": int(df.bars.sum()), "by_type": df.groupby("type").sym.count().to_dict(),
           "dup": int(df.dup.sum()), "missing_hours": int(df.missing_hours.sum()), "missing_by_session": sess_missing,
           "flat": int(df.flat.sum()), "filler": int(df.filler.sum()), "symbols_with_filler": int((df.filler > 0).sum()),
           "zero_turnover": int(df.zero_turnover.sum()), "inconsistent": int(df.inconsistent.sum()),
           "valid_IS_q": q(df.valid_IS), "valid_HO_q": q(df.valid_HO), "symbols_ok_600_each": ok200,
           "symbols_ok_600_by_type": df[(df.valid_IS >= 600) & (df.valid_HO >= 600)].groupby("type").sym.count().to_dict(),
           "first_bar_range": [df["first"].min(), df["first"].max()], "last_bar_range": [df["last"].min(), df["last"].max()],
           "lake_1h_overlap": len(lake), "lake_1h": lake, "worst_filler": df.sort_values("filler", ascending=False).head(10)[["sym", "type", "filler", "bars"]].to_dict("records"),
           "rows": df.to_dict("records")}
    prem = "confirmed" if ok200 >= 200 else ("moved" if ok200 >= 100 else "wrong")
    res.update({"result": "descriptive", "premise": prem, "fix_class": None, "rate": res["filler"] / max(res["bars"], 1),
                "rate_text": f"{res['filler']} / {res['bars']} bars in flat filler runs (>= 3)",
                "impact": f"{ok200} of {len(df)} symbols have >= 600 valid bars in both IS and HO; filler on {res['symbols_with_filler']} symbols; "
                          f"lake carries {len(lake)} of them at 1h"})
    C.save("D-TF-1H-QA.json", res)
    return res


# ================================================================================================ D-TAILX-W60
def _origin_rows(sym: str, ev: np.ndarray, z: np.ndarray, own_d: int, own_min: int, t_override: np.ndarray | None = None) -> pl.DataFrame:
    """tailx.data.origin_rows with the own window as a parameter (P1: bar 1h, tgt_min 600, end LAKE_END)."""
    from ai_trader.research.tailx import common as TC

    tgt_min, end = 600, TC.LAKE_END
    if len(ev) == 0:
        return pl.DataFrame()
    v = np.isfinite(z)
    first = int(ev[0])
    t = TC.mondays(first + (own_d + 30) * TC.DAY, end - TC.TGT_D * TC.DAY) if t_override is None else t_override
    if len(t) == 0:
        return pl.DataFrame()

    def cs(x):
        return np.r_[0, np.cumsum(x.astype(np.int64))]

    az = np.abs(np.nan_to_num(z))
    cv = cs(v)
    cnt = {k: cs(v & (az > k)) for k in (3.0, 4.0, 5.0)}
    cup = cs(v & (np.nan_to_num(z) > TC.K))
    a = np.searchsorted(ev, t - own_d * TC.DAY, side="left")
    a4 = np.searchsorted(ev, t - 30 * TC.DAY, side="left")
    b = np.searchsorted(ev, t, side="left")
    c = np.searchsorted(ev, t + TC.TGT_D * TC.DAY, side="left")
    lastown = np.where(b > a, ev[np.maximum(b - 1, 0)] + TC.H1, 0)
    assert np.all(lastown <= t)
    row = {"sym": sym, "t": t, "n_own": cv[b] - cv[a], "n_tgt": cv[c] - cv[b], "n_own4": cv[a4] - cv[a],
           "O": cnt[4.0][b] - cnt[4.0][a], "N": cnt[4.0][c] - cnt[4.0][b], "Oup": cup[b] - cup[a], "Nup": cup[c] - cup[b],
           "O4": cnt[4.0][a4] - cnt[4.0][a], "O3": cnt[3.0][b] - cnt[3.0][a], "N3": cnt[3.0][c] - cnt[3.0][b],
           "O5": cnt[5.0][b] - cnt[5.0][a], "N5": cnt[5.0][c] - cnt[5.0][b]}
    return pl.DataFrame(row).filter((pl.col("n_own") >= own_min) & (pl.col("n_tgt") >= tgt_min))


def _seg(r: dict) -> dict:
    return {k: {kk: r["seg"][k].get(kk) for kk in ("mean_d", "t_hln", "p_gt", "n_origins", "coin_origins")} for k in ("llm_in_sample", "clean_holdout")}


def d_tailx_w60() -> dict:
    from ai_trader.research.tailx import common as TC
    from ai_trader.research.tailx import model as TM

    tab0 = pl.read_parquet(TC.out("tab_P1.parquet"))
    zd = TM.load_zd()
    z = np.load(TC.out("zs_P1.npz"))
    zev, zz = z["ev"], z["z"]
    rows180 = [_origin_rows(s, *zd[s], 180, 3600) for s in TC.P1]
    tab180 = pl.concat([r for r in rows180 if r.height]).select(tab0.columns)
    a = tab180.sort("sym", "t")
    b = tab0.sort("sym", "t")
    same = a.shape == b.shape and all(a[c].cast(pl.Float64).to_list() == b[c].cast(pl.Float64).to_list() if c != "sym" else a[c].to_list() == b[c].to_list() for c in a.columns)
    model = json.loads((TC.OUT / "model.json").read_text(encoding="utf-8"))
    r180 = TM.walk_nb(tab180, zev, zz, TC.LAKE_END)
    rep = {k: abs(r180["seg"][k]["mean_d"] - model["primary"]["seg"][k]["mean_d"]) for k in ("llm_in_sample", "clean_holdout")}
    # (a) 60-day window on the 180-day table's origins
    rows60a = []
    for s in TC.P1:
        ts = tab0.filter(pl.col("sym") == s)["t"].to_numpy().astype(np.int64)
        if len(ts):
            r = _origin_rows(s, *zd[s], 60, 1200, t_override=ts)
            if r.height:
                rows60a.append(r)
    tab60a = pl.concat(rows60a).select(tab0.columns)
    r60a = TM.walk_nb(tab60a, zev, zz, TC.LAKE_END)
    rows60b = [_origin_rows(s, *zd[s], 60, 1200) for s in TC.P1]
    tab60b = pl.concat([r for r in rows60b if r.height]).select(tab0.columns)
    r60b = TM.walk_nb(tab60b, zev, zz, TC.LAKE_END)
    g180 = r180["seg"]["llm_in_sample"]["mean_d"]
    g60 = r60a["seg"]["llm_in_sample"]["mean_d"]
    ratio = g60 / g180 if g180 else float("nan")
    res = {"rebuild_equal_tab_P1": bool(same), "rows": {"180": tab180.height, "60_same_origins": tab60a.height, "60_own_origins": tab60b.height, "tab_P1": tab0.height},
           "reproduce_model_primary_absdiff": rep, "w180": _seg(r180), "w60_same_origins": _seg(r60a), "w60_own_origins": _seg(r60b),
           "ratio_IS": ratio, "ratio_HO": (r60a["seg"]["clean_holdout"]["mean_d"] / r180["seg"]["clean_holdout"]["mean_d"]) if r180["seg"]["clean_holdout"]["mean_d"] else None}
    assert same and max(rep.values()) < 1e-9, (same, rep)
    res.update({"result": "descriptive", "premise": "confirmed" if ratio >= 0.5 else "moved", "fix_class": None, "rate": ratio,
                "rate_text": f"IS gain 60 d / 180 d = {g60:.4f} / {g180:.4f} = {ratio:.2f} (same origins)",
                "impact": f"60-day window IS gain {g60:+.4f} (t {r60a['seg']['llm_in_sample']['t_hln']:.2f}) vs 180-day {g180:+.4f} "
                          f"(t {r180['seg']['llm_in_sample']['t_hln']:.2f}); HO {r60a['seg']['clean_holdout']['mean_d']:+.4f} vs {r180['seg']['clean_holdout']['mean_d']:+.4f}"})
    C.save("D-TAILX-W60.json", res)
    return res


# ================================================================================================ D-DBT-FUND-QA
def d_dbt_fund_qa() -> dict:
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '500MB'")
    lk.con.execute("SET threads = 1")
    cut = C.AS_OF_DT
    res = {"entities": {}}
    for ent in ("BTC", "ETH"):
        e = {}
        ser = {}
        for sid in ("perp_funding_1h", "perp_funding_8h"):
            d = lk.read_asof("alt_series", cut, symbols=[ent], filters={"source": "deribit", "series_id": sid}, columns=["event_ts", "value", "known_ts"])
            d = d.filter(pl.col("known_ts") < cut).sort("event_ts")
            t = d["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
            v = d["value"].to_numpy().astype(float)
            ser[sid] = (t, v)
            dt_ = np.diff(t)
            grid = np.arange(t.min(), t.max() + 1, C.H1) if len(t) else np.array([])
            e[sid] = {"rows": len(t), "first": C.iso(t.min()) if len(t) else None, "last": C.iso(t.max()) if len(t) else None,
                      "step_mode_h": float(pd.Series(dt_ / C.H1).mode().iloc[0]) if len(dt_) else None, "missing_hours": int(len(grid) - len(np.unique(t))),
                      "missing_share": float((len(grid) - len(np.unique(t))) / max(len(grid), 1)), "longest_gap_h": float(dt_.max() / C.H1) if len(dt_) else None,
                      "nan_values": int((~np.isfinite(v)).sum()), "median_abs": float(np.nanmedian(np.abs(v))), "pos_share": float(np.nanmean(v > 0)),
                      "zero_share": float(np.nanmean(v == 0)), "known_lag_q_min": q((d["known_ts"].dt.epoch("ms").to_numpy() - t) / C.MIN)}
        t1, v1 = ser["perp_funding_1h"]
        t8, v8 = ser["perp_funding_8h"]
        m1 = dict(zip(t1.tolist(), v1.tolist(), strict=True))
        al = {}
        for name, offs in (("(T-8h, T]", range(0, 8)), ("[T-8h, T)", range(1, 9)), ("[T, T+8h)", range(-7, 1))):
            n_all = n_eq = 0
            diffs = []
            for T, val in zip(t8.tolist(), v8.tolist(), strict=True):
                ks = [T - j * C.H1 for j in offs]
                if all(k in m1 for k in ks):
                    s = sum(m1[k] for k in ks)
                    n_all += 1
                    ok = abs(s - val) <= 1e-12 * max(abs(val), abs(s), 1e-12) or abs(s - val) < 1e-15
                    n_eq += int(ok)
                    diffs.append(abs(s - val))
            al[name] = {"rows_all8": n_all, "equal": n_eq, "share": n_eq / max(n_all, 1), "max_abs_diff": float(max(diffs)) if diffs else None,
                        "p99_abs_diff": float(np.quantile(diffs, 0.99)) if diffs else None}
        # ratio test 8h vs 1h x 8 (units)
        e["identity_8h_sum_1h"] = al
        e["annualised_mean_8h"] = float(np.nanmean(v8) * 3 * 365)
        e["annualised_mean_1h"] = float(np.nanmean(v1) * 24 * 365)
        # FCAP pin rule as coded: r8 == 0.0001 on every print in (t - 24 h, t]
        on8 = t8 % (8 * C.H1) == 0
        pinned = []
        for T in t8[on8]:
            lo, hi = np.searchsorted(t8, T - 24 * C.H1, side="right"), np.searchsorted(t8, T, side="right")
            w = v8[lo:hi]
            pinned.append(len(w) > 0 and bool(np.all(np.abs(w - 0.0001) <= 1e-12)))
        e["eight_h_rows_on_8h_grid"] = int(on8.sum())
        e["pin_rule_marks"] = int(sum(pinned))
        e["pin_rule_share"] = float(np.mean(pinned)) if pinned else None
        vc = pd.Series(np.round(v8, 10)).value_counts()
        e["modal_8h_value"] = float(vc.index[0]) if len(vc) else None
        e["modal_8h_share"] = float(vc.iloc[0] / len(v8)) if len(vc) else None
        o8 = t8[on8]
        prior = np.searchsorted(o8, o8, side="left")
        e["origins_8h_with_135_prior"] = int((prior >= 135).sum())
        ho0 = CUT_MS
        e["HO_origins_8h"] = int(((o8 >= ho0) & (o8 + 72 * C.H1 <= C.AS_OF)).sum())
        e["IS_origins_8h"] = int(((o8 < ho0 - 72 * C.H1) & (prior >= 135)).sum())
        res["entities"][ent] = e
    bars = {}
    for ent in ("BTC", "ETH"):
        for sym in (f"{ent}-PERPETUAL", f"{ent}USD", f"{ent}USDT", ent):
            b = lk.read_asof("bars", cut, symbols=[sym], filters={"venue": "deribit", "freq": "1h"}, columns=["symbol", "event_ts"])
            if b.height:
                bars[ent] = {"symbol": sym, "bars": b.height, "first": str(b["event_ts"].min()), "last": str(b["event_ts"].max())}
                break
    res["deribit_1h_bars"] = bars
    res["oi"] = "no Deribit open interest series in the lake (F1-lite drops OI)"
    best = {ent: max(e["identity_8h_sum_1h"].items(), key=lambda kv: kv[1]["share"]) for ent, e in res["entities"].items()}
    share = min(b[1]["share"] for b in best.values())
    miss = max(e[s]["missing_share"] for e in res["entities"].values() for s in ("perp_funding_1h", "perp_funding_8h"))
    prem = "confirmed" if (share >= 0.99 and miss < 0.01) else ("wrong" if miss >= 0.05 else "moved")
    res["best_alignment"] = {k: v[0] for k, v in best.items()}
    res.update({"result": "descriptive", "premise": prem, "fix_class": None, "rate": share,
                "rate_text": f"min over coins of the 8h rows equal to the sum of their eight 1h prints (best alignment) = {share:.4f}",
                "impact": f"alignment {res['best_alignment']}; max missing-hour share {miss:.4f}; pin rule marks "
                          f"{[res['entities'][e]['pin_rule_share'] for e in ('BTC', 'ETH')]}; Deribit 1h bars {bars}"})
    C.save("D-DBT-FUND-QA.json", res)
    return res


# ================================================================================================ D-FUTRV-LIST / D-FUT-OHLC
SPREADS = [
    ("RB_CL", "gasoline crack", ("RB", 42.0), ("CL", 1.0)), ("HO_CL", "heating-oil crack", ("HO", 42.0), ("CL", 1.0)),
    ("CRUSH", "soybean board crush (ZM x 0.022 + ZL x 0.11) / ZS", ("ZM+ZL", None), ("ZS", 1.0)),
    ("GC_SI", "gold / silver", ("GC", 1.0), ("SI", 1.0)), ("GC_PL", "gold / platinum", ("GC", 1.0), ("PL", 1.0)),
    ("PL_PA", "platinum / palladium", ("PL", 1.0), ("PA", 1.0)), ("HG_GC", "copper / gold", ("HG", 1.0), ("GC", 1.0)),
    ("ZC_ZW", "corn / wheat", ("ZC", 1.0), ("ZW", 1.0)), ("GF_LE", "feeder / live cattle", ("GF", 1.0), ("LE", 1.0)),
    ("ZT_ZN", "2y / 10y curve (trailing-beta weighted)", ("ZT", 1.0), ("ZN", 1.0)), ("ZN_ZB", "10y / 30y curve (trailing-beta weighted)", ("ZN", 1.0), ("ZB", 1.0)),
    ("ES_NQ", "equity size / style", ("ES", 1.0), ("NQ", 1.0)), ("ES_RTY", "large / small cap", ("ES", 1.0), ("RTY", 1.0)),
    ("ES_YM", "S&P / Dow", ("ES", 1.0), ("YM", 1.0)), ("6E_6S", "EUR / CHF", ("6E", 1.0), ("6S", 1.0)), ("6A_6N", "AUD / NZD", ("6A", 1.0), ("6N", 1.0)),
    ("6E_6B", "EUR / GBP", ("6E", 1.0), ("6B", 1.0)), ("6A_6C", "AUD / CAD", ("6A", 1.0), ("6C", 1.0)), ("NG_CL", "gas / oil", ("NG", 1.0), ("CL", 1.0)),
]
YM = ("YM=F", "Equity", "F", "USD", 5, 1.0, "HMUZ", 15)


def _leg_frames(codes) -> dict:
    from ai_trader.research.trendsr import data as D

    out = {}
    had = "YM" in D.UNIVERSE
    if not had:
        D.UNIVERSE["YM"] = YM                                 # in-memory copy only, as v11u.common.panel_frames
    try:
        for c in codes:
            out[c] = D.roll_frame(c, mode="cal")
    finally:
        if not had:
            D.UNIVERSE.pop("YM", None)
    return out


def d_futrv_list() -> dict:
    from ai_trader.research.trendsr import data as D

    codes = sorted({"RB", "HO", "CL", "ZM", "ZL", "ZS", "GC", "SI", "PL", "PA", "HG", "ZC", "ZW", "GF", "LE", "ZT", "ZN", "ZB", "ES", "NQ", "RTY",
                    "YM", "6E", "6S", "6A", "6N", "6B", "6C", "NG"})
    fr = _leg_frames(codes)
    uni = dict(D.UNIVERSE)
    uni["YM"] = YM
    IS0, IS1, CUT = pd.Timestamp("2005-01-04"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-01")
    rows = []
    for sid, ident, (a, _wa), (b, _wb) in SPREADS:
        legs = ["ZM", "ZL"] + [b] if a == "ZM+ZL" else [a, b]
        idx = None
        for lg in legs:
            ix = fr[lg].index
            idx = ix if idx is None else idx.intersection(ix)
        union = None
        for lg in legs:
            ix = fr[lg].index[fr[lg].index >= idx.min()]
            union = ix if union is None else union.union(ix)
        rolls = pd.DataFrame({lg: fr[lg]["roll"].reindex(idx).fillna(False).astype(bool) for lg in legs})
        nroll = rolls.sum(axis=1)
        one = (nroll == 1)
        both = (nroll >= 2)
        anyr = (nroll >= 1).astype(int)
        cross20 = anyr.rolling(20, min_periods=20).max().fillna(0).astype(bool)
        isx, hox = (idx >= IS0) & (idx <= IS1), idx >= CUT
        rows.append({"id": sid, "identity": ident, "legs": legs,
                     "multipliers": {lg: uni[lg][4] for lg in legs}, "cycles": {lg: uni[lg][6] for lg in legs}, "anchors": {lg: uni[lg][7] for lg in legs},
                     "first_common": str(idx.min().date()), "overlap_sessions": len(idx), "overlap_IS": int(isx.sum()), "overlap_HO": int(hox.sum()),
                     "one_leg_roll_days_IS": int((one & isx).sum()), "both_leg_roll_days_IS": int((both & isx).sum()),
                     "windows20_crossing_roll_share_IS": float(cross20[isx].mean()) if isx.any() else None,
                     "missing_session_share": {lg: float(1 - len(fr[lg].index.intersection(union)) / max(len(union), 1)) for lg in legs}})
    n_ok = sum(r["overlap_IS"] >= 2520 for r in rows)
    res = {"spreads": rows, "n_spreads": len(rows), "n_ok_2520": n_ok, "note": "counts only; no level, change, variance or stationarity statistic computed",
           "result": "descriptive", "premise": "confirmed" if n_ok >= 15 else "moved", "fix_class": None, "rate": n_ok / len(rows),
           "rate_text": f"{n_ok} / {len(rows)} spreads with >= 2,520 overlapping IS sessions",
           "impact": "short spreads: " + ", ".join(f"{r['id']} ({r['overlap_IS']})" for r in rows if r["overlap_IS"] < 2520)}
    C.save("D-FUTRV-LIST.json", res)
    return res


def d_fut_ohlc() -> dict:
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import run as RR

    fr, meta = RR.futures_frames("cal", "FS")
    codes = sorted(fr) + ["YM"]
    yfr = _leg_frames(["YM"])
    IS0, IS1, CUT = pd.Timestamp("2005-01-04"), pd.Timestamp("2026-06-30"), pd.Timestamp("2026-07-01")
    res = {"markets": {}}
    dropped = []
    for c in codes:
        tk = YM[0] if c == "YM" else D.UNIVERSE[c][0]
        d = D.load_px(tk)
        d = d[d.index >= IS0]
        o, h, l, cl = (d[x].astype(float) for x in ("open", "high", "low", "close"))
        tol = 1e-9
        incons = (h < np.maximum(o, cl) * (1 - tol)) | (l > np.minimum(o, cl) * (1 + tol))
        hl = h == l
        flat4 = hl & (o == cl) & (o == h)
        rep = (h == h.shift(1)) & (l == l.shift(1))
        bad_o = ~np.isfinite(o) | (o <= 0) | (o == cl)
        f = yfr["YM"] if c == "YM" else fr[c]
        roll = f["roll"].reindex(d.index).fillna(False).astype(bool) if "roll" in f else pd.Series(False, index=d.index)
        row = {"tier": "F" if c == "YM" else meta[c]["tier"]}
        for lab, m in (("IS", (d.index <= IS1)), ("HO", d.index >= CUT)):
            n = int(m.sum())
            row[lab] = {"sessions": n, "inconsistent": float(incons[m].mean()) if n else None, "h_eq_l": float(hl[m].mean()) if n else None,
                        "flat_ohlc": float(flat4[m].mean()) if n else None, "repeated_range": float(rep[m].mean()) if n else None,
                        "bad_open": float(bad_o[m].mean()) if n else None, "roll_days": int(roll[m].sum())}
        i = row["IS"]
        degen = (hl | rep)[d.index <= IS1].mean() if i["sessions"] else 1.0
        row["degenerate_IS"] = float(degen)
        row["drop"] = bool(i["sessions"] == 0 or i["inconsistent"] > 0.01 or degen > 0.05)
        if row["drop"]:
            dropped.append(c)
        res["markets"][c] = row
    keep = len(codes) - len(dropped)
    res.update({"dropped": dropped, "kept": keep, "result": "descriptive", "premise": "confirmed" if keep >= 35 else "moved", "fix_class": None,
                "rate": len(dropped) / len(codes), "rate_text": f"{len(dropped)} / {len(codes)} markets dropped (IS inconsistent > 1 % or degenerate > 5 %)",
                "impact": f"dropped {dropped}; {keep} remain for OSA-FUTVOL-RANGE"})
    C.save("D-FUT-OHLC.json", res)
    return res


# ================================================================================================ D-ALLPERP-PIT
def d_allperp_pit() -> dict:
    base = R / "allperp"
    u = json.loads((base / "universe.json").read_text(encoding="utf-8"))
    start = int(u["start_ms"])
    syms = u["symbols"]
    halves = {"IS1": ("2024-12-01", "2025-09-01"), "IS2": ("2025-09-01", "2026-07-01"), "HO1": ("2026-07-01", "2026-10-01"), "HO2": ("2026-10-01", "2026-12-29")}
    rows = []
    for s, m in syms.items():
        p = base / "kline_1d" / f"{s}.parquet"
        closed = m.get("status") != "Trading" or m.get("end_ms") is not None
        r = {"sym": s, "closed": bool(closed), "status": m.get("status"), "launch_ms": m.get("launch_ms"), "end_ms": m.get("end_ms")}
        if not p.exists():
            r["no_file"] = True
            rows.append(r)
            continue
        k = pl.read_parquet(p).sort("ts")
        ts = k["ts"].to_numpy().astype(np.int64)
        o, h, l, c, v = (k[x].to_numpy().astype(float) for x in ("open", "high", "low", "close", "volume"))
        day = ts // C.DAY
        r.update({"no_file": False, "klines": len(ts), "dup_days": int(len(day) - len(np.unique(day))),
                  "missing_days": int((day.max() - day.min() + 1) - len(np.unique(day))) if len(day) else 0,
                  "filler": int(((o == h) & (h == l) & (l == c) & (v == 0)).sum()), "zero_vol": int((v == 0).sum())})
        lm = m.get("launch_ms")
        if lm and int(lm) > start and len(day):
            r["launch_vs_first_days"] = int(day.min() - int(lm) // C.DAY)
        em = m.get("end_ms")
        if closed and em and len(day):
            r["last_vs_end_days"] = int(day.max() - int(em) // C.DAY)
        if closed and not em and len(day):
            r["closed_no_end_ms"] = True
            r["last_kline"] = C.iso(int(ts.max()))
        valid = ~((o == h) & (h == l) & (l == c) & (v == 0))
        dts = pd.to_datetime(ts, unit="ms")
        wk = dts.dayofweek >= 5
        for hk, (a, b) in halves.items():
            mm = (dts >= a) & (dts < b) & valid
            r[f"wkend_{hk}"] = int((mm & wk).sum())
            r[f"wkday_{hk}"] = int((mm & ~wk).sum())
        rows.append(r)
    df = pd.DataFrame(rows)
    lv = df["launch_vs_first_days"].dropna() if "launch_vs_first_days" in df else pd.Series(dtype=float)
    le = df["last_vs_end_days"].dropna() if "last_vs_end_days" in df else pd.Series(dtype=float)
    elig = {}
    for hk in halves:
        e = (df.get(f"wkend_{hk}", 0) >= 30) & (df.get(f"wkday_{hk}", 0) >= 60)
        elig[hk] = {"all": int(e.sum()), "closed": int((e & df.closed).sum()), "surviving": int((e & ~df.closed).sum())}
    both_is = (df.get("wkend_IS1", 0) >= 30) & (df.get("wkday_IS1", 0) >= 60) & (df.get("wkend_IS2", 0) >= 30) & (df.get("wkday_IS2", 0) >= 60)
    both_ho = (df.get("wkend_HO1", 0) >= 30) & (df.get("wkday_HO1", 0) >= 60) & (df.get("wkend_HO2", 0) >= 30) & (df.get("wkday_HO2", 0) >= 60)
    res = {"perps": len(df), "closed": int(df.closed.sum()), "no_file": int(df.no_file.sum()),
           "launch_after_start": int(len(lv)), "launch_same_day": int((lv == 0).sum()), "launch_first_later": int((lv > 0).sum()),
           "launch_first_earlier": int((lv < 0).sum()), "launch_vs_first_q": q(lv, (0.5, 0.9, 0.99)),
           "closed_with_end": int(len(le)), "last_vs_end_q": q(le, (0.01, 0.5, 0.99)), "last_within_1d_of_end": int((le.abs() <= 1).sum()),
           "closed_no_end_ms": int(df.get("closed_no_end_ms", pd.Series(dtype=bool)).fillna(False).sum()) if "closed_no_end_ms" in df else 0,
           "dup_days": int(df.get("dup_days", pd.Series([0])).fillna(0).sum()), "missing_days": int(df.get("missing_days", pd.Series([0])).fillna(0).sum()),
           "perps_with_missing_days": int((df.get("missing_days", pd.Series([0])).fillna(0) > 0).sum()),
           "filler_bars": int(df.get("filler", pd.Series([0])).fillna(0).sum()), "zero_vol_bars": int(df.get("zero_vol", pd.Series([0])).fillna(0).sum()),
           "eligible_per_half": elig, "eligible_both_IS": int(both_is.sum()), "eligible_both_IS_closed": int((both_is & df.closed).sum()),
           "eligible_both_HO": int(both_ho.sum())}
    prem = "confirmed" if (res["eligible_both_IS"] >= 300 and res["eligible_both_IS_closed"] > 0) else "moved"
    rate = res["launch_same_day"] / max(res["launch_after_start"], 1)
    res.update({"result": "descriptive", "premise": prem, "fix_class": None, "rate": rate,
                "rate_text": f"{res['launch_same_day']} / {res['launch_after_start']} perps launched after 2024-12-01 have their first kline on the listing day",
                "impact": f"eligible in both IS halves {res['eligible_both_IS']} ({res['eligible_both_IS_closed']} closed), both HO halves {res['eligible_both_HO']}; "
                          f"closed perps' last kline within 1 day of end_ms {res['last_within_1d_of_end']} / {res['closed_with_end']}"})
    C.save("D-ALLPERP-PIT.json", res)
    return res


# ================================================================================================ D-OPT-HASH
OPT_DIRS = ("options", "options_eth", "deribit_ticks", "tardis_deribit")


def _stat_all() -> dict:
    out = {}
    for dname in OPT_DIRS:
        root = R / dname
        for dp, _dn, fn in os.walk(root):
            for f in sorted(fn):
                p = os.path.join(dp, f)
                st = os.stat(p)
                out[os.path.relpath(p, R).replace("\\", "/")] = (st.st_size, st.st_mtime_ns)
    return out


def d_opt_hash() -> dict:
    before = _stat_all()
    man = C.guard(C.OUT / "opt_manifest.jsonl")
    per = {d: {"files": 0, "bytes": 0} for d in OPT_DIRS}
    with man.open("w", encoding="utf-8", newline="\n") as g:
        for rel in sorted(before):
            size, mt = before[rel]
            h = hashlib.sha256()
            with open(R / rel, "rb") as f:
                while True:
                    b = f.read(1 << 20)
                    if not b:
                        break
                    h.update(b)
            g.write(json.dumps({"path": rel, "bytes": size, "mtime_ns": mt, "sha256": h.hexdigest()}) + "\n")
            dname = rel.split("/")[0]
            per[dname]["files"] += 1
            per[dname]["bytes"] += size
    after = _stat_all()
    same = before == after
    mh = hashlib.sha256(man.read_bytes()).hexdigest()
    n = len(before)
    res = {"per_folder": per, "files": n, "bytes": int(sum(v[0] for v in before.values())), "manifest": "data/research/ideation13/opt_manifest.jsonl",
           "manifest_sha256": mh, "stat_unchanged": bool(same), "changed": sorted(set(before.items()) ^ set(after.items()))[:10],
           "result": "match" if same else "mismatch", "premise": None, "fix_class": None, "rate": 1.0, "rate_text": f"{n} / {n} files hashed",
           "impact": f"{n} files, {sum(v[0] for v in before.values()) / 1e6:.1f} MB; manifest sha256 {mh[:16]}; stat before = after: {same}"}
    C.save("D-OPT-HASH.json", res)
    return res


# ================================================================================================ D-V1C-LKCAL
def d_v1c_lkcal() -> dict:
    from ai_trader.research.bookv1 import v1c as VC

    bk = VC.books("v1b")
    K = 3
    series = {"L_CRYPTO_c_CRYPTO": bk["L_CRYPTO"] * bk["c_CRYPTO"], "L_FUT_c_FUT": bk["L_FUT"] * bk["c_FUT"],
              "M_b_uncapped": bk["M"] * sum(bk[f"L_{k}"] * bk[f"c_{k}"] for k in ("CRYPTO", "FUT", "CARRY")) / K, "v1c": bk["v1c"]}
    IS0, CUT, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-22")
    res = {"series": {}}
    for nm, x in series.items():
        x = x.loc[:END]
        fwd = x[::-1].rolling(60, min_periods=60).std()[::-1].shift(-1) * math.sqrt(365) / 0.10
        row = {}
        for lab, (a, b) in (("IS", (IS0, CUT - pd.Timedelta(days=1))), ("HO", (CUT, END))):
            r = fwd.loc[a:b].dropna()
            row[lab] = {"days": len(r), "median": float(r.median()) if len(r) else None, "p10": float(r.quantile(0.1)) if len(r) else None,
                        "p90": float(r.quantile(0.9)) if len(r) else None, "below_0.7": float((r < 0.7).mean()) if len(r) else None,
                        "above_1.4": float((r > 1.4).mean()) if len(r) else None}
            row[lab]["outside"] = (row[lab]["below_0.7"] or 0) + (row[lab]["above_1.4"] or 0) if len(r) else None
        res["series"][nm] = row
    for k in ("CRYPTO", "FUT"):
        L = bk[f"L_{k}"].loc[IS0:CUT - pd.Timedelta(days=1)]
        res[f"L_{k}_at_cap4_IS"] = float((L >= 4.0 - 1e-12).mean())
        res[f"L_{k}_zero_IS"] = float((L == 0).mean())
    gross = any(not (0.7 <= v["IS"]["median"] <= 1.4) or v["IS"]["outside"] > 0.5 for v in res["series"].values() if v["IS"]["median"] is not None)
    c = res["series"]["L_CRYPTO_c_CRYPTO"]["IS"]
    res.update({"result": "descriptive", "premise": None, "fix_class": "user-decision" if gross else None, "gross": bool(gross), "rate": c["outside"],
                "rate_text": f"IS days with the crypto normaliser's forward 60-day vol ratio outside [0.7, 1.4]: {c['outside']:.3f}",
                "impact": "; ".join(f"{k} IS median {v['IS']['median']:.2f} (outside {v['IS']['outside']:.2f}), HO {v['HO']['median'] if v['HO']['median'] is None else round(v['HO']['median'], 2)}"
                                    for k, v in res["series"].items())})
    C.save("D-V1C-LKCAL.json", res)
    return res


# ================================================================================================ D-V1C-DEBIAS3
def d_v1c_debias3() -> dict:
    from ai_trader.research.bookv1 import v1c as VC
    from ai_trader.research.v11u import book as UB
    from ai_trader.research.v11u import common as UC
    from ai_trader.research.v1ch import book as VB
    from ai_trader.research.v1ch import common as V
    from ai_trader.research.v1ch import futures as FU
    from ai_trader.research.v1ch import odds as OD
    from ai_trader.research.v1ch import select as SE

    par = C.load("D-V11-PARAM.json")
    spc = C.load("D-SPECA-PCTL.json")
    hF_raw, hC_raw = par["h_F"]["primary_official_minus_grid_median_95"], spc["h_C"]["primary_all23_meanR_nbr_median"]
    hF, hC = max(hF_raw, 0.0), max(hC_raw, 0.0)
    S, med, _meta = VB.load()
    idx = S.index
    liq = SE.mask(idx, S.columns, SE.liq_sets(med))
    st = pd.read_parquet(UC.OUT / "streams.parquet")
    v11book = json.loads((UC.OUT / "book.json").read_text(encoding="utf-8"))
    ubooks = pd.read_parquet(UC.OUT / "books.parquet")
    is_ = lambda x: V.seg(x, V.IS0, V.CUT - pd.Timedelta(days=1))  # noqa: E731
    ho_ = lambda x: V.seg(x, V.CUT, V.END)  # noqa: E731

    def vf(x: pd.Series) -> pd.Series:
        return V.vol_scale_daily(UB.fut_stream(x).to_frame("F"))["F"]

    S_is = S.loc[V.IS0:V.CUT - pd.Timedelta(days=1)]
    m_pool = float(np.nanmean(S_is.to_numpy()))

    def coins_adj(h: float) -> pd.DataFrame:
        return S - h * m_pool * S.notna()

    Vc0 = V.vol_scale_daily(S)
    fut0 = st["PIT-LIQ50"]

    def book(hc: float, hf: float, fut=None) -> pd.Series:
        Vc = Vc0 if hc == 0 else V.vol_scale_daily(coins_adj(hc))
        f = fut if fut is not None else (fut0 if hf == 0 else FU.dsr_shift(fut0, hf, lo=UC.IS0, hi=UC.IS1))
        return V.compose_analog(Vc, liq, vf(f))

    b00 = book(0.0, 0.0)
    recon = float((b00 - ubooks["LIQ6-H|PIT-LIQ50"].reindex(b00.index)).abs().max())
    S_off = v11book["S_off_v1cP_IS2022"]
    A6 = v11book["analog_sharpes"]["SIX|OFFICIAL"]["IS"]
    S_d2 = v11book["primary"]["S_d2"]
    S_d2_chk = S_off - (A6 - V.sharpe(is_(b00)))
    out = {"h_F_raw": hF_raw, "h_C_raw": hC_raw, "h_F": hF, "h_C": hC, "m_pool_coin_IS": m_pool, "recon_books_max_abs": recon,
           "S_off": S_off, "A_SIX_V11": A6, "S_d2_published": S_d2, "S_d2_recomputed_absdiff": abs(S_d2_chk - S_d2)}
    assert recon < 1e-12 and abs(S_d2_chk - S_d2) < 1e-12, (recon, S_d2_chk, S_d2)
    variants = {"both": (hC, hF), "fut_only": (0.0, hF), "crypto_only": (hC, 0.0)}
    A = {}
    for nm, (hc, hf) in variants.items():
        b = book(hc, hf)
        A[nm] = {"IS": V.sharpe(is_(b)), "HO": V.sharpe(ho_(b))}
    A0 = V.sharpe(is_(b00))
    S_d3 = S_off - (A6 - A["both"]["IS"])
    dF, dC = A0 - A["fut_only"]["IS"], A0 - A["crypto_only"]["IS"]
    out.update({"A_LIQ6H_PITLIQ50": A0, "analogs": A, "S_d3": S_d3, "delta_param_F": dF, "delta_param_C": dC,
                "interaction": (A0 - A["both"]["IS"]) - dF - dC, "param_share_of_S_d2": (S_d2 - S_d3) / S_d2})
    # arms
    arms = {}
    for nm, (hc, hf) in {"signed": (hC_raw, hF_raw), "fut_ensemble": (hC, max(par["h_F"]["official_minus_ensemble"], 0.0)),
                         "fut_walk_forward": (hC, max(par["h_F"]["official_minus_walk_forward_2010"], 0.0)),
                         "crypto_six": (max(spc["h_C"]["six_meanR"], 0.0), hF), "crypto_sharpe": (max(spc["h_C"]["all23_sharpe"], 0.0), hF),
                         "crypto_walk_forward": (max(spc["h_C"]["all23_walk_forward_hood7"], 0.0), hF),
                         "posthoc_crypto_common8": (max(spc["h_C"]["posthoc_common8_meanR"], 0.0), hF),
                         "posthoc_crypto_common8_sharpe": (max(spc["h_C"]["posthoc_common8_sharpe"], 0.0), hF),
                         "posthoc_crypto_common8_signed": (spc["h_C"]["posthoc_common8_meanR"], hF),
                         "posthoc_crypto_common_six4": (max(spc["h_C"]["posthoc_common_six4_meanR"], 0.0), hF)}.items():
        if nm == "signed" and hf < 0:
            f = FU.dsr_shift(fut0, hf, lo=UC.IS0, hi=UC.IS1)
            b = V.compose_analog(V.vol_scale_daily(coins_adj(hc)), liq, vf(f))
        else:
            b = book(hc, hf)
        arms[nm] = {"h_C": hc, "h_F": hf, "S_d3": S_off - (A6 - V.sharpe(is_(b)))}
    out["arms"] = arms
    # interval: V11U's S_d2 bootstrap shifted
    boot = np.load(UC.OUT / "S_d2_boot_primary.npy")
    boot = boot[np.isfinite(boot)]
    b3 = boot - (S_d2 - S_d3)
    out["S_d3_interval80"] = [float(np.quantile(b3, 0.10)), float(np.quantile(b3, 0.90))]
    out["S_d3_interval90"] = [float(np.quantile(b3, 0.05)), float(np.quantile(b3, 0.95))]
    out["restated_1.40"] = v11book["S_off_v1c_IS2021"] - (A6 - A["both"]["IS"])
    # odds (V11U's code path)
    o = VC.books("v1bP")["v1c"].loc[V.OFF0:V.CUT - pd.Timedelta(days=1)].fillna(0.0).to_numpy(float)
    sd_d = float(o.std(ddof=1))
    z = (o - o.mean()) / sd_d
    pidx = OD.path_idx(len(z), V.H_DAYS, OD.N_PATHS)
    rng = np.random.default_rng(V.SEED + 1)
    S_pred = rng.choice(boot, size=OD.N_PATHS, replace=True) - (S_d2 - S_d3)
    thr = {"Fc": V.THR_C, "Fb": V.THR_B, "FcP": UB.THR_FCP}
    odds = {}
    for nm, Sv in (("S_d3", S_d3), ("S_d3_p10", out["S_d3_interval80"][0]), ("S_d3_p90", out["S_d3_interval80"][1]), ("S_d2", S_d2), ("PREDICTIVE_S_d3", S_pred)):
        X = OD.simulate(z, sd_d, pidx, Sv)
        odds[nm] = {}
        for rk, th in thr.items():
            r = OD.rules(X, th)
            odds[nm][rk] = {k: r[k] for k in ("P_success", "P_inconclusive", "P_contradicts", "P_K2")}
    out["odds"] = odds
    # DSR: V[SR] over the 96 FUT parameter streams composed into the LIQ6-H analog
    grid = pd.read_parquet(C.OUT / "v11grid.parquet")
    srs = []
    for col in grid.columns:
        b = V.compose_analog(Vc0, liq, vf(grid[col]))
        srs.append(V.sharpe(is_(b)))
    var_sr = float(np.var(srs, ddof=1))
    from scipy.stats import norm

    off_is = is_(VC.books("v1bP")["v1c"])
    n_obs = len(off_is)
    N_T, N_P = C.n_trials("TREND"), C.n_trials("PROGRAM")
    dsr = {"var_sr_96_fut_books": var_sr, "n_obs": n_obs, "book_sharpes_96_q": q(srs, (0.05, 0.5, 0.95))}
    for lab, N in (("TREND", N_T), ("PROGRAM", N_P)):
        s0 = FU.sr0(var_sr, N)
        for nm, sr in (("official", S_off), ("S_d3", S_d3)):
            dsr[f"{nm}_N_{lab}"] = {"N": N, "SR0": s0, "DSR": float(norm.cdf((sr - s0) / math.sqrt(365) * math.sqrt(n_obs - 1)))}
    out["dsr"] = dsr
    fix = S_d3 < 0.75
    out.update({"result": "descriptive", "premise": None, "fix_class": "user-decision" if fix else None, "rate": out["param_share_of_S_d2"],
                "rate_text": f"(S_d2 - S_d3) / S_d2 = ({S_d2:.3f} - {S_d3:.3f}) / {S_d2:.3f}",
                "impact": f"S_d3 {S_d3:.2f} (80 % {out['S_d3_interval80'][0]:.2f}-{out['S_d3_interval80'][1]:.2f}); Fc predictive "
                          f"{odds['PREDICTIVE_S_d3']['Fc']['P_success']:.2f} / {odds['PREDICTIVE_S_d3']['Fc']['P_inconclusive']:.2f} / "
                          f"{odds['PREDICTIVE_S_d3']['Fc']['P_contradicts']:.2f}; h_F {hF:.3f}, h_C {hC:.3f}"})
    C.save("D-V1C-DEBIAS3.json", out)
    return out


RUNS = {"speca": d_speca_pctl, "futroll": d_fut_roll, "v11cap": d_v11_cap, "tfqa": d_tf_1h_qa, "tailx60": d_tailx_w60, "dbtfund": d_dbt_fund_qa,
        "futrv": d_futrv_list, "futohlc": d_fut_ohlc, "allperp": d_allperp_pit, "opthash": d_opt_hash, "lkcal": d_v1c_lkcal, "debias3": d_v1c_debias3}


if __name__ == "__main__":
    for k in sys.argv[1:]:
        t0 = time.time()
        try:
            r = RUNS[k]()
            C.log(k, "->", r.get("result"), r.get("premise"), "|", r.get("rate_text"), "|", r.get("impact"), f"({time.time() - t0:.0f}s)")
        except Exception as ex:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            C.log(k, "FAILED", repr(ex))
        gc.collect()
