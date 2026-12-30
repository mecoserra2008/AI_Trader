"""TFLONG stop replays (frozen at the premise commit): OSA-TFWIN-FACT, D-TFWIN-HIT, D-WKND-OPT.

Panels (read-only, through tfsessx.data's frozen D-EXT1H-QA rules): ES_F / NQ_F 1h kept bars (futures_panel: raw OHLC, house
1h sigma known at the bar open, ET hour, NYSE trade date, IS / HO by bar open vs 2026-07-01) and the ETF slot grid of IVV / QQQ /
NVDA / TQQQ (etf_slots: 7 cash slots per NYSE day, 09:30 .. 15:30 ET, early closes and missing bars NaN).

Stop arithmetic. Entry = the origin bar's open (futures, ETFs) or the Friday 16:00 ET bar's close (D-WKND-OPT, ES / NQ);
long and short stops at entry x exp(-/+ D); hit = the window bars' low / high reach the stop; y = (hit_long + hit_short) / 2.
Distances (sigma = house 1h sigma known at the origin; H window bars):
  none      D = k sigma sqrt(H)
  cash2     D = k sigma sqrt(sum_j c_j), c_j = 2 if window bar j is a NYSE cash bar else 1 (the cash factor sqrt 2 used as a
            forward-window factor; on the ETF slot grid every bar is cash, so it is a uniform sqrt 2)
  winsum    D = k sigma sqrt(sum_j f_j), f = the hour-profile factors (factors(): ES / NQ llm_in_sample 2024-08 .. 2026-06, per
            ET hour f_h = (sum r^2 / sum sigma^2 on hour-h bars) / (sum r^2 / sum sigma^2 on all bars); ETF slot factors from the
            same profile: slot s covers half of ES hours 9 + s and 10 + s, slot 0 also every ES hour from 16:00 the evening before
            to 09:00, slot 6 half of 15:00; normalised to a mean of 1 over the 7 slots)
  nospan    D as none, but placements whose window contains a 09:30 ET NYSE open are refused (futures: a window bar opening
            09:00 ET on an NYSE day; ETFs: a window bar after the origin that is a 09:30 slot)
Windows: OSA-TFWIN-FACT futures = consecutive clock hours (max step 1 h, no weekend: TFSESSX's grid), ETFs = consecutive
slots; D-TFWIN-HIT futures = consecutive kept bars with steps <= 2 h or a Friday -> Sunday weekend step (crosses the 17:00 ET
break and weekends), ETFs = consecutive slots.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from . import common as C
from . import stats as ST

FUT = ("ES_F", "NQ_F")
ETF_ALL = ("IVV", "QQQ", "NVDA", "TQQQ")
WIN_ETFS = ("IVV", "QQQ")
OPTIONS = ("none", "cash2", "winsum", "nospan")


def fut_panel(name: str) -> pl.DataFrame:
    from ai_trader.research.tfsessx import data as TD

    return TD.futures_panel(name).sort("t")


def etf_grid(name: str) -> pl.DataFrame:
    from ai_trader.research.tfsessx import data as TD

    return TD.etf_slots(TD.etf_panel(name)).sort("k")


def factors(fp: dict[str, pl.DataFrame]) -> dict:
    """Hour-profile factors on ES / NQ llm_in_sample scored bars (ds in FACT_IS), pooled."""
    q = pl.concat([fp[s] for s in FUT]).filter(pl.col("scored") & (pl.col("seg") == "IS") & (pl.col("ds") >= C.FACT_IS[0]) & (pl.col("ds") < C.FACT_IS[1]))
    q = q.with_columns((pl.col("r") ** 2).alias("r2"), (pl.col("sig") ** 2).alias("s2"))
    tot = q["r2"].sum() / q["s2"].sum()
    g = q.group_by("et_hour").agg(pl.col("r2").sum(), pl.col("s2").sum(), pl.len().alias("n")).sort("et_hour")
    f = {int(h): float((a / b) / tot) for h, a, b in zip(g["et_hour"], g["r2"], g["s2"], strict=True)}
    nb = {int(h): int(n) for h, n in zip(g["et_hour"], g["n"], strict=True)}
    return {"hour": f, "bars": nb, "slot": slot_factors(f), "level": float(tot)}


def slot_factors(f: dict[int, float]) -> dict[int, float]:
    def ff(h):
        return f.get(h % 24, 0.0)

    over = sum(ff(h) for h in [16, 18, 19, 20, 21, 22, 23, 0, 1, 2, 3, 4, 5, 6, 7, 8])
    v = {0: over + 0.5 * ff(9) + 0.5 * ff(10)}
    for s in range(1, 6):
        v[s] = 0.5 * ff(9 + s) + 0.5 * ff(10 + s)
    v[6] = 0.5 * ff(15)
    m = float(np.mean(list(v.values())))
    return {s: float(x / m) for s, x in v.items()}


def _fut_arrays(p: pl.DataFrame) -> dict:
    t = p["t"].to_numpy().astype(np.int64)
    nyse = np.array([C.nyse_day(x) for x in p["ds"].to_list()])
    return {"t": t, "o": p["open"].to_numpy(), "h": p["high"].to_numpy(), "l": p["low"].to_numpy(), "c": p["close"].to_numpy(),
            "sig": p["sig"].to_numpy(), "hr": p["et_hour"].to_numpy().astype(int), "cash": (p["ses"].to_numpy() == "us_cash"),
            "open930": (p["et_hour"].to_numpy() == 9) & nyse, "td": p["td"].to_numpy().astype(str), "seg": p["seg"].to_numpy().astype(str),
            "ds": p["ds"].to_numpy().astype(str), "start_ok": p["scored"].to_numpy() & ~p["after_gap"].to_numpy()}


def _etf_arrays(g: pl.DataFrame) -> dict:
    k = g["k"].to_numpy().astype(np.int64)
    sl = g["slot"].to_numpy().astype(int)
    f = {c: g[c].fill_null(np.nan).to_numpy().astype(float) for c in ("open", "high", "low", "close", "sig")}
    seg = np.array([x if x is not None else "" for x in g["seg"].to_list()], dtype=object).astype(str)
    return {"t": k, "o": f["open"], "h": f["high"], "l": f["low"], "c": f["close"], "sig": f["sig"], "hr": sl, "cash": np.ones(len(k), bool),
            "open930": sl == 0, "td": g["ds"].to_numpy().astype(str), "seg": seg, "ds": g["ds"].to_numpy().astype(str),
            "start_ok": np.isfinite(f["open"]) & np.isfinite(f["sig"]) & (f["sig"] > 0)}


def distance(a: dict, idx: np.ndarray, k: float, H: int, option: str, fac: dict | None, etf: bool) -> tuple[np.ndarray, np.ndarray]:
    """(D, refused) per origin."""
    sig = a["sig"]
    refused = np.zeros(len(sig), bool)
    if option in ("none", "nospan"):
        D = k * sig * math.sqrt(H)
        if option == "nospan":
            o9 = a["open930"][idx]
            refused = o9[:, 1:].any(axis=1) if etf else o9.any(axis=1)
    elif option == "cash2":
        D = k * sig * np.sqrt((1.0 + a["cash"][idx]).sum(axis=1))
    elif option == "winsum":
        if etf:
            fv = np.array([fac["slot"].get(int(s), np.nan) for s in range(7)])
            ff = fv[np.clip(a["hr"][idx], 0, 6)]
        else:
            fv = np.array([fac["hour"].get(h, np.nan) for h in range(24)])
            ff = fv[a["hr"][idx]]
        D = k * sig * np.sqrt(ff.sum(axis=1))
    else:
        raise ValueError(option)
    return D, refused


def origin_table(a: dict, k: float, H: int, option: str, fac: dict | None, etf: bool, max_step: int, allow_weekend: bool) -> pl.DataFrame:
    idx, valid = ST.windows(a["t"], H, max_step, allow_weekend)
    D, refused = distance(a, idx, k, H, option, fac, etf)
    ok, hl, hs = ST.hits(a["o"], a["h"], a["l"], idx, valid & a["start_ok"], D)
    return pl.DataFrame({"td": a["td"], "seg": a["seg"], "hr": a["hr"], "ok": ok, "refused": refused & ok, "y": (hl.astype(float) + hs.astype(float)) / 2,
                         "d_sig": np.where(ok, D / a["sig"], np.nan)})


def fut_bucket(hr: np.ndarray) -> np.ndarray:
    m = {h: b for b, hs in C.FUT_BUCKETS.items() for h in hs}
    return np.array([m.get(int(h), "") for h in hr], dtype=object).astype(str)


def etf_bucket(sl: np.ndarray) -> np.ndarray:
    return np.array([f"slot{int(s)}" for s in sl], dtype=object).astype(str)


# ============================================================================ OSA-TFWIN-FACT
def tfwin(fp: dict, eg: dict, fac: dict, seg: str, option: str = "winsum", n_boot: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    out = {}
    rows = []
    for s in FUT:
        a = _fut_arrays(fp[s])
        t = origin_table(a, C.WIN_K, C.WIN_H, option, fac, False, C.H1, False)
        rows.append(t.filter(pl.col("ok") & (pl.col("seg") == seg)))
    q = pl.concat(rows)
    b = fut_bucket(q["hr"].to_numpy())
    keep = b != ""
    T = ST.bucket_totals(q["td"].to_numpy()[keep], b[keep], q["y"].to_numpy()[keep], list(C.FUT_BUCKETS))
    out["futures"] = ST.maxmin_test(T, n_boot=n_boot, seed=seed) | {"mean_d_sig": float(np.nanmean(q["d_sig"].to_numpy()))}
    rows = []
    for s in WIN_ETFS:
        a = _etf_arrays(eg[s])
        t = origin_table(a, C.WIN_K, C.WIN_H, option, fac, True, 1, False)
        rows.append(t.filter(pl.col("ok") & (pl.col("seg") == seg)))
    q = pl.concat(rows)
    T = ST.bucket_totals(q["td"].to_numpy(), etf_bucket(q["hr"].to_numpy()), q["y"].to_numpy(), list(C.ETF_BUCKETS))
    out["etf"] = ST.maxmin_test(T, n_boot=n_boot, seed=seed + 1) | {"mean_d_sig": float(np.nanmean(q["d_sig"].to_numpy()))}
    return out


# ============================================================================ D-TFWIN-HIT
def hit_tables(fp: dict, eg: dict, fac: dict) -> dict:
    res = {}
    groups = {"futures": [(s, _fut_arrays(fp[s]), False) for s in FUT], "etf_ivv_qqq": [(s, _etf_arrays(eg[s]), True) for s in WIN_ETFS],
              "etf_nvda_tqqq": [(s, _etf_arrays(eg[s]), True) for s in ("NVDA", "TQQQ")]}
    for gname, items in groups.items():
        for k in C.HIT_KS:
            for H in C.HIT_HS:
                for opt in OPTIONS:
                    parts = []
                    for _s, a, etf in items:
                        t = origin_table(a, k, H, opt, fac, etf, 1 if etf else 2 * C.H1, not etf)
                        parts.append(t.filter(pl.col("ok")))
                    q = pl.concat(parts)
                    for seg in ("IS", "HO"):
                        x = q.filter(pl.col("seg") == seg)
                        placed = x.filter(~pl.col("refused"))
                        by = placed.group_by("hr").agg(pl.col("y").mean().alias("rate"), pl.len().alias("n")).sort("hr")
                        bk = fut_bucket(placed["hr"].to_numpy()) if gname == "futures" else etf_bucket(placed["hr"].to_numpy())
                        br = {}
                        for bb in sorted(set(bk.tolist()) - {""}):
                            m = bk == bb
                            br[bb] = ST.haldane(float(placed["y"].to_numpy()[m].sum()), float(m.sum()))
                        res[f"{gname}|k{k}|H{H}|{opt}|{seg}"] = {
                            "origins": x.height, "placed": placed.height, "refused_share": (1 - placed.height / x.height) if x.height else None,
                            "hit_rate": float(placed["y"].mean()) if placed.height else None,
                            "mean_d_sig": float(placed["d_sig"].mean()) if placed.height else None,
                            "maxmin_bucket": (max(br.values()) / min(br.values())) if br else None,
                            "by_origin": {str(int(h)): {"rate": float(r), "n": int(n)} for h, r, n in zip(by["hr"], by["rate"], by["n"], strict=True)}}
    return res


# ============================================================================ D-WKND-OPT
def wknd_exact(fp: dict, lo: str, hi: str) -> dict:
    """ES / NQ 1h: positions held from the Friday 16:00 ET bar close through the Sunday 18:00 ET reopen; sigma = the house 1h
    sigma known at the Friday 16:00 bar's open; window = the H kept bars from the reopen bar (consecutive, steps <= 2 h)."""
    out = {}
    for k in C.HIT_KS:
        for H in C.HIT_HS:
            rec = {"none": [], **{f"widen_W{w}": [] for w in C.WKND_WS}}
            gapthru = {key: [] for key in rec}
            flat, slip = [], {key: [] for key in rec}
            n = 0
            for s in FUT:
                a = _fut_arrays(fp[s])
                t = a["t"]
                fri = np.flatnonzero((a["hr"] == 16) & np.array([_wd(x) == 5 for x in t]) & (a["ds"] >= lo) & (a["ds"] < hi))
                for i in fri:
                    j = i + 1
                    if j >= len(t) or not (_wd(int(t[j])) == 7 and a["hr"][j] == 18 and t[j] - t[i] <= 51 * C.H1):
                        continue
                    idx = np.arange(j, j + H)
                    if idx[-1] >= len(t):
                        continue
                    if H > 1 and (np.diff(t[idx]) > 2 * C.H1).any():
                        continue
                    sg = a["sig"][i]
                    if not (np.isfinite(sg) and sg > 0):
                        continue
                    e = a["c"][i]
                    lo_w, hi_w = np.min(a["l"][idx]), np.max(a["h"][idx])
                    g = math.log(a["o"][j] / e)
                    n += 1
                    for key in rec:
                        W = 0 if key == "none" else int(key.split("W")[1])
                        D = sg * math.sqrt(k * k * H + W)
                        hl, hs = math.log(lo_w / e) <= -D, math.log(hi_w / e) >= D
                        rec[key].append((hl + hs) / 2)
                        gt = (g <= -D) + (g >= D)
                        gapthru[key].append(gt / 2)
                        if gt:
                            slip[key].append((abs(g) - D) / sg)
                    flat.append(abs(math.log(a["c"][idx[-1]] / e)) / sg)
            out[f"k{k}|H{H}"] = {"weekends_x_instruments": n,
                                 **{f"{key}_hit": (float(np.mean(v)) if v else None) for key, v in rec.items()},
                                 **{f"{key}_gap_through": (float(np.mean(v)) if v else None) for key, v in gapthru.items()},
                                 **{f"{key}_slip_sig_given_gap": (float(np.mean(v)) if v else None) for key, v in slip.items()},
                                 "flatten_forgone_abs_move_sig": float(np.mean(flat)) if flat else None,
                                 "widen_factor": {f"W{w}": math.sqrt(k * k * H + w) / (k * math.sqrt(H)) for w in C.WKND_WS}}
    return out


_WD: dict[int, int] = {}


def _wd(t: int) -> int:
    from datetime import UTC, datetime

    kk = int(t) // C.H1
    if kk not in _WD:
        _WD[kk] = datetime.fromtimestamp(kk * 3600, UTC).astimezone(C.NY).isoweekday()
    return _WD[kk]


def wknd_daily(codes, lo: str, hi: str) -> dict:
    """Futures daily (WKCARRY's frames and exclusions: wkcarry.fut.build_parts): Friday settlement -> Monday open gap g; sigma_h
    = sqrt(trailing mean of the previous 260 weekday r^2 / 23) known at the Friday (house hour); gap-through hit iff |g| > D
    (per side, D = sigma_h sqrt(k^2 H + W)); for H = 24 also the Monday low / high (23 Globex hours) against the Friday close;
    flatten's forgone move = |ln(Monday close / Friday close)| / sigma_h."""
    from ai_trader.research.wkcarry import fut as WF

    parts, flags = WF.build_parts(codes, lo, hi)
    out = {"flags": flags, "cells": {}}
    rows = []
    for code in parts:
        d = WF.market_frame(code)
        if d is None:
            continue
        wd = d[(d.kind == "weekday") & ~d.excl & np.isfinite(d.r)]
        r2 = (wd.r ** 2).reindex(d.index)
        tr = r2.rolling(400, min_periods=1).apply(lambda x: np.nanmean(x[-261:-1]) if np.isfinite(x[:-1]).sum() >= 100 else np.nan, raw=True)
        wk = parts[code]["weekend"]
        for dt, row in wk.iterrows():
            pos = d.index.get_loc(dt)
            if pos < 1:
                continue
            hh = tr.iloc[pos - 1] / 23.0
            if not np.isfinite(hh) or hh <= 0:
                continue
            pc = d.close.iloc[pos - 1]
            rows.append((code, float(row.gap), math.sqrt(hh), math.log(row.low / pc), math.log(row.high / pc), math.log(row.close / pc)))
    out["weekends"] = len(rows)
    if not rows:
        return out
    arr = np.array([r[1:] for r in rows], float)
    g, sh, lw, hw, cm = arr.T
    for k in C.HIT_KS:
        for H in C.HIT_HS:
            cell = {}
            for key in ["none"] + [f"widen_W{w}" for w in C.WKND_WS]:
                W = 0 if key == "none" else int(key.split("W")[1])
                D = sh * np.sqrt(k * k * H + W)
                gt = ((g <= -D).astype(float) + (g >= D).astype(float)) / 2
                cell[f"{key}_gap_through"] = float(gt.mean())
                m = np.abs(g) > D
                cell[f"{key}_slip_sig_given_gap"] = float(((np.abs(g) - D) / sh)[m].mean()) if m.any() else None
                if H == 24:
                    cell[f"{key}_monday_hit"] = float((((lw <= -D).astype(float) + (hw >= D).astype(float)) / 2).mean())
            cell["flatten_forgone_abs_gap_sig"] = float(np.mean(np.abs(g) / sh))
            cell["flatten_forgone_abs_monday_move_sig"] = float(np.mean(np.abs(cm) / sh))
            out["cells"][f"k{k}|H{H}"] = cell
    out["by_market_weekends"] = {c: sum(1 for r in rows if r[0] == c) for c in parts}
    return out
