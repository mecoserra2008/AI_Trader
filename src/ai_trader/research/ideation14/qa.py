"""IDEATION-14 premise-QA checks (block IDEATION14-D, registered e2b6aae before any check ran): D-BN1H-QA, D-TF-LAKE30,
D-FPHI-QA.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name ideation14chk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ideation14.qa [bn1h lake30 fphi]

Read-only on casclong/bn1h(_refresh), allperp, eq, tftrait, tflate outputs, the lake (Lake.read_asof) and config/settings.yaml.
"""

from __future__ import annotations

import gc
import math
import shutil
import sys
import time
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

H1, DAY = C.H1, C.DAY


def ms(y, m, d, h=0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def runs_of(flag: np.ndarray, t: np.ndarray, min_run: int, step: int) -> np.ndarray:
    """True for rows inside a maximal run of >= min_run consecutive step-spaced flagged rows."""
    n = len(flag)
    out = np.zeros(n, bool)
    i = 0
    while i < n:
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flag[j + 1] and t[j + 1] - t[j] == step:
            j += 1
        if j - i + 1 >= min_run:
            out[i:j + 1] = True
        i = j + 1
    return out


# ================================================================================================ D-BN1H-QA
BN_CUT = ms(2026, 12, 29)
BN_FIELDS = ("open", "high", "low", "close", "c15", "qv", "bq", "n")
HALVES = {"IS_a": ((ms(2024, 7, 1), ms(2025, 7, 1)), (ms(2025, 7, 1), ms(2026, 7, 1))),
          "IS_b": ((ms(2021, 1, 1), ms(2023, 10, 1)), (ms(2023, 10, 1), ms(2026, 7, 1))),
          "HO": ((ms(2026, 7, 1), ms(2026, 10, 1)), (ms(2026, 10, 1), ms(2026, 12, 29)))}


def _bn_read(p) -> pl.DataFrame:
    return pl.read_parquet(p).filter(pl.col("ts") < BN_CUT)


def _bn_qa(d: pl.DataFrame) -> dict:
    t = d["ts"].to_numpy().astype(np.int64)
    o, h, lo, c = (d[k].to_numpy().astype(float) for k in ("open", "high", "low", "close"))
    qv = d["qv"].to_numpy().astype(float)
    n = d["n"].to_numpy().astype(int)
    srt = bool(np.all(np.diff(t) > 0)) if len(t) > 1 else True
    dup = int(len(t) - len(np.unique(t)))
    if not srt:
        order = np.argsort(t, kind="stable")
        t, o, h, lo, c, qv, n = t[order], o[order], h[order], lo[order], c[order], qv[order], n[order]
    ut = np.unique(t)
    span = int((ut[-1] - ut[0]) // H1) + 1 if len(ut) else 0
    gaps = np.diff(ut) // H1 - 1 if len(ut) > 1 else np.array([0])
    flat = (o == h) & (h == lo) & (lo == c)
    fill = flat & (qv == 0)
    run_fill = runs_of(fill, t, 3, H1)
    run_flat = runs_of(flat, t, 3, H1)
    bad = (h < np.maximum(o, c)) | (lo > np.minimum(o, c)) | (lo <= 0)
    lr = np.diff(np.log(np.where(c > 0, c, np.nan)))
    cons = np.diff(t) == H1
    jumps = int(np.nansum((np.abs(lr) > 0.5) & cons))
    valid = (qv > 0) & ~bad & ~run_flat
    return {"rows": int(len(t)), "first": C.iso(t[0]) if len(t) else None, "last": C.iso(t[-1]) if len(t) else None, "sorted": srt, "dup_ts": dup,
            "off_hour": int((t % H1 != 0).sum()), "missing_hours": int(span - len(ut)), "longest_gap_h": int(gaps.max()) if len(gaps) else 0,
            "incomplete_hours": int((n < 60).sum()), "zero_vol": int((qv == 0).sum()), "flat": int(flat.sum()), "flat_fill": int(fill.sum()),
            "fill_run_bars": int(run_fill.sum()), "flat_run_bars": int(run_flat.sum()), "ohlc_bad": int(bad.sum()), "jumps_gt_0.5": jumps,
            "oi_coverage": float(d["oi"].is_not_null().mean()) if "oi" in d.columns and len(d) else None,
            "_t": t, "_valid": valid}


def _units(per: dict) -> dict:
    out = {}
    floors = {"IS_a": (1000, 2000, 3000), "IS_b": (1000, 2000, 3000), "HO": (500, 1000, 1500)}
    for hk, (h1, h2) in HALVES.items():
        out[hk] = {}
        for fl in floors[hk]:
            k = 0
            for s, r in per.items():
                t, v = r["_t"], r["_valid"]
                a = int(((t >= h1[0]) & (t < h1[1]) & v).sum())
                b = int(((t >= h2[0]) & (t < h2[1]) & v).sum())
                k += int(a >= fl and b >= fl)
            out[hk][str(fl)] = k
    return out


def d_bn1h_qa() -> dict:
    base = C.R / "casclong" / "bn1h"
    rfr = C.R / "casclong" / "bn1h_refresh"
    files = sorted(base.glob("*.parquet"))
    per, merge = {}, {}
    for f in files:
        per[f.stem] = _bn_qa(_bn_read(f))
    for f in sorted(rfr.glob("*.parquet")):
        s = f.stem
        old = _bn_read(base / f.name) if (base / f.name).exists() else None
        new = _bn_read(f)
        m = {"old_rows": None if old is None else old.height, "new_rows": new.height}
        if old is not None:
            j = old.join(new, on="ts", how="inner", suffix="_n")
            eq = {}
            for k in BN_FIELDS:
                a, b = j[k].cast(pl.Float64), j[f"{k}_n"].cast(pl.Float64)
                same = (a == b) | (a.is_null() & b.is_null()) | (a.is_nan().fill_null(False) & b.is_nan().fill_null(False))
                eq[k] = int((~same.fill_null(False)).sum())
            a, b = j["oi"].cast(pl.Float64), j["oi_n"].cast(pl.Float64)
            oi_diff = int((~((a == b) | (a.is_null() & b.is_null()))).fill_null(True).sum())
            added = int(new.filter(~pl.col("ts").is_in(old["ts"])).height)
            dropped = int(old.filter(~pl.col("ts").is_in(new["ts"])).height)
            m.update({"common": j.height, "field_mismatch": eq, "oi_differs_hours": oi_diff, "added_hours": added, "dropped_hours": dropped,
                      "old_last": C.iso(int(old["ts"].max())), "new_last": C.iso(int(new["ts"].max()))})
            m["rule_refresh_supersedes"] = bool(all(v == 0 for v in eq.values()) and dropped == 0)
        else:
            m["rule_refresh_supersedes"] = True
        if m["rule_refresh_supersedes"]:
            per[s] = _bn_qa(new)
        merge[s] = m
    tot = {k: int(sum(r[k] for r in per.values())) for k in ("rows", "dup_ts", "off_hour", "missing_hours", "incomplete_hours", "zero_vol", "flat",
                                                           "flat_fill", "fill_run_bars", "flat_run_bars", "ohlc_bad", "jumps_gt_0.5")}
    units = _units(per)
    last_ts = {s: r["last"] for s, r in per.items()}
    ended_early = sorted(s for s, v in last_ts.items() if v and v < "2026-12-28T23:00:00Z")
    fill_share = tot["fill_run_bars"] / tot["rows"]
    bad_share = tot["ohlc_bad"] / tot["rows"]
    worst = sorted(((s, r["fill_run_bars"], r["flat_run_bars"]) for s, r in per.items()), key=lambda x: -x[2])[:10]
    ok = fill_share < 0.01 and tot["dup_ts"] == 0 and bad_share < 0.001 and units["IS_a"]["2000"] >= 80 and units["HO"]["1000"] >= 140
    wrong = tot["dup_ts"] > 0 or bad_share >= 0.01
    premise = "wrong" if wrong else ("confirmed" if ok else "moved")
    slim = {s: {k: v for k, v in r.items() if not k.startswith("_")} for s, r in per.items()}
    res = {"files": len(files), "refresh_files": len(merge), "totals": tot, "fill_run_share": fill_share, "flat_run_share": tot["flat_run_bars"] / tot["rows"],
           "flat_share": tot["flat"] / tot["rows"], "zero_vol_share": tot["zero_vol"] / tot["rows"], "ohlc_bad_share": bad_share, "merge": merge,
           "units": units, "ended_before_2026-12-28T23": ended_early, "worst_flat_runs": worst, "per_symbol": slim,
           "result": "descriptive", "premise": premise, "fix_class": "safe-to-fix-now", "rate": fill_share,
           "rate_text": f"bars inside flat-filler runs (>= 3 h, flat and qv == 0) / all bars: {tot['fill_run_bars']} / {tot['rows']}",
           "impact": (f"units IS_a(2000) {units['IS_a']['2000']}, IS_b(2000) {units['IS_b']['2000']}, HO(1000) {units['HO']['1000']}; dup {tot['dup_ts']}, "
                      f"OHLC-bad {tot['ohlc_bad']}, flat runs (any volume) {tot['flat_run_bars']}; refresh supersedes "
                      f"{sum(m['rule_refresh_supersedes'] for m in merge.values())} / {len(merge)}")}
    C.save("D-BN1H-QA.json", res)
    return res


# ================================================================================================ D-TF-LAKE30
LK_END = ms(2026, 12, 30)


def _lake_stats(d: pl.DataFrame, end_ms: int) -> dict:
    from ai_trader.research.tftrait import common as TC

    t = d["t"].to_numpy().astype(np.int64)
    o, h, lo, c, v = (d[k].to_numpy().astype(float) for k in ("o", "h", "l", "c", "v"))
    span = int((t[-1] - t[0]) // H1) + 1
    gaps = np.diff(t) // H1 - 1
    dec = t >= ms(2026, 12, 1)
    td = t[dec]
    gd = np.diff(np.r_[ms(2026, 12, 1) - H1, td]) // H1 - 1 if len(td) else np.array([999])
    fl = TC.filler_flags(o, h, lo, c, v)
    rem = TC.run_removal(t, fl)
    wd = ((t // DAY) + 3) % 7          # 0 = Monday (1970-01-01 was a Thursday)
    bad = (h < np.maximum(o, c)) | (lo > np.minimum(o, c)) | (lo <= 0)
    days = {}
    for dd in range(ms(2026, 12, 1), ms(2026, 12, 30), DAY):
        days[C.iso(dd)[:10]] = int(((t >= dd) & (t < dd + DAY)).sum())
    return {"first_bar": C.iso(t[0]), "last_bar": C.iso(t[-1]), "bars": int(len(t)), "missing_hours": span - int(len(np.unique(t))),
            "longest_gap_h": int(gaps.max()) if len(gaps) else 0, "missing_hours_since_12-01": int(((LK_END - ms(2026, 12, 1)) // H1) - len(td)),
            "longest_gap_since_12-01_h": int(max(gd.max(), (end_ms - H1 - td[-1]) // H1 if len(td) else 999)), "dup_event_ts": int(len(t) - len(np.unique(t))),
            "filler_share": float(fl.mean()), "removed_share": float(rem.mean()), "weekend_bar_share": float(np.isin(wd, (5, 6)).mean()),
            "ohlc_bad": int(bad.sum()), "dec_daily_bars": days, "dec_days_not_24": int(sum(1 for x in days.values() if x != 24))}


def d_tf_lake30() -> dict:
    import yaml

    from ai_trader.research.tflate import common as TL
    from ai_trader.research.tflate import data as TD
    from ai_trader.research.tftrait import common as TC
    from ai_trader.research.tftrait import data as TTD

    now = int(datetime.now(UTC).timestamp() * 1000)
    U = list(TL.LATER_UNIVERSE)
    # RB: TFLATE premise d as of its read time
    pdj = C.load_json(TL.OUT / "premise_d.json")
    ra = int(datetime.fromisoformat(pdj["read_at"].replace("Z", "+00:00")).timestamp() * 1000)
    P0 = TD.lake_panel(U, ra + 999, ra // H1 * H1)
    rb_mis = []
    for s in U:
        ref = pdj["per_symbol"][s]
        d = P0.get(s)
        mine = {"first_bar": C.iso(int(d["t"].min())), "last_bar": C.iso(int(d["t"].max())), "bars": d.height} if d is not None and d.height else {"bars": 0}
        if any(mine.get(k) != ref.get(k) for k in ("first_bar", "last_bar", "bars")):
            rb_mis.append({"sym": s, "mine": mine, "ref": {k: ref.get(k) for k in ("first_bar", "last_bar", "bars")}})
    del P0
    # the cut: bars closed by 2026-12-30 00:00 UTC, known now
    P = TD.lake_panel(U, now, LK_END)
    per = {s: (_lake_stats(P[s], LK_END) if s in P and P[s].height else {"bars": 0}) for s in U}
    # last-bar age now (collector liveness), from a fresh read of the last 6 hours
    Pn = TD.lake_panel(U, now, now // H1 * H1)
    last_now = {s: (int(Pn[s]["t"].max()) if s in Pn and Pn[s].height else None) for s in U}
    del Pn
    # klines = lake (2026-07-01 .. klines end), as TFLATE premise d
    eqn, tot = 0, 0
    for s in U:
        if s not in P or not (TC.KL / f"{s}.parquet").exists():
            continue
        k = TTD.raw(s).filter((pl.col("t") >= TL.W1[0]) & (pl.col("t") < TC.DATA_END)).select("t", "o", "h", "l", "c").rename({"o": "ko", "h": "kh", "l": "kl", "c": "kc"})
        m = P[s].join(k, on="t", how="inner")
        tot += m.height
        ok = None
        for a_, b_ in (("o", "ko"), ("h", "kh"), ("l", "kl"), ("c", "kc")):
            e = (m[a_] - m[b_]).abs() <= 1e-6 * m[a_].abs()
            ok = e if ok is None else ok & e
        eqn += int(ok.sum())
    tp = C.load_json(TL.TFT_OUT / "premise.json")
    W1 = TD.tftrait_w1()
    w1 = {"gap": TD.gap_win(W1["B"], W1["days"], *TL.W1).filter(pl.col("sym").is_in(U))["sym"].to_list(),
          "close": TD.close_win(W1["B"], W1["days"], *TL.W1).filter(pl.col("sym").is_in(U))["sym"].to_list(),
          "vov": TD.vov_win(W1["Dd"], W1["B"], W1["days"], *TL.W1, TL.MIN_ORIGINS_L).filter(pl.col("sym").is_in(U))["sym"].to_list()}
    del W1
    import csv

    inst = {r["symbol"]: r for r in csv.DictReader(open(C.R / "eq" / "instruments_info.csv", encoding="utf-8"))}
    live = set(yaml.safe_load((C.ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))["live"]["symbols"])
    du = shutil.disk_usage(str(C.ROOT))
    usable = []
    for s in U:
        r = per[s]
        age = (now - (last_now[s] + H1)) / H1 if last_now[s] is not None else None
        st = inst.get(s, {}).get("status")
        r.update({"in_live_symbols": s in live, "last_bar_age_h_now": age, "instrument_status": st, "launch": C.iso(int(inst[s]["launch_ms"])) if s in inst and inst[s].get("launch_ms") else None,
                  "tftrait_gap_unit": s in tp["gap_symbols"], "tftrait_vov_unit": s in tp["vov_symbols"], "w1_gap": s in w1["gap"], "w1_close": s in w1["close"], "w1_vov": s in w1["vov"]})
        ok = bool(r.get("bars", 0) > 0 and r["in_live_symbols"] and age is not None and age <= 6 and r["longest_gap_since_12-01_h"] <= 72
                  and r["dup_event_ts"] == 0 and st == "Trading")
        r["usable"] = ok
        if ok:
            usable.append(s)
    # power for the 2027 reads (expected W2 bars at the December missing rate; Fisher z, 3 controls)
    from scipy.stats import norm

    def power(rho: float, n: int) -> float | None:
        return float(1 - norm.cdf(1.644854 - math.atanh(rho) * math.sqrt(n - 6))) if n > 7 else None

    w2_hours = (TL.W2[1] - TL.W2[0]) // H1
    miss_rate = float(np.mean([per[s]["missing_hours_since_12-01"] / ((LK_END - ms(2026, 12, 1)) // H1) for s in usable])) if usable else None
    units = {k: len([s for s in usable if s in v]) for k, v in w1.items()}
    pw = {"gap_rho0.41": power(0.41, units["gap"]), "close_rho0.41": power(0.41, units["close"]), "vov_rho0.29": power(0.29, units["vov"])}
    kl_share = eqn / tot if tot else None
    nu = len(usable)
    premise = "confirmed" if nu >= 25 and (kl_share or 0) >= 0.99 else ("moved" if nu >= 15 else "wrong")
    res = {"run_at": C.iso(now), "cut": C.iso(LK_END), "rb_tflate_premise_d": {"mismatches": rb_mis, "ok": not rb_mis, "read_at": pdj["read_at"]},
           "per_symbol": per, "klines_vs_lake": {"compared": tot, "equal": eqn, "share": kl_share}, "w1_units": w1, "w1_units_usable": units,
           "usable": usable, "n_usable": nu, "expected_w2_hours": int(w2_hours), "dec_missing_rate_usable": miss_rate,
           "expected_w2_bars_per_symbol": float(w2_hours * (1 - (miss_rate or 0))), "power_one_sided_5pct": pw,
           "disk_free_gb": du.free / 1e9, "disk_floor_gb": 20.0, "lake_tradfi_in_live_symbols": sum(1 for s in U if s in live),
           "result": "descriptive", "premise": premise, "fix_class": None, "rate": nu / len(U), "rate_text": f"usable lake TradFi perps for the 2027 reads: {nu} / {len(U)}",
           "impact": (f"klines = lake {kl_share:.4f} of {tot}; W1 units usable gap {units['gap']} / close {units['close']} / vov {units['vov']}; power gap {pw['gap_rho0.41']:.2f}, "
                      f"vov {pw['vov_rho0.29']:.2f}; disk free {du.free / 1e9:.1f} GB (floor 20)")}
    C.save("D-TF-LAKE30.json", res)
    return res


# ================================================================================================ D-FPHI-QA
FP_CUT = ms(2026, 12, 30)
IS_O = (ms(2025, 3, 1), ms(2026, 6, 29))       # origins, inclusive
HO_O = (ms(2026, 7, 1), ms(2026, 12, 21))
STD = (1.0, 2.0, 4.0, 8.0)


def _spacing_flags(sp: np.ndarray) -> tuple[int, int]:
    """(switches, gaps) on spacings in hours."""
    sw = gp = 0
    for i in range(1, len(sp)):
        a, b = sp[i - 1], sp[i]
        if b == a:
            continue
        nxt = sp[i + 1] if i + 1 < len(sp) else b
        if a in STD and b in STD and nxt == b:
            sw += 1
        elif b > 1.5 * a:
            gp += 1
    return sw, gp


def d_fphi_qa() -> dict:
    from ai_trader.desk import xs as XS
    from ai_trader.research.readaud import fread as FR

    uni = C.load_json(C.R / "allperp" / "universe.json")["symbols"]
    files = sorted((C.R / "allperp" / "funding").glob("*.parquet"))
    per = {}
    cells = {}
    cell_syms = {}
    samples = []
    tot = {"prints": 0, "dup_ts": 0, "off_minute": 0, "off_hour": 0, "zero": 0, "zero_run_prints": 0, "gaps": 0, "switches": 0, "abs_gt_0.01": 0,
           "closed": 0, "closed_prints_after_end": 0, "modal_vs_universe_mismatch": 0, "last_spacing_vs_universe_mismatch": 0}
    for f in files:
        s = f.stem
        d = pl.read_parquet(f).filter(pl.col("ts") < FP_CUT)
        ts0 = d["ts"].to_numpy().astype(np.int64)
        r0 = d["rate"].to_numpy().astype(float)
        dup = int(len(ts0) - len(np.unique(ts0)))
        o = np.argsort(ts0, kind="stable")
        ts, r = ts0[o], r0[o]
        if dup:
            keep = np.r_[np.diff(ts) != 0, True]
            ts, r = ts[keep], r[keep]
        sp = np.diff(ts) / H1
        vals, cnt = np.unique(sp, return_counts=True) if len(sp) else (np.array([]), np.array([]))
        modal = float(vals[np.argmax(cnt)]) if len(vals) else None
        sw, gp = _spacing_flags(sp)
        zr = runs_of(r == 0, np.arange(len(r)), 3, 1)
        u = uni.get(s, {})
        fim = u.get("funding_interval_min")
        closed = (u.get("status") != "Trading") or (u.get("end_ms") is not None)
        after = int((ts > u["end_ms"]).sum()) if u.get("end_ms") else 0
        row = {"prints": int(len(ts)), "first": C.iso(ts[0]) if len(ts) else None, "last": C.iso(ts[-1]) if len(ts) else None, "dup_ts": dup,
               "off_minute": int((ts % C.MIN != 0).sum()), "off_hour": int((ts % H1 != 0).sum()), "modal_h": modal,
               "intervals_used": [float(v) for v in vals[:8]], "switches": sw, "gaps": gp, "zero": int((r == 0).sum()), "zero_run_prints": int(zr.sum()),
               "abs_gt_0.01": int((np.abs(r) > 0.01).sum()), "universe_interval_h": fim / 60 if fim else None, "status": u.get("status"), "type": u.get("type"),
               "closed": closed, "end": C.iso(u["end_ms"]) if u.get("end_ms") else None,
               "last_print_before_end_h": (u["end_ms"] - ts[-1]) / H1 if u.get("end_ms") and len(ts) else None, "prints_after_end": after}
        per[s] = row
        for k in ("dup_ts", "off_minute", "off_hour", "zero", "zero_run_prints", "gaps", "switches", "abs_gt_0.01"):
            tot[k] += row[k]
        tot["prints"] += row["prints"]
        tot["closed"] += int(closed)
        tot["closed_prints_after_end"] += after
        if fim and modal is not None and abs(modal - fim / 60) > 1e-9 and not closed:
            tot["modal_vs_universe_mismatch"] += 1
        if fim and len(sp) and abs(sp[-1] - fim / 60) > 1e-9 and not closed:
            tot["last_spacing_vs_universe_mismatch"] += 1
        # origins
        oi = FR.origins(ts)
        if len(oi):
            to = ts[oi]
            seg = np.where((to >= IS_O[0]) & (to <= IS_O[1]), "IS", np.where((to >= HO_O[0]) & (to <= HO_O[1]), "HO", ""))
            keep = seg != ""
            oi, seg, to = oi[keep], seg[keep], to[keep]
            if len(oi):
                F = FR.origin_features(ts, r, oi, realised=True)
                ext = (F["pct"] >= FR.DECILE_HI) | (F["pct"] <= FR.DECILE_LO)
                for j in range(len(oi)):
                    iv = F["interval_h"][j]
                    ivk = str(int(iv)) if iv in STD else "other"
                    t = to[j]
                    k24 = np.searchsorted(ts, t + DAY, "right")
                    lo24 = np.searchsorted(ts, t, "left")
                    sp24 = np.diff(ts[max(lo24 - 1, 0):k24]) / H1
                    bad24 = bool(len(np.unique(sp24)) > 1 or (iv > 0 and (k24 - oi[j] - 1) != round(24 / iv)))
                    key = (seg[j], ivk, bool(ext[j]))
                    c = cells.setdefault(key, [0, 0])
                    c[0] += 1
                    c[1] += int(bad24)
                    cell_syms.setdefault(key, set()).add(s)
                    samples.append((s, int(t), float(F["last"][j]), float(F["mean_90"][j]), float(iv), float(F["decay7"][j])))
        del d
    # decay identity
    rng = np.random.default_rng(C.SEED)
    pick = rng.choice(len(samples), size=min(1000, len(samples)), replace=False)
    named = []
    for want in ("BTCUSDT", 1.0, 4.0):
        for x in samples:
            if x[1] < IS_O[0] or x[1] > IS_O[1]:
                continue
            if (isinstance(want, str) and x[0] == want) or (not isinstance(want, str) and x[4] == want):
                named.append(x)
                break
    test = [samples[i] for i in pick] + named
    worst7 = worst24 = 0.0
    fails = []
    for (s, t, last, mu, iv, d7) in test:
        if not iv > 0 or not np.isfinite(d7):
            continue
        dc = XS.decay_cost(last, mu, iv, 168.0)
        rel = abs(dc - d7) / max(abs(d7), 1e-300) if d7 != 0 else abs(dc)
        worst7 = max(worst7, rel)
        n24 = round(24 / iv)
        ind = math.fsum(mu + 0.85 ** (j * iv / 8.0) * (last - mu) for j in range(1, n24 + 1))
        d24 = XS.decay_cost(last, mu, iv, 24.0)
        rel24 = abs(d24 - ind) / max(abs(ind), 1e-300) if ind != 0 else abs(d24)
        worst24 = max(worst24, rel24)
        if rel > 1e-12 or rel24 > 1e-12:
            fails.append({"sym": s, "t": C.iso(t), "rel7": rel, "rel24": rel24})
    ident_ok = not fails
    cell_tab = {f"{a}|{b}|{'extreme' if e else 'all_other'}": {"origins": v[0], "bad24": v[1], "symbols": len(cell_syms[(a, b, e)])}
                for (a, b, e), v in sorted(cells.items())}
    ext_is = sum(v[0] for (a, b, e), v in cells.items() if a == "IS" and e)
    ext_ho = sum(v[0] for (a, b, e), v in cells.items() if a == "HO" and e)
    thin = sorted(f"{b}h" for (a, b, e), v in cells.items() if a == "HO" and e and v[0] < 1000)
    ok = ident_ok and tot["dup_ts"] == 0 and tot["closed_prints_after_end"] == 0 and ext_is >= 100_000 and ext_ho >= 40_000
    premise = "wrong" if not ident_ok else ("confirmed" if ok and not thin else "moved")
    rate_num = tot["zero_run_prints"] + tot["gaps"]
    res = {"files": len(files), "totals": tot, "cells": cell_tab, "extreme_origins": {"IS": ext_is, "HO": ext_ho}, "thin_HO_extreme_cells": thin,
           "decay_identity": {"tested": len(test), "named": [{"sym": x[0], "t": C.iso(x[1]), "interval_h": x[4]} for x in named], "worst_rel_7d": worst7,
                              "worst_rel_24h": worst24, "fails": fails[:20], "ok": ident_ok},
           "per_symbol": per, "result": "descriptive", "premise": premise, "fix_class": "needs-new-version" if not ident_ok else None,
           "rate": rate_num / tot["prints"], "rate_text": f"prints inside zero runs (>= 3) or after a gap / all prints: {rate_num} / {tot['prints']}",
           "impact": (f"extreme origins IS {ext_is} / HO {ext_ho}; thin HO interval cells {thin or 'none'}; switches {tot['switches']}, gaps {tot['gaps']}, "
                      f"dup {tot['dup_ts']}, prints after end {tot['closed_prints_after_end']}; decay identity {'holds' if ident_ok else 'FAILS'} on {len(test)} origins")}
    C.save("D-FPHI-QA.json", res)
    return res


def fphi_tie_diag() -> dict:
    """POST HOC diagnostic (not registered): does an inclusive decile flag (last >= trailing-90-day p90 or <= p10) reproduce the
    ideation pilot's extreme counts (171,549 IS), against fread's mid-rank flag? IS origins only."""
    from ai_trader.research.readaud import fread as FR

    n_all = n_mid = n_inc = 0
    for f in sorted((C.R / "allperp" / "funding").glob("*.parquet")):
        d = pl.read_parquet(f).filter(pl.col("ts") < FP_CUT).sort("ts").unique("ts", keep="first").sort("ts")
        ts = d["ts"].to_numpy().astype(np.int64)
        r = d["rate"].to_numpy().astype(float)
        for i in FR.origins(ts):
            t = ts[i]
            if not (IS_O[0] <= t <= IS_O[1]):
                continue
            lo = np.searchsorted(ts, t - FR.WIN90, "right")
            w, last = r[lo:i + 1], r[i]
            pct = (np.sum(w < last) + 0.5 * np.sum(w == last)) / len(w)
            p10, p90 = np.quantile(w, [0.1, 0.9])
            n_all += 1
            n_mid += int(pct >= 0.9 or pct <= 0.1)
            n_inc += int(last >= p90 or last <= p10)
    res = {"post_hoc": True, "IS_origins": n_all, "midrank_extreme_unrounded": n_mid, "inclusive_quantile_extreme": n_inc,
           "note": "fread rounds pct to 3 decimals, so its count (D-FPHI-QA) differs slightly from the unrounded mid-rank count"}
    C.save("fphi_tie_diag.json", res)
    return res


RUNS = {"bn1h": d_bn1h_qa, "lake30": d_tf_lake30, "fphi": d_fphi_qa, "fphi_tie": fphi_tie_diag}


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
