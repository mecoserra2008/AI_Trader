"""D-TFF-BTC: the TFFBTC premise (run before registration; no slope of positioning on the basis and no crowding -> semivariance
coefficient on real pairs is computed here).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 \
        --name tffbtc -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tffbtc.premise [a b c d e | all]

(a) TFF coverage and point in time: raw rows per year, report weekdays, duplicates, the Micro contract's absence, release lag
    (cotx_data.release_date, FEEDQA's rule), holiday shifts, shutdown reports, the twice-weekly regime; the daily basis panel
    (spot legs, tau, CME last trading days) and the weekly pairs per period; the noise of the yfinance spot leg against the
    time-aligned Bybit leg (basis only).
(b) RB-1: FUTCARRY's carry table (MEC-CMEPERP-CARRY cells E1 / E2 / GAP / HO) from frozen futcarry code against the stored
    res_carry.json; H-STRANGE1-C15's LM-high flags on its 71 CME expiries (59 IS) from frozen strange1 code against the stored
    c_BTC.parquet; cotx panel S_noi for BTC=F against this module's TFF reader.
(c) PS-1(d) for MEC-TFFBTC-BASIS: null worlds with the real design (real dL z against circularly shifted / AAFT-surrogate dB z
    for IS; IS blocks / AAFT for HO); sizes of the bare CBB rule, studentized lines, sizes after, power at planted rho.
(d) PS-1(d) for OSA-COTR-BTC: crowding series (side and |z|) circularly shifted against the return-based variables; HAC t sizes,
    lines, power.
(e) family and trial counts on origin's ledger files; code pins and input hashes; all checks -> premise.json.
"""

from __future__ import annotations

import sys
from collections import Counter
from datetime import date

import numpy as np
import pandas as pd

from . import common as C
from . import data as D
from . import stats as S


# ============================================================================ (a) coverage
def part_a() -> dict:
    raw = D.tff_raw()
    allcodes = sorted(pd.read_parquet(C.TFF_FILE, columns=["cftc_contract_market_code"]).cftc_contract_market_code.unique().tolist())
    wk = D.tff_weekly(include_shutdown=True)
    used = D.tff_weekly()
    lag = Counter(int((r - p).days) for p, r in zip(wk.report, wk.release, strict=True))
    bd = D.basis_daily()
    p = D.weekly_pairs(used, bd)
    p_yf = D.weekly_pairs(used, bd, leg="yf")
    p_by = D.weekly_pairs(used, bd, leg="by")
    # spot-leg noise (basis only): common report pairs where both legs are usable, 2020-04 .. 2026-06
    m = p_yf.merge(p_by, on=["report", "prev"], suffixes=("_yf", "_by"))
    m = m[(m.report.astype(str) >= C.BYBIT_FROM) & (m.report.astype(str) < C.CUT)]
    dd = bd.to_pandas()
    both = dd[dd.v_yf & dd.v_by & (dd.tau >= C.TAU_MIN)]
    diffx = (both.x_yf - both.x_by).to_numpy()
    mad = lambda a: float(1.4826 * np.median(np.abs(a - np.median(a))))
    ltds = sorted({d for d, q in zip(dd.date, dd.q_ltd, strict=True) if q})
    res = {
        "raw_rows": len(raw), "raw_first": str(raw.report.min()), "raw_last": str(raw.report.max()),
        "codes_in_file": allcodes, "micro_code_133742_present": "133742" in allcodes,
        "market_names": sorted(raw.market_and_exchange_names.unique().tolist()),
        "rows_per_year": {str(k): int(v) for k, v in Counter(r.year for r in raw.report).items()},
        "duplicate_report_dates": int(raw.report.duplicated().sum()),
        "report_weekdays": {str(k): int(v) for k, v in Counter(r.strftime("%a") for r in raw.report).items()},
        "twice_weekly_rows": [str(r) for r in raw.report if r >= date(2026, 12, 14)],
        "weekly_kept_all": len(wk), "shutdown_reports": int(wk.shutdown.sum()),
        "shutdown_dates": [str(r) for r in wk.report[wk.shutdown]],
        "release_minus_report_days": {str(k): int(v) for k, v in sorted(lag.items())}, "holiday_shifted": int(wk.shifted.sum()),
        "released_after_fetch": int((wk.release > C.FETCH_DATE).sum()),
        "used_weekly_by_period": {k: int(v) for k, v in Counter(C.period_of(str(r)) for r in used.report).items()},
        "oi_positive": bool((raw.open_interest_all > 0).all()),
        "lev_short_le_oi": bool((raw.lev_money_positions_short <= raw.open_interest_all).all()),
        "nulls": int(raw[["open_interest_all", "lev_money_positions_long", "lev_money_positions_short", "asset_mgr_positions_long",
                          "asset_mgr_positions_short"]].isna().sum().sum()),
        "level_ranges": {k: [float(used[k].min()), float(used[k].median()), float(used[k].max())] for k in ("L", "W", "S", "oi")},
        "basis_rows": int(bd.height), "basis_src": {k: int(v) for k, v in Counter(dd.src).items()},
        "basis_valid_primary": int(dd.v.sum()), "cme_ltd_rows": len(ltds), "cme_ltds_2018_2026": [str(x) for x in ltds[-6:]],
        "tau_lt_min_share_valid": float(((dd.tau < C.TAU_MIN) & dd.v).sum() / max(1, dd.v.sum())),
        "pairs_by_period": {k: int(v) for k, v in p.groupby("seg").size().items()},
        "pairs_roll": int(p.roll.sum()), "pairs_gap14": int((p.gap >= 12).sum()), "pairs_b_lag_days": {str(k): int(v) for k, v in Counter(p.lag1).items()},
        "pairs_yf_leg_by_period": {k: int(v) for k, v in p_yf.groupby("seg").size().items()},
        "pairs_by_leg_by_period": {k: int(v) for k, v in p_by.groupby("seg").size().items()},
        "leg_noise": {"daily_rows_both": len(both), "x_yf_minus_x_by_robust_sd_bp": mad(diffx) * 1e4,
                      "x_yf_minus_x_by_sd_bp": float(np.std(diffx, ddof=1) * 1e4),
                      "weekly_pairs_both_2020_04_2026_06": len(m),
                      "dB_robust_sd_yf": mad(m.dB_yf.to_numpy()), "dB_robust_sd_by": mad(m.dB_by.to_numpy()),
                      "corr_dB_yf_by": float(np.corrcoef(m.dB_yf, m.dB_by)[0, 1]) if len(m) > 5 else None,
                      "signal_share_yf": None},
        "basis_level_median_by_period": {k: float(np.median(v)) for k, v in p.groupby("seg").B},
    }
    c = res["leg_noise"]["corr_dB_yf_by"]
    if c is not None:
        res["leg_noise"]["signal_share_yf"] = float(c * c)
    # why IDEATION-19 / 20 listed TFF Bitcoin as missing: the file is named by the CFTC dataset id (gpe5-46if), not the market
    res["naming_note"] = ("data/raw/cftc holds gpe5-46if.parquet (the TFF futures-only dataset id); COTX's fetch (cotx_data.fetch_cot) "
                          "pulled every UNIVERSE code of the TFF dataset, BTC=F's 133741 among them; a search by market name finds nothing")
    C.save("premise_a.json", res)
    return res


# ============================================================================ (b) RB-1
def part_b() -> dict:
    from ai_trader.research.futcarry import common as FC
    from ai_trader.research.futcarry import data as FD
    from ai_trader.research.futcarry import run as FR

    stored = C.ROOT / "data" / "research" / "futcarry" / "res_carry.json"
    import json

    ref = json.loads(stored.read_text(encoding="utf-8"))
    c = FD.cme()
    b1 = FD.perp_bars("1h")
    ft, fr = FD.funding_bybit()
    pnl = FD.panel((15, 0), bars=b1, cme_df=c)
    got = FR.carry(pnl, ft, fr)
    keys = ("n", "mean", "lb90", "ub90", "lb90_t", "ub90_t", "nw_t")
    fc = {}
    for s in ("E1", "E2", "GAP", "HO"):
        a, b = got["cells"][s], ref["cells"][s]
        fc[s] = {"got": {k: a.get(k) for k in keys}, "stored": {k: b.get(k) for k in keys},
                 "max_abs_diff": max(abs((a.get(k) or 0) - (b.get(k) or 0)) for k in keys)}
    fut = {"cells": fc, "verdicts_got": got["verdicts"], "verdicts_stored": ref["verdicts"], "n_intervals": [got["n_intervals"], ref["n_intervals"]],
           "exact": bool(all(v["max_abs_diff"] < 1e-12 for v in fc.values()) and got["verdicts"] == ref["verdicts"]
                         and got["n_intervals"] == ref["n_intervals"]), "seed_base": FC.SEED}
    # C15 LM-high flags from frozen strange1 code
    import polars as pl

    from ai_trader.research.strange1 import ex as SX

    cst = pl.read_parquet(C.ROOT / "data" / "research" / "strange1" / "ex" / "c_BTC.parquet").filter(pl.col("expiry"))
    lm = SX.lm_table()
    rows = []
    for d, flag, s0 in zip(cst["day"].to_list(), cst["lm_high"].to_list(), cst["S_noi"].to_list(), strict=True):
        s, _med, hi = SX.lm_high(lm, d)
        rows.append({"day": str(d), "stored": flag, "got": hi, "S_noi_diff": abs((s if np.isfinite(s) else 0) - (s0 if s0 is not None and np.isfinite(s0) else 0))})
    n_is = sum(1 for r in rows if r["day"] < C.CUT and r["got"] is True)
    c15 = {"expiries": len(rows), "flags_equal": sum(r["stored"] == r["got"] for r in rows), "n_lm_high": sum(r["got"] is True for r in rows),
           "n_lm_high_IS": n_is, "max_S_noi_diff": max(r["S_noi_diff"] for r in rows)}
    c15["exact"] = bool(c15["flags_equal"] == c15["expiries"] == 71 and c15["n_lm_high"] == 60 and c15["max_S_noi_diff"] < 1e-12)
    # cotx panel S_noi vs this reader
    pn = pd.read_parquet(C.ROOT / "data" / "research" / "cotx" / "panel.parquet", columns=["ticker", "report", "S_noi"])
    pn = pn[pn.ticker == "BTC=F"].dropna(subset=["S_noi"])
    pn["report"] = pd.to_datetime(pn.report).dt.date
    mine = D.tff_weekly(include_shutdown=True)[["report", "S"]]
    mm = pn.merge(mine, on="report")
    sn = {"common_reports": len(mm), "panel_rows": len(pn), "max_abs_diff": float(np.max(np.abs(mm.S_noi - mm.S))) if len(mm) else None}
    sn["exact"] = bool(len(mm) >= 400 and sn["max_abs_diff"] < 1e-12)
    res = {"futcarry": fut, "c15": c15, "c15_rows": rows, "cotx_s_noi": sn}
    C.save("premise_b.json", res)
    return res


# ============================================================================ (c) PS-1(d) for MEC-TFFBTC-BASIS
def _segments(p: pd.DataFrame) -> dict:
    isd = p[p.seg.isin(list(C.PERIODS))].reset_index(drop=True)
    ho = p[p.seg == "HO"].reset_index(drop=True)
    return {"IS": isd, "HO": ho}


def _idx_cache(n_by: dict, B: int, seed: int) -> dict:
    return {k: S.cbb_index(n, C.BLOCK, B, np.random.default_rng(seed + i)) for i, (k, n) in enumerate(sorted(n_by.items()))}


def _q(a, q):
    a = np.asarray([v for v in a if v is not None and np.isfinite(v)])
    return float(np.quantile(a, q)) if len(a) else float("nan")


def basis_worlds(p: pd.DataFrame, ycol: str = "zL", xcol: str = "zB", n_worlds: int = C.N_WORLDS, seed: int = C.SEED) -> dict:
    sg = _segments(p)
    I, H = sg["IS"], sg["HO"]
    y, x, seg = I[ycol].to_numpy(float), I[xcol].to_numpy(float), I.seg.to_numpy()
    yh, xh = H[ycol].to_numpy(float), H[xcol].to_numpy(float)
    n_by = {"pooled": len(I), **{k: int((seg == k).sum()) for k in C.PERIODS}, "HO": len(H)}
    idx = _idx_cache(n_by, C.N_BOOT_SIM, seed)
    rng = np.random.default_rng(seed + 50)
    worlds = {"shift": [], "aaft": []}
    for k in S.shift_offsets(len(I), n_worlds, rng, C.SHIFT_MIN):
        worlds["shift"].append(S.is_cells(x=np.roll(x, int(k)), y=y, seg=seg, idx=idx))
    for _ in range(n_worlds):
        worlds["aaft"].append(S.is_cells(x=S.aaft(x, rng), y=y, seg=seg, idx=idx))
    hw = {"block": [], "aaft": []}
    if len(H) >= 10:
        for j in rng.integers(0, len(I) - len(H), size=n_worlds):
            hw["block"].append(S.cell(x[j: j + len(H)], yh, idx=idx["HO"]))
        for _ in range(n_worlds):
            hw["aaft"].append(S.cell(S.aaft(xh, rng), yh, idx=idx["HO"]))
    # bare sizes
    size = {}
    for f, W in worlds.items():
        size[f] = {"pooled_pass": float(np.mean([w["pooled"]["pass_bare"] for w in W])),
                   "pooled_contra": float(np.mean([w["pooled"]["contra_bare"] for w in W])),
                   "joint_is_rule": float(np.mean([S.is_verdict(w, "pass_bare", "contra_bare") == "supports" for w in W])),
                   "coverage_pooled": float(np.mean([w["pooled"]["lb90"] <= 0 <= w["pooled"]["ub90"] for w in W])),
                   **{f"{k}_contra": float(np.mean([w[k].get("contra_bare", False) for w in W])) for k in C.PERIODS},
                   **{f"{k}_pass": float(np.mean([w[k].get("pass_bare", False) for w in W])) for k in C.PERIODS}, "worlds": len(W)}
    for f, W in hw.items():
        if W:
            size[f"HO_{f}"] = {"pass": float(np.mean([w["pass_bare"] for w in W])), "contra": float(np.mean([w["contra_bare"] for w in W])),
                               "worlds": len(W)}
    # studentized lines: the more conservative null quantile over the families, never looser than +-1.645
    lines = {"pooled": {"pass": max(1.645, *[_q([w["pooled"]["t"] for w in W], 0.95) for W in worlds.values()]),
                        "contra": min(-1.645, *[_q([w["pooled"]["t"] for w in W], 0.05) for W in worlds.values()])}}
    for k in C.PERIODS:
        lines[k] = {"pass": max(1.645, *[_q([w[k].get("t") for w in W], 0.95) for W in worlds.values()]),
                    "contra": min(-1.645, *[_q([w[k].get("t") for w in W], 0.05) for W in worlds.values()])}
    if hw["block"]:
        lines["HO"] = {"pass": max(1.645, *[_q([w["t"] for w in W], 0.95) for W in hw.values()]),
                       "contra": min(-1.645, *[_q([w["t"] for w in W], 0.05) for W in hw.values()])}
    # sizes after (registered rule: bare condition AND the line)
    after = {}
    for f, W in worlds.items():
        rs = [{kk: (vv | {"pass": bool(vv.get("pass_bare") and vv["t"] > lines[kk]["pass"]),
                          "contra": bool(vv.get("contra_bare") and vv["t"] < lines[kk]["contra"])} if vv.get("b") is not None else vv)
               for kk, vv in w.items()} for w in W]
        after[f] = {"joint_is_supports": float(np.mean([S.is_verdict(r) == "supports" for r in rs])),
                    "is_contradicts": float(np.mean([S.is_verdict(r) == "contradicts" for r in rs]))}
    for f, W in hw.items():
        if W:
            after[f"HO_{f}"] = {"pass": float(np.mean([w["pass_bare"] and w["t"] > lines["HO"]["pass"] for w in W])),
                                "contra": float(np.mean([w["contra_bare"] and w["t"] < lines["HO"]["contra"] for w in W]))}
    # power: planted rho on the real x with surrogate noise for y (AAFT of y and circular shifts of y)
    def std(a):
        return (a - a.mean()) / a.std(ddof=1)

    xs = std(x)
    power = {}
    for rho in C.RHOS:
        hits_is, hits_ho = [], []
        for w in range(n_worlds // 2):
            u = std(S.aaft(y, rng)) if w % 2 == 0 else std(np.roll(y, int(rng.integers(C.SHIFT_MIN, len(y) - C.SHIFT_MIN))))
            yy = rho * xs + np.sqrt(1 - rho * rho) * u
            cl = S.is_cells(x=x, y=yy, seg=seg, idx=idx, lines=lines)
            hits_is.append(S.is_verdict(cl) == "supports")
            if len(H) >= 10:
                uh = std(S.aaft(yh, rng))
                yyh = rho * std(xh) + np.sqrt(1 - rho * rho) * uh
                ch = S.cell(xh, yyh, idx=idx["HO"], lines=lines["HO"])
                hits_ho.append(bool(ch.get("pass")))
        power[str(rho)] = {"IS_joint": float(np.mean(hits_is)), "HO_pass": float(np.mean(hits_ho)) if hits_ho else None}
    return {"n": n_by, "size_bare": size, "lines": lines, "size_registered": after, "power": power,
            "max_bare_size": max(max(v.get("pooled_pass", 0), v.get("pooled_contra", 0), v.get("joint_is_rule", 0), v.get("pass", 0), v.get("contra", 0))
                                 for v in size.values())}


def _two_blocks(n: int, m: int, rng) -> tuple[int, int]:
    while True:
        a, b = (int(v) for v in rng.integers(0, n - m, size=2))
        if abs(a - b) >= m:
            return a, b


def later_basis(p: pd.DataFrame, n_l: int = 40, n_worlds: int = C.N_WORLDS, seed: int = C.SEED + 3) -> dict:
    """Lines for MEC-TFFBTC-BASIS-L (about 40 usable 2027 pairs): y from one IS block, x from a disjoint IS block (real noise,
    independent by construction); CBB t quantiles -> lines never looser than +-1.645; power at planted rho."""
    I = p[p.seg.isin(list(C.PERIODS))].reset_index(drop=True)
    y, x = I.zL.to_numpy(float), I.zB.to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = S.cbb_index(n_l, C.BLOCK, C.N_BOOT_SIM, np.random.default_rng(seed + 1))
    W = []
    for _ in range(n_worlds):
        a, b = _two_blocks(len(I), n_l, rng)
        W.append(S.cell(x[b: b + n_l], y[a: a + n_l], idx=idx))
    lines = {"pass": max(1.645, _q([w["t"] for w in W], 0.95)), "contra": min(-1.645, _q([w["t"] for w in W], 0.05))}
    size = {"bare_pass": float(np.mean([w["pass_bare"] for w in W])), "bare_contra": float(np.mean([w["contra_bare"] for w in W])),
            "after_pass": float(np.mean([w["pass_bare"] and w["t"] > lines["pass"] for w in W])),
            "after_contra": float(np.mean([w["contra_bare"] and w["t"] < lines["contra"] for w in W]))}

    def std(a):
        return (a - a.mean()) / a.std(ddof=1)

    power = {}
    for rho in C.RHOS:
        h = []
        for _ in range(n_worlds // 2):
            a, b = _two_blocks(len(I), n_l, rng)
            xx = x[b: b + n_l]
            yy = rho * std(xx) + np.sqrt(1 - rho * rho) * std(y[a: a + n_l])
            h.append(bool(S.cell(xx, yy, idx=idx, lines=lines).get("pass")))
        power[str(rho)] = float(np.mean(h))
    return {"n": n_l, "lines": lines, "size": size, "power": power}


def later_cotr(P: pd.DataFrame, n_l: int = 45, n_worlds: int = C.N_WORLDS, seed: int = C.SEED + 9) -> dict:
    """Lines for OSA-COTR-BTC-L (about 45 origins in 2027): IS rows of one block with the (s, c) of a disjoint block, the
    IS-fitted baseline, HO-style residual slope t; lines never looser than the t(n - 1) 5 % point."""
    from scipy import stats as ss

    I = P[P.seg == "IS"].reset_index(drop=True)
    s, c = I.s.to_numpy(float), I.c.to_numpy(float)
    vis = S.cotr_vars(I)
    rng = np.random.default_rng(seed)
    ts = []
    for _ in range(n_worlds):
        a, b = _two_blocks(len(I), n_l, rng)
        blk = I.iloc[a: a + n_l].reset_index(drop=True)
        ts.append(S.cotr_ho(vis, S.cotr_vars(blk, s[b: b + n_l], c[b: b + n_l]))["t"])
    tc = float(ss.t.ppf(0.95, n_l - 1))
    lines = {"pass": max(tc, _q(ts, 0.95)), "contra": min(-tc, _q(ts, 0.05))}
    ts = np.array(ts)
    return {"n": n_l, "tcrit": tc, "lines": lines, "size_bare": {"pass": float(np.mean(ts > tc)), "contra": float(np.mean(ts < -tc))},
            "size_after": {"pass": float(np.mean(ts > lines["pass"])), "contra": float(np.mean(ts < lines["contra"]))}}


def part_c() -> dict:
    t = D.tff_weekly()
    bd = D.basis_daily()
    p = D.weekly_pairs(t, bd)
    res = {"primary": basis_worlds(p), "later": later_basis(p)}
    C.save("premise_c.json", res)
    return res


# ============================================================================ (d) PS-1(d) for OSA-COTR-BTC
def cotr_worlds(P: pd.DataFrame, n_max: int = 400, seed: int = C.SEED + 7) -> dict:
    I = P[P.seg == "IS"].reset_index(drop=True)
    H = P[P.seg == "HO"].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    s, c = I.s.to_numpy(float), I.c.to_numpy(float)
    ts = []
    offs = S.shift_offsets(len(I), n_max, rng, C.COTR_SHIFT_MIN)
    for k in offs:
        ts.append(S.cotr_fit(S.cotr_vars(I, np.roll(s, int(k)), np.roll(c, int(k))))["t"])
    ts = np.array(ts)
    size = {"pass_t1645": float(np.mean(ts > 1.645)), "contra_t1645": float(np.mean(ts < -1.645)), "worlds": len(ts),
            "q05": float(np.quantile(ts, 0.05)), "q95": float(np.quantile(ts, 0.95))}
    lines = {"IS": {"pass": max(1.645, size["q95"]), "contra": min(-1.645, size["q05"])}}
    after = {"pass": float(np.mean(ts > lines["IS"]["pass"])), "contra": float(np.mean(ts < lines["IS"]["contra"]))}
    # HO worlds: (s, c) blocks of the IS series placed on the HO rows
    vis = S.cotr_vars(I)
    tho = []
    if len(H) >= 8:
        from scipy import stats as ss

        for j in rng.integers(0, len(I) - len(H), size=n_max):
            v = S.cotr_vars(H, s[j: j + len(H)], c[j: j + len(H)])
            tho.append(S.cotr_ho(vis, v)["t"])
        tho = np.array(tho)
        tcrit = float(ss.t.ppf(0.95, len(H) - 1))
        size["HO_pass_tcrit"] = float(np.mean(tho > tcrit))
        size["HO_contra_tcrit"] = float(np.mean(tho < -tcrit))
        size["HO_tcrit"] = tcrit
        lines["HO"] = {"pass": max(tcrit, float(np.quantile(tho, 0.95))), "contra": min(-tcrit, float(np.quantile(tho, 0.05)))}
        after["HO_pass"] = float(np.mean(tho > lines["HO"]["pass"]))
        after["HO_contra"] = float(np.mean(tho < lines["HO"]["contra"]))
    # power: planted gamma (c - mean c) on shifted worlds, gamma = rho x sd(residual of y on X) / sd(c)
    power = {}
    for rho in (0.10, 0.20):
        hi, hh = [], []
        for k in offs[: n_max // 2]:
            sw, cw = np.roll(s, int(k)), np.roll(c, int(k))
            v = S.cotr_vars(I, sw, cw)
            e = v["y"] - v["X"] @ np.linalg.lstsq(v["X"], v["y"], rcond=None)[0]
            g = rho * e.std() / cw.std()
            v["y"] = v["y"] + g * (cw - cw.mean())
            hi.append(S.cotr_fit(v)["t"] > lines["IS"]["pass"])
            if len(H) >= 8:
                j = int(rng.integers(0, len(I) - len(H)))
                vh = S.cotr_vars(H, s[j: j + len(H)], c[j: j + len(H)])
                vh["y"] = vh["y"] + g * (vh["c"] - cw.mean())
                hh.append(S.cotr_ho(vis, vh)["t"] > lines["HO"]["pass"])
        power[str(rho)] = {"IS": float(np.mean(hi)), "HO": float(np.mean(hh)) if hh else None}
    return {"n": {"IS": len(I), "HO": len(H)}, "size_bare": size, "lines": lines, "size_registered": after, "power": power}


def part_d() -> dict:
    t = D.tff_weekly()
    daily = D.btc_daily()
    P = D.cotr_panel(t, daily, crowd="W")
    PS_ = D.cotr_panel(t, daily, crowd="S")
    res = {"panel": {"IS": int((P.seg == "IS").sum()), "HO": int((P.seg == "HO").sum()),
                     "by_period": {k: int(v) for k, v in P.groupby("period").size().items()},
                     "first_origin": str(P.origin.min()), "last_origin": str(P.origin.max()),
                     "origin_after_release": bool((P.origin > P.release).all()),
                     "daily_first": str(daily.d.min()), "daily_last": str(daily.d.max()), "daily_missing_r": int(np.isnan(daily.r.to_numpy()[1:]).sum()),
                     "side_share_long_IS": float((P[P.seg == "IS"].s > 0).mean())},
           "asset_mgr": cotr_worlds(P), "lev_money_arm": cotr_worlds(PS_, n_max=200), "later": later_cotr(P)}
    C.save("premise_d.json", res)
    return res


# ============================================================================ (e) family, pins, checks
def part_e() -> dict:
    from ai_trader.research import ledger as LG

    root = C.ledger_root()
    fam = LG.family_of(C.FAMILY, root=root)
    return {"family_label": C.FAMILY, "ledger_family": fam, "n_trials": {"FORECAST": LG.n_trials("FORECAST", root=root),
                                                                          "PROGRAM": LG.n_trials("PROGRAM", root=root)}}


def checks(a, b, c, d, e) -> dict:
    pc = c["primary"]
    ck = {
        "tff_raw_rows_455": a["raw_rows"] == 455,
        "tff_single_market_133741": a["market_names"] == ["BITCOIN - CHICAGO MERCANTILE EXCHANGE"],
        "tff_no_duplicate_reports": a["duplicate_report_dates"] == 0,
        "tff_release_after_report": min(int(k) for k in a["release_minus_report_days"]) >= 2,
        "tff_all_released_by_fetch": a["released_after_fetch"] == 0,
        "rb1_futcarry_carry_table_exact": b["futcarry"]["exact"],
        "rb1_c15_lm_high_flags_exact": b["c15"]["exact"],
        "rb1_cotx_s_noi_exact": b["cotx_s_noi"]["exact"],
        "pairs_is_min": pc["n"]["pooled"] >= C.MIN_N["pooled"] and all(pc["n"][k] >= C.MIN_N["period"] for k in C.PERIODS),
        "basis_sizes_after_lines": all(v.get("joint_is_supports", 0) <= C.SIZE_TOL and v.get("is_contradicts", 0) <= C.SIZE_TOL
                                       and v.get("pass", 0) <= C.SIZE_TOL and v.get("contra", 0) <= C.SIZE_TOL for v in pc["size_registered"].values()),
        "cotr_origins_after_release": d["panel"]["origin_after_release"],
        "cotr_sizes_after_lines": all(v <= C.SIZE_TOL for v in d["asset_mgr"]["size_registered"].values()),
        "family_maps_forecast": e["ledger_family"] == "FORECAST",
        "later_sizes_after_lines": max(c["later"]["size"]["after_pass"], c["later"]["size"]["after_contra"], d["later"]["size_after"]["pass"],
                                       d["later"]["size_after"]["contra"]) <= C.SIZE_TOL,
    }
    return ck


def main(argv: list[str]) -> int:
    parts = argv or ["all"]
    if "all" in parts:
        parts = ["a", "b", "c", "d", "e"]
    fn = {"a": part_a, "b": part_b, "c": part_c, "d": part_d}
    for k in parts:
        if k in fn:
            C.log("premise", k)
            fn[k]()
    if "e" in parts:
        a, b, c, d = (C.load(f"premise_{k}.json") for k in "abcd")
        e = part_e()
        ck = checks(a, b, c, d, e)
        size_mb = sum(f.stat().st_size for f in C.OUT.rglob("*") if f.is_file()) / 1e6
        ck["outputs_under_20mb"] = size_mb < 20
        pr = {"checks": ck, "all_pass": all(ck.values()), "pins": C.pins(), "inputs": C.input_hashes(), "family": e,
              "lines_basis": c["primary"]["lines"], "lines_cotr": d["asset_mgr"]["lines"], "lines_cotr_lev": d["lev_money_arm"]["lines"],
              "lines_basis_later": c["later"]["lines"], "lines_cotr_later": d["later"]["lines"],
              "outputs_mb": size_mb}
        C.save("premise.json", pr)
        C.log("checks", ck, "all_pass", pr["all_pass"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
