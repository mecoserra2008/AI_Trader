"""D-TFFDIV-P and D-COTR-STEP: the TFFDIV premise (run before registration; no mean return of the rule on the real pairing of
positions and returns is computed here).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 \
        --name tffdiv -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tffdiv.premise [a b c d e | all]

(a) Coverage and point in time: the Nasdaq mini TFF rows joined across the 2022 renaming (one code), the usable weekly grid,
    NQ_F / ES_F daily with the roll QA, signal coverage, active reports per period (positions only), step candidates on the
    asset-manager / leveraged-fund shares (TFFNQ's rule and a persistence check), the quarterly roll pattern in the shares.
(b) RB-1: TFFNQ's two CME Bitcoin step dates from its frozen reader; TFFNQ's stored coverage counts and MEC-TFF-AMTIE's pooled
    and HO cells from its frozen run code; OSA-COTR-BTC's IS fit from TFFBTC's frozen code; parent pins.
(c) PS-1(d): the rule on real-noise worlds (joint AAFT surrogates of the two positioning shares with any persistent reporting
    steps placed back, AAFT surrogates of the trade-return series, both, circular shifts of the positions by multiples of 13
    reports); the bare HAC rule's sizes, a single-family line's cross-family sizes, the registered lines (the most
    conservative quantile over families), sizes after, power at planted means; HO lines and power; the later read's lines.
(d) D-COTR-STEP: OSA-COTR-BTC's registered IS statistic re-computed with z156 reset at 2021-11-02 and 2024-09-17, with the
    step quarters dropped, and both (a replay; no new verdict).
(e) family and trial counts on origin's ledger files; code pins and input hashes; all checks -> premise.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import timedelta

import numpy as np
import pandas as pd

from . import common as C
from . import data as D
from . import stats as S


# ============================================================================ (a) coverage
def _steps_block(t: pd.DataFrame) -> dict:
    out = {}
    for col in ("W", "F", "A"):
        cand = D.persistent_steps(t, col)
        dd = t[col].diff().abs().dropna().to_numpy()
        out[col] = {"tffnq_rule_candidates": [{k: (str(v) if k == "report" else v) for k, v in c.items()} for c in cand],
                    "persistent_steps": [str(c["report"]) for c in cand if c["step"]],
                    "abs_d_q99": float(np.quantile(dd, 0.99)), "abs_d_max": float(dd.max())}
    return out


def _roll_pattern(t: pd.DataFrame) -> dict:
    rw = D.roll_week(list(t.report))
    out = {"roll_week_reports": int(rw.sum()), "of": len(t)}
    for col in ("W", "F"):
        d = t[col].diff().to_numpy()
        out[col] = {"mean_d_roll_weeks": float(np.nanmean(d[rw])), "mean_d_other": float(np.nanmean(d[~rw])),
                    "sd_d_roll_weeks": float(np.nanstd(d[rw])), "sd_d_other": float(np.nanstd(d[~rw]))}
    sig = D.signal(t.W.to_numpy(float), t.F.to_numpy(float))
    s = sig["s"]
    f = np.isfinite(s)
    x = s[f] - s[f].mean()
    P = np.abs(np.fft.rfft(x)) ** 2
    fr = np.fft.rfftfreq(len(x))
    j = int(np.argmin(np.abs(fr - 1 / 13)))
    out["s_power_share_near_1_13"] = float(P[j - 2: j + 3].sum() / P[1:].sum())
    out["s_acf"] = {str(k): float(pd.Series(s).autocorr(k)) for k in (1, 2, 4, 13, 26)}
    pos = sig["pos"]
    out["active_share_roll_weeks"] = float(np.mean(pos[rw] != 0))
    out["active_share_other"] = float(np.mean(pos[~rw] != 0))
    return out


def part_a() -> dict:
    from ai_trader.research.tffnq import data as ND

    res = {}
    for name, code, fut in (("nq", C.CODE_NQ, C.NQF), ("es", C.CODE_ES, C.ESF)):
        raw = ND.tff_raw(code)
        names = raw.groupby("market_and_exchange_names").report.agg(["min", "max", "count"])
        wk_all = D.tff_weekly(code, include_shutdown=True)
        t = D.tff_weekly(code)
        rep = list(t.report)
        gaps = Counter((b - a).days for a, b in zip(rep[:-1], rep[1:], strict=True))
        j = [i for i, r in enumerate(rep) if str(r) >= "2022-02-08"][0]
        dW, dF = t.W.diff().to_numpy(), t.F.diff().to_numpy()
        sig = D.signal(t.W.to_numpy(float), t.F.to_numpy(float))
        Dd = D.daily(fut)
        p = D.panel(t=t, Dd=Dd, pos=sig["pos"])
        sg = D.segments(p)
        act = p[p.pos != 0]
        res[name] = {
            "code": code, "raw_rows": len(raw), "names": {k: [str(v["min"]), str(v["max"]), int(v["count"])] for k, v in names.iterrows()},
            "weekly_kept": len(wk_all), "shutdown": int(wk_all.shutdown.sum()), "used": len(t), "first": str(rep[0]), "last": str(rep[-1]),
            "report_gap_days": {str(k): int(v) for k, v in sorted(gaps.items())},
            "join_2022": {"last_old_name": str(rep[j - 1]), "first_new_name": str(rep[j]), "gap_days": (rep[j] - rep[j - 1]).days,
                          "dW": float(dW[j]), "dF": float(dF[j]), "dW_robust_z": float(dW[j] / (1.4826 * np.nanmedian(np.abs(dW - np.nanmedian(dW))))),
                          "dF_robust_z": float(dF[j] / (1.4826 * np.nanmedian(np.abs(dF - np.nanmedian(dF)))))},
            "release_after_report_min_days": int(min((r - q).days for q, r in zip(t.report, t.release, strict=True))),
            "nulls": int(t[["W", "F"]].isna().sum().sum()),
            "W_median_by_year": {str(k): float(v) for k, v in t.groupby([r.year for r in t.report]).W.median().items()},
            "F_median_by_year": {str(k): float(v) for k, v in t.groupby([r.year for r in t.report]).F.median().items()},
            "signal_first_finite": str(t.report[int(np.argmax(np.isfinite(sig["s"])))]),
            "daily_qa": Dd["qa"],
            "trades_by_seg": {str(k): int(v) for k, v in p.groupby(p.seg.fillna("none")).size().items()},
            "active_by_seg": {str(k): int(v) for k, v in act.groupby(act.seg.fillna("none")).size().items()},
            "long_short_IS": [int((sg["IS"].pos > 0).sum()), int((sg["IS"].pos < 0).sum())],
            "long_short_HO": [int((sg["HO"].pos > 0).sum()), int((sg["HO"].pos < 0).sum())],
            "entry_after_release": bool(all(e > r.isoformat() for e, r in zip(p.entry, p.release, strict=True))),
            "ho_first_last_entry": [str(sg["HO"].entry.min()), str(sg["HO"].entry.max())] if len(sg["HO"]) else None,
            "steps": _steps_block(t),
            "roll_pattern": _roll_pattern(t),
        }
    C.save("premise_a.json", res)
    return res


# ============================================================================ (b) RB-1
def part_b() -> dict:
    from ai_trader.research.tffbtc import common as TC
    from ai_trader.research.tffbtc import data as TD
    from ai_trader.research.tffbtc import stats as TS
    from ai_trader.research.tffnq import common as NC
    from ai_trader.research.tffnq import data as ND
    from ai_trader.research.tffnq import run as NR

    # 1. TFFNQ's two CME Bitcoin steps from its frozen reader and rule
    tb = ND.tff_weekly()
    steps = ND.step_reports(tb)
    st = {"got": [str(s) for s in steps], "expected": [str(s) for s in C.BTC_STEPS], "exact": tuple(steps) == C.BTC_STEPS}
    # 2. TFFNQ's stored coverage counts
    sa = json.loads((NC.OUT / "premise_a.json").read_text(encoding="utf-8"))
    nqw, esw = ND.tff_weekly(NC.CODE_NQ), ND.tff_weekly(NC.CODE_ES)
    got = {"btc_used": len(tb), "nq_raw": len(ND.tff_raw(NC.CODE_NQ)), "nq_used": len(nqw), "es_raw": len(ND.tff_raw(NC.CODE_ES)),
           "es_used": len(esw)}
    stored = {"btc_used": sa["tff_btc"]["used"], "nq_raw": sa["tff_nq_209742"]["raw_rows"], "nq_used": sa["tff_nq_209742"]["used_weekly"],
              "es_raw": sa["tff_es_13874A"]["raw_rows"], "es_used": sa["tff_es_13874A"]["used_weekly"]}
    counts = {"got": got, "stored": stored, "exact": got == stored}
    # 3. MEC-TFF-AMTIE's pooled / steps-out / HO cells from TFFNQ's frozen run code vs res.json
    rs = json.loads((NC.OUT / "res.json").read_text(encoding="utf-8"))
    Dn = ND.daily(NC.NQF)
    p = ND.panel(D=Dn, t=tb)
    cl = NR.cells(p, rs["lines"], steps)
    keys = ("n", "b", "t")
    amt = {s: {"got": {k: cl[s].get(k) for k in keys}, "stored": {k: rs["cells"][s].get(k) for k in keys}} for s in ("pooled", "steps_out", "HO")}
    amt["exact"] = bool(all(amt[s]["got"]["n"] == amt[s]["stored"]["n"] and abs(amt[s]["got"][k] - amt[s]["stored"][k]) < 1e-9
                            for s in ("pooled", "steps_out", "HO") for k in ("b", "t")))
    # 4. OSA-COTR-BTC IS fit from TFFBTC's frozen code vs res_cotr.json
    rc = json.loads((TC.OUT / "res_cotr.json").read_text(encoding="utf-8"))["asset_mgr"]
    used = TD.tff_weekly()
    P = TD.cotr_panel(used, TD.btc_daily(), crowd="W")
    fi = TS.cotr_fit(TS.cotr_vars(P[P.seg == "IS"].reset_index(drop=True)))
    cotr = {"got": {k: fi[k] for k in ("n", "beta_c", "t")}, "stored": {k: rc["IS"][k] for k in ("n", "beta_c", "t")}}
    cotr["exact"] = bool(fi["n"] == rc["IS"]["n"] and abs(fi["beta_c"] - rc["IS"]["beta_c"]) < 1e-12 and abs(fi["t"] - rc["IS"]["t"]) < 1e-9)
    pp = C.parent_pins_now()
    res = {"btc_steps": st, "tffnq_counts": counts, "amtie_cells": amt, "cotr_is_fit": cotr,
           "parent_pins": {"now": pp, "stored": C.PARENT_PINS, "equal": pp == C.PARENT_PINS}}
    C.save("premise_b.json", res)
    return res


# ============================================================================ (c) PS-1(d)
class Design:
    """The real design: report grid, trade rows (y, cost, seg, k), real positions; a world supplies positions and / or y."""

    def __init__(self, t: pd.DataFrame, Dd: dict, steps: list, h_weeks: int = C.H_WEEKS):
        self.t = t
        self.h = h_weeks
        self.steps = steps
        self.W, self.F = t.W.to_numpy(float), t.F.to_numpy(float)
        self.pos = D.signal(self.W, self.F)["pos"]
        base = D.trades(t, np.ones(len(t)), Dd, h_weeks)
        self.k = base.k.to_numpy(int)
        self.y = base.y.to_numpy(float)
        self.cost = base.cost.to_numpy(float)
        self.seg = base.seg.fillna("none").to_numpy()
        self.is_ = np.isin(self.seg, list(C.PERIODS))
        self.ho = self.seg == "HO"
        si = [list(t.report).index(s) for s in steps]
        jump_w = np.zeros(len(t))
        jump_f = np.zeros(len(t))
        for i in si:
            jump_w[i:] += self.W[i] - self.W[i - 1]
            jump_f[i:] += self.F[i] - self.F[i - 1]
        self.step_w, self.step_f = jump_w, jump_f

    def net(self, pos_grid: np.ndarray, y: np.ndarray, mu: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        p = pos_grid[self.k]
        return np.where(p != 0, p * y - self.cost + mu, 0.0), p

    def is_cells(self, pos_grid, y, lines=None, mu: float = 0.0) -> dict:
        n, p = self.net(pos_grid, y, mu)
        m = self.is_
        return S.cells(n[m], p[m], self.seg[m], lines, self.h)

    def ho_cell(self, pos_grid, y, lines=None, mu: float = 0.0) -> dict:
        n, p = self.net(pos_grid, y, mu)
        return S.cell(n[self.ho], p[self.ho], self.h, lines)

    def sur_pos(self, rng) -> np.ndarray:
        X = np.column_stack([self.W - self.step_w, self.F - self.step_f])
        Y = S.aaft_joint(X, rng)
        return D.signal(Y[:, 0] + self.step_w, Y[:, 1] + self.step_f)["pos"]

    def sur_y(self, rng) -> np.ndarray:
        y = self.y.copy()
        for m in (self.is_, self.ho):
            if m.sum() >= 8:
                y[m] = S.aaft(self.y[m], rng)
        return y


def primary_worlds(Dz: Design, n_worlds: int = C.N_WORLDS, seed: int = C.SEED) -> dict:
    rng = np.random.default_rng(seed)
    W = {"aaft_pos": [], "aaft_y": [], "aaft_both": [], "shift13_pos": []}
    HW = {"aaft_pos": [], "aaft_y": [], "aaft_both": [], "shift13_pos": [], "is_block_y": []}
    for _ in range(n_worlds):
        ps = Dz.sur_pos(rng)
        ys = Dz.sur_y(rng)
        W["aaft_pos"].append(Dz.is_cells(ps, Dz.y))
        HW["aaft_pos"].append(Dz.ho_cell(ps, Dz.y))
        W["aaft_y"].append(Dz.is_cells(Dz.pos, ys))
        HW["aaft_y"].append(Dz.ho_cell(Dz.pos, ys))
        ps2, ys2 = Dz.sur_pos(rng), Dz.sur_y(rng)
        W["aaft_both"].append(Dz.is_cells(ps2, ys2))
        HW["aaft_both"].append(Dz.ho_cell(ps2, ys2))
    for off in S.shift13(len(Dz.t), n_worlds, rng):
        pr = np.roll(Dz.pos, int(off))
        W["shift13_pos"].append(Dz.is_cells(pr, Dz.y))
        HW["shift13_pos"].append(Dz.ho_cell(pr, Dz.y))
    yi = Dz.y[Dz.is_]
    nh = int(Dz.ho.sum())
    for j in rng.integers(0, len(yi) - nh, size=n_worlds):
        yy = Dz.y.copy()
        yy[Dz.ho] = yi[j: j + nh]
        HW["is_block_y"].append(Dz.ho_cell(Dz.pos, yy))
    keys = ["pooled", *C.PERIODS]
    size_bare = {}
    for f, ws in W.items():
        size_bare[f] = {"worlds": len(ws),
                        **{f"{k}_pass": float(np.mean([w[k].get("pass_bare", False) for w in ws])) for k in keys},
                        **{f"{k}_contra": float(np.mean([w[k].get("contra_bare", False) for w in ws])) for k in keys},
                        "is_rule_supports": float(np.mean([S.is_verdict(w, "pass_bare", "contra_bare") == "supports" for w in ws])),
                        "is_rule_contradicts": float(np.mean([S.is_verdict(w, "pass_bare", "contra_bare") == "contradicts" for w in ws])),
                        "q95_pooled_m": S.q([w["pooled"].get("m") for w in ws], 0.95), "q05_pooled_m": S.q([w["pooled"].get("m") for w in ws], 0.05),
                        "pooled_n_median": float(np.median([w["pooled"]["n"] for w in ws]))}
    for f, ws in HW.items():
        size_bare[f"HO_{f}"] = {"worlds": len(ws), "pass": float(np.mean([w.get("pass_bare", False) for w in ws])),
                                "contra": float(np.mean([w.get("contra_bare", False) for w in ws])),
                                "q95_m": S.q([w.get("m") for w in ws], 0.95), "q05_m": S.q([w.get("m") for w in ws], 0.05),
                                "n_median": float(np.median([w["n"] for w in ws]))}
    lines = {k: {"pass": max(S.q([w[k].get("m") for w in ws], 0.95) for ws in W.values()),
                 "contra": min(S.q([w[k].get("m") for w in ws], 0.05) for ws in W.values())} for k in keys}
    lines["HO"] = {"pass": max(S.q([w.get("m") for w in ws], 0.95) for ws in HW.values()),
                   "contra": min(S.q([w.get("m") for w in ws], 0.05) for ws in HW.values())}

    def apply(w, L):
        return {kk: (vv | {"pass": bool(vv["m"] > L[kk]["pass"]), "contra": bool(vv["m"] < L[kk]["contra"])}
                     if vv.get("m") is not None else vv) for kk, vv in w.items()}

    after = {}
    for f, ws in W.items():
        rs = [apply(w, lines) for w in ws]
        after[f] = {"is_supports": float(np.mean([S.is_verdict(r) == "supports" for r in rs])),
                    "is_contradicts": float(np.mean([S.is_verdict(r) == "contradicts" for r in rs]))}
    for f, ws in HW.items():
        after[f"HO_{f}"] = {"pass": float(np.mean([w.get("m") is not None and w["m"] > lines["HO"]["pass"] for w in ws])),
                            "contra": float(np.mean([w.get("m") is not None and w["m"] < lines["HO"]["contra"] for w in ws]))}
    cross = {}
    for f, ws in W.items():
        lf = S.q([w["pooled"].get("m") for w in ws], 0.95)
        cross[f] = {"line": lf, **{g: float(np.mean([(w2["pooled"].get("m") or -9) > lf for w2 in ws2])) for g, ws2 in W.items()}}
    null_pooled = [w["pooled"].get("m") for ws in W.values() for w in ws]
    # power: planted mean mu on active trades (half: real positions with AAFT y; half: 13-shifted positions with real y)
    offs = S.shift13(len(Dz.t), n_worlds, rng)
    power = {}
    for mu in C.MUS:
        hi, hh = [], []
        for w in range(n_worlds // 2):
            if w % 2 == 0:
                pg, yy = Dz.pos, Dz.sur_y(rng)
            else:
                pg, yy = np.roll(Dz.pos, int(offs[w % len(offs)])), Dz.y
            hi.append(S.is_verdict(Dz.is_cells(pg, yy, lines, mu)) == "supports")
            yh = Dz.sur_y(rng)
            hh.append(bool(Dz.ho_cell(Dz.pos, yh, lines["HO"], mu).get("pass")))
        power[str(mu)] = {"IS_joint": float(np.mean(hi)), "HO_pass": float(np.mean(hh))}
    n_real = Dz.is_cells(Dz.pos, np.zeros_like(Dz.y))   # counts only (y zeroed: no return enters)
    n_by = {k: n_real[k]["n"] for k in keys} | {"HO": int(np.sum((Dz.pos[Dz.k] != 0) & Dz.ho))}
    return {"n_active": n_by, "size_bare": size_bare, "lines": lines, "size_registered": after, "cross_family_pooled_size": cross,
            "power": power, "null_pooled_m": null_pooled}


def later_lines(Dz: Design, n_l: int = C.N_LATER, n_worlds: int = C.N_WORLDS, seed: int = C.SEED + 3) -> dict:
    """DIR-TFF-AMLF-NQ-L: positions from one IS block of reports, y from a disjoint IS block (real noise, independent by
    construction); quantiles of the mean net -> lines; power at planted means."""
    rng = np.random.default_rng(seed)
    yi, ci = Dz.y[Dz.is_], Dz.cost[Dz.is_]
    pi = Dz.pos[Dz.k][Dz.is_]
    n = len(yi)

    def blocks():
        while True:
            a, b = (int(v) for v in rng.integers(0, n - n_l, size=2))
            if abs(a - b) >= n_l:
                return a, b

    def m_of(a, b, mu=0.0):
        p = pi[b: b + n_l]
        net = np.where(p != 0, p * yi[a: a + n_l] - ci[a: a + n_l] + mu, 0.0)
        return S.cell(net, p, Dz.h)

    ws = [m_of(*blocks()) for _ in range(n_worlds)]
    lines = {"pass": S.q([w.get("m") for w in ws], 0.95), "contra": S.q([w.get("m") for w in ws], 0.05)}
    size = {"bare_pass": float(np.mean([w.get("pass_bare", False) for w in ws])), "bare_contra": float(np.mean([w.get("contra_bare", False) for w in ws])),
            "after_pass": float(np.mean([w.get("m") is not None and w["m"] > lines["pass"] for w in ws])),
            "after_contra": float(np.mean([w.get("m") is not None and w["m"] < lines["contra"] for w in ws])),
            "n_active_median": float(np.median([w["n"] for w in ws]))}
    power = {}
    for mu in C.MUS:
        h = []
        for _ in range(n_worlds // 2):
            c = m_of(*blocks(), mu)
            h.append(bool(c.get("m") is not None and c["n"] >= C.MIN_N["L"] and c["m"] > lines["pass"]))
        power[str(mu)] = float(np.mean(h))
    return {"n": n_l, "lines": lines, "size": size, "power": power}


def design(code: str = C.CODE_NQ, fut: str = C.NQF, h_weeks: int = C.H_WEEKS) -> Design:
    t = D.tff_weekly(code)
    steps = sorted({c["report"] for col in ("W", "F") for c in D.persistent_steps(t, col) if c["step"]})
    return Design(t, D.daily(fut), steps, h_weeks)


def part_c() -> dict:
    Dz = design()
    prim = primary_worlds(Dz)
    null_m = prim.pop("null_pooled_m")
    res = {"steps_placed": [str(s) for s in Dz.steps], "primary": prim, "later": later_lines(Dz)}
    C.save("premise_c.json", res)
    C.save("null_pooled_m.json", null_m)
    return res


# ============================================================================ (d) D-COTR-STEP
def part_d() -> dict:
    from ai_trader.research.tffbtc import data as TD
    from ai_trader.research.tffbtc import stats as TS

    tp = json.loads((C.ROOT / "data" / "research" / "tffbtc" / "premise.json").read_text(encoding="utf-8"))
    line = tp["lines_cotr"]["IS"]
    used = TD.tff_weekly().sort_values("report").reset_index(drop=True)
    daily = TD.btc_daily()

    def fit(P):
        I = P[P.seg == "IS"].reset_index(drop=True)
        f = TS.cotr_fit(TS.cotr_vars(I))
        return {"n": f["n"], "beta_c": f["beta_c"], "t": f["t"], "pass_IS_line": bool(f["beta_c"] > 0 and f["t"] > line["pass"])}

    P0 = TD.cotr_panel(used, daily, crowd="W")
    # z156 reset at each step: the frozen panel built on each segment between steps (its rolling z restarts), concatenated
    idx = [int(np.flatnonzero(used.report.to_numpy() == s)[0]) for s in C.BTC_STEPS]
    cuts = [0, *idx, len(used)]
    Pr = pd.concat([TD.cotr_panel(used.iloc[a:b].reset_index(drop=True), daily, crowd="W") for a, b in zip(cuts[:-1], cuts[1:], strict=True)],
                   ignore_index=True).sort_values("report").reset_index(drop=True)

    def drop_q(P):
        m = np.zeros(len(P), bool)
        for s in C.BTC_STEPS:
            m |= np.array([s <= r < s + timedelta(days=C.STEP_DROP_DAYS) for r in P.report])
        return P[~m].reset_index(drop=True)

    res = {"registered_IS_line": line, "original": fit(P0), "z_reset": fit(Pr), "step_quarters_dropped": fit(drop_q(P0)),
           "z_reset_and_dropped": fit(drop_q(Pr)),
           "note": "replay of OSA-COTR-BTC's recorded IS statistic (tffbtc frozen cotr_panel / cotr_fit, crowd W); no new verdict"}
    C.save("premise_d.json", res)
    return res


# ============================================================================ (e) family, pins, checks
def part_e() -> dict:
    from ai_trader.research import ledger as LG

    root = C.ledger_root()
    fam = LG.family_of(C.FAMILY, root=root)
    return {"family_label": C.FAMILY, "ledger_family": fam, "cotr_maps_to": LG.family_of("COTR", root=root),
            "n_trials": {fam: LG.n_trials(fam, root=root), "PROGRAM": LG.n_trials("PROGRAM", root=root)}}


def checks(a, b, c, d, e) -> dict:
    pc = c["primary"]
    return {
        "nq_raw_rows_1072": a["nq"]["raw_rows"] == 1072,
        "nq_join_2022_one_week_gap": a["nq"]["join_2022"]["gap_days"] == 7,
        "nq_join_2022_no_jump": abs(a["nq"]["join_2022"]["dW_robust_z"]) < 5 and abs(a["nq"]["join_2022"]["dF_robust_z"]) < 5,
        "nq_no_null_shares": a["nq"]["nulls"] == 0,
        "release_after_report": a["nq"]["release_after_report_min_days"] >= 2,
        "entry_after_release": a["nq"]["entry_after_release"] and a["es"]["entry_after_release"],
        "rb1_btc_steps_exact": b["btc_steps"]["exact"],
        "rb1_tffnq_counts_exact": b["tffnq_counts"]["exact"],
        "rb1_amtie_cells_exact": b["amtie_cells"]["exact"],
        "rb1_cotr_is_fit_exact": b["cotr_is_fit"]["exact"],
        "parent_pins_unchanged": b["parent_pins"]["equal"],
        "dcotr_original_equals_recorded": abs(d["original"]["t"] - b["cotr_is_fit"]["stored"]["t"]) < 1e-9,
        "active_min": pc["n_active"]["pooled"] >= C.MIN_N["pooled"] and all(pc["n_active"][k] >= C.MIN_N["period"] for k in C.PERIODS),
        "sizes_after_lines": all(v.get("is_supports", 0) <= C.SIZE_TOL and v.get("is_contradicts", 0) <= C.SIZE_TOL
                                 and v.get("pass", 0) <= C.SIZE_TOL and v.get("contra", 0) <= C.SIZE_TOL for v in pc["size_registered"].values()),
        "later_sizes_after_lines": max(c["later"]["size"]["after_pass"], c["later"]["size"]["after_contra"]) <= C.SIZE_TOL,
        "family_maps_external": e["ledger_family"] == "EXTERNAL",
    }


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
        pr = {"checks": ck, "all_pass": all(ck.values()), "pins": C.pins(), "parent_pins": C.PARENT_PINS, "inputs": C.input_hashes(),
              "family": e, "steps_placed": c["steps_placed"], "lines": c["primary"]["lines"], "lines_later": c["later"]["lines"],
              "power": c["primary"]["power"], "power_later": c["later"]["power"], "outputs_mb": size_mb}
        C.save("premise.json", pr)
        C.log("checks", ck, "all_pass", pr["all_pass"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
