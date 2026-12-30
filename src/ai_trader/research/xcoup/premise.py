"""XCOUP + CRYSTATE premise D-XCOUP-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), before registration. Counts, reproductions,
null simulations and power only: no statistic of a target is computed (no crypto outcome on a futures shock day, no QQQ outcome on
a BTC up-stress day split by state). The shift nulls use outcomes on ordinary days only; power is parametric on the real counts.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 \
        --name xcoup -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.xcoup.premise [a b c d assemble | all]

a  Counts: the ideation pilot's nine conditioner counts (ZT_F <= -1.5 27 / 42 / 34 / 18 / 8, ZT_F >= +1.5 51 / 25 / 36 / 14 / 5,
   ZN_F <= -1.5 47 / 43 / 43 / 15 / 7, TLT <= -1.5 51 / 37 / 44 / 14 / 10, DX-Y >= +1.5 49 / 49 / 34 / 16 / 10, DX-Y <= -1.5
   55 / 33 / 42 / 14 / 10, UUP >= +1.5 63 / 54 / 37 / 13 / 10, GC_F <= -1.5 50 / 33 / 40 / 15 / 12, GC_F >= +1.5
   52 / 32 / 48 / 17 / 8) and the CRYSTATE state counts (up-stress high / low 22 / 31, 30 / 3, 38 / 22, 14 / 0, 8 / 2; down-stress
   high 19 / 43 / 19 / 22 / 10; high-state shares 0.35 / 0.92 / 0.69 / 0.94 / 0.94) must reproduce exactly; episodes; stale rows
   and roll days on shock days; the clock table.
b  RB-1: CRYUP's MEC-CRYEQ-UP cells from frozen code (cryup.run._cells on cryup.data.pairs('QQQ', 1.5)) equal
   data/research/cryup/res_up.json's primary cells in every key (D_up 0.057 / 0.303 / 0.217, thresholds).
c  XCOUP PS-1(d) / IP-1: a zero-correlation common-vol world (D centred at 0, co-exceedance inflated, false pass); the real design's
   ordinary-day shift null per era and pooled IS for the three ids (registered thresholds) and the calibrated rule's false-pass
   rate on the null's pseudo sets (every 3rd offset, B 1,000); power of the pooled rule with the no-contradiction clause at
   D 0.10 / 0.15 / 0.20 (tail mass 0.30 / 0.36) on the real shock days and episodes, and HO's.
d  CRYSTATE PS-1(d) / IP-1: the ordinary-day state shift null of the pooled within-era Delta (E1, E3) and its false-pass rates for
   (i) the ideation's rule (Delta > 0, lb90 > 0) and (ii) the calibrated rule; power at Delta 0.15 / 0.20 / 0.30 on the real
   up-stress days, states and episodes.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import stats as S

PILOT = {("ZT_F", -1): (27, 42, 34, 18, 8), ("ZT_F", 1): (51, 25, 36, 14, 5), ("ZN_F", -1): (47, 43, 43, 15, 7), ("TLT", -1): (51, 37, 44, 14, 10),
         ("DX-Y.NYB", 1): (49, 49, 34, 16, 10), ("DX-Y.NYB", -1): (55, 33, 42, 14, 10), ("UUP", 1): (63, 54, 37, 13, 10),
         ("GC_F", -1): (50, 33, 40, 15, 12), ("GC_F", 1): (52, 32, 48, 17, 8)}
STATE_PILOT = {"up": {"E1": (22, 31), "E2": (30, 3), "E3": (38, 22), "GAP": (14, 0), "HO": (8, 2)},
               "down_high": {"E1": 19, "E2": 43, "E3": 19, "GAP": 22, "HO": 10}, "share": {"E1": 0.35, "E2": 0.92, "E3": 0.69, "GAP": 0.94, "HO": 0.94}}
SETTLE = {"ZT_F / ZN_F (CBOT rates)": "settle 14:00 CT = 15:00 ET (rates class)", "GC_F (COMEX gold)": "settle 13:30 ET",
          "DX-Y.NYB (ICE dollar index, yfinance)": "close about 17:00 ET", "TLT / UUP (ETFs)": "16:00 ET close",
          "BTC-USD (yfinance)": "UTC day: closes 00:00 UTC of d + 1 = 19:00 / 20:00 ET of d"}


def _counts(sym: str, side: int, b: pl.DataFrame, drop_rolls: bool = False) -> tuple[tuple, dict]:
    d = D.design(sym, cf=b, drop_rolls=drop_rolls)
    s, _ = D.signed(d["z_f"].to_numpy(), side)
    cnt, eps, stale = [], {}, {}
    for e in C.SEGS:
        m = (d["era"] == e).to_numpy() & (s != 0)
        days = d["ds"].to_numpy()[m].tolist()
        cnt.append(len(days))
        eps[e] = int(C.episodes(days).max() + 1) if days else 0
        stale[e] = int((d["after_stale"].to_numpy()[m] | d["stale"].to_numpy()[m]).sum())
    return tuple(cnt), {"episodes": eps, "shock_days_on_or_after_stale_row": stale}


def part_a() -> dict:
    res: dict = {"part": "a", "checks": {}}
    b = D.crypto_frame("BTC")
    got, det = {}, {}
    for (sym, side), want in PILOT.items():
        c, x = _counts(sym, side, b)
        got[f"{sym}{'<' if side < 0 else '>'}"] = c
        det[f"{sym}{'<' if side < 0 else '>'}"] = x
    res["pilot_counts"] = got
    res["registered_counts_roll_days_removed"] = {f"{s}{'<' if sd < 0 else '>'}": _counts(s, sd, b, drop_rolls=True)[0] for (s, sd) in PILOT}
    res["detail"] = det
    res["checks"]["a.pilot_conditioner_counts_exact"] = bool(all(got[f"{s}{'<' if sd < 0 else '>'}"] == w for (s, sd), w in PILOT.items()))
    # gold two-sided count = < plus >
    gd = D.design("GC_F", cf=b, drop_rolls=False)
    s, _ = D.signed(gd["z_f"].to_numpy(), 0)
    res["gold_two_sided"] = {e: int(((gd["era"] == e).to_numpy() & (s != 0)).sum()) for e in C.SEGS}
    res["checks"]["a.gold_two_sided_is_sum"] = bool(all(res["gold_two_sided"][e] == got["GC_F<"][i] + got["GC_F>"][i] for i, e in enumerate(C.SEGS)))
    # roll days on shock days (cotx_data roll_conf, relfut.data.roll_dates; DX-Y and ETFs have none)
    from ai_trader.research.relfut import data as RD

    rolls = {}
    for sym, side in (("ZT_F", -1), ("GC_F", 0)):
        try:
            rd = RD.roll_dates(sym)
        except Exception as ex:  # noqa: BLE001  (arm bookkeeping only)
            rd = set()
            rolls[f"{sym}_error"] = str(ex)[:200]
        d = D.design(sym, cf=b, drop_rolls=False)
        ss, _ = D.signed(d["z_f"].to_numpy(), side)
        rolls[sym] = {e: int(sum(1 for x, f, er in zip(d["ds"].to_list(), ss != 0, d["era"].to_list(), strict=True) if f and er == e and x in rd)) for e in C.SEGS}
    res["roll_days_on_shock_days"] = rolls
    res["clock_table"] = SETTLE
    # CRYSTATE counts
    p = D.state_pairs()
    st = {"up": {}, "down_high": {}, "share": {}, "state_missing": {}, "up_episodes": {}}
    for e in C.SEGS:
        x = p.filter(pl.col("era") == e)
        hi = x["high"].to_numpy()
        us = x["ustress"].to_numpy()
        st["up"][e] = (int((us & hi).sum()), int((us & ~hi).sum()))
        st["down_high"][e] = int((x["dstress"].to_numpy() & hi).sum())
        st["share"][e] = round(float(hi.mean()), 2)
        st["state_missing"][e] = int((~x["state_ok"].to_numpy()).sum())
        st["up_episodes"][e] = {"high": int(C.episodes(x.filter(pl.col("ustress") & pl.col("high"))["ds"].to_list()).max() + 1) if st["up"][e][0] else 0,
                                "low": int(C.episodes(x.filter(pl.col("ustress") & ~pl.col("high"))["ds"].to_list()).max() + 1) if st["up"][e][1] else 0}
    res["state_counts"] = st
    res["checks"]["a.state_counts_exact"] = bool(st["up"] == STATE_PILOT["up"] and st["down_high"] == STATE_PILOT["down_high"] and st["share"] == STATE_PILOT["share"])
    res["checks"]["a.state_known_on_every_era_day"] = bool(all(v == 0 for v in st["state_missing"].values()))
    C.save("premise_a.json", res)
    C.log("a", res["checks"], got, st["up"])
    return res


# ============================================================================ b
def part_b() -> dict:
    res: dict = {"part": "b", "checks": {}}
    import json

    from ai_trader.research.cryup import common as UC
    from ai_trader.research.cryup import data as UD
    from ai_trader.research.cryup import run as UR

    cells = C.jsonable(UR._cells(UD.pairs("QQQ", 1.5)))
    ref = json.loads((UC.OUT / "res_up.json").read_text(encoding="utf-8"))["primary"]
    diff = {e: [k for k in ref[e] if cells[e].get(k) != ref[e].get(k)] for e in ref}
    res["cryup_cells"] = {e: {k: cells[e].get(k) for k in ("n_stress", "up", "down", "D_up", "lb90", "ub90", "null_q95", "pass")} for e in cells}
    res["cryup_diff_keys"] = diff
    res["checks"]["b.cryup_cells_exact"] = bool(all(not v for v in diff.values()))
    want = {"E1": 0.057, "E2": 0.303, "E3": 0.217}
    res["checks"]["b.cryup_D_up_3dp"] = bool(all(round(cells[e]["D_up"], 3) == v for e, v in want.items()))
    C.save("premise_b.json", res)
    C.log("b", res["checks"])
    return res


# ============================================================================ c
def _trailing_sd_rows(r: np.ndarray, w: int) -> np.ndarray:
    out = np.full(len(r), np.nan)
    for i in range(w, len(r)):
        out[i] = np.std(r[i - w:i], ddof=1)
    return out


def synth(rng: np.random.Generator, n: int = 1200, phi: float = 0.985, sd_h: float = 0.5) -> dict:
    burn = 200
    e = rng.standard_normal(n + burn) * sd_h * np.sqrt(1 - phi * phi)
    h = np.zeros(n + burn)
    for t in range(1, n + burn):
        h[t] = phi * h[t - 1] + e[t]
    v = np.exp(h)
    rf = 0.003 * v * rng.standard_t(4, n + burn) / np.sqrt(2)
    rb = 0.035 * v * rng.standard_t(4, n + burn) / np.sqrt(2)
    zf = rf / _trailing_sd_rows(rf, 60)
    zb = rb / _trailing_sd_rows(rb, 60)
    k = slice(burn, None)
    return {"zf": zf[k], "zb": zb[k]}


def _days_of(n: int) -> list[str]:
    from datetime import date, timedelta

    d0 = date(2000, 1, 3)
    return [(d0 + timedelta(days=int(i * 7 / 5))).isoformat() for i in range(n)]


def _pseudo_false_pass(days, zb, s, excl, c, q95, seed, every: int = 3, B: int = 1000, q50: float = 0.0) -> dict:
    sets = S.shift_sets(s, excl)[::every]
    fp = fpe = ct = ct0 = 0
    for j, (g, sr) in enumerate(sets):
        sd = [days[i] for i in np.nonzero(g)[0]]
        ep = C.episodes(sd)
        a, b = S.score_ab(zb[g], sr[g], c)
        d = float((a.sum() - b.sum()) / len(a))
        bt = S.boot_d(a, b, ep, B, seed + j)
        lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
        ok, cc = S.rule(d, lb, ub, q95, q50)
        fp += int(ok)
        fpe += int(d > 0 and lb > 0)
        ct += int(cc)
        ct0 += int(ub < 0)
    k = max(len(sets), 1)
    return {"pseudo_sets": len(sets), "false_pass_calibrated": fp / k, "false_pass_episode_rule": fpe / k, "false_contra": ct / k, "false_contra_ub_lt_0": ct0 / k}


def part_c(n_synth: int = 300, n_pow: int = 300) -> dict:
    res: dict = {"part": "c", "checks": {}}
    rng = np.random.default_rng(C.SEED + 1)
    # (1) synthetic zero-correlation common-vol world, ZT-like one-sided shock (z_F <= -1.5), crypto falls
    Ds, tr_s, tr_o, fp, ct = [], [], [], 0, 0
    for i in range(n_synth):
        w = synth(rng)
        zf, zb = w["zf"], w["zb"]
        m = np.isfinite(zf) & np.isfinite(zb)
        zf, zb = zf[m], zb[m]
        s, ex = D.signed(zf, -1)
        days = _days_of(len(zf))
        cl = S.cell(days, zb, s, ex, -1, C.SEED + 100 + i, B=1000, with_null=False)
        nul = S.shift_null(zb, s, ex, -1)[::3]
        ok, cc = S.rule(cl["D"], cl["lb90"], cl["ub90"], float(np.quantile(nul, 0.95)), float(np.quantile(nul, 0.5)))
        Ds.append(cl["D"])
        tr_s.append(cl["tail_rate_shock_days"])
        tr_o.append(cl["tail_rate_ordinary_days"])
        fp += int(ok)
        ct += int(cc)
    res["synthetic"] = {"sims": n_synth, "mean_D": float(np.mean(Ds)), "sd_D": float(np.std(Ds)), "tail_rate_shock_days": float(np.mean(tr_s)),
                        "tail_rate_ordinary_days": float(np.mean(tr_o)), "false_pass_calibrated": fp / n_synth, "false_contra": ct / n_synth}
    res["checks"]["c.synth_D_centred"] = bool(abs(np.mean(Ds)) < 0.015)
    res["checks"]["c.synth_coexceedance_trap_shown"] = bool(np.mean(tr_s) > np.mean(tr_o) + 0.02)
    res["checks"]["c.synth_false_pass_le_0.06"] = bool(fp / n_synth <= 0.06)
    # (2) real design thresholds and false-pass rates; (3) power
    b = D.crypto_frame("BTC")
    res["ids"] = {}
    thr: dict = {}
    for hid, sp in C.SPEC.items():
        d = D.design(sp["sym"], cf=b)
        s_all, ex_all = D.signed(d["z_f"].to_numpy(), sp["side"])
        zb_all, era, ds = d["zb"].to_numpy(), d["era"].to_numpy(), d["ds"].to_list()
        out: dict = {"cells": {}}
        thr[hid] = {}
        segs = {e: era == e for e in C.SEGS}
        segs["POOLED_IS"] = np.isin(era, list(C.IS_ERAS))
        for e, m in segs.items():
            days = [ds[i] for i in np.nonzero(m)[0]]
            zb, s, ex = zb_all[m], s_all[m], ex_all[m]
            nul = S.shift_null(zb, s, ex, sp["c"])
            q95 = float(np.quantile(nul, 0.95))
            thr[hid][e] = q95
            o = (s == 0) & ~ex
            oa, ob = S.score_ab(zb[o], np.ones(int(o.sum())), sp["c"])
            cellr = {"n_days": int(m.sum()), "n_shock": int((s != 0).sum()), "episodes": int(C.episodes([days[i] for i in np.nonzero(s != 0)[0]]).max() + 1),
                     "null_n": len(nul), "null_q05": float(np.quantile(nul, 0.05)), "null_q50": float(np.quantile(nul, 0.5)), "null_q95": q95,
                     "ordinary_tail_mass": float((np.abs(zb[o]) >= 1).mean()), "ordinary_D_same_direction": float((oa.sum() - ob.sum()) / max(int(o.sum()), 1))}
            if e in ("E1", "E2", "E3", "HO", "POOLED_IS"):
                cellr.update(_pseudo_false_pass(days, zb, s, ex, sp["c"], q95, C.SEED + 2000 + 37 * len(e), every=3 if e != "POOLED_IS" else 6,
                                                q50=float(np.quantile(nul, 0.5))))
            out["cells"][e] = cellr
        # power: parametric outcomes on the real shock days and episodes
        pw: dict = {}
        shock_eps = {}
        for e in (*C.IS_ERAS, "HO"):
            m = (era == e) & (s_all != 0)
            shock_eps[e] = C.episodes([ds[i] for i in np.nonzero(m)[0]])
        mp = np.isin(era, list(C.IS_ERAS)) & (s_all != 0)
        ep_pool = C.episodes([ds[i] for i in np.nonzero(mp)[0]])
        era_of_shock = era[mp]
        for T in (0.30, 0.36):
            for Dd in (0.0, 0.10, 0.15, 0.20):
                ok_p = ok_ho = ct_p = 0
                for r in range(n_pow):
                    u = rng.random(len(ep_pool))
                    a, bb = u < (T + Dd) / 2, (u >= (T + Dd) / 2) & (u < T)
                    dd = float((a.sum() - bb.sum()) / len(a))
                    bt = S.boot_d(a, bb, ep_pool, 1000, C.SEED + 5000 + r)
                    lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
                    ok, cc = S.rule(dd, lb, ub, thr[hid]["POOLED_IS"])
                    era_contra = False
                    for e in C.IS_ERAS:
                        me = era_of_shock == e
                        bte = S.boot_d(a[me], bb[me], shock_eps[e], 1000, C.SEED + 6000 + r)
                        era_contra |= bool(np.nanquantile(bte, 0.95) < 0)
                    ok_p += int(ok and not era_contra)
                    ct_p += int(cc or era_contra)
                    nho = len(shock_eps["HO"])
                    if nho:
                        u2 = rng.random(nho)
                        a2, b2 = u2 < (T + Dd) / 2, (u2 >= (T + Dd) / 2) & (u2 < T)
                        bt2 = S.boot_d(a2, b2, shock_eps["HO"], 1000, C.SEED + 7000 + r)
                        o2, _ = S.rule(float((a2.sum() - b2.sum()) / nho), np.nanquantile(bt2, 0.05), np.nanquantile(bt2, 0.95), thr[hid]["HO"])
                        ok_ho += int(o2)
                pw[f"T{T}_D{Dd}"] = {"pooled_pass_no_contra": ok_p / n_pow, "is_contra": ct_p / n_pow, "HO_pass": ok_ho / n_pow}
        out["power"] = pw
        out["later_read_needed"] = bool(pw["T0.3_D0.15"]["HO_pass"] < 0.5)
        res["ids"][hid] = out
        C.log("c", hid, {e: round(v, 4) for e, v in thr[hid].items()}, {k: v["pooled_pass_no_contra"] for k, v in pw.items()})
    res["thresholds_q95"] = thr
    res["checks"]["c.real_false_contra_le_0.07"] = bool(all(res["ids"][h]["cells"][e]["false_contra"] <= 0.07
                                                           for h in C.XIDS for e in ("E1", "E2", "E3", "POOLED_IS")))
    res["checks"]["c.real_false_pass_calibrated_le_0.07"] = bool(all(res["ids"][h]["cells"][e]["false_pass_calibrated"] <= 0.07
                                                                    for h in C.XIDS for e in ("E1", "E2", "E3", "POOLED_IS")))
    C.save("premise_c.json", res)
    return res


# ============================================================================ d
def _state_eras(p: pl.DataFrame) -> dict:
    out = {}
    for e in C.SEGS:
        x = p.filter(pl.col("era") == e)
        out[e] = {"ds": x["ds"].to_list(), "f": x["ustress"].to_numpy(), "excl": x["dstress"].to_numpy(), "up": x["up"].to_numpy(),
                  "dn": x["down"].to_numpy(), "hi": x["high"].to_numpy()}
    return out


def part_d(n_pow: int = 300) -> dict:
    res: dict = {"part": "d", "checks": {}}
    rng = np.random.default_rng(C.SEED + 3)
    p = D.state_pairs()
    E = _state_eras(p)
    # ordinary-day state shift null of the pooled Delta over the verdict eras (registered threshold); per era as reported
    nul = S.state_shift_null([(E[e]["f"], E[e]["excl"], E[e]["up"], E[e]["dn"], E[e]["hi"]) for e in C.STATE_ERAS])
    nul = nul[np.isfinite(nul)]
    q95 = float(np.quantile(nul, 0.95))
    res["pooled_null"] = {"n": len(nul), "q05": float(np.quantile(nul, 0.05)), "q50": float(np.quantile(nul, 0.5)), "q95": q95, "mean": float(nul.mean())}
    per = {}
    for e in C.SEGS:
        x = E[e]
        if x["hi"].all() or (~x["hi"]).all():
            per[e] = None
            continue
        ne = S.state_shift_null([(x["f"], x["excl"], x["up"], x["dn"], x["hi"])])
        ne = ne[np.isfinite(ne)]
        per[e] = {"n": len(ne), "q50": float(np.quantile(ne, 0.5)) if len(ne) else None, "q95": float(np.quantile(ne, 0.95)) if len(ne) else None}
    res["per_era_null"] = per
    # ordinary-day state contrast of QQQ's asymmetry (no up-stress day involved)
    res["ordinary_day_state_contrast"] = {}
    for e in C.SEGS:
        x = E[e]
        o = ~x["f"] & ~x["excl"]
        dl, nh, nl = S.era_delta(x["up"][o], x["dn"][o], x["hi"][o])
        res["ordinary_day_state_contrast"][e] = {"Delta_ordinary": dl, "n_high": nh, "n_low": nl}
    # false-pass rates on the null's pseudo sets (bootstrap B 500), every 2nd grid point
    fp_cal = fp_id = ct = ct0 = k = 0
    q50s = float(np.quantile(nul, 0.5))
    n_grid = 400
    for j in range(0, n_grid, 2):
        parts, dparts = [], []
        for e in C.STATE_ERAS:
            x = E[e]
            n = len(x["f"])
            ks = np.linspace(C.SHIFT_MIN, n - C.SHIFT_MIN, n_grid).astype(int)
            g = np.roll(x["f"], int(ks[j])) & ~x["f"] & ~x["excl"]
            idx = np.nonzero(g)[0]
            ep = C.episodes([x["ds"][i] for i in idx])
            parts.append((x["up"][g], x["dn"][g], x["hi"][g], ep))
            dparts.append((x["up"][g], x["dn"][g], x["hi"][g]))
        dl = S.pooled_delta(dparts)
        bt = S.boot_delta(parts, 500, C.SEED + 8000 + j)
        lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
        ok, cc = S.state_rule(dl, lb, ub, q95, q50s)
        fp_cal += int(ok)
        fp_id += int(dl > 0 and lb > 0)
        ct += int(cc)
        ct0 += int(ub < 0)
        k += 1
    res["false_pass"] = {"pseudo_sets": k, "calibrated": fp_cal / k, "ideation_rule": fp_id / k, "contra": ct / k, "contra_ub_lt_0": ct0 / k}
    res["checks"]["d.false_contra_le_0.07"] = bool(ct / k <= 0.07)
    res["checks"]["d.false_pass_calibrated_le_0.07"] = bool(fp_cal / k <= 0.07)
    # power: parametric outcomes on the real up-stress days / states / episodes; tail mass T, D_up(low) = base, D_up(high) = base + Delta
    pw = {}
    parts_real = []
    for e in C.STATE_ERAS:
        x = E[e]
        m = x["f"]
        parts_real.append((x["hi"][m], C.episodes([x["ds"][i] for i in np.nonzero(m)[0]])))
    for T in (0.35, 0.45):
        for base in (0.05, 0.15):
            for dlt in (0.0, 0.15, 0.20, 0.30):
                ok_n = ok_id = 0
                for r in range(n_pow):
                    parts = []
                    for hi, ep in parts_real:
                        dd = np.where(hi, base + dlt, base)
                        u = rng.random(len(hi))
                        up, dn = u < (T + dd) / 2, (u >= (T + dd) / 2) & (u < T)
                        parts.append((up, dn, hi, ep))
                    dl = S.pooled_delta([(a, b, h) for a, b, h, _ in parts])
                    bt = S.boot_delta(parts, 500, C.SEED + 9000 + r)
                    lb, ub = np.nanquantile(bt, 0.05), np.nanquantile(bt, 0.95)
                    ok, _ = S.state_rule(dl, lb, ub, q95)
                    ok_n += int(ok)
                    ok_id += int(dl > 0 and lb > 0)
                pw[f"T{T}_base{base}_Delta{dlt}"] = {"pass_calibrated": ok_n / n_pow, "pass_ideation_rule": ok_id / n_pow}
    res["power"] = pw
    res["threshold_q95"] = q95
    res["threshold_q50"] = q50s
    C.save("premise_d.json", res, out=C.OUT)
    C.log("d", res["pooled_null"], res["false_pass"], {k: v["pass_calibrated"] for k, v in pw.items() if "T0.35_base0.05" in k})
    return res


# ============================================================================ assemble
INPUTS = tuple(f"data/research/cotx/raw/{s}.parquet" for s in ("BTC-USD", "QQQ", "ZT_F", "ZN_F", "TLT", "DX-Y.NYB", "UUP", "GC_F", "SHY", "IEF", "GLD")) + (
    "data/research/cryup/res_up.json",)


def frozen_pins() -> dict:
    from ai_trader.research.cryeq import data as CD
    from ai_trader.research.cryeq import stats as SQ
    from ai_trader.research.crystate import run as SR
    from ai_trader.research.cryup import data as UD

    from . import later as LT
    from . import run as RN

    fns = [RN.cells_of, RN.companion, RN.run_x, LT.read_x, LT.read_state, SR.contrast, SR.run, SR._eras, SR._parts,D.fut_frame, D.crypto_frame, D.roll_days, D.design, D.design_1600, D.signed, D.corr_prev, D.state_pairs, S.score_ab, S.d_of, S.shift_null, S.shift_sets,
           S.rule, S.cell, S.x_verdicts, S.d_up, S.era_delta, S.pooled_delta, S.boot_delta, S.state_shift_null, S.state_rule,
           CD.btc_daily, CD.crypto_frame, CD.eth_daily, CD.btc_1600et, CD.etf_daily, CD.pairs, UD.pairs, UD.with_flags, SQ.boot_d, SQ.episode_sums]
    return {f"{f.__module__}.{f.__qualname__}": C.src_sha(f) for f in fns}


def assemble() -> dict:
    parts = {k: C.load(f"premise_{k}.json") for k in "abcd"}
    checks = {k: v for p in parts.values() for k, v in p["checks"].items()}
    pr = {"all_pass": bool(all(checks.values())), "checks": checks, "built": datetime.now(UTC).isoformat(),
          "sha256": {rel: C.sha_file(C.ROOT / rel) for rel in INPUTS}, "pins": frozen_pins(),
          "thresholds_q95": parts["c"]["thresholds_q95"], "state_threshold_q95": parts["d"]["threshold_q95"], "state_threshold_q50": parts["d"]["threshold_q50"],
          "thresholds_q50": {h: {e: parts["c"]["ids"][h]["cells"][e]["null_q50"] for e in parts["c"]["ids"][h]["cells"]} for h in C.XIDS},
          "later_reads": {h: parts["c"]["ids"][h]["later_read_needed"] for h in C.XIDS}, "as_of": C.AS_OF.isoformat()}
    C.save("premise.json", pr)
    C.log("premise all_pass", pr["all_pass"], {k: v for k, v in checks.items() if not v})
    return pr


def main(argv: list[str]) -> None:
    steps = argv or ["all"]
    if steps == ["all"]:
        steps = ["a", "b", "c", "d", "assemble"]
    for s in steps:
        C.log("premise part", s)
        {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "assemble": assemble}[s]()


if __name__ == "__main__":
    main(sys.argv[1:])
