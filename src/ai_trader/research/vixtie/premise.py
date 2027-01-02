"""D-VIXTIE-P: VIXTIE premise (no real state-split beta of ETH / the basket / BTC 1h and no real VIX-vs-NQ-variance forecast
comparison is computed here).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.vixtie.premise [a b c d e f | all]

a  clocks and coverage: which NQ_F 1h close matches the cotx daily close (15:00 / 16:00 / 17:00 ET bar ends); bn1h coverage of
   ETH, the five alts and BTC at the 16:00 ET clock; panel rows, NQ roll rows, days per era by VIX state (registered state,
   the ideation's prior-day state, the 756-day arm) against the ideation's pilot; share of days whose state differs between
   the registered and prior-day refs; inversion (VIX / VIX3M > 1), VVIX and VIX9D coverage; 1h hours by state and session;
   TRIG origins.
b  RB-1: BTCNQ2's IS b_tail / b_body 0.234 / 0.311 and VIX-arm all-day betas 0.355 / 0.222 (btcnq2.data / stats, frozen) and
   BTCEQ's IS b_cash 0.538 (btceq.data.panel + stats, frozen), each against the stored number.
c  PS-1(d) and IP-1 for MEC-VIXTIE-ALT: five null families (stats docstring) x b0 on the real NQ z and VIX state; lines for the
   pooled E1 + E3 t, each era, HO and the one-year window; sizes of the registered lines, of shift-only lines, of t > 1.645 and
   of the naive single-regression pooled contrast in the era-varying-beta worlds; the Forbes-Rigobon companion; joint-rule
   power (ETH and basket worlds share the shift / sign draws) at planted differences 0.05 / 0.10 / 0.15.
d  PS-1(d) and IP-1 for MEC-VIXTIE-BTC1H: shift (whole weeks), hetero and flip worlds on BTCEQ's panel; lines and power.
e  PS-1(d) and IP-1 for OSA-VIXTIE-TRIG: equal-accuracy null worlds (both features circularly shifted by >= 252 rows,
   independent or common shifts) on the real target; the ideation's rule (only the VIX feature shifted, the real NQ variance
   kept) checked on planted worlds where NQ variance drives the beta (its false-pass rate) and the registered rule's size
   there; power on worlds where the VIX state drives the beta.
f  pins (code and data hashes), family label, ids new on origin, later-read decisions, all_pass.
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from . import common as C
from . import data as D
from . import stats as S

PILOT = {"E1": (175, 109, 219), "E2": (20, 61, 293), "E3": (234, 171, 96), "HO": (41, 30, 51)}   # top / mid / bottom, NQ days
FAMS = ("shift", "hetero", "flip", "raw")


def _sha(p, lf: bool = False) -> str:
    b = open(p, "rb").read()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if lf else b).hexdigest()[:16]


def _qs(v: np.ndarray) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {"n": 0}
    return {"q05": float(np.percentile(v, 5)), "q50": float(np.percentile(v, 50)), "q95": float(np.percentile(v, 95)), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}


YWIN = ("2025-07-01", C.CUT)


def masks(P: dict, key: str = "ETH") -> dict:
    m = {e: D.seg_mask(P, a, b, key) for e, (a, b) in C.ERAS.items()}
    m["HO"] = D.seg_mask(P, *C.HO, key=key)
    m["L"] = D.seg_mask(P, *YWIN, key=key)
    return m


def _counts(ds: np.ndarray, st: np.ndarray, ok: np.ndarray) -> dict:
    out = {}
    for seg, (a, b) in (*C.ERAS.items(), ("HO", C.HO)):
        m = ok & (ds >= a) & (ds < b)
        out[seg] = {s: int((m & (st == s)).sum()) for s in ("hi", "mid", "lo")} | {"none": int((m & (st == "")).sum())}
    return out


def premise_a() -> dict:
    import polars as pl

    from ai_trader.research.btceq import data as BD

    out: dict = {"checks": {}}
    # 1. clock: NQ_F 1h bar-end hour (ET) whose close equals the cotx daily close
    h = pl.read_parquet(C.ROOT / "data" / "raw" / "ext" / "NQ_F_1h.parquet").select("ts", "close")
    h = h.with_columns((pl.col("ts") + pl.duration(hours=1)).dt.convert_time_zone("America/New_York").alias("end"))
    h = h.with_columns(pl.col("end").dt.strftime("%Y-%m-%d").alias("d"), pl.col("end").dt.hour().alias("H"), pl.col("end").dt.minute().alias("M"))
    dd = BD.cotx_close(C.NQF)
    clk = {}
    for H in (15, 16, 17):
        x = h.filter((pl.col("H") == H) & (pl.col("M") == 0))
        g = np.array([abs(np.log(c / dd[k])) for k, c in zip(x["d"].to_list(), x["close"].to_list(), strict=True) if k in dd and k < C.HO[1]])
        clk[f"{H}:00"] = {"n": len(g), "median_abs_logdiff": float(np.median(g)), "share_lt_2bp": float(np.mean(g < 2e-4))}
    out["clock_nq_daily_vs_1h_end"] = clk
    best = min(clk, key=lambda k: clk[k]["median_abs_logdiff"])
    out["checks"]["clock_16ET_best_match"] = best == "16:00"
    # 2. coverage of the crypto clock closes
    cl, info = {}, {}
    for s in (C.ETH, *C.ALTS, C.BTC):
        cl[s], info[s] = D.clock_closes(s)
    out["bn_clock"] = info
    P = D.daily_alt(C.NQF, closes=cl)
    out["panel"] = {"rows": len(P["ds"]), "first": str(P["ds"][0]), "last": str(P["ds"][-1]), "roll_rows": P["roll_rows"], "gap_gt5": P["gap_gt5"],
                    "finite_pairs": {k: int((np.isfinite(P["ys"][k]["z"]) & np.isfinite(P["zb"])).sum()) for k in P["ys"]}}
    nq_days = [d for d in BD.cotx_close(C.NQF) if "2021-01-04" <= d < C.HO[1]]
    out["panel"]["nq_days_without_eth_clock"] = len(set(nq_days) - set(P["ds"].tolist()))
    ok = np.isfinite(P["ys"]["ETH"]["z"]) & np.isfinite(P["zb"])
    st_reg = D.daily_state(P["ds"])
    st_pd = D.daily_state(P["ds"], prior_day=True)
    st_756 = D.daily_state(P["ds"], win=C.VIX_WIN_ARM)
    out["days_by_state"] = {"registered_252": _counts(P["ds"], st_reg, ok), "prior_day_252": _counts(P["ds"], st_pd, ok), "registered_756": _counts(P["ds"], st_756, ok),
                            "ideation_pilot_raw_nq_days": PILOT}
    both = ok & (st_reg != "") & (st_pd != "")
    out["state_change_share_registered_vs_prior_day"] = float(np.mean(st_reg[both] != st_pd[both]))
    # basket / BTC finite share
    okb = np.isfinite(P["ys"]["BASKET"]["z"]) & ok
    out["basket_finite_share_of_eth_days"] = float(okb.sum() / ok.sum())
    out["checks"]["basket_finite_>=95pct"] = out["basket_finite_share_of_eth_days"] >= 0.95
    c = out["days_by_state"]["registered_252"]
    out["checks"]["each_verdict_era_state_>=30"] = all(min(c[e]["hi"], c[e]["lo"]) >= C.MIN_STATE["era"] for e in C.VERDICT_ERAS)
    # VIX family coverage and inversion days
    vd, vc = D.vix()
    v3d, v3c = D.vix("IDX_VIX3M_1d")
    ref = D.prev_ref(P["ds"])
    inv = D.last_before(vd, vc, ref) / D.last_before(v3d, v3c, ref)
    out["inversion_days"] = {seg: int((ok & (P["ds"] >= a) & (P["ds"] < b) & (inv > 1)).sum()) for seg, (a, b) in (*C.ERAS.items(), ("HO", C.HO))}
    fam = {}
    for n in ("IDX_VIX_1d", "IDX_VIX3M_1d", "IDX_VIX9D_1d", "IDX_VVIX_1d"):
        a, b = D.vix(n)
        fam[n] = {"first": str(a[0]), "last": str(a[-1]), "rows": len(a)}
    out["vix_family"] = fam
    out["checks"]["vix_through_2026-12-19"] = fam["IDX_VIX_1d"]["last"] >= "2026-12-19"
    # ES panel
    Pe = D.daily_alt(C.ESF, closes=cl)
    oke = np.isfinite(Pe["ys"]["ETH"]["z"]) & np.isfinite(Pe["zb"])
    out["days_by_state_ES"] = _counts(Pe["ds"], D.daily_state(Pe["ds"]), oke)
    # 1h
    fs, cs = BD.fut_series(C.NQF), BD.crypto_series(C.BTC)
    P1 = D.panel1h(fs, cs)
    s1 = D.hourly_state(P1["td"])
    h1 = {}
    for sg in C.SEGS1H:
        m = P1["seg"] == sg
        h1[sg] = {"hours": int(m.sum()), "days": len(set(P1["td"][m].tolist()))}
        for ses in C.SESSIONS:
            for st in ("hi", "mid", "lo"):
                h1[sg][f"{ses}_{st}"] = int((m & (P1["session"] == ses) & (s1 == st)).sum())
    out["h1"] = h1
    out["checks"]["h1_IS_each_session_state_>=300"] = all(h1["IS"][f"{s}_{t}"] >= C.MIN_STATE_1H["IS"] for s in C.SESSIONS for t in ("hi", "lo"))
    # TRIG origins
    T = D.trig_panel()
    o = D.monthly_origins(T["ds"])
    fb = S.fwd_beta(T["za"], T["zb"])
    is_o = [i for i in o if i + C.TRIG_H < len(T["ds"]) and T["ds"][i + C.TRIG_H] < C.CUT and np.isfinite(fb[i])]
    ho_o = [i for i in o if T["ds"][i] >= C.CUT and np.isfinite(fb[i])]
    out["trig"] = {"rows": len(T["ds"]), "origins_IS": len(is_o), "origins_HO": len(ho_o), "first_origin": str(T["ds"][o[0]]),
                   "HO_origins": [str(T["ds"][i]) for i in ho_o], "qa": T["qa"]}
    out["checks"]["trig_IS_origins_>=60"] = len(is_o) >= 60
    C.save("premise_a.json", out)
    C.log("a", out["checks"], out["days_by_state"]["registered_252"], out["trig"]["origins_IS"], out["trig"]["origins_HO"])
    return out


def premise_b() -> dict:
    import json

    from ai_trader.research.btceq import data as BD
    from ai_trader.research.btceq import stats as BS
    from ai_trader.research.btcnq2 import common as N2C
    from ai_trader.research.btcnq2 import data as N2D
    from ai_trader.research.btcnq2 import stats as N2S

    res = json.loads((C.ROOT / "data" / "research" / "btcnq2" / "res.json").read_text(encoding="utf-8"))["MEC-BTCNQ-TAILBETA"]
    Dd = N2D.daily(N2C.BTCF, N2C.NQF, qa=True)
    mIS = N2D.seg_mask(Dd, *N2C.IS)
    c = N2S.one(N2S.tb(Dd["zb"][mIS], Dd["za"][mIS]))
    vs = N2D.vix_state(Dd["ds"])
    vb = {}
    for st in ("hi", "lo"):
        m = mIS & (vs == st)
        vb[st] = float(N2S.slope_hc(Dd["zb"][m], Dd["za"][m])[0][0])
    bt = json.loads((C.ROOT / "data" / "research" / "btceq" / "res.json").read_text(encoding="utf-8"))["segments"]["IS"]["b1"]
    P = BD.panel("NQ_F", "BTCUSDT")
    Q = BD.sub(P, P["seg"] == "IS")
    di, days = BS.day_index(Q["td"])
    M1 = BS.moments(di, len(days), Q["x"], Q["y"], Q["session"] == "cash")
    b1 = float(BS.beta_of(M1.sum(0)))
    st = res["segments"]["IS"]
    ar = res["arms"]
    out = {"btcnq2_IS": {"b_tail": c["b_tail"], "b_body": c["b_body"], "stored": [st["b_tail"], st["b_body"]]},
           "btcnq2_vix_arm": {"hi": vb["hi"], "lo": vb["lo"], "stored": [ar["vix_hi_all_days_beta"], ar["vix_lo_all_days_beta"]]},
           "btceq_IS_b_cash": {"reproduced": b1, "stored": bt, "days": len(days)}}
    out["checks"] = {"btcnq2_b_tail_body_0.234_0.311": bool(abs(c["b_tail"] - st["b_tail"]) < 1e-9 and abs(c["b_body"] - st["b_body"]) < 1e-9
                                                             and round(c["b_tail"], 3) == 0.234 and round(c["b_body"], 3) == 0.311),
                     "btcnq2_vix_arm_0.355_0.222": bool(abs(vb["hi"] - ar["vix_hi_all_days_beta"]) < 1e-9 and abs(vb["lo"] - ar["vix_lo_all_days_beta"]) < 1e-9
                                                        and round(vb["hi"], 3) == 0.355 and round(vb["lo"], 3) == 0.222),
                     "btceq_IS_b_cash_0.538": bool(abs(b1 - bt) < 1e-9 and round(b1, 3) == 0.538)}
    C.save("premise_b.json", out)
    C.log("b", out)
    return out


# ============================================================================ c: ALT worlds
def _kratio(V: dict) -> float:
    return float(np.nanmedian(V["sa"]) / np.nanmedian(V["sb"]))


def alt_worlds(P: dict, st: np.ndarray, n_worlds: int = C.N_WORLDS, seed: int = C.SEED, power: bool = True, fams=None, mode: str = "raw") -> dict:
    """mode 'raw' (registered): log-return slopes, families shift / hetero / flip / era (+ zconst sensitivity, not in the lines);
    mode 'z' (arm): z slopes, families shift / hetero / flip / raw / era (btcnq2's construction)."""
    if mode == "raw":
        Ve, Vb = D.raw_view(P, "ETH"), D.raw_view(P, "BASKET")
        gen = S.world_raw
        fams = fams or ("shift", "hetero", "flip")
        x = Ve["rb"]
    else:
        Ve, Vb = D.view(P, "ETH"), D.view(P, "BASKET")
        gen = S.world_y
        fams = fams or FAMS
        x = P["zb"]
    ke, kb = (_kratio(Ve), _kratio(Vb)) if mode == "raw" else (1.0, 1.0)
    M = masks(P, "ETH")
    fin = np.isfinite(P["ys"]["ETH"]["z"])
    ks = S.shift_ks(P["od"][fin], n_worlds)
    T = len(x)
    era_idx = {e: (P["ds"] >= a) & (P["ds"] < b) for e, (a, b) in C.ERAS.items()}
    hi = (st == "hi").astype(float)
    res, pw = {}, {}
    for fi, fam in enumerate(fams):
        for b0 in C.B0_GRID:
            sl = np.full(T, b0)
            Ye = gen(Ve, fam, sl * ke, ks, seed + 10 * fi)
            Yb = gen(Vb, fam, sl * kb, ks, seed + 10 * fi)
            res[f"{fam}|b0={b0:g}"] = {"eth": S.alt_stat(x, Ye, st, M), "bsk": S.alt_stat(x, Yb, st, M)}
            if fam == "flip" and abs(b0 - C.POWER_B0) < 1e-9:
                res[f"{fam}|b0={b0:g}"]["FR"] = _fr(x, Ye, st, M)
    for eb in C.ERA_B0:
        sl = np.full(T, 0.3)
        sl[era_idx["E1"]] = eb[0]
        sl[era_idx["E3"]] = eb[1]
        Ye = gen(Ve, "era", sl * ke, ks, seed + 99)
        Yb = gen(Vb, "era", sl * kb, ks, seed + 99)
        res[f"era|E1={eb[0]:g},E3={eb[1]:g}"] = {"eth": S.alt_stat(x, Ye, st, M), "bsk": S.alt_stat(x, Yb, st, M)}
    sens = {}
    if mode == "raw":
        for b0 in (0.15, 0.30, 0.45):
            sl = np.full(T, b0)
            Ye = gen(Ve, "zconst", sl * ke, ks, seed + 77)
            Yb = gen(Vb, "zconst", sl * kb, ks, seed + 77)
            sens[f"zconst|b0={b0:g}"] = {"eth": S.alt_stat(x, Ye, st, M), "bsk": S.alt_stat(x, Yb, st, M)}
    if power:
        for fam in ("shift", "flip"):
            for dl in C.DELTAS:
                sl = C.POWER_B0 + dl * hi
                Ye = gen(Ve, fam, sl * ke, ks, seed + 500)
                Yb = gen(Vb, fam, sl * kb, ks, seed + 500)
                pw[f"{fam}|d={dl:g}"] = {"eth": S.alt_stat(x, Ye, st, M), "bsk": S.alt_stat(x, Yb, st, M)}
    return {"worlds": res, "power": pw, "sens": sens, "n_worlds": len(ks), "ks_range": [min(ks), max(ks)], "k_eth": ke, "k_bsk": kb}


def _fr(x, Y, st, M):
    """Forbes-Rigobon companion in one world family: correlation hi - lo vs slope hi - lo (E1 + E3 days)."""
    m = M["E1"] | M["E3"]
    ch, cl = [], []
    for r in Y[:50]:
        a, b = S.corr_split(x, r, st, m)
        ch.append(a)
        cl.append(b)
    return {"corr_hi_minus_lo": np.array(ch) - np.array(cl)}


def alt_lines(res: dict, keys) -> dict:
    def q(k, seg, p):
        v = res[k]["eth"][seg]["t"]
        return float(np.percentile(v[np.isfinite(v)], p))

    return {"IS": {"pass": max(q(k, "POOL", 95) for k in keys), "contra": min(q(k, "POOL", 5) for k in keys)},
            "HO": {"pass": max(q(k, "HO", 95) for k in keys), "contra": min(q(k, "HO", 5) for k in keys)},
            "L": {"pass": max(q(k, "L", 95) for k in keys), "contra": min(q(k, "L", 5) for k in keys)},
            "era_q05": {e: max(q(k, e, 5) for k in keys) for e in C.VERDICT_ERAS}}


def alt_rates(W: dict, L: dict) -> dict:
    e, b = W["eth"], W["bsk"]
    per = np.all([e[x]["t"] >= L["era_q05"][x] for x in C.VERDICT_ERAS], axis=0)
    t = e["POOL"]["t"]
    is_pass = (t > L["IS"]["pass"]) & per & (b["POOL"]["diff"] > 0)
    ho_pass = e["HO"]["t"] > L["HO"]["pass"]
    return {"IS_pass": float(np.mean(is_pass)), "IS_pass_t_only": float(np.mean(t > L["IS"]["pass"])), "IS_contra": float(np.mean(t < L["IS"]["contra"])),
            "HO_pass": float(np.mean(ho_pass)), "HO_contra": float(np.mean(e["HO"]["t"] < L["HO"]["contra"])),
            "HO_pass_joint": float(np.mean(is_pass & ho_pass)),
            "L_pass": float(np.mean(e["L"]["t"] > L["L"]["pass"])), "L_contra": float(np.mean(e["L"]["t"] < L["L"]["contra"]))}


def _alt_summary(R: dict) -> dict:
    res = R["worlds"]
    keys = list(res)
    L = alt_lines(res, keys)
    L_shift = alt_lines(res, [k for k in keys if k.startswith("shift|")])
    size = {k: alt_rates(v, L) for k, v in res.items()}
    size_shift = {k: alt_rates(v, L_shift) for k, v in res.items()}
    z = 1.6448536269514722
    size_normal = {k: {"IS_pass": float(np.mean(v["eth"]["POOL"]["t"] > z)), "IS_contra": float(np.mean(v["eth"]["POOL"]["t"] < -z)),
                       "HO_pass": float(np.mean(v["eth"]["HO"]["t"] > z))} for k, v in res.items()}
    naive = {k: {"t_naive": _qs(v["eth"]["NAIVE"]["t"]), "t_pool": _qs(v["eth"]["POOL"]["t"]),
                 "naive_pass_1.645": float(np.mean(v["eth"]["NAIVE"]["t"] > z)), "naive_contra_1.645": float(np.mean(v["eth"]["NAIVE"]["t"] < -z)),
                 "naive_pass_at_registered_line": float(np.mean(v["eth"]["NAIVE"]["t"] > L["IS"]["pass"])),
                 "naive_contra_at_registered_line": float(np.mean(v["eth"]["NAIVE"]["t"] < L["IS"]["contra"]))} for k, v in res.items() if k.startswith("era|")}
    summ = {k: {seg: _qs(v["eth"][seg]["t"]) for seg in ("POOL", "HO", "L", "E1", "E2", "E3")} for k, v in res.items()}
    fr = {k: {"corr_hi_minus_lo": _qs(v["FR"]["corr_hi_minus_lo"]), "slope_diff_pool": _qs(v["eth"]["POOL"]["diff"])} for k, v in res.items() if "FR" in v}
    power = {k: alt_rates(v, L) for k, v in R["power"].items()}
    sens = {k: alt_rates(v, L) | {"t_pool": _qs(v["eth"]["POOL"]["t"])} for k, v in R["sens"].items()}
    out = {"n_worlds": R["n_worlds"], "ks_range_weeks": R["ks_range"], "k_eth": R["k_eth"], "k_bsk": R["k_bsk"], "summary_t": summ, "lines": L,
           "lines_shift_only": L_shift, "size_registered": size, "size_shift_only_lines": size_shift, "size_normal_1.645": size_normal,
           "naive_pooled_simpson": naive, "forbes_rigobon": fr, "power": power, "sensitivity": sens,
           "max_size_registered": max(max(s["IS_pass"], s["IS_contra"], s["HO_pass"], s["HO_contra"], s["L_pass"], s["L_contra"]) for s in size.values()),
           "max_size_shift_only": max(max(s["IS_pass_t_only"], s["IS_contra"], s["HO_pass"], s["HO_contra"]) for s in size_shift.values()),
           "max_size_normal": max(max(s.values()) for s in size_normal.values()),
           "max_size_naive_pooled_1.645": max(max(v["naive_pass_1.645"], v["naive_contra_1.645"]) for v in naive.values())}
    if power:
        out["power_IS_d0.10"] = min(power[f"{f}|d=0.1"]["IS_pass"] for f in ("shift", "flip"))
        out["power_HO_d0.10"] = min(power[f"{f}|d=0.1"]["HO_pass"] for f in ("shift", "flip"))
        out["power_L_d0.10"] = min(power[f"{f}|d=0.1"]["L_pass"] for f in ("shift", "flip"))
        out["power_IS_d0.15"] = min(power[f"{f}|d=0.15"]["IS_pass"] for f in ("shift", "flip"))
        out["power_HO_d0.15"] = min(power[f"{f}|d=0.15"]["HO_pass"] for f in ("shift", "flip"))
    return out


def premise_c() -> dict:
    P = D.daily_alt(C.NQF)
    st = D.daily_state(P["ds"])
    R = alt_worlds(P, st, mode="raw")
    out = _alt_summary(R)
    Rz = alt_worlds(P, st, mode="z")
    out["z_arm"] = _alt_summary(Rz)
    out["n_state_days"] = {seg: {"hi": int(R["worlds"]["shift|b0=0"]["eth"][seg]["n_hi"][0]), "lo": int(R["worlds"]["shift|b0=0"]["eth"][seg]["n_lo"][0])}
                           for seg in ("E1", "E2", "E3", "HO", "L")}
    # arms' lines (fewer worlds, no power): 756-day terciles, ES for NQ, the ideation's prior-day state (raw statistic)
    st756 = D.daily_state(P["ds"], win=C.VIX_WIN_ARM)
    R7 = alt_worlds(P, st756, n_worlds=150, seed=C.SEED + 7, power=False)
    Pe = D.daily_alt(C.ESF)
    Re = alt_worlds(Pe, D.daily_state(Pe["ds"]), n_worlds=150, seed=C.SEED + 77, power=False)
    Rp = alt_worlds(P, D.daily_state(P["ds"], prior_day=True), n_worlds=150, seed=C.SEED + 17, power=False)
    out["lines_756"] = alt_lines(R7["worlds"], list(R7["worlds"]))
    out["lines_ES"] = alt_lines(Re["worlds"], list(Re["worlds"]))
    out["lines_prior_day"] = alt_lines(Rp["worlds"], list(Rp["worlds"]))
    out["ideation_power_haircut_0.5"] = 0.40 * 0.5
    out["later_read_needed"] = bool(out["power_HO_d0.10"] < 0.5)
    out["checks"] = {"registered_size_<=0.06_all_families": bool(out["max_size_registered"] <= C.SIZE_TOL)}
    C.save("premise_c.json", out)
    C.log("c", {"lines": out["lines"], "max_size": out["max_size_registered"], "shift_only": out["max_size_shift_only"], "normal": out["max_size_normal"],
                "naive": out["max_size_naive_pooled_1.645"], "sens": {k: (v["IS_pass"], v["t_pool"]["q50"]) for k, v in out["sensitivity"].items()},
                "power": {k: (round(v["IS_pass"], 3), round(v["HO_pass"], 3), round(v["L_pass"], 3)) for k, v in out["power"].items()},
                "z_arm_lines": out["z_arm"]["lines"], "z_power": {k: round(v["IS_pass"], 3) for k, v in out["z_arm"]["power"].items()}})
    return out


# ============================================================================ d: BTC 1h worlds
def h1_worlds(P: dict, st: np.ndarray, zsrc: dict, n_worlds: int = C.N_WORLDS_1H, seed: int = C.SEED + 300, power: bool = True, mode: str = "raw") -> dict:
    """mode 'raw' (registered): x / y = raw 1h log returns, noise = BTC's raw returns shifted by whole weeks (zsrc = {t, z: r});
    mode 'z' (arm): BTCEQ's z and crypto_z_all as the shift source. Families shift / hetero (noise x sqrt((1 + z_x^2) / 2)) /
    flip (same-hour sign flip)."""
    from ai_trader.research.btceq import stats as BS

    t = P["t"]
    x, y = (P["xr"], P["yr"]) if mode == "raw" else (P["x"], P["y"])
    k = float(np.nanstd(y) / np.nanstd(x)) if mode == "raw" else 1.0
    M = {sg: P["seg"] == sg for sg in C.SEGS1H}
    lo = int(t.min()) - 40 * C.DAY
    span_w = int(np.ceil((int(t.max()) + C.DAY - lo) / (7 * C.DAY)))
    Lspan = span_w * 7 * C.DAY
    mz = (zsrc["t"] >= lo) & (zsrc["t"] < lo + Lspan) & np.isfinite(zsrc["z"])
    zt, zv = zsrc["t"][mz], zsrc["z"][mz]
    ws = [int(w) for w in np.unique(np.linspace(2, span_w - 2, n_worlds).round().astype(int))]
    E = np.vstack([BS.shift_lookup(t, zt, zv, 7 * w, lo, Lspan) for w in ws])
    rng = np.random.default_rng(seed)
    eta = rng.choice(np.array([-1.0, 1.0]), size=E.shape)
    hi = (st == "hi").astype(float)
    het = np.sqrt((1 + P["x"] ** 2) / 2)[None, :]
    b0 = 0.5 * k
    res = {"shift": S.h1_stat(x, b0 * x[None, :] + E, st, P["session"], M),
           "hetero": S.h1_stat(x, b0 * x[None, :] + E * het, st, P["session"], M),
           "flip": S.h1_stat(x, b0 * x[None, :] + eta * y[None, :], st, P["session"], M)}
    pw = {}
    if power:
        for dl in C.DELTAS_1H:
            sl = (0.5 + dl * hi) * k
            pw[f"shift|d={dl:g}"] = S.h1_stat(x, sl[None, :] * x[None, :] + E, st, P["session"], M)
            pw[f"flip|d={dl:g}"] = S.h1_stat(x, sl[None, :] * x[None, :] + eta * y[None, :], st, P["session"], M)
    return {"worlds": res, "power": pw, "n_worlds": len(ws), "weeks_range": [min(ws), max(ws)], "k": k}


def h1_lines(res: dict) -> dict:
    def q(k, sg, c, p):
        v = res[k][sg][c]["t"]
        return float(np.percentile(v[np.isfinite(v)], p))

    K = list(res)
    return {"IS": {"pass": max(q(k, "IS", "POOL", 95) for k in K), "contra": min(q(k, "IS", "POOL", 5) for k in K)},
            "HO": {"pass": max(q(k, "HO", "POOL", 95) for k in K), "contra": min(q(k, "HO", "POOL", 5) for k in K)},
            "ses_q05": {s: max(q(k, "IS", s, 5) for k in K) for s in C.SESSIONS}}


def h1_rates(W: dict, L: dict) -> dict:
    per = np.all([W["IS"][s]["t"] >= L["ses_q05"][s] for s in C.SESSIONS], axis=0)
    t = W["IS"]["POOL"]["t"]
    return {"IS_pass": float(np.mean((t > L["IS"]["pass"]) & per)), "IS_contra": float(np.mean(t < L["IS"]["contra"])),
            "HO_pass": float(np.mean(W["HO"]["POOL"]["t"] > L["HO"]["pass"])), "HO_contra": float(np.mean(W["HO"]["POOL"]["t"] < L["HO"]["contra"]))}


def _h1_summary(R: dict) -> dict:
    L = h1_lines(R["worlds"])
    size = {k: h1_rates(v, L) for k, v in R["worlds"].items()}
    z = 1.6448536269514722
    size_normal = {k: {"IS_pass": float(np.mean(v["IS"]["POOL"]["t"] > z)), "IS_contra": float(np.mean(v["IS"]["POOL"]["t"] < -z)),
                       "HO_pass": float(np.mean(v["HO"]["POOL"]["t"] > z))} for k, v in R["worlds"].items()}
    Ls = h1_lines({"shift": R["worlds"]["shift"]})
    size_shift = {k: h1_rates(v, Ls) for k, v in R["worlds"].items()}
    power = {k: h1_rates(v, L) for k, v in R["power"].items()}
    summ = {k: {sg: {c: _qs(v[sg][c]["t"]) for c in (*C.SESSIONS, "POOL")} for sg in C.SEGS1H} for k, v in R["worlds"].items()}
    out = {"n_worlds": R["n_worlds"], "weeks_range": R["weeks_range"], "k": R["k"], "lines": L, "lines_shift_only": Ls, "size_registered": size,
           "size_shift_only_lines": size_shift, "size_normal_1.645": size_normal, "summary_t": summ, "power": power,
           "max_size_registered": max(max(s.values()) for s in size.values()), "max_size_shift_only": max(max(s.values()) for s in size_shift.values()),
           "max_size_normal": max(max(s.values()) for s in size_normal.values())}
    out["power_IS_d0.05"] = min(power[f"{f}|d=0.05"]["IS_pass"] for f in ("shift", "flip"))
    out["power_HO_d0.05"] = min(power[f"{f}|d=0.05"]["HO_pass"] for f in ("shift", "flip"))
    out["power_IS_d0.10"] = min(power[f"{f}|d=0.1"]["IS_pass"] for f in ("shift", "flip"))
    out["power_HO_d0.10"] = min(power[f"{f}|d=0.1"]["HO_pass"] for f in ("shift", "flip"))
    return out


def premise_d() -> dict:
    from ai_trader.research.btceq import data as BD

    fs, cs = BD.fut_series(C.NQF), BD.crypto_series(C.BTC)
    P = D.add_raw_1h(D.panel1h(fs, cs), fs, cs)
    st = D.hourly_state(P["td"])
    out = _h1_summary(h1_worlds(P, st, {"t": cs["t"], "z": cs["r"]}, mode="raw"))
    out["z_arm"] = _h1_summary(h1_worlds(P, st, BD.crypto_z_all(cs), mode="z"))
    out["later_read_needed"] = bool(out["power_HO_d0.10"] < 0.5)
    out["checks"] = {"registered_size_<=0.06": bool(out["max_size_registered"] <= C.SIZE_TOL)}
    C.save("premise_d.json", out)
    C.log("d", {"lines": out["lines"], "max_size": out["max_size_registered"], "shift_only": out["max_size_shift_only"], "normal": out["max_size_normal"],
                "power": {k: (round(v["IS_pass"], 3), round(v["HO_pass"], 3)) for k, v in out["power"].items()},
                "z_lines": out["z_arm"]["lines"], "z_max_size": out["z_arm"]["max_size_registered"]})
    return out


# ============================================================================ e: TRIG
def trig_inputs(T: dict | None = None) -> dict:
    T = T or D.trig_panel()
    ds = T["ds"]
    o = D.monthly_origins(ds)
    st = D.daily_state(ds, prior_day=True)             # last VIX row strictly before the origin's trade date (known at its 16:00 ET close)
    FA = S.state_features(st)
    FB = D.log_rv(T["rb"])[:, None]
    is_o = np.array([i for i in o if i + C.TRIG_H < len(ds) and ds[i + C.TRIG_H] < C.CUT], int)
    ho_o = np.array([i for i in o if ds[i] >= C.CUT and i + C.TRIG_H < len(ds)], int)
    return {"T": T, "st": st, "FA": FA, "FB": FB, "is_o": is_o, "ho_o": ho_o}


def trig_target(T: dict) -> np.ndarray:
    """Registered target: the raw-return beta (hedge-ratio units) of BTC_F on NQ_F over the next 20 rows, on rows where both
    z's are defined (btcnq2's roll QA applies to the raw returns)."""
    ok = np.isfinite(T["za"]) & np.isfinite(T["zb"])
    return S.fwd_beta(np.where(ok, T["ra"], np.nan), np.where(ok, T["rb"], np.nan))


def trig_dm(FA, FB, y, origins) -> dict:
    fA = S.expanding_forecast(FA, y, origins)
    fB = S.expanding_forecast(FB, y, origins)
    e_a, e_b = fA - y[origins], fB - y[origins]
    return S.dm(e_a, e_b)


def trig_null(I: dict, y: np.ndarray, n: int = C.N_WORLDS_TRIG, seed: int = C.SEED + 700) -> dict:
    T = len(y)
    rng = np.random.default_rng(seed)
    out = {"indep": {"IS": [], "HO": []}, "common": {"IS": [], "HO": []}}
    for _ in range(n):
        ka, kb = (int(v) for v in rng.integers(C.TRIG_SHIFT_MIN, T - C.TRIG_SHIFT_MIN, 2))
        for fam, (a, b) in (("indep", (ka, kb)), ("common", (ka, ka))):
            FA, FB = S.circ(I["FA"], a), S.circ(I["FB"], b)
            for sg, oo in (("IS", I["is_o"]), ("HO", I["ho_o"])):
                out[fam][sg].append(trig_dm(FA, FB, y, oo)["dm"])
    return {f: {sg: np.array(v) for sg, v in d.items()} for f, d in out.items()}


def trig_lines(nl: dict) -> dict:
    def q(v, p):
        return float(np.percentile(v[np.isfinite(v)], p))

    return {sg: {"pass": max(q(nl[f][sg], 95) for f in nl), "contra": min(q(nl[f][sg], 5) for f in nl)} for sg in ("IS", "HO")}


def trig_planted(I: dict, kind: str, L: dict, n: int = C.N_PLANT, n_inner: int = C.N_INNER, seed: int = C.SEED + 800) -> dict:
    """Worlds y* = b(t) x + BTC z shifted by whole weeks (real NQ z x); b(t) driven by NQ variance ('B') or the VIX state ('A')."""
    from ai_trader.research.btcnq2 import stats as S2

    T = I["T"]
    ok = np.isfinite(T["za"]) & np.isfinite(T["zb"])
    x, od = np.where(ok, T["rb"], np.nan), T["od"]
    ra = np.where(ok, T["ra"], np.nan)
    kr = float(np.nanmedian(T["sa"]) / np.nanmedian(T["sb"]))
    fin = np.isfinite(ra)
    ks = S2.shift_ks(od[fin], n)
    Ew = S2.shift_values(od, od[fin], ra[fin], ks)
    fb = I["FB"][:, 0]
    zf = (fb - np.nanmean(fb)) / np.nanstd(fb)
    if kind == "B":
        bt = 0.3 + 0.15 * np.nan_to_num(np.r_[np.nan, zf[:-1]])       # beta on row t from NQ variance known at row t - 1
    else:
        bt = 0.222 + 0.133 * (I["st"] == "hi")                           # BTCNQ2's printed gap (seen), as a planted effect
    rng = np.random.default_rng(seed)
    reg_pass, ide_pass, dms = [], [], []
    for w in range(len(ks)):
        y = S.fwd_beta(kr * bt * x + Ew[w], x)
        r = trig_dm(I["FA"], I["FB"], y, I["is_o"])
        dms.append(r["dm"])
        reg_pass.append(r["dm"] > L["IS"]["pass"] and r["mse_A"] < r["mse_B"])
        if kind == "B":
            inner = []
            for _ in range(n_inner):
                k = int(rng.integers(C.TRIG_SHIFT_MIN, len(y) - C.TRIG_SHIFT_MIN))
                inner.append(trig_dm(S.circ(I["FA"], k), I["FB"], y, I["is_o"])["dm"])
            inner = np.array(inner)
            ide_pass.append(r["dm"] > float(np.percentile(inner[np.isfinite(inner)], 95)))
    out = {"worlds": len(ks), "dm": _qs(np.array(dms)), "registered_pass": float(np.mean(reg_pass))}
    if kind == "B":
        out["ideation_rule_pass"] = float(np.mean(ide_pass))
    return out


def premise_e() -> dict:
    I = trig_inputs()
    y = trig_target(I["T"])
    nl = trig_null(I, y)
    L = trig_lines(nl)
    size = {f: {"IS_pass": float(np.mean(v["IS"] > L["IS"]["pass"])), "IS_contra": float(np.mean(v["IS"] < L["IS"]["contra"])),
                "HO_contra": float(np.mean(v["HO"] < L["HO"]["contra"]))} for f, v in nl.items()}
    z = 1.6448536269514722
    size_bare = {f: {"IS_pass": float(np.mean(v["IS"] > z)), "IS_contra": float(np.mean(v["IS"] < -z))} for f, v in nl.items()}
    pB = trig_planted(I, "B", L)
    pA = trig_planted(I, "A", L, n_inner=0)
    out = {"origins": {"IS": len(I["is_o"]), "HO": len(I["ho_o"])}, "null": {f: {sg: _qs(v[sg]) for sg in v} for f, v in nl.items()}, "lines": L,
           "size_registered": size, "size_bare_1.645": size_bare, "planted_B_nq_variance_drives": pB, "planted_A_vix_state_drives": pA}
    out["power_IS"] = pA["registered_pass"]
    out["later_read_needed"] = True                                       # HO has 5 origins: no power by construction
    out["checks"] = {"registered_size_<=0.06": bool(max(max(s.values()) for s in size.values()) <= C.SIZE_TOL),
                     "registered_pass_<=0.06_in_B_worlds": bool(pB["registered_pass"] <= C.SIZE_TOL)}
    C.save("premise_e.json", out)
    C.log("e", {"lines": L, "size": size, "bare": size_bare, "B": pB, "A": pA})
    return out


def premise_f() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    reg = C.origin_registry()
    parts = {k: C.load(f"premise_{k}.json") for k in "abcde"}
    base = C.ROOT / "src" / "ai_trader" / "research" / "vixtie"
    files = {f"src/ai_trader/research/vixtie/{f}.py": _sha(base / f"{f}.py", lf=True) for f in ("common", "data", "stats", "run", "later") if (base / f"{f}.py").exists()}
    data = {p: _sha(C.ROOT / p) for p in ("data/research/cotx/raw/BTC_F.parquet", "data/research/cotx/raw/NQ_F.parquet", "data/research/cotx/raw/ES_F.parquet",
                                           "data/raw/ext/IDX_VIX_1d.parquet", "data/raw/ext/IDX_VIX3M_1d.parquet", "data/raw/ext/IDX_VIX9D_1d.parquet",
                                           "data/raw/ext/IDX_VVIX_1d.parquet", "data/raw/ext/NQ_F_1h.parquet",
                                           *(f"data/research/casclong/bn1h/{s}.parquet" for s in (C.ETH, *C.ALTS, C.BTC)))}
    checks = {}
    for k in "abcde":
        checks |= {f"{k}:{n}": bool(v) for n, v in parts[k]["checks"].items()}
    checks["family_DESKAUD_maps_FORECAST"] = fam == "FORECAST"
    checks["ids_new_on_origin"] = not any(i in reg for i in (*C.IDS, "MEC-VIXTIE-ALT-L", "OSA-VIXTIE-TRIG-L", "MEC-VIXTIE-BTC1H-L"))
    out = {"checks": checks, "all_pass": all(checks.values()), "family": C.FAMILY, "ledger_family": fam,
           "n_trials": {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)},
           "pins": {"code": files, "data": data}, "lines_alt": parts["c"]["lines"], "lines_756": parts["c"]["lines_756"], "lines_ES": parts["c"]["lines_ES"],
           "lines_prior_day": parts["c"]["lines_prior_day"], "lines_alt_z": parts["c"]["z_arm"]["lines"], "lines_1h": parts["d"]["lines"],
           "lines_1h_z": parts["d"]["z_arm"]["lines"], "lines_trig": parts["e"]["lines"],
           "later_read_needed": {"MEC-VIXTIE-ALT": parts["c"]["later_read_needed"], "MEC-VIXTIE-BTC1H": parts["d"]["later_read_needed"],
                                 "OSA-VIXTIE-TRIG": parts["e"]["later_read_needed"]},
           "later_read_registered": {"MEC-VIXTIE-ALT-L": parts["c"]["later_read_needed"], "MEC-VIXTIE-BTC1H-L": parts["d"]["later_read_needed"],
                                     "OSA-VIXTIE-TRIG-L": False}}
    C.save("premise.json", out)
    C.log("f", out["all_pass"], [k for k, v in checks.items() if not v], out["later_read_needed"], out["n_trials"])
    return out


def main(argv: list[str]) -> None:
    steps = argv or ["all"]
    if steps == ["all"]:
        steps = list("abcdef")
    for s in steps:
        {"a": premise_a, "b": premise_b, "c": premise_c, "d": premise_d, "e": premise_e, "f": premise_f}[s]()


if __name__ == "__main__":
    main(sys.argv[1:])
