"""D-BTCNQ2-P: BTCNQ2 premise (no tail-body beta contrast and no tag recall on real BTC / NQ pairs is computed here).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.btcnq2.premise [a b c d e | all]

a  data and conditioners: BTC_F / NQ_F / ES_F date alignment; the roll evidence behind the daily roll QA (NQ_F - NDX and BTC_F -
   BTC-USD return gaps on expiry rows and the next rows against other rows); QA counts; NQ |z| day counts per period after QA
   against the raw series and the ideation's pilot (57 / 35 / 16 / 43, HO 11 tail; 538 / 343 / 259 / 354, HO 86 body); the ten
   largest |z_N| days; 1h: NQ |z| > 2 / > 3 hour counts by session on BTCEQ's QA'd panel (pilot, raw bars: 320 / 129, HO 57 /
   45) and joint-move counts; NQ variance forecast and tag B availability and realised flag rates (no recall).
b  RB-1: BTCEQ's IS b_cash 0.538 (btceq.data.panel + stats, frozen), CORR-L's 2024 correlation 0.330 (btceq.data.daily_z,
   frozen) and CRYEQ's E3 D 0.40625 / q95 0.09375 (cryeq.run._cells, frozen), each against the stored number.
c  PS-1(d) and IP-1 for MEC-BTCNQ-TAILBETA: four null families (stats docstring) x planted common beta 0 / 0.15 / 0.30 / 0.45;
   pooled IS, each period, HO and the one-year window 2025-07 .. 2026-06 (the later read's lines); sizes of the ideation's
   shift-only lines, of a normal-theory t > 1.645 and of the registered most-conservative lines; the Forbes-Rigobon companion
   (tail - body correlation vs slope difference under constant beta); power at planted differences 0.10 / 0.20 / 0.30. ES arm
   lines (shift and flip, fewer worlds).
d  PS-1(d) and IP-1 for OSA-NQVAR-TAG: recall(B) - recall(A) under the ideation's design null (BTC z shifted by whole days
   against the real NQ z's): is it centred at 0? Size of the paired day-cluster sign-flip test on worlds with two exchangeable
   random tags at A's rate; its power on constant-beta worlds (y = b0 x + shifted BTC noise, b0 0.3 / 0.5), IS and HO.
e  pins (code and data hashes), family label, ids new on origin, all_pass.
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from . import common as C
from . import data as D
from . import stats as S

PILOT = {"tail": {"P1": 57, "P2": 35, "P3": 16, "P4": 43, "HO": 11}, "body": {"P1": 538, "P2": 343, "P3": 259, "P4": 354, "HO": 86},
         "days": {"P1": 756, "P2": 503, "P3": 375, "P4": 503, "HO": 122}, "h1_tail_IS": {"cash": 320, "glob": 129}, "h1_tail_HO": {"cash": 57, "glob": 45}}
FAMS = ("shift", "hetero", "flip", "raw")


def _sha(p, lf: bool = False) -> str:
    b = open(p, "rb").read()
    return hashlib.sha256(b.replace(b"\r\n", b"\n") if lf else b).hexdigest()[:16]


def masks(Dd: dict) -> dict:
    m = {"IS": D.seg_mask(Dd, *C.IS), "HO": D.seg_mask(Dd, *C.HO), "L": D.seg_mask(Dd, *C.YWIN)}
    for p, (a, b) in C.PERIODS.items():
        m[p] = D.seg_mask(Dd, a, b)
    return m


def _counts(Dd: dict) -> dict:
    out = {}
    for name, m in masks(Dd).items():
        x = Dd["zb"][m]
        out[name] = {"days": int(m.sum()), "tail": int((np.abs(x) > C.TAIL).sum()), "body": int((np.abs(x) <= C.BODY).sum()),
                     "tail_up": int((x > C.TAIL).sum()), "tail_dn": int((x < -C.TAIL).sum()), "gt3": int((np.abs(x) > 3).sum())}
    return out


def premise_a() -> dict:
    import polars as pl

    out: dict = {"checks": {}}
    cb, cn, ce = D.closes(C.BTCF), D.closes(C.NQF), D.closes(C.ESF)
    since = lambda s: {d for d in s if d >= "2018-01-01"}  # noqa: E731
    out["align"] = {"btc_not_nq": len(since(cb) - since(cn)), "nq_not_btc": len(since(cn) - since(cb)), "es_not_nq": len(since(ce) ^ since(cn)),
                    "btc_first": min(cb), "btc_last": max(cb), "nq_last": max(cn)}
    out["checks"]["btc_nq_same_trade_dates_since_2018"] = out["align"]["btc_not_nq"] == 0 and out["align"]["nq_not_btc"] == 0
    # roll evidence: NQ_F - NDX (cash index) and BTC_F - BTC-USD (UTC close) on expiry rows / next rows / other rows
    ndx = pl.read_parquet(C.ROOT / "data" / "raw" / "ext" / "IDX_NDX_1d.parquet").select(pl.col("ts").dt.strftime("%Y-%m-%d").alias("d"), "close")
    nd = dict(zip(ndx["d"].to_list(), ndx["close"].to_list(), strict=True))
    sp = D.closes("BTC-USD")
    roll = {}
    for fut, ref, cf in ((C.NQF, nd, cn), (C.BTCF, sp, cb)):
        ds = sorted(d for d in set(cf) & set(ref) if "2018-01-01" <= d < C.HO[1])
        g = np.diff(np.log([cf[d] for d in ds])) - np.diff(np.log([ref[d] for d in ds]))
        ex = D.expiry_rows(fut, ds)
        e = np.array([i + 1 in ex for i in range(len(g))])
        nx = np.r_[False, e[:-1]]
        oth = ~(e | nx)
        roll[fut] = {k: {"n": int(m.sum()), "mean": float(g[m].mean()), "se": float(g[m].std(ddof=1) / np.sqrt(m.sum())), "sd": float(g[m].std(ddof=1)),
                         "median_abs": float(np.median(np.abs(g[m])))} for k, m in (("expiry_row", e), ("next_row", nx), ("other", oth))}
        roll[fut]["median_abs_ratio_roll_vs_other"] = float(np.median(np.abs(g[e | nx])) / np.median(np.abs(g[oth])))
    out["roll_evidence"] = roll
    # NQ: the expiry-row settlement (opening quotation) and the switch make the gap two-signed: dispersion, not the mean
    out["checks"]["roll_rows_disrupted_NQ"] = roll[C.NQF]["median_abs_ratio_roll_vs_other"] > 3
    out["checks"]["roll_gap_visible_next_row_BTC"] = roll[C.BTCF]["next_row"]["mean"] > 1.645 * roll[C.BTCF]["next_row"]["se"]
    Dq, Dr = D.daily(C.BTCF, C.NQF, qa=True), D.daily(C.BTCF, C.NQF, qa=False)
    out["qa"] = Dq["qa"]
    out["counts_qa"] = _counts(Dq)
    out["counts_raw"] = _counts(Dr)
    out["pilot"] = PILOT
    x = Dq["zb"]
    fin = np.isfinite(x) & np.isfinite(Dq["za"]) & (Dq["ds"] < C.HO[1])
    top = np.argsort(-np.where(fin, np.abs(x), -1))[:10]
    out["top10_abs_zN"] = [{"ds": str(Dq["ds"][i]), "zN": float(x[i]), "rN": float(Dq["rb"][i])} for i in top]
    out["share_pairs_dropped_by_roll_qa"] = float(1 - fin.sum() / max(1, (np.isfinite(Dr["zb"]) & np.isfinite(Dr["za"])).sum()))
    out["checks"]["roll_qa_drops_<25pct"] = out["share_pairs_dropped_by_roll_qa"] < 0.25
    ci = out["counts_qa"]
    out["checks"]["IS_tail_days_>=60"] = ci["IS"]["tail"] >= C.MIN_TAIL["IS"]
    out["checks"]["each_period_tail_days_>=8"] = all(ci[p]["tail"] >= C.MIN_TAIL["P"] for p in C.PERIODS)
    out["counts_qa_ES"] = _counts(D.daily(C.BTCF, C.ESF, qa=True))
    # 1h (BTCEQ's QA'd panel) and the tag
    from ai_trader.research.btceq import data as BD

    fs, cs = BD.fut_series(C.NQF), BD.crypto_series("BTCUSDT")
    P = D.panel1h(fs, cs)
    h1 = {}
    for sg in C.SEGS1H:
        m = P["seg"] == sg
        h1[sg] = {"hours": int(m.sum()), "days": len(set(P["td"][m].tolist()))}
        for s in ("cash", "glob", "open", "post"):
            ms = m & (P["session"] == s)
            h1[sg][s] = {"hours": int(ms.sum()), "nq_gt2": int((np.abs(P["x"][ms]) > 2).sum()), "nq_gt3": int((np.abs(P["x"][ms]) > 3).sum()),
                         "joint": int(S.joint(P["x"][ms], P["y"][ms]).sum())}
        h1[sg]["joint_all"] = int(S.joint(P["x"][m], P["y"][m]).sum())
        h1[sg]["joint_z3"] = int(S.joint(P["x"][m], P["y"][m], 3.0).sum())
    F = D.nq_forecast(fs)
    TB = D.tag_b(P, F)
    for sg in C.SEGS1H:
        m = (P["seg"] == sg) & TB["avail"]
        h1[sg]["tag_avail_hours"] = int(m.sum())
        h1[sg]["tag_avail_first"] = min(P["td"][m].tolist()) if m.any() else None
        h1[sg]["rate_A"] = float((P["session"][m] == "cash").mean()) if m.any() else None
        h1[sg]["rate_B"] = float(TB["flag"][m].mean()) if m.any() else None
        h1[sg]["overlap_AB_share_of_B"] = float(((P["session"][m] == "cash") & TB["flag"][m]).sum() / max(1, TB["flag"][m].sum()))
        h1[sg]["joint_on_avail"] = int(S.joint(P["x"][m], P["y"][m]).sum())
        h1[sg]["B_flags_by_session"] = {s: int((TB["flag"][m] & (P["session"][m] == s)).sum()) for s in ("cash", "glob", "open", "post")}
    out["h1"] = h1
    out["forecast_rows"] = {"n": len(F["t"]), "with_forecast": int(np.isfinite(F["fc"]).sum())}
    out["checks"]["tag_B_rate_within_20pct_of_A_IS"] = bool(abs(h1["IS"]["rate_B"] / h1["IS"]["rate_A"] - 1) < 0.2)
    out["checks"]["joint_moves_IS_>=20"] = h1["IS"]["joint_on_avail"] >= 20
    C.save("premise_a.json", out)
    C.log("a", out["checks"], out["counts_qa"], {sg: (h1[sg]["joint_on_avail"], h1[sg]["rate_A"], h1[sg]["rate_B"]) for sg in h1})
    return out


def premise_b() -> dict:
    import json

    from ai_trader.research.btceq import data as BD
    from ai_trader.research.btceq import stats as BS
    from ai_trader.research.cryeq import data as QD
    from ai_trader.research.cryeq import run as QR

    bt = json.loads((C.ROOT / "data" / "research" / "btceq" / "res.json").read_text(encoding="utf-8"))["segments"]["IS"]["b1"]
    bc = json.loads((C.ROOT / "data" / "research" / "btceq" / "premise_d.json").read_text(encoding="utf-8"))["years"]["2024"]["r"]
    P = BD.panel("NQ_F", "BTCUSDT")
    Q = BD.sub(P, P["seg"] == "IS")
    di, days = BS.day_index(Q["td"])
    M1 = BS.moments(di, len(days), Q["x"], Q["y"], Q["session"] == "cash")
    b1 = float(BS.beta_of(M1.sum(0)))
    Z = BD.daily_z("BTC_F", "ES_F")
    m = Z["ds"].str.slice(0, 4).cast(int).to_numpy() == 2024
    r24 = float(np.corrcoef(Z["za"].to_numpy()[m], Z["zb"].to_numpy()[m])[0, 1])
    cells = QR._cells(QD.pairs("QQQ", 1.5), eras=("E3",))
    e3 = cells["E3"]
    reg = json.loads((C.ROOT / "data" / "research" / "cryeq" / "premise.json").read_text(encoding="utf-8"))["thresholds_q95"]["E3"]
    out = {"btceq_IS_b_cash": {"reproduced": b1, "stored": bt, "days": len(days)}, "corr_l_2024": {"reproduced": r24, "stored": bc, "n": int(m.sum())},
           "cryeq_E3": {"D": e3["D"], "null_q95": e3["null_q95"], "registered_q95": reg}}
    out["checks"] = {"btceq_IS_b_cash_0.538_reproduced": bool(abs(b1 - bt) < 1e-9 and round(b1, 3) == 0.538),
                     "corr_l_2024_0.330_reproduced": bool(abs(r24 - bc) < 1e-9 and round(r24, 3) == 0.330),
                     "cryeq_E3_D_0.40625_reproduced": bool(abs(e3["D"] - 0.40625) < 1e-12), "cryeq_E3_q95_equals_registered": bool(e3["null_q95"] == reg)}
    C.save("premise_b.json", out)
    C.log("b", out)
    return out


def _qs(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    return {"q05": float(np.percentile(v, 5)), "q50": float(np.percentile(v, 50)), "q95": float(np.percentile(v, 95)), "mean": float(v.mean()), "sd": float(v.std(ddof=1)), "n": len(v)}


def tb_worlds(Dd: dict, fams=FAMS, b0s=C.B0_GRID, n_worlds: int = C.N_WORLDS, seed: int = C.SEED, power: bool = True) -> dict:
    fin = np.isfinite(Dd["za"])
    ks = S.shift_ks(Dd["od"][fin], n_worlds)
    M = masks(Dd)
    res = {}
    for fi, fam in enumerate(fams):
        for b0 in b0s:
            Y = S.world_y(Dd, fam, b0, ks, seed + 10 * fi)
            res[f"{fam}|b0={b0:g}"] = S.eval_worlds(Dd, Y, M)
            if fam in ("flip", "raw") and abs(b0 - C.POWER_B0) < 1e-9:
                ct, cb_ = [], []
                for name in ("IS",):
                    x = Dd["zb"][M[name]]
                    Ym = Y[:, M[name]]
                    okc = np.isfinite(Ym).all(0)
                    ct, cb_ = S.corr_tb(x[okc], Ym[:, okc])
                res[f"{fam}|b0={b0:g}"]["FR_IS"] = {"corr_diff": ct - cb_, "corr_tail": ct, "corr_body": cb_}
    pw = {}
    if power:
        for fam in ("shift", "flip"):
            for dl in C.DELTAS:
                Y = S.world_y(Dd, fam, C.POWER_B0, ks, seed + 500, delta=dl)
                pw[f"{fam}|d={dl:g}"] = S.eval_worlds(Dd, Y, M)
    return {"worlds": res, "power": pw, "n_worlds": len(ks), "ks_range": [min(ks), max(ks)]}


def lines_from(res: dict, keys=None) -> dict:
    keys = keys or [k for k in res]
    L = {}
    for seg in ("IS", "HO", "L"):
        L[seg] = {"pass": max(float(np.percentile(res[k][seg]["t"][np.isfinite(res[k][seg]["t"])], 95)) for k in keys),
                  "contra": min(float(np.percentile(res[k][seg]["t"][np.isfinite(res[k][seg]["t"])], 5)) for k in keys)}
    L["period_q05"] = {p: max(float(np.percentile(res[k][p]["t"][np.isfinite(res[k][p]["t"])], 5)) for k in keys) for p in C.PERIODS}
    return L


def rule_rates(W: dict, L: dict) -> dict:
    t = W["IS"]["t"]
    per = np.all([W[p]["t"] >= L["period_q05"][p] for p in C.PERIODS], axis=0)
    return {"IS_pass": float(np.mean((t > L["IS"]["pass"]) & per)), "IS_contra": float(np.mean(t < L["IS"]["contra"])),
            "HO_pass": float(np.mean(W["HO"]["t"] > L["HO"]["pass"])), "HO_contra": float(np.mean(W["HO"]["t"] < L["HO"]["contra"])),
            "L_pass": float(np.mean(W["L"]["t"] > L["L"]["pass"])), "L_contra": float(np.mean(W["L"]["t"] < L["L"]["contra"]))}


def premise_c() -> dict:
    Dd = D.daily(C.BTCF, C.NQF, qa=True)
    R = tb_worlds(Dd)
    res = R["worlds"]
    nulls = {k: v for k, v in res.items()}
    summ = {k: {seg: {"t": _qs(v[seg]["t"]), "diff": _qs(v[seg]["diff"])} for seg in ("IS", "HO", "L", *C.PERIODS)} for k, v in nulls.items()}
    L_reg = lines_from(nulls)
    L_shift = lines_from(nulls, [k for k in nulls if k.startswith("shift|")])
    size_reg = {k: rule_rates(v, L_reg) for k, v in nulls.items()}
    size_shift_only = {k: rule_rates(v, L_shift) for k, v in nulls.items()}
    size_normal = {k: {"IS_pass": float(np.mean(v["IS"]["t"] > 1.6448536269514722)), "IS_contra": float(np.mean(v["IS"]["t"] < -1.6448536269514722)),
                       "HO_pass": float(np.mean(v["HO"]["t"] > 1.6448536269514722))} for k, v in nulls.items()}
    fr = {k: {"corr_diff": _qs(v["FR_IS"]["corr_diff"]), "corr_tail_mean": float(np.nanmean(v["FR_IS"]["corr_tail"])), "corr_body_mean": float(np.nanmean(v["FR_IS"]["corr_body"])),
              "beta_diff": _qs(v["IS"]["diff"])} for k, v in nulls.items() if "FR_IS" in v}
    power = {k: rule_rates(v, L_reg) for k, v in R["power"].items()}
    max_size = max(max(s["IS_pass"], s["IS_contra"], s["HO_pass"], s["HO_contra"], s["L_pass"], s["L_contra"]) for s in size_reg.values())
    max_shift_only = max(max(s["IS_pass"], s["IS_contra"], s["HO_pass"], s["HO_contra"]) for s in size_shift_only.values())
    max_normal = max(max(s["IS_pass"], s["IS_contra"], s["HO_pass"]) for s in size_normal.values())
    # ES arm lines (shift and flip, fewer worlds, no power)
    De = D.daily(C.BTCF, C.ESF, qa=True)
    Re = tb_worlds(De, fams=("shift", "flip"), n_worlds=150, seed=C.SEED + 77, power=False)
    Le = lines_from(Re["worlds"])
    out = {"n_worlds": R["n_worlds"], "ks_range_weeks": R["ks_range"], "summary": summ, "lines": L_reg, "lines_shift_only": L_shift,
           "size_registered": size_reg, "size_shift_only_lines": size_shift_only, "size_normal_1.645": size_normal,
           "max_size_registered": max_size, "max_size_shift_only": max_shift_only, "max_size_normal": max_normal,
           "forbes_rigobon": fr, "power": power, "lines_ES": Le, "n_tail": {k: int(v) for k, v in
                                                                             ((s, nulls["shift|b0=0"][s]["n_tail"]) for s in ("IS", "HO", "L", *C.PERIODS))}}
    out["power_IS_d0.20"] = min(power[f"{f}|d=0.2"]["IS_pass"] for f in ("shift", "flip"))
    out["power_HO_d0.20"] = min(power[f"{f}|d=0.2"]["HO_pass"] for f in ("shift", "flip"))
    out["power_L_d0.20"] = min(power[f"{f}|d=0.2"]["L_pass"] for f in ("shift", "flip"))
    out["later_read_needed"] = bool(out["power_HO_d0.20"] < 0.5)
    out["checks"] = {"registered_size_<=0.06_all_families_b0_segments": bool(max_size <= C.SIZE_TOL)}
    C.save("premise_c.json", out)
    C.log("c", {"lines": L_reg, "max_size": max_size, "shift_only": max_shift_only, "normal": max_normal,
                "power": {k: (round(v["IS_pass"], 3), round(v["HO_pass"], 3), round(v["L_pass"], 3)) for k, v in power.items()}})
    return out


def premise_d() -> dict:
    from ai_trader.research.btceq import data as BD
    from ai_trader.research.btceq import stats as BS

    fs, cs = BD.fut_series(C.NQF), BD.crypto_series("BTCUSDT")
    P = D.panel1h(fs, cs)
    F = D.nq_forecast(fs)
    TB = D.tag_b(P, F)
    zall = BD.crypto_z_all(cs)
    A = P["session"] == "cash"
    out: dict = {"segments": {}}
    rng = np.random.default_rng(C.SEED + 900)
    for si, sg in enumerate(C.SEGS1H):
        m = (P["seg"] == sg) & TB["avail"]
        t, x, td = P["t"][m], P["x"][m], P["td"][m]
        a, b = A[m], TB["flag"][m]
        lo = int(t.min()) - 40 * C.DAY
        Lspan = int(np.ceil((int(t.max()) + C.DAY - lo) / C.DAY)) * C.DAY
        mz = (zall["t"] >= lo) & (zall["t"] < lo + Lspan)
        zt, zv = zall["t"][mz], zall["z"][mz]
        span_d = Lspan // C.DAY
        shifts = [int(s) for s in np.unique(np.linspace(14, span_d - 14, 200).round().astype(int))]
        dnull, pw = [], {"b0=0.3": [], "b0=0.5": []}
        for s in shifts:
            e = BS.shift_lookup(t, zt, zv, s, lo, Lspan)
            ok = np.isfinite(e)
            J = S.joint(x, np.where(ok, e, 0.0)) & ok
            if J.sum():
                dnull.append(float(b[J].mean() - a[J].mean()))
            for b0 in (0.3, 0.5):
                y = b0 * x + np.where(ok, e, 0.0)
                Jp = S.joint(x, y) & ok
                c = S.recall_test(Jp, a, b, td, 2000, C.SEED + 901 + s)
                pw[f"b0={b0:g}"].append(S.tag_verdict(c) == "supports")
        # size of the paired test: two exchangeable random tags at A's rate within each day, joint moves from shifted worlds
        sz = []
        days = sorted(set(td.tolist()))
        pos = {d: i for i, d in enumerate(days)}
        dix = np.array([pos[d] for d in td])
        for j, s in enumerate(shifts[:150]):
            e = BS.shift_lookup(t, zt, zv, s, lo, Lspan)
            ok = np.isfinite(e)
            y = 0.5 * x + np.where(ok, e, 0.0)
            J = S.joint(x, y) & ok
            u1, u2 = rng.random(len(t)), rng.random(len(t))
            ra = a.mean()
            T1, T2 = u1 < ra, u2 < ra
            c = S.recall_test(J, T1, T2, td, 2000, C.SEED + 950 + j)
            v = S.tag_verdict(c)
            sz.append((v == "supports", v == "contradicts"))
        sz = np.array(sz)
        dn = np.array(dnull)
        out["segments"][sg] = {"hours": int(m.sum()), "days": len(days), "worlds": len(shifts), "shift_null_recall_diff": _qs(dn),
                               "shift_null_centre_nonzero": bool(abs(np.median(dn)) > 0.02 or np.percentile(dn, 5) > 0 or np.percentile(dn, 95) < 0),
                               "paired_size_pass": float(sz[:, 0].mean()), "paired_size_contra": float(sz[:, 1].mean()),
                               "power_paired": {k: float(np.mean(v)) for k, v in pw.items()}}
        _ = dix, si
    out["power_IS"] = out["segments"]["IS"]["power_paired"]["b0=0.5"]
    out["power_HO"] = out["segments"]["HO"]["power_paired"]["b0=0.5"]
    out["later_read_needed"] = bool(out["power_HO"] < 0.5)
    out["checks"] = {"paired_test_size_<=0.06_IS_HO": bool(all(max(v["paired_size_pass"], v["paired_size_contra"]) <= C.SIZE_TOL for v in out["segments"].values()))}
    C.save("premise_d.json", out)
    C.log("d", {sg: (v["shift_null_recall_diff"], v["paired_size_pass"], v["paired_size_contra"], v["power_paired"]) for sg, v in out["segments"].items()})
    return out


def premise_e() -> dict:
    from ai_trader.research.ledger import family_of, n_trials

    root = C.ledger_root()
    fam = family_of(C.FAMILY, root=root)
    reg = C.origin_registry()
    parts = {k: C.load(f"premise_{k}.json") for k in "abcd"}
    base = C.ROOT / "src" / "ai_trader" / "research" / "btcnq2"
    files = {f"src/ai_trader/research/btcnq2/{f}.py": _sha(base / f"{f}.py", lf=True) for f in ("common", "data", "stats", "run", "later") if (base / f"{f}.py").exists()}
    data = {p: _sha(C.ROOT / p) for p in ("data/research/cotx/raw/BTC_F.parquet", "data/research/cotx/raw/NQ_F.parquet", "data/research/cotx/raw/ES_F.parquet",
                                           "data/raw/ext/IDX_VIX_1d.parquet", "data/raw/ext/IDX_NDX_1d.parquet", "data/raw/ext/NQ_F_1h.parquet",
                                           "data/research/casclong/bn1h/BTCUSDT.parquet")}
    checks = {}
    for k in "abcd":
        checks |= {f"{k}:{n}": bool(v) for n, v in parts[k]["checks"].items()}
    checks["family_DESKAUD_maps_FORECAST"] = fam == "FORECAST"
    checks["ids_new_on_origin"] = not any(i in reg for i in C.IDS)
    c = parts["c"]
    out = {"checks": checks, "all_pass": all(checks.values()), "family": C.FAMILY, "ledger_family": fam,
           "n_trials": {fam: n_trials(fam, root=root), "PROGRAM": n_trials("PROGRAM", root=root)},
           "pins": {"code": files, "data": data}, "lines": c["lines"], "lines_ES": c["lines_ES"],
           "later_read_needed": {"MEC-BTCNQ-TAILBETA": c["later_read_needed"], "OSA-NQVAR-TAG": parts["d"]["later_read_needed"]}}
    C.save("premise.json", out)
    C.log("e", out["all_pass"], [k for k, v in checks.items() if not v])
    return out


def main(argv: list[str]) -> None:
    steps = argv or ["all"]
    if steps == ["all"]:
        steps = list("abcde")
    for s in steps:
        {"a": premise_a, "b": premise_b, "c": premise_c, "d": premise_d, "e": premise_e}[s]()


if __name__ == "__main__":
    main(sys.argv[1:])
