"""D-CRLEAD-P (CRLEAD premise; descriptive): RB-1 reproductions (EDGE20's closed counts, LEADS' Binance cascade census, FRAGIL's
B_f and p10 breadth series), the burst census (counts only), PS-1(d) real-design null families and IP-1 power for DIR-STOPBURST-BASK,
and the forward id's data path (lake Bybit funding coverage for 2027; B_s on FRAGIL's frozen code), committed alone before
registration and before any CRLEAD statistic (no mean of the signed basket move at a burst; no QLIKE with B_s).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.crlead.premise rb1 | census | nulls | forward | assemble

rb1      (i) EDGE20's closed trades by entry era 560 / 469 / 790 / 131 (edge20.book.stream / walk); (ii) LEADS' census_bn.json
         re-computed from the frozen leads.common functions (pairs, same-bet classes, states, cascade labels, R72 finiteness) and
         compared field by field (stop events, pairs, states, cascades, one-stops, closes, trades, blocks) for every cell and arm;
         (iii) FRAGIL's panel rebuilt by the frozen fragil.data.build('bn') and its bf (B_f) and bf10 (B_s, the p10 arm) columns
         compared with the stored data/research/fragil/panel.parquet (exact, NaN positions included); (iv) ledger families.
census   the 4h grid panel; K (IS q90 of the per-bar stop count); bursts per cell and side; dominance shares; episodes; vol-state
         coverage; the arms' counts (no dominance filter, the Bybit-only stream with its own K); the cost of a 72 h basket round
         trip in sigma_72 units (sigma is ex ante; no move is read).
nulls    per cell: the placebo-burst families (raw, centred; 1,000 worlds) -> the premise's fixed placebo lines; a bootstrap proxy
         (the centred whole-block bootstrap of placebo worlds' values on the real blocks: the real y is never read); rule sizes,
         out-of-design placebo worlds (shifts 14-26 weeks), naive rules' false rates, the vol-unmatched placebo centre; power at
         +0.10 / +0.20 / +0.30 sigma_72 above the no-signal centre (x DCHK22 0.5); IP-1.
forward  lake Bybit funding prints per universe-L coin from 2027-01-01 (counts); the 'lake' panel as of now (rows, coins); B_s's
         ADF / KPSS and VIF with the HAR terms on the bn panel (regressor only); power of the forward read from planted AAFT
         worlds on 1-year blocks of the bn panel (FRAGIL's IP-1 method) against reference 1-year-block lines.
assemble checks, the registered lines, IP-1 -> premise.json.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C


# ============================================================================ rb1
def part_rb1() -> dict:
    from ai_trader.research.clusx import frozen as FZ
    from ai_trader.research.leads import common as LC

    out: dict = {}
    st, S = C.bn_load()
    out["edge20_closed"] = {e: int(((S["closed_entry"] >= C.ERAS[e][0]) & (S["closed_entry"] < C.ERAS[e][1])).sum()) for e in C.RB1_E20}
    out["edge20_ok"] = out["edge20_closed"] == C.RB1_E20
    # ---- (ii) LEADS' census_bn
    symbols = list(st["symbols"])
    six = {s: i for i, s in enumerate(symbols)}
    sym_i = np.asarray([six[s] for s in S["symbol"]], np.int64)
    rows = FZ._rows("bn1h")
    P = LC.bn_pairs(S)
    T = {a: LC.class_table(symbols, rows, a) for a in (LC.PART,) + LC.ARM_PARTS}
    Z = {a: LC.bn_states(S, P, T[a], rows, sym_i) for a in T}
    z = Z[LC.PART]
    R, syms_r, first = LC.bn_returns(st)
    paths = {s: st["data"][s]["path"] for s in symbols}
    O = LC.bn_outcomes(S, z["so"], z["sc"], paths, R, syms_r, first)
    del R
    why = S["why"]
    cen = {}
    for cell in LC.BN_CELLS:
        mc = LC.bn_cell(z["sc"], cell)
        pm = LC.bn_cell(P["c"], cell)
        stop_ev = (why == "stop") & LC.bn_cell(LC.CX.ceil4(S["exit_i"]), cell)
        row = {"stop_events": int(stop_ev.sum()), "pairs_same_dir_age24": int(pm.sum())}
        for a in T:
            za = Z[a]
            el, same = LC.CX.same_el(T[a], za["PC"])
            u = mc & za["E"] & np.isfinite(O["R72"])
            row[a] = {"pairs_eligible": int((pm & el).sum()), "pairs_same": int((pm & same).sum()), "states": int(mc.sum()),
                      "states_universe": int(u.sum()), "cascade": int((u & (za["lab"] == LC.CASC)).sum()),
                      "one_stop": int((u & (za["lab"] == LC.ONE)).sum()), "none": int((u & (za["lab"] == LC.NONE)).sum()),
                      "cascade_closes": int(len(np.unique(z["sc"][u & (za["lab"] == LC.CASC)]))),
                      "one_stop_closes": int(len(np.unique(z["sc"][u & (za["lab"] == LC.ONE)]))),
                      "cascade_trades": int(len(np.unique(z["so"][u & (za["lab"] == LC.CASC)]))),
                      "blocks_cascade": int(len(np.unique(LC.era_block(z["sc"][u & (za["lab"] == LC.CASC)])))),
                      "blocks_universe": int(len(np.unique(LC.era_block(z["sc"][u])))),
                      "hR72_finite_cascade_one": [int((u & (za["lab"] == LC.CASC) & np.isfinite(O["hR72"])).sum()),
                                                  int((u & (za["lab"] == LC.ONE) & np.isfinite(O["hR72"])).sum())]}
        cen[cell] = row
    ref = json.loads((C.ROOT / "data" / "research" / "leads" / "census_bn.json").read_text(encoding="utf-8"))
    mism = []
    for cell in LC.BN_CELLS:
        for k, v in cen[cell].items():
            rv = ref["census"][cell].get(k)
            if rv != v:
                mism.append([cell, k, v, rv])
    out["leads_census"] = {c: {"stop_events": cen[c]["stop_events"], "cascade": cen[c]["lab"]["cascade"], "one_stop": cen[c]["lab"]["one_stop"],
                               "cascade_closes": cen[c]["lab"]["cascade_closes"]} for c in LC.BN_CELLS}
    out["leads_n_states"] = [int(z["n"]), ref["n_states"]]
    out["leads_mismatch"] = mism
    out["leads_ok"] = (not mism) and int(z["n"]) == ref["n_states"]
    del st, S, P, Z, O, T
    C.log("[rb1] EDGE20", out["edge20_closed"], "LEADS ok", out["leads_ok"], mism[:5])
    # ---- (iii) FRAGIL's B_f and B_s
    import polars as pl

    from ai_trader.research.fragil import data as FD

    built = FD.build("bn")
    F = FD.to_frame(built["panel"])
    ref_p = pl.read_parquet(C.ROOT / "data" / "research" / "fragil" / "panel.parquet")
    res = {}
    for col in ("bf", "bf10", "nfund", "t"):
        a, b = F[col].to_numpy().astype(float), ref_p[col].to_numpy().astype(float)
        same_nan = bool(len(a) == len(b) and np.array_equal(np.isnan(a), np.isnan(b)))
        eq = bool(same_nan and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)]))
        res[col] = {"n": int(len(a)), "n_ref": int(len(b)), "finite": int(np.isfinite(a).sum()), "equal": eq}
    fr = json.loads((C.ROOT / "data" / "research" / "fragil" / "premise.json").read_text(encoding="utf-8"))
    res["panel_sha_stored"] = fr.get("panel_sha")
    res["panel_sha_now"] = C.sha_file(C.ROOT / "data" / "research" / "fragil" / "panel.parquet")[:16]
    out["fragil"] = res
    out["fragil_ok"] = all(res[c]["equal"] for c in ("bf", "bf10", "nfund", "t")) and res["panel_sha_stored"] == res["panel_sha_now"]
    # ---- (iv) ledger families
    fam = {lab: C.ledger_family(lab) for lab in sorted(set(C.FAMILY.values()))}
    out["ledger_family"] = fam
    out["ledger_n_trials"] = {f: C.n_trials(f) for f in sorted(set(fam.values()))}
    out["ledger_n_trials"]["PROGRAM"] = C.n_trials("PROGRAM")
    out["family_ok"] = fam.get("DESKAUD") == "FORECAST" and fam.get("macro_models") not in (None, "", "UNKNOWN")
    C.save("premise_rb1.json", out)
    C.log("[rb1] FRAGIL", out["fragil_ok"], {k: v for k, v in res.items() if isinstance(v, dict)}, fam)
    return out


# ============================================================================ census
def build_panel() -> tuple[dict, dict]:
    st, S = C.bn_load()
    B = C.basket_series(st)
    g0 = C.ms(2020, 1, 1)
    P = C.grid_panel(S, B, g0, C.BN_END, C.BN_END)
    return P, {"S": S, "B": B}


def panel_sha(P: dict) -> str:
    import hashlib

    h = hashlib.sha256()
    for k in sorted(P):
        a = np.ascontiguousarray(np.asarray(P[k]))
        h.update(k.encode())
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def part_census() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    P, X = build_panel()
    g = P["g"]
    in_is = (P["era"] >= 0) & (P["era"] <= 2)
    K = C.threshold(P["nl"], P["ns"], in_is)
    n = P["nl"] + P["ns"]
    out = {"K": K, "grid": [C.iso(int(g[0])), C.iso(int(g[-1])), int(len(g))]}
    qs = {str(q): int(np.quantile(n[in_is & (n >= 1)], q, method="higher")) for q in (0.5, 0.75, 0.9, 0.95, 0.99)}
    out["stop_count_quantiles_IS_bars_with_stop"] = qs
    out["bars_with_stop"] = {c: int(((n >= 1) & (in_is if c == "IS" else P["era"] == ("E1", "E2", "E3", "HO").index(c))).sum()) for c in C.CELLS}
    out["bars_ge4"] = {c: int(((n >= 4) & (in_is if c == "IS" else P["era"] == ("E1", "E2", "E3", "HO").index(c))).sum()) for c in C.CELLS}
    cen = {}
    for c in C.CELLS:
        Bs = C.burst_set(P, K, C.DOM, "z72", c)
        Bn = C.burst_set(P, K, None, "z72", c)
        m = (n >= K) & (in_is if c == "IS" else P["era"] == ("E1", "E2", "E3", "HO").index(c))
        cen[c] = {"bursts": int(len(Bs["ib"])), "bursts_all_before_target_check": Bs["n_all"], "long_stopped": int((Bs["side"] > 0).sum()),
                  "short_stopped": int((Bs["side"] < 0).sum()), "episodes": int(len(np.unique(Bs["ep"]))),
                  "blocks": int(len(np.unique(Bs["blk"]))), "bars_n_ge_K": int(m.sum()),
                  "dominance_share_of_bars_n_ge_K": float(len(Bs["ib"]) / max(m.sum(), 1)),
                  "bursts_no_dominance": int(len(Bn["ib"])), "vstate_of_bursts": [int((P["vstate"][Bs["ib"]] == v).sum()) for v in (-1, 0, 1, 2)],
                  "finite_z24_z168_btch": [int(np.isfinite(P[k][Bs["ib"]]).sum()) for k in ("z24", "z168", "z72_btch")]}
    out["census"] = cen
    # cost of a 72 h basket round trip (taker + slip both legs on every constituent) in sigma_72 units at IS bursts
    cst = TS._costs()
    rt = 2 * (cst["taker"] + cst["slip"]) / 1e4
    Bs = C.burst_set(P, K, C.DOM, "z72", "IS")
    s72 = P["sig1"][Bs["ib"]] * np.sqrt(C.H_TARGET)
    out["cost"] = {"round_trip_log": rt, "costs_bp": {k: cst[k] for k in ("taker", "slip", "maker", "peg_slip") if k in cst},
                   "sigma72_at_bursts_q10_q50_q90": [float(np.quantile(s72, q)) for q in (0.1, 0.5, 0.9)],
                   "cost_in_sigma72_q10_q50_q90": [float(np.quantile(rt / s72, q)) for q in (0.1, 0.5, 0.9)]}
    out["vstate_coverage_IS"] = float(np.mean(P["vstate"][in_is] >= 0))
    out["target_coverage_IS_grid"] = float(np.mean(np.isfinite(P["z72"][in_is])))
    out["basket_constituents_IS_q05_q50"] = [int(np.quantile(X["B"]["nb"][(X["B"]["nb"] > 0)], q)) for q in (0.05, 0.5)]
    out["panel_sha"] = panel_sha(P)
    # ---- the Bybit-only arm: counts only
    try:
        by = C.by_panel()
        Sb = by["S"]
        Sb = {"exit_i": Sb["exit_i"], "side": np.asarray(Sb["side"], np.int64), "why": np.asarray(Sb["why"], dtype=object)}
        Pb = C.grid_panel(Sb, by["B"], by["g0"], by["g1"], by["end"])
        cut = C.ms(2026, 7, 1)
        isb = (Pb["g"] >= C.ms(2025, 2, 1)) & (Pb["g"] < cut)
        Kb = C.threshold(Pb["nl"], Pb["ns"], isb)
        mb, sb = C.bursts(Pb["nl"], Pb["ns"], Kb, C.DOM)
        okb = np.isfinite(Pb["z72"])
        out["bybit_arm"] = {"K": Kb, "bursts_IS": int((mb & isb & okb).sum()), "bursts_HO": int((mb & (Pb["g"] >= cut) & okb).sum()),
                            "long_stopped_IS": int((mb & isb & okb & (sb > 0)).sum()), "grid": [C.iso(int(Pb["g"][0])), C.iso(int(Pb["g"][-1]))],
                            "why_counts": {w: int((Sb["why"] == w).sum()) for w in sorted(set(Sb["why"].tolist()))}}
    except Exception as ex:  # noqa: BLE001
        out["bybit_arm"] = {"error": repr(ex)}
    C.save("premise_census.json", out)
    C.log("[census]", json.dumps(out, default=str)[:3000])
    return out


# ============================================================================ nulls
def _world_values(P: dict, Bs: dict, cand: list, rng, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """k placebo worlds' (values y_w = -side x z at the shifted closes, blocks of the real bursts)."""
    out = []
    z = P["z72"]
    for _ in range(k):
        j, keep = C.placebo_draw(Bs["ib"], Bs["ep"], cand, rng)
        out.append((-Bs["side"][keep] * z[j[keep]], Bs["blk"][keep]))
    return out


def part_nulls() -> dict:
    P, _ = build_panel()
    cz = C.load("premise_census.json")
    K = int(cz["K"])
    assert panel_sha(P) == cz["panel_sha"]
    rng = np.random.default_rng(C.SEED)
    out = {"K": K}
    store = {}
    for c in C.CELLS:
        Bs = C.burst_set(P, K, C.DOM, "z72", c)
        if len(Bs["ib"]) < 3:
            out[c] = {"n": int(len(Bs["ib"])), "skipped": True}
            continue
        nf = C.null_families(P, K, Bs, "z72", rng, boot=False)
        fam = nf["fam"]
        # bootstrap proxy: the centred block bootstrap of 20 placebo worlds' values on the real blocks (the real y is not read)
        wv = _world_values(P, Bs, nf["cand"], rng, 20)
        bq = np.asarray([np.percentile(C.block_boot(v, b, rng, C.N_WORLD), [5, 95]) for v, b in wv if len(v) > 2])
        proxy = C.block_boot(wv[0][0], wv[0][1], rng, C.N_WORLD)
        near = {k: fam[k] for k in ("placebo", "placebo_c")}
        # the ideation's rule before the fix: near placebo (raw, centred) + bootstrap; its out-of-design rates on far-shift worlds
        L0 = C.fam_lines({**near, "blockboot_proxy": proxy})
        Mf = fam["placebo_far"][np.isfinite(fam["placebo_far"])]
        orig = {"lines": {k: v for k, v in L0.items() if k != "by_family"}, "far_false_pass": float(np.mean(Mf > L0["hi"])),
                "far_false_contra": float(np.mean(Mf < L0["lo"])), "far_centre": float(np.mean(Mf))}
        # the registered (fixed) rule: near + far placebo (raw, centred) + bootstrap
        fam_all = {**fam, "blockboot_proxy": proxy}
        L = C.fam_lines(fam_all)
        Lp = C.fam_lines(fam)
        sizes = {f: [float(np.mean(v[np.isfinite(v)] > L["hi"])), float(np.mean(v[np.isfinite(v)] < L["lo"]))] for f, v in fam_all.items()}
        # held-out: vol-unmatched placebo (+-13 weeks, no vol-state match)
        cu = C.candidates_for(P, K, Bs, "z72", match_state=False)
        Mu, _ = C.placebo_means(Bs["ib"], Bs["ep"], Bs["side"].astype(float), P["z72"], cu, rng, C.N_OOD)
        Mu = Mu[np.isfinite(Mu)]
        # naive rules on near placebo (raw) worlds
        wv2 = _world_values(P, Bs, nf["cand"], rng, 300)
        tw = np.asarray([C.mean_cr1(v, b)["t"] for v, b in wv2])
        Mw = np.asarray([np.mean(v) for v, b in wv2])
        c0n, c0f = nf["placebo_centre"], float(np.nanmean(fam["placebo_far"]))
        fam_c = {"placebo_c": fam["placebo_c"], "placebo_far_c": fam["placebo_far_c"], "blockboot_proxy": proxy}
        pw_n = {str(d): C.power_above(fam_c, c0n, L, d) for d in C.EFFECTS}
        pw_f = {str(d): C.power_above(fam_c, c0f, L, d) for d in C.EFFECTS}
        pw = {k: min(pw_n[k], pw_f[k]) for k in pw_n}
        pw0 = {str(d): C.power_above(fam_c, 0.0, L, d) for d in C.EFFECTS}
        out[c] = {"n": int(len(Bs["ib"])), "episodes": nf["episodes"], "episodes_without_shift": nf["episodes_without_shift"],
                  "shifts_median": nf["shifts_median"], "placebo_centre": c0n, "placebo_far_centre": c0f,
                  "placebo_sd": float(np.nanstd(fam["placebo"])),
                  "rule_before_fix": orig,
                  "lines_placebo_fixed": {k: v for k, v in Lp.items() if k != "by_family"}, "lines_with_proxy": {k: v for k, v in L.items() if k != "by_family"},
                  "by_family": L["by_family"], "bootstrap_proxy_q05_q95_median_over_20": [float(np.median(bq[:, 0])), float(np.median(bq[:, 1]))] if len(bq) else None,
                  "sizes_hi_lo": sizes,
                  "held_out_vol_unmatched": {"n": int(len(Mu)), "false_pass": float(np.mean(Mu > L["hi"])), "false_contra": float(np.mean(Mu < L["lo"])),
                                             "centre": float(np.mean(Mu))},
                  "naive": {"bare_t_1645_false_pass": float(np.mean(tw > 1.645)), "bare_t_1645_false_contra": float(np.mean(tw < -1.645)),
                            "bootstrap_only_line_false_pass": float(np.mean(Mw > float(np.median(bq[:, 1])))) if len(bq) else None,
                            "zero_line_false_pass": float(np.mean(Mw > 0)),
                            "placebo_t_q05_q50_q95": [float(np.nanpercentile(tw, q)) for q in (5, 50, 95)]},
                  "power_above_centre_near": pw_n, "power_above_centre_far": pw_f, "power_above_centre": pw, "power_above_zero": pw0,
                  "power_above_centre_haircut": {k: v * C.HAIRCUT for k, v in pw.items()}}
        store[f"{c}_placebo"] = fam["placebo"]
        store[f"{c}_placebo_far"] = fam["placebo_far"]
        store[f"{c}_proxy"] = proxy
        C.log("[nulls]", c, json.dumps(out[c], default=str)[:1800])
    C.save_npz("premise_nulls.npz", **store)
    out["ip1"] = {"ho_power_at_effect": out.get("HO", {}).get("power_above_centre", {}).get(str(C.EFFECT)),
                  "later_read": bool((out.get("HO", {}).get("power_above_centre", {}).get(str(C.EFFECT)) or 0.0) < 0.5)}
    C.save("premise_nulls.json", out)
    return out


# ============================================================================ forward
def part_forward() -> dict:
    import warnings

    import polars as pl
    from statsmodels.tsa.stattools import adfuller, kpss

    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.fragil import common as FC
    from ai_trader.research.fragil import data as FD
    from ai_trader.research.fragil import models as FM

    out: dict = {}
    now = datetime.now(UTC)
    cov = {}
    for s in TS.UNIVERSE_L:
        f = FD.lake_funding(s, now)
        if f is None:
            cov[s] = {"prints": 0}
            continue
        m = f["ts"] >= C.FWD_WIN[0]
        cov[s] = {"prints_total": int(len(f["ts"])), "prints_2027": int(m.sum()), "first": C.iso(int(f["ts"][0])),
                  "last": C.iso(int(f["ts"][-1]))}
    out["funding_coverage"] = cov
    out["coins_with_2027_print"] = int(sum(1 for v in cov.values() if v.get("prints_2027", 0) > 0))
    # the later read's data path as of now (lake Bybit bars + funding), counts only
    try:
        bl = FD.build("lake", as_of=now, end_ms=int(now.timestamp() * 1000) // C.H1 * C.H1, fund_bn_arm=False)
        Fl = FD.to_frame(bl["panel"])
        ml = FD.rows_mask(Fl, xcols=("bf10",))
        t = Fl["t"].to_numpy()
        out["lake_path"] = {"rows_common": int(ml.sum()), "first_common": C.iso(int(t[ml][0])) if ml.any() else None,
                            "rows_2026H2": int((ml & (t >= C.ms(2026, 7, 1))).sum()), "bf10_finite_2027": int(np.isfinite(Fl["bf10"].to_numpy()[t >= C.FWD_WIN[0]]).sum()),
                            "coins": {k: v for k, v in bl["info"].items() if v.get("absent")}, "ok": bool(ml.sum() > 3000)}
    except Exception as ex:  # noqa: BLE001
        out["lake_path"] = {"ok": False, "error": repr(ex)}
    # regressor-only checks and power on FRAGIL's stored bn panel (read-only)
    F = pl.read_parquet(C.ROOT / "data" / "research" / "fragil" / "panel.parquet")
    mask = FD.rows_mask(F, xcols=("bf10",))
    tt, y, rv, Xh = FM.design(F, mask)
    x = F["bf10"].to_numpy().astype(float)[mask]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["bs_adf_p"] = float(adfuller(x[::3], autolag="AIC")[1])
        out["bs_kpss_p"] = float(kpss(x[::3], regression="c", nlags="auto")[1])
    A = np.column_stack([Xh[:, 1:], x])
    vif = []
    for j in range(A.shape[1]):
        o = np.delete(A, j, axis=1)
        o1 = np.column_stack([np.ones(len(o)), o])
        r = A[:, j] - o1 @ np.linalg.lstsq(o1, A[:, j], rcond=None)[0]
        r2 = 1 - r.var() / A[:, j].var()
        vif.append(float(1 / max(1 - r2, 1e-12)))
    out["vif_har_plus_bs"] = vif
    out["bs_desc"] = {"mean": float(np.mean(x)), "sd": float(np.std(x)), "share_zero": float(np.mean(x == 0)), "rows": int(len(x))}
    # reference 1-year-block lines (shift + equal-accuracy worlds) and planted power (FRAGIL's part_cd method)
    rng = np.random.default_rng(C.SEED + 7)
    Xs = FM.shift_worlds(x, FM.shifts(len(x)))
    Xa = FM.aaft_worlds(x, 100, rng)
    ws, wa = FM.walk(tt, y, Xh, Xs), FM.walk(tt, y, Xh, Xa)
    Ds, Da = FM.loss_diff(rv, ws), FM.loss_diff(rv, wa)
    oos = np.isfinite(ws["yb"])
    L1 = 3 * 365
    E = np.concatenate([FM.eq_pairs(Da), FM.eq_pairs(Ds)], axis=1)

    def block_t(Dm):
        V = Dm[oos]
        res = []
        for j in range(0, V.shape[0] - L1 + 1, L1):
            res.append(FM.nw_t_mat(V[j:j + L1])[1])
        return np.concatenate(res) if res else np.array([])

    bs_, be_ = block_t(Ds), block_t(E)
    ref = {"pass": max(FM.q(bs_, 0.95), FM.q(be_, 0.95)), "contra": min(FM.q(bs_, 0.05), FM.q(be_, 0.05)),
           "by_family": {"shift": [FM.q(bs_, 0.05), FM.q(bs_, 0.5), FM.q(bs_, 0.95), int(len(bs_))], "eqacc": [FM.q(be_, 0.05), FM.q(be_, 0.5), FM.q(be_, 0.95), int(len(be_))]}}
    out["reference_1yr_lines"] = ref
    out["rule_size_1yr"] = {"shift_pass": float(np.mean(bs_ > ref["pass"])), "eqacc_pass": float(np.mean(be_ > ref["pass"])),
                            "bare_1645_shift": float(np.mean(bs_ > 1.645)), "bare_1645_eqacc": float(np.mean(be_ > 1.645))}
    ful = np.linalg.lstsq(Xh, y, rcond=None)[0]
    u = y - Xh @ ful
    pw = {}
    for rho in FC.RHOS:
        Xp = FM.planted(FM.aaft_worlds(x, 60, rng), u, rho)
        wp = FM.walk(tt, y, Xh, Xp)
        bl_ = block_t(FM.loss_diff(rv, wp))
        pw[str(rho)] = {"power_1yr": float(np.mean(bl_ > ref["pass"])), "n_blocks": int(len(bl_)), "mean_t": float(np.nanmean(bl_))}
    out["power_1yr"] = pw
    out["power_1yr_haircut"] = {k: v["power_1yr"] * C.HAIRCUT for k, v in pw.items()}
    C.save("premise_forward.json", out)
    C.log("[forward]", json.dumps({k: v for k, v in out.items() if k != "funding_coverage"}, default=str)[:3000])
    return out


# ============================================================================ the burst later read's data path (counts only)
def part_laterpath() -> dict:
    from ai_trader.research.edge19.later import bybit_stream
    from ai_trader.research.leads import common as LC
    from ai_trader.research.tstop import core as TK

    from . import later as LT

    now = datetime.now(UTC)
    now_ms = int(now.timestamp() * 1000) // C.H4 * C.H4
    st = bybit_stream(now)
    trades = []
    for s in st["symbols"]:
        tr, op = TK.walk_symbol(s, st["data"][s], C.E20.K, LT.WALK_START, now_ms)
        trades += [dict(x) for x in tr]
        if op is not None:
            trades.append({**op, "exit_ms": None, "why": "open", "net_r": None})
    S = LC.trades_arrays(trades)
    B = C.basket_series(st, LT.BASKET_T0, now_ms + 10 * C.DAY)
    P = C.grid_panel(S, B, LT.BASKET_T0, now_ms, now_ms)
    w = (C.ms(2026, 11, 1), C.ms(2026, 12, 29))
    inw = (P["g"] >= w[0]) & (P["g"] < w[1])
    K = int(C.load("premise_census.json")["K"])
    m, s = C.bursts(P["nl"], P["ns"], K)
    out = {"symbols": len(st["symbols"]), "trades": int(len(S["side"])), "stops": int((S["why"] == "stop").sum()),
           "bursts_2026_11_12": int((m & inw).sum()), "vstate_ok_in_window": float(np.mean(P["vstate"][inw] >= 0)),
           "z72_finite_in_window": float(np.mean(np.isfinite(P["z72"][inw]))), "basket_nb_last": int(B["nb"][(now_ms - LT.BASKET_T0) // C.H1 - 2]),
           "btc_last_1h": C.iso(st["last_1h"].get(C.BTC, 0))}
    out["ok"] = bool(out["symbols"] >= 15 and out["vstate_ok_in_window"] > 0.9 and out["basket_nb_last"] >= 8)
    C.save("premise_laterpath.json", out)
    C.log("[laterpath]", out)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    rb, cz, nu, fw, lp = (C.load(f"premise_{k}.json") for k in ("rb1", "census", "nulls", "forward", "laterpath"))
    K = int(cz["K"])
    ho_pw = nu["ip1"]["ho_power_at_effect"]
    reg = {c: {"placebo_lines": nu[c]["lines_placebo_fixed"], "n": nu[c]["n"]} for c in C.CELLS if not nu[c].get("skipped")}
    checks = {
        "rb1_edge20": bool(rb["edge20_ok"]),
        "rb1_leads_census": bool(rb["leads_ok"]),
        "rb1_fragil_bf_bs": bool(rb["fragil_ok"]),
        "ledger_family": bool(rb["family_ok"]),
        "K_at_least_2": K >= 2,
        "bursts_IS_ge_30": cz["census"]["IS"]["bursts"] >= 30,
        "episodes_IS_ge_20": cz["census"]["IS"]["episodes"] >= 20,
        "vstate_at_IS_bursts": cz["census"]["IS"]["vstate_of_bursts"][0] <= 0.1 * cz["census"]["IS"]["bursts"],
        "placebo_shift_available": nu["IS"]["episodes_without_shift"] <= 0.1 * max(nu["IS"]["episodes"], 1),
        "rule_size_held_out": nu["IS"]["held_out_vol_unmatched"]["false_pass"] <= 0.06 and nu["IS"]["held_out_vol_unmatched"]["false_contra"] <= 0.06,
        "lake_path_forward": bool(fw["lake_path"].get("ok")),
        "later_burst_path": bool(lp.get("ok")),
        "forward_fund_coins": fw["coins_with_2027_print"] >= 8 or datetime.now(UTC) < datetime(2027, 1, 3, tzinfo=UTC),
    }
    from ai_trader.research.fragil import common as FC

    out = {"version": C.VERSION, "pins": C.pins(), "fragil_pins": FC.pins(), "K": K, "checks": checks, "all_pass": all(checks.values()), "registered": reg,
           "ip1": {"DIR-STOPBURST-BASK": {"ho_power_at_0.20": ho_pw, "later_read": bool((ho_pw or 0) < 0.5)},
                   "OSA-SHORTBR-TAIL-F": {"forward_by_construction": True, "power_1yr": fw["power_1yr"]}},
           "panel_sha": cz["panel_sha"]}
    C.save("premise.json", out)
    C.log("[assemble]", out["all_pass"], checks)
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["rb1", "census", "nulls", "forward", "assemble"]
    fn = {"rb1": part_rb1, "census": part_census, "nulls": part_nulls, "forward": part_forward, "laterpath": part_laterpath, "assemble": assemble}
    for p in parts:
        fn[p]()
