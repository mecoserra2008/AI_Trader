"""D-REDATA-P: the REDATA premise (charter v4 PS-1, PS-1(d), RB-1, IP-1), committed alone before registration.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.redata.premise <a|b|c|d|e|all>

a  D-SECT-VINTAGE: label vintage (config/sectors.yaml 'updated', its git history), the point-in-time label available at
   each origin, labelled units per era (the ideation's 30 / 44 / 69 / 70), first bn1h bars vs the label date, narrative vs
   protocol-structural sectors per era (counts only), bn1h symbols without a live label.
b  D-WICK-PATH: BTC 5m (and the ETH 1m arm) grids, gaps, duplicates, OHLC consistency, open = previous close, known_ts,
   alignment with the lake 1h closes / highs / lows, the house sigma path at each origin, unit counts per era and side.
   No outcome (safe flag) is computed on real data.
c  RB-1: H-AUD-SECT's Delta 0.0536 / 0.0284 rebuilt with the frozen deskaud2 code; H-MEC-WICK's crypto arm counts
   (last-only / both, parts A / B) rebuilt with the frozen repl2b.wick builder.
d  PS-1(d) and power: REP-SECT-BN on simulated panels with the real BTC returns, presence mask and labels (one-factor null;
   a sector factor with time-varying strength at Delta 0.054 and 0.03); MEC-WICK-XR's martingale null with the real vol path
   (sim-as-real false-pass rates; day-level injection power at excess 0.08); the ETH 1m arm's null; IP-1 holdout powers.
e  code checks: the offline tests, the code pins (sha256) of the frozen modules.
premise.json collects every check (all_pass gates run.py, RB-1).
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from ai_trader.research.redata import common as C


# ============================================================================ a: D-SECT-VINTAGE
def step_a() -> dict:
    import yaml

    from ai_trader.research.deskaud2 import common as DC
    from ai_trader.research.redata import sect as S

    y = yaml.safe_load((C.ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8"))
    hist = subprocess.run(["git", "log", "--format=%h %ad", "--date=short", "--", "config/sectors.yaml"], cwd=C.ROOT, capture_output=True,
                          text=True, check=True).stdout.split("\n")
    hist = [h for h in hist if h.strip()]
    first_commit_date = hist[-1].split()[1] if hist else None
    updated = str(y.get("updated"))
    vintage_ms = C.ms(*[int(x) for x in updated.split("-")])
    eff = DC.effective_sectors()
    lab = S.effective_labels()
    bn_all = S.bn_symbols()
    # unit counts under the ideation's definition (screened bars / raw rows; labelled = live label, also with 'other')
    from ai_trader.research.vovrep import common as VC

    cnt_screen = S.unit_counts(bn_all, lab, screen=True)
    cnt_raw = S.unit_counts(bn_all, lab, screen=False)
    # the ideation pilot's definition: any key of the effective map (BTCUSDT and 'other' included) on all 180 bn1h files, raw rows
    cnt_ideation_def = S.unit_counts(sorted(p.stem for p in VC.BN1H.glob("*.parquet")), dict(eff), screen=False)
    ideation = {"2021-22": (36, 30), "2023-24H1": (56, 44), "2024H2-26H1": (170, 69), "HO": (167, 70)}
    match = {}
    for name, cc in (("screened_live", cnt_screen), ("raw_live", cnt_raw), ("ideation_definition", cnt_ideation_def)):
        match[name] = all(cc[k]["all"] == v[0] and cc[k]["labelled"] == v[1] for k, v in ideation.items())
    # first bars of the labelled bn1h coins vs the label vintage
    firsts = {}
    for s in sorted(set(lab) & set(bn_all)):
        t, _, _ = S.bn_closes(s, True)
        firsts[s] = int(t.min()) if len(t) else None
    yrs = {}
    for s, t in firsts.items():
        yv = C.iso(t)[:4] if t else "none"
        yrs[yv] = yrs.get(yv, 0) + 1
    # origins per era with a point-in-time label (label vintage <= origin), counts of eligible coin-origins by kind
    P = S.load_panel(lab)
    eras = {}
    for e in C.SECT_ERAS:
        o = S.era_origins(e)
        bl = S.era_blocks(P, e, counts_only=True)
        from ai_trader.research.deskaud2 import sect as DS

        pc = DS.pair_counts(bl)
        by = pc["coin_origins_by_sector"]
        narr = sum(v for k, v in by.items() if k in C.NARRATIVE)
        tot = sum(by.values())
        # pairs among stable sectors only (counts): rebuild label pairs per origin
        w_st = c_st = 0
        for b in bl:
            labs = b.get("labs")
            if labs is None or len(labs) < 2:
                continue
            labs = np.asarray(labs)
            keep = ~np.isin(labs, sorted(C.NARRATIVE))
            ls = labs[keep]
            iu, ju = np.triu_indices(len(ls), 1)
            w = ls[iu] == ls[ju]
            w_st += int(w.sum())
            c_st += int((~w).sum())
        eras[e] = {"origins": int(len(o)), "first_origin": C.iso(o[0]) if len(o) else None, "last_origin": C.iso(o[-1]) if len(o) else None,
                   "origins_with_pit_label": int((o >= vintage_ms).sum()), "pair_counts": pc, "coin_origins_narrative": int(narr),
                   "coin_origins_total": int(tot), "narrative_share": narr / tot if tot else None,
                   "stable_arm_pairs_within": w_st, "stable_arm_pairs_cross": c_st}
    unl = sorted(s for s in bn_all if s not in lab and s != "BTCUSDT")
    unl_other = sorted(s for s in unl if eff.get(s) == "other")
    # D-SECT-3's 92 printed symbols are not stored as a list on disk: report the bn1h side of the gap
    out = {"label_source": y.get("source"), "label_updated": updated, "sectors_yaml_commits": hist, "first_commit_date": first_commit_date,
           "n_sectors_entries": len(y.get("sectors") or {}), "n_overrides": len(y.get("overrides") or {}),
           "effective_labelled": len(lab), "labelled_in_bn1h": len(set(lab) & set(bn_all)), "bn1h_symbols_ex_pegged": len(bn_all),
           "unit_counts": {"screened_live": cnt_screen, "raw_live": cnt_raw, "ideation_definition": cnt_ideation_def, "ideation": ideation,
                           "match": match},
           "first_bar_year_labelled": dict(sorted(yrs.items())), "first_bars": {s: C.iso(t) for s, t in firsts.items()},
           "eras": eras, "bn1h_unlabelled": len(unl), "bn1h_unlabelled_other": len(unl_other), "bn1h_unlabelled_list": unl,
           "narrative_sectors": sorted(C.NARRATIVE),
           "pit_label_rule": "the live map is a single snapshot (updated 2026-11-08; first commit 2026-11-15; no later change): the point-in-time label at a date before 2026-11-08 is none; every E1-E3 origin and the HO origins before 2026-11-08 use hindsight labels"}
    out["checks"] = {
        "a_single_vintage": len(hist) >= 1 and updated == "2026-11-08",
        "a_no_pit_label_in_is": all(eras[e]["origins_with_pit_label"] == 0 for e in C.SECT_IS),
        "a_unit_counts_reproduced": match["ideation_definition"],
        "a_btc_override": eff.get("BTCUSDT") == "btc",
        "a_gold_pegged_excluded": not any(s in C.EXCLUDED_SYMBOLS for s in P["symbols"]) and "gold" not in set(P["sectors"]),
        "a_enough_pairs": all(eras[e]["pair_counts"]["pairs_within"] >= 300 for e in C.SECT_ERAS),
    }
    C.save("premise_a.json", out)
    return out


# ============================================================================ b: D-WICK-PATH
def path_qa(b, g: dict, sig, step: int, hz_bars: int, extra: int, outs, eras: dict, k: float = C.WICK_K) -> dict:
    import polars as pl

    from ai_trader.research.redata import wick as W

    t = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    dup = int(len(t) - len(np.unique(t)))
    O, H, L, Cl = g["O"], g["H"], g["L"], g["Cl"]
    pres = np.isfinite(Cl)
    gaps = int((~pres).sum())
    bad_ohlc = int(np.sum(pres & ((L > np.minimum(O, Cl) + 1e-12) | (H < np.maximum(O, Cl) - 1e-12) | (L <= 0))))
    oc = pres[1:] & pres[:-1]
    open_eq_prev = float(np.mean(O[1:][oc] == Cl[:-1][oc])) if oc.any() else None
    zero_range = int(np.sum(pres & (H == L)))
    known_late = int(b.filter(pl.col("known_ts") > C.AS_OF).height) if "known_ts" in b.columns else None
    # alignment with the 1h closes: E(o) vs the close of the intrabar bar ending at o
    o = sig["o"].to_numpy().astype(np.int64)
    E = sig["E"].to_numpy().astype(float)
    i = (o - g["t0"]) // step - 1
    ok = (i >= 0) & (i < g["n"]) & ((o - g["t0"]) % step == 0)
    ci = Cl[i[ok]]
    fin = np.isfinite(ci)
    eq = float(np.mean(ci[fin] == E[ok][fin])) if fin.any() else None
    mad = float(np.max(np.abs(np.log(ci[fin] / E[ok][fin])))) if fin.any() else None
    s = sig["sigma"].to_numpy().astype(float)
    org = W.origins(g, sig, hz_bars, extra)
    u = W.crossings(np.log(H), np.log(L), np.log(Cl), org, np.log(org["E"]), k, hz_bars, outs=())
    per = {}
    for e in eras:
        mo = W.era_mask(org["o"], e, hz_bars * step, extra * step, eras)
        mu = W.era_mask(u["o"], e, hz_bars * step, extra * step, eras)
        ss = org["sigma"][mo]
        days = np.unique(W.unit_day(u["tc"][mu], g)) if mu.any() else np.array([])
        per[e] = {"origins": int(mo.sum()), "units": int(mu.sum()), "units_long": int((mu & (u["side"] == 1)).sum()),
                  "units_short": int((mu & (u["side"] == -1)).sum()), "crossing_days": int(len(days)),
                  "cross_rate": float(mu.sum() / (2 * mo.sum())) if mo.any() else None,
                  "sigma_median": float(np.median(ss)) if len(ss) else None, "sigma_p01": float(np.quantile(ss, 0.01)) if len(ss) else None,
                  "sigma_p99": float(np.quantile(ss, 0.99)) if len(ss) else None,
                  "stop_dist_median_pct": float(100 * (1 - np.exp(-k * np.median(ss)))) if len(ss) else None,
                  "j_median_bars": float(np.median(u["j"][mu])) if mu.any() else None,
                  "first_bar_crossings": int((u["j"][mu] == 0).sum()) if mu.any() else 0}
    return {"rows": int(b.height), "grid": int(g["n"]), "first": C.iso(g["t0"]), "last": C.iso(g["t0"] + (g["n"] - 1) * step), "duplicates": dup,
            "missing_bars": gaps, "bad_ohlc": bad_ohlc, "open_eq_prev_close": open_eq_prev, "zero_range_bars": zero_range,
            "known_after_as_of": known_late, "sigma_rows": int(sig.height), "sigma_finite": int(np.isfinite(s).sum()),
            "sigma_first_finite": C.iso(int(o[np.isfinite(s)][0])) if np.isfinite(s).any() else None,
            "align_1h_close_equal_share": eq, "align_1h_close_max_abs_log": mad, "align_n": int(fin.sum()), "eras": per,
            "origins_total": int(len(org["o"]))}


def hl_align(g: dict, bars_1h, step: int) -> dict:
    """1h high / low vs the max / min of the intrabar bars inside the hour."""
    k = 3_600_000 // step
    t = bars_1h["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    i = (t - g["t0"]) // step
    ok = (i >= 0) & (i + k <= g["n"])
    i = i[ok]
    hh = np.array([np.max(g["H"][a:a + k]) for a in i])
    ll = np.array([np.min(g["L"][a:a + k]) for a in i])
    H1, L1 = bars_1h["high"].to_numpy()[ok], bars_1h["low"].to_numpy()[ok]
    f = np.isfinite(hh) & np.isfinite(ll)
    return {"n": int(f.sum()), "high_equal_share": float(np.mean(hh[f] == H1[f])), "low_equal_share": float(np.mean(ll[f] == L1[f])),
            "high_max_abs_log": float(np.max(np.abs(np.log(hh[f] / H1[f])))), "low_max_abs_log": float(np.max(np.abs(np.log(ll[f] / L1[f]))))}


ETH_ERAS = {"E2": (C.ms(2023, 1, 1), C.ms(2025, 1, 1)), "E3": (C.ms(2025, 1, 1), C.ms(2026, 7, 1)), "HO": (C.ms(2026, 7, 1), C.ms(2026, 12, 31))}


def step_b() -> dict:
    from ai_trader.research.redata import wick as W

    b5 = W.lake_bars("BTCUSDT", "5m", "bybit")
    g5 = W.grid(b5, C.M5)
    s1 = W.sigma_1h("BTCUSDT", "bybit")
    b1h = W.lake_bars("BTCUSDT", "1h", "bybit")
    btc = path_qa(b5, g5, s1, C.M5, 12 * C.WICK_HZ, 7, (), C.WICK_ERAS)
    btc["hl_align_1h"] = hl_align(g5, b1h, C.M5)
    btc_k25 = {e: v["units"] for e, v in path_qa(b5, g5, s1, C.M5, 12 * C.WICK_HZ, 7, (), C.WICK_ERAS, k=C.WICK_K_ARM)["eras"].items()}
    del b5, g5
    e1 = W.lake_bars("ETHUSDT", "1m", "binance")
    ge = W.grid(e1, C.M1)
    se = W.sigma_1h("ETHUSDT", "binance")
    eb1h = W.lake_bars("ETHUSDT", "1h", "binance")
    eth = path_qa(e1, ge, se, C.M1, 60 * C.WICK_HZ, 31, (), ETH_ERAS)
    eth["hl_align_1h"] = hl_align(ge, eb1h, C.M1)
    out = {"definition": {"origin": "every top-of-hour close of the lake 1h bar with a finite robust_bc sigma (sigma_rbc_next)",
                          "stop": "E exp(-/+ k sigma), k 4 (arm 2.5)", "path": "intrabar bars opening in [o, o + 24 h)",
                          "detection": "first bar whose low <= long stop / high >= short stop (last price)",
                          "outcome": "close of bar j + 3 (5m; 15 bars for ETH 1m) on the safe side; arms j + 1 / j + 6 (5 / 30 min), j + 0",
                          "complete": "every bar from o to o + 24 h + 30 min present", "cluster": "UTC day of the crossing bar"},
           "btc_5m": btc, "btc_units_k25": btc_k25, "eth_1m": eth}
    out["checks"] = {
        "b_btc_complete_grid": btc["missing_bars"] == 0 and btc["duplicates"] == 0,
        "b_btc_ohlc_ok": btc["bad_ohlc"] == 0,
        "b_btc_known_ok": (btc["known_after_as_of"] or 0) == 0,
        "b_btc_1h_close_aligned": (btc["align_1h_close_equal_share"] or 0) >= 0.99,
        "b_btc_units_per_era": all(btc["eras"][e]["units"] >= 500 for e in C.WICK_ERAS),
        "b_eth_known_ok": (eth["known_after_as_of"] or 0) == 0,
    }
    C.save("premise_b.json", out)
    return out


# ============================================================================ c: RB-1
def step_c() -> dict:
    import polars as pl

    from ai_trader.research.deskaud2 import sect as DS
    from ai_trader.research.repl2b import wick as RW

    P = DS.load_panel()
    sect = {}
    for name, (lo, hi) in {"IS": DS.IS, "HO": DS.HO}.items():
        st = DS.aggregate(DS.blocks(P, lo, hi))
        sect[name] = {"delta": st["delta"], "se": st["se"], "origins": st["origins"], "pairs_within": st["pairs_within"], "pairs_cross": st["pairs_cross"]}
        C.log(f"RB-1 H-AUD-SECT {name}: {st['delta']:.6f}")
    del P
    parent_sect = {"IS": {"delta": 0.053567983332948155, "origins": 282, "pairs_within": 17404, "pairs_cross": 121114},
                   "HO": {"delta": 0.02836030545759613, "origins": 21, "pairs_within": 10201, "pairs_cross": 71776}}
    df = RW.build(RW.AS_OF)
    x = df.filter(pl.col("cls") == "crypto")
    x = x.with_columns(pl.Series("part", RW.part_of(x["t"].to_numpy())))
    wick = {}
    for p in ("A", "B"):
        y = x.filter(pl.col("part") == p)
        lo, bo = y.filter(pl.col("ctype") == "last_only"), y.filter(pl.col("ctype") == "both")
        days = np.unique(np.r_[(lo["t_cross"] // RW.C.DAY).to_numpy(), (bo["t_cross"] // RW.C.DAY).to_numpy()])
        wick[p] = {"n_last_only": lo.height, "n_both": bo.height, "days": int(len(days)), "p_last_only_1h": float(lo["safe1"].mean()),
                   "p_both_1h": float(bo["safe1"].mean()), "symbols": int(y["symbol"].n_unique())}
    parent_wick = {"A": {"n_last_only": 1903, "n_both": 32275, "days": 41, "p_last_only_1h": 0.7955859169732002, "p_both_1h": 0.4701161890007746},
                   "B": {"n_last_only": 15650, "n_both": 215190, "days": 44, "p_last_only_1h": 0.8009584664536741, "p_both_1h": 0.5387750360146847}}
    ok_s = all(abs(sect[k]["delta"] - parent_sect[k]["delta"]) < 1e-9 and sect[k]["pairs_within"] == parent_sect[k]["pairs_within"]
               and sect[k]["pairs_cross"] == parent_sect[k]["pairs_cross"] and sect[k]["origins"] == parent_sect[k]["origins"] for k in parent_sect)
    ok_w = all(wick[p][k] == parent_wick[p][k] for p in parent_wick for k in ("n_last_only", "n_both", "days")) and \
        all(abs(wick[p][k] - parent_wick[p][k]) < 1e-12 for p in parent_wick for k in ("p_last_only_1h", "p_both_1h"))
    out = {"h_aud_sect": sect, "h_aud_sect_parent": parent_sect, "h_mec_wick": wick, "h_mec_wick_parent": parent_wick,
           "checks": {"c_rb1_h_aud_sect": bool(ok_s), "c_rb1_h_mec_wick": bool(ok_w)}}
    C.save("premise_c.json", out)
    return out


# ============================================================================ d: PS-1(d) and power
def wick_ps1d(g: dict, org: dict, era_keys, eras: dict, step: int, hz_bars: int, extra: int, M: int, n_draw: int, n_real: int,
              n_inj: int, h_out: int, seed: int, k: float = C.WICK_K) -> dict:
    """Sim-as-real: the first n_real martingale draws play 'real' against the mean of the other draws (the registered test);
    day-level injection at excess 0.08 for power."""
    from ai_trader.research.redata import wick as W

    outs = (h_out,)

    def era_fn(o):
        return {e: W.era_mask(o, e, hz_bars * step, extra * step, eras) for e in era_keys}

    ns = W.null_shares(g, org, k, hz_bars, n_draw, seed, M, era_fn, outs=outs, keep_units=n_real)
    res = {}
    for e in era_keys:
        p = np.array([d[e][f"p{h_out}"] for d in ns["draws"]], float)
        fp = fc = 0
        pw = []
        exc0 = []
        for r in range(n_real):
            others = np.delete(p, r)
            nm, se = float(others.mean()), float(others.std(ddof=1) / np.sqrt(len(others)))
            u = ns["units"][r]
            m = era_fn(u["o"])[e]
            y = u[f"safe{h_out}"][m]
            day = W.unit_day(u["tc"][m], g)
            t0 = W.excess_test(y, day, nm, se, B=1000, seed=seed + r)
            exc0.append(t0.get("excess"))
            fp += t0["verdict"] == "supports"
            fc += t0["verdict"] == "contradicts"
            q = C.WICK_EFFECT / max(1e-9, 1 - nm)
            for i in range(n_inj):
                ti = W.excess_test(y, day, nm, se, B=1000, seed=seed + 100 * r + i, inject=(q, seed + 7 * r + i))
                pw.append((ti["verdict"] == "supports", ti.get("excess")))
        res[e] = {"null_share_mean": float(p.mean()), "null_share_sd": float(p.std(ddof=1)), "n_draws": int(len(p)),
                  "units_mean": float(np.mean([d[e]["n"] for d in ns["draws"]])),
                  "sim_as_real_excess_mean": float(np.mean(exc0)), "false_pass_rate": fp / n_real, "contra_rate_at_zero": fc / n_real,
                  "power_at_0.08": float(np.mean([a for a, _ in pw])) if pw else None,
                  "injected_excess_mean": float(np.mean([b for _, b in pw])) if pw else None, "n_power": len(pw)}
    return res


def step_d() -> dict:
    from ai_trader.research.redata import sect as S
    from ai_trader.research.redata import wick as W

    # --- REP-SECT-BN
    P = S.load_panel()
    betas, sds = S.coin_params(P)
    sect = {"null": S.sim_eras(P, betas, sds, C.N_SIM_SECT, C.SEED + 1, 0.0)}
    C.log("sect null done")
    sect["power_0.054"] = S.sim_eras(P, betas, sds, C.N_SIM_SECT, C.SEED + 2, C.SECT_EFFECT)
    C.log("sect power done")
    sect["size_at_bar_0.03"] = S.sim_eras(P, betas, sds, C.N_SIM_SECT, C.SEED + 3, C.SECT_BAR)
    Ps = S.subpanel(P, lambda s, v: v not in C.NARRATIVE)
    bs, ss = S.coin_params(Ps)
    sect["stable_arm_power_0.054"] = S.sim_eras(Ps, bs, ss, max(20, C.N_SIM_SECT // 3), C.SEED + 4, C.SECT_EFFECT)
    del P, Ps
    C.log("sect done")
    # --- MEC-WICK-XR (BTC 5m)
    b5 = W.lake_bars("BTCUSDT", "5m", "bybit")
    g5 = W.grid(b5, C.M5)
    del b5
    s1 = W.sigma_1h("BTCUSDT", "bybit")
    org = W.origins(g5, s1, 12 * C.WICK_HZ, 7)
    wick = wick_ps1d(g5, org, tuple(C.WICK_ERAS), C.WICK_ERAS, C.M5, 12 * C.WICK_HZ, 7, C.NULL_M, n_draw=30, n_real=10, n_inj=10,
                     h_out=C.WICK_OUT, seed=C.SEED + 10)
    C.log("wick done")
    # sub-step sensitivity of a discrete null (the replaced first design): 60 and 120 sub-steps, 5 draws each
    def era_fn(o):
        return {e: W.era_mask(o, e, 12 * C.WICK_HZ * C.M5, 7 * C.M5) for e in C.WICK_ERAS}

    wick_m = {}
    for M in (C.SUBSTEPS, 120):   # the first (discrete) null design and its sub-step dependence, disclosed
        mm = W.null_shares(g5, org, C.WICK_K, 12 * C.WICK_HZ, 5, C.SEED + 11 + M, M, era_fn, outs=(0, C.WICK_OUT))
        wick_m[f"M{M}"] = {e: {f"h{h}": W.summarise_null(mm["draws"], e, h) for h in (0, C.WICK_OUT)} for e in C.WICK_ERAS}
    del g5
    # --- ETH 1m arm (null only)
    e1 = W.lake_bars("ETHUSDT", "1m", "binance")
    ge = W.grid(e1, C.M1)
    del e1
    se = W.sigma_1h("ETHUSDT", "binance")
    oe = W.origins(ge, se, 60 * C.WICK_HZ, 31)
    eth = wick_ps1d(ge, oe, tuple(ETH_ERAS), ETH_ERAS, C.M1, 60 * C.WICK_HZ, 31, C.NULL_M, n_draw=8, n_real=3, n_inj=5, h_out=15,
                    seed=C.SEED + 20)
    out = {"sect": sect, "wick": wick, "wick_null_discrete": wick_m, "eth_arm": eth,
           "power": {"REP-SECT-BN": {e: sect["power_0.054"][e]["pass_rate"] for e in C.SECT_ERAS},
                     "REP-SECT-BN_joint_is": sect["power_0.054"]["joint_is_pass_if_independent"],
                     "MEC-WICK-XR": {e: wick[e]["power_at_0.08"] for e in C.WICK_ERAS}}}
    jw = 1.0
    for e in C.WICK_IS:
        jw *= wick[e]["power_at_0.08"] or 0.0
    out["power"]["MEC-WICK-XR_joint_is"] = jw
    out["ip1"] = {"REP-SECT-BN_holdout_power": sect["power_0.054"]["HO"]["pass_rate"], "MEC-WICK-XR_holdout_power": wick["HO"]["power_at_0.08"]}
    out["checks"] = {
        "d_sect_null_unbiased": all(abs(sect["null"][e]["mean_delta"]) < 0.01 for e in C.SECT_ERAS),
        "d_sect_null_false_pass_le_5pct": all(sect["null"][e]["pass_rate"] <= 0.05 for e in C.SECT_ERAS),
        "d_sect_size_at_bar_le_0.6": all(sect["size_at_bar_0.03"][e]["pass_rate"] <= 0.6 for e in C.SECT_ERAS),
        "d_wick_false_pass_le_10pct": all(wick[e]["false_pass_rate"] <= 0.10 for e in C.WICK_ERAS),
        "d_wick_null_near_half": all(0.47 <= wick[e]["null_share_mean"] <= 0.53 for e in C.WICK_ERAS),
    }
    C.save("premise_d.json", out)
    return out


# ============================================================================ e: code checks and pins
PIN_FILES = ("src/ai_trader/research/redata/common.py", "src/ai_trader/research/redata/sect.py", "src/ai_trader/research/redata/wick.py",
             "src/ai_trader/research/redata/run.py", "src/ai_trader/research/deskaud2/sect.py", "src/ai_trader/research/deskaud2/common.py",
             "src/ai_trader/research/deskxr/data.py", "src/ai_trader/research/vovrep/data.py", "src/ai_trader/research/stresscorr/data.py",
             "src/ai_trader/research/frame.py", "src/ai_trader/features/vol_models.py", "config/sectors.yaml")


def step_e() -> dict:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_redata.py"], cwd=C.ROOT, capture_output=True, text=True)
    pins = {p: C.sha_file(C.ROOT / p) for p in PIN_FILES}
    d = C.load("premise_d.json")["ip1"]
    out = {"pytest_rc": r.returncode, "pytest_tail": r.stdout.strip().splitlines()[-3:], "pins": pins, "n_pins": len(pins), "ip1": d,
           "later_reads_needed": [k for k, v in d.items() if v is not None and v < 0.5],
           "checks": {"e_tests_pass": r.returncode == 0}}
    C.save("premise_e.json", out)
    return out


def collect() -> dict:
    checks, n = {}, 0
    for k in "abcde":
        d = C.load(f"premise_{k}.json")
        checks.update(d["checks"])
    n = len(checks)
    pr = {"all_pass": all(checks.values()), "n_checks": n, "checks": checks, "as_of": C.AS_OF.isoformat(),
          "inputs": {"sectors_yaml": C.sha_file(C.ROOT / "config" / "sectors.yaml")}}
    C.save("premise.json", pr)
    return pr


if __name__ == "__main__":
    a = sys.argv[1:] or ["all"]
    steps = {"a": step_a, "b": step_b, "c": step_c, "d": step_d, "e": step_e}
    for s in ("abcde" if a[0] == "all" else a[0]):
        C.log(f"premise step {s}")
        r = steps[s]()
        C.log(s, r.get("checks"))
    if all(C.exists(f"premise_{k}.json") for k in "abcde"):
        print(collect())
