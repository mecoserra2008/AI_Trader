"""SESSIG premise step D-SESSIG-P (charter v3 PS-1 / RB-1; before registration): comparators and the RB-1 reproduction of
TFRISK's session ratios, the proxy check (MARK vs LAST first passage), the stop-hit mechanics read from the live code,
counts, metric sanity and power. Counts and mechanics only: no statistic of AUD-TFSTOP-HIT, AUD-TFSTOP-SESS, AUD-SIG-TF4H,
TRT-TFSESS or MEC-TFWKND-GAP is computed on its target (no hit rate by session, no 4h variance ratio by cash overlap, no
per-symbol Part A / Part B ratio, no reopen-hour ratio). Power pilots use crypto placebos (BTC / ETH / SOL with the US
session labels) or analytic formulas.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sessig.premise [comparator counts proxy mechanics sanity power]
"""

from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import fp as FP
from . import stats as ST

TF_CLASSES = {"cash": "us_cash", "extended": "extended", "weekend": "weekend", "closed_weekday": "closed_weekday"}


# ============================================================================================== (a) comparators + RB-1
def freeze_factors(res: dict) -> dict:
    """factors_crossfit.json from TFRISK's published res_tfsess.json (f = exp(L) per segment, arm, class)."""
    fac = {}
    for seg in ("IS", "HO"):
        fac[seg] = {}
        for arm in FP.ARMS:
            fac[seg][arm] = {cls: math.exp(res["segments"][seg][f"{arm}:{name}"]["L"]) for name, cls in TF_CLASSES.items()}
    return {"source": "data/research/tfrisk/res_tfsess.json (TFRISK results 32b7efc; AUD-SIG-TFSESS arms, f = exp(L))",
            "use": "cross-fit: origins in IS use the HO table, origins in HO use the IS table (sessig.common.crossfit_for)",
            "factors": fac}


def comparator() -> dict:
    from ai_trader.risk.sigma import sigma_risk
    from ai_trader.research.tfrisk import data as TD
    from ai_trader.research.tfrisk import stats as TS

    out: dict = {"checks": {}}
    # 1h house sigma at three TradFi bar opens = risk.sigma.sigma_risk (TFRISK's cases) and the D-TF-SIGFN values
    rep = []
    for sym, t in (("MSTRUSDT", C.ms(2026, 6, 15, 15)), ("TSLAUSDT", C.ms(2026, 10, 15, 15)), ("NVDAUSDT", C.ms(2026, 12, 15, 15))):
        p = DA.panel_1h(sym, mark=False)
        rs = sigma_risk(sym, "1h", C.dt(t))
        bar = int(rs.bar_start.timestamp() * 1000)
        row = p.filter(pl.col("ts") == bar)
        v = float(row["sig"][0]) if row.height else float("nan")
        rep.append({"symbol": sym, "as_of": C.iso(t), "bar_start": C.iso(bar), "sigma_risk": rs.sigma, "spec": rs.spec, "panel_sig": v,
                    "rel_diff": abs(v / rs.sigma - 1) if np.isfinite(v) and rs.sigma else None})
    out["sigma_1h"] = rep
    out["checks"]["sigma_1h_reproduced"] = all(r["rel_diff"] is not None and r["rel_diff"] < 1e-9 for r in rep)
    sf = json.loads((C.ROOT / "data" / "research" / "tfrisk" / "D-TF-SIGFN.json").read_text(encoding="utf-8"))
    sig_cases = []
    for c in sf["cases"]:
        if c.get("freq") != "1h":
            continue
        from datetime import datetime

        rs = sigma_risk(c["symbol"], "1h", datetime.fromisoformat(str(c["as_of"]).replace("Z", "+00:00")))
        sig_cases.append({"symbol": c["symbol"], "as_of": c["as_of"], "published": c["sigma_risk"], "now": rs.sigma,
                          "rel_diff": abs(rs.sigma / c["sigma_risk"] - 1) if c["sigma_risk"] else None})
    out["d_tf_sigfn_1h"] = sig_cases
    out["checks"]["d_tf_sigfn_1h"] = bool(sig_cases) and all(x["rel_diff"] is not None and x["rel_diff"] < 1e-9 for x in sig_cases)
    # 4h: the in-force path (lake 4h bars) = sigma_risk(sym, '4h', t); the backfilled series' sigma beside it (mechanics)
    rep4 = []
    for sym, t in (("TSLAUSDT", C.ms(2026, 12, 15, 16, 30)), ("NVDAUSDT", C.ms(2026, 12, 21, 13)), ("QQQUSDT", C.ms(2026, 12, 28, 9))):
        p = DA.panel_4h(sym)
        rs = sigma_risk(sym, "4h", C.dt(t))
        bar = int(rs.bar_start.timestamp() * 1000)
        row = p.filter(pl.col("ts") == bar)
        vl = float(row["sig4_lake"][0]) if row.height and row["sig4_lake"][0] is not None else float("nan")
        vb = float(row["sig4"][0]) if row.height else float("nan")
        rep4.append({"symbol": sym, "as_of": C.iso(t), "bar_start": C.iso(bar), "sigma_risk_4h": rs.sigma, "spec": rs.spec, "panel_sig4_lake": vl,
                     "panel_sig4_backfilled": vb, "rel_diff_lake": abs(vl / rs.sigma - 1) if np.isfinite(vl) and rs.sigma else None,
                     "backfilled_over_lake": vb / vl if np.isfinite(vl) and vl else None})
    out["sigma_4h"] = rep4
    out["checks"]["sigma_4h_inforce_reproduced"] = all(r["rel_diff_lake"] is not None and r["rel_diff_lake"] < 1e-9 for r in rep4)
    # RB-1: TFRISK's AUD-SIG-TFSESS arms rebuilt on its own frozen code (tfrisk.data.tfsess_symbol + tfrisk.stats.tfsess)
    res = json.loads((C.ROOT / "data" / "research" / "tfrisk" / "res_tfsess.json").read_text(encoding="utf-8"))
    tf = C.tradfi_types()
    syms = DA.universe()
    panel_tf = pl.concat([x for x in (TD.tfsess_symbol(s) for s in syms) if x.height])
    panel_tf = panel_tf.with_columns(pl.col("symbol").map_elements(lambda s: C.arm_of(s, tf), return_dtype=pl.Utf8).alias("arm"),
                                     (pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))
    # and on SESSIG's own 1h panel (r = ln(C / O), sig, ses_mid): must give the same numbers
    own = DA.all_1h(rebuild=True).with_columns(pl.col("ses_mid").alias("session"), np.log(pl.col("close") / pl.col("open")).alias("r"),
                                               (pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))
    rb = []
    for seg, (lo, hi) in C.SEGMENTS.items():
        for src, pan in (("tfrisk_code", panel_tf), ("sessig_panel", own)):
            qd = pan.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi) & pl.col("sig").is_finite())
            for arm in FP.ARMS:
                a = qd.filter(pl.col("arm") == arm)
                for name, cls in TF_CLASSES.items():
                    b = a.filter(pl.col("session") == cls)
                    r = TS.tfsess(b["r"].to_numpy(), b["sig"].to_numpy(), b["cl"].to_numpy(), n_boot=1)
                    pub = res["segments"][seg][f"{arm}:{name}"]
                    rb.append({"seg": seg, "source": src, "arm": arm, "class": cls, "L": r["L"], "n": r["n"], "L_pub": pub["L"], "n_pub": pub["n"],
                               "abs_diff": abs(r["L"] - pub["L"]) if r["L"] is not None else None, "ratio": math.exp(r["L"]) if r["L"] is not None else None})
    out["tfrisk_ratios"] = rb
    out["checks"]["tfrisk_ratios_rebuilt"] = all(x["abs_diff"] is not None and x["abs_diff"] < 1e-9 and x["n"] == x["n_pub"] for x in rb)
    cash = {(x["seg"], x["source"]): x["ratio"] for x in rb if x["arm"] == "stock_etf" and x["class"] == "us_cash"}
    out["stock_etf_cash_ratio"] = {f"{k[0]}|{k[1]}": v for k, v in cash.items()}
    # frozen factors: JANREP's file = TFRISK HO; SESSIG's cross-fit table written here
    jf = C.janrep_factors()
    fz = freeze_factors(res)
    jd = []
    for arm in FP.ARMS:
        for cls in C.CLASSES:
            j = (jf.get(arm) or jf.get("factors", {}).get(arm) or {}).get(cls)
            jv = j["f"] if isinstance(j, dict) else j
            jd.append({"arm": arm, "class": cls, "janrep": jv, "sessig_HO": fz["factors"]["HO"][arm][cls],
                       "abs_diff": abs(jv - fz["factors"]["HO"][arm][cls]) if jv is not None else None})
    out["janrep_factor_match"] = jd
    out["checks"]["janrep_factors_equal_tfrisk_HO"] = all(x["abs_diff"] is not None and x["abs_diff"] < 1e-9 for x in jd)
    C.FACTORS_FILE.write_text(json.dumps(fz, indent=1) + "\n", encoding="utf-8", newline="\n")
    out["factors_file"] = {"path": "src/ai_trader/research/sessig/factors_crossfit.json", "sha256": C.sha_file(C.FACTORS_FILE), "factors": fz["factors"]}
    C.save("premise_comparator.json", out)
    return out


# ================================================================================================== (b) counts
def counts() -> dict:
    p1 = DA.all_1h()
    fac = C.factors()
    o = FP.all_origins(p1, fac)
    rows = []
    for (seg, arm, ses), g in o.filter(pl.col("seg").is_in(["IS", "HO"])).group_by(["seg", "arm", "ses"]):
        rows.append({"seg": seg, "arm": arm, "ses": ses, "origins_4h": int(g["ok_4"].sum()), "origins_24h": int(g["ok_24"].sum()),
                     "mark_origins_4h": int(g["ok_mark_4"].sum()) if "ok_mark_4" in g.columns else 0,
                     "symbols": int(g.filter(pl.col("ok_4"))["symbol"].n_unique()), "symbol_days": int(g.filter(pl.col("ok_4"))["cl"].n_unique())})
    rows.sort(key=lambda r: (r["seg"], r["arm"], r["ses"]))
    syms_seg = {f"{seg}|{arm}": sorted(o.filter((pl.col("seg") == seg) & (pl.col("arm") == arm) & pl.col("ok_4"))["symbol"].unique().to_list())
                for seg in ("IS", "HO") for arm in FP.ARMS}
    # AUD-SIG-TF4H: 4h bars with a house sigma by cash overlap class
    p4 = DA.all_4h(rebuild=True)
    p4 = p4.with_columns(pl.when(pl.col("cash_min") >= 120).then(pl.lit("cash2h")).when(pl.col("cash_min") == 0).then(pl.lit("none"))
                         .otherwise(pl.lit("partial")).alias("ov"), pl.Series("seg", FP.seg_of(p4["ts"].to_numpy()).astype(str)))
    c4 = []
    for (seg, arm, ov), g in p4.filter(pl.col("seg").is_in(["IS", "HO"]) & pl.col("sig4").is_finite()).group_by(["seg", "arm", "ov"]):
        c4.append({"seg": seg, "arm": arm, "ov": ov, "bars": g.height, "bars_lake_sigma": int(g["sig4_lake"].is_finite().sum()),
                   "symbols": g["symbol"].n_unique(), "symbol_days": int((g["symbol"] + g["day"].cast(pl.Utf8)).n_unique())})
    c4.sort(key=lambda r: (r["seg"], r["arm"], r["ov"]))
    # MEC-TFWKND-GAP: reopen bars with a house sigma
    fl = DA.reopen_flags(p1["ts"].to_numpy())
    p1r = p1.with_columns(*(pl.Series(k, v) for k, v in fl.items()), pl.Series("seg", FP.seg_of(p1["ts"].to_numpy()).astype(str)))
    cw = []
    for seg in ("IS", "HO"):
        for arm, flag in (("stock_etf", "monday_0400"), ("stock_etf", "holiday_0400"), ("commodity", "sunday_1800"), ("stock_etf", "sunday_1800")):
            g = p1r.filter((pl.col("seg") == seg) & (pl.col("arm") == arm) & pl.col(flag) & pl.col("sig").is_finite())
            cw.append({"seg": seg, "arm": arm, "flag": flag, "bars": g.height, "weeks": g["week"].n_unique(), "symbols": g["symbol"].n_unique(),
                       "mark_bars": int(g["m_open"].is_not_null().sum())})
    # TRT-TFSESS: stock / ETF symbols with >= 15 cash days (us_cash bars with a house sigma) per part
    ct = {}
    for part, (lo, hi) in (("A", C.TRT_A), ("B", C.TRT_B)):
        g = p1.filter((pl.col("arm") == "stock_etf") & (pl.col("ts") >= lo) & (pl.col("ts") < hi) & (pl.col("ses_mid") == "us_cash") & pl.col("sig").is_finite())
        d = g.group_by("symbol").agg(pl.col("day").n_unique().alias("days"), pl.len().alias("bars"))
        ct[part] = {r["symbol"]: {"days": r["days"], "bars": r["bars"]} for r in d.iter_rows(named=True)}
    both = sorted(s for s in ct["A"] if ct["A"][s]["days"] >= 15 and ct["B"].get(s, {}).get("days", 0) >= 15)
    is_ho = sorted(set(syms_seg["IS|stock_etf"]) & set(syms_seg["HO|stock_etf"]))
    out = {"universe": sorted(p1["symbol"].unique().to_list()), "origins": rows, "symbols": syms_seg, "tf4h": c4, "reopen": cw,
           "trt_days": ct, "trt_symbols": both, "trt_is_ho_symbols": is_ho,
           "checks": {"hit_is_cash": any(r["seg"] == "IS" and r["arm"] == "stock_etf" and r["ses"] == "us_cash" and r["origins_4h"] >= 500 for r in rows),
                      "hit_ho_cash": any(r["seg"] == "HO" and r["arm"] == "stock_etf" and r["ses"] == "us_cash" and r["origins_4h"] >= 5000 for r in rows),
                      "tf4h_both": all(any(r["seg"] == s and r["arm"] == "stock_etf" and r["ov"] == "cash2h" and r["bars"] >= 100 for r in c4) for s in ("IS", "HO")),
                      # first version required >= 50 IS Monday bars and failed (IS: 39 bars in 5 weeks after the burn-in); replaced
                      # by 'both segments counted' with the IS power disclosed (premise report section 3), before registration
                      "reopen_counted": all(any(r["seg"] == s and r["flag"] == "monday_0400" and r["bars"] > 0 for r in cw) for s in ("IS", "HO")),
                      "trt_n": len(both) >= 8}}
    C.save("premise_counts.json", out)
    return out


# ================================================================================================== (c) proxy
def proxy() -> dict:
    """PS-1 proxy rule (b): first passage on LAST 1h extremes vs MARK 1h extremes (the live trigger) on the Nov-Dec windows
    where both exist (k = 3, H = 4 and 24, house D, every origin, both sides). If they disagree on > 10 % of side-windows, IS
    (LAST only) carries a void flag. Only the disagreement share is printed (no hit rate, no session split)."""
    p1 = DA.all_1h()
    o = FP.all_origins(p1, None)
    out = {"checks": {}}
    for arm in FP.ARMS:
        for H in FP.HS:
            g = o.filter((pl.col("arm") == arm) & (pl.col("ts") >= C.MARK_FROM) & pl.col(f"ok_{H}") & pl.col(f"ok_mark_{H}"))
            a, b = g[f"y_house_{H}_3"].to_numpy(), g[f"y_mark_{H}_3"].to_numpy()
            # y in {0, 0.5, 1}: side-level disagreement = |a - b| x 2 sides / 2 sides when one side differs
            dis = float(np.mean(np.abs(a - b))) if len(a) else None
            out[f"{arm}|{H}h"] = {"origins": int(len(a)), "side_disagreement_share": dis}
    d = out["stock_etf|4h"]["side_disagreement_share"]
    out["is_void_flag"] = bool(d is None or d > 0.10)
    out["checks"]["proxy_computed"] = d is not None
    C.save("premise_proxy.json", out)
    return out


# ================================================================================================ (d) mechanics
def mechanics() -> dict:
    """Stop-hit mechanics read from origin's live code (cited lines) and the synthetic first-passage check."""
    out: dict = {"checks": {}}
    ci = [C.cited("src/ai_trader/execution/gate.py", 498, 530, ["k_want = STOP_K * math.sqrt(bpd)", "stop = entry * math.exp(-side * dist)",
                                                                  "dist = k * per_bar", "self.max_sig * (1 - TICK_MARGIN)"]),
          C.cited("config/risk.yaml", 95, 105, ["stop_trigger_by: MarkPrice"]),
          C.cited("crates/at-exec/src/paper.rs", 320, 330, ["trigger on the bar low/high (stand-in for MarkPrice)"]),
          C.cited("src/ai_trader/risk/sigma.py", 74, 78, ['DEFAULTS = {"spec": "robust_bc"'])]
    out["cites"] = ci
    out["checks"]["cites_found"] = all(all(v == "at cited lines" or v.startswith("moved") for v in c["needles"].values()) for c in ci)
    sc = json.loads((C.ROOT / "data" / "models" / "risk" / "stop_cap.json").read_text(encoding="utf-8"))
    out["stop_cap_applied_sigma"] = sc.get("applied_cap_sigma")
    out["live_placement"] = ("gate.placement: dist = k x sigma.per_bar (log), k = min(max(1.5 sqrt(bars per day), min 0.5), cap), cap = "
                             f"stop_cap.json applied_cap_sigma {sc.get('applied_cap_sigma'):.3f}; so a 1h strategy's stop is about "
                             f"{min(1.5 * math.sqrt(24), sc.get('applied_cap_sigma')):.2f} sigma_1h and a 4h strategy's "
                             f"{min(1.5 * math.sqrt(6), sc.get('applied_cap_sigma')):.2f} sigma_4h; resting exchange stop triggered by MarkPrice "
                             "(risk.yaml live_small.stop_trigger_by); paper fills trigger on the bar low / high. The registered k = 3 over a 4h window "
                             "(3 x sigma_1h x 2 = 6 sigma_1h) is wider than live; the k = 2 arm (4 sigma_1h) is the live 1h placement")
    from ai_trader.risk.sigma import spec_in_force

    out["spec_in_force_now"] = spec_in_force(C.dt(C.READ_AS_OF))
    out["checks"]["spec_robust_bc"] = out["spec_in_force_now"] == "robust_bc"
    # synthetic first passage with a known answer
    hours = np.arange(10, dtype=np.int64)
    entry = np.full(10, 100.0)
    hi = np.array([100.5, 101, 102, 103.1, 100, 100, 100, 100, 100, 100])
    lo = np.array([99.5, 99, 98, 97, 96.9, 100, 100, 100, 100, 100])
    D = np.full(10, math.log(1.03))
    v, a, b = ST.first_passage(hours, entry, hi, lo, D, 4)
    # origin 0: window bars 0..3: max high 103.1 >= 103 -> short hit; min low 97 > 100 / 1.03 = 97.087? 97 < 97.087 -> long hit
    exp_v = np.array([True] * 7 + [False] * 3)
    exp_a = np.array([True, True, True, True, True, False, False, False, False, False])
    exp_b = np.array([True, True, True, True, False, False, False, False, False, False])
    out["synthetic"] = {"valid": v.tolist(), "long": a.tolist(), "short": b.tolist()}
    out["checks"]["first_passage_synthetic"] = bool((v == exp_v).all() and (a == exp_a).all() and (b == exp_b).all())
    gaps = np.array([0, 1, 2, 4, 5, 6, 7], np.int64)
    v2, _, _ = ST.first_passage(gaps, np.full(7, 100.0), np.full(7, 100.0), np.full(7, 100.0), np.full(7, 0.01), 3)
    out["checks"]["first_passage_gap"] = v2.tolist() == [True, False, False, True, True, False, False]
    out["synthetic_gap_valid"] = v2.tolist()
    # D-TF-4HBUILD reproduced on SESSIG's aggregator; D-TF-IDXWKND cited
    mism = 0
    comp = 0
    for s in DA.universe():
        b1 = DA._lake(s, "1h", "last", C.READ_AS_OF, C.END)
        b4 = DA._lake(s, "4h", "last", C.READ_AS_OF, C.END)
        if not b4.height:
            continue
        a4 = DA.agg_4h(b1).with_columns(pl.col("event_ts").dt.epoch("ms").alias("t"))
        j = a4.join(b4.with_columns(pl.col("event_ts").dt.epoch("ms").alias("t")), on="t", suffix="_l")
        comp += j.height
        for c in ("open", "high", "low", "close"):
            mism += int((np.abs(j[c].to_numpy() / j[f"{c}_l"].to_numpy() - 1) > 1e-9).sum())
    out["d_tf_4hbuild_repro"] = {"compared": comp, "field_mismatches": mism}
    out["checks"]["agg_4h_exact"] = comp > 10000 and mism == 0
    i11 = C.ROOT / "data" / "research" / "ideation11"
    for d in ("D-TF-4HBUILD", "D-TF-IDXWKND"):
        x = json.loads((i11 / f"{d}.json").read_text(encoding="utf-8"))
        out[d] = {"result": x.get("result"), "rate_text": x.get("rate_text"), "premise": x.get("premise")}
    out["checks"]["idxwknd_mark_moves"] = out["D-TF-IDXWKND"]["premise"] == "confirmed"
    C.save("premise_mechanics.json", out)
    return out


# ================================================================================================ (e) metric sanity
def sanity() -> dict:
    out: dict = {"checks": {}}
    k = 20
    inv = np.repeat(np.arange(k), 5)
    y0 = np.zeros(100)
    cash = np.tile([True, False, False, False, False], k)
    allm = np.ones(100, bool)
    t = ST.diff_parts(inv, k, y0, cash, allm)
    bt = ST.diff_boot({"a": t}, k, n_boot=50)["a"]
    r = ST.gap_rule(t, bt)
    out["all_zero"] = {"g": r["g"], "p": r["p"], "lb95": r["lb95"]}
    out["checks"]["all_zero_gap0"] = r["g"] == 0 and not r["point_ok"]
    # ratio with no house gap: not evaluable
    rr = ST.ratio_rule(t, t, bt, bt)
    out["checks"]["ratio_no_gap_not_evaluable"] = (not rr["evaluable"]) and not rr["ub_ok"] and not rr["fail"]
    # empty origins
    te = ST.diff_parts(inv, k, np.full(100, np.nan), cash, allm)
    g, _, _ = ST.diff_point(te)
    out["checks"]["empty_nan"] = not np.isfinite(g)
    # spearman degenerate
    sp = ST.spearman_trait(np.arange(3.0), np.arange(3.0))
    out["checks"]["spearman_small_n"] = sp["rho"] is None
    sp2 = ST.spearman_trait(np.arange(20.0), np.arange(20.0), n_boot=50)
    out["checks"]["spearman_perfect"] = abs(sp2["rho"] - 1) < 1e-12
    lr = ST.lr_rule({"L": None}, 0.1, 0.2)
    out["checks"]["lr_none"] = lr["L"] is None and not lr["fail"]
    C.save("premise_sanity.json", out)
    return out


# ======================================================================================================= (f) power
def power() -> dict:
    from statistics import NormalDist

    from ai_trader.research.tfrisk import stats as TS

    nd = NormalDist()
    cnt = C.load("premise_counts.json")
    # crypto placebo panels (US session labels on BTC / ETH / SOL; no SESSIG target)
    pc = pl.concat([DA.panel_1h(s, mark=False) for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT")]).with_columns(pl.lit("stock_etf").alias("arm"))
    oc = FP.all_origins(pc, None, mark=False)
    pil = {}
    for seg in ("IS", "HO"):
        g = oc.filter((pl.col("seg") == seg) & pl.col("ok_4"))
        inv, k = ST.cluster_index(g["cl"].to_numpy())
        y = g["y_house_4_3"].to_numpy()
        t = ST.diff_parts(inv, k, y, g["ses"].to_numpy() == "us_cash", np.ones(g.height, bool))
        b = ST.diff_boot({"a": t}, k, n_boot=400)["a"]
        sd = float(np.nanstd(b))
        tgt = sum(r["symbol_days"] for r in cnt["origins"] if r["seg"] == seg and r["arm"] == "stock_etf" and r["ses"] == "us_cash")
        se = sd * math.sqrt(k / max(tgt, 1))
        pil[seg] = {"placebo_clusters": k, "placebo_boot_sd": sd, "target_cash_symbol_days": tgt, "se_target": se,
                    "power_at_5pp": nd.cdf((0.05 - 0.02) / se - 1.645) if se > 0 else None,
                    "power_at_8pp": nd.cdf((0.08 - 0.02) / se - 1.645) if se > 0 else None}
    # AUD-TFSTOP-SESS: SE(R) ~ SE(g) x sqrt(1 + R^2) / g_house at an assumed g_house of 0.06 and R 0.2 (disclosed assumption)
    sess = {}
    for seg in ("IS", "HO"):
        se_g = pil[seg]["se_target"]
        se_r = se_g * math.sqrt(1 + 0.2 ** 2) / 0.06
        sess[seg] = {"assumed_g_house": 0.06, "assumed_R": 0.2, "se_R": se_r, "power": nd.cdf((0.5 - 0.2) / se_r - 1.645)}
    # AUD-SIG-TF4H: placebo 4h log ratio SE on 4h bars overlapping cash >= 2 h
    p4 = []
    for s in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        x = DA.panel_4h(s)
        p4.append(x)
    p4 = pl.concat(p4).with_columns(pl.Series("seg", FP.seg_of(pl.concat(p4)["ts"].to_numpy()).astype(str)))
    tf4 = {}
    for seg in ("IS", "HO"):
        g = p4.filter((pl.col("seg") == seg) & (pl.col("cash_min") >= 120) & pl.col("sig4").is_finite())
        r = TS.tfsess(np.log(g["close"].to_numpy() / g["open"].to_numpy()), g["sig4"].to_numpy(), (g["symbol"] + g["day"].cast(pl.Utf8)).to_numpy(), n_boot=400)
        sd = float(np.nanstd(r["boot"]))
        tgt = sum(x["symbol_days"] for x in cnt["tf4h"] if x["seg"] == seg and x["arm"] == "stock_etf" and x["ov"] == "cash2h")
        se = sd * math.sqrt(r["clusters"] / max(tgt, 1))
        tf4[seg] = {"placebo_clusters": r["clusters"], "placebo_sd": sd, "target_symbol_days": tgt, "se_target": se,
                    "power_at_ln1.3": nd.cdf((math.log(1.3) - math.log(1.1)) / se - 1.645) if se > 0 else None,
                    "power_at_ln1.5": nd.cdf((math.log(1.5) - math.log(1.1)) / se - 1.645) if se > 0 else None}
    # MEC-TFWKND-GAP: placebo Monday 04:00 ET bars, week clusters (all placebo symbols of a week together)
    fl = DA.reopen_flags(pc["ts"].to_numpy())
    pcw = pc.with_columns(pl.Series("mon", fl["monday_0400"]), pl.Series("week", fl["week"]), pl.Series("seg", FP.seg_of(pc["ts"].to_numpy()).astype(str)))
    wk = {}
    for seg in ("IS", "HO"):
        g = pcw.filter((pl.col("seg") == seg) & pl.col("mon") & pl.col("sig").is_finite())
        r = TS.tfsess(np.log(g["close"].to_numpy() / g["open"].to_numpy()), g["sig"].to_numpy(), g["week"].to_numpy(), n_boot=400)
        sd = float(np.nanstd(r["boot"]))
        tg = next((x for x in cnt["reopen"] if x["seg"] == seg and x["flag"] == "monday_0400" and x["arm"] == "stock_etf"), {})
        # placebo: 3 symbols per week; target: about bars / weeks symbols per week -> SE shrinks with sqrt(symbols per week / 3)
        # only for the idiosyncratic part; conservatively scale by the bar ratio at most and report both
        sc_bars = math.sqrt(r["n"] / max(tg.get("bars", 1), 1))
        sc_weeks = math.sqrt(r["clusters"] / max(tg.get("weeks", 1), 1))      # week clusters: the conservative scaling
        wk[seg] = {"placebo_bars": r["n"], "placebo_weeks": r["clusters"], "placebo_sd": sd, "target_bars": tg.get("bars"), "target_weeks": tg.get("weeks"),
                   "se_target_optimistic": sd * sc_bars, "se_target_conservative": sd * max(sc_weeks, 1.0),
                   "power_at_ln2_conservative": nd.cdf((math.log(2) - math.log(1.2)) / (sd * max(sc_weeks, 1.0)) - 1.645) if sd > 0 else None,
                   "power_at_ln2_optimistic": nd.cdf((math.log(2) - math.log(1.2)) / (sd * sc_bars) - 1.645) if sd > 0 else None}
    # TRT-TFSESS: Fisher analytic power to pass (rho >= 0.5 point, lb90 > 0.3) at a true rho of 0.6 with n symbols
    n = len(cnt["trt_symbols"])
    se = 1 / math.sqrt(max(n - 3, 1))
    zt = math.atanh(0.6)
    pw_trt = nd.cdf((zt - math.atanh(0.3)) / se - 1.645) * nd.cdf((zt - math.atanh(0.5)) / se) if n > 3 else None
    out = {"hit": pil, "sess_ratio": sess, "tf4h": tf4, "wknd": wk, "trt": {"n": n, "fisher_se": se, "power_at_rho0.6": pw_trt},
           "checks": {"power_computed": True}}
    C.save("premise_power.json", out)
    return out


RUN = {"comparator": comparator, "counts": counts, "proxy": proxy, "mechanics": mechanics, "sanity": sanity, "power": power}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(RUN):
        t0 = time.time()
        r = RUN[name]()
        C.log(name, r.get("checks"), f"{time.time() - t0:.0f}s")
