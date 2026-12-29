"""SESSIG tests (block SESSIG in research/hypotheses.yaml): AUD-TFSTOP-HIT, AUD-TFSTOP-SESS, AUD-SIG-TF4H, TRT-TFSESS,
MEC-TFWKND-GAP.

RB-1: refuses to start unless every premise output (data/research/sessig/premise_*.json) exists with every check passed,
the cross-fit factor file still has the premise's sha256, and origin's registry holds the SESSIG block.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sessig.run [hit sess tf4h trt wknd]
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import fp as FP
from . import stats as ST

PREMISE = ("comparator", "counts", "proxy", "mechanics", "sanity", "power")
IDS = ("AUD-TFSTOP-HIT", "AUD-TFSTOP-SESS", "AUD-SIG-TF4H", "TRT-TFSESS", "MEC-TFWKND-GAP")
COST_RT = 2 * (2.75 + 2.0) * 1e-4          # config/fees.yaml TradFi taker 2.75 bp + slippage 2.0 bp, per side, round trip (log units)


def rb1() -> None:
    for p in PREMISE:
        if not C.exists(f"premise_{p}.json"):
            raise SystemExit(f"RB-1: premise_{p}.json missing")
        bad = [k for k, v in (C.load(f"premise_{p}.json").get("checks") or {}).items() if not v]
        if bad:
            raise SystemExit(f"RB-1: premise {p} checks failed: {bad}")
    sha = C.load("premise_comparator.json")["factors_file"]["sha256"]
    if C.sha_file(C.FACTORS_FILE) != sha:
        raise SystemExit("RB-1: factors_crossfit.json changed since the premise")
    reg = C.origin_text("research/hypotheses.yaml")
    miss = [h for h in IDS + ("TRT-TFSESS-L",) if f"\n  {h}:" not in reg]
    if miss:
        raise SystemExit(f"RB-1: not registered on origin: {miss}")


def origins() -> pl.DataFrame:
    return FP.all_origins(DA.all_1h(), C.factors())


def seg_rows(o: pl.DataFrame, seg: str, arm: str) -> pl.DataFrame:
    return o.filter((pl.col("seg") == seg) & (pl.col("arm") == arm))


def per_symbol_rates(g: pl.DataFrame, col: str, okc: str) -> dict:
    out = {}
    for (sym,), x in g.filter(pl.col(okc)).group_by(["symbol"]):
        c = x.filter(pl.col("ses") == "us_cash")
        out[sym] = {"rate_cash": float(c[col].mean()) if c.height else None, "rate_all": float(x[col].mean()), "n_cash": c.height, "n_all": x.height}
    return out


# ===================================================================================================== AUD-TFSTOP-HIT
def hit(o: pl.DataFrame | None = None) -> dict:
    o = origins() if o is None else o
    out = {"segments": {}}
    for seg in ("IS", "HO"):
        res = {}
        for arm in FP.ARMS:
            g = seg_rows(o, seg, arm).filter(pl.col("ok_4") | pl.col("ok_24"))
            if g.height == 0:
                continue
            inv, k = ST.cluster_index(g["cl"].to_numpy())
            ses = g["ses"].to_numpy()
            cash, wkd = ses == "us_cash", ses == "weekend"
            parts = {}
            for H in FP.HS:
                okH = g[f"ok_{H}"].to_numpy()
                for kk in FP.KS:
                    y = np.where(okH, g[f"y_house_{H}_{kk}"].to_numpy(), np.nan)
                    parts[f"{H}h_k{kk}"] = ST.diff_parts(inv, k, y, cash, okH)
            y = np.where(g["ok_4"].to_numpy(), g["y_house_4_3"].to_numpy(), np.nan)
            parts["4h_k3_weekend"] = ST.diff_parts(inv, k, y, wkd, g["ok_4"].to_numpy())
            if "ok_mark_4" in g.columns:
                okm = g["ok_mark_4"].fill_null(False).to_numpy() & g["ok_4"].to_numpy() & (g["ts"].to_numpy() >= C.MARK_FROM)
                if okm.sum() > 0:
                    parts["4h_k3_mark"] = ST.diff_parts(inv, k, np.where(okm, g["y_mark_4_3"].to_numpy(), np.nan), cash, okm)
                    parts["4h_k3_last_on_mark_origins"] = ST.diff_parts(inv, k, np.where(okm, g["y_house_4_3"].to_numpy(), np.nan), cash, okm)
            boots = ST.diff_boot(parts, k, seed=C.SEED + (0 if seg == "IS" else 1) + (0 if arm == "stock_etf" else 10))
            for a, t in parts.items():
                res[f"{arm}:{a}"] = ST.gap_rule(t, boots[a])
            res[f"{arm}:per_symbol_4h_k3"] = per_symbol_rates(g, "y_house_4_3", "ok_4")
        # Holm within the segment over the primary (4h k 3) and the 24h arm
        h = ST.holm({"4h": res["stock_etf:4h_k3"]["p"], "24h": res["stock_etf:24h_k3"]["p"]})
        ha = ST.holm({"4h": res["stock_etf:4h_k3"]["p_an"], "24h": res["stock_etf:24h_k3"]["p_an"]})
        pr = res["stock_etf:4h_k3"]
        a24 = res["stock_etf:24h_k3"]
        res["rule"] = {"holm": h, "holm_an": ha,
                       "pass": bool(pr["lb_ok"] and pr["point_ok"] and (h["4h"] or 1) < 0.05), "fail": pr["fail"],
                       "label_24h": "gap" if (a24["lb_ok"] and a24["point_ok"] and (h["24h"] or 1) < 0.05) else
                                    ("washout" if a24["p_tost"] < 0.05 else ("no_gap" if a24["fail"] else "inconclusive")),
                       "label_commodity": ("gap" if res.get("commodity:4h_k3", {}).get("lb_ok") and res["commodity:4h_k3"]["point_ok"] and res["commodity:4h_k3"]["p"] < 0.05
                                           else ("no_gap" if res.get("commodity:4h_k3", {}).get("fail") else "inconclusive"))}
        out["segments"][seg] = res
    C.save("res_hit.json", out)
    return out


# ==================================================================================================== AUD-TFSTOP-SESS
def sess(o: pl.DataFrame | None = None) -> dict:
    o = origins() if o is None else o
    out = {"segments": {}}
    for seg in ("IS", "HO"):
        res = {}
        for arm in FP.ARMS:
            g = seg_rows(o, seg, arm).filter(pl.col("ok_4") | pl.col("ok_24"))
            if g.height == 0:
                continue
            inv, k = ST.cluster_index(g["cl"].to_numpy())
            cash = g["ses"].to_numpy() == "us_cash"
            parts = {}
            pairs = {"4h_k3": ("y_house_4_3", "y_sess_4_3"), "4h_k3_window": ("y_house_4_3", "y_win_4_3"), "24h_k3": ("y_house_24_3", "y_sess_24_3"),
                     "4h_k2": ("y_house_4_2", "y_sess_4_2"), "4h_k4": ("y_house_4_4", "y_sess_4_4")}
            for a, (ch, cs) in pairs.items():
                yh, ys = g[ch].to_numpy(), g[cs].to_numpy()
                both = np.isfinite(yh) & np.isfinite(ys)
                parts[f"{a}|house"] = ST.diff_parts(inv, k, np.where(both, yh, np.nan), cash, both)
                parts[f"{a}|session"] = ST.diff_parts(inv, k, np.where(both, ys, np.nan), cash, both)
            boots = ST.diff_boot(parts, k, seed=C.SEED + 100 + (0 if seg == "IS" else 1) + (0 if arm == "stock_etf" else 10))
            for a in pairs:
                r = ST.ratio_rule(parts[f"{a}|house"], parts[f"{a}|session"], boots[f"{a}|house"], boots[f"{a}|session"])
                res[f"{arm}:{a}"] = r
            # R arm: stop distance and the round-trip cost in R at cash origins under each sigma (k 3, 4h); stop-out rates
            c = g.filter(pl.col("ok_4") & (pl.col("ses") == "us_cash") & pl.col("dist_sess_4_3").is_finite())
            res[f"{arm}:r_arm"] = {"n_cash": c.height,
                                   "mean_dist_bp_house": float(c["dist_house_4_3"].mean() * 1e4) if c.height else None,
                                   "mean_dist_bp_session": float(c["dist_sess_4_3"].mean() * 1e4) if c.height else None,
                                   "cost_R_house": float((COST_RT / c["dist_house_4_3"]).mean()) if c.height else None,
                                   "cost_R_session": float((COST_RT / c["dist_sess_4_3"]).mean()) if c.height else None,
                                   "stopout_house": float(c["y_house_4_3"].mean()) if c.height else None,
                                   "stopout_session": float(c["y_sess_4_3"].mean()) if c.height else None}
        pr = res["stock_etf:4h_k3"]
        h = ST.holm({"ratio": pr["p"], "tost": pr["p_tost"]})
        ha = ST.holm({"ratio": pr["p_an"], "tost": pr["p_tost_an"]})
        res["rule"] = {"holm": h, "holm_an": ha, "evaluable": pr["evaluable"],
                       "pass": bool(pr["ub_ok"] and (h["ratio"] if h["ratio"] is not None else 1) < 0.05), "fail": pr["fail"],
                       "label_tost": "equivalent" if (h["tost"] if h["tost"] is not None else 1) < 0.05 else "not_shown"}
        out["segments"][seg] = res
    C.save("res_sess.json", out)
    return out


# ======================================================================================================= AUD-SIG-TF4H
def tf4h() -> dict:
    from ai_trader.research.tfrisk import stats as TS

    p4 = DA.all_4h()
    p4 = p4.with_columns(pl.when(pl.col("cash_min") >= 120).then(pl.lit("cash2h")).when(pl.col("cash_min") == 0).then(pl.lit("none"))
                         .otherwise(pl.lit("partial")).alias("ov"), pl.Series("seg", FP.seg_of(p4["ts"].to_numpy()).astype(str)),
                         np.log(pl.col("close") / pl.col("open")).alias("r"), (pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))
    out = {"segments": {}}
    h0u, tu = math.log(1.1), math.log(1.3)
    h0d, td = math.log(1 / 1.1), math.log(0.77)
    for seg in ("IS", "HO"):
        res = {}
        for arm in FP.ARMS:
            a = p4.filter((pl.col("seg") == seg) & (pl.col("arm") == arm) & pl.col("sig4").is_finite())
            for ov in ("cash2h", "none", "partial"):
                b = a.filter(pl.col("ov") == ov)
                r = TS.tfsess(b["r"].to_numpy(), b["sig4"].to_numpy(), b["cl"].to_numpy())
                if ov == "cash2h":
                    res[f"{arm}:{ov}"] = ST.lr_rule(r, h0u, tu, "up")
                elif ov == "none":
                    res[f"{arm}:{ov}"] = ST.lr_rule(r, h0d, td, "down")
                else:
                    res[f"{arm}:{ov}"] = {"L": r["L"], "n": r["n"], "floor_mean": r["floor_mean"]}
                bl = b.filter(pl.col("sig4_lake").is_finite())
                rl = TS.tfsess(bl["r"].to_numpy(), bl["sig4_lake"].to_numpy(), bl["cl"].to_numpy(), n_boot=200)
                res[f"{arm}:{ov}:inforce_lake_sigma"] = {"L": rl["L"], "n": rl["n"]}
            allh = TS.tfsess(a["r"].to_numpy(), a["sig4"].to_numpy(), a["cl"].to_numpy(), n_boot=200)
            res[f"{arm}:all"] = {"L": allh["L"], "n": allh["n"]}
        pc, pn = res["stock_etf:cash2h"], res["stock_etf:none"]
        h = ST.holm({"cash2h": pc["p"], "none": pn["p"]})
        ha = ST.holm({"cash2h": pc["p_an"], "none": pn["p_an"]})
        res["rule"] = {"holm": h, "holm_an": ha,
                       "pass": bool(pc["bound_ok"] and pc["point_ok"] and (h["cash2h"] or 1) < 0.05), "fail": pc["fail"],
                       "label_none": "supports" if (pn["bound_ok"] and pn["point_ok"] and (h["none"] or 1) < 0.05) else ("contradicts" if pn["fail"] else "inconclusive"),
                       "label_commodity": "supports" if (res["commodity:cash2h"]["bound_ok"] and res["commodity:cash2h"]["point_ok"] and (res["commodity:cash2h"]["p"] or 1) < 0.05)
                       else ("contradicts" if res["commodity:cash2h"]["fail"] else "inconclusive")}
        out["segments"][seg] = res
    C.save("res_tf4h.json", out)
    return out


# ======================================================================================================== TRT-TFSESS
def per_symbol_L(p1: pl.DataFrame, lo: int, hi: int, ses: str = "us_cash", min_days: int = 15) -> dict:
    g = p1.filter((pl.col("arm") == "stock_etf") & (pl.col("ts") >= lo) & (pl.col("ts") < hi) & (pl.col("ses_mid") == ses) & pl.col("sig").is_finite())
    out = {}
    for (sym,), x in g.group_by(["symbol"]):
        days = x["day"].n_unique()
        r = np.log(x["close"].to_numpy() / x["open"].to_numpy())
        out[sym] = {"L": ST.log_ratio(r, x["sig"].to_numpy()), "days": int(days), "bars": x.height, "ok": days >= min_days}
    return out


def trt() -> dict:
    p1 = DA.all_1h()
    syms = C.load("premise_counts.json")["trt_symbols"]
    A = per_symbol_L(p1, *C.TRT_A)
    B = per_symbol_L(p1, *C.TRT_B)
    x = np.array([A[s]["L"] for s in syms], float)
    y = np.array([B[s]["L"] for s in syms], float)
    res = {"symbols": syms, "A": {s: A[s] for s in syms}, "B": {s: B[s] for s in syms}, "primary": ST.spearman_trait(x, y)}
    # weekend arm (same symbols; weekend bars, >= 4 weekend days per part)
    WA = per_symbol_L(p1, *C.TRT_A, ses="weekend", min_days=4)
    WB = per_symbol_L(p1, *C.TRT_B, ses="weekend", min_days=4)
    ws = [s for s in syms if WA.get(s, {}).get("ok") and WB.get(s, {}).get("ok")]
    res["weekend"] = {"symbols": ws, **ST.spearman_trait(np.array([WA[s]["L"] for s in ws]), np.array([WB[s]["L"] for s in ws]))}
    # IS -> HO on the symbols with both (reported)
    ih = C.load("premise_counts.json")["trt_is_ho_symbols"]
    I_ = per_symbol_L(p1, *C.IS, min_days=1)
    H_ = per_symbol_L(p1, *C.HO, min_days=1)
    ih = [s for s in ih if s in I_ and s in H_]
    res["is_ho"] = {"symbols": ih, **ST.spearman_trait(np.array([I_[s]["L"] for s in ih]), np.array([H_[s]["L"] for s in ih]))}
    # class-factor comparator: per-symbol spread of B's ratios around the class ratio (descriptive)
    res["spread_B_sd_L"] = float(np.nanstd(y)) if len(y) else None
    # base of the later read TRT-TFSESS-L (2026-11-05 .. 12-28, every stock / ETF symbol with >= 15 cash days)
    base = per_symbol_L(p1, C.TRT_A[0], C.END)
    res["later_base"] = {s: v for s, v in base.items() if v["ok"]}
    p = res["primary"]
    res["rule"] = {"pass": p["pass"], "fail": p["contra"]}
    C.save("res_trt.json", res)
    return res


# ===================================================================================================== MEC-TFWKND-GAP
def wknd() -> dict:
    from ai_trader.research.tfrisk import stats as TS

    p1 = DA.all_1h()
    fl = DA.reopen_flags(p1["ts"].to_numpy())
    p1 = p1.with_columns(*(pl.Series(k, v) for k, v in fl.items()), pl.Series("seg", FP.seg_of(p1["ts"].to_numpy()).astype(str)),
                         np.log(pl.col("close") / pl.col("open")).alias("r"), np.log(pl.col("m_close") / pl.col("m_open")).alias("r_mark"))
    out = {"segments": {}}
    h0, tg = math.log(1.2), math.log(2.0)
    for seg in ("IS", "HO"):
        res = {}
        for name, arm, flag, ruled in (("stock_etf:monday_0400", "stock_etf", "monday_0400", True), ("commodity:sunday_1800", "commodity", "sunday_1800", True),
                                       ("stock_etf:holiday_0400", "stock_etf", "holiday_0400", False), ("stock_etf:sunday_1800", "stock_etf", "sunday_1800", False)):
            g = p1.filter((pl.col("seg") == seg) & (pl.col("arm") == arm) & pl.col(flag) & pl.col("sig").is_finite())
            r = TS.tfsess(g["r"].to_numpy(), g["sig"].to_numpy(), g["week"].to_numpy())
            res[name] = ST.lr_rule(r, h0, tg, "up") if ruled else {"L": r["L"], "n": r["n"], "clusters": r["clusters"], "floor_mean": r["floor_mean"]}
            gm = g.filter(pl.col("r_mark").is_finite())
            if gm.height:
                rm = TS.tfsess(gm["r_mark"].to_numpy(), gm["sig"].to_numpy(), gm["week"].to_numpy(), n_boot=200)
                rl = TS.tfsess(gm["r"].to_numpy(), gm["sig"].to_numpy(), gm["week"].to_numpy(), n_boot=200)
                res[f"{name}:mark_trigger"] = {"L_mark": rm["L"], "L_last_same_bars": rl["L"], "n": rm["n"]}
        pm, pc = res["stock_etf:monday_0400"], res["commodity:sunday_1800"]
        h = ST.holm({"monday": pm["p"], "commodity": pc["p"]})
        ha = ST.holm({"monday": pm["p_an"], "commodity": pc["p_an"]})
        res["rule"] = {"holm": h, "holm_an": ha, "pass": bool(pm["bound_ok"] and pm["point_ok"] and (h["monday"] or 1) < 0.05), "fail": pm["fail"],
                       "label_commodity": "supports" if (pc["bound_ok"] and pc["point_ok"] and (h["commodity"] or 1) < 0.05) else ("contradicts" if pc["fail"] else "inconclusive")}
        out["segments"][seg] = res
    C.save("res_wknd.json", out)
    return out


RUN = {"hit": hit, "sess": sess, "tf4h": tf4h, "trt": trt, "wknd": wknd}

if __name__ == "__main__":
    rb1()
    names = sys.argv[1:] or list(RUN)
    o = origins() if ({"hit", "sess"} & set(names)) else None
    for name in names:
        t0 = time.time()
        RUN[name](o) if name in ("hit", "sess") else RUN[name]()
        C.log(name, "done", f"{time.time() - t0:.0f}s")
