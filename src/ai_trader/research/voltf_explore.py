"""VOLTF exploratory controls (post hoc, labelled EXPLORATORY; not registered verdicts): A50 vs U / G50 vs A50 stream
controls for the trade-count artefact, the 4h-only selection universe (CPCV / PBO / DSR / SPA / WF / meta-filter) and
sigma_bar by gate state.  Run: PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_explore  -> data/research/voltf/explore.json
"""
import json, math
import numpy as np, polars as pl
from ai_trader.research import voltf_eval as E, voltf_rules as R, voltf_data as V
from ai_trader.research.trend_spec import pbo_cscv, deflated_sharpe
out = {}
# (a) A50 vs U and G50 vs A50 EW Sharpe per bar (control for the trade-count artefact)
for fq in E.FREQS:
    hdr, st, ho = R.load_out(f"grid_L_{fq}")
    P = st.sum(0); d0, d1 = E.active_days(st)
    for sg, s in E.seg_slices(d0, d1, hdr["day0_ms"]).items():
        nd = s.stop - s.start; idx = E.boot_idx(nd, 23)
        ew = {m: np.mean(P[:, mi, s, 1], 0) for mi, m in enumerate(hdr["modes"])}
        nG, sG, nA, sA = P[:, 1, s, 0].sum(0), P[:, 1, s, 1].sum(0), P[:, 2, s, 0].sum(0), P[:, 2, s, 1].sum(0)
        out.setdefault("ctrl", {}).setdefault(fq, {})[sg] = {"sr_A50_vs_U": E.sharpe_diff_boot(ew["A50"], ew["U"], idx),
            "sr_G50_vs_A50": E.sharpe_diff_boot(ew["G50"], ew["A50"], idx), "mean_G50_vs_A50": E.diff_boot(nG, sG, nA, sA, idx),
            "trades": {m: int(P[:, mi, s, 0].sum()) for mi, m in enumerate(hdr["modes"])}}
# (b) 4h-only selection universe (210 configs U+G50)
S = E.s_matrix(); X = S["X"]; meta = S["meta"]
k4 = [i for i, m in enumerate(meta) if m["freq"] == "4h"]
X4 = X[:, k4]; first = S["first"]; cut = int((E.CUT_MS - S["day0"]) // E.DAY_MS); last = S["last"]
hdr4, st4, _ = R.load_out("grid_L_4h"); f4, _ = E.active_days(st4)
Xi = X4[f4:cut]
sd = Xi.std(0, ddof=1); sr = np.where(sd > 0, Xi.mean(0) / np.where(sd > 0, sd, 1), np.nan)
b = int(np.nanargmax(sr))
cols4 = [S["cols"][i] for i in k4]
hx = X4[cut:last + 1, b]; hidx = E.boot_idx(len(hx), 5.0); hB = np.array([E.sharpe(hx[i]) for i in hidx[:1000]])
out["s4"] = {"K": len(k4), "first_day": f4, "cpcv": {k: v for k, v in E.cpcv(Xi, 23).items() if k != "picks"},
             "kfold": {k: v for k, v in E.purged_kfold(Xi, 23).items() if k != "picks"}, "pbo": pbo_cscv(Xi, 16),
             "best": cols4[b], "best_sr_ann": float(sr[b] * math.sqrt(365)), "dsr_210": deflated_sharpe(Xi[:, b], 210, float(np.nanvar(sr))),
             "dsr_3202": deflated_sharpe(Xi[:, b], 3202, float(np.nanvar(sr))), "holdout_sr_ann": E.sharpe(hx) * math.sqrt(365),
             "holdout_p_gt0": E.p_greater(E.sharpe(hx) / float(np.nanstd(hB, ddof=1))),
             "sr_ann_quantiles": np.nanquantile(sr * math.sqrt(365), [0, .1, .5, .9, 1]).tolist(),
             "share_U_sr_pos": float(np.mean(sr[[i for i, c in enumerate(cols4) if c.endswith("|U")]] > 0))}
iU = {m["rule"]: j for j, m in enumerate([meta[i] for i in k4]) if m["mode"] == "U"}
iG = {m["rule"]: j for j, m in enumerate([meta[i] for i in k4]) if m["mode"] == "G50"}
keys = sorted(iU); D = np.column_stack([X4[:, iG[k]] - X4[:, iU[k]] for k in keys])
sp = E.spa_rc(D[f4:cut], 23.0); sp["best_name"] = keys[sp["best_k"]]; sp.pop("p_rw_top")
out["s4"]["spa_G50_minus_U"] = sp
out["s4"]["wf"] = {k: v for k, v in E.anchored_wf(X4, S["day0"], f4, cut, last).items() if k != "picks"}
out["s4"]["meta_filter"] = {k: v for k, v in E.meta_filter(X4, S["N"][:, k4], S["day0"], f4, last, n_rand=500).items() if k != "months"}
# (c) sigma_bar and recent RV by gate state at BTC 5m entries proxy (all bars)
rf = R.rule_frame("BTCUSDT", "L", "5m"); cms = R._ms(rf["close_ts"]); p = R.gate_p("BTCUSDT", "30m", cms)
sg = rf["sigma"].to_numpy(); ok = np.isfinite(p) & np.isfinite(sg)
out["sigma_by_gate_btc5m"] = {"p>0.5": float(np.median(sg[ok & (p > 0.5)])), "p<=0.5": float(np.median(sg[ok & (p <= 0.5)])),
                              "cost_R_p>0.5": float(np.median(10.8e-4 / (3.93 * sg[ok & (p > 0.5)] + 10.8e-4))),
                              "cost_R_p<=0.5": float(np.median(10.8e-4 / (3.93 * sg[ok & (p <= 0.5)] + 10.8e-4)))}
json.dump(out, open(V.OUT / "explore.json", "w"), indent=1, default=float)
print(json.dumps(out, default=float)[:6000])
