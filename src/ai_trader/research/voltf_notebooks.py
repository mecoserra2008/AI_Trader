"""Build and execute the VOLTF research notebooks (research/notebooks/voltf/01..06) from precomputed artefacts.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_notebooks [--only 01 02 ...] [--no-exec]

Every number comes from data/research/voltf (eval.json, stage-1 origin files, Rust aggregates). Interpretation cells come
from research/notebooks/voltf/_interpretation.json, written after the results were read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "research" / "notebooks" / "voltf"

SETUP = r'''
import ai_trader  # first: opts the kernel out of Windows power throttling under the governor
import json, math, warnings
import numpy as np, pandas as pd, polars as pl
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from ai_trader.research import voltf_data as V, voltf_rules as R, voltf_eval as E
from ai_trader.research.voltf_verdicts import verdicts
OUT = V.OUT
EV = json.loads((OUT / "eval.json").read_text())
plt.rcParams.update({"figure.dpi": 72, "figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
SEGS = ["llm_in_sample", "clean_holdout"]; SEGC = {"llm_in_sample": "#7f8c8d", "clean_holdout": "#c0392b"}
HS = ["30m", "1h", "4h", "24h"]; FREQS = ["5m", "15m", "1h", "4h"]
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def nb01() -> list:
    return [
        md("""# VOLTF 01: data and realised variance

Universe L = 23 Bybit USDT perps (the trend universe), 5 m bars 2022-01-01 .. 2026-12-13 (kline cache to 2026-11-15, then 5 m
bars aggregated from the lake's flow_3s). T = 15 TradFi perps, lake 1 h bars only. Segments: `llm_in_sample` < 2026-07-01 <=
`clean_holdout`. Target: RV(t, t+h] = sum of squared 5 m log returns (T: 1 h)."""),
        code(SETUP),
        md("## 1. Coverage"),
        code(r'''
log = json.loads((OUT / "data_log.json").read_text())
rows = [{"symbol": s, "rows_5m": d.get("rows"), "first": str(d.get("first", ""))[:10], "last": str(d.get("last", ""))[:16],
         "flow_5m_rows": d.get("flow_rows"), "bars_1h": d.get("frames", {}).get("1h"), "bars_4h": d.get("frames", {}).get("4h")}
        for s, d in log.items() if not s.startswith("_")]
pd.DataFrame(rows).set_index("symbol")
'''),
        md("## 2. BTC daily realised volatility from 5 m returns"),
        code(r'''
t0, n = V.common_grid()
g = V.grid_5m("BTCUSDT", t0, n)
r = np.diff(np.log(g["close"])); r = np.r_[np.nan, r]
ts = pd.to_datetime(t0 + np.arange(n) * 300_000, unit="ms", utc=True)
s = pd.Series(r ** 2, index=ts)
dv = np.sqrt(s.resample("1D").sum(min_count=200) * 365)
fig, ax = plt.subplots(); ax.plot(dv.index, dv.values, lw=.7, color="#2c3e50"); ax.axvline(V.CUTOFF, color="#c0392b", ls="--", lw=1)
ax.set_ylabel("annualised daily RV (BTC)"); ax.set_title("BTC: daily realised vol from 5 m returns (red = knowledge cutoff)"); plt.show()
'''),
        md("## 3. Stationarity of log RV (ADF + KPSS, house rule)"),
        code(r'''
from statsmodels.tsa.stattools import adfuller, kpss
out = []
for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT"]:
    g = V.grid_5m(sym, t0, n); rr = np.r_[np.nan, np.diff(np.log(g["close"]))]
    d = np.log(pd.Series(rr ** 2, index=ts).resample("1D").sum(min_count=200).dropna())
    a = adfuller(d.values, autolag="AIC"); k = kpss(d.values, regression="c", nlags="auto")
    out.append({"symbol": sym, "days": len(d), "ADF stat": a[0], "ADF p": a[1], "KPSS stat": k[0], "KPSS p": k[1]})
pd.DataFrame(out).set_index("symbol")
'''),
        md("""ADF rejects a unit root for daily log RV; KPSS often still rejects level stationarity at the 10% level, the usual
long-memory signature (fractional integration, d about 0.3-0.4). HAR captures that persistence with a few averages."""),
        md("## 4. Intraday shape: squared 5 m returns by UTC hour (BTC)"),
        code(r'''
hr = pd.Series(r ** 2, index=ts).groupby(ts.hour).mean()
fig, ax = plt.subplots(); ax.bar(hr.index, hr.values / hr.mean(), color="#2980b9"); ax.set_xlabel("UTC hour"); ax.set_ylabel("relative variance")
ax.set_title("BTC 5 m variance by hour (mean = 1): the 13-15 UTC US open dominates"); plt.show()
'''),
        md("## 5. How often does vol 'keep rising'? Base rate of UP = RV(t,t+h] > RV(t-h,t]"),
        code(r'''
pd.DataFrame({h: {"origins": EV["stage1"][h]["n"], "UP rate": EV["stage1"][h]["up_rate"]} for h in HS}).T
'''),
        md("{interp01}"),
    ]


def nb02() -> list:
    return [
        md("""# VOLTF 02: vol forecast models and calibration (H-VOLTF-1..6)

Models (per asset, monthly expanding refits, first forecast after 180 days): M0 EWMA 0.94 on the h-grid, M1 log-HAR,
M2 + diurnal Fourier and weekend terms, M3 HAR-RS-J-L (semivariances, jump, leverage), M4 + Garman-Klass; M5/M6 GARCH(1,1)-t and
GJR-GARCH-t (D8). P(UP): P0 base rate, P1 HAR(M2)-implied with a Student-t, P2 pooled calibrated logistic."""),
        code(SETUP),
        md("## 1. QLIKE and MSE(log) by horizon, model and segment (common sample)"),
        code(r'''
rows = []
for h in HS:
    for sg in SEGS:
        r = EV["stage1"][h][sg]
        rows.append({"h": h, "segment": sg, "n": r["n_common"], **{f"QLIKE {m}": v for m, v in r["qlike"].items()}})
pd.DataFrame(rows).set_index(["h", "segment"])
'''),
        code(r'''
rows = []
for h in HS:
    for sg in SEGS:
        r = EV["stage1"][h][sg]["dm"]
        for k in ("M2_vs_M0", "M3_vs_M2", "M4_vs_M3", "M2_vs_M1"):
            d = r[k]; rows.append({"h": h, "segment": sg, "pair": k, "QLIKE diff": d.get("diff"), "rel": d.get("rel"), "DM t (NW)": d.get("t"), "days": d.get("n_days")})
pd.DataFrame(rows).set_index(["pair", "h", "segment"]).sort_index()
'''),
        md("Negative diff = the first model is better. Diebold-Mariano on date-averaged loss differentials, Newey-West lag 7."),
        md("## 2. GARCH on returns vs log-HAR with diurnal terms (D8)"),
        code(r'''
rows = []
for h in HS:
    for sg in SEGS:
        g = EV["stage1"][h][sg]["garch_d8"]
        rows.append({"h": h, "segment": sg, **{f"QLIKE {k}": v for k, v in g["qlike"].items()}, "t M2 vs M5": g["M2_vs_M5"].get("t"), "t M2 vs M6": g["M2_vs_M6"].get("t")})
pd.DataFrame(rows).set_index(["h", "segment"])
'''),
        md("## 3. Mincer-Zarnowitz: log RV on log forecast (Driscoll-Kraay SE)"),
        code(r'''
rows = []
for h in HS:
    for sg in SEGS:
        for m, d in EV["stage1"][h][sg]["mz"].items():
            if d: rows.append({"h": h, "segment": sg, "model": m, "a": d["a"], "b": d["b"], "t(b-1)": d["t_b_minus_1"]})
pd.DataFrame(rows).pivot_table(index=["h", "segment"], columns="model", values="b")
'''),
        md("b < 1 means the forecasts are too dispersed (over-react); b close to 1 is efficient."),
        md("## 4. P(vol keeps rising): log loss, Brier, DM"),
        code(r'''
rows = []
for h in HS:
    for sg in SEGS:
        p = EV["stage1"][h][sg]["prob"]
        rows.append({"h": h, "segment": sg, "n": p["n"], "UP rate": p["up_rate"], **{f"logloss {k}": v for k, v in p["logloss"].items()},
                     **{f"Brier {k}": v for k, v in p["brier"].items()}, "t P2 vs P1": p["P2_vs_P1"].get("t"), "t P1 vs P0": p["P1_vs_P0"].get("t"),
                     "share P2>0.5": p["share_p2_gt_05"]})
pd.DataFrame(rows).set_index(["h", "segment"])
'''),
        md("## 5. Reliability curves (calibration)"),
        code(r'''
fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True, sharey=True)
for j, h in enumerate(HS):
    for i, sg in enumerate(SEGS):
        ax = axes[i, j]
        for k, c in (("P0", "#95a5a6"), ("P1", "#2980b9"), ("P2", "#c0392b")):
            b = EV["stage1"][h][sg]["prob"]["rel"][k].get("bins", [])
            if b: ax.plot([x["p_mean"] for x in b], [x["y_mean"] for x in b], "o-", ms=3, color=c, label=f"{k} ECE {EV['stage1'][h][sg]['prob']['rel'][k]['ece']:.3f}")
        ax.plot([0, 1], [0, 1], "k:", lw=.8); ax.set_title(f"{h} {sg}", fontsize=9); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
'''),
        md("{interp02}"),
    ]


def nb03() -> list:
    return [
        md("""# VOLTF 03: the moving-average family zoo (ungated, H-VOLTF-7/8)

105 rules per bar (9 MA families x {PMA, SLP, BND} x {10, 30, 100} + 2 crossovers per family + Donchian + TSMOM), walked
through the stop-aware trade layer (3.93 sigma stop, pegged entry 3.3 bp, taker exits 7.5 bp, funding). R per closed trade."""),
        code(SETUP),
        md("## 1. Pooled mean net R per trade by bar and mode"),
        code(r'''
rows = []
for f in FREQS:
    for sg in SEGS:
        g = EV["grid"][f].get(sg)
        if not g: continue
        for m in ("U", "G50", "A50", "Gmed", "Amed"):
            d = g[m]; rows.append({"bar": f, "segment": sg, "mode": m, "mean R": d["mean_r"], "lo95": d["lo95"], "hi95": d["hi95"], "trades": d["n"],
                                   "mean vsr": d["mean_vsr"], "stop share": d["stop_share"], "EW SR (ann)": d["ew_sr_ann"]})
T = pd.DataFrame(rows).set_index(["bar", "segment", "mode"]); T
'''),
        md("## 2. Mean R per rule (U, in-sample): family x form/lookback, by bar"),
        code(r'''
fig, axes = plt.subplots(1, 4, figsize=(16, 5), sharey=True)
for ax, f in zip(axes, FREQS):
    pr = EV["grid"][f]["llm_in_sample"]["per_rule"]
    fam = ["SMA", "EMA", "WMA", "HMA", "DEMA", "TEMA", "KAMA", "ZLEMA", "ALMA"]
    cols = [f"{fo}_{n}" for fo in ("PMA", "SLP", "BND") for n in (10, 30, 100)] + ["XO_10_30", "XO_30_100"]
    M = np.array([[pr[f"{a}_{c}"]["U"][0] for c in cols] for a in fam])
    im = ax.imshow(M, cmap="RdBu", vmin=-0.3, vmax=0.3, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=7); ax.set_yticks(range(9)); ax.set_yticklabels(fam); ax.set_title(f"{f} U mean R")
fig.colorbar(im, ax=axes, shrink=.7); plt.show()
'''),
        md("## 3. In-sample vs holdout mean R per rule (U): does the ranking carry over?"),
        code(r'''
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, f in zip(axes, FREQS):
    a, b = EV["grid"][f]["llm_in_sample"]["per_rule"], EV["grid"][f].get("clean_holdout", {}).get("per_rule", {})
    x = np.array([a[k]["U"][0] for k in a]); y = np.array([b.get(k, {"U": [np.nan]})["U"][0] for k in a])
    ax.scatter(x, y, s=10, color="#2c3e50"); ax.axhline(0, color="k", lw=.5); ax.axvline(0, color="k", lw=.5)
    ok = np.isfinite(x) & np.isfinite(y)
    from scipy.stats import spearmanr
    ax.set_title(f"{f}: Spearman {spearmanr(x[ok], y[ok]).statistic:+.2f}"); ax.set_xlabel("in-sample mean R"); ax.set_ylabel("holdout mean R")
plt.tight_layout(); plt.show()
'''),
        md("## 4. Breakdown by family, form, lookback and asset group (U, in-sample and holdout)"),
        code(r'''
rows = []
for f in FREQS:
    for sg in SEGS:
        bd = EV["grid"][f].get(sg, {}).get("breakdown", {})
        for key in ("family", "form", "n1", "group"):
            for v, d in bd.get(key, {}).items():
                rows.append({"bar": f, "segment": sg, "by": key, "value": v, "U mean R": d["U"]["mean_r"], "U n": d["U"]["n"], "G50 mean R": d["G50"]["mean_r"]})
B = pd.DataFrame(rows); B.pivot_table(index=["by", "value"], columns=["bar", "segment"], values="U mean R")
'''),
        md("{interp03}"),
    ]


def nb04() -> list:
    return [
        md("""# VOLTF 04: the gate (H-VOLTF-9..16)

Gate p = calibrated P(UP over h) at each rule-bar close. U = ungated, G50 = enter only if p > 0.5, A50 = only if p <= 0.5,
Gmed / Amed at the in-sample median. Primary test (H-VOLTF-9): inside the U stream, trades entered with p > 0.5 vs p <= 0.5."""),
        code(SETUP),
        md("## 1. Conditional split inside the ungated stream (H-VOLTF-9) and walk-level Sharpe (H-VOLTF-10)"),
        code(r'''
rows = []
for f in FREQS:
    for sg in SEGS:
        g = EV["grid"][f].get(sg)
        if not g: continue
        c, cm, s = g["cond_50"], g["cond_med"], g["sr_G50_vs_U"]
        rows.append({"bar": f, "segment": sg, "R(p>.5)": c["a"], "R(p<=.5)": c["b"], "diff": c["diff"], "t": c["t"], "n on": c["na"], "n off": c["nb"],
                     "diff (med)": cm["diff"], "t (med)": cm["t"], "SR G50": s["sr_a_ann"], "SR U": s["sr_b_ann"], "SR diff t": s["t"]})
pd.DataFrame(rows).set_index(["bar", "segment"])
'''),
        code(r'''
fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, sg in zip(axes, SEGS):
    x = np.arange(4); w = .25
    for k, (m, c) in enumerate((("U", "#7f8c8d"), ("G50", "#c0392b"), ("A50", "#2980b9"))):
        v = [EV["grid"][f].get(sg, {}).get(m, {}).get("mean_r", np.nan) for f in FREQS]
        lo = [EV["grid"][f].get(sg, {}).get(m, {}).get("lo95", np.nan) for f in FREQS]; hi = [EV["grid"][f].get(sg, {}).get(m, {}).get("hi95", np.nan) for f in FREQS]
        ax.bar(x + (k - 1) * w, v, w, color=c, label=m, yerr=[np.array(v) - np.array(lo), np.array(hi) - np.array(v)], capsize=2)
    ax.set_xticks(x); ax.set_xticklabels(FREQS); ax.axhline(0, color="k", lw=.6); ax.set_title(f"mean net R per trade, {sg}"); ax.legend()
plt.show()
'''),
        md("## 2. By MA family and asset group: does the gate help anywhere? (exploratory, not Holm-protected)"),
        code(r'''
rows = []
for f in FREQS:
    for sg in SEGS:
        bd = EV["grid"][f].get(sg, {}).get("breakdown", {})
        for key in ("family", "group"):
            for v, d in bd.get(key, {}).items():
                rows.append({"bar": f, "segment": sg, "by": key, "value": v, "cond diff": d["cond_50"]["diff"], "t": d["cond_50"]["t"]})
pd.DataFrame(rows).pivot_table(index=["by", "value"], columns=["bar", "segment"], values="t")
'''),
        md("t-statistics of R(p>0.5) - R(p<=0.5) in the U stream. With 11 families x 4 bars x 2 segments, |t| about 2 is expected by chance a few times."),
        md("## 3. TradFi perps (H-VOLTF-11, holdout-dominated)"),
        code(r'''
rows = []
for f, g in EV.get("grid_T", {}).items():
    for sg in SEGS:
        if sg in g:
            rows.append({"bar": f, "segment": sg, "days": g[sg]["days"], "U mean R": g[sg]["U"]["mean_r"], "U n": g[sg]["U"]["n"], "cond diff": g[sg]["cond_50"]["diff"], "t": g[sg]["cond_50"]["t"]})
pd.DataFrame(rows)
'''),
        md("## 4. Spec A (zoo_ew) and spec B (tsmom_30d) gated by P(vol up over 24 h) (H-VOLTF-12..14)"),
        code(r'''
rows = []
for sig in ("zoo_ew", "tsmom_30d"):
    for sg in SEGS:
        d = EV["spec"][sig].get(sg)
        if not d: continue
        rows.append({"spec": sig, "segment": sg, "U mean R": d["U"]["mean_r"], "U n": d["U"]["n"],
                     **{f"{m} - U": d["paired"][m]["diff"] for m in ("G50", "A50", "Gmed", "Amed", "H50")},
                     "t G50-U": d["paired"]["G50"]["t"], "cond diff": d["cond_50"]["diff"], "cond t": d["cond_50"]["t"],
                     "SR H50-U": d["sr_H50_vs_U"]["diff_ann"], "SPA p": d["paired"]["_spa"]["p"]})
pd.DataFrame(rows).set_index(["spec", "segment"])
'''),
        md("## 5. Buying vol without options: the long-gamma breakout bracket (H-VOLTF-15)"),
        code(r'''
rows = []
for sg in SEGS:
    d = EV["brk"][sg]
    for c, v in d["per_cfg"].items():
        rows.append({"segment": sg, "cfg": c, **{f"{m} mean R": v[m][0] for m in v}, **{f"{m} n": v[m][1] for m in ("U", "G50")}})
pd.DataFrame(rows).set_index(["cfg", "segment"]).sort_index()
'''),
        code(r'''
pd.DataFrame({sg: {"U": EV["brk"][sg]["U"]["mean_r"], "G50": EV["brk"][sg]["G50"]["mean_r"], "G50-U": EV["brk"][sg]["G50_vs_U"]["diff"], "t": EV["brk"][sg]["G50_vs_U"]["t"]} for sg in SEGS})
'''),
        md("## 6. Does a rising-vol forecast predict implied-vol changes? (DVOL diagnostic, H-VOLTF-16)"),
        code(r'''
pd.DataFrame([{"asset": a, "segment": sg, **d} for a, v in EV["dvol"].items() for sg, d in v.items()]).set_index(["asset", "segment"])
'''),
        md("{interp04}"),
    ]


def nb05() -> list:
    return [
        md("""# VOLTF 05: CPCV, PBO, deflated Sharpe, SPA, walk-forward and the robustness meta-filter (H-VOLTF-17..23)

Selection universe S = 420 L rule-bars x {U, G50} = 840 configs, daily entry-day R sums pooled over L. Purge + embargo E
days around every test block (E from the p99 in-sample holding time)."""),
        code(SETUP),
        code(r'''
va = EV["validation"]; print("K =", va["K"], " E =", va["E_days"], "days;  embargo inputs (p99 hold, days):", EV["embargo"])
'''),
        md("## 1. CPCV (N = 10, k = 2: 45 splits, 9 OOS paths) and purged 10-fold"),
        code(r'''
cp = va["cpcv"]
fig, ax = plt.subplots(figsize=(8, 3.5)); ax.bar(range(1, 10), cp["path_sr_ann"], color=["#27ae60" if x > 0 else "#c0392b" for x in cp["path_sr_ann"]])
ax.axhline(0, color="k", lw=.6); ax.set_xlabel("CPCV path"); ax.set_ylabel("annualised Sharpe of the selected configs"); ax.set_title(f"CPCV: median {cp['median']:+.2f}, {cp['n_pos']}/9 paths > 0"); plt.show()
print("configs picked across the 45 splits:", cp["pick_names"])
print("purged 10-fold OOS Sharpe (ann):", round(va["kfold"]["oos_sr_ann"], 3), " NW t:", round(va["kfold"]["t_nw"], 2))
'''),
        md("## 2. PBO (CSCV, 16 blocks) and the deflated Sharpe of the in-sample best"),
        code(r'''
b = va["best"]
pd.DataFrame({"PBO": [va["pbo"]["pbo"]], "median logit": [va["pbo"].get("median_logit")], "best config": [b["name"]], "best SR (ann)": [b["sr_ann"]],
              "DSR N=840": [b["dsr_840"]["dsr"]], "SR0 (ann) N=840": [b["dsr_840"]["sr0_ann"]], "DSR N=3202": [b["dsr_3202"]["dsr"]],
              "holdout SR (ann)": [b["holdout_sr_ann"]], "holdout p": [b["holdout_p_gt0"]]}).T
'''),
        md("## 3. White Reality Check / Hansen SPA: does any gated rule beat its own ungated version?"),
        code(r'''
sp = va["spa"]
print({k: sp[k] for k in ("p_rc", "p_spa", "best_name", "best_t", "K")}); print("Romano-Wolf top:", sp["p_rw_top"]); print("holdout of the SPA-best:", sp["holdout_best"], " holdout SPA:", sp["holdout_spa"])
'''),
        md("## 4. Anchored walk-forward (select on 2022-10..Y-1, trade year Y)"),
        code(r'''
wf = va["wf"]; meta = E.s_matrix()["cols"]
print("picks:", [(y, meta[k]) for y, k in wf["picks"]]); print("OOS SR (ann):", round(wf["oos_sr_ann"], 3), " t:", round(wf["t"], 2), " vs EW:", wf["vs_ew"])
print("holdout pick:", meta[wf["holdout_pick"]], " holdout SR:", round(wf["holdout_sr_ann"], 3))
'''),
        md("## 5. Robustness over time as a filter (meta-filter)"),
        code(r'''
mf = va["meta_filter"]
M = pd.DataFrame(mf["months"]); M["month"] = pd.to_datetime([f"{m // 12}-{m % 12 + 1:02d}-01" for m in M["month"]])
fig, ax = plt.subplots(); ax.plot(M["month"], M["eligible"], "o-", color="#2c3e50"); ax.set_ylabel("eligible configs (of 840)"); ax.axvline(V.CUTOFF, color="#c0392b", ls="--")
ax.set_title("configs passing the trailing-12-month robustness bar"); plt.show()
pd.DataFrame({sg: {k: v for k, v in mf[sg].items() if k != "paired"} | {"paired diff (ann)": mf[sg]["paired"]["diff_ann"], "paired t": mf[sg]["paired"]["t"]} for sg in SEGS if sg in mf})
'''),
        md("## 6. Parameter stability across years"),
        code(r'''
st = va["stability"]; print({k: v for k, v in st.items() if k != "winners_sample"}); pd.Series(st["winners_sample"])
'''),
        md("## 7. Exploratory (post hoc): the same machinery on the 4 h configs only, and the trade-count controls"),
        code(r'''
X = json.loads((OUT / "explore.json").read_text()); s4 = X["s4"]
print("4h-only: K", s4["K"], "| CPCV median", round(s4["cpcv"]["median"], 2), s4["cpcv"]["n_pos"], "/9 | PBO", round(s4["pbo"]["pbo"], 2),
      "| best", s4["best"], round(s4["best_sr_ann"], 2), "| DSR N=210", round(s4["dsr_210"]["dsr"], 3), "| SPA G50-U p", s4["spa_G50_minus_U"]["p_spa"],
      "| WF OOS SR", round(s4["wf"]["oos_sr_ann"], 2), "vs EW", round(s4["wf"]["vs_ew"]["sr_b_ann"], 2))
pd.DataFrame({sg: {"filtered SR": d["sr_filtered_ann"], "all SR": d["sr_all_ann"], "random p": d["p_random"], "trade share": d["trade_share"]} for sg, d in s4["meta_filter"].items()})
'''),
        code(r'''
rows = []
for f, d in X["ctrl"].items():
    for sg, v in d.items():
        rows.append({"bar": f, "segment": sg, "SR A50-U": v["sr_A50_vs_U"]["diff_ann"], "SR G50-A50": v["sr_G50_vs_A50"]["diff_ann"], "t": v["sr_G50_vs_A50"]["t"],
                     "mean R G50-A50": v["mean_G50_vs_A50"]["diff"], "t mean": v["mean_G50_vs_A50"]["t"]})
print("sigma_bar by gate state (BTC 5m):", X["sigma_by_gate_btc5m"]); pd.DataFrame(rows).set_index(["bar", "segment"])
'''),
        md("{interp05}"),
    ]


def nb06() -> list:
    return [
        md("# VOLTF 06: synthesis"),
        code(SETUP),
        md("## Registered verdicts (H-VOLTF-1..23)"),
        code(r'''
reg = __import__("yaml").safe_load((V.ROOT / "research/hypotheses_pending/VOLTF.yaml").read_text(encoding="utf-8"))
vv = verdicts(EV)
pd.DataFrame([{"id": k, "title": reg[k]["title"][:90], **d["v"]} for k, d in vv.items()]).set_index("id")
'''),
        md("## The gate in one picture: conditional difference R(p>0.5) - R(p<=0.5), all bars and the sleeves"),
        code(r'''
labs, vals, err, col = [], [], [], []
for f in FREQS:
    for sg in SEGS:
        c = EV["grid"][f][sg]["cond_50"]; labs.append(f"grid {f} {sg[:4]}"); vals.append(c["diff"]); err.append(1.96 * c["se"]); col.append(SEGC[sg])
for sig in ("zoo_ew", "tsmom_30d"):
    for sg in SEGS:
        c = EV["spec"][sig][sg]["cond_50"]; labs.append(f"{sig} {sg[:4]}"); vals.append(c["diff"]); err.append(1.96 * c["se"]); col.append(SEGC[sg])
fig, ax = plt.subplots(figsize=(10, 5)); y = np.arange(len(labs))
ax.barh(y, vals, xerr=err, color=col, capsize=2); ax.set_yticks(y); ax.set_yticklabels(labs, fontsize=8); ax.axvline(0, color="k", lw=.6)
ax.set_xlabel("mean net R difference (95% day-bootstrap CI)"); ax.invert_yaxis(); plt.show()
'''),
        md("{interp06}"),
    ]


BUILD = {"01_data_and_rv": nb01, "02_vol_forecasts_calibration": nb02, "03_ma_family_zoo": nb03, "04_gating": nb04,
         "05_cpcv_pbo_robustness": nb05, "06_synthesis": nb06}


def build(only: list[str] | None = None, execute: bool = True) -> None:
    NB.mkdir(parents=True, exist_ok=True)
    ip = NB / "_interpretation.json"
    interp = json.loads(ip.read_text(encoding="utf-8")) if ip.is_file() else {}
    for name, fn in BUILD.items():
        if only and name[:2] not in only:
            continue
        cells = fn()
        key = f"interp{name[:2]}"
        for c in cells:
            if c.cell_type == "markdown" and "{" + key + "}" in c.source:
                c.source = c.source.replace("{" + key + "}", interp.get(key, "(interpretation pending)"))
        nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
        if execute:
            ExecutePreprocessor(timeout=1200, kernel_name="python3", startup_timeout=300).preprocess(nb, {"metadata": {"path": str(ROOT)}})
        nbf.write(nb, NB / f"{name}.ipynb")
        print("wrote", name, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-exec", action="store_true")
    a = ap.parse_args(argv)
    build(a.only, not a.no_exec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
