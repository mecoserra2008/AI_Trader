"""Build and execute the WKMMX research notebooks (research/notebooks/wkmm/09..12) from precomputed artefacts.

    uv run python -m ai_trader.research.wkmmx_notebooks [--only 09 10 ...] [--no-exec]

Interpretation cells come from research/notebooks/wkmm/_interpretation_wkmmx.json (written after the results were read).
Style and set-up follow wkmmf_notebooks (01..06); 07/08 belong to the parallel agent WKMMQ.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "research" / "notebooks" / "wkmm"

SETUP = r'''
import ai_trader  # first: opts the kernel out of Windows power throttling under the governor
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from ai_trader.research import wkmm_study as ws
ROOT = ws.ROOT
WK = ROOT / "data/research/wkmm"; WF = ROOT / "data/research/wkmmf"; WX = ROOT / "data/research/wkmmx"; XT = WX / "tables"
plt.rcParams.update({"figure.dpi": 72, "figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 70)
CLS = ["us_stock", "etf", "asia_equity", "oil", "metal", "fx"]
COL = dict(zip(CLS, ["#3b6ea8", "#6aa84f", "#e69138", "#7f6000", "#b7950b", "#76a5af"]))
SEGC = {"llm_in_sample": "#999999", "clean_holdout": "#c0392b"}
SEGS = ["llm_in_sample", "clean_holdout"]
EV = json.loads((WX / "eval.json").read_text())
def seg(f): return "llm_in_sample" if pd.Timestamp(f).date() < pd.Timestamp("2026-07-01").date() else "clean_holdout"
def vt(ids):
    rows = []
    for h in ids:
        a, b = EV["seg"]["llm_in_sample"][h], EV["seg"]["clean_holdout"][h]
        def val(d):
            for k in ("coef", "mean", "slope", "diff"):
                if d.get(k) is not None:
                    return d[k]
        rows.append({"id": h, "in-sample est": val(a), "in-sample t": a.get("t"), "in-sample p": a.get("p_one"),
                     "in-sample": a["verdict"], "holdout est": val(b), "holdout t": b.get("t"), "holdout p": b.get("p_one"),
                     "holdout Holm p": b.get("p_holm"), "holdout": b["verdict"], "overall": EV["overall"][h]})
    return pd.DataFrame(rows).set_index("id")
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def nb09() -> list:
    return [
        md("""
# 09 · Cross-asset fair value

**Question.** WKMM/WKMMF showed that a weekend quoter on Bybit TradFi perps is adversely selected (-1 to -5 bp per fill at
15 minutes). Is part of that adverse selection information that is *visible on another book* while the perp is quoted?
BTC and ETH trade with deep books all weekend; SOXL is three times SOXX; XAU, XAUT and PAXG are the same gold. If the thin
leg updates late, a quoter centred on its own mid is picked off, and a quoter centred on a cross-asset fair value is not.

**Design (registered before any number, H-WKMMX-1..6, research/hypotheses_pending/WKMMX.yaml):**
- Links target ← leader(s) in three groups: *crypto* (COIN, MSTR, IBIT, HOOD, MARA ← BTC; BMNR ← ETH; CONL ← COIN),
  *etf* (SOXL/SOXS ← SOXX; SOXX ← NVDA/AVGO/MU/TSM; NVDL ← NVDA; MUU ← MU; MSFU ← MSFT; QQQ ← 8 megacaps;
  TQQQ/SQQQ ← QQQ; EWY ← SK hynix + Samsung), *metals_oil* (XAU ← XAUT + PAXG; XAUT, PAXG, XAG ← XAU; CL ↔ BZ).
- β: OLS of 15-minute log returns over the previous ≤ 4 weekends (point-in-time). Leader composite x_L = Σ β_k log P_k.
- Spreads as log ratios. Own deviation o_t = x_A − mean(x_A over t−59..t); leader deviation l_t likewise;
  ECM deviation e_t = o_t − l_t; fair value FV_t = x_A − e_t.
- (a) y15 = (x_A(t+15) − x_A(t))/σ on l/σ **and** o/σ: the own term soaks up bounce and own reversion, so b_l is the
  cross-asset part only. SE clustered by weekend.
- (b) Book D re-centred: DF (centre = FV), DS (half-way), DL (shift by the leader's unabsorbed move); clipped at ±4σ;
  in-sample choice F*; compared with D on the same linked sub-book.
"""),
        code(SETUP),
        md("## 1. Links and coverage\nOne row per link: weekends with a usable β (≥ 2 previous weekends), median Σβ, the share of "
           "minutes in which each leg prints a new price, and the share of link-weekends whose 5-minute log spread is stationary "
           "by both ADF (reject unit root, 5%) and KPSS (do not reject stationarity, 5%)."),
        code(r'''
lt = pd.read_parquet(XT / "links.parquet")
cols = ["group", "link", "weekends", "beta_sum", "active_target", "active_leader", "adf_rej", "kpss_ok", "adf_and_kpss"]
for s_ in SEGS:
    print(s_); display(lt[lt.segment == s_][cols].sort_values(["group", "link"]).set_index("link").round(2))
'''),
        md("## 2. Lead-lag at one minute\nCorrelation of the target's 1-minute log return at *t* with the leader composite's return at "
           "*t − k*. A peak at **k > 0** means the leader moves first. Pooled over link-weekends within each segment."),
        code(r'''
xg = pd.read_parquet(XT / "xcorr.parquet")
lks = sorted(xg.link.unique()); n = len(lks); ncol = 6; nrow = int(np.ceil(n / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(16, 2.4 * nrow), sharex=True); axs = axs.ravel()
for a, lk in zip(axs, lks):
    for s_, g in xg[xg.link == lk].groupby("segment"):
        a.plot(g.k, g["corr"], "o-", ms=3, color=SEGC[s_], label=s_)
    a.axvline(0, color="k", lw=.5); a.set_title(lk, fontsize=8)
for a in axs[n:]: a.axis("off")
axs[0].legend(fontsize=6); fig.suptitle("corr(r_target(t), r_leader(t-k)) by k (minutes); k > 0 = leader leads"); plt.tight_layout(); plt.show()
'''),
        code(r'''
t = lt.pivot_table(index=["group", "link"], columns="segment", values=["corr_k0", "corr_lead1", "corr_lag1", "peak_k"]).round(3)
t
'''),
        md("## 3. Hayashi-Yoshida lead-lag on ticks\nFor pairs where both legs are in the trade archive (28 symbols), the HY "
           "correlation handles asynchronous prints without sampling to a grid. B's clock is shifted by θ seconds; a peak at "
           "**θ > 0** means B leads A. Up to 12 weekends per pair, spread over both segments (descriptive)."),
        code(r'''
hy = pd.read_parquet(XT / "hy.parquet")
prs = sorted(hy.pair.unique())
fig, axs = plt.subplots(2, 5, figsize=(16, 5.5), sharex=True); axs = axs.ravel()
for a, pr in zip(axs, prs):
    for s_, g in hy[hy.pair == pr].groupby("segment"):
        a.plot(g.lag_s, g.hy, "o-", ms=3, color=SEGC[s_], label=s_)
    a.axvline(0, color="k", lw=.5); a.set_xscale("symlog", linthresh=1); a.set_title(pr + "  (A~B)", fontsize=9)
for a in axs[len(prs):]: a.axis("off")
axs[0].legend(fontsize=7); fig.suptitle("Hayashi-Yoshida correlation vs lag θ (s); θ > 0: B leads A"); plt.tight_layout(); plt.show()
pk = hy.loc[hy.groupby(["segment", "pair"]).hy.idxmax()].pivot(index="pair", columns="segment", values="lag_s")
pk.columns = [f"peak θ {c}" for c in pk.columns]; pk
'''),
        md("## 4. Granger, ECM speeds and Gonzalo-Granger shares\nPer link: the lag-1 coefficient of the *other* leg in a 5-lag "
           "regression (t, clustered by weekend) in each direction, and the ECM adjustment speeds α of each leg to e_{t−1}. "
           "The GG component share of the target is α_L/(α_L − α_A): near 0 means the target does all the adjusting (the "
           "leader discovers the price), near 1 the opposite."),
        code(r'''
c = ["granger_ra_lag1_t", "granger_rl_lag1_t", "alpha_A", "alpha_A_t", "alpha_L", "alpha_L_t", "gg_share_A"]
lt.pivot_table(index=["group", "link"], columns="segment", values=c).round(2)
'''),
        md("## 5. What a fair-value deviation looks like\nOne holdout weekend, COIN against BTC: the own log price, the fair value "
           "FV = x_A − e (both relative to the W_q start) and the ECM deviation e in σ units."),
        code(r'''
from ai_trader.research import wkmmx_common as xc, wkmmx_fv as fv
c = xc.ctx()
fri = [f for f in c["frs"] if seg(f) == "clean_holdout"][-3]
hist = {f: xc.closes(f, ["COINUSDT", "BTCUSDT"]) for f in c["frs"] if f <= fri}
beta = fv.beta_for(fri, "COINUSDT", ("BTCUSDT",), hist, c["frs"])
h = hist[fri]; f_ = fv.link_features(h["COINUSDT"], [h["BTCUSDT"]], beta); sig = c["sig"][("COINUSDT", fri)]
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax[0].plot((f_["xa"] - f_["xa"][0]) * 1e4, lw=.8, label="COIN perp (bp from W_q start)")
ax[0].plot((f_["xa"] - f_["e"] - f_["xa"][0]) * 1e4, lw=.8, label="fair value from BTC")
ax[0].legend(); ax[0].set_title(f"{fri} weekend, beta = {beta[0]:.2f}")
ax[1].plot(f_["e"] / sig, lw=.6, color="#c0392b"); ax[1].axhline(0, color="k", lw=.5); ax[1].set_ylabel("e / sigma"); ax[1].set_xlabel("W_q minute")
plt.tight_layout(); plt.show()
'''),
        md("## 6. Does the leader's unabsorbed move predict the target? (H-WKMMX-1..3)\nBinned view first (deciles of l/σ, "
           "in-sample edges): mean 15-minute target move (σ units) and the leader's own next-15-minute move. Then the "
           "registered regressions."),
        code(r'''
b = pd.read_parquet(XT / "fv_bins.parquet")
fig, axs = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, (g_, d) in zip(axs, b.groupby("group")):
    for s_, q in d.groupby("segment"):
        a.plot(q.l, q.y15, "o-", color=SEGC[s_], label=f"target y15, {s_}")
        a.plot(q.l, q.yl15, "x--", color=SEGC[s_], alpha=.6, label=f"leader next 15 m, {s_}")
    a.axhline(0, color="k", lw=.5); a.axvline(0, color="k", lw=.5); a.set_title(g_); a.set_xlabel("l / sigma (decile mean)")
axs[0].set_ylabel("mean move / sigma"); axs[0].legend(fontsize=7); plt.tight_layout(); plt.show()
'''),
        code(r'''
rows = []
for h in ("H-WKMMX-1", "H-WKMMX-2", "H-WKMMX-3"):
    for s_ in SEGS:
        d = EV["seg"][s_][h]
        rows.append({"id": h, "segment": s_, "b_l (15 m)": d["coef"], "t": d["t"], "b_o": d["b_o"], "t_o": d["t_o"],
                     "b_l 1 m": d["h1"]["b_l"], "t 1 m": d["h1"]["t"], "b_l 5 m": d["h5"]["b_l"], "t 5 m": d["h5"]["t"],
                     "b_l alone": d["l_only"]["b_l"], "minutes": d["n"], "weekends": d["g"], "p": d["p_one"], "Holm p": d["p_holm"], "verdict": d["verdict"]})
pd.DataFrame(rows).round(4)
'''),
        code(r'''
lt.pivot_table(index=["group", "link"], columns="segment", values=["b_l15", "t_l15", "b_l1", "t_l1", "b_o15"]).round(3)
'''),
        md("## 7. Quoting around the fair value (H-WKMMX-4..6)\nSame linked sub-book each weekend, frozen WKMM fill model "
           "(trade-through by a tick, post-only, 1 lot, caps), D's calibrated depths."),
        code(r'''
print("in-sample selection:", EV["fv_sel"])
rt = pd.read_parquet(XT / "replay_table.parquet")
cols = ["book", "segment", "net_symwk", "nw_t", "book_usd_wk", "pct_wk_pos", "fills_symwk", "mk1", "mk15", "mk60", "net_bp_fill"]
rt[rt.section.str.startswith("fair")][cols].round(3)
'''),
        code(r'''
fg = pd.read_parquet(XT / "fv_groups.parquet")
fg.pivot_table(index=["group", "book"], columns="segment", values=["net_symwk", "mk15", "fills_symwk"]).round(3)
'''),
        code(r'''
rep = pd.read_parquet(WX / "fv_rep.parquet"); rep["fri"] = pd.to_datetime(rep.fri).dt.date
wk = rep.groupby(["fri", "strat"]).net.mean().unstack()
fs = EV["fv_sel"]["chosen"]
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
d = (wk[fs] - wk["D"])
ax[0].bar(range(len(d)), d.values, color=[SEGC[seg(f)] for f in d.index]); ax[0].axhline(0, color="k", lw=.5)
ax[0].set_title(f"{fs} - D per weekend (USD per symbol-weekend; grey = in-sample)"); ax[0].set_xticks([])
fl = pd.read_parquet(WX / "fv_fills.parquet")
m = fl.groupby(["segment", "strat"]).mk15.mean().unstack(0)[SEGS]
m.plot.bar(ax=ax[1], color=[SEGC[s_] for s_ in SEGS]); ax[1].axhline(0, color="k", lw=.5); ax[1].set_title("mk15 per fill (bp)")
plt.tight_layout(); plt.show()
vt(["H-WKMMX-1", "H-WKMMX-2", "H-WKMMX-3", "H-WKMMX-4", "H-WKMMX-5", "H-WKMMX-6"]).round(4)
'''),
        md("_Interpretation_\n\n{interp09}"),
    ]


def nb10() -> list:
    return [
        md("""
# 10 · Fourier / cycle skew (IMC idea)

**Source.** The IMC Prosperity 4 market maker for ACO (C:\\Users\\Asus\\Documents\\IMC_Challenge_2, paper
`imc_prosperity4_paper.tex`, read only) had a *Fourier phase skew*: "fit sine wave to 500-tick window every 100 ticks across
candidate periods {200, 250, …, 600}; normalise slope to [−1, 1] and scale by w_Fourier = 0.8", added to an OBI skew,
quotes FV ± 2 − skew. The implementation itself is not in that repository; only the paper describes it.

**Adaptation (registered, H-WKMMX-7/8).** Every 15 minutes the trailing W one-minute log closes are fitted with
[1, u, cos 2πu/P, sin 2πu/P] for P ∈ {20, 30, 45, 60, 90, 120} minutes (the linear term detrends); the period with the
largest explained sum of squares is kept and extrapolated until the next refit; s_t = normalised slope ∈ [−1, 1].
Book D's centre is shifted by + w·s_t·σ (towards the predicted leg). Six configurations (W ∈ {120, 240} × w ∈ {0.5, 1, 2});
the in-sample best is read once on the holdout.

**Prior.** Low. WKMM found 5-to-60-minute mean reversion (VR 0.69), not a cycle, and a fitted sinusoid on a random walk
always finds *some* period.
"""),
        code(SETUP),
        md("## 1. What the fit does on one book\nA holdout weekend, NVDA: log price, the sinusoid fitted at three refit "
           "minutes and extrapolated for 15 minutes, and s_t."),
        code(r'''
from ai_trader.research import wkmmx_common as xc, wkmmx_fourier as xf
c = xc.ctx(); fri = [f for f in c["frs"] if seg(f) == "clean_holdout"][-2]
bk = xc.book(c, fri); j = bk.syms.index("NVDAUSDT") if "NVDAUSDT" in bk.syms else 0
s, per = xf.fourier_slope(bk.C[:, [j]], 240)
x = np.log(bk.C[:, j]); W = 240
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax[0].plot((x - x[0]) * 1e4, lw=.7, color="k", label=f"{bk.syms[j]} (bp)")
for t0 in (600, 1200, 1800):
    u = np.arange(W); P = per[t0, 0]; w = 2 * np.pi / P
    X = np.column_stack([np.ones(W), u, np.cos(w * u), np.sin(w * u)]); y = x[t0 - W + 1:t0 + 1]
    b = np.linalg.lstsq(X, y, rcond=None)[0]; uu = np.arange(W + 15)
    Xf = np.column_stack([np.ones(len(uu)), uu, np.cos(w * uu), np.sin(w * uu)])
    ax[0].plot(np.arange(t0 - W + 1, t0 + 16), (Xf @ b - x[0]) * 1e4, lw=1.2, label=f"fit at {t0}, P = {P:.0f} m")
ax[0].legend(fontsize=7); ax[1].plot(s[:, 0], lw=.6); ax[1].set_ylabel("s_t"); ax[1].set_xlabel("W_q minute")
plt.tight_layout(); plt.show()
pd.Series(per[~np.isnan(per[:, 0]), 0]).value_counts(normalize=True).sort_index().rename("share of minutes by chosen period")
'''),
        md("## 2. Does the phase predict the next 15 minutes? (H-WKMMX-7)\nAll 97 books, every W_q minute, W = 240: mean "
           "y15 (σ units) by bin of s_t, and the pooled regression (SE clustered by weekend; sufficient statistics per weekend)."),
        code(r'''
b = pd.read_parquet(WX / "four_bins.parquet")
fig, ax = plt.subplots(figsize=(9, 4))
for s_, g in b.groupby("segment"):
    g = g.sort_values("bin"); xx = -1 + (g.bin + .5) * .2
    ax.errorbar(xx, g.mean_y15, yerr=1.96 * g.se, fmt="o-", color=SEGC[s_], label=s_, capsize=2)
ax.axhline(0, color="k", lw=.5); ax.set_xlabel("s_t bin"); ax.set_ylabel("mean y15 / sigma (95% CI, iid)"); ax.legend(); plt.show()
rows = []
for s_ in SEGS:
    d = EV["seg"][s_]["H-WKMMX-7"]
    rows.append({"segment": s_, "slope": d["slope"], "t": d["t"], "minutes": d["n"], "weekends": d["g"], "p": d["p_one"], "Holm p": d["p_holm"], "verdict": d["verdict"],
                 **{f"slope {k}": v["slope"] for k, v in d["by_class"].items()}})
pd.DataFrame(rows).round(4)
'''),
        md("## 3. Fourier-skewed books (H-WKMMX-8)"),
        code(r'''
print("in-sample selection:", EV["four_sel"])
rt = pd.read_parquet(XT / "replay_table.parquet")
cols = ["book", "segment", "net_symwk", "nw_t", "book_usd_wk", "pct_wk_pos", "fills_symwk", "mk1", "mk15", "mk60", "net_bp_fill"]
rt[rt.section.str.startswith("Fourier")][cols].sort_values(["segment", "book"]).round(3)
'''),
        code(r'''
rep = pd.read_parquet(WX / "four_rep.parquet"); rep["fri"] = pd.to_datetime(rep.fri).dt.date
ch = EV["four_sel"]["chosen"]
sc = rep.groupby(["segment", "strat"]).net.mean().unstack(0)[SEGS]
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sc.plot.barh(ax=ax[0], color=[SEGC[s_] for s_ in SEGS]); ax[0].axvline(0, color="k", lw=.5); ax[0].set_title("net USD per symbol-weekend")
wk = rep.groupby(["fri", "strat"]).net.mean().unstack(); d = wk[ch] - wk["D"]
ax[1].bar(range(len(d)), d.values, color=[SEGC[seg(f)] for f in d.index]); ax[1].axhline(0, color="k", lw=.5)
ax[1].set_title(f"{ch} - D per weekend"); ax[1].set_xticks([]); plt.tight_layout(); plt.show()
'''),
        code(r'''
fl = pd.read_parquet(WX / "four_fills.parquet")
f = fl[fl.strat == ch].copy(); f["al"] = f.side * f.s_at          # > 0: the fill is on the side the cycle predicts
f["b"] = pd.cut(f.al, [-1.01, -.5, 0, .5, 1.01])
f.groupby(["segment", "b"]).mk15.agg(["mean", "count"]).unstack(0).round(2)
'''),
        code(r'''
vt(["H-WKMMX-7", "H-WKMMX-8"]).round(4)
'''),
        md("_Interpretation_\n\n{interp10}"),
    ]


def nb11() -> list:
    return [
        md("""
# 11 · Order-level flow and the VPIN design space

WKMMF used Bybit's trade archive, which has one row per **fill**: a taker market order that walks three makers prints three
rows with the same timestamp and side. That inflated the trade-sign ACF (0.72 at lag 1) and made trade counts and sizes
fill-level quantities. Here one row = one **taker order**: consecutive rows with identical timestamp (0.1 ms) and side.

Then (registered, H-WKMMX-9..12):
- the order-level sign ACF (order splitting / herding across orders) and the order-size signature;
- VPIN on a 2 × 2 grid of bucket size (1 or 5 minutes of average weekend volume) × window (10 or 50 buckets). USD-weighted
  VPIN is the same at fill and order level, because every fill carries its order's side; the (5 min, 50) cell reproduces
  WKMMF's vpin50_pct (corr 0.99999997). The design with the most negative in-sample slope is read on the holdout;
- order-level toxicity measures beyond local Hurst: adverse large-order imbalance and adverse order-count imbalance, each
  with H_local in the regression (as WKMMF did for TFI and VPIN).
"""),
        code(SETUP),
        md("## 1. What an order looks like"),
        code(r'''
from ai_trader.research import wkmmx_orders as xo, wkmmf_ticks as wt
f = sorted((wt.TICKS / "NVDAUSDT").glob("*.parquet"))[-1]
tk = pd.read_parquet(f); od = xo.rebuild(tk)
print(f"{f.stem}: {len(tk):,} fills -> {len(od):,} taker orders ({len(tk)/len(od):.2f} fills per order)")
display(tk.head(12)); display(od.head(6))
'''),
        code(r'''
sw = pd.read_parquet(WX / "orders_symwk.parquet")
s = sw.groupby(["aclass", "symbol"]).agg(weekends=("fri", "nunique"), orders_wk=("n_orders", "median"), fills_per_order=("fills_per_order", "mean"),
        single_fill=("single_fill_share", "mean"), med_usd=("order_usd_med", "median"), p90_usd=("order_usd_p90", "median"),
        p99_usd=("order_usd_p99", "median"), share_10k=("usd_share_10k", "mean"), share_large=("usd_share_large", "mean"),
        modal_size=("modal_size_share", "mean"), acf_logsize1=("acf_logsize1", "mean"))
s.round(3)
'''),
        md("## 2. Sign autocorrelation: fills vs orders (H-WKMMX-9)"),
        code(r'''
lags = [1, 2, 5, 10, 20, 50]
fig, axs = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
for a, lvl in zip(axs, ("fill", "order")):
    for c_, g in sw.groupby("aclass"):
        a.plot(lags, [g[f"{lvl}_lag{k}"].mean() for k in lags], "o-", label=c_)
    a.set_xscale("log"); a.set_title(f"{lvl}-level sign ACF (W_q, mean over symbol-weekends)"); a.set_xlabel("lag (trades)")
axs[0].legend(fontsize=7); plt.tight_layout(); plt.show()
vt(["H-WKMMX-9"]).round(4)
'''),
        md("## 3. VPIN design grid (H-WKMMX-10)\nSlope of D's 15-minute fill markout on each design's percentile, tick-subset fills, "
           "SE clustered by weekend; also with H_local in the regression."),
        code(r'''
print("in-sample selection:", EV["vpin_sel"])
g = pd.read_parquet(XT / "vpin_grid.parquet")
g.pivot_table(index="design", columns="segment", values=["slope", "t", "slope_given_H", "t_given_H"]).round(3)
'''),
        code(r'''
bt = pd.read_parquet(XT / "order_buckets.parquet")
cols = bt["filter"].unique()
fig, axs = plt.subplots(1, len(cols), figsize=(4 * len(cols), 4), sharey=True)
for a, c_ in zip(axs, cols):
    for s_, q in bt[bt["filter"] == c_].groupby("segment"):
        off = -.15 if s_ == "llm_in_sample" else .15
        a.errorbar(q.bucket + off, q.mk15, yerr=1.96 * q.se, fmt="o", color=SEGC[s_], label=s_, capsize=2)
    a.axhline(0, color="k", lw=.5); a.set_title(c_); a.set_xlabel("quintile (in-sample edges)")
axs[0].set_ylabel("mk15 bp per fill (95% CI, weekend-clustered)"); axs[0].legend(fontsize=7); plt.tight_layout(); plt.show()
'''),
        md("## 4. Order-level toxicity beyond local Hurst (H-WKMMX-11/12)"),
        code(r'''
rows = []
for h in ("H-WKMMX-10", "H-WKMMX-11", "H-WKMMX-12"):
    for s_ in SEGS:
        d = EV["seg"][s_][h]
        rows.append({"id": h, "segment": s_, "feature": d.get("filter", d.get("design")), "coef": d["coef"], "t": d["t"],
                     "H coef": d.get("H_coef"), "H t": d.get("H_t"), "without H": (d.get("without_H") or {}).get("coef"),
                     "fills": d["n"], "weekends": d["g"], "p": d["p_one"], "Holm p": d["p_holm"], "verdict": d["verdict"]})
pd.DataFrame(rows).round(4)
'''),
        md("_Interpretation_\n\n{interp11}"),
    ]


def nb12() -> list:
    return [
        md("""
# 12 · Per-class models and synthesis

WKMM found the Hurst relation strong in US stocks and absent in metals, and WKMMF noted that 82% of the in-sample
tick-subset fills were metals and oil. A gate tuned on pooled data is therefore mostly tuned on gold and oil. Here every
class gets its own gate (registered, H-WKMMX-13..18): none, H_local, BVC-VPIN or EWMA-vol ratio, at the class's in-sample
q 0.5 or 0.7, chosen by in-sample net over the class's books; classes with fewer than 3 in-sample weekends get no gate.
The class split of the H_local slope itself was already shown in WKMM, so it is repeated here as context, not as evidence.
"""),
        code(SETUP),
        md("## 1. Who fills, by class and segment"),
        code(r'''
cf = pd.read_parquet(WX / "class_fills.parquet")
t = cf[cf.strat == "D"].groupby(["segment", "cls"]).size().unstack(0)[SEGS]
display((t / t.sum()).round(3).rename(columns=lambda c: c + " share of D fills"))
cr = pd.read_parquet(WX / "class_rep.parquet")
cr[cr.strat == "D"].groupby(["cls", "segment"]).agg(books=("symbol", "nunique"), weekends=("fri", "nunique"), symwk=("net", "size")).unstack().fillna(0).astype(int)
'''),
        md("## 2. In-sample selection per class\nMean net USD per symbol-weekend of each candidate gate over the class's books "
           "(in-sample), and the chosen gate."),
        code(r'''
sel = EV["class_sel"]
s = pd.DataFrame(sel["scores"]).T
fig, ax = plt.subplots(figsize=(10, 3.5))
im = ax.imshow(s.values.astype(float), cmap="RdYlGn", aspect="auto", vmin=-.25, vmax=.25)
ax.set_xticks(range(s.shape[1])); ax.set_xticklabels(s.columns, rotation=30); ax.set_yticks(range(s.shape[0])); ax.set_yticklabels(s.index)
for i in range(s.shape[0]):
    for j in range(s.shape[1]):
        v = s.values[i, j]
        if np.isfinite(v): ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7)
plt.colorbar(im); ax.set_title("in-sample net per symbol-weekend by class x candidate"); plt.show()
pd.DataFrame({"chosen": sel["chosen"], "in-sample weekends": {k: v["in_sample_weekends"] for k, v in sel["thresholds"].items()}})
'''),
        md("## 3. Class table: D, per-class gate DPC, pooled Hurst gate DH, fair-value books"),
        code(r'''
ct = pd.read_parquet(XT / "class_table.parquet")
ct.set_index(["cls", "segment"]).round(3)
'''),
        code(r'''
fig, axs = plt.subplots(1, 2, figsize=(14, 4), sharey=True)
for a, s_ in zip(axs, SEGS):
    q = ct[ct.segment == s_].set_index("cls")[["D_net", "DPC_net", "DH_net"]]
    q.plot.bar(ax=a); a.axhline(0, color="k", lw=.5); a.set_title(s_); a.set_ylabel("net USD per symbol-weekend")
plt.tight_layout(); plt.show()
vt([f"H-WKMMX-{i}" for i in range(13, 19)]).round(4)
'''),
        md("## 4. Synthesis: every WKMMX verdict and book"),
        code(r'''
import yaml
reg = yaml.safe_load((ROOT / "research/hypotheses.yaml").read_text(encoding="utf-8"))["hypotheses"]
v = vt([f"H-WKMMX-{i}" for i in range(1, 19)]); v.insert(0, "claim", [reg[h]["title"] for h in v.index]); v.round(4)
'''),
        code(r'''
rt = pd.read_parquet(XT / "replay_table.parquet")
r = rt[rt.segment == "clean_holdout"].copy(); r["se"] = (r.nw_mean_wk / r.nw_t).abs(); r["lab"] = r.section.str.split(" ").str[0] + ": " + r.book
r = r.sort_values("nw_mean_wk")
fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(r.lab, r.nw_mean_wk, xerr=1.96 * r.se, color=["#c0392b" if x < 0 else "#6aa84f" for x in r.nw_mean_wk])
ax.axvline(0, color="k", lw=.5); ax.set_xlabel("clean_holdout: USD per symbol-weekend (weekly mean, 95% NW CI)"); plt.tight_layout(); plt.show()
r[["section", "book", "net_symwk", "nw_t", "pct_wk_pos", "fills_symwk", "mk15", "net_bp_fill"]].round(3)
'''),
        md("_Interpretation_\n\n{interp12}"),
    ]


BUILD = {"09_cross_asset_fair_value": nb09, "10_fourier_skew": nb10, "11_order_level_flow_vpin": nb11, "12_per_class_models": nb12}


def build(only: list[str] | None = None, execute: bool = True) -> None:
    NB.mkdir(parents=True, exist_ok=True)
    ip = NB / "_interpretation_wkmmx.json"
    interp = json.loads(ip.read_text(encoding="utf-8")) if ip.is_file() else {}
    for name, fn in BUILD.items():
        if only and name[:2] not in only:
            continue
        cells = fn()
        key = f"interp{name[:2]}"
        for c in cells:
            if c.cell_type == "markdown" and "{" + key + "}" in c.source:
                c.source = c.source.replace("{" + key + "}", interp.get(key, "(to be written)"))
        nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
        if execute:
            ExecutePreprocessor(timeout=900, kernel_name="python3", startup_timeout=300).preprocess(nb, {"metadata": {"path": str(ROOT)}})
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