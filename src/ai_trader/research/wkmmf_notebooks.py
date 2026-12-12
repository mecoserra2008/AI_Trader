"""Build and execute the WKMM research notebooks (research/notebooks/wkmm/01..06), reading precomputed artefacts only.

    uv run python -m ai_trader.research.wkmmf_notebooks [--only 01 02 ...] [--no-exec]

Interpretation cells come from research/notebooks/wkmm/_interpretation.json (written after the results were read).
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
import statsmodels.api as sm
warnings.filterwarnings("ignore")
from ai_trader.research import wkmm_study as ws
ROOT = ws.ROOT
WK = ROOT / "data/research/wkmm"; WF = ROOT / "data/research/wkmmf"; TAB = WF / "tables"
plt.rcParams.update({"figure.dpi": 72, "figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
CLS = ["us_stock", "etf", "asia_equity", "oil", "metal", "metal_token", "fx"]
COL = dict(zip(CLS, ["#3b6ea8", "#6aa84f", "#e69138", "#7f6000", "#b7950b", "#c27ba0", "#76a5af"]))
SEGC = {"llm_in_sample": "#999999", "clean_holdout": "#c0392b"}
def seg(f): return "llm_in_sample" if pd.Timestamp(f).date() < pd.Timestamp("2026-07-01").date() else "clean_holdout"
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def nb01() -> list:
    return [
        md("""
# 01 · Data and universe

**Question of the series.** Can a weekend market maker or grid trader on Bybit TradFi perpetuals (stocks, ETFs, oil, metals, FX
traded 24/7 while the underlying is shut) earn money, and can informed-flow filters (VPIN, TFI, Kyle lambda, toxicity,
regimes) rescue it? This notebook shows what data the study stands on and what the segments are.

**Rules that shape everything after this:**
- Point-in-time. Every feature at minute *t* uses data before the end of *t*; quotes for *t+1* are set at the close of *t*.
- Two segments split at Claude's knowledge cutoff: `llm_in_sample` (Fridays before 2026-07-01, 14 weekends) and
  `clean_holdout` (23 weekends). Parameters are chosen on the first and read once on the second.
- Hypotheses H-WKMMF-1..20 were registered (research/hypotheses_pending/WKMMF.yaml) before any grid P&L or flow statistic.
- SPY-type symbols are excluded everywhere.
"""),
        code(SETUP),
        md("## 1. Universe\nThe WKMM study's universe: every Bybit TradFi perp plus the gold tokens, cut to books that trade on weekends "
           "(Saturday turnover ≥ 100k USD or commodity/FX/gold token; spread ≤ 25 bp), then to the 97-book market-making universe "
           "(spread ≤ 10 bp, ≥ 6 complete weekends)."),
        code(r'''
u = ws.universe()
cal = json.loads((WK / "calib.json").read_text())
mm = cal["mm_universe"]
t = pd.DataFrame({"all perps": u.groupby("aclass").size(), "analysis A": u[u.analysis].groupby("aclass").size(),
                  "MM universe": u[u.symbol.isin(mm)].groupby("aclass").size()}).fillna(0).astype(int)
t.loc["total"] = t.sum(); t
'''),
        md("## 2. Which books exist on which weekend\nMost equity perps listed between April and July, so the in-sample segment is "
           "thin for equities and dominated by metals and oil. Each cell below is a symbol-weekend that enters the replay."),
        code(r'''
rep = pd.read_parquet(WK / "replay.parquet", columns=["fri", "strat", "symbol", "aclass"])
rep = rep[rep.strat == "D"]
piv = rep.assign(v=1).pivot_table(index="symbol", columns="fri", values="v", fill_value=0)
order = rep.drop_duplicates("symbol").set_index("symbol").aclass.map({c: i for i, c in enumerate(CLS)}).sort_values()
piv = piv.loc[order.index]
fig, ax = plt.subplots(figsize=(11, 9))
ax.imshow(piv.values, aspect="auto", cmap="Greys", interpolation="nearest")
cut = int(np.searchsorted(pd.to_datetime(piv.columns), pd.Timestamp("2026-07-01")))
ax.axvline(cut - .5, color="#c0392b", lw=2); ax.text(cut, -1.5, "knowledge cutoff", color="#c0392b")
ax.set_yticks(range(len(piv))); ax.set_yticklabels(piv.index, fontsize=5)
ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([str(c)[5:] for c in piv.columns], rotation=90, fontsize=7)
ax.set_title("Replay books per weekend (97-book MM universe), sorted by class"); plt.show()
rep.groupby([rep.fri.map(seg), "aclass"]).size().unstack(0)
'''),
        md("## 3. Tick trades with the true aggressor side\nBybit's public archive (`public.bybit.com/trading`) has every trade with "
           "the taker side. We downloaded Fri 19:00 UTC to Mon 14:40 UTC for a 28-symbol subset that spans every class "
           "(chosen before any flow statistic). This is what makes true-sign VPIN, TFI and Kyle lambda possible; for the other "
           "books we only have 1-minute bars (bulk volume classification)."),
        code(r'''
sw = pd.read_parquet(WF / "flow_symwk.parquet")
sw["aclass"] = sw.symbol.map(u.set_index("symbol").aclass)
s = sw.groupby(["aclass", "symbol"]).agg(weekends=("fri", "nunique"), trades_wk=("n_trades", "median"),
        usd_wk_m=("usd", lambda x: np.median(x) / 1e6), med_trade_usd=("med_trade_usd", "median"),
        buy_share=("buy_share", "mean"), big10k_share=("big_share", "mean"), rpi_share=("rpi_share", "mean"))
print(f"{len(sw)} symbol-weekends, {sw.n_trades.sum()/1e6:.1f} M weekend (W_q) trades, "
      f"{sum(p.stat().st_size for p in (WF/'ticks').rglob('*.parquet'))/1e9:.2f} GB on disk")
s.round(3)
'''),
        code(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
v = sw.groupby("symbol").usd.median().sort_values() / 1e6
ax[0].barh(v.index, v.values, color=[COL[u.set_index("symbol").aclass[x]] for x in v.index]); ax[0].set_xscale("log")
ax[0].set_title("median W_q taker volume per weekend (M USD)"); ax[0].tick_params(axis="y", labelsize=7)
w = sw.groupby("fri").agg(usd=("usd", "sum"), n=("symbol", "nunique"))
ax[1].bar(range(len(w)), w.usd / 1e6, color=[SEGC[seg(f)] for f in w.index])
ax[1].set_title("tick-subset W_q volume per weekend (M USD; grey = in-sample)"); ax[1].set_xticks([])
plt.tight_layout(); plt.show()
'''),
        md("_Interpretation_\n\n{interp01}"),
    ]


def nb02() -> list:
    return [
        md("""
# 02 · Weekend price behaviour

What does a TradFi perp do between the Friday close and the reopen? A market maker earns if prices oscillate around a
fair value it can locate; it loses if fills are followed by continuation. We look at the deviation from the Friday close
d = ln(P/P_ref), its paths, the variance ratio and Hurst exponent, the user's range/gap multiple, and whether the weekend
move survives into the reopen.
"""),
        code(SETUP),
        code(r'''
panel = ws.with_sd_sigma(pd.read_parquet(WK / "panel.parquet")); panel["fri"] = pd.to_datetime(panel.fri).dt.date
p = ws.eligible(panel)
paths = pd.read_parquet(WK / "paths.parquet"); paths["fri"] = pd.to_datetime(paths.fri).dt.date
paths = paths.merge(p[["symbol", "fri", "aclass", "segment"]], on=["symbol", "fri"])
fig, axs = plt.subplots(2, 4, figsize=(14, 6), sharex=True); axs = axs.ravel()
for i, c in enumerate(CLS):
    g = paths[paths.aclass == c].groupby("h").d.quantile([.1, .25, .5, .75, .9]).unstack() * 1e4
    a = axs[i]; a.fill_between(g.index, g[.1], g[.9], color=COL[c], alpha=.15); a.fill_between(g.index, g[.25], g[.75], color=COL[c], alpha=.35)
    a.plot(g.index, g[.5], color=COL[c]); a.set_title(c); a.axhline(0, color="k", lw=.5)
axs[-1].axis("off"); fig.suptitle("Deviation from the Friday close (bp) vs hours since the close: median, IQR, 10-90%"); plt.tight_layout(); plt.show()
'''),
        md("The fan widens like a square-root of time in every class: there is no visible pull back to zero. Next: is the "
           "standardised weekend move Gaussian, and does it drift?"),
        code(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
z = p.z_te.dropna(); z = z[np.abs(z) < 8]
ax[0].hist(z, bins=80, density=True, color="#3b6ea8", alpha=.7); xx = np.linspace(-5, 5, 200)
from scipy import stats
ax[0].plot(xx, stats.norm.pdf(xx), "k--", label="N(0,1)"); ax[0].legend(); ax[0].set_title(f"z(T_e) = d / (sigma_W sqrt(minutes)); n={len(z)}")
sm.qqplot(z, line="45", ax=ax[1], markersize=2); ax[1].set_title("QQ vs normal")
plt.tight_layout(); plt.show()
pd.DataFrame({"mean z": p.groupby(["segment", "aclass"]).z_te.mean(), "sd z": p.groupby(["segment", "aclass"]).z_te.std(),
              "n": p.groupby(["segment", "aclass"]).size()}).unstack(0).round(2)
'''),
        md("## Variance ratio and autocorrelation\nVR(q) < 1 means returns over q periods vary less than q single periods: "
           "short-horizon mean reversion. The WKMM study found VR(60m/5m) ≈ 0.7. The 1-minute ACF shows where it comes from."),
        code(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
data = [p[p.aclass == c].vr.dropna() for c in CLS]
ax[0].boxplot(data, tick_labels=CLS, showfliers=False); ax[0].axhline(1, color="k", ls="--"); ax[0].set_title("VR(60m / 5m) per symbol-weekend")
ax[0].tick_params(axis="x", rotation=30)
acfs = []
for f in sorted(p.fri.unique())[::3]:
    gr = ws.load_grid(f)
    if gr is None: continue
    r = np.diff(np.log(gr["C"]), axis=0)
    for j in range(r.shape[1]):
        x = r[:, j]; x = x - x.mean(); v = x @ x
        if v > 0: acfs.append([x[k:] @ x[:-k] / v for k in range(1, 31)])
acfs = np.array(acfs)
ax[1].bar(range(1, 31), np.nanmean(acfs, 0), color="#3b6ea8"); ax[1].axhline(0, color="k", lw=.5)
ax[1].set_title(f"mean ACF of 1 m W_q returns ({len(acfs)} symbol-weekends)"); ax[1].set_xlabel("lag (min)")
plt.tight_layout(); plt.show()
print("mean ACF lag1..5:", np.round(np.nanmean(acfs, 0)[:5], 3))
'''),
        md("## Hurst exponent (DFA)\nDFA-1 over the whole weekend (boxes 4..256 minutes) per symbol-weekend. For i.i.d. noise the "
           "small-sample DFA estimate is ≈ 0.54 (WKMM Monte Carlo), so values below that are anti-persistent."),
        code(r'''
hp = pd.read_parquet(TAB / "hurst_symwk.parquet")
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].boxplot([hp[hp.aclass == c].H.dropna() for c in CLS], tick_labels=CLS, showfliers=False); ax[0].axhline(.5, color="k", ls="--")
ax[0].set_title("weekend DFA H per symbol-weekend"); ax[0].tick_params(axis="x", rotation=30)
m = hp.groupby(["symbol", "segment"]).H.mean().unstack().dropna()
ax[1].scatter(m.llm_in_sample, m.clean_holdout, s=12); ax[1].plot([.2, .7], [.2, .7], "k--", lw=.5)
rho = stats.spearmanr(m.llm_in_sample, m.clean_holdout)
ax[1].set_title(f"per-symbol mean H: in-sample vs holdout (Spearman {rho[0]:.2f}, n={len(m)})"); ax[1].set_xlabel("in-sample"); ax[1].set_ylabel("holdout")
plt.tight_layout(); plt.show()
hp.groupby(["aclass", "segment"]).H.describe()[["count", "25%", "50%", "75%"]].unstack().round(3)
'''),
        md("## The user's range / gap multiple (WKMM_c)\nR = ln(max high / min low) between the Friday close and the reopen, "
           "G = |reopen − Friday close|, M = R / max(G, 0.1R). A high M means a lot of oscillation for little net displacement, "
           "the quantity a market maker would want. H-WKMM-13 asked whether M is a stable property of a symbol."),
        code(r'''
gp = pd.read_parquet(WK / "gap_panel.parquet")
gp["fri"] = pd.to_datetime(gp.fri).dt.date
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for c in CLS:
    g = gp[gp.aclass == c]; ax[0].scatter(g.G * 1e4 + 1, g.R * 1e4, s=4, color=COL[c], label=c, alpha=.6)
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("|gap| bp"); ax[0].set_ylabel("range bp"); ax[0].legend(fontsize=7); ax[0].set_title("range vs gap")
ax[1].hist(gp.M.clip(upper=10), bins=40, color="#3b6ea8"); ax[1].set_title("M (capped at 10)")
mm_ = gp.groupby(["symbol", "segment"]).M.median().unstack()
n_ = gp.groupby(["symbol", "segment"]).size().unstack()
mm_ = mm_[(n_ >= 4).all(axis=1)].dropna()
ax[2].scatter(mm_.llm_in_sample, mm_.clean_holdout, s=12); ax[2].set_xlabel("in-sample median M"); ax[2].set_ylabel("holdout median M")
ax[2].set_title(f"persistence: Spearman {stats.spearmanr(mm_.llm_in_sample, mm_.clean_holdout)[0]:.2f} (n={len(mm_)})")
plt.tight_layout(); plt.show()
'''),
        md("## Does the weekend move survive into the reopen?\nIf deviations reverted to the Friday close, the reopen would give "
           "back the weekend move (negative slope). A martingale gives slope ≈ 0."),
        code(r'''
q = p.dropna(subset=["d_te", "r_open"])
fig, ax = plt.subplots(figsize=(7, 5))
for c in CLS:
    g = q[q.aclass == c]; ax.scatter(g.d_te * 1e4, g.r_open * 1e4, s=4, color=COL[c], label=c, alpha=.5)
ax.set_xlim(-800, 800); ax.set_ylim(-800, 800); ax.axhline(0, color="k", lw=.5); ax.axvline(0, color="k", lw=.5)
ax.set_xlabel("weekend deviation at T_e (bp)"); ax.set_ylabel("reopen move after T_e (bp)"); ax.legend(fontsize=7); plt.show()
rows = []
for (s_, c), g in q.groupby(["segment", "aclass"]):
    r = ws.cluster_ols(g.r_open.values, g.d_te.values, g.fri.astype(str).values)
    rows.append({"segment": s_, "aclass": c, "slope": r["slope"], "t (weekend-clustered)": r["t"], "n": r["n"]})
pd.DataFrame(rows).pivot(index="aclass", columns="segment").round(2)
'''),
        md("_Interpretation_\n\n{interp02}"),
    ]


def nb03() -> list:
    return [
        md("""
# 03 · Microstructure and order flow

Who trades TradFi perps on a weekend, and does the flow look informed? We build, from the tick archive with the true taker
side, volume-clock **VPIN** (Easley, López de Prado & O'Hara 2012), **trade-flow imbalance** (TFI, the IMC Prosperity
signal), **Kyle's lambda** (price impact per signed dollar), a **taker-toxicity** markout and trade-size statistics; and,
from 1-minute bars, **BVC VPIN** as the approximation available on every book. All features are point-in-time.

Definitions (frozen in the registration):
- VPIN: buckets of V_b = 5 × the mean weekend USD per minute (previous ≤ 4 weekends), n = 50 buckets,
  VPIN = Σ|B − S| / (n V_b); `vpin50_pct` is its ECDF against the symbol's own earlier weekends.
- TFI15 = (B − S)/(B + S) of taker USD over 15 minutes.
- λ: OLS of the 1-minute return (bp) on signed flow ($k) over 60 minutes; `lam_rel` = λ60 / λ since Friday 19:00 UTC.
- tox60: USD-weighted 5-minute markout of taker flow over the last hour (positive = takers made money = informed).
"""),
        code(SETUP),
        code(r'''
pr = pd.read_parquet(TAB / "flow_profile.parquet")
pr = pr[pr.hour < 45]
fig, axs = plt.subplots(2, 2, figsize=(14, 7)); axs = axs.ravel()
for k, (col, title, agg) in enumerate([("usd", "taker USD per hour (median over symbol-weekends, log)", "median"), ("vpin50", "VPIN50", "median"),
                                      ("abs_tfi15", "|TFI15|", "median"), ("lam60", "Kyle lambda60 (bp per $1k)", "median")]):
    for c in CLS:
        g = pr[pr.aclass == c]
        if not len(g): continue
        s = g.groupby("hour")[col].median()
        axs[k].plot(s.index, s.values, color=COL[c], label=c)
    axs[k].set_title(title); axs[k].set_xlabel("hours since W_q start (Fri 20:00 ET)")
    if col in ("usd", "lam60"): axs[k].set_yscale("log")
axs[0].legend(fontsize=7); plt.tight_layout(); plt.show()
'''),
        md("Saturday and Sunday flow is a fraction of the Friday close hour; it picks up on Sunday evening (Asia and futures "
           "reopen). VPIN on a weekend is high because flow is thin and lumpy: a few large one-sided trades fill whole buckets."),
        code(r'''
sw = pd.read_parquet(WF / "flow_symwk.parquet")
sw["aclass"] = sw.symbol.map(ws.universe().set_index("symbol").aclass)
t = sw.groupby("aclass").agg(symwk=("fri", "size"), vpin50=("vpin50_mean", "median"), bvc_vpin50=("bvc_vpin50_mean", "median"),
                              corr_vpin_bvc=("corr_vpin_bvc", "median"), corr_tfi_bvc=("corr_tfi15_bvc", "median"),
                              buy_share=("buy_share", "mean"), big10k=("big_share", "mean"), active_min=("active_min", "median"))
t.round(3)
'''),
        md("## True sign vs bulk volume classification\nBVC assigns each 1-minute bar's volume to buyers with probability "
           "Φ(r/σ). How well does it track the true taker imbalance?"),
        code(r'''
b = pd.read_parquet(TAB / "bvc_vs_true.parquet").dropna()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
h = ax[0].hexbin(b.tfi15, b.bvc_tfi15, gridsize=40, bins="log", cmap="Blues"); ax[0].set_xlabel("true TFI15"); ax[0].set_ylabel("BVC TFI15")
ax[0].set_title(f"TFI15: corr {b.tfi15.corr(b.bvc_tfi15):.2f}")
ax[1].hexbin(b.vpin50, b.bvc_vpin50, gridsize=40, bins="log", cmap="Blues"); ax[1].set_xlabel("true VPIN50"); ax[1].set_ylabel("BVC VPIN50")
ax[1].set_title(f"VPIN50: corr {b.vpin50.corr(b.bvc_vpin50):.2f}"); plt.tight_layout(); plt.show()
'''),
        md("## One weekend up close\nPrice, VPIN, TFI and lambda for a liquid stock perp and for gold on the most recent weekend."),
        code(r'''
import glob
f = sorted(glob.glob(str(WF / "flow" / "*.parquet")))[-1]; fri = pd.Timestamp(f[-18:-8]).date()
fl = pd.read_parquet(f); gr = ws.load_grid(fri)
fig, axs = plt.subplots(4, 2, figsize=(14, 9), sharex=True)
for k, sym in enumerate(["NVDAUSDT", "XAUUSDT"]):
    g = fl[fl.symbol == sym].sort_values("t")
    if not len(g) or sym not in gr["syms"]: continue
    c = gr["C"][:, gr["syms"].index(sym)]
    axs[0, k].plot(c, color="k", lw=.8); axs[0, k].set_title(f"{sym} {fri}: price")
    axs[1, k].plot(g.t, g.vpin50, color="#c0392b"); axs[1, k].set_ylabel("VPIN50")
    axs[2, k].plot(g.t, g.tfi15, color="#3b6ea8", lw=.6); axs[2, k].set_ylabel("TFI15"); axs[2, k].axhline(0, color="k", lw=.5)
    axs[3, k].plot(g.t, g.lam_rel.clip(-5, 10), color="#6aa84f", lw=.6); axs[3, k].set_ylabel("lambda rel"); axs[3, k].set_xlabel("minutes since W_q start")
plt.tight_layout(); plt.show()
'''),
        md("## Are weekend takers informed?\nThe taker-toxicity markout: the 5-minute price move in the takers' direction, USD-weighted. "
           "Positive means the aggressive side makes money, i.e. a resting maker loses to it. The trade-sign autocorrelation "
           "(an IMC Prosperity diagnostic: makers have negative sign ACF, split institutional orders have positive) tells us "
           "whether flow is persistent."),
        code(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
m = pr.groupby(["aclass", "segment"]).tox60.mean().unstack()
m.plot.bar(ax=ax[0], color=[SEGC.get(c, "k") for c in m.columns]); ax[0].axhline(0, color="k", lw=.5); ax[0].set_title("mean taker 5 m markout (bp)")
acf = pd.read_parquet(TAB / "sign_acf.parquet")
lags = [c for c in acf.columns if c.startswith("lag")]
for part, g in acf.groupby("part"):
    ax[1].plot([int(c[3:]) for c in lags], g[lags].mean().values, marker="o", label=part)
ax[1].set_xscale("log"); ax[1].axhline(0, color="k", lw=.5); ax[1].legend(); ax[1].set_title("trade-sign ACF (8 symbols, last 8 weekends)")
plt.tight_layout(); plt.show()
acf.groupby(["symbol", "part"])[["lag1", "lag10", "lag50"]].mean().unstack().round(3)
'''),
        md("## Order-book imbalance on today's weekend (forward data, descriptive)\nThe IMC OBI gate needs top-of-book sizes, "
           "which do not exist for past weekends. The 1-second recorder has them for 12-12. OBI = (bid size − ask size) / (sum)."),
        code(r'''
fo = pd.read_parquet(TAB / "fwd_obi.parquet").dropna(subset=["obi", "dmid10"])
rows = []
for s_, g in fo.groupby("symbol"):
    if len(g) < 500: continue
    rows.append({"symbol": s_, "n": len(g), "corr(obi, dmid10s)": g.obi.corr(g.dmid10), "corr(obi, dmid60s)": g.obi.corr(g.dmid60),
                 "corr(tfi60s, dmid60s)": g.tfi60s.corr(g.dmid60), "spread bp": ((g.ask - g.bid) / g.mid).median() * 1e4})
o = pd.DataFrame(rows).set_index("symbol"); display(o.round(3))
fo["ob"] = pd.qcut(fo.obi.rank(method="first"), 10, labels=False)
ax = fo.groupby("ob").dmid10.mean().plot.bar(color="#3b6ea8", figsize=(7, 3)); ax.set_title("next 10 s mid change (bp) by OBI decile, 12-12"); plt.show()
'''),
        md("_Interpretation_\n\n{interp03}"),
    ]


def nb04() -> list:
    return [
        md("""
# 04 · Grid trading vs weekend market making

A **grid** places resting orders at fixed price levels L(i) around an anchor and pairs every fill with an order one level
back (buy at L(−1) → sell at L(0)). A **market maker** (WKMM books B1, D) re-centres its two quotes on the live price every
minute and skews them by inventory. Both are simulated on the same frozen fill model: 1-minute last-price bars, a fill needs
the bar to trade **through** the order by one tick, post-only, maker fee 0, caps 3 lots per symbol and $200 gross, inventory
crossed at Sunday 17:00 ET.

72 grid configurations: shape (arithmetic / geometric) × spacing (10/25/50 bp or 3/8/16 σ_1m) × anchor (Friday close /
rolling re-anchor every 60 min / weekend VWAP, the IMC fair value) × risk (none / recentre after breaking the 3-lot ladder).
G* is the best on `llm_in_sample` by mean net per symbol-weekend; per-form bests are shown for context.
"""),
        code(SETUP),
        code(r'''
ev = json.loads((WF / "eval.json").read_text()); gs = json.loads((WF / "grid_sel.json").read_text())
ins = pd.read_parquet(WF / "grid_ins.parquet")
sc = ins.groupby(["strat", "form", "size"]).agg(net=("net", "mean"), fills=("fills", "mean"), mk15=("mk15", "sum"), nf=("fills", "sum")).reset_index()
sc["mk15_fill"] = sc.mk15 / sc.nf
print("G* =", gs["G_star"], f"(in-sample {gs['G_star_score']:+.4f} USD per symbol-weekend; {gs['n_configs']} configurations, "
      f"{ev['grid_ins_n_positive']} positive in-sample)")
sc.sort_values("net", ascending=False).head(12)[["strat", "net", "fills", "mk15_fill"]]
'''),
        code(r'''
sc[["shape", "spacing", "anchor", "risk"]] = sc.form.str.split("|", expand=True)
fig, axs = plt.subplots(1, 4, figsize=(15, 3.5), sharey=True)
for a, dim in zip(axs, ["shape", "spacing", "anchor", "risk"]):
    g = sc.groupby(dim).net.agg(["mean", "max", "min"])
    a.bar(g.index, g["mean"], color="#3b6ea8"); a.scatter(g.index, g["max"], color="k", marker="_", s=200); a.scatter(g.index, g["min"], color="k", marker="_", s=200)
    a.axhline(0, color="k", lw=.5); a.set_title(f"in-sample net by {dim}")
axs[0].set_ylabel("USD per symbol-weekend (mean, min, max over configs)"); plt.tight_layout(); plt.show()
piv = sc.pivot_table(index=["anchor", "risk"], columns=["spacing", "size"], values="net", aggfunc="mean")
fig, ax = plt.subplots(figsize=(10, 3.5)); im = ax.imshow(piv.values, cmap="RdBu", vmin=-abs(piv.values).max(), vmax=abs(piv.values).max(), aspect="auto")
ax.set_yticks(range(len(piv))); ax.set_yticklabels([" / ".join(i) for i in piv.index]); ax.set_xticks(range(len(piv.columns)))
ax.set_xticklabels([f"{a} {b:g}" for a, b in piv.columns]); plt.colorbar(im); ax.set_title("in-sample net per symbol-weekend (avg of arith/geom)"); plt.show()
'''),
        md("## Replay table: grids vs market-making books\nUSD per symbol-weekend with the Newey-West t over weekends, the whole book's "
           "USD per weekend, drawdown, fill counts and markouts in bp per fill (signed in the fill's favour)."),
        code(r'''
rt = pd.read_parquet(TAB / "replay_table.parquet")
cols = ["book", "net_symwk", "nw_t", "book_usd_wk", "worst_wk", "mean_dd", "pct_wk_pos", "fills_symwk", "mk1", "mk5", "mk15", "mk60", "net_bp_fill"]
keep = rt.book.str.startswith(("B1", "B2", "D", "G")) & ~rt.book.str.contains("tick subset|all books")
for s_ in ("clean_holdout", "llm_in_sample"):
    print(s_); display(rt[(rt.segment == s_) & keep][cols].sort_values("net_symwk", ascending=False).round(3))
'''),
        code(r'''
pw = pd.read_parquet(TAB / "per_weekend.parquet")
piv = pw.pivot(index="fri", columns="strat", values="net")[["B1", "D", "G*", "B2"]]
fig, ax = plt.subplots(2, 1, figsize=(13, 7))
piv.plot.bar(ax=ax[0], width=.8, color=["#999999", "#3b6ea8", "#c0392b", "#6aa84f"]); ax[0].axhline(0, color="k", lw=.5)
ax[0].set_title("book USD per weekend"); ax[0].set_xticklabels([str(i)[5:] for i in piv.index], rotation=90)
piv.cumsum().plot(ax=ax[1], color=["#999999", "#3b6ea8", "#c0392b", "#6aa84f"]); ax[1].axvline(pd.Timestamp("2026-07-01").date(), color="k", ls="--")
ax[1].set_title("cumulative book USD (dashed: knowledge cutoff)"); plt.tight_layout(); plt.show()
'''),
        md("## Markout curves\nThe markout after a fill shows adverse selection directly: a negative value at 1 minute that stays "
           "negative means the order was filled by a move that kept going."),
        code(r'''
fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a, s_ in zip(ax, ("llm_in_sample", "clean_holdout")):
    r = rt[(rt.segment == s_) & keep]
    for _, row in r.iterrows():
        if row.book in ("B1", "D", "B2") or row.book.startswith("G*"):
            a.plot([1, 5, 15, 60], [row.mk1, row.mk5, row.mk15, row.mk60], marker="o", label=row.book[:40])
    a.axhline(0, color="k", lw=.5); a.set_xscale("log"); a.set_title(s_); a.set_xlabel("minutes after fill")
ax[0].set_ylabel("bp per fill"); ax[1].legend(fontsize=7); plt.tight_layout(); plt.show()
'''),
        code(r'''
rows = []
for h in ("H-WKMMF-1", "H-WKMMF-2", "H-WKMMF-3"):
    for s_ in ("llm_in_sample", "clean_holdout"):
        d = ev["seg"][s_][h]
        rows.append({"id": h, "segment": s_, "estimate": d.get("mean", d.get("diff")), "t": d.get("t"), "p one-sided": d.get("p_one"),
                     "Holm p": d.get("p_holm"), "verdict": d["verdict"]})
    rows.append({"id": h, "segment": "overall", "verdict": ev["overall"][h]})
pd.DataFrame(rows)
'''),
        md("_Interpretation_\n\n{interp04}"),
    ]


def nb05() -> list:
    return [
        md("""
# 05 · Informed-flow filters

Every quoting book in WKMM lost to adverse selection: fills were followed by continuation at every depth. If informed flow
can be seen coming, quotes could be pulled while it is active. We take book D's fills and ask, for each filter measured at
the decision minute (strictly before the fill), whether the 15-minute markout is worse when the filter is high
(**conditional evidence**), then whether gating the quotes on it improves P&L (**gates**, thresholds set in-sample).

Filters: true-sign VPIN percentile, adverse TFI15 (flow running against the order), Kyle lambda ratio, taker toxicity
(tick subset, 28 symbols); BVC VPIN, IMC VR(2) regime and IMC EWMA-vol regime (all 97 books); and WKMM's local Hurst
(DFA, W = 240) as the reference. Holm over the 20 registered ids per segment.
"""),
        code(SETUP),
        code(r'''
ev = json.loads((WF / "eval.json").read_text())
bt = pd.read_parquet(TAB / "buckets.parquet")
cols = ["vpin50_pct", "adv_tfi15", "lam_rel", "tox_z", "bvc_vpin50_pct", "vr2", "volx", "H"]
fig, axs = plt.subplots(2, 4, figsize=(15, 7), sharey=True); axs = axs.ravel()
for a, c in zip(axs, cols):
    g = bt[bt["filter"] == c]
    for s_, gg in g.groupby("segment"):
        off = -.15 if s_ == "llm_in_sample" else .15
        a.errorbar(gg.bucket + off, gg.mk15, yerr=1.96 * gg.se, fmt="o", color=SEGC[s_], label=s_, capsize=2)
    a.axhline(0, color="k", lw=.5); a.set_title(c); a.set_xlabel("quintile (in-sample edges)")
axs[0].set_ylabel("mk15 bp per fill (95% CI, weekend-clustered)"); axs[0].legend(fontsize=7)
fig.suptitle("15-minute markout of book D fills by filter quintile at the decision minute"); plt.tight_layout(); plt.show()
'''),
        code(r'''
bt.pivot_table(index=["filter", "bucket"], columns="segment", values=["mk15", "se", "n"]).round(2)
'''),
        md("## Regression evidence and verdicts\nPooled OLS of mk15 on the filter (winsorised where registered), SE clustered "
           "by weekend; one-sided p for a negative slope; Holm across the 20 ids within each segment."),
        code(r'''
rows = []
for h in [f"H-WKMMF-{i}" for i in range(4, 13)]:
    for s_ in ("llm_in_sample", "clean_holdout"):
        d = ev["seg"][s_][h]
        rows.append({"id": h, "filter": d.get("filter"), "segment": s_, "slope": d.get("slope"), "t": d.get("t"), "fills": d.get("n"),
                     "weekends": d.get("g"), "p": d.get("p_one"), "Holm p": d.get("p_holm"), "verdict": d["verdict"],
                     "H coef (11/12)": (d.get("H_coef") or {}).get("coef", [None])[0] if d.get("H_coef") else None})
pd.DataFrame(rows).round(4)
'''),
        code(r'''
rob = pd.DataFrame(ev["within_symbol"]).T[["slope", "t", "n"]]; rob.index.name = "within-symbol (demeaned) | segment"
display(rob.round(3))
cl = pd.DataFrame(ev["by_class"]).T; cl.index = pd.MultiIndex.from_tuples([tuple(i.split("|")) for i in cl.index])
cl.unstack(1).round(2)
'''),
        md("## Gates\nWhile a filter is at or above its threshold the book may only reduce inventory on the gated side "
           "(both sides for side-agnostic filters; for TFI the side facing the flow). Thresholds: pooled in-sample quantile "
           "q ∈ {0.7, 0.8, 0.9} picked by in-sample net, then frozen. Tick-subset gates are scored on the 28 tick symbols."),
        code(r'''
sel = ev["gate_sel"]
s = pd.DataFrame(sel["scores"]).T; s.columns = ["D", "q=0.7", "q=0.8", "q=0.9"]
s["chosen q"] = [sel["chosen"][k]["q"] for k in s.index]; s["theta"] = [sel["chosen"][k]["theta"] for k in s.index]
print("in-sample selection (USD per symbol-weekend on each filter's books)"); display(s.round(4))
print("H-WKMMF-20 increment over DH (in-sample):", {k: round(v, 4) for k, v in sel["dh_increment"].items()}, "-> chosen:", sel["dh_flow"])
'''),
        code(r'''
rows = []
for h in [f"H-WKMMF-{i}" for i in range(13, 21)]:
    for s_ in ("llm_in_sample", "clean_holdout"):
        d = ev["seg"][s_][h]; mk = d.get("mk", {})
        rows.append({"id": h, "segment": s_, "net diff vs D (DH for 20)": d.get("mean"), "t": d.get("t"), "p": d.get("p_one"), "Holm p": d.get("p_holm"),
                     "mk15 gated": mk.get("mk_a"), "mk15 base": mk.get("mk_b"), "mk diff p": mk.get("p_one"), "gate on": d.get("gate_on"), "verdict": d["verdict"]})
pd.DataFrame(rows).round(4)
'''),
        code(r'''
rt = pd.read_parquet(TAB / "replay_table.parquet")
cols = ["book", "net_symwk", "nw_t", "pct_wk_pos", "fills_symwk", "mk1", "mk15", "mk60", "net_bp_fill"]
r = rt[(rt.segment == "clean_holdout") & rt.book.str.contains("tick subset")][cols].sort_values("net_symwk", ascending=False)
print("clean_holdout, tick-subset symbols"); display(r.round(3))
r = rt[(rt.segment == "clean_holdout") & rt.book.str.contains("all books")][cols].sort_values("net_symwk", ascending=False)
print("clean_holdout, all books"); r.round(3)
'''),
        md("_Interpretation_\n\n{interp05}"),
    ]


def nb06() -> list:
    return [
        md("""
# 06 · Synthesis

Everything registered, everything recorded. This notebook puts the verdicts and the final books side by side.
"""),
        code(SETUP),
        code(r'''
ev = json.loads((WF / "eval.json").read_text())
import yaml
reg = yaml.safe_load((ROOT / "research/hypotheses.yaml").read_text(encoding="utf-8"))["hypotheses"]
rows = []
for i in range(1, 21):
    h = f"H-WKMMF-{i}"
    rows.append({"id": h, "claim": reg[h]["title"], "in-sample": ev["seg"]["llm_in_sample"][h]["verdict"],
                 "holdout": ev["seg"]["clean_holdout"][h]["verdict"], "holdout Holm p": ev["seg"]["clean_holdout"][h].get("p_holm"),
                 "overall": ev["overall"][h]})
v = pd.DataFrame(rows); pd.set_option("display.max_colwidth", 80); v.round(4)
'''),
        code(r'''
rt = pd.read_parquet(TAB / "replay_table.parquet")
pick = ["B1", "B2", "D"]
r = rt[(rt.segment == "clean_holdout")]
g = r[r.book.str.startswith("G* ")]
gate_all = r[r.book.str.endswith("(all books)")]
show = pd.concat([r[r.book.isin(pick)], g, gate_all])
show = show.assign(se=lambda d: (d.nw_mean_wk / d.nw_t).abs())
fig, ax = plt.subplots(figsize=(10, 5))
show = show.sort_values("nw_mean_wk")
ax.barh(show.book.str.replace(" (all books)", ""), show.nw_mean_wk, xerr=1.96 * show.se, color=["#c0392b" if x < 0 else "#6aa84f" for x in show.nw_mean_wk])
ax.axvline(0, color="k", lw=.5); ax.set_xlabel("clean_holdout: USD per symbol-weekend (weekly mean, 95% NW CI)"); ax.set_title("Every book, holdout")
plt.tight_layout(); plt.show()
show[["book", "net_symwk", "nw_t", "book_usd_wk", "pct_wk_pos", "fills_symwk", "mk15", "net_bp_fill"]].round(3)
'''),
        md("_Interpretation_\n\n{interp06}"),
    ]


BUILD = {"01_data_universe": nb01, "02_weekend_price_behaviour": nb02, "03_microstructure_flow": nb03,
         "04_grid_vs_mm": nb04, "05_informed_flow_filters": nb05, "06_synthesis": nb06}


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
