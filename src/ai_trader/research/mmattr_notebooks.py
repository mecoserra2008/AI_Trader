"""Build and execute research/notebooks/wkmm/15_pnl_attribution.ipynb (MMATTR), from precomputed artefacts only.

    uv run python -m ai_trader.research.mmattr_notebooks [--no-exec]

Reads data/research/mmattr/{sw,fills}.parquet, eval.json, examples.parquet and tables/ (mmattr_data build + mmattr_eval run).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "research" / "notebooks" / "wkmm"

SETUP = r'''
import ai_trader  # first: opts the kernel out of Windows power throttling under the governor
import json, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
warnings.filterwarnings("ignore")
from ai_trader.research import mmattr_data as md, mmattr_eval as me
O = md.OUT; TAB = O / "tables"
plt.rcParams.update({"figure.dpi": 72, "figure.figsize": (11, 4), "axes.grid": True, "grid.alpha": .25, "grid.color": "#898781",
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.facecolor": "#fcfcfb",
                     "figure.facecolor": "#fcfcfb", "text.color": "#0b0b0b", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "lines.linewidth": 2})
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
# categorical hues in fixed order (validated palette, light mode); class -> colour never depends on rank
CLS = ["us_stock", "etf", "asia_equity", "fx", "metal", "metal_token", "oil"]
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]
CC = dict(zip(CLS, PAL))
ENG = {"Q": "#2a78d6", "B": "#eb6834", "cap": "#1baf7a"}
DIV = LinearSegmentedColormap.from_list("div", ["#d03b3b", "#f0efec", "#2a78d6"])
INK2, MUTED = "#52514e", "#898781"
sw, fl = md.load(); sw = me.prep(sw); h = me.hist(sw)
ev = json.loads((O / "eval.json").read_text()); TOP = [pd.Timestamp(x).date() for x in ev["meta"]["top3_holdout"]]
pa = pd.read_csv(TAB / "per_asset.csv"); w = pd.read_csv(TAB / "per_weekend.csv"); w["fri"] = pd.to_datetime(w.fri).dt.date
print("symbol-weekends", len(h), "| symbols", h.symbol.nunique(), "| weekends", h.fri.nunique(), "| top-3 holdout weekends", TOP)
'''


def md_(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def nb15() -> list:
    return [
        md_("""
# 15 · Where the weekend market maker's P&L comes from (MMATTR, one-off attribution)

**The user's question (2026-12-16).** For the weekend close-anchored market maker, per asset: which factors drive its
P&L, how is the P&L spread across assets, and why is it concentrated in a few weekends?

**Rule R\\* F0 (unchanged).** Sell one minimum lot at S1 = P_ref·e^{+32σ} and buy one at B1 = P_ref·e^{−32σ}. P_ref is the
Friday close and σ = σ_W is the 1-minute weekend σ of the previous ≤ 4 weekends. Inventory is flattened at T_e (Sun
17:00 ET). There are 97 Bybit TradFi perps and 37 weekends (2026-03-27 .. 12-04), plus the forward weekend 12-11.

**Measure.** The primary engine is WKMMT's per-symbol queue engine Q_250_1m (+29.7 USD). The robustness engines are
single-symbol bars B (+27.9) and WKMMR's U97 capped bar book (+38.0). No replay was re-run.

**Level unit L = 32 σ_W.** One fill at the level earns about 1 L of edge.

**Decomposition (an exact identity per symbol-weekend).**

    net = edge_ref + drift + exit

- `edge_ref = Σ s·q·(P_ref − p)` is the distance from the anchor captured. It is ≥ 0 by construction.
- `drift = x_Te·(M_Te − P_ref)` is the leftover inventory marked from the anchor to the T_e mid.
- `exit` is the cost of crossing the book at T_e, plus fees.

**Status: everything here is EXPLORATORY.** The holdout had already been seen by WKMMR and WKMMT. Feature timing is
labelled `pre` (known at the Friday close or at W_q start) or `con` (inside the weekend: it explains P&L but cannot be
traded).
"""),
        code(SETUP),
        md_("## 1. Per asset\n\n### 1a. P&L per symbol (Q), coloured by class; B and the capped book as dots"),
        code(r'''
p = pa.sort_values("net_Q", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.bar(p.index, p.net_Q, color=[CC.get(c, MUTED) for c in p.aclass], width=0.8, edgecolor="#fcfcfb", linewidth=0.6)
ax.scatter(p.index, p.net_B, s=10, color="#0b0b0b", zorder=3, label="B (bars, single-symbol)")
ax.axhline(0, color=MUTED, lw=1)
for k, i in enumerate(list(range(4)) + list(range(len(p) - 3, len(p)))):
    up = p.net_Q[i] > 0
    ax.annotate(p.symbol[i].replace("USDT", ""), (i, p.net_Q[i]), xytext=(14 if up else -14, (6 + 9 * (k % 2)) * (1 if up else -1)),
                textcoords="offset points", ha="left" if up else "right", fontsize=8, color=INK2,
                arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=CC[c], label=c) for c in CLS] + [plt.Line2D([], [], marker="o", ls="", color="#0b0b0b", ms=4, label="B")],
          ncol=8, fontsize=8, loc="upper right", frameon=False)
ax.set_xticks([]); ax.set_ylabel("USD over 37 weekends (one min lot)"); ax.set_title("R* F0 P&L per symbol, queue engine (bars = Q, dots = B)")
plt.show()
cols = ["symbol", "aclass", "n_wk", "n_is", "n_ho", "net_Q", "net_B", "net_cap", "net_is", "net_ho", "net_top3", "net_ex_top3",
        "per_wk", "t_wk", "fills", "two_way_wk", "fill_edge_ref_bp", "fill_edge_mid_bp", "mk1", "mk15", "mk60", "exit_bp_per_lot", "net_fwd"]
print("TOP 10"); display(p[cols].head(10))
print("BOTTOM 10"); display(p[cols].tail(10))
'''),
        md_("### 1b. Concentration across assets: Lorenz-type curve, signed Gini and a within-weekend permutation null"),
        code(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for (lab, d), col in zip((("all 37 weekends", h), ("clean_holdout", h[h.segment == "clean_holdout"]),
                          ("all, excluding the top-3 weekends", h[~h.fri.isin(TOP)])), PAL):
    x = d.groupby("symbol").net.sum().sort_values(ascending=False)
    ax[0].plot(np.arange(1, len(x) + 1) / len(x), x.cumsum() / abs(x.sum()), color=col, label=f"{lab} (total {x.sum():+.1f})")
ax[0].axhline(1, color=MUTED, lw=1, ls="--"); ax[0].axhline(0, color=MUTED, lw=1)
ax[0].set_xlabel("share of symbols, best first"); ax[0].set_ylabel("cumulative P&L / |total|"); ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title("Concentration curve (above 1 = the rest lose)")
# Lorenz on the winners (classic, non-negative)
x = np.sort(h.groupby("symbol").net.sum().clip(lower=0).values)
ax[1].plot(np.r_[0, np.arange(1, len(x) + 1) / len(x)], np.r_[0, np.cumsum(x) / x.sum()], color=PAL[0], label="Lorenz, positive part")
ax[1].plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--", label="equality")
ax[1].set_xlabel("share of symbols, worst first"); ax[1].set_ylabel("share of gross positive P&L"); ax[1].legend(fontsize=8, frameon=False)
ax[1].set_title("Lorenz curve of per-symbol gains"); plt.show()
print(pd.DataFrame(ev["concentration_assets"]).T[["total", "n", "n_pos", "top1_share", "top5_share", "top10_share", "n_to_total", "gini_signed", "gini_pos_winners"]])
print("\nwithin-weekend permutation null:", ev["concentration_null"])
print("persistence (Spearman of per-symbol mean P&L across disjoint weekend sets):", json.dumps(ev["persistence"], indent=0))
print("symbol t-stats:", ev["symbol_significance"])
'''),
        md_("### 1c. Per class, and listing dates (P&L per active weekend)"),
        code(r'''
pc = pd.read_csv(TAB / "per_class.csv"); display(pc[pc.segment == "all"].drop(columns="segment"))
display(pc[pc.segment != "all"].pivot_table(index="aclass", columns="segment", values=["net_Q", "per_sym_wk", "t_nw", "sym_wk"]))
lst = h.groupby("symbol").agg(first=("fri", "min"), n=("fri", "size"), per_wk=("net", "mean"), aclass=("aclass", "first"))
fig, ax = plt.subplots(figsize=(11, 3.5))
for c in CLS:
    d = lst[lst.aclass == c]
    ax.scatter(pd.to_datetime(d["first"]), d.per_wk, s=12 + 2 * d.n, color=CC[c], label=c, alpha=.85, edgecolor="#fcfcfb")
ax.axhline(0, color=MUTED, lw=1); ax.set_ylabel("mean USD per active weekend"); ax.set_xlabel("first weekend in the sample (listing)")
ax.legend(ncol=7, fontsize=8, frameon=False); ax.set_title("Survivorship / listing: late listings are not systematically better or worse"); plt.show()
print("Spearman(first weekend, per-weekend mean):", round(lst["first"].rank().corr(lst.per_wk.rank()), 3))
'''),
        md_("## 2. Concentration over time\n\n### 2a. P&L per weekend (Q bars; B and the capped book as markers)"),
        code(r'''
hw = w[w.segment != "forward"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(13, 4))
cols = [PAL[1] if f in TOP else (PAL[0] if s == "clean_holdout" else MUTED) for f, s in zip(hw.fri, hw.segment)]
ax.bar(range(len(hw)), hw.net_Q, color=cols, width=0.8, edgecolor="#fcfcfb")
ax.plot(range(len(hw)), hw.net_B, "o", color="#0b0b0b", ms=4, label="B")
ax.plot(range(len(hw)), hw.net_cap, "D", color=PAL[2], ms=4, label="U97 capped book")
ax.axhline(0, color=MUTED, lw=1); ax.axvline(13.5, color=MUTED, ls="--", lw=1)
ax.text(13.6, ax.get_ylim()[1] * .9, "clean_holdout ->", color=INK2, fontsize=9)
ax.set_xticks(range(len(hw))); ax.set_xticklabels([str(f)[5:] for f in hw.fri], rotation=90, fontsize=8)
ax.set_ylabel("USD (book of all symbols)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Weekend P&L: grey = in-sample, blue = holdout, orange = the top-3 holdout weekends"); plt.show()
print(json.dumps(ev["topk_weekends"], indent=0))
'''),
        md_("### 2b. Weekend-cluster bootstrap of the total, with and without the top weekends"),
        code(r'''
b = pd.DataFrame(ev["bootstrap"]).T
b.index.name = "sample|engine|drop"; display(b[["n", "total", "lo95", "hi95", "p_le0"]])
'''),
        md_("### 2c. Asset × weekend heatmap (Q, USD; symbols ordered by total)"),
        code(r'''
hm = pd.read_csv(TAB / "heat_symbol_weekend.csv", index_col=0)
hm = hm.loc[hm.sum(1).sort_values(ascending=False).index]
v = np.nanpercentile(np.abs(hm.values), 99)
fig, ax = plt.subplots(figsize=(13, 15))
im = ax.imshow(hm.values, aspect="auto", cmap=DIV, norm=TwoSlopeNorm(0, -v, v), interpolation="nearest")
ax.set_yticks(range(len(hm))); ax.set_yticklabels([s.replace("USDT", "") for s in hm.index], fontsize=6.5)
ax.set_xticks(range(hm.shape[1])); ax.set_xticklabels([c[5:] for c in hm.columns], rotation=90, fontsize=7)
for j, c in enumerate(hm.columns):
    if pd.Timestamp(c).date() in TOP:
        ax.add_patch(plt.Rectangle((j - .5, -.5), 1, len(hm), fill=False, ec="#0b0b0b", lw=1.2))
ax.grid(False); plt.colorbar(im, ax=ax, fraction=.02, label="USD (blue gain, red loss; blank = not listed)")
ax.set_title("Symbol × weekend P&L (outlined: the top-3 holdout weekends)"); plt.show()
tc = pd.read_csv(TAB / "top3_contributors.csv"); display(tc)
'''),
        md_("## 3. Why those weekends\n\n### 3a. Trade patterns: two-way round trips, one-way fills that reverted, one-way fills that ran"),
        code(r'''
pt = pd.read_csv(TAB / "patterns.csv"); display(pt)
fig, ax = plt.subplots(figsize=(11, 3.8))
groups = ["in_sample", "rest_holdout", "top3"]; pats = ["two_way", "one_way_reverted", "one_way_ran"]
for k, pat in enumerate(pats):
    vals = [pt[(pt.group == g) & (pt.pattern == pat)].net.sum() for g in groups]
    ax.bar(np.arange(3) + (k - 1) * .27, vals, width=.25, color=PAL[k], label=pat, edgecolor="#fcfcfb")
ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(range(3)); ax.set_xticklabels(["in-sample (14 wk)", "other 20 holdout wk", "top-3 holdout wk"])
ax.set_ylabel("USD"); ax.legend(frameon=False); ax.set_title("P&L by trade pattern"); plt.show()
hw2 = w[w.segment != "forward"]
fig, ax = plt.subplots(figsize=(13, 3.5))
x = np.arange(len(hw2))
for k, pat in enumerate(pats):
    ax.bar(x + (k - 1) * .27, hw2[f"pnl_{pat}"], width=.25, color=PAL[k], label=pat)
ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(x); ax.set_xticklabels([str(f)[5:] for f in hw2.fri], rotation=90, fontsize=8)
ax.legend(frameon=False, fontsize=8); ax.set_ylabel("USD"); ax.set_title("Per weekend: good weekends = two-way + reverted; bad weekends = one-way runs"); plt.show()
'''),
        md_("### 3b. Weekend features: the top-3 holdout weekends vs the other 20 holdout weekends"),
        code(r'''
ct = pd.read_csv(TAB / "top3_vs_rest.csv"); display(ct)
wf = pd.read_csv(TAB / "weekend_features.csv"); wf["fri"] = pd.to_datetime(wf.fri).dt.date
m = wf.merge(w[["fri", "net_Q"]], on="fri"); m = m[m.segment != "forward"]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, (c, lab) in zip(ax, (("rev_share_reached", "mean reversion share (books that reached the level)"),
                            ("two_way_share", "share of books reaching BOTH S1 and B1"), ("btc_maxabs_bp", "BTC max |move| in W_q (bp)"))):
    for seg, col in (("llm_in_sample", MUTED), ("clean_holdout", PAL[0])):
        d = m[m.segment == seg]; a.scatter(d[c], d.net_Q, color=col, s=22, label=seg)
    d = m[m.fri.isin(TOP)]; a.scatter(d[c], d.net_Q, color=PAL[1], s=60, label="top-3", edgecolor="#0b0b0b")
    for r in d.itertuples(): a.annotate(str(r.fri)[5:], (getattr(r, c), r.net_Q), fontsize=8, color=INK2, xytext=(4, 2), textcoords="offset points")
    a.axhline(0, color=MUTED, lw=1); a.set_xlabel(lab); a.set_ylabel("weekend USD")
ax[0].legend(fontsize=8, frameon=False); plt.suptitle("Contemporaneous weekend features vs weekend P&L"); plt.tight_layout(); plt.show()
display(pd.DataFrame(ev["reversion_timing"]))
'''),
        md_("### 3c. Example paths: quotes, fills and the flatten (queue engine, as-traded prices)"),
        code(r'''
exm = pd.read_parquet(O / "examples.parquet")
keys = exm[["fri", "symbol", "pattern"]].drop_duplicates().values.tolist()
fig, axs = plt.subplots(2, 2, figsize=(14, 8)); axs = axs.ravel()
for a, (f, s, pat) in zip(axs, keys):
    d = exm[(exm.fri == f) & (exm.symbol == s)]; mid = d[d.kind == "mid"]; r0 = d.iloc[0]
    a.plot(mid.h, mid.price, color=PAL[0], lw=1.2, label="L2 mid (1 m)")
    a.axhline(r0.p_ref, color="#0b0b0b", lw=1, ls="--", label="P_ref (Friday close)")
    a.axhline(r0.s1, color=PAL[1], lw=1, ls=":", label="S1 = P_ref·e^{+32σ}"); a.axhline(r0.b1, color=PAL[2], lw=1, ls=":", label="B1 = P_ref·e^{−32σ}")
    fz = d[d.kind != "mid"]
    for kind, mk in (("exit", "X"),):
        e = fz[fz.kind == kind]; a.scatter(e.h, e.price, marker=mk, s=80, color="#0b0b0b", zorder=4, label="flatten at T_e")
    t = fz[fz.kind != "exit"]
    a.scatter(t[t.side < 0].h, t[t.side < 0].price, marker="v", s=70, color=PAL[1], edgecolor="#0b0b0b", zorder=5, label="sell fill")
    a.scatter(t[t.side > 0].h, t[t.side > 0].price, marker="^", s=70, color=PAL[2], edgecolor="#0b0b0b", zorder=5, label="buy fill")
    a.set_title(f"{s.replace('USDT','')} {f}: {pat}  (net {r0.net:+.3f} USD)", fontsize=10); a.set_xlabel("hours since Fri 20:00 ET")
axs[0].legend(fontsize=7, frameon=False, loc="best"); plt.tight_layout(); plt.show()
'''),
        md_("## 4. P&L decomposition: edge from the anchor, inventory drift to T_e, exit"),
        code(r'''
dc = pd.read_csv(TAB / "decomposition.csv"); display(dc[dc.by != "variance_share_of_y_lv"].drop(columns=[c for c in dc if c.startswith("vs_")]))
print("covariance share of traded y_lv explained by each component:", dc[dc.by == "variance_share_of_y_lv"][["vs_edge_ref_lv", "vs_drift_lv", "vs_exit_lv"]].to_dict("records"))
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for a, key, order in ((ax[0], "outcome", ["winner", "loser"]), (ax[1], "pattern", ["two_way", "one_way_reverted", "one_way_ran"])):
    d = dc[dc.by == key].set_index("group").loc[order]
    x = np.arange(len(d))
    for k, (c, lab) in enumerate((("edge_lv", "edge vs P_ref"), ("drift_lv", "inventory drift to T_e"), ("exit_lv", "exit + fees"), ("y_lv", "net"))):
        a.bar(x + (k - 1.5) * .2, d[c], width=.18, color=PAL[k] if k < 3 else "#0b0b0b", label=lab)
    a.set_xticks(x); a.set_xticklabels(order); a.axhline(0, color=MUTED, lw=1); a.set_ylabel("mean per traded symbol-weekend (L)")
ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("Winners vs losers"); ax[1].set_title("By pattern"); plt.show()
hw3 = w[w.segment != "forward"]
fig, ax = plt.subplots(figsize=(13, 3.5))
for k, c in enumerate(("edge_ref", "drift", "exit")):
    ax.bar(np.arange(len(hw3)) + (k - 1) * .27, hw3[c], width=.25, color=PAL[k], label=c)
ax.plot(np.arange(len(hw3)), hw3.net_Q, "o-", color="#0b0b0b", ms=4, lw=1, label="net")
ax.axhline(0, color=MUTED, lw=1); ax.set_xticks(range(len(hw3))); ax.set_xticklabels([str(f)[5:] for f in hw3.fri], rotation=90, fontsize=8)
ax.legend(frameon=False, fontsize=8, ncol=4); ax.set_ylabel("USD"); ax.set_title("Per weekend: edge is always earned; the drift decides"); plt.show()
'''),
        md_("""
## 5. Factor regressions (EXPLORATORY)

- **y** = symbol-weekend P&L in level units, `net / (lot_usd × 32σ_W)`, winsorised at 1/99%.
- Regressors are z-scored, with class dummies (base: us_stock).
- Standard errors are two-way clustered by weekend and symbol.
- C models use contemporaneous features (they explain P&L but cannot be traded). P models use predetermined features
  only.
"""),
        code(r'''
cf = pd.read_csv(TAB / "coefficients.csv")
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
for a, mname in zip(axs, ("C_all", "P_all")):
    d = cf[(cf.model == mname) & (cf["sub"] == "all")]
    facs = d[d.segment == "pooled"].sort_values("coef").factor.tolist()
    for k, (seg, col) in enumerate((("llm_in_sample", MUTED), ("clean_holdout", PAL[0]), ("pooled", "#0b0b0b"))):
        dd = d[d.segment == seg].set_index("factor").reindex(facs)
        y = np.arange(len(facs)) + (k - 1) * .25
        se = (dd.coef / dd.t).abs()
        a.errorbar(dd.coef, y, xerr=2 * se, fmt="o", color=col, ms=4, lw=1, label=seg)
    a.axvline(0, color=MUTED, lw=1); a.set_yticks(range(len(facs))); a.set_yticklabels(facs, fontsize=8)
    r2 = d.groupby("segment").r2.first().round(2).to_dict()
    a.set_title(f"{mname}: coef ± 2 SE (two-way clustered); R² {r2}", fontsize=9)
axs[0].legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()
for mname in ("C_all", "P_all", "P_sym"):
    d = cf[(cf.model == mname) & (cf["sub"] == "all")]
    print(mname); display(d.pivot_table(index=["factor", "timing"], columns="segment", values=["coef", "t"]).round(3))
for k, v in ev["regressions"].items():
    if any(s in k for s in ("raw_y", "bars_B", "wk_cluster")):
        print(k, "R2", round(v["r2"], 3), {a: round(b, 1) for a, b in v["t"].items() if a != "const"})
'''),
        md_("### 5b. Predetermined factors, in-sample → holdout only (sign fixed in-sample; Holm over the 11 factors)"),
        code(r'''
po = ev["predetermined_oos"]
u = pd.DataFrame(po["univariate"]).T[["is_coef", "is_t", "sign", "ho_spread_lv", "ho_t", "ho_p_one", "holm", "ho_spread_usd", "pooled_ho_slope_t"]]
display(u)
display(pd.DataFrame(po["weekend_level"]).T)
display(pd.DataFrame({k: v for k, v in po["multi"].items() if isinstance(v, dict)}).T)
print("multiple-testing count:", ev["multiple_testing"])
'''),
        md_("""
### 5c. One causal lead: when the fill happens

Each fill is held to T_e and marked at the T_e mid. The table and chart below show the result by hours since W_q start.
After that comes the counterfactual "quote only during the first c hours, then hold".
"""),
        code(r'''
ft = pd.read_csv(TAB / "fill_timing.csv"); display(ft)
order = ["(0.0, 3.0]", "(3.0, 6.0]", "(6.0, 12.0]", "(12.0, 24.0]", "(24.0, 36.0]", "(36.0, 45.5]"]
fig, ax = plt.subplots(1, 2, figsize=(14, 3.8))
for k, (seg, smp) in enumerate((("llm_in_sample", "all"), ("clean_holdout", "all"), ("clean_holdout", "ex_top3"))):
    d = ft[(ft.segment == seg) & (ft["sample"] == smp)].set_index("hbin").reindex(order)
    ax[0].bar(np.arange(6) + (k - 1) * .27, d.to_te_lv, width=.25, color=[MUTED, PAL[0], PAL[1]][k], label=f"{seg} ({smp})")
ax[0].axhline(0, color=MUTED, lw=1); ax[0].set_xticks(range(6)); ax[0].set_xticklabels(order, fontsize=8)
ax[0].set_xlabel("hours since Fri 20:00 ET"); ax[0].set_ylabel("mean P&L to T_e per fill (L)"); ax[0].legend(frameon=False, fontsize=8)
ax[0].set_title("Early dislocations revert; Saturday-afternoon/Sunday ones persist")
cu = pd.read_csv(TAB / "cutoff.csv"); cu = cu[cu.segment != "forward"]
for seg, col in (("llm_in_sample", MUTED), ("clean_holdout", PAL[0])):
    d = cu[cu.segment == seg]; ax[1].plot(d.cutoff_h, d.diff_per_sw, "o-", color=col, label=seg)
ax[1].axhline(0, color=MUTED, lw=1); ax[1].set_xlabel("stop adding after c hours (45.5 = F0)"); ax[1].set_ylabel("USD per symbol-weekend vs F0")
ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("Cutoff counterfactual (EXPLORATORY)"); plt.show()
display(cu)
'''),
        md_("""
## 6. Reading

**What the edge is.**
- R\\* captures the anchor distance on every fill: edge_ref = +272 USD over 37 weekends, about 1.7 L per traded
  symbol-weekend.
- The inventory left at T_e gives back −235 (drift), and the exit costs −7.6.
- So the P&L is a bet that weekend deviations from the Friday close come back by Sunday 17:00 ET.
- When they come back, the book collects either a two-way round trip (S1 and B1 both fill) or a one-way fill that
  reverts. When they don't, it loses the full run.

**Winners and losers.**
- Winners and losers earn about the same edge (2.0 vs 1.3 L).
- Inventory drift separates them (−0.8 vs −2.3 L).
- The exit (−0.07 L) is irrelevant.

**Where.**
- P&L is spread across many assets. The top 10 symbols make 49% of the total and 31 symbols are needed to reach it.
- That is *less* concentrated than a within-weekend permutation null (top-10 null median 59%, p 0.98).
- Per-symbol skill does not persist: the in-sample vs holdout Spearman is −0.07, and holdout half 1 vs half 2 is 0.00.
- Asset identity is noise around a common weekend factor. us_stock carries the total because it has 1,520 of the
  2,248 symbol-weekends, not because its per-book edge is larger.

**When.**
- Three holdout weekends (08-21, 10-23, 12-04) make +34.2 USD. The other 20 lose −11.7.
- The weekend-cluster bootstrap 95% interval of the 37-weekend Q total is [−21.6, +86.7], with P(total ≤ 0) = 0.14.
  Without the top 3 weekends, P(total ≤ 0) = 0.63.
- What sets the top weekends apart is contemporaneous:
  - large two-way swings: 34% of books reached both S1 and B1, vs 10%;
  - near-complete reversion to the Friday close by T_e: reversion share 0.91 vs 0.44;
  - in all three, the equity move was a dip that was bought back;
  - 12-04 also had the largest BTC swing in the sample (max |move| 1,790 bp); the other two had ordinary BTC weekends.
- The worst weekends (09-11, 10-16, 07-03, 11-20) are one-way runs that never came back.

**Predetermined factors.**
- No variable known at the Friday close picks the good weekends or assets in-sample → holdout:
  - 0 of 11 symbol factors pass Holm;
  - the linear, tree and GBM predictions do no better than chance (the linear model's top tercile *under*-performs,
    t −2.7);
  - weekend-level GDELT, news volume, Friday QQQ move, Friday vol and last week's P&L all have holdout rank
    correlations ≤ |0.25|.

**The only lead is causal and intra-weekend.**
- Fills in the first ~12 h of W_q (Fri 20:00 → Sat 08:00 ET) earn +0.5..0.9 L to T_e in the holdout, including outside
  the top 3 weekends. Fills between 12 h and 36 h lose.
- The difference is +0.54 L per weekend (t 2.8) in the holdout, but only +0.11 (t 0.3) in-sample.
- "Stop adding after 12 h" would have made +38 vs +23 USD in the holdout (+0.008 per symbol-weekend, t 1.0) and +0.012
  (t 1.2) in-sample.
- But the in-sample-optimal cutoff (3 h) adds nothing in the holdout.
- This is a forward-only hypothesis (H-MMATTR-F1), not a finding.
"""),
    ]


BUILD = {"15_pnl_attribution": nb15}


def build(execute: bool = True) -> None:
    for name, fn in BUILD.items():
        nb = nbf.v4.new_notebook(cells=fn(), metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
        if execute:
            ExecutePreprocessor(timeout=900, kernel_name="python3", startup_timeout=300).preprocess(nb, {"metadata": {"path": str(ROOT)}})
        nbf.write(nb, NB / f"{name}.ipynb")
        print("wrote", name, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    a = ap.parse_args(argv)
    build(not a.no_exec)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
