"""Build and execute the XSEW research notebooks (research/notebooks/xsew/01..06) from precomputed artefacts.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsew_notebooks [--only 01 02 ...] [--no-exec]

Every number comes from data/research/xsew (panels, feature arrays, Rust book outputs, eval.json, configs.parquet,
snapshot.json). Nothing here is fitted or selected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "research" / "notebooks" / "xsew"

SETUP = r'''
import ai_trader  # first: opts the kernel out of Windows power throttling under the governor
import json, math, warnings
from datetime import date
import numpy as np, pandas as pd, polars as pl
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from ai_trader.research import xsew_data as XD, xsew_features as XF, xsew_book as XB, xsew_eval as XE
OUT = XD.OUT
EV = json.loads((OUT / "eval.json").read_text())
plt.rcParams.update({"figure.dpi": 72, "figure.figsize": (11, 4), "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 180); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 3)
SEGS = ["llm_in_sample", "clean_holdout"]
CUT = pd.Timestamp("2026-07-01")
def todate(d): return pd.to_datetime(np.asarray(d, dtype="int64"), unit="D")
def shade(ax): ax.axvspan(CUT, pd.Timestamp("2026-12-14"), color="#c0392b", alpha=.07, label="clean_holdout")
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def nb01() -> list:
    return [
        md("""# XSEW 01: universe and data

Block XSEW (H-XSEW-1..22, registered 2026-12-14 before any result). Lake Bybit linear 1h last-price bars and the lake funding
table, `Lake.read_asof` at AS_OF 2026-12-14 00:00 UTC. 4h and 1d bars are complete UTC groups of 1h bars.

* **U_PIT** (primary): crypto perps with >= 90 days of history, trailing-30-day median daily turnover >= 20 M USD, top 15 by
  trailing-30-day mean turnover, recomputed at every rebalance; >= 10 eligible names or the book is flat.
* **U_L**: the 23 trend perps, no turnover floor. **T**: 16 TradFi perps (descriptive). **U_IX**: 196 names of the IX daily
  cache (breadth check, survivors).
* Segments by P&L day: `llm_in_sample` < 2026-07-01 <= `clean_holdout`."""),
        code(SETUP),
        md("## 1. Panel coverage"),
        code(r'''
meta = json.loads((OUT / "panels_meta.json").read_text())
for name in ("lake", "tradfi", "ix"):
    m = meta[name]
    print(f"{name}: {m['K']} symbols, rows {m['rows']}, {m['start'][:10]} .. {m['end'][:16]}")
cov = pd.DataFrame(meta["lake"]["symbols"]).T[["first", "last", "bars", "missing_in_life", "funding_n"]]
cov["first"] = cov["first"].str[:10]; cov["last"] = cov["last"].str[:16]
cov.sort_values("first")
'''),
        md("""The lake's long histories are the 23 trend perps; the other crypto perps start 2026-11-05 and never reach the 90-day
history floor inside the sample, so U_PIT is in practice a turnover-ranked subset of the trend universe. The candidate list
is today's lake list: survivorship is disclosed, not corrected."""),
        md("## 2. Eligible names over time (daily grid)"),
        code(r'''
d1 = XF.read_grid("lake_1d")
days = todate(d1["i64"]["day"])
fig, ax = plt.subplots()
ax.plot(days, d1["f64"]["elig_pit"].sum(1), label="U_PIT eligible")
ax.plot(days, d1["f64"]["elig_l"].sum(1), label="U_L eligible", alpha=.7)
ax.axhline(XB.MIN_NAMES, color="k", ls=":", label="minimum 10")
shade(ax); ax.set_ylabel("names"); ax.legend(); ax.set_title("Eligible names at each daily signal"); plt.show()
print("first day with >= 10 U_PIT names:", days[np.argmax(d1["f64"]["elig_pit"].sum(1) >= 10)].date(), "| study start", EV["start"])
'''),
        md("## 3. Membership of U_PIT (share of daily rebalances each symbol is eligible)"),
        code(r'''
syms = d1["meta"]["syms"]
seg = np.where(d1["i64"]["day"] < XE.CUT_DAY, "llm_in_sample", "clean_holdout")
mem = pd.DataFrame({s: [d1["f64"]["elig_pit"][seg == g, j].mean() for g in SEGS] for j, s in enumerate(syms)}, index=SEGS).T
mem = mem[(mem > 0).any(axis=1)].sort_values("llm_in_sample", ascending=False)
mem.plot.barh(figsize=(9, 7)); plt.title("Share of daily rebalances in U_PIT"); plt.show()
'''),
        md("## 4. Turnover and cost tiers"),
        code(r'''
med = np.where(d1["f64"]["elig_pit"] > 0.5, d1["f64"]["medto"], np.nan) / 1e6
fig, ax = plt.subplots()
ax.plot(days, np.nanmin(med, 1), label="least liquid eligible"); ax.plot(days, np.nanmedian(med, 1), label="median eligible")
ax.set_yscale("log"); ax.set_ylabel("30d median daily turnover, M USD"); shade(ax); ax.legend(); plt.show()
ctk = np.where(d1["f64"]["elig_pit"] > 0.5, d1["f64"]["ctk"] * 1e4, np.nan)
print("cost per unit traded (bp), eligible names: mean", round(np.nanmean(ctk), 2), "| share liquid tier (7.5 bp):", round(np.nanmean(ctk < 8), 3))
'''),
        md("## 5. Funding rates of the eligible names"),
        code(r'''
f = np.where(d1["f64"]["elig_pit"] > 0.5, d1["f64"]["fund"], np.nan)  # sum of rates over the day's holding interval
fig, ax = plt.subplots()
ax.plot(days, pd.Series(np.nanmean(f, 1)).rolling(30).mean() * 365, label="cross-sectional mean (annualised, 30d avg)")
ax.plot(days, pd.Series(np.nanstd(f, 1)).rolling(30).mean() * 365, label="cross-sectional sd (annualised, 30d avg)")
shade(ax); ax.legend(); ax.set_title("Funding paid by a long, per year"); plt.show()
'''),
    ]


def nb02() -> list:
    return [
        md("""# XSEW 02: hierarchical EWMA trend states

Per timeframe tau in {1h, 4h, 1d}: EWMA of log close on completed tau-bars, half-life 12 tau-bars (12 h, 2 d, 12 d).
`slope` = change of the log EWMA over 6 tau-bars and `d` = log price minus the EWMA, both in sigma_tau units
(sigma_1h = EWMA vol, half-life 168 h; sigma_tau = sigma_1h sqrt(hours)). State +1 if slope > 0 and price above, -1 if both
negative, else 0. Aggregations: H1 top-down gate, H2e/H2h weighted composite, H3e/H3h continuous, H4 full alignment, H0 the
single 1d control."""),
        code(SETUP),
        code(r'''
d1 = XF.read_grid("lake_1d"); f = d1["f64"]; syms = d1["meta"]["syms"]; days = todate(d1["i64"]["day"])
el = f["elig_l"] > 0.5
'''),
        md("## 1. States by asset x time (H2e, daily signals, last 540 days; grey = not eligible)"),
        code(r'''
k0 = len(days) - 540
cols = [j for j, s in enumerate(syms) if s in XD.UNIVERSE_L]
M = np.where(el[k0:, cols], f["score_H2e"][k0:, cols], np.nan).T
fig, ax = plt.subplots(figsize=(13, 6))
cm = plt.cm.RdYlGn.copy(); cm.set_bad("#dddddd")
im = ax.imshow(M, aspect="auto", cmap=cm, vmin=-1, vmax=1, interpolation="nearest")
ax.set_yticks(range(len(cols))); ax.set_yticklabels([syms[j] for j in cols], fontsize=8)
xt = np.linspace(0, M.shape[1] - 1, 10).astype(int); ax.set_xticks(xt); ax.set_xticklabels([str(days[k0 + i].date()) for i in xt], rotation=30)
plt.colorbar(im, label="H2e = mean of the three states"); ax.set_title("Hierarchical EWMA composite H2e"); plt.show()
'''),
        md("## 2. One asset: the three states and their aggregation (BTC, last 365 days)"),
        code(r'''
j = syms.index("BTCUSDT"); k0 = len(days) - 365
fig, axs = plt.subplots(4, 1, figsize=(12, 7), sharex=True)
for ax, t in zip(axs, ("1h", "4h", "1d")):
    ax.step(days[k0:], f[f"state_{t}"][k0:, j], where="post"); ax.set_ylabel(t); ax.set_ylim(-1.3, 1.3)
for a in ("H1", "H2h", "H3e"):
    axs[3].plot(days[k0:], f[f"score_{a}"][k0:, j] / np.nanmax(np.abs(f[f"score_{a}"][:, j])), label=a, lw=1)
axs[3].legend(ncol=3); axs[3].set_ylabel("scaled score"); plt.show()
'''),
        md("## 3. How often are the timeframes aligned? (eligible U_L names, all daily signals)"),
        code(r'''
rows = []
for s_name, m in (("llm_in_sample", d1["i64"]["day"] < XE.CUT_DAY), ("clean_holdout", d1["i64"]["day"] >= XE.CUT_DAY)):
    mm = el & m[:, None]
    st = {t: f[f"state_{t}"][mm] for t in ("1h", "4h", "1d")}
    rows.append({"segment": s_name, **{f"P({t}=+1)": np.mean(st[t] == 1) for t in st}, **{f"P({t}=-1)": np.mean(st[t] == -1) for t in st},
                 "P(all +1)": np.mean((st["1h"] == 1) & (st["4h"] == 1) & (st["1d"] == 1)),
                 "P(all -1)": np.mean((st["1h"] == -1) & (st["4h"] == -1) & (st["1d"] == -1)),
                 "corr(1h,1d)": np.corrcoef(st["1h"], st["1d"])[0, 1], "corr(4h,1d)": np.corrcoef(st["4h"], st["1d"])[0, 1]})
pd.DataFrame(rows).set_index("segment")
'''),
        md("## 4. Score distributions and cross-sectional breadth"),
        code(r'''
fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
for ax, a in zip(axs, ("H2e", "H3e", "H1")):
    ax.hist(f[f"score_{a}"][el], bins=41); ax.set_title(a)
plt.show()
br = np.where(el, f["score_H2e"], np.nan)
fig, ax = plt.subplots()
ax.plot(days, pd.Series(np.nanmean(br > 0, 1)).rolling(7).mean(), label="share with H2e > 0 (uptrend)")
ax.plot(days, pd.Series(np.nanmean(br < 0, 1)).rolling(7).mean(), label="share with H2e < 0 (downtrend)")
shade(ax); ax.legend(); ax.set_title("Breadth of the trend states (7-day mean)"); plt.show()
'''),
        md("## 5. Rank persistence (Spearman of the H2e cross-section day to day) and ranker agreement"),
        code(r'''
from scipy.stats import spearmanr
def xs_corr(a, b):
    out = []
    for r in range(len(a)):
        m = el[r] & np.isfinite(a[r]) & np.isfinite(b[r])
        out.append(spearmanr(a[r][m], b[r][m])[0] if m.sum() >= 8 else np.nan)
    return np.array(out)
pers = xs_corr(f["score_H3e"][1:], f["score_H3e"][:-1])
print("mean day-to-day Spearman of H3e:", round(np.nanmean(pers), 3))
tab = {b: np.nanmean(xs_corr(f["score_H3e"], f[f"score_{b}"])) for b in ("H0", "XSMOM7", "XSMOM30", "TSMOM30", "ZOO_EW", "LV30")}
pd.Series(tab, name="mean cross-sectional Spearman with H3e").to_frame()
'''),
        md("""H3e is close to XSMOM / TSMOM / zoo_ew in the cross-section: a multi-timeframe EWMA distance with a slope filter is, as a
ranking, mostly another past-return ranking. Whether it ranks *better* is notebooks 03-05."""),
    ]


def nb03() -> list:
    return [
        md("""# XSEW 03: rankings, legs and benchmarks

Books per rebalance: S-mode = long the top q names with score > 0, short the bottom q with score < 0 (the user's rule);
X-mode = pure ranking (always q a side). Execution one hour after the signal; taker 5.5 bp + tier slip per unit of traded
notional; funding at every settlement. P&L per unit of capital, simple returns, not compounded. Primary config (fixed ex ante):
U_PIT, H2e, B0, q 5, daily, EW, dollar-neutral, S-mode."""),
        code(SETUP),
        md("## 1. Primary book: gross, net of fees, net of fees and funding"),
        code(r'''
rows = []
for h, lab in (("H1", "primary 1d (H-XSEW-1)"), ("H2", "same, 4h (H-XSEW-2)"), ("H3", "same on U_L (H-XSEW-3)")):
    for s in SEGS:
        e = EV[h][s]
        rows.append({"book": lab, "segment": s, "SR gross": e["gross"]["sharpe"], "SR net fees": e["net_fee"]["sharpe"],
                     "SR net fees+funding": e["net_fund"]["sharpe"], "ann net": e["net_fund"]["ann_mean"], "NW t": e["net_fund"]["t"],
                     "fees / yr": e["fee_ann"], "funding / yr": e["fund_ann"], "gross long / yr": e["gross_long_ann"], "gross short / yr": e["gross_short_ann"],
                     "days": e["net_fund"]["n"]})
pd.DataFrame(rows).set_index(["book", "segment"])
'''),
        md("## 2. Cumulative P&L (daily grid, U_PIT)"),
        code(r'''
R = EV["robust"]; d = pd.to_datetime(R["days"])
fig, ax = plt.subplots(figsize=(12, 4.5))
for k, lab in (("cum_primary", "L-S primary (net)"), ("cum_lo", "long-only top 5 (net)"), ("cum_ew", "EW universe long-only (net)"),
               ("cum_so", "short-only bottom 5 (net)"), ("cum_xsmom", f"XS momentum {EV['H7']['xsmom_star']} X-mode (net)")):
    ax.plot(d, np.array(R[k], dtype=float), label=lab)
shade(ax); ax.legend(fontsize=8); ax.set_ylabel("cumulative P&L per unit capital"); plt.show()
'''),
        md("## 3. Long leg vs short leg, and the benchmarks (annualised Sharpe; ls = long-short, lo = long-only, so = short-only)"),
        code(r'''
rows = []
for k, v in EV["legs_table"].items():
    for s in SEGS:
        if s in v:
            r = {"book": k, "segment": s}; r.update({kk: vv for kk, vv in v[s].items()})
            rows.append(r)
lt = pd.DataFrame(rows).set_index(["book", "segment"])
lt[[c for c in lt.columns if not c.endswith("_ann")]]
'''),
        code(r'''
lt[[c for c in lt.columns if c.endswith("_ann")]].loc[[i for i in lt.index if i[0].startswith("1d")]]
'''),
        md("## 4. Legs against the universe and BTC (H-XSEW-4..6)"),
        code(r'''
rows = []
for s in SEGS:
    rows.append({"segment": s, "LO - EW mean/yr": EV["H4"][s]["excess"]["ann_mean"], "t": EV["H4"][s]["excess"]["t"],
                 "SO + EW mean/yr": EV["H5"][s]["excess"]["ann_mean"], "t ": EV["H5"][s]["excess"]["t"],
                 "LO alpha vs BTC /yr": EV["H6"][s]["alpha_ann"], "t alpha": EV["H6"][s]["t"], "LO beta": EV["H6"][s]["beta"],
                 "EW alpha vs BTC /yr": EV["H6"][s]["ew_alpha"]["alpha_ann"], "EW beta": EV["H6"][s]["ew_alpha"]["beta"]})
pd.DataFrame(rows).set_index("segment")
'''),
        md("## 5. Market exposure of the books (OLS on BTC's and on the EW universe's daily return, Newey-West)"),
        code(r'''
rows = []
for k, v in EV["beta"].items():
    for s in SEGS:
        rows.append({"book": k, "segment": s, "beta BTC": v[s]["beta"], "alpha/yr": v[s]["alpha_ann"], "t alpha": v[s]["t"], "R2": v[s]["r2"]})
for k, v in EV["beta_vs_ew"].items():
    for s in SEGS:
        rows.append({"book": k + " vs EW", "segment": s, "beta BTC": v[s]["beta"], "alpha/yr": v[s]["alpha_ann"], "t alpha": v[s]["t"], "R2": v[s]["r2"]})
pd.DataFrame(rows).set_index(["book", "segment"])
'''),
        md("## 6. vs plain XS momentum, the state condition and spec A as a ranker (H-XSEW-7, 10, 11; Sharpe differences, paired bootstrap)"),
        code(r'''
rows = []
for h, lab in (("H7", f"primary - XSMOM* ({EV['H7']['xsmom_star']}, X)"), ("H10", "S-mode - X-mode (H2e)"), ("H11", "primary - ZOO_EW (S)"), ("H8", "multi-TF mean - H0")):
    for s in SEGS:
        e = EV[h][s]; rows.append({"comparison": lab, "segment": s, "SR a": e["sr_a"], "SR b": e["sr_b"], "diff": e["diff"], "t": e["t"],
                                   "Holm p": EV["fam_cmp"][s][h]})
pd.DataFrame(rows).set_index(["comparison", "segment"])
'''),
        code(r'''
pd.DataFrame({s: EV["H8"][s]["per_agg"] for s in SEGS}).rename_axis("aggregation (q5, 1d, EW, DN, B0, S-mode) Sharpe")
'''),
        md("## 7. The whole benchmark grid (1d, U_PIT, net of fees and funding, annualised Sharpe)"),
        code(r'''
T = pl.read_parquet(OUT / "configs.parquet").to_pandas()
b = T[(T.grid == "lake_1d") & (T.univ == "pit") & (T.brk == "B0") & (T["mode"] != "EW")]
piv = b.pivot_table(index=["ranker", "mode"], columns=["q", "neut"], values="ls_fund_sr_llm", aggfunc="mean")
piv
'''),
        code(r'''
b.pivot_table(index=["ranker", "mode"], columns=["q", "neut"], values="ls_fund_sr_cle", aggfunc="mean")
'''),
    ]


def nb04() -> list:
    return [
        md("""# XSEW 04: volatility-breakout confirmation

Breakout states on the rebalance timeframe's completed bars: B1 Donchian (20, 55), B2 Keltner (EWMA +- 1 / 2 ATR), B3 range
expansion (TR > 1.5 / 2 ATR in the trend direction, live 6 bars), B4 realised-vol expansion RV(24h)/RV(30d) > 1 / 1.5
(non-directional), B5 squeeze -> release (TTM / bottom-20% width, live 6 bars). Long names need +1, short names -1 (B4: both
need expansion). H-XSEW-9 compares each breakout with B0 on constant-vol streams, averaged over the 56 configs of a rebalance
speed (7 aggregations x 2 q x 2 weights x 2 neutralities) and the type's two parameters."""),
        code(SETUP),
        md("## 1. H-XSEW-9 cells (mean of z(B) - z(B0) per day; Newey-West t; Holm over the comparison family)"),
        code(r'''
rows = []
for c, v in EV["H9"]["cells"].items():
    for s in SEGS:
        rows.append({"cell": c, "segment": s, "mean dz": v[s]["mean"], "NW t": v[s]["t"], "Holm p": EV["fam_cmp"][s][f"H9:{c}"],
                     "mean SR with breakout": v[s]["sr_brk_mean"], "mean SR B0": v[s]["sr_b0_mean"]})
pd.DataFrame(rows).set_index(["cell", "segment"])
'''),
        md("## 2. Aggregation x breakout (mean net Sharpe over q, weights, neutrality; U_PIT, S-mode)"),
        code(r'''
T = pl.read_parquet(OUT / "configs.parquet").to_pandas()
S = T[(T.univ == "pit") & (T["mode"] == "S") & (T.ranker.isin(XF.AGGS))]
for g in ("lake_1d", "lake_4h"):
    for col, lab in (("ls_fund_sr_llm", "llm_in_sample"), ("ls_fund_sr_cle", "clean_holdout")):
        p = S[S.grid == g].pivot_table(index="ranker", columns="brk", values=col, aggfunc="mean")
        fig, ax = plt.subplots(figsize=(12, 3.2))
        im = ax.imshow(p.values, cmap="RdYlGn", vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_xticks(range(p.shape[1])); ax.set_xticklabels(p.columns, rotation=30); ax.set_yticks(range(p.shape[0])); ax.set_yticklabels(p.index)
        for (i, j), v in np.ndenumerate(p.values): ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        plt.colorbar(im); ax.set_title(f"{g}: mean net Sharpe, {lab}"); plt.show()
'''),
        md("## 3. How much do the breakout filters thin the book? (mean names held per leg, LS active share)"),
        code(r'''
S.groupby(["grid", "brk"])[["n_long_mean", "n_short_mean", "ls_active_share", "ls_turnover_per_day"]].mean().unstack(0)
'''),
        md("## 4. Breakouts in the long-only book (the deployable leg): long-only net Sharpe by breakout"),
        code(r'''
p = S[S.neut == "DN"].pivot_table(index="brk", columns="grid", values=["lo_fund_sr_llm", "lo_fund_sr_cle"], aggfunc="mean")
p
'''),
        md("## 5. Full grid table (every U_PIT S-mode config; sortable)"),
        code(r'''
cols = ["grid", "ranker", "brk", "q", "wt", "neut", "ls_gross_sr_llm", "ls_fee_sr_llm", "ls_fund_sr_llm", "ls_fund_sr_cle", "lo_fund_sr_llm", "lo_fund_sr_cle", "ls_fund_ann_all", "n_long_mean", "n_short_mean"]
S[cols].sort_values("ls_fund_sr_llm", ascending=False).head(25)
'''),
        code(r'''
S[cols].sort_values("ls_fund_sr_llm", ascending=True).head(10)
'''),
    ]


def nb05() -> list:
    return [
        md("""# XSEW 05: CPCV, PBO, DSR, SPA and robustness over time

Selection sets: S_1d and S_4h = the 616 U_PIT S-mode EWMA configs of one rebalance speed (selection never mixes speeds:
VOLTF trap 2). Comparisons use Sharpe differences (scale-free; VOLTF trap 1). Selection only on `llm_in_sample`; embargo 5 days."""),
        code(SETUP),
        md("## 1. Validation summary"),
        code(r'''
rows = []
for g in ("1d", "4h"):
    v = EV["validation"][g]
    rows.append({"set": g, "K": v["K"], "IS best": v["is_best"]["id"], "IS best SR": v["is_best"]["sr_is"],
                 "IS best holdout SR": v["is_best"]["holdout"]["sharpe"], "holdout t": v["is_best"]["holdout"]["t"],
                 "CPCV median path SR": v["cpcv"]["median"], "paths > 0": f'{v["cpcv"]["n_pos"]}/{v["cpcv"]["n_paths"]}',
                 "purged 10-fold OOS SR": v["pkf"]["oos_sr_ann"], "PBO": v["pbo"]["pbo"],
                 "DSR (N 3015)": v["dsr"]["N3015"]["dsr"], f"DSR (N {v['K']})": v["dsr"][f"N{v['K']}"]["dsr"], "SR0 (N 3015)": v["dsr"]["N3015"]["sr0_ann"],
                 "SPA p vs XSMOM30": v["spa"]["p_spa"], "RC p": v["spa"]["p_rc"], "SPA best": v["spa"]["best_id"],
                 "EW grid SR IS": v["ew_grid"]["llm_in_sample"]["sharpe"], "EW grid SR HO": v["ew_grid"]["clean_holdout"]["sharpe"]})
pd.DataFrame(rows).set_index("set").T
'''),
        md("## 2. Distribution of in-sample Sharpe across the set, and CPCV paths"),
        code(r'''
T = pl.read_parquet(OUT / "configs.parquet").to_pandas()
S = T[(T.univ == "pit") & (T["mode"] == "S") & (T.ranker.isin(XF.AGGS))]
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, g in zip(axs, ("lake_1d", "lake_4h")):
    ax.hist(S[S.grid == g].ls_fund_sr_llm, bins=40, alpha=.7, label="llm_in_sample"); ax.hist(S[S.grid == g].ls_fund_sr_cle, bins=40, alpha=.6, label="clean_holdout")
    ax.set_title(f"{g}: net Sharpe across 616 configs"); ax.legend()
plt.show()
fig, ax = plt.subplots(figsize=(8, 3.5))
for g in ("1d", "4h"):
    ax.plot(sorted(EV["validation"][g]["cpcv"]["path_sr_ann"]), "o-", label=f"S_{g} CPCV paths")
ax.axhline(0, color="k", lw=.8); ax.legend(); ax.set_ylabel("OOS Sharpe"); plt.show()
'''),
        md("## 3. In-sample vs holdout Sharpe per config (does in-sample rank carry over?)"),
        code(r'''
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, g in zip(axs, ("lake_1d", "lake_4h")):
    s = S[S.grid == g]
    ax.scatter(s.ls_fund_sr_llm, s.ls_fund_sr_cle, s=6, alpha=.5)
    from scipy.stats import spearmanr
    ax.set_title(f"{g}: Spearman IS vs HO = {spearmanr(s.ls_fund_sr_llm, s.ls_fund_sr_cle, nan_policy='omit')[0]:.2f}")
    ax.set_xlabel("llm_in_sample SR"); ax.set_ylabel("clean_holdout SR"); ax.axhline(0, c="k", lw=.6); ax.axvline(0, c="k", lw=.6)
plt.show()
'''),
        md("## 4. Anchored walk-forward re-selection vs holding the grid (H-XSEW-16)"),
        code(r'''
for g in ("1d", "4h"):
    wf = EV["validation"][g]["wf"]
    print(g, "picks:", [(p["test"], p["id"], round(p["train_sr"], 2)) for p in wf["picks"]])
    print("   OOS SR", round(wf["oos"]["sharpe"], 2), "vs EW grid", round(wf["oos_ew"]["sharpe"], 2), "| holdout pick", wf["holdout_pick"],
          "SR", round(wf["holdout"]["sharpe"], 2), "vs EW grid", round(wf["holdout_ew"]["sharpe"], 2))
'''),
        md("## 5. Nested 'recently robust' meta-filter (H-XSEW-17)"),
        code(r'''
rows = []
for g in ("1d", "4h"):
    m = EV["validation"][g]["meta"]
    for s in SEGS:
        rows.append({"set": g, "segment": s, "filtered SR": m[s]["filtered"]["sharpe"], "all SR": m[s]["all"]["sharpe"],
                     "diff": m[s]["diff"]["diff"], "t": m[s]["diff"]["t"], "random-filter p": m[s]["p_random"], "mean eligible share": m["share"]})
pd.DataFrame(rows).set_index(["set", "segment"])
'''),
        md("## 6. Parameter stability across years (H-XSEW-18)"),
        code(r'''
for g in ("1d", "4h"):
    st = EV["validation"][g]["stability"]
    print(g, "yearly best:", list(zip(st["years"], st["best"])))
    print("   modal aggregation", st["modal_agg"], st["modal_count"], "| consecutive-year Spearman", [round(x, 2) for x in st["spearman"]],
          "mean", round(st["mean_spearman"], 3), "perm p", st["perm_p"])
pd.DataFrame(EV["validation"]["1d"]["stability"]["agg_mean_sr_by_year"]).rename_axis("mean SR of the aggregation's configs (S_1d)")
'''),
        md("## 7. Robustness over time: rolling 180-day Sharpe and yearly Sharpe"),
        code(r'''
R = EV["robust"]; d = pd.to_datetime(R["days"])
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(d, np.array(R["primary_roll180"], dtype=float), label="primary L-S"); ax.plot(d, np.array(R["lo_excess_roll180"], dtype=float), label="long-only top 5 minus EW")
ax.axhline(0, c="k", lw=.7); shade(ax); ax.legend(); ax.set_ylabel("rolling 180d Sharpe"); plt.show()
pd.DataFrame({k: {y: v["sharpe"] for y, v in R["yearly"][k].items()} for k in R["yearly"]}).rename_axis("year (net Sharpe)")
'''),
    ]


def nb06() -> list:
    return [
        md("""# XSEW 06: synthesis

Registered verdicts (H-XSEW-1..22), regimes, sensitivities, TradFi and the breadth check, and today's ranking snapshot
(descriptive only)."""),
        code(SETUP),
        md("## 1. Verdicts"),
        code(r'''
V = XE.verdicts(EV)
reg = {}
import yaml
regy = yaml.safe_load((XD.ROOT / "research" / "hypotheses.yaml").read_text(encoding="utf-8"))
regy = regy.get("hypotheses", regy)
pd.DataFrame([{"id": k, "title": regy[k]["title"], "llm_in_sample": v.get("llm_in_sample", "-"), "clean_holdout": v.get("clean_holdout", "-"), "pooled": v["pooled"]}
              for k, v in V.items()]).set_index("id")
'''),
        md("## 2. Regime decomposition (BTC v0 cell at the 00:00 signal; per-cell annualised mean, shrunk w = days/(days+30))"),
        code(r'''
rows = []
for s in SEGS:
    for c, v in EV["H19"][s]["per_cell"].items():
        lo = EV["H19"][s]["per_cell_lo"].get(c, {})
        rows.append({"segment": s, "cell": c, "days": v["days"], "L-S ann": v["mean_ann"], "L-S shrunk": v["shrunk_ann"], "L-S SR": v["sharpe"],
                     "LO-EW ann": lo.get("mean_ann"), "LO-EW SR": lo.get("sharpe")})
print({s: {k: EV["H19"][s][k] for k in ("diff", "t", "mean_trend", "mean_range", "days_trend", "days_range")} for s in SEGS})
pd.DataFrame(rows).set_index(["segment", "cell"])
'''),
        md("## 3. Funding (H-XSEW-20) and sensitivities (zero delay, maker costs, slower EWMA set)"),
        code(r'''
print("funding of the primary L-S book (annualised, NW t, share of |gross|):", {s: (round(EV["H20"][s]["ann_mean"], 4), round(EV["H20"][s]["t"], 2), round(EV["H20"][s]["fund_share_of_abs_gross"], 3)) for s in SEGS})
'''),
        code(r'''
pd.DataFrame({**{g: {s: EV["sens"][g][s]["sharpe"] for s in SEGS} for g in EV["sens"]},
              "primary (1h delay, taker, hl 12)": {s: EV["H1"][s]["net_fund"]["sharpe"] for s in SEGS}}).T
'''),
        md("## 4. TradFi perps (descriptive) and the IX breadth check"),
        code(r'''
rows = []
for k, v in EV["H21"]["all_books"].items():
    rows.append({"book": k, **{f"SR {s[:3]}": v[s]["sharpe"] for s in SEGS}, **{f"days {s[:3]}": v[s]["n"] for s in SEGS}})
print("TradFi in-sample book days:", EV["H21"]["is_days"])
pd.DataFrame(rows).set_index("book")
'''),
        code(r'''
pd.DataFrame({k: {f"SR {s[:3]}": v[s]["sharpe"] for s in SEGS} | {f"t {s[:3]}": v[s]["t"] for s in SEGS} for k, v in EV["H22"]["others"].items()}).T
'''),
        md("## 5. Capacity at small size"),
        code(r'''
pd.DataFrame(EV["capacity"]).T
'''),
        md("## 6. Today's ranking snapshot (descriptive, NOT a signal)"),
        code(r'''
snap = json.loads((OUT / "snapshot.json").read_text())
print("as of", snap["as_of"], "| BTC regime", snap.get("btc_regime"))
for k, t in snap["tables"].items():
    print(k, "signal close", t["signal_close"])
    df = pd.DataFrame(t["rows"])[["symbol", "state_1h", "state_4h", "state_1d", "H2e", "H3e", "H4", "H0", "d_1d", "xsmom7", "xsmom30", "medto_musd", "funding_last", "history_days"]]
    display(df)
'''),
    ]


BUILDERS = {"01": ("01_universe_data", nb01), "02": ("02_ewma_states", nb02), "03": ("03_rankings_legs", nb03), "04": ("04_breakouts", nb04),
            "05": ("05_validation_robustness", nb05), "06": ("06_synthesis", nb06)}


def build(only: list[str] | None = None, execute: bool = True) -> None:
    NB.mkdir(parents=True, exist_ok=True)
    for k, (name, fn) in BUILDERS.items():
        if only and k not in only:
            continue
        nb = nbf.v4.new_notebook()
        nb.cells = fn()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        if execute:
            ExecutePreprocessor(timeout=1800, kernel_name="python3", startup_timeout=300).preprocess(nb, {"metadata": {"path": str(ROOT)}})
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
