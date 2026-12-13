"""Build and execute the MACROSP research notebooks (research/notebooks/macrosp/01..05) from precomputed artefacts.

    .venv/Scripts/python.exe -m ai_trader.research.macrosp_notebooks [--only 01 02 ...] [--no-exec]

Interpretation cells come from research/notebooks/macrosp/_interpretation.json (written after the results were read).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[3]
NB = ROOT / "research" / "notebooks" / "macrosp"

SETUP = r'''
import ai_trader  # first: opts the kernel out of Windows power throttling under the governor
import json, math, warnings
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display
warnings.filterwarnings("ignore")
from ai_trader.research import macrosp_data as dt, macrosp_national as nat, macrosp_spatial as sp
ROOT = dt.ROOT; D = dt.D; TAB = D / "tables"; FIG = dt.FIG
plt.rcParams.update({"figure.dpi": 72, "figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
def mdate(k): return pd.Timestamp(dt.im(int(k)))
HOLD = pd.Timestamp("2026-07-01")
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def nb01() -> list:
    return [
        md("""
# MACROSP 01 · Data: FRED-MD vintages, inflation targets, regional and state panels

**What this series does.** The user asked for "all possible FRED series", spatial econometrics for unemployment and inflation,
a map of CPI / PCE forecasts (core, YoY, MoM, % changes) and a manim animation. "All possible series" is made concrete with
**FRED-MD** (McCracken-Ng, ~127 monthly series in 8 groups, with transformation codes) and FRED-QD (quarterly, ~250 series),
both with **monthly real-time vintages**, so every forecast below only sees what was published at its origin.

**Point-in-time rules.**
- FRED-MD vintage *v* is treated as known on day 7 of month *v+1* (conservative).
- Inflation targets (CPI, core CPI, PCE, core PCE) come from ALFRED vintages in the lake (`atx alt fred`), known at the vintage
  date + 1 day. The "actual" used for scoring is the vintage 90 days after the first release.
- State unemployment and payrolls: every ALFRED vintage (from 2005-07; earlier origins use the first vintage, flagged
  pseudo-real-time).
- BLS regional / division / metro CPI is not seasonally adjusted and never revised: known 16 days after the month.

**What is not published.** There is no monthly CPI by state. Inflation is published for 4 regions, 9 divisions (since
Dec 2017) and 23 metros (3 monthly, 20 bimonthly). The only state-level price data are BEA's annual regional price parities
and implicit regional price deflators. Any monthly state inflation map in this series is therefore a **model**.
"""),
        code(SETUP),
        md("## 1. FRED-MD vintages\nHow many vintages exist, how many series each holds, and the transformation codes (1 level, 2 Δ, 4 log, 5 Δlog, 6 Δ²log, 7 Δ% change)."),
        code(r'''
files = dt.md_vintage_files()
ks = list(files)
print(len(files), "vintages:", dt.im(ks[0]), "to", dt.im(ks[-1]))
vals, tc = dt.read_md(*files[ks[-1]])
print("latest vintage", dt.im(ks[-1]), "series", vals.shape[1], "months", dt.im(vals.index[0]), "..", dt.im(vals.index[-1]))
tc.value_counts().sort_index().rename("series per tcode").to_frame().T
'''),
        code(r'''
fac = pd.read_parquet(D / "md_factors.parquet", columns=["vintage", "r_icp2", "n_series"]).groupby("vintage").first()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
ax[0].plot([mdate(v) for v in fac.index], fac.n_series); ax[0].set_title("series used per vintage (>= 75% coverage since 1985)")
ax[1].step([mdate(v) for v in fac.index], fac.r_icp2); ax[1].set_title("factors chosen by Bai-Ng IC_p2 (observed cells)")
plt.tight_layout(); plt.show()
'''),
        md("## 2. Inflation targets and the 'everything' of inflation measures\nHeadline and core CPI and PCE (latest vintage), plus the Cleveland Fed median and trimmed-mean CPI and the Atlanta Fed sticky-price CPI (published as annualised m/m rates)."),
        code(r'''
V = dt.lake_vintages()
from ai_trader.research import macro_models as mm
now = mm.utc(date.today())
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for n, sid in dt.TARGETS.items():
    lv = mm.series_asof(V, sid, now)
    s = pd.Series({mdate(k): 100 * (v / lv[k - 12] - 1) for k, v in lv.items() if k - 12 in lv})
    s[s.index >= "2000"].plot(ax=ax[0], label=n)
ax[0].axhline(2, ls="--", c="k", lw=.7); ax[0].set_title("YoY %, latest vintage"); ax[0].legend()
for n, sid in dt.EXTRA_INFL.items():
    o, v, _ = V.asof(sid, now)
    s = pd.Series(v, index=pd.to_datetime(o)).rolling(3).mean()
    s[s.index >= "2000"].plot(ax=ax[1], label=n + " (3m avg of ann. m/m)")
ax[1].legend(); ax[1].set_title("Alternative core measures"); plt.tight_layout(); plt.show()
'''),
        md("### Revisions matter: core PCE m/m, first release vs latest vintage\nThis is why everything is scored against a fixed later vintage and forecasts only use the vintage known at the origin."),
        code(r'''
mmv, _, rel = mm.targets(V, "PCEPILFE")
lv = mm.series_asof(V, "PCEPILFE", now)
latest = mm.logdiff(lv)
r = pd.DataFrame({"first": {mdate(k): v for k, v in mmv.items()}, "latest": {mdate(k): latest.get(k) for k in mmv}}).dropna()
r = r[r.index >= "2010"]
print("revision sd (latest - first), pp m/m:", round((r.latest - r["first"]).std(), 3), " n", len(r))
(r.latest - r["first"]).plot(figsize=(10, 2.8), title="core PCE m/m revision: latest minus first release (log x100)"); plt.show()
'''),
        md("## 3. State, division and metro panels"),
        code(r'''
import polars as pl
a = pl.read_parquet(D / "alfred_states.parquet")
cov = a.group_by("series_id").agg(pl.col("vintage").min().alias("first_vintage"), pl.col("vintage").n_unique().alias("vintages"),
                                   pl.col("obs").min().alias("first_obs"), pl.col("obs").max().alias("last_obs")).sort("series_id").to_pandas()
print(cov.groupby(cov.series_id.str[2:]).agg({"first_vintage": ["min", "max"], "vintages": "median", "first_obs": "min", "last_obs": "max"}))
ur = sp.state_ur_latest()
fig, ax = plt.subplots(figsize=(11, 3.5))
q = ur.quantile([.1, .5, .9], axis=1).T; idx = [mdate(k) for k in ur.index]
ax.fill_between(idx, q[.1], q[.9], alpha=.3, label="10-90% across states"); ax.plot(idx, q[.5], label="median state")
ax.set_title("State unemployment rates (latest vintage), %"); ax.legend(); plt.show()
'''),
        code(r'''
dp = sp.division_panel()
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
for c in dp["head"].columns:
    ax[0].plot([mdate(k) for k in dp["head"].index], dp["head"][c], label=dt.DIVISIONS[c], lw=1)
    ax[1].plot([mdate(k) for k in dp["core"].index], dp["core"][c], lw=1)
ax[0].set_title("Headline CPI YoY by division, % (NSA)"); ax[1].set_title("Core CPI YoY by division, %"); ax[0].legend(fontsize=7, ncol=2)
plt.tight_layout(); plt.show()
my = sp.metro_yoy(); print("metros:", my.shape[1], "months", mdate(my.index[0]).date(), "..", mdate(my.index[-1]).date())
my.iloc[-1].sort_values().round(2).to_frame("latest YoY %").T
'''),
        md("_Interpretation_\n\n{interp01}"),
    ]


def nb02() -> list:
    return [
        md("""
# MACROSP 02 · National inflation: features, real-time forecasts and their scores

**Question.** Do large-panel (FRED-MD diffusion index), small-system (Minnesota BVAR) or regional (dispersion / state-labour
breadth) predictors beat simple benchmarks for CPI and PCE, headline and core, 1 to 12 months ahead, *in real time*?

**Design (registered as H-MACROSP-1..6 before any fit).** Origin = FRED-MD vintage *v* (2000-01..2026-11), known on day 7 of
*v+1*. For each target, *L* is its last month known then, and *h* = 1..12 means month *L+h*. The models forecast the
cumulative log change c_h = 100 ln(P_{L+h}/P_L); YoY, m/m and 3/6-month annualised rates follow from c_h and the known
history. Models: AO (12-month mean carried forward, Atkeson-Ohanian), AR (direct, BIC; the benchmark), AR12 (the MACRO M1
selection, iterated), BVAR (Minnesota VAR(6), λ 0.2, 4 inflation measures + ΔUNRATE + Δln WTI), DI (AR + Bai-Ng factors of
the FRED-MD vintage), REG / DIREG (+ census-region CPI dispersion and the share of states with rising unemployment). COMB is
an equal-weight average (exploratory). Scoring: squared YoY error, Diebold-Mariano with Newey-West lag h-1 and the Harvey
correction, Holm within the registered family, COVID target months (2020-03..2021-12) excluded.
"""),
        code(SETUP),
        code(r'''
df = pd.read_parquet(D / "national_oos.parquet")
ev = json.loads((D / "national_eval.json").read_text())
print("origins", df.vintage.nunique(), "rows", len(df), "scored rows", df.a_yoy.notna().sum())
print("clean_holdout target months with actuals:", sorted({str(mdate(k).date())[:7] for k in df[df.a_yoy.notna() & (df.month >= dt.mi(date(2026, 7, 1)))].month}))
'''),
        md("## 1. The FRED-MD factors\nFirst three factors of the latest vintage. F1 is the real-activity factor (it collapses in 2008-09 and 2020)."),
        code(r'''
f = pd.read_parquet(D / "md_factors.parquet"); f = f[f.vintage == f.vintage.max()]
fig, ax = plt.subplots(figsize=(11, 3.2))
for j in (1, 2, 3): ax.plot([mdate(k) for k in f.month], f[f"F{j}"], lw=.8, label=f"F{j}")
ax.set_ylim(-8, 8); ax.legend(); ax.set_title(f"FRED-MD factors, vintage {mdate(f.vintage.iloc[0]).date()} (sign is arbitrary)"); plt.show()
'''),
        md("## 2. Out-of-sample RMSE (YoY, llm_in_sample, COVID targets excluded)\nRows: target × horizon; columns: models. Numbers are percentage points of YoY inflation."),
        code(r'''
t = pd.read_parquet(TAB / "national_rmse_yoy_in.parquet")
t = t.loc[(slice(None), [1, 3, 6, 12]), ["AO", "AR", "AR12", "BVAR", "DI", "REG", "DIREG", "COMB"]]
(t.div(t["AR"], axis=0)).style.format("{:.2f}").background_gradient(cmap="RdYlGn_r", vmin=0.8, vmax=1.2) if False else t.round(3)
'''),
        code(r'''
rel = t.div(t["AR"], axis=0)
fig, ax = plt.subplots(figsize=(11, 4))
im = ax.imshow(rel.to_numpy(), cmap="RdYlGn_r", vmin=0.8, vmax=1.2, aspect="auto")
ax.set_xticks(range(rel.shape[1])); ax.set_xticklabels(rel.columns); ax.set_yticks(range(rel.shape[0])); ax.set_yticklabels([f"{a} h{b}" for a, b in rel.index])
for i in range(rel.shape[0]):
    for j in range(rel.shape[1]): ax.text(j, i, f"{rel.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, ax=ax); ax.set_title("RMSE relative to AR (< 1 = better), YoY, llm_in_sample ex COVID"); plt.tight_layout(); plt.show()
'''),
        md("## 3. Registered verdicts (family MACROSP_N, Holm) and calibration (H-MACROSP-6)"),
        code(r'''
rows = []
for seg in ("llm_in_sample", "clean_holdout"):
    for hid, c in ev["verdicts"][seg].items():
        rows.append({"id": hid, "segment": seg, "n": c["n"], "RMSE model": c["rmse_model"], "RMSE bench": c["rmse_bench"], "ratio": c["ratio"],
                     "DM": c.get("dm"), "p (better)": c.get("p_better"), "Holm p": c.get("p_better_holm"), "verdict": c["verdict"]})
pd.DataFrame(rows).round(4)
'''),
        code(r'''
cal = pd.DataFrame({t: {"cov80": c["cov80"], "cov90": c["cov90"], "n": c["n"], "verdict": c["verdict"]} for t, c in ev["calibration"].items()}).T
display(cal)
pd.DataFrame(ev["calibration"]["CORE_PCE"]["per_h"]).T.round(3)
'''),
        md("## 4. The whole grid (exploratory): every model vs AR, YoY / m/m / 3m-ann, Holm across the grid"),
        code(r'''
g = pd.read_parquet(TAB / "national_grid_in.parquet")
print("cells:", len(g), " ratio<1:", int((g.ratio < 1).sum()), " raw p<0.05:", int((g.p_better < 0.05).sum()), " Holm(grid) p<0.05:", int((g.p_better_holm_grid < 0.05).sum()))
g.sort_values("p_better").head(15)[["target", "measure", "h", "model", "n", "ratio", "p_better", "p_better_holm_grid"]].round(4)
'''),
        md("## 5. Errors through time\nCore PCE YoY at h = 12: the 2021-23 surge is where every model fails together (targets inside 2020-03..2021-12 are excluded from scoring but the 2022 targets are not)."),
        code(r'''
a = df[(df.target == "CORE_PCE") & (df.h == 12) & df.a_yoy.notna()]
fig, ax = plt.subplots(figsize=(11, 3.6))
act = a[a.model == "AR"].set_index("month").a_yoy
ax.plot([mdate(k) for k in act.index], act, c="k", lw=1.6, label="actual")
for m in ("AO", "AR", "DI", "BVAR"):
    s = a[a.model == m].set_index("month").f_yoy; ax.plot([mdate(k) for k in s.index], s, lw=.9, label=m)
ax.legend(); ax.set_title("core PCE YoY, 12-month-ahead real-time forecasts vs actual"); plt.show()
'''),
        md("## 6. The current forecast\nModel per target = lowest 2000-2014 YoY RMSE (averaged over h). Bands: Student-t fitted on that model's own real-time errors (2000..now, COVID excluded)."),
        code(r'''
cur = json.loads((D / "national_current.json").read_text())
rows = []
for n, t in cur["targets"].items():
    for q in ("mom", "yoy", "ann3"):
        for h in (1, 3, 6, 12):
            b = t["bands"][q][h - 1]
            rows.append({"target": n, "measure": q, "h": h, "month": b["month"][:7], "point": b["point"], "80% lo": b["q10"], "80% hi": b["q90"], "model": t["model"]})
ct = pd.DataFrame(rows); ct.pivot_table(index=["target", "measure"], columns="h", values="point").round(2)
'''),
        code(r'''
display(Image(filename=str(FIG / "fan_national_yoy.png"), width=900))
'''),
        md("_Interpretation_\n\n{interp02}"),
    ]


def nb03() -> list:
    return [
        md("""
# MACROSP 03 · Spatial diagnostics: Moran's I and LISA

**Question.** How spatially clustered are US unemployment and regional inflation, and has that changed over time?

**Weights.** States: queen contiguity on the 48 contiguous states + DC (row-standardised; Alaska and Hawaii are excluded
from the Moran tests because they have no land neighbours, and attached to their 4 nearest states for the panels). Robustness:
k = 5 nearest neighbours by great-circle distance on all 51. Divisions: contiguity of their member states. Metros: k = 4
nearest. Inference: 999 random permutations per month (one-sided, I > E[I]).

Registered: H-MACROSP-7 (UR level clustered, p < 0.01, in >= 90% of months), H-MACROSP-8 (12-month change clustered,
p < 0.05, in >= 75%), H-MACROSP-9 (metro CPI YoY clustered, p < 0.05, in >= 50%).
"""),
        code(SETUP),
        code(r'''
Wd = sp.weights()
A = Wd["A_state"]
print("state links:", int(A.sum() / 2), " mean neighbours:", round(A.sum(1).mean(), 2), " ME has", int(A[dt.ABBR.index("ME")].sum()))
print("division contiguity:\n", pd.DataFrame(Wd["A_div"], index=dt.DIVISIONS.values(), columns=list(dt.DIVISIONS)).astype(int))
'''),
        code(r'''
st = pd.read_parquet(TAB / "moran_states.parquet")
x = [mdate(k) for k in st.month]
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax[0].plot(x, st.I_level, lw=1, label="queen, 49"); ax[0].plot(x, st.I_level_knn5_51, lw=.8, alpha=.7, label="kNN-5, 51")
ax[0].scatter([a for a, p in zip(x, st.p_level) if p >= .01], [i for i, p in zip(st.I_level, st.p_level) if p >= .01], s=6, c="r", label="p >= 0.01", zorder=3)
ax[0].set_title("Global Moran's I, state unemployment rate level"); ax[0].legend()
ax[1].plot(x, st.I_d12, lw=1)
ax[1].scatter([a for a, p in zip(x, st.p_d12) if p >= .05], [i for i, p in zip(st.I_d12, st.p_d12) if p >= .05], s=6, c="r", label="p >= 0.05", zorder=3)
ax[1].axhline(0, c="k", lw=.5); ax[1].set_title("Global Moran's I, 12-month change"); ax[1].legend()
plt.tight_layout(); plt.show()
'''),
        code(r'''
mo = json.loads((D / "moran.json").read_text())
rows = []
for hid in ("H7", "H8", "H9"):
    for seg in ("llm_in_sample", "clean_holdout"):
        r = mo[hid][seg]; rows.append({"id": "H-MACROSP-" + hid[1:], "segment": seg, "share significant": r["share"], "months": r["n"], "mean I": r["mean_I"], "verdict": r["verdict"]})
pd.DataFrame(rows).round(3)
'''),
        md("### When is unemployment *not* clustered?\nShare of months with p < 0.01 by decade."),
        code(r'''
st["decade"] = [mdate(k).year // 10 * 10 for k in st.month]
st.groupby("decade").apply(lambda d: pd.Series({"share p<.01 (level)": (d.p_level < .01).mean(), "mean I level": d.I_level.mean(),
                                                 "share p<.05 (d12)": (d.p_d12 < .05).mean(), "mean I d12": d.I_d12.mean()})).round(2)
'''),
        md("## LISA (local Moran) for the latest month"),
        code(r'''
display(Image(filename=str(FIG / "map_lisa_unemployment.png"), width=950))
L = mo["lisa"]["level"]; q = pd.Series(L["q"], index=mo["contig"]); p = pd.Series(L["p"], index=mo["contig"])
lab = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
print({lab[k]: sorted(q[(q == k) & (p < .05)].index) for k in (1, 3, 4, 2)})
'''),
        md("## Regional inflation: metros and divisions"),
        code(r'''
met = pd.read_parquet(TAB / "moran_metros.parquet"); dv = pd.read_parquet(TAB / "moran_divisions.parquet")
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.plot([mdate(k) for k in met.month], met.I, label="metros (23, kNN-4)"); ax.plot([mdate(k) for k in dv.month], dv.I_head, label="divisions (9, contiguity)")
ax.axhline(-1 / 22, c="k", ls=":", lw=.8, label="E[I] metros"); ax.legend(); ax.set_title("Moran's I of CPI YoY"); plt.show()
print("metro months with p<0.05:", round((met.p < .05).mean(), 2), "| division months with p<0.05:", round((dv.p_head < .05).mean(), 2))
'''),
        md("_Interpretation_\n\n{interp03}"),
    ]


def nb04() -> list:
    return [
        md("""
# MACROSP 04 · Spatial panel models: regional Phillips curves and space-time forecasts

**Models.** With two-way fixed effects (unit and month), y = ρWy + Xβ + WXθ + μ_i + τ_t + ε (SDM), with SAR (θ = 0) and SEM
(u = λWu + ε) as restrictions; estimated by concentrated maximum likelihood (eigenvalue log-determinant), cross-checked
against spreg's `Panel_FE_Lag`. Effects follow LeSage-Pace: S_k = (I - ρW)^-1 (β_k I + θ_k W); direct = mean diagonal,
total = mean row sum, indirect = total - direct. Monthly residuals are serially correlated, so every standard error and
p-value comes from a **moving-block bootstrap over time** (12-month blocks for divisions, 2-year blocks for the annual state
panel; 499 replications), which keeps the cross-section intact.

**Regional Phillips curve (H-MACROSP-10..13).** Division core CPI YoY on the division unemployment rate 12 months earlier
(labour-force-weighted state rates). With month fixed effects, national shocks, expectations and monetary policy are absorbed:
the slope is identified from regional differences, as in Hazell, Herreño, Nakamura and Steinsson (2022).
**State panel (H-MACROSP-14).** Annual 100 Δln of BEA's implicit regional price deflator on last year's state unemployment.
**Forecasts (H-MACROSP-15..18).** Space-time AR for state unemployment vs a non-spatial pooled panel, per-state AR and no change;
division inflation with and without the neighbours' YoY.
"""),
        code(SETUP),
        code(r'''
P = json.loads((D / "panels.json").read_text())
def fits_table(res):
    rows = []
    for m in ("ols", "sar", "sem", "sdm"):
        f = res["fits"][m]
        b = res["boot"].get(m, {})
        rows.append({"model": m.upper(), "rho / lambda": f["rho"] if m in ("sar", "sdm") else f["lam"], "beta (u)": f["beta"][0],
                     "theta (W u)": (f.get("theta") or [np.nan])[0], "loglik": f["loglik"], "AIC": f["aic"],
                     "boot se rho": (b.get("rho", {}).get("se") or [np.nan])[0], "boot se beta": (b.get("beta", {}).get("se") or [np.nan])[0]})
    return pd.DataFrame(rows).set_index("model")
print("division core panel, months", P["division_core"]["months"])
fits_table(P["division_core"]).round(4)
'''),
        code(r'''
pd.DataFrame(P["division_core"]["tests"]).T.round(5)
'''),
        code(r'''
def eff_table(res):
    rows = []
    for m in ("sar", "sem", "sdm"):
        for q in ("direct", "indirect", "total"):
            b = res["boot"][m][q]
            rows.append({"model": m.upper(), "effect": q, "estimate": b["est"][0], "boot se": b["se"][0], "95% lo": b["lo95"][0], "95% hi": b["hi95"][0], "p (<0)": b["p_neg"][0]})
    return pd.DataFrame(rows)
print("selected by the LR sequence:", P["division_core"]["selected"].upper()); print("spreg cross-check:", P.get("spreg_check"))
eff_table(P["division_core"]).round(4)
'''),
        md("### Headline instead of core (robustness, 199 reps; not a registered test)"),
        code(r'''
display(fits_table(P["division_head"]).round(4)); eff_table(P["division_head"]).round(4)
'''),
        md("### Verdicts H-MACROSP-10..14"),
        code(r'''
pd.DataFrame({k: {"verdict": v["verdict"]} for k, v in P["verdicts"].items()}).T
'''),
        md("### State panel: annual BEA implicit regional price deflator"),
        code(r'''
print("years", P["state_irpd"]["years"], "| selected:", P["state_irpd"]["selected"].upper())
display(fits_table(P["state_irpd"]).round(4)); display(eff_table(P["state_irpd"]).round(4))
print("kNN-5 robustness:"); fits_table(P["state_irpd_knn5"]).round(4)
'''),
        md("## Space-time forecasts of state unemployment (H-MACROSP-15..17)\nCross-state RMSE per origin, monthly origins from 2000. The registered test includes the 2020 COVID spike (not excluded in the registration); the exploratory columns drop target months 2020-03..2021-12 from scoring, and the `x` models also drop COVID-contaminated rows from training."),
        code(r'''
S = json.loads((D / "star.json").read_text())
t = pd.DataFrame(S["table"]); t = t[t.segment == "llm_in_sample"]
display(t.pivot_table(index="h", columns="model", values="rmse_model", aggfunc="first").round(3))
rows = [{"id": k, "segment": s, **{c: v[s][c] for c in ("n", "rmse_model", "rmse_bench", "ratio", "p_better", "p_better_holm", "verdict")}} for k, v in S["verdicts"].items() for s in v]
display(pd.DataFrame(rows).round(4))
print("exploratory, COVID targets excluded (RMSE, and DM p of the row model beating the benchmark):")
pd.DataFrame(S["ex_covid_rmse_exploratory"]).T.round(4)
'''),
        code(r'''
o = pd.read_parquet(TAB / "star_oos.parquet")
a = o[o.h == 6].pivot_table(index="month", columns="model", values="mse")
fig, ax = plt.subplots(figsize=(11, 3.4))
for m in ("RW", "PANEL", "STAR", "STARx"): ax.plot([mdate(k) for k in a.index], np.sqrt(a[m]).rolling(12).mean(), label=m, lw=1)
ax.set_yscale("log"); ax.legend(); ax.set_title("cross-state RMSE of 6-month UR change forecasts, 12-month rolling mean (log scale)"); plt.show()
'''),
        md("## Division inflation with a spatial lag (H-MACROSP-18)"),
        code(r'''
Dv = json.loads((D / "divfc.json").read_text())
display(pd.DataFrame(Dv["table"]).round(3)); Dv["verdict"]
'''),
        md("_Interpretation_\n\n{interp04}"),
    ]


def nb05() -> list:
    return [
        md("""
# MACROSP 05 · Maps and forecast synthesis

Everything in one place: the current CPI / PCE forecasts, state unemployment now and in 6 / 12 months, the LISA clusters,
inflation by division and metro, the **modelled** state inflation map (with its uncertainty), BEA's published annual state
price data, all 18 verdicts and the manim animations.
"""),
        code(SETUP),
        code(r'''
cur = json.loads((D / "national_current.json").read_text())
rows = []
for n, t in cur["targets"].items():
    for q in ("mom", "yoy", "ann3"):
        for h in (1, 3, 6, 12):
            b = t["bands"][q][h - 1]
            rows.append({"target": n, "measure": q, "h": h, "month": b["month"][:7], "forecast": f"{b['point']:.2f} [{b['q10']:.2f}, {b['q90']:.2f}]"})
pd.DataFrame(rows).pivot_table(index=["target", "measure"], columns="h", values="forecast", aggfunc="first")
'''),
        code(r'''
for f in ("fan_national_yoy.png", "fan_national_mom.png", "map_unemployment_forecast.png", "map_lisa_unemployment.png",
          "map_division_inflation.png", "map_metro_inflation.png", "map_state_inflation_MODELLED.png", "map_bea_state_prices.png"):
    print(f); display(Image(filename=str(FIG / f), width=950))
'''),
        md("## All verdicts"),
        code(r'''
import yaml
reg = yaml.safe_load((ROOT / "research/hypotheses.yaml").read_text(encoding="utf-8"))
reg = reg.get("hypotheses", reg)
res = [json.loads(l) for l in (ROOT / "research/hypotheses_results.jsonl").read_text(encoding="utf-8").splitlines() if "H-MACROSP" in l]
v = pd.DataFrame(res).drop_duplicates(["id", "segment"], keep="last").pivot(index="id", columns="segment", values="verdict")
v["title"] = [reg[i]["title"] for i in v.index]
v = v.loc[sorted(v.index, key=lambda s: int(s.split("-")[-1]))]; pd.set_option("display.max_colwidth", 90); v
'''),
        code(r'''
print("animations:", sorted(p.name for p in FIG.glob("*.mp4")))
'''),
        md("_Interpretation_\n\n{interp05}"),
    ]


def nb02b() -> list:
    return [
        md("""
# MACROSP 02b · Decomposition, hierarchical clustering, multicollinearity and assumption checks

**Why.** FRED-MD is ~126 highly collinear series. The user asked for several decompositions, hierarchical clustering to
compress the panel into blocks, and a check of every model's assumptions. All of it is point in time: each decomposition is
re-estimated on every FRED-MD vintage's own panel (registered in MACROSP_b, H-MACROSP-19..23).

**Menu.**
- Static PCA with Bai-Ng IC_p2 (DI) or Onatski (DI_ON).
- Factor lags as a dynamic-factor proxy (DI_LAG).
- Sparse PCA (SPCA).
- Targeted predictors, Bai-Ng 2008 (TP).
- PLS.
- Block factors: the first PC of each of 8 clusters of a 1-|rho| average-linkage tree (BLOCK).
"""),
        code(SETUP),
        code(r"""
diag = json.loads((D / "diagnostics.json").read_text())
sc = diag["scree"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
ax[0].bar(range(1, 21), sc["share"]); ax[0].set_title(f"Scree, latest vintage (IC_p2 {sc['icp2']}, Onatski {sc['onatski']})")
meta = pd.read_parquet(D / "decomp_meta.parquet")
ax[1].step([mdate(v) for v in meta.vintage], meta.r_icp2, label="Bai-Ng IC_p2"); ax[1].step([mdate(v) for v in meta.vintage], meta.r_onatski, label="Onatski")
ax[1].legend(); ax[1].set_title("number of factors chosen per vintage"); plt.tight_layout(); plt.show()
"""),
        md("## Hierarchical clustering of the series (latest vintage)\nDistance 1 - |correlation| of the transformed series, average linkage, cut at 8 clusters (registered)."),
        code(r"""
from scipy.cluster.hierarchy import dendrogram
Lk = np.load(D / "linkage_latest.npy"); labels = json.loads((D / "linkage_labels.json").read_text())
fig, ax = plt.subplots(figsize=(16, 5))
dendrogram(Lk, labels=labels, ax=ax, leaf_font_size=5, color_threshold=Lk[-(8 - 1), 2])
ax.set_title("FRED-MD series, 1 - |corr|, average linkage (colour = 8-cluster cut)"); plt.tight_layout(); plt.show()
cl = pd.read_parquet(TAB / "clusters_latest.parquet")
cl.groupby("cluster").series.apply(lambda s: f"{len(s)}: " + ", ".join(s[:14]) + (" ..." if len(s) > 14 else "")).to_frame()
"""),
        code(r"""
ld = pd.read_parquet(TAB / "pca_loadings_latest.parquet")
top = ld.abs().max(axis=1).sort_values(ascending=False).index[:45]
fig, ax = plt.subplots(figsize=(8, 10)); im = ax.imshow(ld.loc[top].to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
ax.set_yticks(range(len(top))); ax.set_yticklabels(top, fontsize=6); ax.set_xticks(range(8)); ax.set_xticklabels(ld.columns)
plt.colorbar(im); ax.set_title("correlation of series with PCA factors (top 45 series)"); plt.tight_layout(); plt.show()
"""),
        md("## Multicollinearity before and after compression"),
        code(r"""
v = diag["vif"]
pd.DataFrame({"raw panel": {"condition number": v["raw_panel"]["cond"], "max VIF": v["raw_panel"]["vif_max"], "median VIF": v["raw_panel"]["vif_median"], "share VIF>10": v["raw_panel"]["share_vif_gt_10"]},
              "8 PCA factors": {"condition number": v["pca8"]["cond"], "max VIF": v["pca8"]["vif_max"]},
              "8 block factors": {"condition number": v["block8"]["cond"], "max VIF": v["block8"]["vif_max"]}}).round(2)
"""),
        md("## Forecast comparison: every decomposition vs AR (YoY, llm_in_sample, COVID targets excluded)"),
        code(r"""
g = pd.read_parquet(TAB / "decomp_grid_in.parquet")
piv = g.pivot_table(index=["target", "h"], columns="model", values="ratio")
cols = [c for c in ["AO", "AR12", "BVAR", "DI", "DI_ON", "DI_LAG", "SPCA", "BLOCK", "TP", "PLS", "PHASE", "TRF", "FTRF", "COMB"] if c in piv.columns]
fig, ax = plt.subplots(figsize=(13, 5)); P = piv[cols]
im = ax.imshow(P.to_numpy(), cmap="RdYlGn_r", vmin=0.8, vmax=1.2, aspect="auto")
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=45); ax.set_yticks(range(len(P))); ax.set_yticklabels([f"{a} h{b}" for a, b in P.index])
for i in range(P.shape[0]):
    for j in range(P.shape[1]): ax.text(j, i, f"{P.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6)
plt.colorbar(im); ax.set_title("RMSE ratio vs AR (< 1 better)"); plt.tight_layout(); plt.show()
print("cells:", len(g), "raw p<0.05:", int((g.p_better < .05).sum()), "Holm(grid) p<0.05:", int((g.p_better_holm_grid < .05).sum()))
"""),
        code(r"""
ev = json.loads((D / "decomp_eval.json").read_text())
rows = [{"id": k, "segment": s, "model": c.get("model"), "bench": c.get("bench"), "target": c.get("target"), "h": c.get("h"), "n": c.get("n"), "ratio": c.get("ratio"),
         "p": c.get("p_better"), "Holm p": c.get("p_better_holm"), "verdict": c["verdict"]} for s in ("llm_in_sample", "clean_holdout") for k, c in ev[s].items()]
pd.DataFrame(rows).sort_values(["segment", "id"]).round(4)
"""),
        md("## Assumption checks\nStationarity (ADF: H0 unit root; KPSS: H0 stationary), residual diagnostics of the direct AR (latest vintage), VAR stability, spatial residual checks."),
        code(r"""
pd.DataFrame(diag["stationarity"]).T.round(4)
"""),
        code(r"""
pd.DataFrame(diag["ar_residuals"]).T.round(4)
"""),
        code(r"""
print("BVAR companion matrix:", diag["bvar"])
sx = json.loads((D / "spatial_extras.json").read_text())
print("division panel LM tests (FE-OLS residuals):", {k: round(v, 4) for k, v in sx["lm_division"].items()})
print("state IRPD panel LM tests:", {k: round(v, 4) for k, v in sx["lm_state_irpd"].items()})
print("residual Moran of the division SDM:", sx["resid_moran_division_sdm"])
"""),
        md("_Interpretation_\n\n{interp02b}"),
    ]


def nb02c() -> list:
    return [
        md("""
# MACROSP 02c · Small transformers (attention and Fourier) as nonlinear challengers

**Design (H-MACROSP-24, 25, 29, 30).**
- **Inputs:** 24 months of the 8 block factors plus the four inflation m/m, and a target embedding.
- **Output:** c_h / h for h = 1, 3, 6, 12.
- **Architectures:**
  - TRF: one encoder layer, d_model 16, 2 heads.
  - FTRF: an FNet block, where attention is replaced by the real part of a 2-D FFT.
- **Training:** refit every 12 vintages on the data known then (expanding window), with early stopping on the last 15% of that window only. Three seeds, forecast = seed mean.
- **Sample size:** about 1,800 heavily overlapping training windows at the end. This is a small-sample setting for any neural net.
"""),
        code(SETUP),
        code(r"""
info = pd.read_parquet(D / "trf_train_info.parquet")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
for (a, s), g in info.groupby(["arch", "seed"]):
    ax[0].plot([mdate(v) for v in g.refit_vintage], g.val_loss, marker=".", lw=.8, label=f"{a} s{s}")
    ax[1].plot([mdate(v) for v in g.refit_vintage], g.epochs, marker=".", lw=.8)
ax[0].set_title("validation loss at each refit (scaled)"); ax[0].legend(fontsize=7, ncol=2); ax[1].set_title("epochs until early stop"); plt.tight_layout(); plt.show()
"""),
        code(r"""
t = pd.read_parquet(D / "trf_oos.parquet")
nat_ = pd.read_parquet(D / "national_oos.parquet", columns=["vintage", "target", "model", "h", "a_yoy", "f_yoy", "month"])
act = nat_[nat_.model == "AR"][["vintage", "target", "h", "a_yoy", "f_yoy", "month"]].rename(columns={"f_yoy": "ar"})
m = t.merge(act[["vintage", "target", "h", "a_yoy", "ar"]], on=["vintage", "target", "h"])
m = m[m.a_yoy.notna() & ~m.month.between(nat.COVID[0], nat.COVID[1]) & (m.month < dt.mi(date(2026, 7, 1)))]
r = m.assign(e2=(m.f_yoy - m.a_yoy) ** 2, e2ar=(m.ar - m.a_yoy) ** 2).groupby(["model", "seed", "target", "h"])[["e2", "e2ar"]].mean() ** .5
r["ratio_vs_AR"] = r.e2 / r.e2ar
print("RMSE ratio vs AR by seed (spread = seed sensitivity):")
r.ratio_vs_AR.unstack(["model", "seed"]).round(3)
"""),
        code(r"""
ev = json.loads((D / "decomp_eval.json").read_text())
display(pd.DataFrame(ev.get("seed_spread", [])).pivot_table(index=["target", "h"], columns="model", values="seed_sd").round(3))
g = pd.read_parquet(TAB / "decomp_grid_in.parquet"); g[g.model.isin(["TRF", "FTRF"])][["target", "h", "model", "n", "ratio", "p_better", "p_worse"]].round(4)
"""),
        md("## In-sample vs holdout gap and the forecasts through time"),
        code(r"""
mm_ = t.groupby(["vintage", "target", "model", "h", "month"], as_index=False).f_yoy.mean().merge(act, on=["vintage", "target", "h", "month"])
a = mm_[(mm_.target == "CORE_PCE") & (mm_.h == 12) & mm_.a_yoy.notna()]
fig, ax = plt.subplots(figsize=(11, 3.6))
for mdl in ("TRF", "FTRF"):
    s = a[a.model == mdl].set_index("month").f_yoy; ax.plot([mdate(k) for k in s.index], s, lw=.9, label=mdl)
s = a[a.model == "TRF"].set_index("month"); ax.plot([mdate(k) for k in s.index], s.ar, lw=.9, label="AR"); ax.plot([mdate(k) for k in s.index], s.a_yoy, c="k", lw=1.5, label="actual")
ax.legend(); ax.set_title("core PCE YoY, 12 months ahead"); plt.show()
seg = lambda k: "clean_holdout" if k >= dt.mi(date(2026, 7, 1)) else "llm_in_sample"
mm_["seg"] = [seg(k) for k in mm_.month]; q = mm_[mm_.a_yoy.notna() & ~mm_.month.between(nat.COVID[0], nat.COVID[1])]
q.assign(e2=(q.f_yoy - q.a_yoy) ** 2, e2ar=(q.ar - q.a_yoy) ** 2).groupby(["model", "seg"])[["e2", "e2ar"]].mean().pow(.5).assign(ratio=lambda d: d.e2 / d.e2ar).round(3)
"""),
        md("## What the encoder looks at\nInput-gradient x input saliency per feature (last refit, averaged over seeds) and the attention of the last token over the 24 lags."),
        code(r"""
sal = pd.read_parquet(TAB / "trf_saliency.parquet")
cl = pd.read_parquet(TAB / "clusters_latest.parquet").groupby("cluster").series.apply(lambda s: ",".join(s[:3])).to_dict()
sm = sal.groupby("arch").mean(numeric_only=True).drop(columns="seed")
sm.columns = [c + (f" ({cl.get(int(c[1:]), '')})" if c.startswith("B") else "") for c in sm.columns]
display(sm.T.round(3))
att = TAB / "trf_attention.parquet"
if att.exists():
    a_ = pd.read_parquet(att); a_.plot(x="lag", y="attention_from_last", kind="bar", figsize=(10, 2.8), legend=False, title="TRF attention of the last month over lags (0 = current)"); plt.show()
"""),
        md("_Interpretation_\n\n{interp02c}"),
    ]


def nb02d() -> list:
    return [
        md("""
# MACROSP 02d · Frequency domain: coherence, phase, Phillips loops (ellipses) and curvature

**Elliptic relations.** Pairs such as unemployment vs inflation trace loops rather than lines: inflation lags the cycle.
We measure coherence and phase at business-cycle periods (1.5-8 years), plot band-passed phase-plane trajectories with
their covariance ellipse, and test whether real-time cycle-phase features help forecasts (H-MACROSP-31).

**Curvature.** We test:
- a convex national Phillips curve, u_gap^2 (H-MACROSP-32);
- a kinked regional curve, with a steeper slope when slack is tight (H-MACROSP-33);
- interactions: slack x expectations, oil x goods share, and W u x u (H-MACROSP-26..28).
"""),
        code(SETUP),
        code(r"""
diag = json.loads((D / "diagnostics.json").read_text())
fig, axs = plt.subplots(2, 3, figsize=(14, 6))
for j, (name, s) in enumerate(diag["spectral"].items()):
    c = s["curve"]; per = np.array([p if p else np.nan for p in c["period"]], float); coh = np.array(c["coherence"]); ph = np.array(c["phase"])
    m = (per >= 6) & (per <= 200)
    axs[0, j].semilogx(per[m], coh[m]); axs[0, j].axvspan(18, 96, color="orange", alpha=.15); axs[0, j].set_title(f"{name}\ncoherence (band mean {s['band_coherence']:.2f})", fontsize=9)
    axs[1, j].semilogx(per[m], ph[m]); axs[1, j].axvspan(18, 96, color="orange", alpha=.15); axs[1, j].set_title(f"phase (rad); x leads y by {s['band_lead_months']:.1f} months in band", fontsize=9)
    axs[1, j].set_xlabel("period (months)")
plt.tight_layout(); plt.show()
"""),
        code(r"""
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
from matplotlib.patches import Ellipse
for ax, (name, e) in zip(axs, diag["ellipses"].items()):
    x, y = np.array(e["x"]), np.array(e["y"]); mo = [mdate(k) for k in e["months"]]
    sc = ax.scatter(x, y, c=[d.year for d in mo], s=4, cmap="viridis"); ax.plot(x, y, lw=.3, c="grey")
    ax.add_patch(Ellipse((x.mean(), y.mean()), e["axis_major"] * 2, e["axis_minor"] * 2, angle=e["angle_deg"], fill=False, ec="r", lw=1.5))
    ax.set_title(f"{name}\ncorr {e['corr']:.2f}, ecc {e['eccentricity']:.2f}, rotation {'counter-clockwise' if e['signed_area'] > 0 else 'clockwise'}", fontsize=9)
    ax.set_xlabel("x (band-pass 18-96 m)"); ax.set_ylabel("y (band-pass)")
plt.colorbar(sc, ax=axs[-1], label="year"); plt.tight_layout(); plt.show()
"""),
        md("## Curvature: the national Phillips curve, linear vs convex vs spline (descriptive)"),
        code(r"""
from ai_trader.research import macro_models as mm
V = dt.lake_vintages(["PCEPILFE", "UNRATE", "NROU"]); now = mm.utc(date.today())
lv = mm.series_asof(V, "PCEPILFE", now); u = mm.series_asof(V, "UNRATE", now, log=False); nr = mm.series_asof(V, "NROU", now, log=False)
nrm = {k + j: x for k, x in nr.items() for j in range(3)}
ks = [k for k in lv if k - 12 in lv and k + 12 in lv and k in u and k in nrm and k >= dt.mi(date(1985, 1, 1)) and not nat.COVID[0] - 12 <= k <= nat.COVID[1]]
gap = np.array([u[k] - nrm[k] for k in ks]); fut = np.array([100 * np.log(lv[k + 12] / lv[k]) for k in ks]); now_ = np.array([100 * np.log(lv[k] / lv[k - 12]) for k in ks])
y = fut - now_
def basis(x, knots):
    return np.column_stack([np.ones_like(x), x] + [np.maximum(x - k, 0) ** 3 for k in knots])
kn = np.quantile(gap, [.25, .5, .75]); xs = np.linspace(gap.min(), gap.max(), 100)
fig, ax = plt.subplots(figsize=(8, 4.5)); ax.scatter(gap, y, s=4, alpha=.4)
for name, B, Bx in (("linear", np.column_stack([np.ones_like(gap), gap]), np.column_stack([np.ones_like(xs), xs])),
                    ("quadratic", np.column_stack([np.ones_like(gap), gap, gap ** 2]), np.column_stack([np.ones_like(xs), xs, xs ** 2])),
                    ("cubic spline (3 knots)", basis(gap, kn), basis(xs, kn))):
    b, *_ = np.linalg.lstsq(B, y, rcond=None); ax.plot(xs, Bx @ b, lw=2, label=name)
ax.set_xlabel("unemployment gap (UNRATE - NROU), pp"); ax.set_ylabel("change in core PCE YoY over next 12 m, pp"); ax.legend(); ax.set_title("Curvature of the accelerationist Phillips curve, 1985-2026 ex COVID"); plt.show()
"""),
        md("## Interaction, curvature and phase tests (registered)"),
        code(r"""
ev = json.loads((D / "decomp_eval.json").read_text())
ids = ["H-MACROSP-26", "H-MACROSP-27", "H-MACROSP-28", "H-MACROSP-31", "H-MACROSP-32", "H-MACROSP-33"]
rows = [{"id": k, "segment": s, **{c: ev[s][k].get(c) for c in ("model", "bench", "target", "h", "n", "ratio", "coef", "p_better", "p_better_holm", "verdict")}} for s in ("llm_in_sample", "clean_holdout") for k in ids if k in ev[s]]
display(pd.DataFrame(rows).round(4))
sx = json.loads((D / "spatial_extras.json").read_text())
pd.DataFrame({k: sx[k] for k in ("int_WuXu", "thr_tight")}).T.drop(columns="lr_vs_linear").round(4)
"""),
        md("_Interpretation_\n\n{interp02d}"),
    ]


BUILD = {"01_data": nb01, "02_national_inflation": nb02, "02b_decomposition_clustering": nb02b, "02c_transformers": nb02c, "02d_frequency_domain": nb02d, "03_spatial_diagnostics": nb03, "04_spatial_panels": nb04, "05_maps_synthesis": nb05}


def build(only: list[str] | None = None, execute: bool = True) -> None:
    NB.mkdir(parents=True, exist_ok=True)
    ip = NB / "_interpretation.json"
    interp = json.loads(ip.read_text(encoding="utf-8")) if ip.is_file() else {}
    for name, fn in BUILD.items():
        tag = name.split("_")[0]
        if only and tag not in only and name[:2] not in only:
            continue
        cells = fn()
        key = f"interp{tag}"
        for c in cells:
            if c.cell_type == "markdown" and "{" + key + "}" in c.source:
                c.source = c.source.replace("{" + key + "}", interp.get(key, "(to be written)"))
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
