"""Build and execute the WKMMQ research notebooks (research/notebooks/wkmm/07, 08), reading precomputed artefacts only.

    uv run python -m ai_trader.research.wkmmq_notebooks [--only 07 08] [--no-exec]

Interpretation cells come from research/notebooks/wkmm/_interpretation_wkmmq.json (written after the results were read).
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
WQ = ROOT / "data/research/wkmmq"; TAB = WQ / "tables"
plt.rcParams.update({"figure.dpi": 72, "figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
SEGC = {"llm_in_sample": "#999999", "clean_holdout": "#c0392b"}
STRC = {"D": "#3b6ea8", "DH": "#6aa84f", "DM": "#76a5af", "G": "#b7950b", "TJ": "#c0392b", "TJH": "#e69138", "TJM": "#c27ba0"}
FILLC = {"BAR": "#555555", "TT": "#999999", "Q": "#c0392b", "Qnone": "#e69138", "Q50": "#f1948a", "Q200": "#922b21", "TO": "#6aa84f"}
ev = json.loads((WQ / "eval.json").read_text())
rt = pd.read_parquet(TAB / "replay_table.parquet")
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def nb07() -> list:
    return [
        md("""
# 07 · A queue-aware fill model for weekend TradFi quoting

**Why this notebook.** Notebooks 01-06 (WKMM, WKMMF) replayed every quoting book on 1-minute bars with a conservative
rule: a resting order fills only when the bar trades one tick *through* it. Both studies named that rule as their main
limitation: a real order at the touch can fill from its place in the queue without the price ever trading through, and
bars cannot show queue priority. The user's point (2026-12-12): *we have the ticks and the order book, so simulate it.*

**What is examined here.**
1. Does historical L2 exist for these perps? (Yes: Bybit's quote-saver ob200 archive.)
2. How the queue model works, and what our orders see when they join a level.
3. Is it realistic? We replay the 4,239 live orders of the oil MM run (CL/BZ, 12-10/11) through it and compare with the
   1,205 orders that really filled (H-WKMMQ-1).
4. Does the tick engine reproduce the bar replay when told to use the bar rule? (Validation, same quotes.)

Hypotheses H-WKMMQ-1..11 were registered (research/hypotheses_pending/WKMMQ.yaml) before any replay was run.
"""),
        code(SETUP),
        md("## 1. Historical order books exist\nEvery Saturday and Sunday ob200 archive (snapshot + 100 ms deltas, 200 levels) of the "
           "16-symbol subset exists on quote-saver.bycsi.com: metals from March, oil and equities from May, SOXL from August. "
           "They are downloaded, replayed and deleted (8.4 GB zipped in all; the 5 GB storage budget is never used at once)."),
        code(r'''
sz = pd.read_csv(WQ / "archive_sizes.csv", parse_dates=["d"])
t = sz.groupby("s").agg(days=("d", "size"), first=("d", "min"), GB=("n", lambda x: x.sum() / 1e9), MB_per_day=("n", lambda x: x.mean() / 1e6))
fig, ax = plt.subplots(figsize=(11, 4))
for s_, g in sz.groupby("s"):
    ax.plot(g.d, g.n / 1e6, ".", ms=4, label=s_)
ax.set_ylabel("MB per day (zip)"); ax.set_title("ob200 archive size per weekend day: book activity rises through the year"); ax.legend(ncol=8, fontsize=7)
plt.show(); t.round(2)
'''),
        md("""
## 2. The queue model

Our order is virtual (one minimum lot, it never changes the book). For each of our resting orders the engine tracks the
lots of others **ahead** of it and **behind** it at its price:

| event | effect |
|---|---|
| we send an order | it goes live after the latency (100 ms primary; 50 / 200 ms sensitivity), is rejected if it would cross the real book, and joins the back: ahead = displayed size |
| a sell print at our bid price | consumes ahead first, then fills us |
| a print through our price | fills us in full (the level was swept) |
| a real ask at or below our bid appears | fills us (the book crossed our virtual order) |
| the level grows | the growth joins behind us |
| the level shrinks without a print | cancels: pro-rata between ahead and behind (primary), or "none ahead" (taken from behind first) |

The bar rule is reproduced at tick level as `TT` (a print one tick through our price), and an optimistic bound as `TO`
(any print at our price fills us). How large is the queue our orders join?
"""),
        code(r'''
fq = pd.read_parquet(TAB / "fills_Q_sample.parquet")   # 60k-fill sample per strategy (histograms only)
rows = pd.read_parquet(WQ / "rows.parquet")
a = rows[rows.fill == "Q"].groupby("strat").agg(ahead_lots=("ahead0_mean", "median"), placed=("placed", "mean"), kept=("kept", "mean"),
                                                 cancels=("cancels", "mean"), postonly_rejects=("postonly_rejects", "mean"))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for s_ in ["D", "G", "TJ"]:
    x = fq[(fq.strat == s_)].ahead0.dropna()
    ax[0].hist(np.log10(1 + x), bins=40, alpha=.5, label=s_, color=STRC[s_], density=True)
ax[0].set_xlabel("log10(1 + lots ahead at join), filled orders"); ax[0].legend(); ax[0].set_title("queue ahead of our filled orders")
for s_ in ["D", "G", "TJ"]:
    x = fq[(fq.strat == s_)].age_ms.dropna() / 1000
    ax[1].hist(np.log10(1 + x), bins=40, alpha=.5, label=s_, color=STRC[s_], density=True)
ax[1].set_xlabel("log10(1 + seconds from live to fill)"); ax[1].set_title("time a filled order rested"); ax[1].legend()
plt.tight_layout(); plt.show(); a.round(1)
'''),
        md("## 3. Realism check on live fills (H-WKMMQ-1)\nThe oil MM run mm12101421 (CLUSDT + BZUSDT, 2026-12-10 14:22 to 12-11 07:44 UTC) "
           "placed 4,239 post-only orders; 1,205 of them filled. Each is replayed through the engine as an exogenous order, sent at its "
           "journal time and cancelled at its journal cancel time. Registered criterion: the queue model Q fills within ±25% as many "
           "orders as really filled, and agrees order by order on ≥ 80%."),
        code(r'''
c = ev["calib"]
t = pd.DataFrame(c["by_model"]).T[["orders", "live_filled", "sim_filled", "ratio", "agreement", "recall", "precision", "fill_time_err_s_median", "fill_time_abs_err_s_median"]]
print("verdict H-WKMMQ-1:", c["verdict_H1"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
order = ["TT", "Qnone", "Q300", "Q200", "Q", "Q50", "Q0", "TO"]
t2 = t.loc[[o for o in order if o in t.index]]
ax[0].bar(t2.index, t2.ratio.astype(float), color=[FILLC.get(i, "#3b6ea8") for i in t2.index]); ax[0].axhspan(.75, 1.25, color="g", alpha=.1)
ax[0].axhline(1, color="k", lw=.7); ax[0].set_title("simulated / live filled orders (green band = registered ±25%)")
ax[1].bar(t2.index, t2.agreement.astype(float), color=[FILLC.get(i, "#3b6ea8") for i in t2.index]); ax[1].axhline(.8, color="g", ls="--")
ax[1].set_ylim(.5, 1); ax[1].set_title("order-by-order agreement (filled vs not)")
plt.tight_layout(); plt.show(); t.astype(float).round(3)
'''),
        code(r'''
os_ = pd.read_parquet(WQ / "calib" / "orders_sim.parquet")
q = os_[os_.fill == "Q"].copy()
q["dist_ticks"] = np.nan
q["life_s"] = (q.cancel_ms - q.place_ms) / 1000
q["grp"] = np.select([q.live_filled & q.sim_filled, q.live_filled & ~q.sim_filled, ~q.live_filled & q.sim_filled], ["both", "live only", "sim only"], "neither")
print(q.groupby(["symbol", "grp"]).size().unstack().fillna(0).astype(int))
fig, ax = plt.subplots(figsize=(10, 4))
for g_, x in q.groupby("grp"):
    ax.hist(np.log10(1 + x.life_s.clip(0, 1e5)), bins=40, alpha=.5, label=g_, density=True)
ax.set_xlabel("log10(1 + order life in s)"); ax.legend(); ax.set_title("which orders the model gets wrong, by order life"); plt.show()
'''),
        md("## 4. Validation: the tick engine with the bar rule vs the bar replay\nSame strategies, same symbol-weekends. `TT` applies the "
           "bar rule (a print one tick through) to every tick with 100 ms latency and a real post-only check; the bar replay uses 1-minute "
           "highs and lows. They should agree closely in fills and net; they differ in intra-minute timing only."),
        code(r'''
v = pd.DataFrame(ev["validation"]["tt_vs_bar"]); print(ev["validation"]["engine"])
sw = pd.read_parquet(TAB / "symwk_net.parquet")
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
for ax, s_ in zip(axs, ["D", "DH", "G", "DM"]):
    a = sw[(sw.strat == s_) & (sw.fill == "BAR")][["fri", "symbol", "net"]].merge(sw[(sw.strat == s_) & (sw.fill == "TT")][["fri", "symbol", "net"]], on=["fri", "symbol"], suffixes=("_bar", "_tt"))
    ax.scatter(a.net_bar, a.net_tt, s=6, alpha=.5); lim = np.nanpercentile(np.abs(a[["net_bar", "net_tt"]].values), 99)
    ax.plot([-lim, lim], [-lim, lim], "k", lw=.5); ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_title(f"{s_}: corr {a.net_bar.corr(a.net_tt):.2f}"); ax.set_xlabel("bar net"); ax.set_ylabel("tick TT net")
plt.tight_layout(); plt.show(); v.round(3)
'''),
        md("## 5. Where queue fills come from\nShares of each strategy's fills under Q by cause: a print at our price that ate the queue "
           "ahead of us (`queue`), a print through our price (`through`), or a real order crossing our level (`cross`)."),
        code(r'''
x = rt[(rt.fill == "Q")][["segment", "strat", "fills_symwk", "share_queue", "share_through", "share_cross"]]
x.pivot_table(index="strat", columns="segment", values=["fills_symwk", "share_queue", "share_through", "share_cross"]).round(3)
'''),
        md("_Interpretation_\n\n{interp07}"),
    ]


def nb08() -> list:
    return [
        md("""
# 08 · Re-evaluating the weekend books with queue-aware fills

**Question.** Was the WKMM / WKMMF null result (no weekend TradFi quoting book or grid earns in the clean holdout) an
artefact of the bar fill model? Here every book is replayed on the real order book and tape of the same 507 symbol-weekends
(16 symbols, 37 weekends) under the queue model, and compared with the bar replay of the same quotes.

Books: **D** (WKMM calibrated depth), **DH** (D + registered Hurst gate), **G** (WKMMF G*: geometric 50 bp grid, hourly
anchor), **TJ** (join the touch on both sides; only testable with a book), **TJH** (TJ + Hurst gate), and the momentum-skew
variants **DM / TJM** (exploratory here; forward-only as registered).

Units: net USD per symbol-weekend (one minimum lot, ~6-9 USD; caps 3 lots), weekly mean with Newey-West t. Markouts in bp
per fill, signed in the fill's favour.
"""),
        code(SETUP),
        md("## 1. The replay table\nPrimary fill model `Q` (queue, pro-rata cancels, 100 ms) next to the bar replay (`BAR`) and the tick "
           "bar-rule (`TT`)."),
        code(r'''
cols = ["strat", "fill", "net_symwk", "nw_t", "book_usd_wk", "worst_wk", "pct_wk_pos", "mean_dd", "fills_symwk", "mk1", "mk15", "mk60", "edge0", "net_bp_fill", "mean_abs_lots"]
for seg_ in ["clean_holdout", "llm_in_sample"]:
    x = rt[(rt.segment == seg_) & rt.fill.isin(["Q", "BAR", "TT"])][cols].sort_values(["strat", "fill"])
    print(seg_); display(x.round(3))
'''),
        code(r'''
fig, axs = plt.subplots(1, 2, figsize=(14, 4.5), sharey=False)
for ax, seg_ in zip(axs, ["llm_in_sample", "clean_holdout"]):
    x = rt[rt.segment == seg_]
    strats = ["D", "DH", "DM", "G", "TJ", "TJH", "TJM"]; fills = ["BAR", "TT", "Q", "Qnone", "Q50", "Q200", "TO"]
    w = .12
    for k, f_ in enumerate(fills):
        y = [x[(x.strat == s_) & (x.fill == f_)].nw_mean_wk.mean() for s_ in strats]
        ax.bar(np.arange(len(strats)) + (k - 3) * w, y, w, label=f_, color=FILLC[f_])
    ax.axhline(0, color="k", lw=.6); ax.set_xticks(range(len(strats))); ax.set_xticklabels(strats)
    ax.set_title(f"{seg_}: USD per symbol-weekend"); ax.set_yscale("symlog", linthresh=0.05)
axs[0].legend(ncol=4, fontsize=8); plt.tight_layout(); plt.show()
'''),
        md("## 2. Where the money goes: spread captured vs adverse selection\n`edge0` is the half-spread captured against the mid at the "
           "moment of the fill; the markouts show what the mid does afterwards. A maker earns `edge0 + markout`."),
        code(r'''
fq = pd.read_parquet(TAB / "agg_strat.parquet"); fk = pd.read_parquet(TAB / "agg_kind.parquet")
fig, ax = plt.subplots(figsize=(10, 4))
for s_ in ["D", "DH", "G", "TJ", "TJH"]:
    x = fq[(fq.strat == s_) & (fq.segment == "clean_holdout")].iloc[0]
    ax.plot([0, 1, 15, 60], [x.edge0, x.mk1, x.mk15, x.mk60], "o-", label=f"{s_} (n={int(x.n)})", color=STRC[s_])
ax.axhline(0, color="k", lw=.6); ax.set_xlabel("minutes after the fill"); ax.set_ylabel("bp, in the fill's favour")
ax.set_title("clean_holdout, queue model Q: spread at fill (0) and mid markouts"); ax.legend(); plt.show()
fk.round(2)
'''),
        md("## 3. By symbol and class (net USD per symbol-weekend, Q)"),
        code(r'''
ps = pd.read_parquet(TAB / "per_symbol.parquet")
x = ps[(ps.segment == "clean_holdout") & ps.strat.isin(["D", "G", "TJ", "TJH"])].pivot_table(index=["aclass", "symbol"], columns="strat", values="net")
fig, ax = plt.subplots(figsize=(11, 4.5))
x.plot.bar(ax=ax, color=[STRC[c] for c in x.columns]); ax.axhline(0, color="k", lw=.6); ax.set_title("clean_holdout, Q: mean net per symbol-weekend")
plt.tight_layout(); plt.show(); x.round(3)
'''),
        md("## 4. Toxicity filters at the touch: local Hurst (H-WKMMQ-8) and fill cause (H-WKMMQ-9)"),
        code(r'''
ah = pd.read_parquet(TAB / "agg_H.parquet")
b = ah[(ah.Hq > 0) & ah.strat.isin(["TJ", "D"])].pivot_table(index="Hq", columns=["strat", "segment"], values="mk15")
fig, ax = plt.subplots(figsize=(8, 3.6))
for (st, seg_), y in b.items():
    ax.plot(b.index, y, "o-" if st == "TJ" else "s--", color=SEGC[seg_], label=f"{st} {seg_}")
ax.axhline(0, color="k", lw=.6); ax.set_xlabel("H_local quintile (WKMM in-sample edges)"); ax.set_ylabel("mk15 bp")
ax.set_title("fills under Q: 15 min markout by local Hurst at the decision minute"); ax.legend(); plt.show()
print({s: ev["seg"][s]["H-WKMMQ-8"].get("slope") for s in ev["seg"]}); b.round(2)
'''),
        code(r'''
pd.DataFrame({s: {k: ev["seg"][s]["H-WKMMQ-9"].get(k) for k in ["mk_a", "mk_b", "diff", "n_a", "n_b", "n_cross", "mk_cross", "p_one"]} for s in ev["seg"]}).T
'''),
        md("## 5. The momentum lead (exploratory on these weekends; forward-only as registered)\nWKMMF saw that fills taken in the "
           "direction of the last 15-minute move lose and fills against it gain. Here: the same split on queue-model fills, and the "
           "skewed books DM / TJM, which stop adding on the aligned side. None of this counts as evidence: the lead came from these weekends."),
        code(r'''
al = pd.read_parquet(TAB / "agg_aligned.parquet")
x = al[al.aligned.isin([-1, 1]) & al.strat.isin(["D", "TJ", "G"])].pivot_table(index=["segment", "strat"], columns="aligned", values=["mk15", "mk60", "n"])
print("aligned = +1: fill in the direction of the last 15 min move"); display(x.round(2))
pd.DataFrame({s: {k: (v["diff"]["mean"], v["diff"]["t"]) if "diff" in v else (v["mean"], v["t"]) for k, v in ev["seg"][s]["exploratory_momentum"].items()} for s in ev["seg"]})
'''),
        md("## 6. Verdicts"),
        code(r'''
import yaml
reg = yaml.safe_load((ROOT / "research/hypotheses.yaml").read_text(encoding="utf-8"))["hypotheses"]
rows = [{"id": "H-WKMMQ-1", "claim": reg["H-WKMMQ-1"]["title"], "in-sample": "n/a", "holdout": ev["calib"]["verdict_H1"], "holdout Holm p": None, "overall": ev["calib"]["verdict_H1"]}]
for i in range(2, 10):
    h = f"H-WKMMQ-{i}"; a, b_ = ev["seg"]["llm_in_sample"][h], ev["seg"]["clean_holdout"][h]
    stat = lambda d: d.get("mean", d.get("slope", d.get("diff")))
    rows.append({"id": h, "claim": reg[h]["title"], "in-sample": f'{a["verdict"]} ({stat(a):+.3f})', "holdout": f'{b_["verdict"]} ({stat(b_):+.3f})',
                 "holdout Holm p": b_["p_holm"], "overall": ev["overall"][h]})
for h in ("H-WKMMQ-10", "H-WKMMQ-11"):
    rows.append({"id": h, "claim": reg[h]["title"], "in-sample": "n/a", "holdout": "open (forward only)", "holdout Holm p": None, "overall": "open"})
pd.set_option("display.max_colwidth", 70); pd.DataFrame(rows)
'''),
        md("_Interpretation_\n\n{interp08}"),
    ]


BUILD = {"07_queue_model": nb07, "08_queue_replay": nb08}


def build(only: list[str] | None = None, execute: bool = True) -> None:
    ip = NB / "_interpretation_wkmmq.json"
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
