"""Build and execute research/notebooks/wkmm/14_tick_replay.ipynb (WKMMT), from precomputed artefacts only.

    uv run python -m ai_trader.research.wkmmt_notebooks [--no-exec]

Interpretation cells come from research/notebooks/wkmm/_interpretation_wkmmt.json (written after the results were read).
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
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmt_eval as te
ROOT = ws.ROOT
WT = ROOT / "data/research/wkmmt"; TAB = WT / "tables"
plt.rcParams.update({"figure.dpi": 72, "figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 170); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 4)
ENGC = {"B": "#555555", "TT": "#3b6ea8", "TO": "#6aa84f", "Q": "#c0392b"}
ev = json.loads((WT / "eval.json").read_text())
T = ev["tests"]; TB = ev["tables"]
eu = pd.DataFrame(TB["engine_universe"])
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def nb14() -> list:
    return [
        md("""
# 14 · Tick-by-tick and queue-aware replay of the close-anchored ladder R* (WKMMT)

**The user's request (2026-12-15).** Replace the 1-minute bars with tick-by-tick data, only for the symbols that showed
positive expected value, simulate with realistic fills, and check whether the bars were *under*-counting fills.

**Rule R\\* F0 (WKMMR, unchanged).** One minimum lot sold at S1 = P_ref·e^{+32σ}, one bought at B1 = P_ref·e^{−32σ}
(P_ref = the Friday close, σ = the 1-minute weekend σ of the previous ≤ 4 weekends), post-only clamp at the last price ± 1
tick, flattened at T_e (Sun 17:00 ET).

**Engines on identical inputs.**
- **B**: WKMMR's bar engine (a 1 m bar must trade one tick *through* the order), one symbol per book.
- **TT**: the same rule on prints (strictly through).
- **TO**: any opposite-side print *at* our price fills us (no queue): the optimistic tick bound.
- **Q**: at-wkmmq's queue model (join behind the displayed size; prints at our price eat the queue first; cancels pro rata).

Latency is 250 ms or 1 s, and the decision clock is 1 m or 1 s. The exit at T_e walks the real L2 book, plus the taker fee.

**Status.** Hypotheses H-WKMMT-1..12 were registered before any replay. H-5..8 are EXPLORATORY because R\\* and its holdout
had already been seen, and S1 is a post-hoc class split. The honest version of "only the positive-EV symbols" is S2: the
symbols chosen on llm_in_sample weekends, then scored on clean_holdout only.
"""),
        code(SETUP),
        md("## 1. Coverage: which symbol-weekends have tick trades and L2"),
        code(r'''
cov = pd.read_parquet(WT / "coverage.parquet"); cov["fri"] = pd.to_datetime(cov.fri).dt.date
h = cov[cov.segment != "forward"]
print(h.groupby("segment")[["tick_ok", "ob_ok", "both"]].sum(), "\n")
print(h.groupby("aclass").agg(symbols=("symbol", "nunique"), sym_wk=("symbol", "size"), both=("both", "sum")))
order = h.groupby("symbol").fri.min().sort_values().index
M = h.assign(b=h.both.astype(float)).pivot_table(index="symbol", columns="fri", values="b", aggfunc="max").reindex(order)
fig, ax = plt.subplots(figsize=(12, 13))
ax.imshow(M.fillna(-1).values.astype(float), aspect="auto", cmap="RdYlGn", vmin=-1, vmax=1, interpolation="nearest")
ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index, fontsize=6)
ax.set_xticks(range(len(M.columns))); ax.set_xticklabels([str(c)[5:] for c in M.columns], rotation=90, fontsize=7)
cut = sum(c < ws.CUTOFF for c in M.columns) - 0.5
ax.axvline(cut, color="k", lw=1.5); ax.set_title("tick + L2 available (green), missing (yellow), no WKMMR book (red); line = knowledge cutoff")
ax.grid(False); plt.show()
'''),
        md("## 2. One weekend up close: NVDA, Fri 2026-12-04 (ticks, L2 touch, our ladder, fills by engine)"),
        code(r'''
ex = WT / "example" / "NVDAUSDT_2026-12-04"
s = json.loads((ex / "summary.json").read_text()); sp = json.loads((ex / "spec.json").read_text())
l1 = pd.read_csv(ex / "l1s.csv.gz"); l1["t"] = pd.to_datetime(l1.ts, unit="ms", utc=True)
tr = pd.read_parquet(WT / "events" / "2026-12-04" / "NVDAUSDT.trades.parquet"); tr["t"] = pd.to_datetime(tr.ts_us, unit="us", utc=True)
fl = pd.read_csv(ex / "fills.csv.gz"); fl["t"] = pd.to_datetime(fl.ts, unit="ms", utc=True)
od = pd.read_csv(ex / "orders.csv.gz")
fb = pd.read_parquet(WT / "fills_B.parquet"); fb = fb[(fb.symbol == "NVDAUSDT") & (pd.to_datetime(fb.fri).dt.date.astype(str) == "2026-12-04")]
fb["t"] = pd.to_datetime(fb.ts, unit="ms", utc=True)
S1, B1 = s["variants"][0]["sell_levels"][0], s["variants"][0]["buy_levels"][0]
t0, t1 = pd.to_datetime(sp["start_ms"], unit="ms", utc=True), pd.to_datetime(sp["end_ms"], unit="ms", utc=True)
print(f"P_ref {sp['p_ref']}  sigma {sp['sigma']:.5f}  S1 {S1}  B1 {B1}  lot {sp['lot_qty']}  window {t0} .. {t1}")
print(pd.DataFrame([{k: v[k] for k in ("name", "net", "fills", "buys", "sells", "exit_pos_lots", "exit_cost")} for v in s["variants"]]).set_index("name").round(4))
fig, axes = plt.subplots(2, 1, figsize=(12, 8))
for ax, (a, b) in zip(axes, [(t0, t1), (pd.Timestamp("2026-12-06 13:30", tz="UTC"), pd.Timestamp("2026-12-06 14:30", tz="UTC"))]):
    w = l1[(l1.t >= a) & (l1.t <= b)]; x = tr[(tr.t >= a) & (tr.t <= b)]
    ax.fill_between(w.t, w.bid, w.ask, color="#bbbbbb", step="post", label="L2 touch (bid..ask, 1 s)")
    ax.scatter(x.t, x.price, s=2, c=np.where(x.side > 0, "#2a7ab9", "#d35400"), label="prints (blue = buy taker)")
    ax.axhline(sp["p_ref"], color="k", ls=":", lw=1, label="P_ref"); ax.axhline(S1, color="#c0392b", lw=1, label="S1"); ax.axhline(B1, color="#3b6ea8", lw=1, label="B1")
    for eng, mk in (("B", "s"), ("TT_250_1m", "^"), ("TO_250_1m", "v"), ("Q_250_1m", "o")):
        f = fb if eng == "B" else fl[(fl.variant == eng) & (fl.kind != "exit")]
        f = f[(f.t >= a) & (f.t <= b)]
        ax.scatter(f.t, f.price, marker=mk, s=60, facecolors="none", edgecolors=ENGC[eng.split("_")[0]], lw=1.5, label=f"fill {eng}")
    ax.set_xlim(a, b)
axes[0].legend(fontsize=7, ncol=4, loc="upper left"); axes[0].set_title("whole window"); axes[1].set_title("zoom: Sunday 13:30-14:30 UTC")
plt.tight_layout(); plt.show()
print(od[od.variant.isin(["Q_250_1m", "TT_250_1m"])].assign(placed=lambda d: pd.to_datetime(d.placed_ms, unit="ms")).drop(columns=["placed_ms"]).head(20))
'''),
        md("## 3. Fills: does tick level give more or fewer fills than the bars?"),
        code(r'''
for sg in te.SEGS:
    r = T["seg"][sg]
    print(f"{sg}: fills/sym-wk Q {r['H-WKMMT-1']['fills_Q']:.3f} vs B {r['H-WKMMT-1']['fills_B']:.3f}  (paired diff {r['H-WKMMT-1']['mean']:+.3f}, t {r['H-WKMMT-1']['t']:.1f});"
          f"  TT/B ratio {r['H-WKMMT-4']['ratio']:.3f}, corr {r['H-WKMMT-4']['corr_fills']:.2f}")
print(json.dumps(TB["fill_match"], indent=1))
fx = eu[eu.universe == "S0"].pivot_table(index="engine", columns="segment", values="fills_symwk")
fx = fx.reindex(["B", *[v for v in ev["variants"]]])
ax = fx.plot.bar(figsize=(11, 4), color=["#c0392b", "#999999"]); ax.set_ylabel("fills (order lots) per symbol-weekend"); ax.set_title("fills by engine, S0"); plt.show()
fd = pd.DataFrame(TB["fills"]); print(fd.set_index(["variant", "segment"]).round(3).T)
'''),
        md("## 4. Net by engine and universe"),
        code(r'''
cols = ["engine", "universe", "segment", "net", "t", "n_symwk", "total_usd", "book_usd_wk", "wk_pos", "top3_share", "fills_symwk",
        "mk1", "mk5", "mk15", "mk60", "exit_cost_symwk", "net_bp_fill"]
main = eu[eu.engine.isin(["B", "TT_250_1m", "TO_250_1m", "Q_250_1m"])][cols]
display(main.sort_values(["segment", "universe", "engine"]).round(4))
bw = pd.DataFrame(TB["by_week"]); bw["fri"] = pd.to_datetime(bw.fri)
fig, ax = plt.subplots(figsize=(11, 4))
for e, c in (("B", ENGC["B"]), ("TT_250_1m", ENGC["TT"]), ("TO_250_1m", ENGC["TO"]), ("Q_250_1m", ENGC["Q"])):
    x = bw[bw.engine == e].sort_values("fri"); ax.plot(x.fri, x.net.cumsum(), label=e, color=c)
ax.axvline(pd.Timestamp(ws.CUTOFF), color="k", ls=":"); ax.set_ylabel("cumulative book USD (S0, one lot per symbol)"); ax.legend(); plt.show()
sens = eu[(eu.universe == "S0")][["engine", "segment", "net", "t", "fills_symwk", "mk15"]]
display(sens.pivot_table(index="engine", columns="segment", values=["net", "fills_symwk"]).round(4))
'''),
        md("## 5. The user's selection, done honestly: S2 and the selection-bias estimate"),
        code(r'''
rows = []
for e, d in TB["selection"].items():
    for k in ("s2_in", "s2_out", "rest_in", "rest_out", "naive_all", "naive_out", "all_out"):
        if d.get(k):
            rows.append({"engine": e, "set": k, "net": d[k]["net"], "t": d[k]["t"], "n_symwk": d[k]["n_symwk"], "total_usd": d[k]["total_usd"]})
sb = pd.DataFrame(rows); display(sb.pivot_table(index="set", columns="engine", values="net").round(4))
print({e: (d["n_s2"], d["n_insample_symbols"], d["naive_n"]) for e, d in TB["selection"].items()}, "(S2 size, symbols with in-sample data, naive size)")
h8 = T["seg"]["clean_holdout"]["H-WKMMT-8"]; h7 = T["seg"]["clean_holdout"]["H-WKMMT-7"]
print(f"S2(Q): in-sample {h8['in_sample']:+.4f} -> holdout {h8['holdout']:+.4f}; gap {h8['mean']:+.4f} (t {h8['t']:.2f}); holdout test t {h7['t']:.2f}")
fig, ax = plt.subplots(figsize=(9, 4))
p = sb[sb.set.isin(["s2_in", "s2_out", "naive_all", "all_out"])].pivot_table(index="engine", columns="set", values="net")[["s2_in", "s2_out", "naive_all", "all_out"]]
p.plot.bar(ax=ax, color=["#e69138", "#c0392b", "#999999", "#3b6ea8"]); ax.axhline(0, color="k", lw=.8)
ax.set_ylabel("USD per symbol-weekend (weekly mean)"); ax.set_title("selected in-sample (s2_in) vs the same symbols out of sample (s2_out)"); plt.show()
'''),
        md("## 6. By class, by weekend, and how concentrated the P&L is"),
        code(r'''
bc = pd.DataFrame(TB["by_class"])
display(bc[bc.engine.isin(["B", "Q_250_1m", "TO_250_1m"])].pivot_table(index=["segment", "aclass"], columns="engine", values="net").round(4))
x = bw[bw.engine.isin(["B", "Q_250_1m"])].pivot_table(index="fri", columns="engine", values="net")
ax = x.plot.bar(figsize=(12, 4), color=[ENGC["B"], ENGC["Q"]]); ax.set_xticklabels([str(t)[5:10] for t in x.index], rotation=90); ax.set_ylabel("book USD"); plt.show()
print(main[["engine", "universe", "segment", "top3_share"]].round(2).to_string(index=False))
print("U97 bar book with the 200 USD gross cap vs single-symbol B:", json.dumps(TB["u97_cap"], indent=1))
'''),
        md("## 7. Tests (Holm within segment)"),
        code(r'''
rows = []
for sg in te.SEGS:
    for h, d in T["seg"][sg].items():
        rows.append({"id": h, "segment": sg, "mean": d.get("mean"), "t": d.get("t"), "p_holm": d.get("p_holm"), "verdict": d["verdict"]})
display(pd.DataFrame(rows).pivot_table(index="id", columns="segment", values=["mean", "t", "verdict"], aggfunc="first"))
print(json.dumps(T["overall"], indent=1))
'''),
        md("## 8. Forward weekend Fri 2026-12-11 (descriptive; H-WKMMR-F is unchanged)"),
        code(r'''
f = WT / "fwd" / "2026-12-11" / "score.json"
if f.is_file():
    d = json.loads(f.read_text())
    display(pd.DataFrame(d["cells"]).T.round(4))
    print(json.dumps(d.get("recorder_vs_quote_saver", {}), indent=1))
print("H-WKMMT-F (S2F under Q) starts Fri 2026-12-18; selection:", json.loads((WT / "selection.json").read_text())["symbols"] if (WT / "selection.json").is_file() else None)
'''),
        md("## 9. Reading\n{interp14}"),
    ]


BUILD = {"14_tick_replay": nb14}


def build(execute: bool = True) -> None:
    ip = NB / "_interpretation_wkmmt.json"
    interp = json.loads(ip.read_text(encoding="utf-8")) if ip.is_file() else {}
    for name, fn in BUILD.items():
        cells = fn()
        for c in cells:
            if c.cell_type == "markdown" and "{interp14}" in c.source:
                c.source = c.source.replace("{interp14}", interp.get("interp14", "(to be written)"))
        nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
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
