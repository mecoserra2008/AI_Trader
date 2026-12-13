"""Build and execute research/notebooks/wkmm/13_close_anchored_filtered.ipynb (WKMMR), from precomputed artefacts only.

    uv run python -m ai_trader.research.wkmmr_notebooks [--no-exec]

Interpretation cells come from research/notebooks/wkmm/_interpretation_wkmmr.json (written after the results were read).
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
WR = ROOT / "data/research/wkmmr"; TAB = WR / "tables"
plt.rcParams.update({"figure.dpi": 72, "figure.figsize": (10, 4), "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30); pd.set_option("display.precision", 3)
SEGC = {"llm_in_sample": "#999999", "clean_holdout": "#c0392b"}
CELLC = {"F0": "#3b6ea8", "FN": "#6aa84f", "FM": "#e69138", "FNM": "#76a5af", "FNrev": "#c27ba0"}
ev = json.loads((WR / "eval.json").read_text())
sel = json.loads((WR / "selection.json").read_text())
rep = pd.read_parquet(WR / "rep.parquet"); rep["fri"] = pd.to_datetime(rep.fri).dt.date
R = rep[rep.strat == sel["R_star"]["name"]]
'''


def md(s: str):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s: str):
    return nbf.v4.new_code_cell(s.strip())


def nb13() -> list:
    return [
        md("""
# 13 · Close-anchored, side-restricted quoting with news and momentum filters (WKMMR)

**The user's proposal (2026-12-13).** Sell only above the Friday close (P_ref), buy only below it; flatten everything at
the touch; skip the weekends (or symbols) that a news-toxicity filter, a momentum-toxicity filter, or both take out.

**Status of the evidence. Read this first.** Every historical number in this notebook is **EXPLORATORY**. P_ref anchoring
(WKMM's B2), the Hurst and news filters and the Friday-close grid leads (WKMMF) were all looked at on these same 37 weekends
before this notebook was written. History can motivate the idea but cannot confirm it. The confirmatory test is
**H-WKMMR-F**, scored forward over 8 weekends from Friday 2026-12-11.

Hypotheses H-WKMMR-1..11 and F were registered (research/hypotheses_pending/WKMMR.yaml) at 18:45 UTC, before any number
of rule R was computed. An important fact noted at registration: WKMM's B2 was *already* almost side-restricted (its bid
sits below P_ref and its ask above it for |x| <= 3 lots), so the core of the proposal was tested once before.
"""),
        code(SETUP),
        md("## 1. The rule\nA fixed ladder around P_ref: sell levels S_k = P_ref·e^{+kDσ}, buy levels B_k = P_ref·e^{-kDσ} "
           "(σ = the 1-minute weekend σ_W). A level accepts m fills. With inventory x the next ask sits at level "
           "k_a = max(1, ⌈(max(−x,0)+1)/m⌉); if the price is already through that level, the post-only clamp puts the order one "
           "tick outside the last close. So R never sells below P_ref and never buys above it. A short built above P_ref is "
           "only covered at B_1 or lower, or at the T_e flatten."),
        code(r'''
from ai_trader.research import wkmmr_sim as rs
cfg = rs.Cfg(sel["R_star"]["D"], sel["R_star"]["L"], sel["R_star"]["m"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
d = np.linspace(-4.5, 4.5, 901)            # deviation from P_ref in units of D*sigma
for a, (L, m) in zip(ax, ((3, 1), (cfg.L, cfg.m))):
    for k in range(1, L + 1):
        a.axhline(k, color="#c0392b", lw=.8, ls="--"); a.axhline(-k, color="#3b6ea8", lw=.8, ls="--")
    # target inventory if the price walks out from P_ref and stays there (one fill per level per pass)
    tgt = -np.clip(np.floor(np.maximum(d, 0)), 0, L) * m + np.clip(np.floor(np.maximum(-d, 0)), 0, L) * m
    a.step(np.clip(tgt, -3, 3), d, where="post", color="k", lw=2)
    a.axhline(0, color="k", lw=1.5); a.text(2.2, 0.08, "P_ref (Friday close)")
    a.set_xlabel("inventory (lots)"); a.set_ylabel("price, units of D·σ from P_ref"); a.set_xlim(-3.6, 3.6)
    a.set_title(f"L={L}, m={m}: sell levels (red) only above, buy levels (blue) only below")
    a.annotate("sells only", (-2.5, 2.5), color="#c0392b"); a.annotate("buys only", (1.2, -2.5), color="#3b6ea8")
plt.suptitle(f"Rule R; chosen in-sample: {cfg.name}"); plt.tight_layout(); plt.show()
print("stage-1 in-sample scores (USD per symbol-weekend):"); pd.Series(sel["scores_stage1"]).sort_values(ascending=False).round(4)
'''),
        md("## 2. Inventory paths on example weekends\nR* without filters. Each panel shows one book's price (left axis, as a "
           "deviation from P_ref in bp) and the inventory (right axis). The examples are the books with the largest |net| on "
           "two holdout weekends and one in-sample weekend (chosen by a fixed rule, not by eye)."),
        code(r'''
z = np.load(WR / "paths.npz", allow_pickle=False)
keys = sorted({k.split("|")[0] for k in z.files})
f0 = R[R.cell == "F0"]
wk = f0.groupby("fri").net.apply(lambda s: s.abs().sum())
ins = [str(f) for f in wk.index if str(f) < "2026-07-01"]; hold = [str(f) for f in wk.index if str(f) >= "2026-07-01"]
pick = ([max(ins, key=lambda f: wk.loc[pd.Timestamp(f).date()])] if ins else []) + sorted(hold, key=lambda f: -wk.loc[pd.Timestamp(f).date()])[:2]
fig, axs = plt.subplots(len(pick), 2, figsize=(13, 3.3 * len(pick)), squeeze=False)
for r_, f in enumerate(pick):
    syms = list(z[f"{f}|syms"]); P = z[f"{f}|path"]; C = z[f"{f}|C"]; pr = z[f"{f}|p_ref"]; S = z[f"{f}|S"]; B = z[f"{f}|B"]
    g = f0[f0.fri == pd.Timestamp(f).date()].set_index("symbol")
    top = sorted(syms, key=lambda s: -abs(g.net.get(s, 0)))[:2]
    for c_, s in enumerate(top):
        j = syms.index(s); a = axs[r_, c_]
        dev = np.log(C[:, j] / pr[j]) * 1e4
        a.plot(dev, color="#555555", lw=.8)
        for k in range(S.shape[1]):
            a.axhline(np.log(S[j, k] / pr[j]) * 1e4, color="#c0392b", ls="--", lw=.7)
            a.axhline(np.log(B[j, k] / pr[j]) * 1e4, color="#3b6ea8", ls="--", lw=.7)
        a.axhline(0, color="k", lw=1); a.set_ylabel("ln(P/P_ref), bp")
        b = a.twinx(); b.step(range(len(P)), P[:, j], color="#b7950b", lw=1.5, where="post"); b.set_ylim(-3.5, 3.5); b.set_ylabel("lots")
        a.set_title(f"{f} {s}: net {g.net.get(s, np.nan):+.3f} USD (E1), {g.net_e2.get(s, np.nan):+.3f} (E2)")
        a.set_xlabel("minutes since W_q start (Fri 20:00 ET)")
plt.tight_layout(); plt.show()
'''),
        md("## 3. Filter on/off maps\nWhich weekends and symbols each filter takes out. FN skips a symbol-weekend when the news "
           "score at W_q start exceeds its frozen threshold (and goes reduce-only from Sunday 00:00 UTC if Saturday's news "
           "trips it). FM switches the adding side to reduce-only minute by minute. FNrev trades *only* on event weekends."),
        code(r'''
print("FN* =", sel["FN_star_name"], "  FM* =", sel["FM_star_name"])
fm = pd.read_csv(TAB / "filter_map.csv", parse_dates=["fri"])
piv = fm.pivot_table(index="fri", columns="cell", values="traded_share")
f0t = R[R.cell == "F0"].groupby("fri").apply(lambda g: float((g.fills > 0).mean()), include_groups=False)
piv["F0"] = f0t.reindex(piv.index.date).values
fig, ax = plt.subplots(figsize=(12, 4.5))
im = ax.imshow(piv[["F0", "FN", "FM", "FNM", "FNrev"]].T.values, aspect="auto", cmap="Greens", vmin=0, vmax=1)
ax.set_yticks(range(5)); ax.set_yticklabels(["F0", "FN", "FM", "FNM", "FNrev"])
ax.set_xticks(range(len(piv))); ax.set_xticklabels([d.strftime("%m-%d") for d in piv.index], rotation=90, fontsize=8)
ax.axvline(sum(d < pd.Timestamp("2026-07-01") for d in piv.index) - .5, color="r", lw=2)
ax.set_title("share of books that traded at all, per weekend (red line = knowledge cutoff)"); plt.colorbar(im, ax=ax); plt.show()
fn = R[R.cell == "FN"]
sk = fn.groupby("fri").skip_ws.first() if "skip_ws" in fn else None
print("FN: mean share of symbol-weekends skipped at W_q start:", None if sk is None else round(float(sk.mean()), 3))
fmc = R[R.cell == "FM"]
print("FM: mean share of minutes with the bid / ask reduce-only:", round(float(fmc.ro_bid_share.mean()), 3), round(float(fmc.ro_ask_share.mean()), 3))
print("FNrev event starts:"); print(R[R.cell == "FNrev"].groupby("fri").event_start.first().value_counts())
'''),
        md("## 4. P&L: cells, exits and classes (bars)\nUSD per symbol-weekend (weekly mean, NW t), with the frozen reference books "
           "B2 (P_ref quoter), D (calibrated depth), DH (Hurst gate) and G* (WKMMF grid) from their original replays on the same "
           "weekends."),
        code(r'''
mt = pd.read_csv(TAB / "replay_main.csv")
cols = ["segment", "book", "exit", "net", "t", "book_usd_wk", "worst_wk", "wk_pos", "fills_symwk", "mk1", "mk15", "mk60", "net_bp_fill", "traded_share"]
mt[[c for c in cols if c in mt]].round(4)
'''),
        code(r'''
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for a, seg in zip(ax, ("llm_in_sample", "clean_holdout")):
    d = mt[mt.segment == seg].copy(); d["lab"] = d.book + " " + d.exit
    d = d[(d.exit == "E1") | d.book.str.startswith("R*")]
    a.barh(d.lab, d.net, color=[CELLC.get(b.split()[-1], "#999999") if b.startswith("R*") else "#555555" for b in d.book],
           xerr=(d.net / d.t).abs().fillna(0), alpha=.85)
    a.axvline(0, color="k"); a.set_title(seg); a.set_xlabel("USD per symbol-weekend (±1 NW se)")
plt.tight_layout(); plt.show()
'''),
        code(r'''
bc = pd.read_csv(TAB / "by_class.csv")
p = bc[bc.segment == "clean_holdout"].pivot_table(index="aclass", columns=["cell", "exit"], values="net")
print("clean_holdout, USD per symbol-weekend by class"); p.round(4)
'''),
        code(r'''
p = bc[bc.segment == "llm_in_sample"].pivot_table(index="aclass", columns=["cell", "exit"], values="net")
print("llm_in_sample, USD per symbol-weekend by class"); p.round(4)
'''),
        code(r'''
cg = pd.read_csv(TAB / "configs.csv")
print("All 12 ladder configs, F0 (descriptive; stage 1 used llm_in_sample only)")
cg.pivot_table(index="config", columns="segment", values=["net", "net_e2", "fills_symwk"]).round(4)
'''),
        md("## 5. Verdicts (EXPLORATORY; Holm over H-WKMMR-1..11 per segment)"),
        code(r'''
rows = []
for h in ev["overall"]:
    a, b = ev["seg"]["llm_in_sample"][h], ev["seg"]["clean_holdout"][h]
    rows.append({"id": h, "test": a.get("kind"), "in-sample": f"{a['mean']:+.4f} (t {a['t']:+.2f})" if a.get("mean") is not None else "-",
                 "holdout": f"{b['mean']:+.4f} (t {b['t']:+.2f}, Holm {b['p_holm']:.3g})" if b.get("mean") is not None else "-",
                 "overall": ev["overall"][h]["verdict"] + " (EXPLORATORY)"})
pd.DataFrame(rows)
'''),
        md("## 6. Queue-aware engine (WKMMQ's 16 symbols, historical L2)"),
        code(r'''
qp = TAB / "queue.csv"
if qp.exists():
    q = pd.read_csv(qp); display(q.round(4))
    qc = pd.read_csv(TAB / "queue_by_class.csv")
    display(qc[qc.segment == "clean_holdout"].pivot_table(index="aclass", columns=["cell", "exit"], values="net").round(4))
else:
    print("queue replay not available")
'''),
        md("## 7. Forward scoring status (H-WKMMR-F)"),
        code(r'''
print("frozen forward candidate:", sel.get("forward_candidate"))
print("stage-3 in-sample scores:", {k: round(v, 4) for k, v in sel.get("stage3_scores", {}).items()})
for f in sorted((WR / "fwd").glob("*/score.json")):
    d = json.loads(f.read_text())
    print(f.parent.name, "candidate net per symbol-weekend:", round(d["candidate_net_per_symwk"], 4), "books:", d.get("n_books"),
          "| E2 books missing the flatten price:", d.get("e2_books_missing_flatten_price"))
    display(pd.DataFrame(d["cells"]).T[["net", "fills_symwk", "book_usd_wk", "traded_share"]].round(4))
qr = sorted((WR / "fwd").glob("*/queue/*/summary.json"))
if qr:
    rows = []
    for f in qr:
        s = json.loads(f.read_text())
        for q in s["quoters"]:
            rows.append({"symbol": s["symbol"], "quoter": q["name"], "net": q["net"], "fills": q["fills"], "exit_pos": q["exit_pos_lots"]})
    qq = pd.DataFrame(rows); display(qq.pivot_table(index="symbol", columns="quoter", values="net").round(3))
print("8 weekends are needed before H-WKMMR-F gets a verdict.")
'''),
        md("## 8. Reading\n{interp13}"),
    ]


BUILD = {"13_close_anchored_filtered": nb13}


def build(execute: bool = True) -> None:
    ip = NB / "_interpretation_wkmmr.json"
    interp = json.loads(ip.read_text(encoding="utf-8")) if ip.is_file() else {}
    for name, fn in BUILD.items():
        cells = fn()
        for c in cells:
            if c.cell_type == "markdown" and "{interp13}" in c.source:
                c.source = c.source.replace("{interp13}", interp.get("interp13", "(to be written)"))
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
