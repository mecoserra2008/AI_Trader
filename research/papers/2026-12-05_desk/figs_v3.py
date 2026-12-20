"""Figures and tables for paper v3 (2026-12-20), generated from research/atlas/atlas.json and the results file.

    uv run python research/papers/2026-12-05_desk/figs_v3.py

Writes fig_verdicts.pdf (verdicts per block registered/tested since v2), fig_atlas_time.pdf (cumulative hypotheses
with a first recorded verdict, by day) and tab_blocks.tex / tab_since_v2.tex (synthesis tables). No balances.
"""
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
A = json.loads((ROOT / "research/atlas/atlas.json").read_text(encoding="utf-8"))
V2 = "2026-12-05T20:47"  # commit fa8e72f (paper v2)
KEYS = ["supports", "contradicts", "mixed", "inconclusive", "untested"]
LAB = {"supports": "confirma", "contradicts": "contradita", "mixed": "misto (IS $\\neq$ HO)",
       "inconclusive": "inconclusiva", "untested": "sem resultado"}
COL = {"supports": "#2a78d6", "contradicts": "#eb6834", "mixed": "#4a3aa7", "inconclusive": "#c3c2b7",
       "untested": "#f0efec"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c3c2b7", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.labelcolor": "#52514e", "figure.dpi": 150})

hyp_by_block = {}
for h in A["hypotheses"]:
    hyp_by_block.setdefault(h["block"], []).append(h)


def latest_ts(h):
    ts = [h[s]["ts"] for s in ("is", "ho", "pooled") if h.get(s)]
    return max(ts) if ts else None


def since_v2(b):
    reg = (b.get("registered") or "")[:10]
    hs = hyp_by_block[b["block"]]
    tested = [latest_ts(h) for h in hs if latest_ts(h)]
    late = [t for t in tested if t > V2]
    return reg >= "2026-12-06" or (tested and len(late) / len(tested) >= 0.5)


blocks = [b for b in A["blocks"] if since_v2(b)]
blocks.sort(key=lambda b: ((b.get("registered") or "9")[:16], b["block"]))

# ---- fig 1: stacked verdict counts per block since v2
fig, ax = plt.subplots(figsize=(7.2, 0.16 * len(blocks) + 0.9))
y = list(range(len(blocks)))[::-1]
left = [0] * len(blocks)
for k in KEYS:
    vals = [b["verdicts"][k] for b in blocks]
    ax.barh(y, vals, left=left, color=COL[k], edgecolor="#fcfcfb", linewidth=0.8, height=0.78, label=LAB[k],
            hatch="////" if k == "untested" else None)
    left = [a + v for a, v in zip(left, vals)]
for yi, b, tot in zip(y, blocks, left):
    ax.text(tot + 0.4, yi, str(b["n_hyp"]), va="center", fontsize=6, color="#52514e")
ax.set_yticks(y)
ax.set_yticklabels([b["block"] for b in blocks], fontsize=6)
ax.set_xlabel("hipóteses registadas (veredito global: último registo por segmento)")
ax.grid(axis="x", color="#e1e0d9", lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.set_ylim(-0.7, len(blocks) - 0.3)
fig.tight_layout()
fig.savefig(OUT / "fig_verdicts.pdf")
plt.close(fig)

# ---- fig 2: cumulative hypotheses with a first recorded verdict, by day, split by the overall verdict
first = {}
for ln in (ROOT / "research/hypotheses_results.jsonl").read_text(encoding="utf-8").splitlines():
    if ln.strip():
        r = json.loads(ln)
        d = r["ts"][:10]
        if r["id"] not in first or d < first[r["id"]]:
            first[r["id"]] = d
overall = {h["id"]: h["overall"] for h in A["hypotheses"]}
days = sorted(set(first.values()))
fig, ax = plt.subplots(figsize=(7.2, 2.4))
base = [0] * len(days)
from datetime import date  # noqa: E402

xd = [date.fromisoformat(d) for d in days]
for k in KEYS[:-1]:
    c = Counter(first[i] for i in first if overall.get(i) == k)
    cum, acc = [], 0
    for d in days:
        acc += c.get(d, 0)
        cum.append(acc)
    top = [a + b for a, b in zip(base, cum)]
    ax.fill_between(xd, base, top, step="post", color=COL[k], lw=0, label=LAB[k])
    base = top
ax.axvline(date(2026, 12, 5), color="#52514e", ls=":", lw=0.8)
ax.text(date(2026, 12, 5), base[-1] * 0.95, " v2", fontsize=7, color="#52514e", va="top")
ax.set_ylabel("hipóteses testadas (acumulado)")
ax.grid(axis="y", color="#e1e0d9", lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, ncol=4, loc="upper left")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(OUT / "fig_atlas_time.pdf")
plt.close(fig)


# ---- tables
def esc(s):
    return s.replace("_", "\\_").replace("&", "\\&").replace("%", "\\%")


allb = sorted(A["blocks"], key=lambda b: b["block"])
cells = [f"{esc(b['block'])} & {b['n_hyp']} & {b['verdicts']['supports']} & {b['verdicts']['contradicts']} & "
         f"{b['verdicts']['inconclusive']} & {b['verdicts']['mixed']} & {b['verdicts']['untested']}" for b in allb]
ncol = 3
nrows = -(-len(cells) // ncol)  # column-major: each column group reads alphabetically
rows = [[cells[i + k * nrows] for k in range(ncol) if i + k * nrows < len(cells)] for i in range(nrows)]
head = " & ".join(["Bloco & n & C & X & I & M & S"] * ncol)
spec = "@{}" + "|".join(["lrrrrrr"] * ncol) + "@{}"
lines = ["% generated by figs_v3.py from research/atlas/atlas.json; do not edit",
         "{\\scriptsize\\setlength{\\tabcolsep}{2.6pt}",
         f"\\begin{{longtable}}{{{spec}}}",
         "\\caption{Síntese de todos os blocos do registo (atlas.json). n = hipóteses; C = confirma; X = contradita; "
         "I = inconclusiva; M = misto (vereditos diferentes entre segmentos); S = sem resultado registado.}"
         "\\label{tab:blocks}\\\\",
         "\\toprule", head + " \\\\", "\\midrule", "\\endfirsthead",
         "\\toprule", head + " \\\\", "\\midrule", "\\endhead"]
for r in rows:
    r = r + [" & & & & & & "] * (ncol - len(r))
    lines.append(" & ".join(r) + " \\\\")
tot = A["counts"]["overall"]
lines += ["\\midrule",
          f"\\multicolumn{{{7 * ncol}}}{{l}}{{Total: {A['counts']['hypotheses']} hipóteses em {A['counts']['blocks']} "
          f"blocos; C {tot['supports']}, X {tot['contradicts']}, I {tot['inconclusive']}, M {tot['mixed']}, "
          f"S {tot['untested']}.}} \\\\",
          "\\bottomrule", "\\end{longtable}}"]
(OUT / "tab_blocks.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# since-v2 totals for the text
sv = Counter()
for b in blocks:
    for k in KEYS:
        sv[k] += b["verdicts"][k]
summary = {"n_blocks_since_v2": len(blocks), "n_hyp_since_v2": sum(b["n_hyp"] for b in blocks), **dict(sv),
           "blocks": [b["block"] for b in blocks]}
(OUT / "atlas_since_v2.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in summary.items() if k != "blocks"}), summary["blocks"])
