"""Figures for the 2026-12-05 desk paper (no balances)."""
import json, polars as pl, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime
D = json.load(open(r"C:/Users/Asus/AppData/Local/Temp/claude/c--Users-Asus-Desktop-AI-Trader/31faef80-e320-4ca6-ab63-04fa013eeb03/scratchpad/trades_art/data.json"))
OUT = "research/papers/2026-12-05_desk/"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
# 1 desk trades R + what-if
desk = [d for d in D["desk"] if d["status"] == "closed"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
lab = [f'{d["symbol"].replace("USDT","")} {d["open_ts"][5:10]}' for d in desk]
ax[0].barh(lab, [d["R"] for d in desk], color=["#23977A" if d["R"] > 0 else "#C2483D" for d in desk])
ax[0].axvline(0, color="k", lw=.6); ax[0].set_xlabel("R realizado"); ax[0].invert_yaxis()
sa = [d for d in desk if d["who"] == "spec A"]
x = range(len(sa)); w = .38
ax[1].bar([i - w/2 for i in x], [d["realised"] for d in sa], w, color="#8A97A6", label="fecho real")
ax[1].bar([i + w/2 for i in x], [d["if_held_now"] for d in sa], w, color="#23977A", label="pela regra (a mercado)")
ax[1].set_xticks(list(x)); ax[1].set_xticklabels([f'{d["symbol"].replace("USDT","")}\n{d["open_ts"][5:10]}' for d in sa]); ax[1].set_ylabel("USD"); ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig_desk.pdf"); plt.close(fig)
# 2 MM curve + inventory
hb = D["hb"]; t = [datetime.fromisoformat(h["ts"].replace("Z", "+00:00")) for h in hb]
fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
seg = []; cur = []
for i, h in enumerate(hb):
    if cur and h["fills"] < hb[i-1]["fills"]:
        seg.append(cur); cur = []
    cur.append(i)
seg.append(cur)
for s in seg:
    ax[0].plot([t[i] for i in s], [hb[i]["pnl"] for i in s], color="#2F6DB5", lw=1.6)
for ts, n in [("10:49", "jump gates off"), ("12:01", "vol GARCH"), ("12:11", "30 ativos"), ("12:31", "UAI fora"), ("13:11", "BTW fora")]:
    tt = datetime.fromisoformat(f"2026-12-05T{ts}:00+00:00"); ax[0].axvline(tt, color="#B7791F", ls=":", lw=.8); ax[0].text(tt, ax[0].get_ylim()[1] if False else 0.25, n, fontsize=6, rotation=90, va="bottom")
ax[0].axhline(0, color="k", lw=.5); ax[0].set_ylabel("P&L do run (USD)")
ax[1].plot(t, [h["gross"] for h in hb], color="#8A97A6", label="bruto"); ax[1].plot(t, [h["net"] for h in hb], color="#C98420", label="net"); ax[1].set_ylabel("inventário $"); ax[1].legend(frameon=False, fontsize=7)
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(OUT + "fig_mm.pdf"); plt.close(fig)
# 3 per-symbol decomposition
st = sorted(D["symtab"], key=lambda s: s["net"])
fig, ax = plt.subplots(figsize=(7.2, 5.6))
y = range(len(st))
ax.barh([i - .25 for i in y], [s["realised"] for s in st], .25, color="#23977A", label="realizado (FIFO)")
ax.barh(list(y), [s["upnl"] for s in st], .25, color="#C2483D", label="em aberto (a mercado)")
ax.barh([i + .25 for i in y], [-s["fees"] for s in st], .25, color="#C98420", label="fees")
ax.scatter([s["net"] for s in st], list(y), color="k", s=10, zorder=3, label="líquido")
ax.set_yticks(list(y)); ax.set_yticklabels([s["symbol"].replace("USDT", "") for s in st], fontsize=6); ax.axvline(0, color="k", lw=.5); ax.set_xlabel("USD"); ax.legend(frameon=False, fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(OUT + "fig_symbols.pdf"); plt.close(fig)
# 4 TR cells same-bar vs forward
c = pl.read_parquet("data/research/tr/out/cell_pnl.parquet").filter(pl.col("seg") == "clean_holdout").sort("cell")
fig, ax = plt.subplots(figsize=(7.2, 2.4)); xs = range(c.height)
ax.bar([i - .2 for i in xs], c["same_bar"], .4, color="#C9D0D8", label="mesma barra (mecânico)"); ax.bar([i + .2 for i in xs], c["forward"], .4, color="#2F6DB5", label="barra seguinte (negociável)")
ax.set_xticks(list(xs)); ax.set_xticklabels(c["cell"].to_list()); ax.axhline(0, color="k", lw=.5); ax.set_ylabel("R por barra 4h"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(OUT + "fig_tr.pdf"); plt.close(fig)
# 5 NNX QS improvement
q = pl.read_parquet("data/research/nnx/out/fc_qs_by_horizon.parquet").filter(pl.col("segment") == "clean_holdout")
fig, ax = plt.subplots(figsize=(7.2, 2.3)); models = [("nnxq", "NNX-Q"), ("b2_lin", "quantis linear"), ("b3_spec", "σ + spec A"), ("b1", "σ robusto × hora")]
for j, (m, n) in enumerate(models):
    vals = [100 * (q.filter((pl.col("h") == h) & (pl.col("model") == m))["qs"][0] / q.filter((pl.col("h") == h) & (pl.col("model") == "b0"))["qs"][0] - 1) for h in (1, 4, 24)]
    ax.bar([i + (j - 1.5) * .2 for i in range(3)], vals, .2, label=n)
ax.set_xticks(range(3)); ax.set_xticklabels(["1h", "4h", "24h"]); ax.axhline(0, color="k", lw=.5); ax.set_ylabel("Δ quantile score vs σ da mesa (%)"); ax.legend(frameon=False, fontsize=7, ncol=4)
fig.tight_layout(); fig.savefig(OUT + "fig_nnx.pdf"); plt.close(fig)
print("ok")
