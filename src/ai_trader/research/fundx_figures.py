"""FUNDX figures -> research/figures/fundx/*.png (static, light surface, one axis per panel)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from ai_trader.research.fundx_data import OUT, ROOT  # noqa: E402

FIG = ROOT / "research" / "figures" / "fundx"
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#f0efec", "#d95926"])
QCOL = {"Goldilocks": CAT[2], "Overheat": CAT[3], "Stagflation": CAT[1], "Slowdown": CAT[0]}
CUT = np.datetime64("2026-06-30")


def _style(ax, title: str) -> None:
    ax.set_facecolor(SURF)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_ic(r: dict) -> None:
    sigs = [s for s in r["signals"] if r["signals"][s]["ar_r21"]["llm_in_sample"]["months"] > 0]
    is_ic = [r["signals"][s]["ar_r21"]["llm_in_sample"]["ic"] for s in sigs]
    ho_ic = [r["signals"][s]["ar_r21"]["clean_holdout"]["ic"] for s in sigs]
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURF)
    x = np.arange(len(sigs))
    ax.bar(x - 0.2, is_ic, 0.38, color=CAT[0], label="llm_in_sample (2011-01 .. 2026-05)")
    ax.bar(x + 0.2, ho_ic, 0.38, color=CAT[1], label="clean_holdout (2026-06 .. 2026-10, 5 months)")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(x, [s.split("_", 1)[1] for s in sigs], rotation=45, ha="right")
    ax.set_ylabel("mean monthly rank IC vs sector-adjusted 21d return", color=INK2, fontsize=8)
    _style(ax, "FUNDX signals: rank IC by segment (U_US, liquid US stocks >= 300 M USD)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fundx_ic.png", dpi=130)
    plt.close(fig)


def fig_spreads() -> None:
    ic = pl.read_parquet(OUT / "ic_monthly.parquet")
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=SURF)
    for k, s in enumerate(["S3_fcfy", "S4_gpa", "S6_gmstab", "S13_sue", "S1_bm"]):
        g = ic.filter(pl.col("signal") == s).sort("D")
        y = np.nancumsum(g["spread"].fill_nan(0).to_numpy())
        d = np.array(g["D"].to_list(), dtype="datetime64[D]")
        ax.plot(d, y, color=CAT[k], lw=1.6, label=s.split("_", 1)[1])
    ax.axvspan(CUT, np.datetime64("2026-12-01"), color=GRID, alpha=0.8, lw=0)
    ax.text(CUT, ax.get_ylim()[1] * 0.92, " holdout", color=INK2, fontsize=8)
    ax.set_ylabel("cumulative D10 - D1 sector-adjusted log return", color=INK2, fontsize=8)
    _style(ax, "Decile spreads (equal weight, monthly, gross): quality and cash-flow yield vs book-to-market")
    ax.legend(frameon=False, fontsize=8, ncol=5)
    fig.tight_layout()
    fig.savefig(FIG / "fundx_spreads.png", dpi=130)
    plt.close(fig)


def fig_macro() -> None:
    sc = pl.read_parquet(OUT / "scenarios.parquet").filter(pl.col("z_growth").is_finite() & pl.col("z_inflation").is_finite())
    d = np.array(sc["D"].to_list(), dtype="datetime64[D]")
    fig, ax = plt.subplots(figsize=(10, 4), facecolor=SURF)
    q = sc["Q"].to_list()
    for i in range(len(d) - 1):
        ax.axvspan(d[i], d[i + 1], color=QCOL.get(q[i], SURF), alpha=0.18, lw=0)
    ax.plot(d, sc["z_growth"].to_numpy(), color=CAT[0], lw=1.2, label="growth / cycle block z (rolling 120 m)")
    ax.plot(d, sc["z_inflation"].to_numpy(), color=CAT[1], lw=1.2, label="inflation block z (rolling 120 m)")
    ax.axhline(0, color=INK2, lw=0.8)
    for s, c in QCOL.items():
        ax.plot([], [], color=c, lw=6, alpha=0.4, label=s)
    _style(ax, "PIT US macro state and quadrant scenarios (shading), 1971-2026")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fundx_macro_state.png", dpi=130)
    plt.close(fig)


def fig_heat(m: dict) -> None:
    t = m["conditional"]["Q"]
    cols = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "UMD"] + [f"a_{i}" for i in ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]]
    states = list(t)
    M = np.array([[t[s][c]["mean"] * 100 for c in cols] for s in states])
    T = np.array([[t[s][c]["t"] for c in cols] for s in states])
    fig, ax = plt.subplots(figsize=(11, 3.2), facecolor=SURF)
    v = np.nanmax(np.abs(M))
    im = ax.imshow(M, cmap=DIV, vmin=-v, vmax=v, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:+.2f}\n({T[i, j]:+.1f})", ha="center", va="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(cols)), [c.replace("a_", "") + ("-Mkt" if c.startswith("a_") else "") for c in cols], rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(states)), [f"{s} ({t[s]['months']} m)" for s in states], fontsize=8)
    ax.set_title("Next-month Ken French factor / industry-minus-market returns by quadrant (%/month, NW t), in-sample", loc="left", fontsize=9, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    fig.tight_layout()
    fig.savefig(FIG / "fundx_scenario_heatmap.png", dpi=130)
    plt.close(fig)


def fig_port() -> None:
    p = OUT / "portfolio_wf.parquet"
    if not p.exists():
        return
    wf = pl.read_parquet(p).sort("D")
    d = np.array(wf["D"].to_list(), dtype="datetime64[D]")
    fig, ax = plt.subplots(figsize=(9, 4), facecolor=SURF)
    for k, (col, lab) in enumerate([("ls_net", "L/S mean-variance (net)"), ("lo_net", "long-only MV (net, minus rf)"), ("iv_net", "inverse-vol (net, minus rf)"), ("ew_net", "equal weight (net, minus rf)")]):
        ax.plot(d, np.cumsum(np.log1p(wf[col].fill_null(0).to_numpy())), color=CAT[k], lw=1.4, label=lab)
    ax.axvspan(CUT, d[-1], color=GRID, alpha=0.8, lw=0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("cumulative log return", color=INK2, fontsize=8)
    _style(ax, "Scenario-conditional books on Bybit-tradable underlyings, walk-forward (U_BY selection bias: relative reading only)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fundx_portfolio_wf.png", dpi=130)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    r = json.loads((OUT / "signals.json").read_text(encoding="utf-8"))
    m = json.loads((OUT / "macro.json").read_text(encoding="utf-8"))
    fig_ic(r)
    fig_spreads()
    fig_macro()
    fig_heat(m)
    fig_port()
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
