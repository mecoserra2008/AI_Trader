"""BETATR run (frozen at the premise commit; refuses to start unless premise.json passed, RB-1): MEC-BASKTR-SPAN-BN,
OVL-BASKTR-NI-BN and DIR-ALTLONG-TAIL-BN on the premise's daily series with the registered lines, plus the arms.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.betatr.run

MEC    per cell corr(alt book, core) and R2 of the OLS of the alt book on the core; verdict by common.span_verdicts with the
       registered (premise-fixed) lines. p values: the share of shifted-core placebos (>= 90 days, 2,000 fresh worlds, seed + 1) at or
       above the real correlation; the real core's percentile among the 1,140 random three-coin cores.
NI     dsr = SR(core) - SR(alt book) (annualised, daily); verdict by common.ni_verdicts with the registered widest quantiles (basic
       bounds). p = the largest over the three families (fresh worlds) of P(v >= dsr + 0.20) (support side) / P(v <= dsr + 0.20).
TAIL   dsr = SR(core + hedged long sleeve) - SR(core); verdict by common.tail_verdicts with the registered lines. p as NI (no margin).
Arms   (descriptive, never verdicts) BTC-only / ETH-only / basket-only / intrabar-basket cores; the basket without rebalancing cost;
       the 10-slot, ex-ETH and EDGE20 20-coin (non-BTC admissions) alt books; the alt book's long and short halves vs the core and
       vs the core's own halves; side-conditioned correlation (days the core is net long / net short / flat); BTC-hedged and
       basket-return-hedged partial correlations; Spearman; the correlation without the 1 % largest |alt| days; the open-side
       balance correlation; the spanning alpha (OLS intercept, annualised R per year) with its bare HAC t read against the premise's
       calibrated t lines; NI and TAIL per era; the matched-vol return of the core; the unhedged long sleeve.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from . import common as C
from . import premise as P


def _p_ge(v, x):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float((1 + np.sum(v >= x)) / (len(v) + 1))


def _p_le(v, x):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return float((1 + np.sum(v <= x)) / (len(v) + 1))


def open_side(entry_ms, exit_ms, side, mask=None) -> np.ndarray:
    """Net open side at each 00:00 UTC of the P&L grid (sum of sides of positions open across the instant)."""
    t = C.BOOK_START + np.arange(C.ND, dtype=np.int64) * C.DAY + C.DAY
    out = np.zeros(C.ND)
    idx = np.flatnonzero(mask) if mask is not None else range(len(entry_ms))
    for i in idx:
        out += side[i] * ((t > entry_ms[i]) & (t < exit_ms[i]))
    return out


def span_cell(x, y) -> dict:
    r = float(C.corr_rows(x, y)[0])
    return {"corr": r, "r2": r * r, "n": int(len(x))}


def run() -> dict:
    pr = C.gate()
    reg = pr["registered"]
    z = P.load_series()
    B = P.books(z)
    rng = np.random.default_rng(C.SEED + 1)
    coins = sorted(B["coin"])
    triples = list(combinations(coins, 3))
    alt, core = B["alt"], B["core"]
    D, H, sym = z["D"], z["H"], z["symbol"]
    out = {"cells": {}, "arms": {}}

    # ---------------- MEC
    cells = {}
    for c in C.CELLS:
        m = C.cell_days(c)
        x, y = core[m], alt[m]
        cl = span_cell(x, y)
        sh = C.shifts(len(x), 2000, rng)
        ws = C.corr_rows(np.vstack([np.roll(x, k) for k in sh]), y)
        rc = C.corr_rows(np.vstack([sum(B["coin"][s][m] for s in tr) for tr in triples]), y)
        cl.update({"p_shift": _p_ge(ws, cl["corr"]), "random_core_pct": float(np.mean(rc < cl["corr"])), "random_core_median": float(np.median(rc)),
                   "random_core_q05_q95": [float(np.percentile(rc, 5)), float(np.percentile(rc, 95))],
                   "best_random_core": "+".join(triples[int(np.argmax(rc))]), "line": reg["mec"].get(c)})
        cells[c] = cl
    v_mec = C.span_verdicts(cells, reg["mec"])
    out["cells"]["MEC-BASKTR-SPAN-BN"] = cells
    out["verdicts"] = {"MEC-BASKTR-SPAN-BN": v_mec}

    # ---------------- NI
    cni = {}
    for c in C.CELLS:
        m = C.cell_days(c)
        x, y = core[m], alt[m]
        sx, sy = float(C.sharpe_rows(x)[0]), float(C.sharpe_rows(y)[0])
        dsr = sx - sy
        ip = C.stat_boot_idx(len(x), C.N_WORLD, rng)
        d_st = C.sharpe_rows(x[ip]) - C.sharpe_rows(y[ip]) - dsr
        wb = C.whole_block_idx(len(x), C.N_WORLD, rng)
        d_wb = np.asarray([C.sharpe_rows(x[i])[0] - C.sharpe_rows(y[i])[0] for i in wb]) - dsr
        rcs = C.sharpe_rows(np.vstack([sum(B["coin"][s][m] for s in tr) for tr in triples])) - sy
        d_rc = rcs - np.median(rcs)
        fams = (d_st, d_wb, d_rc)
        q = reg["ni"][c]
        cni[c] = {"dsr": dsr, "sr_core": sx, "sr_alt": sy, "q05": q["q05"], "q95": q["q95"], "LB": dsr - q["q95"], "UB": dsr - q["q05"],
                  "p_sup": max(_p_ge(v, dsr + 0.2) for v in fams), "p_con": max(_p_le(v, dsr + 0.2) for v in fams),
                  "ann_mean_R": {"core": float(x.mean() * C.ANN), "alt": float(y.mean() * C.ANN)},
                  "ann_vol_R": {"core": float(x.std(ddof=1) * np.sqrt(C.ANN)), "alt": float(y.std(ddof=1) * np.sqrt(C.ANN))},
                  "random_core_sr_median_minus_alt": float(np.median(rcs))}
    out["cells"]["OVL-BASKTR-NI-BN"] = cni
    out["verdicts"]["OVL-BASKTR-NI-BN"] = C.ni_verdicts(cni)
    # matched vol: core scaled to the alt book's E1 realised vol (one scalar from E1)
    m1 = C.cell_days("E1")
    k = float(alt[m1].std(ddof=1) / core[m1].std(ddof=1))
    out["arms"]["ni_matched_vol_scalar_E1"] = k
    out["arms"]["ni_matched_vol_ann_R"] = {c: {"core_scaled": float(k * core[C.cell_days(c)].mean() * C.ANN), "alt": float(alt[C.cell_days(c)].mean() * C.ANN)} for c in C.CELLS}

    # ---------------- TAIL
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.redata import sect as RS
    from ai_trader.research.sideh import premise as SP
    from ai_trader.research.specliq import common as SQ

    sleeve = B["sleeve"]
    syms = [str(s) for s in C.load_npz("closes.npz")["syms"]]
    K = EB.Classes(syms, RS.effective_labels())
    bs = {"cd": {"sym": list(sym), "entry_ms": z["entry_ms"], "exit_ms": z["exit_ms"], "R": np.zeros(len(sym))}, "oidx": K.origin_index(z["entry_ms"]), "table": K.table("sector")}
    nb = sym != C.BTC
    blk = np.where(nb, C.E20.block_ids(z["entry_ms"], C.BOOK_START), -1)
    placebo = []
    for _ in range(C.N_PERM):
        L = z["side"].copy()
        L[nb] = SQ.perm_within(z["side"][nb], blk[nb], rng)
        placebo.append((D + H)[SP.sub_book(bs, nb & (L == 1))].sum(0))
    placebo = np.vstack(placebo)
    ctl = {}
    for c in C.CELLS:
        m = C.cell_days(c)
        x, s = core[m], sleeve[m]
        dsr = float(C.sharpe_rows(x + s)[0] - C.sharpe_rows(x)[0])
        wb = C.whole_block_idx(len(x), C.N_WORLD, rng)
        d_wb = np.asarray([C.sharpe_rows(x[i] + s[i])[0] - C.sharpe_rows(x[i])[0] for i in wb]) - dsr
        nbk = int(np.ceil(len(x) / C.BLOCK_D))
        flip = np.repeat(rng.choice([-1.0, 1.0], size=(C.N_WORLD, nbk)), C.BLOCK_D, axis=1)[:, : len(x)]
        d_fl = C.sharpe_rows(x[None, :] + flip * s[None, :]) - C.sharpe_rows(x)[0]
        d_fl = d_fl - d_fl.mean()
        d_pl = C.sharpe_rows(x[None, :] + placebo[:, m]) - C.sharpe_rows(x)[0]
        d_pl = d_pl - d_pl.mean()
        fams = (d_wb, -d_wb, d_fl, d_pl)
        ln = reg["tail"][c]
        ctl[c] = {"dsr": dsr, "lo": ln["lo"], "hi": ln["hi"], "sr_core": float(C.sharpe_rows(x)[0]), "sr_core_plus": float(C.sharpe_rows(x + s)[0]),
                  "sr_sleeve": float(C.sharpe_rows(s)[0]), "sleeve_ann_R": float(s.mean() * C.ANN),
                  "p_sup": max(_p_ge(v, dsr) for v in fams), "p_con": max(_p_le(v, dsr) for v in fams)}
    out["cells"]["DIR-ALTLONG-TAIL-BN"] = ctl
    out["verdicts"]["DIR-ALTLONG-TAIL-BN"] = C.tail_verdicts(ctl)

    # ---------------- arms (descriptive)
    A = {}

    def corr_cells(a, b):
        return {c: float(C.corr_rows(a[C.cell_days(c)], b[C.cell_days(c)])[0]) for c in C.CELLS}

    A["core_btc_only"] = corr_cells(B["btc"], alt)
    A["core_eth_only"] = corr_cells(B["eth"], alt)
    A["core_basket_only"] = corr_cells(B["basket"], alt)
    core_ib = B["btc"] + B["eth"] + z["core_basket_ib"]
    A["core_intrabar_basket"] = corr_cells(core_ib, alt)
    A["core_btc_eth"] = corr_cells(B["btc"] + B["eth"], alt)
    A["alt10_vs_core"] = corr_cells(D[z["mask_alt10"]].sum(0), core)
    A["alt_exETH_vs_core"] = corr_cells(D[z["mask_altx3"]].sum(0), core)
    A["edge20_nonbtc_vs_core"] = corr_cells(D[z["mask_all3"] & nb].sum(0), core)
    al = D[z["mask_alt3"] & (z["side"] == 1)].sum(0)
    ash = D[z["mask_alt3"] & (z["side"] == -1)].sum(0)
    isb = np.isin(sym, [C.BTC, C.ETH])
    core_l = D[isb & (z["side"] == 1)].sum(0)
    core_s = D[isb & (z["side"] == -1)].sum(0)
    # basket core halves (daily series by side is not stored per trade: basket contributes to the halves via its open side)
    A["alt_longs_vs_core"] = corr_cells(al, core)
    A["alt_shorts_vs_core"] = corr_cells(ash, core)
    A["alt_longs_vs_btceth_longs"] = corr_cells(al, core_l)
    A["alt_shorts_vs_btceth_shorts"] = corr_cells(ash, core_s)
    # side-conditioned: net open side of the core at each day start
    bside = open_side(z["core_basket_entry"], z["core_basket_exit"], z["core_basket_side"])
    cside = open_side(z["entry_ms"], z["exit_ms"], z["side"], isb) + bside
    aside = open_side(z["entry_ms"], z["exit_ms"], z["side"], z["mask_alt3"])
    sc = {}
    for c in C.CELLS:
        m = C.cell_days(c)
        sc[c] = {}
        for name, mm in (("core_net_long", cside > 0), ("core_net_short", cside < 0), ("core_flat", cside == 0)):
            q = m & mm
            sc[c][name] = {"days": int(q.sum()), "corr": float(C.corr_rows(core[q], alt[q])[0]) if q.sum() > 20 else None}
    A["side_conditioned"] = sc
    A["open_side_balance_corr"] = corr_cells(cside, aside)

    def partial(a, b, h):
        out_ = {}
        for c in C.CELLS:
            m = C.cell_days(c)
            X = np.c_[np.ones(m.sum()), np.nan_to_num(h[m])]          # first-day return NaN (no prior bar) -> 0
            ra = a[m] - X @ np.linalg.lstsq(X, a[m], rcond=None)[0]
            rb = b[m] - X @ np.linalg.lstsq(X, b[m], rcond=None)[0]
            out_[c] = float(C.corr_rows(ra, rb)[0])
        return out_

    A["btc_hedged_partial_corr"] = partial(core, alt, z["btc_ret"])
    A["basket_ret_hedged_partial_corr"] = partial(core, alt, z["bsk_ret"])
    from scipy.stats import spearmanr

    A["spearman"] = {c: float(spearmanr(core[C.cell_days(c)], alt[C.cell_days(c)])[0]) for c in C.CELLS}
    trim = {}
    for c in C.CELLS:
        m = C.cell_days(c)
        x, y = core[m], alt[m]
        keep = np.abs(y) < np.quantile(np.abs(y), 0.99)
        trim[c] = float(C.corr_rows(x[keep], y[keep])[0])
    A["corr_without_top1pct_alt_days"] = trim
    alpha = {}
    for c in C.CELLS:
        m = C.cell_days(c)
        a, b, t = C.hac_t_alpha(alt[m], core[m])
        tl = pr.get("alpha_t_lines", {}).get(c)
        alpha[c] = {"alpha_R_per_year": a * C.ANN, "beta": b, "hac_t": t, "calibrated_t_lines": tl}
    A["spanning_alpha"] = alpha
    A["ni_per_era_dsr"] = {c: cni[c]["dsr"] for c in C.CELLS}
    A["ni_btc_eth_core_dsr"] = {c: float(C.sharpe_rows((B["btc"] + B["eth"])[C.cell_days(c)])[0] - C.sharpe_rows(alt[C.cell_days(c)])[0]) for c in C.CELLS}
    core_nr = B["btc"] + B["eth"] + z["core_basket_norebal"]
    A["basket_rebal_cost_R_per_year"] = {c: float((core_nr - core)[C.cell_days(c)].mean() * C.ANN) for c in C.CELLS}
    uns = D[z["mask_long3"]].sum(0)
    A["tail_unhedged_long_sleeve_dsr"] = {c: float(C.sharpe_rows((core + uns)[C.cell_days(c)])[0] - C.sharpe_rows(core[C.cell_days(c)])[0]) for c in C.CELLS}
    A["tail_sleeve_corr_with_core"] = corr_cells(sleeve, core)
    out["arms"].update(A)

    # ---------------- multiplicity
    p_two = {"MEC-BASKTR-SPAN-BN": min(1.0, 2 * cells["IS"]["p_shift"]),
             "OVL-BASKTR-NI-BN": min(1.0, 2 * min(cni["IS"]["p_sup"], cni["IS"]["p_con"])),
             "DIR-ALTLONG-TAIL-BN": min(1.0, 2 * min(ctl["IS"]["p_sup"], ctl["IS"]["p_con"]))}
    out["p_two_sided_IS"] = p_two
    out["holm"] = C.holm(p_two)
    C.save("res.json", out)
    C.log("[run] verdicts", out["verdicts"])
    C.log("[run] MEC", {c: (round(cells[c]["corr"], 3), round(cells[c]["r2"], 3), cells[c]["random_core_pct"]) for c in C.CELLS})
    C.log("[run] NI", {c: (round(cni[c]["dsr"], 3), round(cni[c]["LB"], 3), round(cni[c]["UB"], 3)) for c in C.CELLS})
    C.log("[run] TAIL", {c: (round(ctl[c]["dsr"], 3), round(ctl[c]["lo"], 3), round(ctl[c]["hi"], 3)) for c in C.CELLS})
    return out


if __name__ == "__main__":
    run()
