"""D-SECT-AI (DCHK18 exact check 7; descriptive, post hoc): where do the 'ai' coins belong?

Panel and residuals exactly as REDATA's REP-SECT-BN (redata.sect.load_panel: Binance bn1h, the live effective sector map
config/sectors.yaml with overrides, 'other' / 'gold' / 'btc' and pegged symbols excluded; deskaud2.sect's per-origin design):
at each Monday origin o of the era (REDATA's SECT_ERAS E3 2024-07-01 .. 2026-07-01, HO 2026-07-01 .. 12-28; o + 720 h inside),
beta = OLS slope on BTC over the 719 returns before o, the live btc_corr class (corr > 0.7 or < 300 pairs = btc_beta, not
eligible), residual e = r - beta r_btc over [o, o + 720 h), eligible = labelled, non-btc_beta, >= 300 finite outcome returns.
For each eligible 'ai' coin and each sector with at least one other eligible member at o: the Pearson correlation (>= 300
complete hours) of the coin's residual with the sector's equal-weight residual basket (the hour's mean over the members present,
the coin itself excluded), and the mean of its pair correlations with the members (REDATA's pair statistic, arm). Pooled per
(coin, sector) as the mean over origins; nearest sector = the largest mean basket correlation, margin = largest - second.
Context: every sector's own-basket correlation for its non-'ai' members (what membership looks like elsewhere). The basket
correlation rises with the basket's size at equal pair correlation (averaging removes idiosyncratic noise), so large sectors
(l1, meme) are favoured; the pair-mean ranking (size-neutral) is reported beside it.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import common as C

ERAS = ("E3", "HO")


def _corr(x: np.ndarray, y: np.ndarray, min_n: int) -> float | None:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < min_n:
        return None
    a, b = x[m] - x[m].mean(), y[m] - y[m].mean()
    v = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / v) if v > 0 else None


def origin_residuals(P: dict, o: int):
    from ai_trader.research.deskaud2 import common as DC
    from ai_trader.research.deskaud2 import sect as S

    ts, R = P["ts"], P["R"]
    i = int(np.searchsorted(ts, o))
    if i >= len(ts) or ts[i] != o or i - DC.CORR_W < 0:
        return None
    W = R[i - DC.CORR_W + 1:i]
    O = R[i:min(i + DC.CORR_W, len(ts))]
    r, b, n, _ = S._corr_beta(W[:, 1:], W[:, 0], DC.CORR_MIN_OBS)
    hist = P["first"][1:] <= i - DC.CORR_W
    known = np.isfinite(r)
    beta_cl = ~known | (r > DC.CORR_THR)
    nout = np.isfinite(O[:, 1:]).sum(0)
    elig = hist & ~beta_cl & (nout >= S.MIN_PAIR)
    js = np.flatnonzero(elig) + 1
    if len(js) < 2:
        return None
    E = O[:, js] - b[js - 1][None, :] * O[:, [0]]
    return js, E


def run() -> dict:
    from ai_trader.research.deskaud2 import sect as S
    from ai_trader.research.redata import sect as RS

    P = RS.load_panel()
    syms, secs = P["symbols"], P["sectors"]
    ai = [s for s, x in zip(syms, secs, strict=True) if x == "ai"]
    out: dict = {"id": "D-SECT-AI", "ai_coins_in_panel": ai, "sectors": sorted(set(secs[1:].tolist())), "eras": {}}
    for era in ERAS:
        acc_b: dict = defaultdict(list)
        acc_p: dict = defaultdict(list)
        own: dict = defaultdict(list)
        n_orig = 0
        elig_ai = defaultdict(int)
        for o in RS.era_origins(era):
            res = origin_residuals(P, int(o))
            if res is None:
                continue
            js, E = res
            n_orig += 1
            labs = secs[js]
            rc, _ = S.pair_corr(E, S.MIN_PAIR)
            by_sec = defaultdict(list)
            for k, lab in enumerate(labs):
                by_sec[lab].append(k)
            for k, j in enumerate(js):
                lab = labs[k]
                for s, mem in by_sec.items():
                    oth = [m for m in mem if m != k]
                    if not oth:
                        continue
                    if lab != "ai" and s != lab:
                        continue
                    with np.errstate(invalid="ignore"):
                        bask = np.nanmean(E[:, oth], axis=1) if len(oth) > 1 else E[:, oth[0]]
                    c = _corr(E[:, k], bask, S.MIN_PAIR)
                    if c is None:
                        continue
                    if lab == "ai":
                        acc_b[(syms[j], s)].append(c)
                        pv = rc[k, oth]
                        pv = pv[np.isfinite(pv)]
                        if len(pv):
                            acc_p[(syms[j], s)].append(float(pv.mean()))
                    if s == lab and lab != "ai":
                        own[s].append(c)
                if lab == "ai":
                    elig_ai[syms[j]] += 1
        coins = {}
        for coin in sorted({c for c, _ in acc_b}):
            row = {s: float(np.mean(v)) for (cc, s), v in acc_b.items() if cc == coin}
            rowp = {s: float(np.mean(v)) for (cc, s), v in acc_p.items() if cc == coin}
            nob = {s: len(v) for (cc, s), v in acc_b.items() if cc == coin}
            rk = sorted(row.items(), key=lambda t: -t[1])
            rp = sorted(rowp.items(), key=lambda t: -t[1])
            coins[coin] = {"origins_eligible": elig_ai[coin], "basket_corr": row, "pair_mean_corr": rowp, "origins_per_sector": nob,
                           "nearest": rk[0][0], "nearest_corr": rk[0][1], "second": rk[1][0] if len(rk) > 1 else None,
                           "margin": rk[0][1] - rk[1][1] if len(rk) > 1 else None, "ai_basket_corr": row.get("ai"),
                           "rank_of_ai": [s for s, _ in rk].index("ai") + 1 if "ai" in row else None,
                           "pair_nearest": rp[0][0] if rp else None, "pair_nearest_corr": rp[0][1] if rp else None,
                           "pair_margin": rp[0][1] - rp[1][1] if len(rp) > 1 else None, "pair_ai_corr": rowp.get("ai"),
                           "pair_rank_of_ai": [s for s, _ in rp].index("ai") + 1 if "ai" in rowp else None}
        tally = defaultdict(int)
        tally_p = defaultdict(int)
        for v in coins.values():
            tally[v["nearest"]] += 1
            tally_p[v["pair_nearest"]] += 1
        out["eras"][era] = {"origins": n_orig, "coins": coins, "nearest_tally": dict(tally), "pair_nearest_tally": dict(tally_p),
                            "own_basket_corr_other_sectors": {s: {"mean": float(np.mean(v)), "n": len(v)} for s, v in own.items()},
                            "ai_own_basket_mean": float(np.mean([v["ai_basket_corr"] for v in coins.values() if v["ai_basket_corr"] is not None]))
                            if coins else None}
        C.log("sect", era, n_orig, dict(tally))
    out["result"] = "descriptive, post hoc"
    C.save("d_sect_ai.json", out)
    return out


if __name__ == "__main__":
    run()
