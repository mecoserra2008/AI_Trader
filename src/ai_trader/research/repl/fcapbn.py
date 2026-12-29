"""H-REP-FCAP-BN: H-FCAP-2 on Binance funding. F1-lite vs Markov persistence for the 72 h pin-aware own-decile funding regime
on Binance USDT-M perps outside FUNDR's L20 (TradFi excluded).

Frozen FCAP-2 code, as run: fcap.fcap2.perp_features (8h origins; f24 = 24 h mean rate per 8 h; trailing 90-day pct; pin rule
r8 == 0.0001 over the last 24 h, which is Binance's clamp pin too: modal print 0.0001 x interval / 8 at every interval, premise;
OI known at the hourly snapshot + 4 h; 4h returns from 1h bars), fcap2.design and fcap2.walk (logistic C = 1 on standardised
features, Markov on the current in-side state, Brier summed over the bottom and top sides, HLN-DM lag 9 on origin means).
Inputs swapped to data/research/relx/binance_funding and data/research/casclong/bn1h. Refits quarterly from 2022-01-01 to
2026-10-01 (expanding). llm_in_sample: origins 2022-01-01 .. 2026-06-28 00:00 (targets end <= 2026-07-01); clean_holdout:
origins 2026-07-01 .. 2026-11-27 16:00 (targets end <= T_END 2026-11-30 16:00).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name repl_fcap -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl.fcapbn
"""

from __future__ import annotations

import gc

import numpy as np
import polars as pl

from ai_trader.research.repl import common as C

REFITS = [C.ms(y, m, 1) for y in range(2022, 2027) for m in (1, 4, 7, 10) if C.ms(y, m, 1) <= C.ms(2026, 10, 1)]
IS = (C.ms(2022, 1, 1), C.ms(2026, 6, 28))
HO = (C.CUT, C.ms(2026, 11, 27, 16))
NEW_END = C.ms(2024, 12, 1)            # fully new coin-time sensitivity: origins before FCAP's Bybit window


def universe() -> list[str]:
    from ai_trader.research.fundr.data import L20
    from ai_trader.research.life.data import tradfi_symbols

    tf = tradfi_symbols()
    return [s for s in C.bn_symbols() if s not in L20 and s not in tf and (C.BN1H / f"{s}.parquet").exists()]


def _patch():
    from ai_trader.research.fcap import common as FCC
    from ai_trader.research.fcap import data as FD

    keep = (FD.ALTF, FD.BY1H, FCC.F2_REFITS, FCC.F2_IS, FCC.F2_HO)
    FD.ALTF, FD.BY1H = C.BNF, C.BN1H
    FCC.F2_REFITS, FCC.F2_IS, FCC.F2_HO = REFITS, IS, HO
    return keep


def _unpatch(keep) -> None:
    from ai_trader.research.fcap import common as FCC
    from ai_trader.research.fcap import data as FD

    FD.ALTF, FD.BY1H, FCC.F2_REFITS, FCC.F2_IS, FCC.F2_HO = keep


def build(syms: list[str]) -> pl.DataFrame:
    from ai_trader.research.fcap import fcap2 as F2

    keep = _patch()
    try:
        rows = []
        for s in syms:
            r = F2.perp_features(s)
            if r.height:
                rows.append(r)
            gc.collect()
    finally:
        _unpatch(keep)
    return pl.concat(rows).sort("t", "sym")


def walk(P: pl.DataFrame, pin_rule: bool = True) -> dict:
    from ai_trader.research.fcap import fcap2 as F2

    keep = _patch()
    try:
        return F2.walk(P, pin_rule)
    finally:
        _unpatch(keep)


def origin_d(P: pl.DataFrame) -> pl.DataFrame:
    """Per-origin mean Brier gain (Markov - model, both sides summed) for sub-window reads; recomputed with walk's own scores."""
    from ai_trader.research.fcap import fcap2 as F2
    from sklearn.linear_model import LogisticRegression
    import warnings

    t = P["t"].to_numpy()
    seg = np.where((t >= IS[0]) & (t <= IS[1]), "IS", np.where((t >= HO[0]) & (t <= HO[1]), "HO", ""))
    R = REFITS + [HO[1] + 1]
    bm, bk = np.zeros(len(t)), np.zeros(len(t))
    ok_all = np.zeros(len(t), bool)
    for side in ("bottom", "top"):
        X, y = F2.design(P, side, True)
        cur = X[:, 1] > 0.5
        pm, pk = np.full(len(t), np.nan), np.full(len(t), np.nan)
        for r0, r1 in zip(R[:-1], R[1:]):
            tr = t + F2.HZ * 4 * C.H1 <= r0
            te = (t >= r0) & (t < r1) & (seg != "")
            if te.sum() == 0:
                continue
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lr = LogisticRegression(C=1.0, max_iter=3000).fit((X[tr] - mu) / sd, y[tr])
            pm[te] = lr.predict_proba((X[te] - mu) / sd)[:, 1]
            p1 = y[tr & cur].mean() if (tr & cur).any() else y[tr].mean()
            pk[te] = np.where(cur[te], p1, y[tr & ~cur].mean())
        ok = np.isfinite(pm)
        bm[ok] += (pm[ok] - y[ok]) ** 2
        bk[ok] += (pk[ok] - y[ok]) ** 2
        ok_all |= ok
    return pl.DataFrame({"t": t[ok_all], "d": (bk - bm)[ok_all]}).group_by("t").agg(pl.col("d").mean()).sort("t")


def run() -> dict:
    from ai_trader.research.repl.repro import gate

    gate(("fcap", "pit"))
    syms = universe()
    P = build(syms)
    P.write_parquet(C.out("fcap_panel_bn.parquet"))
    res = {"universe_n": len(syms), "rows": P.height, "perps": int(P["sym"].n_unique()), "pinned_share": float(P["pinned"].mean()),
           "primary": walk(P, True), "no_pin_rule": walk(P, False)}
    g = origin_d(P)
    tt, dd = g["t"].to_numpy(), g["d"].to_numpy()
    m = (tt >= IS[0]) & (tt < NEW_END)
    res["is_new_coin_time"] = {**C.dm(dd[m], 9), "origins": int(m.sum())}
    chk = (tt >= IS[0]) & (tt <= IS[1])
    res["origin_d_check_IS"] = C.dm(dd[chk], 9)
    C.save("fcap.json", res)
    return res


if __name__ == "__main__":
    import json

    r = run()
    pr = r["primary"]
    print(json.dumps(C.jsonable({s: {kk: pr[s]["dm"][kk] for kk in ("mean_d", "t_hln", "p_gt", "n")} | {"bm": pr[s]["brier_model"], "bk": pr[s]["brier_markov"], "perps": pr[s]["perps"]}
                                 for s in ("llm_in_sample", "clean_holdout")} | {"new": r["is_new_coin_time"]}), indent=1, default=str))
