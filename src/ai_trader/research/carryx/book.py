"""CARRYX book-level test (H-CARRYX-8a / 8b): Book v1b with the carry sleeve replaced, paired Sharpe gain vs Book v1b.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1500 --slots light --threads 1 \
        --name carryx_book -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.carryx.book --seg is   # or ho

8a: v1b with CARRY = the H-CARRYX-6 primary (spot-hedged, L 1, 23 slots, H 30), sized by notional exactly as v1b sizes the
    frozen cell (1/3 x the cell's net return on its own capital, outside L and M).
8b: the v1 construction (every cluster vol-scaled, BOOKX scaling + cluster normaliser + book vol target + crypto cap) with
    CARRY = the H-CARRYX-3 primary (XS perp-only basket, universe L), compared with the operative v1b.
Paired gain = Sharpe(new) - Sharpe(v1b) on common days, stationary bootstrap (block 20, 2000 reps) p(gain <= 0)
(compb.common.paired_gain); the walk-forward gated versions (a stream is live in year Y only if it passed p < 0.15 on data
before Jan 1 of Y, bookv1 wf_active) are reported alongside.
"""

from __future__ import annotations

import argparse
import json
from datetime import date

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.carryx import xs as X

SID = "CARRY|grid1_P_HAR_zero"


def _series(path, col: str = "net") -> pd.Series:
    d = pl.read_parquet(path)
    idx = pd.to_datetime([pd.Timestamp(date(1970, 1, 1)) + pd.Timedelta(days=int(v)) for v in d["day"].to_list()])
    return pd.Series(d[col].to_numpy(), index=idx)


def run(seg: str, rnd: int = 1) -> dict:
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookx import book as BB
    from ai_trader.research.compb import common as C

    bi = C.book_inputs()
    W, meta, cl = bi["W"], bi["meta"], bi["cl"]
    base = C.compose_v1b()
    out = {}
    hed = _series(X.XOUT / f"hedge_primary_{seg}.parquet") if rnd == 1 else None
    xsl = _series(X.XOUT / f"xs_L_primary_{seg}.parquet") if rnd == 1 else None
    cases = [("8a_hedge_v1b", hed, SP.notional_of("v1b")), ("8b_xsL_v1", xsl, ())]
    if rnd == 2:
        cases = [("12_hedge_p30_v1b", _series(X.XOUT / f"hedge_p30_{seg}.parquet"), SP.notional_of("v1b"))]
    if rnd in (3, 4):     # round 3: vs Book v1c (= v1b with the carry cell at zero); 3 = basis sleeve, 4 = wide hedged alt sleeve
        W0 = W.copy()
        W0[SID] = 0.0
        base = C.compose_v1b(W=W0)
        cases = [("16_basis_v1c", _series(X.XOUT / f"basis_primary_{seg}.parquet"), SP.notional_of("v1b"))] if rnd == 3 else                 [("20_altwide_v1c", _series(X.XOUT / f"altwide_primary_{seg}.parquet"), SP.notional_of("v1b"))]
    for nm, s, notional in cases:
        W2 = W.copy()
        s = s.reindex(W2.index)
        s = s.where(W2.index >= s.first_valid_index(), np.nan) if s.first_valid_index() is not None else s
        W2[SID] = s
        V2 = BB.vol_scale(W2, BB.kind_of(meta.loc[W2.columns]))
        bk = SP.compose(V2, cl, crypto_cap=SP.CRYPTO_CAP, notional=notional, raw=W2).loc[C.IS0:C.END]
        t0 = pd.Timestamp("2025-01-01") if rnd == 4 else C.IS0        # round 4: only the days where the wide sleeve exists
        pg = C.paired_gain(bk["book"].loc[t0:], base["book"].loc[t0:])
        act2, sel2 = BT.wf_active(W2, meta, cl)
        act0, _ = BT.wf_active(W if rnd < 3 else W0, meta, cl)
        bkw = SP.compose(V2, cl, crypto_cap=SP.CRYPTO_CAP, active=act2, notional=notional, raw=W2).loc[C.IS0:C.END]
        b0w = SP.compose(bi["V"], cl, crypto_cap=SP.CRYPTO_CAP, active=act0, notional=SP.notional_of("v1b"), raw=W if rnd < 3 else W0).loc[C.IS0:C.END]
        pgw = C.paired_gain(bkw["book"].loc[t0:], b0w["book"].loc[t0:])
        keep = ("IS",) if seg == "is" else ("IS", "HO")
        cb = bk["contrib_CARRY"]
        cov = float(np.cov(cb.loc[:C.CUT - pd.Timedelta(days=1)], bk["book"].loc[:C.CUT - pd.Timedelta(days=1)])[0, 1])
        out[nm] = {"paired_gain": {k: pg[k] for k in keep}, "wf_paired_gain": {k: pgw[k] for k in keep},
                   "carry_var_share_IS": cov / float(bk["book"].loc[:C.CUT - pd.Timedelta(days=1)].var()),
                   "carry_contrib_ann_IS": float(cb.loc[:C.CUT - pd.Timedelta(days=1)].mean() * 365),
                   "wf_carry_live_years": [y for y, v in sel2.items() if SID in v]}
        print(nm, json.dumps({k: {kk: out[nm]["paired_gain"][k].get(kk) for kk in ("sharpe_a", "sharpe_b", "gain", "p_gain_le0")} for k in keep}, default=float), flush=True)
    (X.XOUT / f"book{'' if rnd == 1 else rnd}_results_{seg}.json").write_text(json.dumps(out, indent=1, default=X._js), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="carryx.book")
    ap.add_argument("--seg", default="is", choices=["is", "ho"])
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    run(a.seg, a.round)
