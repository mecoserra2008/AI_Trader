"""FUNDR Book v1c tests: H-FUNDR-7 (crypto-cluster normaliser x 0.5 in market-wide crowded funding regimes) and H-FUNDR-9
(section-3a marginal contribution of the six coin streams re-walked under G1 vs A0, funding included).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name fundr_b -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundr.v1c_book      # after crypto.py -> data/research/fundr/book.json

Reuses volmon.book (compose = bookv1.spec.compose with an optional normaliser multiplier; reconciled to
book_daily_v1c.parquet before any variant is read).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.fundr import crypto as C
from ai_trader.research.fundr import data as D
from ai_trader.research.volmon import book as VB
from ai_trader.research.volmon import sizing as Z

OUT = D.OUT
IS0, CUT, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-20")


def crowd_mult(thr: float = 0.35) -> tuple[pd.Series, pd.Series]:
    """a_d (index = book day d) from pct_f24_90 at d 00:00 UTC over the six coins (>= 3 present); and the crowding index."""
    cols = {}
    for s in D.COINS6:
        ft = pl.read_parquet(D.FEAT / f"{s}.parquet").select("close_ms", "pct_f24_90")
        ft = ft.filter(pl.col("close_ms") % D.DAY == 0)
        cols[s] = pd.Series(ft["pct_f24_90"].to_numpy(), index=pd.to_datetime(ft["close_ms"].to_numpy(), unit="ms"))
    P = pd.DataFrame(cols)
    n = P.notna().sum(axis=1)
    mc = P.mean(axis=1, skipna=True).where(n >= 3)
    a = pd.Series(np.where((mc - 0.5).abs() >= thr, 0.5, 1.0), index=P.index)
    return a, mc


def coin_streams(variant: str) -> pd.DataFrame:
    z = np.load(OUT / "daily.npz", allow_pickle=False)
    days, syms = z["days"], list(z["syms"])
    arr = z[f"pnl__{variant}"]
    cols = {}
    for s in D.COINS6:
        fr = pl.read_parquet(D.MODX / f"{s}_frame.parquet")
        first = max(int(fr["close_ms"].min()) // D.DAY, C.D_LO)
        sr = pd.Series(arr[syms.index(s)], index=pd.to_datetime(days * D.DAY, unit="ms"))
        sr[sr.index < pd.Timestamp(first * D.DAY, unit="ms")] = np.nan
        cols[f"WS16|spec_a|{s}"] = sr
    return pd.DataFrame(cols)


def run() -> dict:
    W, V, meta, B = VB.load()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    ref = pd.read_parquet(D.ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    base = {"v1c": VB.v1c(V, W, "v1b"), "v1cP": VB.v1c(V, W, "v1bP")}
    rc = {k: float((base[k].reindex(ref.index) - ref[k]).abs().max()) for k in ("v1c", "v1cP") if k in ref}
    res["reconcile_max_abs"] = rc
    if not rc or max(rc.values()) > 1e-10:
        raise SystemExit(f"v1c reconciliation failed: {rc}")
    a, mc = crowd_mult()
    a = a.reindex(W.index).fillna(1.0)
    seg = a.loc[IS0:END]
    res["H7_a"] = {"share_cut_is": float((seg.loc[:CUT - pd.Timedelta(days=1)] < 1).mean()), "share_cut_ho": float((seg.loc[CUT:] < 1).mean())}
    res["H7"] = {}
    for vb, vc in (("v1b", "v1c"), ("v1bP", "v1cP")):
        alt = VB.v1c(V, W, vb, {"CRYPTO": a})
        res["H7"][vc] = VB.seg_compare(alt, base[vc], IS0, CUT, END)
        for sg_, (lo, hi) in (("llm_in_sample", (IS0, CUT - pd.Timedelta(days=1))), ("clean_holdout", (CUT, END))):
            x, y = alt.loc[lo:hi].to_numpy(), base[vc].loc[lo:hi].to_numpy()
            res["H7"][vc][sg_]["es5_alt_base"] = [Z.es(x), Z.es(y)]
    kinds = B.kind_of(meta)
    st = {v: coin_streams(v) for v in ("A0", "G1")}
    res["H9_rewalk_corr_A0_vs_WS16"] = {s: float(pd.concat([st["A0"][f"WS16|spec_a|{s}"], W[f"WS16|spec_a|{s}"]], axis=1).dropna().corr().iloc[0, 1])
                                        for s in D.COINS6}
    books = {}
    for v, S in st.items():
        W2 = W.copy()
        for c in S.columns:
            W2[c] = S[c].reindex(W2.index)
        V2 = B.vol_scale(W2, kinds)
        books[v] = {"v1c": VB.v1c(V2, W2, "v1b"), "v1cP": VB.v1c(V2, W2, "v1bP")}
    res["H9"] = {k: VB.seg_compare(books["G1"][k], books["A0"][k], IS0, CUT, END) for k in ("v1c", "v1cP")}
    res["H9_A0_rewalk_vs_official"] = {k: VB.seg_compare(books["A0"][k], base[k], IS0, CUT, END) for k in ("v1c", "v1cP")}
    res["verdicts"] = {"H-FUNDR-7": Z.verdict_3a(res["H7"]["v1c"]["llm_in_sample"]["diff"], res["H7"]["v1c"]["clean_holdout"]["diff"]),
                       "H-FUNDR-9": Z.verdict_3a(res["H9"]["v1c"]["llm_in_sample"]["diff"], res["H9"]["v1c"]["clean_holdout"]["diff"])}
    (OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({"reconcile": r["reconcile_max_abs"], "verdicts": r["verdicts"], "H7_a": r["H7_a"],
                      "H7": {k: {s: (v[s]["alt"]["sharpe"], v[s]["base"]["sharpe"], v[s]["diff"]["p_le0"]) for s in v} for k, v in r["H7"].items()},
                      "H9": {k: {s: (v[s]["alt"]["sharpe"], v[s]["base"]["sharpe"], v[s]["diff"]["p_le0"]) for s in v} for k, v in r["H9"].items()},
                      "corr": r["H9_rewalk_corr_A0_vs_WS16"]}, indent=1, default=float))
