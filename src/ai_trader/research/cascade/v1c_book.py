"""CASCADE Book v1c tests: H-CASCADE-1 (primary: FLAG entry delay), H-CASCADE-2b (TIGHT) and H-CASCADE-3 (HALF), each as
v1c with the six coin streams re-walked under the monetisation vs v1c with the A0 re-walks (funding included). Sharpe and
ES5 (CVaR 5 %) co-primary (crypto.co_primary).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name casc_b -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.cascade.v1c_book      # after crypto.py -> data/research/cascade/book.json

Reuses volmon.book (compose = bookv1.spec.compose; reconciled to book_daily_v1c.parquet before any variant is read).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.cascade import crypto as C
from ai_trader.research.cascade import data as D
from ai_trader.research.volmon import book as VB
from ai_trader.research.volmon import sizing as Z

OUT = D.OUT
IS0, CUT, END = pd.Timestamp("2022-01-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-20")
VARIANTS = ("A0", "FLAG", "TIGHT", "HALF")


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


def seg_compare(a: pd.Series, b: pd.Series) -> dict:
    out = VB.seg_compare(a, b, IS0, CUT, END)
    for seg, (lo, hi) in (("llm_in_sample", (IS0, CUT - pd.Timedelta(days=1))), ("clean_holdout", (CUT, END))):
        x, y = a.loc[lo:hi].to_numpy(), b.loc[lo:hi].to_numpy()
        idx = Z.sb_indices(len(x), C.REPS, C.BLOCK, C.SEED)
        o = out[seg]
        o["diff"]["es5"] = Z.paired(x, y, C.neg_es, idx)
        o["cvar1_alt_base"] = [Z.es(x, 0.01), Z.es(y, 0.01)]
        o["tuw_alt_base"] = [C.FC.tuw(x), C.FC.tuw(y)]
    return out


def run() -> dict:
    W, V, meta, B = VB.load()
    res: dict = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    ref = pd.read_parquet(D.ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    base = {"v1c": VB.v1c(V, W, "v1b"), "v1cP": VB.v1c(V, W, "v1bP")}
    rc = {k: float((base[k].reindex(ref.index) - ref[k]).abs().max()) for k in ("v1c", "v1cP") if k in ref}
    res["reconcile_max_abs"] = rc
    if not rc or max(rc.values()) > 1e-10:
        raise SystemExit(f"v1c reconciliation failed: {rc}")
    kinds = B.kind_of(meta)
    st = {v: coin_streams(v) for v in VARIANTS}
    res["rewalk_corr_A0_vs_WS16"] = {s: float(pd.concat([st["A0"][f"WS16|spec_a|{s}"], W[f"WS16|spec_a|{s}"]], axis=1).dropna().corr().iloc[0, 1])
                                     for s in D.COINS6}
    books = {}
    for v, S in st.items():
        W2 = W.copy()
        for c in S.columns:
            W2[c] = S[c].reindex(W2.index)
        V2 = B.vol_scale(W2, kinds)
        books[v] = {"v1c": VB.v1c(V2, W2, "v1b"), "v1cP": VB.v1c(V2, W2, "v1bP")}
    res["cmp"] = {v: {k: seg_compare(books[v][k], books["A0"][k]) for k in ("v1c", "v1cP")} for v in VARIANTS if v != "A0"}
    res["A0_rewalk_vs_official"] = {k: VB.seg_compare(books["A0"][k], base[k], IS0, CUT, END) for k in ("v1c", "v1cP")}
    pd.DataFrame({f"{v}_{k}": books[v][k] for v in VARIANTS for k in ("v1c", "v1cP")}).to_parquet(OUT / "book_daily.parquet")
    res["verdicts_raw"] = {}
    for hid, v in (("H-CASCADE-1", "FLAG"), ("H-CASCADE-2b", "TIGHT"), ("H-CASCADE-3", "HALF")):
        c = res["cmp"][v]["v1c"]
        res["verdicts_raw"][hid] = C.co_primary(c["llm_in_sample"]["diff"], c["clean_holdout"]["diff"])
    res["verdicts"] = gated(res["verdicts_raw"])
    (OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def gated(raw: dict) -> dict:
    """Registered gates: H-CASCADE-1 needs the L20 placebo gate and H-CASCADE-W not contradicted; 2b / 3 need
    TQR_removed (IS) <= 0.10. A failed gate turns a 'supports' (overall or IS segment) into 'inconclusive'."""
    cr = json.loads((OUT / "crypto.json").read_text(encoding="utf-8"))
    w = cr["verdicts"]["H-CASCADE-W"]
    gates = {"H-CASCADE-1": bool(cr["verdicts"]["H-CASCADE-1s"]["placebo_gate"]) and w["verdict"] != "contradicts",
             "H-CASCADE-2b": not w["cuts_winners"]["TIGHT"], "H-CASCADE-3": not w["cuts_winners"]["HALF"]}
    out = {}
    for hid, v in raw.items():
        v = dict(v, gate=gates[hid])
        if not gates[hid]:
            for k in ("verdict", "llm_in_sample"):
                if v[k] == "supports":
                    v[k] = "inconclusive"
                    v["note"] = "co-primary rule passed but a registered gate failed"
        out[hid] = v
    return out


if __name__ == "__main__":
    r = run()
    short = {v: {k: {s: (round(x[s]["alt"]["sharpe"], 3), round(x[s]["base"]["sharpe"], 3), round(x[s]["diff"]["p_le0"], 3),
                         round(x[s]["diff"]["es5"]["diff"] * 1e4, 3), round(x[s]["diff"]["es5"]["p_le0"], 3)) for s in x} for k, x in d.items()}
             for v, d in r["cmp"].items()}
    print(json.dumps({"reconcile": r["reconcile_max_abs"], "verdicts_raw": r["verdicts_raw"], "cmp": short, "corr": r["rewalk_corr_A0_vs_WS16"]},
                     indent=1, default=float))
