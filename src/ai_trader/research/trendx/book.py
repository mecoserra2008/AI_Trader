"""TRENDX section-3a tests on Book v1c: H-TRENDX-6 (coin block = B-ALL daily composite vs COINS6 daily composite) and
H-TRENDX-11 (coin block = 3-slot SIG desk book vs 3-slot FC); reconciliation of the Q2 per-coin streams with BOOKX
(registered 4f75458).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name trendx_b -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendx.book     # after breadth.py and slots.py -> book.json

A variant replaces ALL six WS16|spec_a coin columns by one composite stream (the coin block = that stream at weight 6/7,
TRB 1/7), recomputes the BOOKX vol scaling and composes v1c otherwise unchanged (volmon.book.v1c, reconciled first).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.trendx import common as C


def to_series(book: np.ndarray, name: str) -> pd.Series:
    idx = pd.to_datetime(np.arange(C.D0, C.END + 1) * C.DAY, unit="ms")
    s = pd.Series(book, index=idx, name=name)
    nz = np.nonzero(book)[0]
    if len(nz):
        s.iloc[: nz[0]] = np.nan
    return s


def day_of(ts: pd.Timestamp) -> int:
    return int(ts.value // 1_000_000) // C.DAY


def run() -> dict:
    from ai_trader.research.volmon import book as VB
    from ai_trader.research.volmon import sizing as Z

    W, V, meta, B = VB.load()
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    base = {"v1c": VB.v1c(V, W, "v1b"), "v1cP": VB.v1c(V, W, "v1bP")}
    rc = {k: float((base[k].reindex(ref.index) - ref[k]).abs().max()) for k in ("v1c", "v1cP") if k in ref}
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "reconcile_max_abs": rc}
    if not rc or max(rc.values()) > 1e-10:
        raise SystemExit(f"v1c reconciliation failed: {rc}")
    kinds = B.kind_of(meta)
    coin_cols = [c for c in W.columns if c.startswith("WS16|spec_a|")]
    res["coin_cols"] = coin_cols
    bd = np.load(C.OUT / "books_daily.npz")
    bq = np.load(C.OUT / "books_q2.npz")
    streams = {"B-ALL": to_series(bd["B-ALL"], "B-ALL"), "COINS6": to_series(bd["COINS6"], "COINS6"),
               "SIG3": to_series(bq["SIG3"], "SIG3"), "FC3": to_series(bq["FC3"], "FC3")}

    def books_with(s: pd.Series) -> dict:
        W2 = W.copy()
        for c in coin_cols:
            W2[c] = s.reindex(W2.index)
        V2 = B.vol_scale(W2, kinds)
        return {"v1c": VB.v1c(V2, W2, "v1b"), "v1cP": VB.v1c(V2, W2, "v1bP")}

    bk = {k: books_with(s) for k, s in streams.items()}
    end = W.index.max()
    seg_end = min(end, pd.Timestamp(C.END * C.DAY, unit="ms"))

    def cmp(a: pd.Series, b: pd.Series) -> dict:
        out = {}
        for nm, (lo, hi) in (("llm_in_sample", (pd.Timestamp(C.IS0 * C.DAY, unit="ms"), pd.Timestamp((C.CUT - 1) * C.DAY, unit="ms"))),
                             ("clean_holdout", (pd.Timestamp(C.CUT * C.DAY, unit="ms"), seg_end))):
            x, y = a.loc[lo:hi].fillna(0.0).to_numpy(), b.loc[lo:hi].fillna(0.0).to_numpy()
            idx = Z.sb_indices(len(x), C.REPS, C.BLOCK, C.SEED)
            d = Z.paired(x, y, Z.sharpe, idx)
            d["nw_t_diff"] = Z.nw_t(x - y)
            out[nm] = {"alt": Z.summary(x, units="ret"), "base": Z.summary(y, units="ret"), "diff": d, "corr": float(np.corrcoef(x, y)[0, 1])}
        out["verdict"] = Z.verdict_3a(out["llm_in_sample"]["diff"], out["clean_holdout"]["diff"])
        out["strict"] = C.strict(out)
        return out

    res["H6"] = {k: cmp(bk["B-ALL"][k], bk["COINS6"][k]) for k in ("v1c", "v1cP")}
    res["H11"] = {k: cmp(bk["SIG3"][k], bk["FC3"][k]) for k in ("v1c", "v1cP")}
    res["vs_official"] = {f"{n}_vs_official_v1c": cmp(bk[n]["v1c"], base["v1c"]) for n in streams}
    res["vs_official"] = {k: {s: {"alt": v[s]["alt"].get("sharpe"), "base": v[s]["base"].get("sharpe"), "diff": v[s]["diff"]["diff"], "p_le0": v[s]["diff"]["p_le0"]}
                              for s in ("llm_in_sample", "clean_holdout")} for k, v in res["vs_official"].items()}
    # reconciliation of the Q2 engine's unconstrained per-coin spec A streams (4h bars) with BOOKX
    rec = {}
    for s in C.DESK10:
        k = f"unc_{s}"
        if k not in bq.files:
            continue
        mine = to_series(bq[k], s)
        r = {}
        for col in (f"XTA|C|{s}", f"WS16|spec_a|{s}"):
            if col in W.columns:
                j = pd.concat([mine, W[col]], axis=1).dropna()
                j = j[(j.iloc[:, 0] != 0) | (j.iloc[:, 1] != 0)]
                if len(j) > 50:
                    r[col.split("|")[0]] = float(j.corr().iloc[0, 1])
        rec[s] = r
    res["reconcile_q2_streams"] = rec
    # the daily COINS6 composite vs the official WS16 coin block (information)
    ws = W[coin_cols].mean(axis=1)
    j = pd.concat([streams["COINS6"], ws], axis=1).dropna()
    res["corr_daily_COINS6_vs_WS16_block"] = float(j.corr().iloc[0, 1]) if len(j) > 50 else None
    j = pd.concat([streams["FC3"], ws], axis=1).dropna()
    res["corr_FC3_vs_WS16_block"] = float(j.corr().iloc[0, 1]) if len(j) > 50 else None
    (C.OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    sh = lambda c: {s: (c[s]["alt"].get("sharpe"), c[s]["base"].get("sharpe"), c[s]["diff"]["diff"], c[s]["diff"]["p_le0"]) for s in ("llm_in_sample", "clean_holdout")}
    print(json.dumps({"rc": r["reconcile_max_abs"], "H6": {k: sh(v) for k, v in r["H6"].items()}, "H6v": r["H6"]["v1c"]["verdict"],
                      "H11": {k: sh(v) for k, v in r["H11"].items()}, "H11v": r["H11"]["v1c"]["verdict"], "official": r["vs_official"],
                      "rec": r["reconcile_q2_streams"], "c6": r["corr_daily_COINS6_vs_WS16_block"]}, indent=1, default=float))
