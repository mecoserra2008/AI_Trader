"""VOLMON Book v1c tests: H-VOLMON-5 (forecast-adjusted crypto cluster normaliser), H-VOLMON-6 / -9 (section-3a marginal
contribution of the resized coin streams / the HAR-sized V11 stream). Registered 8ccdc7b.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name volmon_b -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.volmon.book      # after crypto.py and futures.py -> book.json

Book v1c = Book v1b minus the carry contribution (bookv1.v1c): spec.compose on the BOOKX vol-scaled streams. `compose` below
is spec.compose with an optional multiplier on a cluster's normaliser (L_k = min(4, a_k TGT / sd_60(c_k)) lagged as spec);
with no multiplier it is spec.compose (unit-tested, and reconciled to book_daily_v1c.parquet before any variant is read).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.bookv1 import spec as SP
from ai_trader.research.volmon import crypto as C
from ai_trader.research.volmon import sizing as Z

OUT = C.OUT
IS0, CUT, END_C, END_F = pd.Timestamp("2023-02-01"), pd.Timestamp("2026-07-01"), pd.Timestamp("2026-12-18"), pd.Timestamp("2026-12-22")
F_IS0 = pd.Timestamp("2021-01-01")


def compose(V: pd.DataFrame, cl: dict, crypto_cap: float | None = SP.CRYPTO_CAP, notional: tuple[str, ...] = (), raw: pd.DataFrame | None = None,
            l_mult: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    cols = SP.all_streams(cl)
    X = V.reindex(columns=cols).fillna(0.0)
    R = raw.reindex(index=X.index, columns=cols).fillna(0.0) if notional else None
    K = len(cl)
    out = pd.DataFrame(index=X.index)
    b = pd.Series(0.0, index=X.index)
    src = {k: (R if k in notional else X) for k in cl}
    for k, w in cl.items():
        c = src[k][list(w)] @ pd.Series(w)[list(w)].to_numpy()
        out[f"c_{k}"] = c
        if k in notional:
            out[f"L_{k}"] = 1.0
            continue
        sd = SP.lagged_sd(c)
        a = l_mult[k].reindex(X.index).fillna(1.0) if (l_mult and k in l_mult) else 1.0
        L = (a * SP.TGT / sd.where(sd > 0)).clip(upper=SP.LEV_CAP).fillna(0.0)
        out[f"L_{k}"] = L
        b = b + L * c / K
    M = SP.lev(b)
    out["M"] = M
    book = pd.Series(0.0, index=X.index)
    for k in cl:
        if k in notional:
            e = pd.Series(1.0 / K, index=X.index)
        else:
            e = M / K
            if k == SP.CRYPTO and crypto_cap is not None:
                e = e.clip(upper=crypto_cap)
        out[f"e_{k}"] = e
        out[f"contrib_{k}"] = e * out[f"L_{k}"] * out[f"c_{k}"]
        book = book + out[f"contrib_{k}"]
    out["book"] = book
    return out


def v1c(V: pd.DataFrame, W: pd.DataFrame, variant_b: str = "v1b", l_mult: dict | None = None) -> pd.Series:
    cl = SP.clusters(SP.base_variant(variant_b))
    bk = compose(V, cl, crypto_cap=SP.CRYPTO_CAP, notional=SP.notional_of(variant_b), raw=W, l_mult=l_mult)
    return bk["book"] - bk["contrib_CARRY"]


def load():
    from ai_trader.research.bookv1 import backtest as BT
    from ai_trader.research.bookx import book as B

    W, V, meta = BT.load_v()
    return W, V, meta, B


def cluster_mult() -> pd.Series:
    """a_d for H-VOLMON-5 on calendar days (index = book day d; uses the origin d 00:00 UTC, data through d - 1)."""
    rows = {}
    for s in C.COINS6:
        hf = C.hourly_forecasts(s)
        o, F, ly = hf["origin"], hf["ACFR"] ** 2, np.exp(hf["ly"])
        mid = (o % C.DAY) == 0
        od, Fd = o[mid] // C.DAY, F[mid]
        lyd = pd.Series(ly[mid], index=od)
        days = np.arange(od.min(), od.max() + 1)
        lyd = lyd.reindex(days)
        rv60 = lyd.shift(1).rolling(60, min_periods=30).mean()      # origins d-1 .. d-60 (realised over days d-1 .. d-60)
        Fs = pd.Series(Fd, index=od).reindex(days)
        rows[s] = 0.5 * np.log(rv60 / Fs)
    L = pd.DataFrame(rows)
    a = np.exp(L.mean(axis=1, skipna=True)).clip(0.5, 2.0).fillna(1.0)
    a.index = pd.to_datetime(a.index * C.DAY, unit="ms")
    return a


def seg_compare(a: pd.Series, b: pd.Series, is0, cut, end, seed: int = C.SEED) -> dict:
    out = {}
    for seg, (lo, hi) in (("llm_in_sample", (is0, cut - pd.Timedelta(days=1))), ("clean_holdout", (cut, end))):
        x, y = a.loc[lo:hi].to_numpy(), b.loc[lo:hi].to_numpy()
        idx = Z.sb_indices(len(x), C.REPS, C.BLOCK, seed)
        out[seg] = {"alt": Z.summary(x, units="ret"), "base": Z.summary(y, units="ret"), "diff": Z.paired(x, y, Z.sharpe, idx),
                    "dd_diff": Z.paired(x, y, lambda v: -Z.max_dd_comp(v), idx), "corr": float(np.corrcoef(x, y)[0, 1])}
        for nm, v in (("alt", x), ("base", y)):
            r30 = pd.Series(v).rolling(30).std() * np.sqrt(365)
            out[seg][nm]["track_err_log_vol"] = float(np.nanmean(np.abs(np.log(r30 / 0.10))))
    return out


def coin_streams(variant: str) -> pd.DataFrame:
    """Daily R streams of the six coins re-walked from 2021-01-01 (A0 or U1-ACFR), book days to END_F."""
    _, _, c_rs, _ = C.costs()
    lo = int(C.BOOK_WALK_START.timestamp() * 1000) // C.DAY
    hi = int((END_F + pd.Timedelta(days=1)).timestamp() * 1000) // C.DAY
    specs = C.variant_specs()
    rule, key = specs[variant]
    cols = {}
    for s in C.COINS6:
        d = C.symbol_data(s, C.BOOK_WALK_START)
        x = C.sym_daily(d, rule, d[key], None, c_rs, lo, hi)["pnl"]
        first = int(d["cms"][0]) // C.DAY
        sr = pd.Series(x, index=pd.to_datetime(np.arange(lo, hi) * C.DAY, unit="ms"))
        sr[sr.index < pd.Timestamp(first * C.DAY, unit="ms")] = np.nan
        cols[f"WS16|spec_a|{s}"] = sr
    return pd.DataFrame(cols)


def run() -> dict:
    W, V, meta, B = load()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    # reconciliation with the stored v1c backtest
    ref = pd.read_parquet(C.ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet")
    base = {"v1c": v1c(V, W, "v1b"), "v1cP": v1c(V, W, "v1bP")}
    rc = {k: float((base[k].reindex(ref.index) - ref[k]).abs().max()) for k in ("v1c", "v1cP") if k in ref}
    res["reconcile_max_abs"] = rc
    if not rc or max(rc.values()) > 1e-10:
        raise SystemExit(f"v1c reconciliation failed: {rc}")
    # H-VOLMON-5
    a = cluster_mult()
    res["H5_a_summary"] = {"mean": float(a.loc[IS0:END_C].mean()), "p05": float(a.loc[IS0:END_C].quantile(0.05)), "p95": float(a.loc[IS0:END_C].quantile(0.95)),
                           "share_capped_lo": float((a.loc[IS0:END_C] <= 0.5).mean()), "share_capped_hi": float((a.loc[IS0:END_C] >= 2.0).mean())}
    res["H5"] = {}
    for vb, vc in (("v1b", "v1c"), ("v1bP", "v1cP")):
        alt = v1c(V, W, vb, {"CRYPTO": a})
        res["H5"][vc] = seg_compare(alt, base[vc], IS0, CUT, END_C)
    # H-VOLMON-6: the six coin streams re-walked under A0 / U1-ACFR replace WS16 (TRB, V11 unchanged)
    kinds = B.kind_of(meta)
    st = {v: coin_streams(v) for v in ("A0", "U1-ACFR")}
    xta = W[[f"XTA|C|{s}" for s in C.COINS6]]
    res["H6_reconcile_corr_A0_vs_XTA"] = {s: float(pd.concat([st["A0"][f"WS16|spec_a|{s}"], xta[f"XTA|C|{s}"]], axis=1).dropna().corr().iloc[0, 1])
                                          for s in C.COINS6}
    res["H6_reconcile_corr_A0_vs_WS16"] = {s: float(pd.concat([st["A0"][f"WS16|spec_a|{s}"], W[f"WS16|spec_a|{s}"]], axis=1).dropna().corr().iloc[0, 1])
                                           for s in C.COINS6}
    books6 = {}
    for v, S in st.items():
        W2 = W.copy()
        for c in S.columns:
            W2[c] = S[c].reindex(W2.index)
        V2 = B.vol_scale(W2, kinds)
        books6[v] = {"v1c": v1c(V2, W2, "v1b"), "v1cP": v1c(V2, W2, "v1bP")}
    res["H6"] = {k: seg_compare(books6["U1-ACFR"][k], books6["A0"][k], IS0, CUT, END_C) for k in ("v1c", "v1cP")}
    res["H6_A0_rewalk_vs_official"] = {k: seg_compare(books6["A0"][k], base[k], IS0, CUT, END_C) for k in ("v1c", "v1cP")}
    # H-VOLMON-9: FUT stream from futures.py
    fp = OUT / "futures_streams.parquet"
    if fp.exists():
        fs = pd.read_parquet(fp)
        b9 = {}
        for nm in ("inc", "har"):
            W2 = W.copy()
            W2["TRENDSR|FUT|V11_trendonly"] = fs[nm].reindex(W2.index)
            V2 = B.vol_scale(W2, kinds)
            b9[nm] = {"v1c": v1c(V2, W2, "v1b"), "v1cP": v1c(V2, W2, "v1bP")}
        res["H9"] = {k: seg_compare(b9["har"][k], b9["inc"][k], F_IS0, CUT, END_F) for k in ("v1c", "v1cP")}
        res["H9_inc_vs_official"] = {k: seg_compare(b9["inc"][k], base[k], F_IS0, CUT, END_F) for k in ("v1c", "v1cP")}
    res["verdicts"] = verdicts(res)
    (OUT / "book.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def verdicts(res: dict) -> dict:
    out = {}
    for hid, key in (("H-VOLMON-5", "H5"), ("H-VOLMON-6", "H6"), ("H-VOLMON-9", "H9")):
        if key in res:
            r = res[key]["v1c"]
            out[hid] = Z.verdict_3a(r["llm_in_sample"]["diff"], r["clean_holdout"]["diff"])
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps({"reconcile": r["reconcile_max_abs"], "verdicts": r["verdicts"],
                      "H5": {k: {s: (v[s]["alt"]["sharpe"], v[s]["base"]["sharpe"], v[s]["diff"]["p_le0"]) for s in v} for k, v in r["H5"].items()},
                      "H6": {k: {s: (v[s]["alt"]["sharpe"], v[s]["base"]["sharpe"], v[s]["diff"]["p_le0"]) for s in v} for k, v in r["H6"].items()},
                      "H6_corr": r["H6_reconcile_corr_A0_vs_XTA"], "H9": {k: {s: (v[s]["alt"]["sharpe"], v[s]["base"]["sharpe"], v[s]["diff"]["p_le0"]) for s in v}
                                                                          for k, v in r.get("H9", {}).items()}}, indent=1, default=float))
