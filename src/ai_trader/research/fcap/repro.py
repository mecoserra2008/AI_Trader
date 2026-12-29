"""D-FCAP-0: reproduce before reuse and point-in-time spot checks (block FCAP, 00a45f7).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name fcap_repro -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.fcap.repro
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.fcap import common as C
from ai_trader.research.fcap import data as D


def _dt(x: int) -> datetime:
    return datetime.fromtimestamp(x / 1000, UTC)


def fundr_f1() -> dict:
    from ai_trader.research.fundr import persist as FP

    pub = json.loads((C.ROOT / "data" / "research" / "fundr" / "persist.json").read_text(encoding="utf-8"))["forecast"]
    new = FP.forecast(FP.panel())
    keys = ("n", "brier_model", "brier_markov", "dm_t", "auc_model", "auc_markov", "logloss_model", "logloss_markov")
    diffs = {}
    for side in ("bottom", "top"):
        for seg in ("llm_in_sample", "clean_holdout"):
            for k in keys:
                diffs[f"{side}.{seg}.{k}"] = abs(float(new[side][seg][k]) - float(pub[side][seg][k]))
    return {"max_abs_diff": max(diffs.values()), "diffs": diffs,
            "published": {s: {g: {k: pub[s][g][k] for k in ("brier_model", "brier_markov", "dm_t")} for g in ("llm_in_sample", "clean_holdout")} for s in ("bottom", "top")}}


def fundr_features(syms=("BTCUSDT", "ETHUSDT", "SOLUSDT")) -> dict:
    from ai_trader.research.fundr import data as FD

    out = {}
    for s in syms:
        ft = pl.read_parquet(FD.FEAT / f"{s}.parquet")
        cms = ft["close_ms"].to_numpy().astype(np.int64)
        re = FD.features(s, cms, FD.lake_series(s))
        r = {}
        for col in ("f24", "pct_f24_90"):
            a, b = ft[col].to_numpy().astype(float), re[col].to_numpy().astype(float)
            both = np.isfinite(a) & np.isfinite(b)
            r[col] = {"n": int(both.sum()), "nan_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum()),
                      "max_abs_diff": float(np.max(np.abs(a[both] - b[both]))) if both.any() else None}
        out[s] = r
    return out


def spot(rng: np.random.Generator, lk, n: int = 12) -> dict:
    res = {"lake_funding": [], "altwk_vs_lake": [], "by1h_oi_vs_lake": [], "by1h_close_vs_lake": [], "lake_1d": []}
    for sym in rng.choice(C.LAKE23, n):
        sym = str(sym)
        f = lk.read_asof("funding", C.AS_OF, symbols=[sym], filters={"venue": "bybit"})
        r = f.row(int(rng.integers(0, f.height)), named=True)
        x = lk.read_asof("funding", r["known_ts"], symbols=[sym], start=r["event_ts"], end=r["event_ts"] + timedelta(seconds=1), filters={"venue": "bybit"})
        res["lake_funding"].append({"sym": sym, "ts": str(r["event_ts"]), "a": r["rate"], "b": float(x["rate"][0]) if x.height else None,
                                    "known_le": bool(x.height and x["known_ts"].max() <= r["known_ts"])})
        a = pl.read_parquet(D.ALTF / f"{sym}.parquet")
        ra = a.row(int(rng.integers(0, a.height)), named=True)
        y = lk.read_asof("funding", C.AS_OF, symbols=[sym], start=_dt(ra["ts"]), end=_dt(ra["ts"] + 1000), filters={"venue": "bybit"})
        res["altwk_vs_lake"].append({"sym": sym, "ts": str(_dt(ra["ts"])), "a": ra["rate"], "b": float(y["rate"][0]) if y.height else None})
        h = pl.read_parquet(D.BY1H / f"{sym}.parquet", columns=["ts", "close", "oi"])
        ho = h.drop_nulls("oi")
        ro = ho.row(int(rng.integers(0, ho.height)), named=True)
        z = lk.read_asof("open_interest", C.AS_OF, symbols=[sym], start=_dt(ro["ts"]), end=_dt(ro["ts"] + 1000), filters={"venue": "bybit", "interval": "4h"})
        res["by1h_oi_vs_lake"].append({"sym": sym, "ts": str(_dt(ro["ts"])), "a": ro["oi"], "b": float(z["open_interest"][0]) if z.height else None})
        rc = h.row(int(rng.integers(0, h.height)), named=True)
        w = lk.read_asof("bars", _dt(rc["ts"] + C.H1 + 60_000), symbols=[sym], start=_dt(rc["ts"]), end=_dt(rc["ts"] + 1000),
                         filters={"venue": "bybit", "price_type": "last", "freq": "1h"})
        res["by1h_close_vs_lake"].append({"sym": sym, "ts": str(_dt(rc["ts"])), "a": rc["close"], "b": float(w["close"][0]) if w.height else None})
        b1 = lk.read_asof("bars", C.AS_OF, symbols=[sym], filters={"venue": "bybit", "price_type": "last", "freq": "1d"})
        rb = b1.row(int(rng.integers(0, b1.height)), named=True)
        v = lk.read_asof("bars", rb["known_ts"], symbols=[sym], start=rb["event_ts"], end=rb["event_ts"] + timedelta(seconds=1),
                         filters={"venue": "bybit", "price_type": "last", "freq": "1d"})
        res["lake_1d"].append({"sym": sym, "ts": str(rb["event_ts"]), "a": rb["close"], "b": float(v["close"][0]) if v.height else None})
    summ = {}
    for k, rows in res.items():
        d = [abs(r["a"] - r["b"]) / max(abs(r["a"]), 1e-12) for r in rows if r["b"] is not None]
        summ[k] = {"n": len(rows), "n_compared": len(d), "max_rel_diff": max(d) if d else None,
                   "pass": bool(d and len(d) == len(rows) and max(d) <= 1e-6)}
    return {"rows": res, "summary": summ}


def run() -> dict:
    lk = D._lake()
    rng = np.random.default_rng(C.SEED)
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    res["a_fundr_f1"] = fundr_f1()
    res["b_fundr_features"] = fundr_features()
    res["c_spot"] = spot(rng, lk)
    meta = C.load("data_meta.json")
    res["d_timing"] = {"assertions": "data.perp_rows asserts funding and bar known times <= decision time on every perp-day",
                       "perps": meta["lake23"] + meta["broad"], "coin_origins": meta["coin_origins"]}
    fb = res["b_fundr_features"]
    res["pass"] = {"a": res["a_fundr_f1"]["max_abs_diff"] <= 1e-12,
                   "b": all(v[c]["nan_mismatch"] == 0 and (v[c]["max_abs_diff"] or 0) <= 1e-12 for v in fb.values() for c in v),
                   **{f"c_{k}": v["pass"] for k, v in res["c_spot"]["summary"].items()}}
    C.save("repro.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({"pass": r["pass"], "a": r["a_fundr_f1"]["max_abs_diff"], "b": r["b_fundr_features"], "c": r["c_spot"]["summary"]}), indent=1))
