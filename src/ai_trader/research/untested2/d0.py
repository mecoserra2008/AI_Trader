"""D-UNT2-0: PIT spot checks and reproductions for UNTESTED-2 batch 1 (registered 821f7e9).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.d0 pit     # (a) + (b)
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested2.d0 glmh    # (c) GLM-H fold-0 refit
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.untested2.common import OUT, SEED, save_json

AS_OF = datetime(2026, 12, 29, 3, 0, tzinfo=UTC)
HOUR = 3_600_000_000


def _bars(lake, sym: str) -> pl.DataFrame:
    df = lake.read_asof("bars", AS_OF, symbols=[sym], filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                        columns=["event_ts", "high", "low", "close", "known_ts"])
    return df.with_columns(pl.col("event_ts").dt.epoch("us").alias("t")).sort("t").unique("t", keep="last", maintain_order=True)


def pit() -> dict:
    from ai_trader.research.fpt import common as C
    from ai_trader.research.fpt import targets as TG
    from ai_trader.research.fpt.labels import load_hourly
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label
    from ai_trader.storage.lake import Lake

    lake = Lake()
    rng = np.random.default_rng(SEED)
    syms_is = [str(x) for x in C.load_panel_is(("symbols",))["symbols"]]
    syms_ho = [str(x) for x in C.load_panel_holdout(("symbols",))["symbols"]]
    out: dict = {"as_of": AS_OF.isoformat()}
    cache: dict[str, pl.DataFrame] = {}

    def bars(sym):
        if sym not in cache:
            cache[sym] = _bars(lake, sym)
        return cache[sym]

    # (a1) label paths: c0 and U_j / D_j, 10 llm_in_sample + 10 clean_holdout origins
    lab_rows = []
    for folder, syms in (("labels_h", syms_is), ("labels_ho", syms_ho)):
        df = load_hourly(["ts", "sym", "s", "lf1", "lf4", "lf24", "cell"] + [f"U{i}" for i in range(1, 25)] + [f"D{i}" for i in range(1, 25)], folder)
        df = df.filter(pl.col("U24").is_not_nan() & pl.col("D24").is_not_nan())
        for i in rng.choice(df.height, 10, replace=False):
            r = df.row(int(i), named=True)
            sym = syms[int(r["sym"])]
            b = bars(sym)
            t = int(r["ts"])
            prev = b.filter(pl.col("t") == t - HOUR)
            path = b.filter((pl.col("t") >= t) & (pl.col("t") < t + 24 * HOUR)).sort("t")
            kt = max(int(prev["known_ts"].dt.epoch("us").max()), int(path["known_ts"].dt.epoch("us").max()))
            c0 = float(np.log(prev["close"][0]))
            U = np.maximum.accumulate(np.log(path["high"].to_numpy())) - c0
            D = np.minimum.accumulate(np.log(path["low"].to_numpy())) - c0
            Us = np.array([r[f"U{j}"] for j in range(1, 25)], dtype=float)
            Ds = np.array([r[f"D{j}"] for j in range(1, 25)], dtype=float)
            ok = path.height == 24 and np.allclose(U, Us, atol=2e-6) and np.allclose(D, Ds, atol=2e-6)  # labels are float32
            lab_rows.append({"segment": folder, "symbol": sym, "t": str(datetime.fromtimestamp(t / 1e6, UTC)), "ok": bool(ok),
                             "max_abs_diff": float(max(np.abs(U - Us).max(), np.abs(D - Ds).max())) if path.height == 24 else None,
                             "known_ts_le_asof": kt <= int(AS_OF.timestamp() * 1e6)})
    out["labels"] = {"n": len(lab_rows), "n_ok": sum(x["ok"] for x in lab_rows), "rows": lab_rows,
                     "note": "labels are float32 log distances: tolerance 2e-6"}

    # (a2) v0 cell of bar t-1 for 10 R9 in-sample rows
    df = load_hourly(["ts", "sym", "cell"], "labels_h").filter(pl.col("cell") == 9)
    cell_rows = []
    frames: dict[str, pl.DataFrame] = {}
    for i in rng.choice(df.height, 10, replace=False):
        r = df.row(int(i), named=True)
        sym = syms_is[int(r["sym"])]
        if sym not in frames:
            frames[sym] = label(market_frame(sym, "1h", AS_OF, funding=False, oi=False), 1.0).select("event_ts", "cell")
        f = frames[sym].with_columns(pl.col("event_ts").dt.epoch("us").alias("t"))
        c = f.filter(pl.col("t") == int(r["ts"]) - HOUR)["cell"]
        got = c[0] if c.len() else None
        cell_rows.append({"symbol": sym, "bar": str(datetime.fromtimestamp((int(r["ts"]) - HOUR) / 1e6, UTC)), "lake_cell": got,
                          "ok": bool(got is not None and str(got).startswith("R9"))})
    out["cells"] = {"n": len(cell_rows), "n_ok": sum(x["ok"] for x in cell_rows), "rows": cell_rows}

    # (a3) level prices: 10 rnd_up and 10 pdh (levels_h) recomputed from lake bars
    lv = pl.concat([pl.read_parquet(p, columns=["ts", "sym", "rnd_up_d", "pdh_d"]) for p in sorted(C.sub("levels_h").glob("*.parquet"))])
    lab = load_hourly(["ts", "sym", "s", "lf1", "lf4", "lf24"], "labels_h")
    j = lv.join(lab, on=["ts", "sym"], how="inner").filter(pl.col("pdh_d").is_not_nan() & pl.col("rnd_up_d").is_not_nan())
    lev_rows = []
    for i in rng.choice(j.height, 10, replace=False):
        r = j.row(int(i), named=True)
        sym = syms_is[int(r["sym"])]
        b = bars(sym)
        t = int(r["ts"])
        c0 = float(np.log(b.filter(pl.col("t") == t - HOUR)["close"][0]))
        s1 = float(TG.sig_cols(pl.DataFrame({k: [r[k]] for k in ("s", "lf1", "lf4", "lf24")}))[1][0])
        P0 = np.exp(c0)
        q = 10.0 ** (np.floor(np.log10(P0)) - 1)
        up = np.ceil(P0 / q) * q
        up = up + q if np.isclose(up, P0, rtol=1e-12, atol=0) else up
        day0 = (t // HOUR) // 24 * 24 * HOUR - 24 * HOUR
        dh = float(b.filter((pl.col("t") >= day0) & (pl.col("t") < day0 + 24 * HOUR))["high"].max())
        rnd_cached = float(np.exp(c0 + r["rnd_up_d"] * s1))
        pdh_cached = float(np.exp(c0 + r["pdh_d"] * s1))
        lev_rows.append({"symbol": sym, "t": str(datetime.fromtimestamp(t / 1e6, UTC)), "rnd_up": up, "rnd_cached": rnd_cached,
                         "pdh": dh, "pdh_cached": pdh_cached,
                         "ok_rnd": bool(abs(rnd_cached / up - 1) < 5e-6), "ok_pdh": bool(abs(pdh_cached / dh - 1) < 5e-6)})
    out["levels"] = {"n": 2 * len(lev_rows), "n_ok": sum(x["ok_rnd"] + x["ok_pdh"] for x in lev_rows), "rows": lev_rows,
                     "note": "levels store float32 distances in sig_1 units: relative tolerance 5e-6 on the price"}

    # (a4) stress shock_regime trade entries = lake 1h close of the decision bar
    tr = pl.read_parquet(OUT / "ws01_11_trades.parquet").filter(pl.col("entry_ts") >= datetime(2026, 11, 27, tzinfo=UTC))
    tr_rows = []
    for i in rng.choice(tr.height, 10, replace=False):
        r = tr.row(int(i), named=True)
        b = bars(r["symbol"])
        e_us = int(r["entry_ts"].timestamp() * 1e6)
        c = b.filter(pl.col("t") == e_us - HOUR)
        px = float(c["close"][0]) if c.height else float("nan")
        tr_rows.append({"symbol": r["symbol"], "entry_ts": str(r["entry_ts"]), "entry": float(r["entry"]), "lake_close": px,
                        "ok": bool(abs(px / float(r["entry"]) - 1) < 1e-9)})
    out["stress_entries"] = {"n": len(tr_rows), "n_ok": sum(x["ok"] for x in tr_rows), "rows": tr_rows}

    # (b) label row counts vs the cached FPT arrays
    n_is = load_hourly(["ts"], "labels_h").height
    n_ho = load_hourly(["ts"], "labels_ho").height
    ais = np.load(C.sub("cache") / "data_is.npz", mmap_mode="r")["ts"].shape[0]
    aho = np.load(C.sub("cache") / "data_ho.npz", mmap_mode="r")["ts"].shape[0]
    out["counts"] = {"labels_h": n_is, "data_is": int(ais), "labels_ho": n_ho, "data_ho": int(aho), "ok": n_is == ais and n_ho == aho}
    out["pass"] = all(out[k]["n_ok"] == out[k]["n"] for k in ("labels", "cells", "levels", "stress_entries")) and out["counts"]["ok"]
    save_json("d0_pit.json", out)
    return out


def glmh() -> dict:
    """(c) refit GLM-H on FPT fold 0 exactly as fpt.s12.stageA_base and compare with the cached out-of-fold probabilities."""
    from ai_trader.research.fpt import s12

    d = s12.build_data("is")
    sub = s12.subsample(len(d["ts"]))
    k, fit, val, test = s12.folds(d["ts"])[0]
    m = s12.fit_glm_h(d, fit & sub, val & sub)
    ti = np.flatnonzero(test)
    P = s12.pred_glm_h(m, d, ti)
    oof = np.load(s12.cache("stageA", "glm_h") / "oof.npy", mmap_mode="r")[ti].astype(np.float32)
    P16 = P.astype(np.float16).astype(np.float32)
    res = {"fold": int(k), "n_test": int(len(ti)), "nu": float(m["nu"]), "epochs": int(m["epochs"]),
           "max_abs_diff": float(np.abs(P - oof).max()), "max_abs_diff_f16": float(np.abs(P16 - oof).max()),
           "share_exact_f16": float((P16 == oof).mean()), "mean_abs_diff": float(np.abs(P - oof).mean()),
           "note": "oof.npy is stored as float16 (resolution about 5e-4 near 0.5)"}
    res["pass"] = res["max_abs_diff_f16"] <= 1e-3
    save_json("d0_glmh.json", res)
    return res


if __name__ == "__main__":
    import json

    cmd = sys.argv[1] if len(sys.argv) > 1 else "pit"
    print(json.dumps(pit() if cmd == "pit" else glmh(), indent=1, default=str)[:6000])
