"""D-LEADS1-0 (i)-(iv): reproduce one published number of every shared module before reuse (META2 rule 5), and build
the frozen objects of the later reads H-LEADS1-RTYL and H-LEADS1-SP1L from data that end before their windows.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name leads1_repro -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads1.repro xmac
    ... -m ai_trader.research.leads1.repro surf

(i) COTRISK: cotrisk.v11.cotr2 on the saved V11 Monday-state panel -> H-COTR-2 IS stretch -0.0104, DK t -8.85.
(ii) XMACRO: xmac3 origin table at 168 h -> the indicator robustness slope t (IS 2.27, HO 2.55).
(iii) XMACRO: xmac1 for RTY -> H-XMAC-1RTY IS mean d -0.0194; then the frozen RTY fit (Monday <= 2026-12-21).
(iv) SURF: surf.run.forecasts at h = 1 -> H-SURF-1a IS +0.0090 (t 1.80); the frozen 1d parameters.
"""

from __future__ import annotations

import gc
import json
import sys

import numpy as np
import pandas as pd

from ai_trader.research.leads1 import common as L

PUBLISHED = {"cotr2_beta": -0.0104, "cotr2_t": -8.85, "xmac4_ind_t_is": 2.27, "xmac4_ind_t_ho": 2.55,
             "xmac1rty_d_is": -0.0194, "surf1a_is_mean": 0.0090, "surf1a_is_t": 1.80}
TOL = {"cotr2_beta": 0.0005, "cotr2_t": 0.05, "xmac4_ind_t_is": 0.02, "xmac4_ind_t_ho": 0.02, "xmac1rty_d_is": 0.0005,
       "surf1a_is_mean": 0.0005, "surf1a_is_t": 0.02}


def check(key: str, val: float) -> dict:
    return {"published": PUBLISHED[key], "reproduced": float(val), "abs_diff": abs(float(val) - PUBLISHED[key]),
            "pass": bool(abs(float(val) - PUBLISHED[key]) <= TOL[key])}


def cotr2_repro() -> dict:
    from ai_trader.research.cotrisk import v11

    P = pd.read_parquet(L.ROOT / "data" / "research" / "cotrisk" / "v11_states.parquet")
    r = v11.cotr2(P)
    return {"beta": check("cotr2_beta", r["IS"]["beta"]["stretch"]), "t": check("cotr2_t", r["IS"]["t_dk"]["stretch"]),
            "n": r["IS"]["n"], "markets": r["IS"]["markets"]}


def xmac_repro() -> dict:
    from ai_trader.research.xmacro import common as XC
    from ai_trader.research.xmacro import data as XD
    from ai_trader.research.xmacro import xmac1, xmac3

    lk = XD.lake()
    grids = {s: XD.grid_1h(s, lk) for s in ("BTCUSDT", "ETHUSDT")}
    dvols = {a: XD.load_dvol(a, lk) for a in ("BTC", "ETH")}
    vix, vix9, vix3m = XD.load_vix("VIX"), XD.load_vix("VIX9D"), XD.load_vix("VIX3M")
    es = XD.load_daily("ES")
    st = xmac3.us_close_stamps(vix, vix9, vix3m, es)
    t168 = xmac3.origin_table(st, grids, dvols, 168)
    t168["inv"] = (t168["ts"] > 0).astype(float).where(t168["ts"].notna())
    ind = {seg: XC.dk_slope(t168[t168["seg"] == seg], "y", xmac3.HAR, "inv", "asset", "S", 7) for seg in ("llm_in_sample", "clean_holdout")}
    out = {"xmac4_indicator": {"IS": check("xmac4_ind_t_is", ind["llm_in_sample"]["t"]), "HO": check("xmac4_ind_t_ho", ind["clean_holdout"]["t"]),
                               "slope_is": ind["llm_in_sample"]["slope"], "slope_ho": ind["clean_holdout"]["slope"]}}
    del t168
    gc.collect()
    # (iii) RTY arm and the frozen RTY fit
    fr = pd.date_range("2020-03-27", "2026-12-25", freq="W-FRI")
    cw = xmac1.crypto_weekends(fr, grids)
    tab = xmac1.weekend_table("RTY", cw, vix9, vix)
    P = xmac1.forecasts(tab)
    r = xmac1.dm_block(P, ["RTY"], "A", "B")
    out["xmac1_rty"] = {"IS": check("xmac1rty_d_is", r["llm_in_sample"]["mean_d"]), "IS_t": r["llm_in_sample"].get("t"),
                        "IS_n": r["llm_in_sample"].get("n"), "HO_mean_d": r["clean_holdout"].get("mean_d")}
    if out["xmac1_rty"]["IS"]["pass"]:
        out["frozen_rty"] = frozen_rty(tab)
    return out


def frozen_rty(tab: pd.DataFrame, last_monday: str = "2026-12-21") -> dict:
    """xmac1.frozen_fit's rule applied to RTY: OLS of models B and A with Duan smearing on all eligible weekends with
    Monday <= last_monday."""
    from ai_trader.research.xmacro import common as XC
    from ai_trader.research.xmacro import xmac1

    t = tab[(tab["m"] <= pd.Timestamp(last_monday))].dropna(subset=xmac1.CTRL + ["lcw", "y"])
    o = {"n": int(len(t)), "first_monday": str(t["m"].min().date()), "last_monday": str(t["m"].max().date())}
    for mname in ("B", "A"):
        cols = xmac1.MODELS[mname]
        X = np.column_stack([np.ones(len(t))] + [t[c].to_numpy(dtype=float) for c in cols])
        b, e = XC.ols(X, t["y"].to_numpy(dtype=float))
        o[mname] = {"cols": ["const"] + cols, "b": [float(x) for x in b], "smear": float(np.mean(np.exp(e)))}
    doc = {"id": "H-LEADS1-RTYL", "registered": L.REGISTERED,
           "rule": "xmacro.xmac1.frozen_fit rule for RTY: OLS of models B and A on all eligible RTY weekends with Monday <= 2026-12-21",
           "window": "48 hourly returns, close Fri 21:00 UTC -> close Sun 21:00 UTC, BTCUSDT + ETHUSDT Bybit last 1h",
           "data": "data/research/cotx/raw/RTY_F.parquet (xmacro.data.load_daily cleaning), VIX9D data/raw/ext", "fit": {"RTY": o}}
    with open(L.guard(L.REPORT_DIR / "frozen_rty.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1)
    return o


def surf_repro() -> dict:
    import polars as pl

    from ai_trader.research.surf import data as sd
    from ai_trader.research.surf import density as dn
    from ai_trader.research.surf import run as sr
    from ai_trader.storage.lake import Lake

    lake = Lake()
    frames, params = {}, {}
    for x in sd.ASSETS:
        df = sd.origins(lake, x)
        d = sr.cols(df)
        F, diag = dn.rnd_batch(d["iv_atm_7"], d["iv_rr25_7"], d["iv_bf25_7"])
        f, p = sr.forecasts(df, 1, F, diag)
        frames[x] = f.select("o", "seg", "ok", "y", "ls_HAR-t", "ls_RND*", "ls_MIX")
        params[x] = p
        del F, diag, df, f
        gc.collect()
    t1a = sr.seg_test(frames, "ls_RND*", "ls_HAR-t", 1)
    mix = sr.seg_test(frames, "ls_MIX", "ls_HAR-t", 1)
    out = {"surf1a": {"IS_mean": check("surf1a_is_mean", t1a["is"]["mean"]), "IS_t": check("surf1a_is_t", t1a["is"]["t"]),
                      "HO_mean": t1a["ho"]["mean"]},
           "mix_vs_har_1d_reread": {"IS": {k: t1a_v for k, t1a_v in mix["is"].items() if k in ("mean", "t", "n")},
                                    "HO": {k: v for k, v in mix["ho"].items() if k in ("mean", "t", "n")}},
           "last_origin": {x: str(pl.from_epoch(pl.Series([int(frames[x]["o"].max())]), time_unit="ms")[0]) for x in frames}}
    if out["surf1a"]["IS_mean"]["pass"] and out["surf1a"]["IS_t"]["pass"]:
        doc = {"id": "H-LEADS1-SP1L", "registered": L.REGISTERED,
               "rule": "surf.run.forecasts(h = 1): HAR-t (beta, s2, c, nu) and RND* kappa fitted on SURF's fit window (outcomes ending <= 2024-01-01); MIX = 0.5 RND* + 0.5 HAR-t",
               "params": {x: {"HAR-t": params[x]["HAR-t"], "RND*": params[x]["RND*"], "n_fit": params[x]["n_fit"]} for x in params}}
        with open(L.guard(L.REPORT_DIR / "frozen_surf1d.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(doc, f, indent=1)
        out["frozen_surf1d"] = doc["params"]
    return out


def main(argv=None) -> None:
    what = (argv or sys.argv[1:] or ["xmac"])[0]
    if what == "xmac":
        res = {"cotr2": cotr2_repro()}
        print("cotr2", res["cotr2"], flush=True)
        res.update(xmac_repro())
        L.write_json("repro_xmac.json", res)
    elif what == "surf":
        res = surf_repro()
        L.write_json("repro_surf.json", res)
    else:
        raise SystemExit(f"unknown stage {what}")
    print(json.dumps(L.jsonable({k: v for k, v in res.items() if not k.startswith("frozen")}), indent=1, default=str))


if __name__ == "__main__":
    main()
