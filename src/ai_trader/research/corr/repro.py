"""D-CORR-0: reproductions and point-in-time checks before any CORR number is used (block CORR, bbbbc9e).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name corr -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.corr.repro    -> data/research/corr/repro.json
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ai_trader.research.corr import common as C


def check_v1c() -> dict:
    from ai_trader.research.sqzh import common as SQ
    from ai_trader.research.volmon import sizing as Z

    W, V, meta, comp = SQ.load_base()
    v = comp["v1c"]
    is_ = v.loc[SQ.IS0:SQ.CUT - pd.Timedelta(days=1)].fillna(0).to_numpy()
    ho = v.loc[SQ.CUT:SQ.END].fillna(0).to_numpy()
    out = {"reconcile_maxabs": comp.attrs["reconcile"], "sharpe_is": Z.sharpe(is_), "sharpe_ho": Z.sharpe(ho),
           "es5_is_bp": 1e4 * Z.es(is_), "es5_ho_bp": 1e4 * Z.es(ho)}
    out["pass"] = bool(out["reconcile_maxabs"] < 1e-10 and abs(out["sharpe_is"] - 1.396) < 5e-4 and abs(out["sharpe_ho"] - 1.428) < 5e-4)
    return out


def check_panel() -> dict:
    from ai_trader.research.corr import corr1 as K

    P, _ = K.load()
    syms = [str(s) for s in P["syms"]]
    p = pd.read_parquet(C.ROOT / "data" / "research" / "trendx" / "daily_panel.parquet", columns=["sym", "ts", "cts", "c"])
    out = {}
    for s in ("BTCUSDT", "ETHUSDT"):
        q = p[p["sym"] == s]
        rows = ((q["cts"].to_numpy() - int(P["G"][0])) // C.HOUR_MS - 1).astype(np.int64)   # bar closing at cts
        ok = (rows >= 0) & (rows < len(P["G"]))
        lake = P["CL"][rows[ok], syms.index(s)]
        pc = q["c"].to_numpy()[ok]
        m = np.isfinite(lake) & np.isfinite(pc)
        rel = np.abs(pc[m] / lake[m] - 1)
        out[s] = {"n": int(m.sum()), "max_rel": float(rel.max()), "p99_rel": float(np.quantile(rel, 0.99)), "n_rel_gt_1e-6": int((rel > 1e-6).sum())}
    out["pass"] = bool(all(out[s]["max_rel"] < 1e-6 for s in ("BTCUSDT", "ETHUSDT")))
    return out


def check_pit(n: int = 12) -> dict:
    """Recompute DVOL, BTC OI and the last usable BTC close at random origins with Lake.read_asof(as_of = origin) and compare
    with the panel's as-of arrays."""
    from ai_trader.research.corr import corr1 as K
    from ai_trader.storage.lake import Lake

    P, O = K.load()
    syms = [str(s) for s in P["syms"]]
    b = syms.index("BTCUSDT")
    lk = Lake()
    rng = np.random.default_rng(C.SEED)
    days = O.index[(O.index >= C.EVAL0)]
    pick = sorted(rng.choice(len(days), n, replace=False))
    rows, bad = [], 0
    for k in pick:
        d = days[k]
        asof = d.tz_localize("UTC").to_pydatetime()
        i_d = K.grid_row(P, d)
        dv = lk.read_asof("alt_series", asof, filters={"source": "deribit", "series_id": "dvol_close", "entity": "BTC"}, start=(d - pd.Timedelta(days=3)).tz_localize("UTC").to_pydatetime())
        oi = lk.read_asof("open_interest", asof, symbols=["BTCUSDT"], filters={"venue": "bybit", "interval": "4h"}, start=(d - pd.Timedelta(days=3)).tz_localize("UTC").to_pydatetime())
        br = lk.bars("BTCUSDT", "1h", asof, start=(d - pd.Timedelta(days=2)).tz_localize("UTC").to_pydatetime())
        r = {"origin": str(d.date()),
             "dvol_lake": float(dv.sort("event_ts")["value"][-1]), "dvol_panel": float(P["DV"][i_d - 1]),
             "oi_lake": float(oi.sort("event_ts")["open_interest"][-1]), "oi_panel": float(P["OI"][i_d - 1, b]),
             "close_lake": float(br.sort("event_ts")["close"][-1]), "close_panel": float(P["CL"][i_d - 2, b]),
             "max_known_le_origin": bool(max(dv["known_ts"].max(), oi["known_ts"].max(), br["known_ts"].max()).replace(tzinfo=None) <= d.to_pydatetime())}
        ok = (abs(r["dvol_lake"] - r["dvol_panel"]) < 1e-9 and abs(r["oi_lake"] - r["oi_panel"]) < 1e-6 and abs(r["close_lake"] - r["close_panel"]) < 1e-9
              and r["max_known_le_origin"])
        bad += int(not ok)
        r["ok"] = bool(ok)
        rows.append(r)
    return {"rows": rows, "n_bad": bad, "pass": bad == 0}


def check_sleeves() -> dict:
    from ai_trader.research.corr import corr4 as K4

    _, chk = K4.load_sleeves()
    return {**chk, "pass": bool(chk["sum_vs_V0_maxabs"] < 1e-9)}


def run() -> dict:
    res = {"a_v1c": check_v1c(), "b_panel": check_panel(), "c_pit": check_pit(), "d_sleeves": check_sleeves(), "built": datetime.now(UTC).isoformat()}
    C.guard(C.OUT / "repro.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def main(argv=None) -> int:
    r = run()
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in r.items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
