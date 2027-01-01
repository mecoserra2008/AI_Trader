"""D-KNOWNTS-RERUN: DBTFUND's frozen tests (REP-FCAP-DBT, REP-FREAD-DBT; AS_OF 2026-12-30 00:00) under views B, W, D.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name knowts --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dchk19b.run_dbtfund

Per view: the wrapped lake read dbtfund.data.funding_1h -> dbtfund.common.build_f8 -> dbtfund.data.write_inputs into
data/research/dchk19b/dbt/<view>/in/ (B is checked equal to the frozen inputs), then dbtfund.run.fcap and dbtfund.run.fread
unchanged, with: dbtfund.common.guard redirected to data/research/dchk19b/dbt/<view>/ (every write of the frozen code lands
there), data.IN_FUND / IN_BARS and fcap_panel's default input folders pointed at the view's inputs, and
run.inputs_unchanged bypassed (it refuses any input that differs from the premise's, by design). The gate (premise.json) is
still read. Output: data/research/dchk19b/dbtfund.json.
"""

from __future__ import annotations

import gc
import json
import time

import numpy as np

from . import common as C
from . import wrap as Wr

DBT = C.ROOT / "data" / "research" / "dbtfund"


def run() -> dict:
    import polars as pl

    from ai_trader.research.dbtfund import common as DC
    from ai_trader.research.dbtfund import data as D
    from ai_trader.research.dbtfund import run as R

    Wr.install()
    frozen_in = {e: pl.read_parquet(DBT / "in" / "funding" / f"{e}.parquet") for e in DC.ENTS}
    keep = {"guard": DC.guard, "IN_FUND": D.IN_FUND, "IN_BARS": D.IN_BARS, "defaults": D.fcap_panel.__defaults__, "iu": R.inputs_unchanged}
    out = {"as_of": DC.AS_OF, "t_end": DC.T_END, "views": {}, "counts": {}, "secs": {}, "inputs": {}}
    try:
        for mode in C.MODES:
            t0 = time.time()
            C.log("dbtfund", mode)
            base = C.OUT / "dbt" / mode
            fund, bars = base / "in" / "funding", base / "in" / "bars"

            def g(p, _base=base):
                p = p if not hasattr(p, "resolve") else p
                s = str(p).replace("\\", "/")
                rel = s.split("/data/research/dbtfund/", 1)[1] if "/data/research/dbtfund/" in s else (
                    s.split(f"/data/research/dchk19b/dbt/{mode}/", 1)[1] if f"/data/research/dchk19b/dbt/{mode}/" in s else p.name)
                return C.guard(_base / rel)

            DC.guard = g
            D.IN_FUND, D.IN_BARS = fund, bars
            D.fcap_panel.__defaults__ = (DC.ENTS, fund, bars)
            R.inputs_unchanged = lambda: {"bypassed_by_dchk19b": True}
            Wr.set_mode(mode, None)
            lk = D.lake()
            info = {}
            for e in DC.ENTS:
                t1, v1 = D.funding_1h(e, lk=lk)
                T, F8, cnt = DC.build_f8(t1, v1, DC.T_END)
                D.write_inputs(e, T, F8, DC.T_END, fund_dir=fund, bars_dir=bars)
                f = frozen_in[e]
                info[e] = {"prints": int(len(t1)), "grid_points": int(len(T)), "dropped_grid": cnt["dropped_grid"],
                           "equal_frozen": bool(f.height == len(T) and np.array_equal(f["ts"].to_numpy(), T) and np.array_equal(f["rate"].to_numpy(), F8)),
                           "ho_grid_points": int(np.sum(T >= DC.CUT)), "live_grid_points": int(np.sum(T >= C.LIVE0))}
            out["inputs"][mode] = info
            del lk
            fc = R.fcap()
            fr = R.fread()
            out["views"][mode] = C.jsonable({"REP-FCAP-DBT": {k: fc[k] for k in ("parts", "segment_verdicts", "verdict", "decisive_p", "decisive_p_analytic", "rows")},
                                             "REP-FREAD-DBT": {k: fr[k] for k in ("counts", "tests", "parts", "segment_verdicts", "verdict", "decisive_p", "decisive_p_analytic")}})
            out["counts"][mode] = Wr.counts()
            Wr.STATE["counts"].clear()
            out["secs"][mode] = round(time.time() - t0, 1)
            gc.collect()
            C.save("dbtfund.json", out)
    finally:
        DC.guard, D.IN_FUND, D.IN_BARS = keep["guard"], keep["IN_FUND"], keep["IN_BARS"]
        D.fcap_panel.__defaults__ = keep["defaults"]
        R.inputs_unchanged = keep["iu"]
    out["frozen"] = {k: json.loads((DBT / f"res_{k}.json").read_text(encoding="utf-8")) for k in ("fcap", "fread")}
    C.save("dbtfund.json", out)
    return out


if __name__ == "__main__":
    run()
