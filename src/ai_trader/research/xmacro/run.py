"""XMACRO runner: D-XMAC-0 first (a failed check stops the claims that depend on it), then XMAC-1, -2, -3/3e/4/4d/6, -7;
multiple testing at the ledger N; writes data/research/xmacro/results.json and the H-XMAC-1L frozen object.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name xmacro_run -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.xmacro.run
"""

from __future__ import annotations

import gc
import json
from datetime import datetime, timezone

from ai_trader.research import ledger
from ai_trader.research.xmacro import common as C
from ai_trader.research.xmacro import data as D
from ai_trader.research.xmacro import repro, xmac1, xmac2, xmac3


def verdicts(res: dict) -> dict:
    v = {}
    for k in ("H-XMAC-1", "H-XMAC-1r", "H-XMAC-1ES", "H-XMAC-1NQ", "H-XMAC-1YM", "H-XMAC-1RTY", "H-XMAC-2", "H-XMAC-3",
              "H-XMAC-3e", "H-XMAC-4d", "H-XMAC-6", "H-XMAC-7"):
        if k in res:
            v[k] = xmac1.verdicts_dm(res[k])
    for k in ("H-XMAC-1s", "H-XMAC-4"):
        if k in res:
            v[k] = xmac1.verdicts_slope(res[k])
    return v


def registered_p(res: dict, k: str, seg: str = "llm_in_sample") -> float | None:
    r = res[k][seg]
    return r.get("p_gt") if k in ("H-XMAC-1s", "H-XMAC-4") else r.get("p_lt")


def main() -> dict:
    t0 = datetime.now(timezone.utc)
    lk = D.lake()
    grids = {s: D.grid_1h(s, lk) for s in ("BTCUSDT", "ETHUSDT")}
    dvols = {a: D.load_dvol(a, lk) for a in ("BTC", "ETH")}
    nfci = D.nfci_changes(D.nfci_rows("NFCI"))
    vix, vix9, vix3m = D.load_vix("VIX"), D.load_vix("VIX9D"), D.load_vix("VIX3M")
    fr, cls = xmac2.futures_panel()
    res = {"ts": t0.isoformat(timespec="seconds"), "as_of": D.AS_OF.isoformat()}
    res["D-XMAC-0"] = repro.run(grids, dvols, nfci, fr)
    ok_lake = res["D-XMAC-0"]["c_lake"]["summary"]["pass"]
    ok_volmon = res["D-XMAC-0"]["d_volmon"]["pass"]
    res["nfci_coverage"] = {"vintages": int(len(nfci)), "first_K": str(nfci["K"].min()), "last_K": str(nfci["K"].max()),
                            "gap_days_counts": nfci["gap_days"].value_counts().to_dict()}
    if not ok_lake:
        res["stopped"] = "D-XMAC-0 (c) failed: every claim stopped"
        return res
    r1 = xmac1.run(grids, vix9, vix)
    tabs = r1.pop("_tables")
    r1.pop("_P")
    res.update(r1)
    res["frozen_xmac1"] = xmac1.frozen_fit(tabs)
    gc.collect()
    es = D.load_daily("ES")
    r3 = xmac3.run(grids, dvols, vix, vix9, vix3m, es, nfci)
    r3.pop("_tables")
    res.update(r3)
    gc.collect()
    if ok_volmon:
        res.update(xmac2.run(fr, cls, nfci))
    else:
        res["H-XMAC-2_stopped"] = "D-XMAC-0 (d) failed"
    res.update(xmac2.run7())
    res["verdicts"] = verdicts(res)
    # multiple testing: Holm / BH over the block's IS p; Sidak at the ledger N (before any XMACRO row exists)
    n_fc = ledger.n_trials("FORECAST")
    p_is = {k: registered_p(res, k) for k in C.VERDICT_IDS if k in res and registered_p(res, k) is not None}
    res["multiple_testing"] = {"n_trials_forecast": n_fc, "p_is": p_is, "holm": C.holm(p_is), "bh": C.bh(p_is),
                               "sidak_ledger": {k: C.sidak(p, n_fc) for k, p in p_is.items()},
                               "p_ho": {k: registered_p(res, k, "clean_holdout") for k in p_is}}
    res["elapsed_s"] = (datetime.now(timezone.utc) - t0).total_seconds()
    C.OUT.mkdir(parents=True, exist_ok=True)
    with open(C.guard(C.OUT / "results.json"), "w", encoding="utf-8") as f:
        json.dump(C.jsonable(res), f, indent=1, default=str)
    with open(C.guard(C.REPORT_DIR / "frozen_xmac1.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"id": "H-XMAC-1L", "registered": "9727ced", "rule": "per index OLS of models B and A on all eligible weekends with Monday <= 2026-12-21 (block XMACRO)",
                   "window": "48 hourly returns, close Fri 21:00 UTC -> close Sun 21:00 UTC, BTCUSDT + ETHUSDT Bybit last 1h",
                   "fit": res["frozen_xmac1"]}, f, indent=1)
    return res


if __name__ == "__main__":
    out = main()
    print(json.dumps(C.jsonable({k: out.get(k) for k in ("verdicts", "multiple_testing", "elapsed_s", "stopped")}), indent=1, default=str))
