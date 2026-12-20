"""VOLX build: one row per (cell, entry) with prices, forecasts, realised vol and the hedged straddle P&L (long and short,
hedge every 4h / 24h). Writes data/research/volx/trades.parquet, marks.parquet (daily marks for the stream) and
half_model.json. Research / paper only.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.volx_build
"""

from __future__ import annotations

import json
import sys
import time
from datetime import timedelta

import numpy as np
import polars as pl

from ai_trader.research import volx_core as C
from ai_trader.research import volx_data as D

HEDGES = (4, 24)


def build() -> dict:
    D.OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    model = D.fit_half_model()
    (D.OUT / "half_model.json").write_text(json.dumps(model, indent=1))
    print("half model", model, flush=True)
    L = D.lake()
    rows, marks = [], []
    info = {"half_model": model}
    for coin, sym in D.SYMS.items():
        G = D.grid(sym)
        fc = {"1d": D.forecast_1d(sym), "7d": D.forecast_7d(G)}
        rv = {t: D.realised(G, t) for t in D.TENORS}
        del G
        b = D.perp_1h(sym, L)
        ms, op = b["ms"].to_numpy(), b["open"].to_numpy()
        fu = D.funding(sym, L)
        f_ms, f_rate = fu["ms"].to_numpy(), fu["rate"].to_numpy().astype(float)
        svi = D.svi_atm7(coin, L)
        last = (D.AS_OF - timedelta(days=8)).date()
        for tenor, tdays in D.TENORS.items():
            if (coin, tenor) not in D.CELLS:
                continue
            srcs = ["main"] + (["svi_sens"] if (coin, tenor) == ("BTC", "7d") else [])
            cnt = {"entries": 0, "no_price": 0, "no_fc": 0, "no_rv": 0, "no_path": 0, "ok": 0, "svi_fallback": 0}
            for E in D.entry_dates(tenor, last):
                cnt["entries"] += 1
                X = E + timedelta(days=tdays)
                t0 = D.ms_of(E)
                S = C.perp_path(ms, op, t0, tdays)
                for src in srcs:
                    e = None
                    if coin == "BTC" and src == "main":
                        e = D.print_entry(E, X)
                        if e is None and tenor == "7d" and E in svi and S is not None:
                            e = D.svi_entry(float(S[0]), svi[E], tdays, model)
                            e["src"] = "svi_fallback"
                            cnt["svi_fallback"] += 1
                    elif E in svi and S is not None:
                        e = D.svi_entry(float(S[0]), svi[E], tdays, model)
                    if e is None:
                        cnt["no_price"] += src == "main"
                        continue
                    f = fc[tenor].get(E)
                    r = rv[tenor].get(E)
                    if S is None:
                        cnt["no_path"] += src == "main"
                        continue
                    if f is None:
                        cnt["no_fc"] += src == "main"
                        continue
                    if r is None:
                        cnt["no_rv"] += src == "main"
                        continue
                    base = {"coin": coin, "tenor": tenor, "src_set": src, "entry": E, "expiry": X, "segment": D.segment(E),
                            "S0": e["S0"], "K": e["K"], "iv": e["iv"], "price_src": e["src"], "hour": e["hour"],
                            "mid": e["mid_C"] + e["mid_P"], "half": e["half_C"] + e["half_P"],
                            "rvhat": D.ann_vol(f, tdays), "rvreal": D.ann_vol(r, tdays)}
                    for hh in HEDGES:
                        if tenor == "1d" and hh == 24:
                            every = 24
                        else:
                            every = hh
                        p = C.straddle_pnl(e, S, t0, f_ms, f_rate, tdays, every)
                        rows.append({**base, "hedge": f"{hh}h", "long_usd": p["long"], "short_usd": p["short"],
                                     "long_pct": p["long"] / e["S0"] * 100, "short_pct": p["short"] / e["S0"] * 100,
                                     "S_T": p["S_T"], "payoff": p["payoff"], "deliv": p["deliv"], "fee_long": p["fee_long"],
                                     "fee_short": p["fee_short"], "hedge_pnl_long": p["hedge_pnl_long"], "hedge_cost": p["hedge_cost"],
                                     "funding_long": p["funding_long"], "max_abs_move": p["max_abs_move"]})
                        for j, (ml, msh) in enumerate(zip(p["marks_long"], p["marks_short"], strict=True)):
                            marks.append({"coin": coin, "tenor": tenor, "src_set": src, "entry": E, "hedge": f"{hh}h",
                                          "day": E + timedelta(days=j + 1), "long_pct": ml / e["S0"] * 100, "short_pct": msh / e["S0"] * 100})
                    if src == "main":
                        cnt["ok"] += 1
            info[f"{coin}_{tenor}"] = cnt
            print(coin, tenor, cnt, f"{time.time() - t_start:.0f}s", flush=True)
    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_parquet(D.OUT / "trades.parquet")
    pl.DataFrame(marks).write_parquet(D.OUT / "marks.parquet")
    info["rows"] = t.height
    (D.OUT / "build_info.json").write_text(json.dumps(info, indent=1, default=str))
    return info


def main(argv: list[str] | None = None) -> int:
    print(json.dumps(build(), default=str)[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
