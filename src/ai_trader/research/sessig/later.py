"""IP-1 later read TRT-TFSESS-L (registered with block SESSIG before 2027-01-01 00:00 UTC; frozen code): is each stock /
ETF perp's cash-hour variance ratio its own, from Nov-Dec 2026 to Jan-Feb 2027?

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.sessig.later run

Base: per-symbol L_cash = ln(sum r^2 / sum sigma^2) over us_cash 1h LAST bars (session of the bar midpoint, the house 1h
sigma known at the bar open; sessig.data.panel_1h) with bar opens in [2026-11-05, 2026-12-29), read at the premise data cut
(event_ts < 2026-12-29 00:00, known at 01:00). Target: the same statistic over bar opens in [2027-01-01, 2027-03-01) from
lake bars known at 2027-03-01 01:00 UTC (house sigma on the symbol's full history; sessions with the 2027 NYSE closures
01-01, 01-18, 02-15). Symbols: stock / ETF perps (SPYUSDT excluded) with >= 15 cash days in each window. Statistic and rule
as TRT-TFSESS (stats.spearman_trait): supports iff p_perm < 0.05, rho >= 0.5 and Fisher lb90 > 0.3; contradicts iff the
Fisher one-sided p of rho < 0.3 is < 0.05; else inconclusive (also if fewer than 8 symbols qualify). Refuses before
2027-03-02, or when a pinned source changed (PINS; --allow-changed records the change)."""

from __future__ import annotations

import hashlib
import inspect
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

BASE = (C.TRT_A[0], C.END)
TARGET = (C.ms(2027, 1, 1), C.ms(2027, 3, 1))
TARGET_READ_AS_OF = C.ms(2027, 3, 1, 1)
READ_FROM = C.ms(2027, 3, 2)
MIN_DAYS = 15
MIN_SYMBOLS = 8


def _pinned() -> dict[str, str]:
    from ai_trader.research.janrep import common as JC
    from ai_trader.research.tfrisk import dchecks as TDC

    fns = {"sessig.data.panel_1h": DA.panel_1h, "sessig.data._lake": DA._lake, "sessig.data._house": DA._house,
           "sessig.stats.spearman_trait": ST.spearman_trait, "sessig.stats.log_ratio": ST.log_ratio, "sessig.later.per_symbol": per_symbol,
           "janrep.common.session_of": JC.session_of, "tfrisk.dchecks.house_sigma_series": TDC.house_sigma_series,
           "tfrisk.dchecks.robust_bc": TDC.robust_bc, "tfrisk.dchecks.lake_bars": TDC.lake_bars, "tfrisk.dchecks.burn_days_for": TDC.burn_days_for}
    return {k: hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for k, f in fns.items()}


def per_symbol(p: pl.DataFrame, lo: int, hi: int) -> dict:
    g = p.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi) & (pl.col("ses_mid") == "us_cash") & pl.col("sig").is_finite())
    if g.height == 0:
        return {"L": None, "days": 0, "bars": 0}
    r = np.log(g["close"].to_numpy() / g["open"].to_numpy())
    return {"L": ST.log_ratio(r, g["sig"].to_numpy()), "days": int(g["day"].n_unique()), "bars": g.height}


def run(now_ms: int | None = None, allow_changed: bool = False) -> dict:
    import json

    now_ms = now_ms or int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < READ_FROM:
        raise SystemExit("TRT-TFSESS-L reads on or after 2027-03-02")
    pins = json.loads((C.HERE / "pins.json").read_text(encoding="utf-8"))
    now = _pinned()
    changed = {k: (v, now.get(k)) for k, v in pins.items() if now.get(k) != v}
    if changed and not allow_changed:
        raise SystemExit(f"TRT-TFSESS-L: pinned sources changed: {sorted(changed)}")
    tf = C.tradfi_types(TARGET_READ_AS_OF)
    syms = [s for s in sorted(tf) if C.arm_of(s, tf) == "stock_etf"]
    rows = {}
    for s in syms:
        pb = DA.panel_1h(s, read_as_of=C.READ_AS_OF, end=C.END, mark=False)
        if pb.height == 0:
            continue
        b = per_symbol(pb, *BASE)
        if b["days"] < MIN_DAYS:
            continue
        pt = DA.panel_1h(s, read_as_of=TARGET_READ_AS_OF, end=TARGET[1], mark=False)
        t = per_symbol(pt, *TARGET) if pt.height else {"L": None, "days": 0, "bars": 0}
        rows[s] = {"base": b, "target": t}
    q = [s for s, v in rows.items() if v["target"]["days"] >= MIN_DAYS and v["base"]["L"] is not None and v["target"]["L"] is not None]
    res = ST.spearman_trait(np.array([rows[s]["base"]["L"] for s in q]), np.array([rows[s]["target"]["L"] for s in q])) if len(q) >= 4 else {"n": len(q), "pass": False, "contra": False}
    verdict = "inconclusive" if len(q) < MIN_SYMBOLS else ("supports" if res["pass"] else ("contradicts" if res["contra"] else "inconclusive"))
    out = {"symbols": q, "rows": rows, "result": res, "verdict": verdict, "pins_changed": changed}
    C.save("later_trt_tfsess_l.json", out)
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        print(run(allow_changed="--allow-changed" in sys.argv)["verdict"])
    elif sys.argv[1:2] == ["pins"]:
        import json

        p = C.HERE / "pins.json"
        p.write_text(json.dumps(_pinned(), indent=1) + "\n", encoding="utf-8", newline="\n")
        print(p)
