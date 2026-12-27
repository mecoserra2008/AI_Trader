"""SQZH options candidates C1-C3 (block SQZH): weekly BTC call spreads / naked 25-delta calls / ATM straddles, entered
Friday 08:00 UTC, held to expiry, unhedged, marked daily at 00:00 UTC, through the OPTW3 tranche engine (post OPTW3-FIX
code, imported unchanged) and its execution hierarchy. One coin unit per tranche is simulated; the analysis scales each
tranche to the registered budget (debit at mid + entry cost = b of book capital). Also re-creates three stored O9 P1 put
tranches for D-SQZH-0 (c).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name sqzh_opt -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.sqzh.options [build|repro]
      -> data/research/sqzh/opt_BTC_{tr,dl}.parquet, data/research/sqzh/repro_o9.json

data/research/options*, deribit_ticks and data/lake are only read.
"""

from __future__ import annotations

import json
import sys
import time

import polars as pl

from ai_trader.research.optw2 import books as B
from ai_trader.research.optw3 import common as CM
from ai_trader.research.optw3 import sim as SM
from ai_trader.research.sqzh import common as C

TENORS = {35: (35, 28, 49), 63: (63, 49, 84)}
# name -> list of (cp, delta or 'ATM', weight)
STRUCTS = {"CS25_10": (("C", 0.25, 1.0), ("C", 0.10, -1.0)), "CS20_05": (("C", 0.20, 1.0), ("C", 0.05, -1.0)), "C25": (("C", 0.25, 1.0),),
           "STR": (("C", "ATM", 1.0), ("P", "ATM", 1.0))}
TENOR_OF = {"CS25_10": (35, 63), "CS20_05": (35, 63), "C25": (35, 63), "STR": (35,)}


def legs_for(ctx, surf_e: dict, d, e, S0: float, t0: int, spec) -> list[dict]:
    out = []
    for cp, dl, w in spec:
        K = B.strike_atm(ctx, surf_e, d, e, S0, t0) if dl == "ATM" else B.strike_delta(ctx, surf_e, d, e, S0, t0, dl, cp)
        out.append({"cp": cp, "K": K, "e": e, "w": w})
    return out


def build(coin: str = "BTC") -> None:
    t_start = time.time()
    ctx = CM.Ctx3(coin)
    ticks, marks = CM.Ticks(coin), CM.Marks(coin, hours=(7,))
    st = SM.Store()
    for d in CM.fridays(coin):
        t0 = CM.ms_of(d, 8)
        S0 = ctx.S_at(t0)
        surf = ctx.surface_for(d, 8)
        if S0 is None or not surf:
            continue
        for T, (tgt, lo, hi) in TENORS.items():
            e = B.pick_expiry(surf, t0, tgt, lo, hi)
            if e is None or e > CM.LAST_EXPIRY:
                continue
            for name, spec in STRUCTS.items():
                if T not in TENOR_OF[name]:
                    continue
                try:
                    legs = legs_for(ctx, surf[e], d, e, S0, t0, spec)
                    if len(legs) == 2 and legs[0]["cp"] == legs[1]["cp"] and legs[0]["K"] == legs[1]["K"]:
                        r = None
                    else:
                        r = CM.tranche(ctx, ticks, marks, legs, d, 8, lambda lg, S: 1.0, hedge=None, mark_off=0)
                except (ValueError, ZeroDivisionError, KeyError, IndexError) as ex:
                    print(f"skip {d} {name} T{T}: {type(ex).__name__} {ex}", flush=True)
                    r = None
                st.add(r, coin=coin, T=T, struct=name)
        if d.day <= 7 and d.month == 1:
            print(f"{coin} {d} sims {st.sid} {time.time() - t_start:.0f}s", flush=True)
    tr, dl = st.frames()
    C.OUT.mkdir(parents=True, exist_ok=True)
    tr.write_parquet(C.guard(C.OUT / f"opt_{coin}_tr.parquet"), compression="zstd")
    dl.write_parquet(C.guard(C.OUT / f"opt_{coin}_dl.parquet"), compression="zstd")
    print(f"SQZH options done: {st.sid} sims, {time.time() - t_start:.0f}s", flush=True)


def repro(coin: str = "BTC", n: int = 3) -> dict:
    """D-SQZH-0 (c): re-create the first n stored O9 P1 (PS25_10, 35 d) tranches with this module's leg builder."""
    stored = pl.read_parquet(C.ROOT / "data" / "research" / "optw3fix" / f"o9_{coin}_tr.parquet").filter((pl.col("struct") == "PS25_10") & (pl.col("T") == 35))
    picks = [stored.row(i, named=True) for i in (0, stored.height // 2, stored.height - 1)][:n]
    ctx = CM.Ctx3(coin)
    ticks, marks = CM.Ticks(coin), CM.Marks(coin, hours=(7,))
    rows = []
    for row in picks:
        d = row["entry"]
        t0 = CM.ms_of(d, 8)
        S0 = ctx.S_at(t0)
        surf = ctx.surface_for(d, 8)
        e = B.pick_expiry(surf, t0, *TENORS[35])
        legs = legs_for(ctx, surf[e], d, e, S0, t0, (("P", -0.25, 1.0), ("P", -0.10, -1.0)))
        r = CM.tranche(ctx, ticks, marks, legs, d, 8, lambda lg, S: 1.0, hedge=None, mark_off=0)
        diffs = {k: abs(float(r[k]) - float(row[k])) for k in ("net_hier", "debit_mid", "cost_hier", "gross_mid")}
        rows.append({"entry": str(d), "expiry": str(e), "diffs": diffs, "ok": bool(max(diffs.values()) < 1e-6)})
    out = {"tranches": rows, "all_ok": all(r["ok"] for r in rows)}
    C.OUT.mkdir(parents=True, exist_ok=True)
    C.guard(C.OUT / "repro_o9.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, default=str))
    return out


if __name__ == "__main__":
    {"build": build, "repro": repro}[sys.argv[1] if len(sys.argv) > 1 else "build"]()
