"""D-GATEAUD-0: point-in-time spot checks against Lake.read_asof (>= 10 values per source) plus the premise reproductions
(premise_<part>.json re-run). Writes data/research/gateaud/d0.json.

For every sampled value: v_used (what GATEAUD's readers return), v_latest (read_asof at the data end), v_first (read_asof
at the row's own known_ts: the first instant the lake knew it). Pass iff the three agree. The lag known_ts - event end
is reported (historical bars were backfilled: known at their close by convention).
"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import polars as pl

from . import common as C

N_SPOT = 12


def _lake():
    from ai_trader.storage.lake import Lake

    return Lake()


def _cmp(a, b) -> bool:
    return a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and abs(a - b) <= 1e-12 * max(1.0, abs(a))


def spot_bars(freq: str, symbols: list[str], rng) -> list[dict]:
    lk = _lake()
    dur = {"1h": C.H1, "4h": 4 * C.H1, "1d": C.DAY, "5m": 5 * C.MIN}[freq]
    out = []
    for _ in range(N_SPOT):
        s = symbols[int(rng.integers(len(symbols)))]
        b = lk.read_asof("bars", C.AS_OF, symbols=[s], filters={"venue": "bybit", "price_type": "last", "freq": freq}, columns=["event_ts", "close", "known_ts"])
        r = b.row(int(rng.integers(b.height)), named=True)
        ev = r["event_ts"]
        lat = lk.read_asof("bars", C.AS_OF, symbols=[s], start=ev, end=ev + timedelta(milliseconds=1), filters={"venue": "bybit", "price_type": "last", "freq": freq},
                           columns=["close", "known_ts"])
        k = lat["known_ts"][0]
        first = lk.read_asof("bars", k, symbols=[s], start=ev, end=ev + timedelta(milliseconds=1), filters={"venue": "bybit", "price_type": "last", "freq": freq},
                             columns=["close"])
        early = lk.read_asof("bars", k - timedelta(milliseconds=1), symbols=[s], start=ev, end=ev + timedelta(milliseconds=1),
                             filters={"venue": "bybit", "price_type": "last", "freq": freq}, columns=["close"])
        v_used, v_lat = float(r["close"]), float(lat["close"][0])
        v_first = float(first["close"][0]) if first.height else None
        out.append({"source": f"bars_{freq}", "symbol": s, "event_ts": ev.isoformat(), "used": v_used, "latest": v_lat, "first": v_first,
                    "known_lag_h": (k - ev).total_seconds() / 3600 - dur / C.H1, "earlier_revision": early.height > 0,
                    "ok": _cmp(v_used, v_lat) and _cmp(v_lat, v_first)})
    return out


def spot_cache(rng) -> list[dict]:
    """Gate cache 1m close / n3 against flow_3s via read_asof (the latest revision per 3 s candle, date partition)."""
    from .d3 import read_cache

    lk = _lake()
    m1 = read_cache()
    out = []
    for _ in range(N_SPOT):
        r = m1.row(int(rng.integers(m1.height)), named=True)
        t0 = C.dt(r["minute"] * C.MIN)
        f = lk.read_asof("flow_3s", C.AS_OF, symbols=[r["symbol"]], start=t0, end=t0 + timedelta(minutes=1),
                         filters={"venue": "bybit", "category": "linear", "date": t0.date().isoformat()}, columns=["event_ts", "close", "known_ts"])
        f = f.sort("event_ts")
        cl = f["close"].drop_nulls()
        v = float(cl[-1]) if cl.len() else None
        out.append({"source": "gates_cache_vs_flow_3s", "symbol": r["symbol"], "minute": t0.isoformat(), "used": float(r["close"]), "latest": v,
                    "n3_cache": int(r["n3"]), "n3_flow3s": int(f.height), "ok": _cmp(float(r["close"]), v) and int(r["n3"]) == int(f.height)})
    return out


def spot_flow1m(rng) -> list[dict]:
    from .jmp import read_flow1m, universe

    lk = _lake()
    syms = universe(C.JMP_A[0], C.JMP_B[1])[:60] + ["BTCUSDT"]
    out = []
    for _ in range(N_SPOT):
        s = syms[int(rng.integers(len(syms)))]
        d = read_flow1m([s], C.JMP_A[0], C.JMP_B[1])
        if d.height == 0:
            continue
        r = d.row(int(rng.integers(d.height)), named=True)
        t0 = C.dt(r["minute"] * C.MIN)
        f = lk.read_asof("flow_1m", C.AS_OF, symbols=[s], start=t0, end=t0 + timedelta(minutes=1),
                         filters={"venue": "bybit", "category": "linear", "date": t0.date().isoformat()}, columns=["close", "known_ts"])
        v = float(f["close"][0]) if f.height else None
        k = f["known_ts"][0] if f.height else None
        early = lk.read_asof("flow_1m", k - timedelta(milliseconds=1), symbols=[s], start=t0, end=t0 + timedelta(minutes=1),
                             filters={"venue": "bybit", "category": "linear", "date": t0.date().isoformat()}, columns=["close"]) if k is not None else None
        out.append({"source": "flow_1m", "symbol": s, "minute": t0.isoformat(), "used": float(r["close"]), "latest": v,
                    "known_lag_s": None if k is None else (k - t0).total_seconds() - 60, "earlier_revision": bool(early is not None and early.height > 0),
                    "ok": _cmp(float(r["close"]), v)})
    return out


def spot_liq(rng) -> list[dict]:
    """A sampled print (GATEAUD keeps each print's earliest revision, known <= 60 s after its minute) must be returned by
    read_asof at event_ts + 120 s, i.e. it was knowable when the live gate would have used it. (Some prints were ingested
    twice; read_asof at the data end returns the later copy, so its known_ts is not the first-known time.)"""
    from ai_trader.live import gates as G

    from .d3 import read_liq

    lk = _lake()
    liq, _ = read_liq(C.D3_A[0], C.D3_B[1], G.POOL)
    out = []
    for _ in range(N_SPOT):
        r = liq.row(int(rng.integers(liq.height)), named=True)
        ev = r["event_ts"]
        m = (pl.col("side") == r["side"]) & (pl.col("price") == r["price"]) & (pl.col("size") == r["size"])
        f = lk.read_asof("liquidations", ev + timedelta(seconds=120), symbols=[r["symbol"]], start=ev, end=ev + timedelta(milliseconds=1),
                         columns=["side", "price", "size", "known_ts"]).filter(m)
        g = lk.read_asof("liquidations", C.AS_OF, symbols=[r["symbol"]], start=ev, end=ev + timedelta(milliseconds=1),
                         columns=["side", "price", "size", "known_ts"]).filter(m)
        out.append({"source": "liquidations", "symbol": r["symbol"], "event_ts": ev.isoformat(), "price": r["price"], "found_at_ev_plus_120s": f.height,
                    "found_latest": g.height, "latest_known_lag_s": (g["known_ts"][0] - ev).total_seconds() if g.height else None,
                    "ok": f.height >= 1 and g.height >= 1})
    return out


def run_spot() -> dict:
    from ai_trader.agent.trend_sleeves import UNIVERSE_L

    from .corr import BTC, tradfi_set

    rng = np.random.default_rng(C.SEED)
    b = _lake().read_asof("bars", C.AS_OF, filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["symbol"])
    crypto = sorted(set(b["symbol"].unique().to_list()) - tradfi_set()) or [BTC]
    spot = {"bars_1h": spot_bars("1h", crypto, rng), "bars_4h": spot_bars("4h", list(UNIVERSE_L), rng), "bars_1d": spot_bars("1d", list(UNIVERSE_L), rng),
            "gates_cache": spot_cache(rng), "flow_1m": spot_flow1m(rng), "liquidations": spot_liq(rng)}
    C.save("d0_spot.json", spot)
    return spot


def combine() -> dict:
    """d0.json from d0_spot.json and the premise_<part>.json files re-run after registration (separate processes)."""
    import json as _j

    spot = C.load_json("d0_spot.json")
    res: dict = {"spot": spot, "premise": {}}
    for k in ("d3", "cap", "corr", "nu", "jmp", "ptp"):
        r = _j.loads((C.OUT / f"premise_{k}.json").read_text(encoding="utf-8"))
        res["premise"][k] = {"checks": r["checks"], "all_checks_pass": r["all_checks_pass"], "run_at": r.get("run_at")}
    res["spot_summary"] = {k: {"n": len(v), "ok": sum(1 for x in v if x["ok"])} for k, v in spot.items()}
    res["all_pass"] = all(s_["n"] >= 10 and s_["ok"] == s_["n"] for s_ in res["spot_summary"].values()) and all(p["all_checks_pass"] for p in res["premise"].values())
    C.save("d0.json", res)
    return res


if __name__ == "__main__":
    import json
    import sys

    if sys.argv[1:] == ["liq"]:
        sp = C.load_json("d0_spot.json")
        sp["liquidations"] = spot_liq(np.random.default_rng(C.SEED + 1))
        C.save("d0_spot.json", sp)
        print([x["ok"] for x in sp["liquidations"]])
    elif sys.argv[1:] == ["spot"]:
        sp = run_spot()
        print(json.dumps({k: [x["ok"] for x in v] for k, v in sp.items()}))
    else:
        r = combine()
        print(json.dumps(C.jsonable({"spot_summary": r["spot_summary"], "premise": {k: v["all_checks_pass"] for k, v in r["premise"].items()}, "all_pass": r["all_pass"]}), indent=1))
