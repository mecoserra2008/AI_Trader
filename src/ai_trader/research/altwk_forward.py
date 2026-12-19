"""ALTWK shadow scanner (forward-only, H-ALTWK-F1..F4): every 15 minutes logs the cross-sectional KPI table of the Bybit
USDT crypto perps and the would-be picks of the registered books S1-S4. NO ORDERS: public REST only, no keys, < 300 MB.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.altwk_forward cycle    one scan (run by the desk loop at hh:00/15/30/45 + 25 s)
    ... score                                                                        fills / exits / costs / funding for due picks

Outputs (data/research/altwk/forward/): kpi/<YYYYMMDD>/<HHMM>.parquet (one row per eligible token), picks.jsonl (signals,
written before any outcome exists), state.json (open shadow positions), cg/markets_<YYYYMMDD>.json (daily point-in-time
supply snapshot for H-ALTWK-F3), trades.csv + summary.json (scorer). Cache: forward/cache/k15/<SYM>.parquet (last ~11 days).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import altwk_core as C
from ai_trader.research import altwk_data as D

FWD = D.OUT / "forward"
CACHE = FWD / "cache" / "k15"
KEEP_BARS = 1100
D.BYBIT_RATE = D.Rate(8.0)
VERSION = "altwk_fwd_v1.1"   # v1.1 (2026-12-18 22:56 UTC, before the first weekend bar): + book F5


def _now_ms() -> int:
    return int(time.time() * 1000)


def _instruments() -> dict[str, dict]:
    p = FWD / "instruments.json"
    if p.exists() and time.time() - p.stat().st_mtime < 86_400:
        return json.loads(p.read_text(encoding="utf-8"))
    rows = {i["symbol"]: {"launch_ms": int(i.get("launchTime") or 0), "type": i.get("symbolType") or ""}
            for i in D.instruments() if D.is_crypto(i) and i["status"] == "Trading"}
    FWD.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def _cg_snapshot() -> dict[str, dict]:
    """Daily CoinGecko markets snapshot (point in time from the day it is taken); symbol -> supply/mcap."""
    d = FWD / "cg"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"markets_{datetime.now(UTC):%Y%m%d}.json"
    if not p.exists():
        try:
            rows = []
            for pg in range(1, 9):
                r = D.cg_get("/coins/markets", {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250, "page": pg}, tries=2)
                if not r:
                    break
                rows += r
            p.write_text(json.dumps({"as_of": datetime.now(UTC).isoformat(), "list": rows}), encoding="utf-8")
        except Exception:  # noqa: BLE001 - fall back to the latest snapshot
            pass
    snaps = sorted(d.glob("markets_*.json"))
    if not snaps:
        return {}
    by: dict[str, dict] = {}
    for c in json.loads(snaps[-1].read_text(encoding="utf-8"))["list"]:
        k = (c.get("symbol") or "").upper()
        if k and (k not in by or (c.get("market_cap") or 0) > (by[k].get("market_cap") or 0)):
            by[k] = c
    return by


def _update_cache(sym: str, now_ms: int) -> pl.DataFrame | None:
    p = CACHE / f"{sym}.parquet"
    old = pl.read_parquet(p) if p.exists() else None
    last_closed_open = (now_ms // C.M15) * C.M15 - C.M15
    lo = last_closed_open - (KEEP_BARS - 1) * C.M15 if old is None or old.height == 0 else int(old["ts"].max()) + C.M15
    if lo > last_closed_open and old is not None:
        return old
    try:
        new = D.kline15(sym, lo, last_closed_open + C.M15)
    except Exception:  # noqa: BLE001
        return old
    d = new if old is None else pl.concat([old, new]).unique("ts", keep="last").sort("ts")
    d = d.tail(KEEP_BARS)
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    d.write_parquet(tmp)
    tmp.replace(p)
    return d


def _state() -> dict:
    p = FWD / "state.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"open": {"S1": {}, "S2": {}}, "done_s3": [], "done_s4": []}


def _save_state(s: dict) -> None:
    p = FWD / "state.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=1), encoding="utf-8")
    tmp.replace(p)


def _log_pick(row: dict) -> None:
    with (FWD / "picks.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=float) + "\n")


def cycle() -> dict:
    t0 = time.time()
    now = _now_ms()
    bar_close = (now // C.M15) * C.M15                     # close time of the newest closed bar
    inst = _instruments()
    tk = {t["symbol"]: t for t in D.get("/v5/market/tickers", {"category": "linear"})["list"]}
    cm = C.fit_cost_model(list(tk.values()), set(inst))
    syms = sorted(s for s, t in tk.items() if s in inst and s not in C.EXCLUDE_ALT and float(t.get("turnover24h") or 0) >= C.MIN_TURN_DESC)
    D.refuse_spy(syms)
    cg = _cg_snapshot()
    rows = []
    for s in syms:
        k = _update_cache(s, now)
        if k is None or k.height < 2 * C.BARS_D:
            continue
        f = C.features(C.regrid(k), inst[s]["launch_ms"])
        last = f.filter(pl.col("close_ms") == bar_close)
        if last.height == 0:
            continue
        t = tk[s]
        b, a = float(t.get("bid1Price") or 0), float(t.get("ask1Price") or 0)
        tok, mult = D.base_and_mult(s[:-4])
        c = cg.get(tok, {})
        mcap = c.get("market_cap") or None
        cap = c.get("max_supply") or c.get("total_supply")
        circ = c.get("circulating_supply")
        rows.append(last.with_columns(
            symbol=pl.lit(s), spread_bp=pl.lit((a - b) / ((a + b) / 2) * 1e4 if a > b > 0 else None, dtype=pl.Float64),
            fund_now=pl.lit(float(t.get("fundingRate") or 0)), oi_usd=pl.lit(float(t.get("openInterestValue") or 0)),
            mcap=pl.lit(float(mcap) if mcap else None, dtype=pl.Float64),
            ovh=pl.lit(math.log(cap / circ) if cap and circ and cap >= circ > 0 else None, dtype=pl.Float64),
            cg_id=pl.lit(c.get("id"), dtype=pl.Utf8)))
    if not rows:
        return {"bar_close": bar_close, "n": 0}
    snap = pl.concat(rows, how="diagonal_relaxed").with_columns(
        att=(pl.col("turn24") / pl.col("mcap")).log(), cost_side=pl.lit(None, dtype=pl.Float64))
    snap = snap.with_columns(cost_side=pl.Series(cm.per_side(snap["turn24"].to_numpy(), snap["sigma_d"].to_numpy())))
    day = datetime.fromtimestamp(bar_close / 1000, UTC)
    kd = FWD / "kpi" / f"{day:%Y%m%d}"
    kd.mkdir(parents=True, exist_ok=True)
    snap.write_parquet(kd / f"{day:%H%M}.parquet")

    # ---- shadow books (weekend window only)
    w = C.current_or_next_weekend(bar_close)
    st = _state()
    n_picks = 0
    base = {"version": VERSION, "signal_close_ms": bar_close, "window": w.wid, "logged_at": datetime.now(UTC).isoformat()}

    def info(r: dict) -> dict:
        return {k: r.get(k) for k in ("close", "turn24", "surge", "trend", "brk", "age_d", "att", "ovh", "sigma_d", "spread_bp", "cost_side", "max1h24", "fund_now")}

    if w.s_ms <= bar_close < w.e_ms:
        # S1 / S2 (registered) and F5 = A_S_s3_brk_new_h32 (fade NEW-token attention breakouts, 8h hold; H-ALTWK-F5)
        for book, new_only, side, hold in (("S1", False, 1, C.HOLD_BARS), ("S2", True, 1, C.HOLD_BARS), ("F5", True, -1, 32)):
            opn = {s: v for s, v in st["open"].setdefault(book, {}).items() if v["exit_ms"] > bar_close}
            cand = C.s1_candidates(snap, new_only=new_only).filter(~pl.col("symbol").is_in(list(opn)))
            for r in cand.head(max(C.MAX_POS - len(opn), 0)).to_dicts():
                fill = bar_close + C.M15
                if fill >= w.e_ms:
                    break
                ex = min(fill + hold * C.M15, w.e_ms)
                opn[r["symbol"]] = {"fill_ms": fill, "exit_ms": ex}
                _log_pick({**base, "book": book, "symbol": r["symbol"], "side": side, "fill_ms": fill, "exit_ms": ex, **info(r)})
                n_picks += 1
            st["open"][book] = opn
        if w.wid not in st["done_s3"]:
            late = bar_close - w.s_ms
            for r in C.s3_picks(snap).to_dicts():
                _log_pick({**base, "book": "S3", "symbol": r["symbol"], "side": -1, "fill_ms": bar_close + C.M15, "exit_ms": w.e_ms,
                           "late_ms": late, **info(r)})
                n_picks += 1
            st["done_s3"].append(w.wid)
        k4 = f"{w.wid}:{(bar_close - w.s_ms) // (4 * C.H1)}"
        if k4 not in st["done_s4"]:
            longs, shorts = C.s4_picks(snap)
            snapd = {r["symbol"]: r for r in snap.to_dicts()}
            fill = bar_close + C.M15
            ex = min(w.s_ms + ((bar_close - w.s_ms) // (4 * C.H1) + 1) * 4 * C.H1 + C.M15, w.e_ms)
            for side, lst in ((1, longs), (-1, shorts)):
                for s in lst:
                    _log_pick({**base, "book": "S4", "symbol": s, "side": side, "fill_ms": fill, "exit_ms": ex, **info(snapd[s])})
                    n_picks += 1
            st["done_s4"].append(k4)
    _save_state(st)
    out = {"bar_close": datetime.fromtimestamp(bar_close / 1000, UTC).isoformat(), "n_tokens": snap.height, "n_picks": n_picks,
           "in_weekend": bool(w.s_ms <= bar_close < w.e_ms), "window": w.wid, "secs": round(time.time() - t0, 1),
           "cost_fit": [round(cm.a, 3), round(cm.b, 3)]}
    with (FWD / "cycles.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    return out


def score() -> dict:
    """Score due picks from the kline cache: fill = close of the bar closing at fill_ms, exit = close at exit_ms."""
    p = FWD / "picks.jsonl"
    if not p.exists():
        return {"n": 0}
    picks = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    now = _now_ms()
    out, fund_cache = [], {}
    s4 = {(k["symbol"], k["side"], k["fill_ms"]) for k in picks if k["book"] == "S4"}
    for k in picks:
        if k["exit_ms"] > now - 2 * C.M15:
            continue
        cp = CACHE / f"{k['symbol']}.parquet"
        if not cp.exists():
            continue
        kl = pl.read_parquet(cp).with_columns(close_ms=pl.col("ts") + C.M15)
        fr = kl.filter(pl.col("close_ms") == k["fill_ms"])
        er = kl.filter(pl.col("close_ms") <= k["exit_ms"]).tail(1)
        if fr.height == 0 or er.height == 0:
            continue
        pin, pout = float(fr["close"][0]), float(er["close"][0])
        cs = k.get("cost_side") or 0.0
        if k["book"] == "S4":     # trade only the changes: no exit/entry cost when the same leg continues into the next block
            cont_in = (k["symbol"], k["side"], k["fill_ms"] - 4 * C.H1) in s4
            cont_out = (k["symbol"], k["side"], k["exit_ms"]) in s4
            cost = cs * ((not cont_in) + (not cont_out))
        else:
            cost = 2 * cs
        if k["symbol"] not in fund_cache:
            try:
                fund_cache[k["symbol"]] = D.funding(k["symbol"], k["fill_ms"] - C.DAY, now)
            except Exception:  # noqa: BLE001
                fund_cache[k["symbol"]] = None
        fu = fund_cache[k["symbol"]]
        fsum = 0.0 if fu is None else float(fu.filter((pl.col("ts") > k["fill_ms"]) & (pl.col("ts") <= k["exit_ms"]))["rate"].sum())
        gross = k["side"] * (pout / pin - 1)
        net = gross - cost - k["side"] * fsum
        out.append({"book": k["book"], "window": k["window"], "symbol": k["symbol"], "side": k["side"], "fill_ms": k["fill_ms"],
                    "exit_ms": k["exit_ms"], "p_in": pin, "p_out": pout, "gross_usd": C.Q_USD * gross, "cost_usd": C.Q_USD * cost,
                    "fund_usd": -C.Q_USD * k["side"] * fsum, "net_usd": C.Q_USD * net})
    if not out:
        return {"n": 0}
    t = pl.DataFrame(out)
    t.write_csv(FWD / "trades.csv")
    summ = t.group_by(["book", "window"]).agg(pl.len().alias("trades"), pl.col("gross_usd").sum(), pl.col("net_usd").sum()).sort(["window", "book"])
    (FWD / "summary.json").write_text(json.dumps({"as_of": datetime.now(UTC).isoformat(), "rows": summ.to_dicts()}, indent=1), encoding="utf-8")
    return {"n": t.height, "summary": summ.to_dicts()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cycle", "score"])
    a = ap.parse_args()
    print(json.dumps(cycle() if a.cmd == "cycle" else score(), default=str))


if __name__ == "__main__":
    main()
