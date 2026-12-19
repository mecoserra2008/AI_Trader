"""DCX paper momentum book (forward test H-DCX-F1, dcx_paper_v1). PAPER ONLY: no orders, no keys, public REST, < 300 MB.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcx_paper cycle     one scan (desk loop: every 15m bar close + 30 s)
    ... status                                                                     print open positions and the running summary

Rules (frozen in research/hypotheses_pending/DCX.yaml, H-DCX-F1, before the first cycle):
  universe   Bybit USDT crypto perps, status Trading, not Innovation Zone, not BTC/ETH, no stock/ETF/commodity/FX/stablecoin/gold,
             24h turnover >= $5M
  filters    on CLOSED 15m bars: close > EMA20(15m); close > EMA50(1h, built from the 15m bars); 4h log return > 0;
             (4h high - close) / close <= 0.5 sigma_4h; 24h simple return < +25 %
  rank       r_24h / sigma_24h, sigma from the last 96 15m log returns
  book       up to 3 longs, $300 notional each (paper), no re-entry in a name for 4 h
  entry      the cycle's last price + per-side cost (taker 5.5 bp + ALTWK half-spread + impact sigma_d sqrt(300/turnover24h) + 2 bp)
  exits      stop entry*exp(-2.5 sigma_4h), target entry*exp(+5 sigma_4h) (2R), 24 h time stop; checked on 1m bars after the
             entry minute (a bar touching both = stop); exits pay the same per-side cost; funding at each settlement crossed

Outputs: data/research/dcx/paper/{picks.jsonl, state.json, trades.csv, summary.json, cycles.jsonl}.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research import altwk_data as D

OUT = D.ROOT / "data" / "research" / "dcx" / "paper"
VERSION = "dcx_paper_v1"
D.BYBIT_RATE = D.Rate(8.0)
M15 = 900_000
H1 = 3_600_000
MIN_TURN = 5_000_000.0
MAX_POS = 3
Q_USD = 300.0
TAKER, SLIP = 5.5e-4, 2.0e-4
STOP_SIG, TGT_SIG = 2.5, 5.0
TIME_STOP_MS = 24 * H1
COOLDOWN_MS = 4 * H1
MAX_R24 = 0.25
NEAR_HIGH = 0.5
EXCL = {"BTCUSDT", "ETHUSDT", "ETHBTCUSDT", "SPYUSDT"}


def _now_ms() -> int:
    return int(time.time() * 1000)


def _iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def half_spread(turn24: float) -> float:
    """ALTWK spread model: log(quoted spread bp) = 6.21 - 0.309 log(turnover24h); half of it, as a fraction."""
    return 0.5 * math.exp(6.21 - 0.309 * math.log(max(turn24, 1.0))) * 1e-4


def side_cost(turn24: float, sigma_d: float) -> float:
    return TAKER + half_spread(turn24) + sigma_d * math.sqrt(Q_USD / max(turn24, 1.0)) + SLIP


def ema(x: np.ndarray, span: int) -> np.ndarray:
    a = 2.0 / (span + 1.0)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def _instruments() -> dict[str, dict]:
    p = OUT / "instruments.json"
    if p.exists() and time.time() - p.stat().st_mtime < 86_400:
        return json.loads(p.read_text(encoding="utf-8"))
    rows = {i["symbol"]: {"type": (i.get("symbolType") or "").lower(), "tick": float(i["priceFilter"]["tickSize"])}
            for i in D.instruments() if D.is_crypto(i) and i["status"] == "Trading"}
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def klines(sym: str, interval: str, limit: int, start: int | None = None) -> np.ndarray:
    """Rows (ts, o, h, l, c, turnover) ascending."""
    p = {"category": "linear", "symbol": sym, "interval": interval, "limit": limit}
    if start is not None:
        p["start"] = start
    r = D.get("/v5/market/kline", p)["list"]
    a = np.array([[float(x[0]), float(x[1]), float(x[2]), float(x[3]), float(x[4]), float(x[6])] for x in r], dtype=float)
    return a[np.argsort(a[:, 0])] if len(a) else a.reshape(0, 6)


def features(k: np.ndarray, now: int) -> dict | None:
    k = k[k[:, 0] + M15 <= now]                     # closed bars only
    if len(k) < 400:
        return None
    c, h = k[:, 4], k[:, 2]
    lr = np.diff(np.log(c))
    s15 = float(np.std(lr[-96:], ddof=1))
    if not np.isfinite(s15) or s15 <= 0:
        return None
    ts = k[:, 0].astype(np.int64)
    # 1h closes from complete hours of 15m bars (the last 15m bar of each hour), closed hours only
    end_of_hour = ((ts + M15) % H1) == 0
    c1h = c[end_of_hour]
    if len(c1h) < 100:
        return None
    e20, e50h = ema(c, 20)[-1], ema(c1h, 50)[-1]
    r4 = math.log(c[-1] / c[-17])
    r24 = math.log(c[-1] / c[-97])
    hi4 = float(h[-16:].max())
    s4, s24 = s15 * 4.0, s15 * math.sqrt(96)
    return {"bar_ts": int(ts[-1]), "close": float(c[-1]), "ema20_15m": float(e20), "ema50_1h": float(e50h), "r4h": r4,
            "r24h": r24, "hi4h": hi4, "sigma15": s15, "sigma4h": s4, "sigma24h": s24, "sigma_d": s24,
            "ok_ema20": bool(c[-1] > e20), "ok_ema50h": bool(c[-1] > e50h), "ok_r4": r4 > 0,
            "ok_near_high": (hi4 - c[-1]) / c[-1] <= NEAR_HIGH * s4, "ok_spike": math.exp(r24) - 1 < MAX_R24,
            "score": r24 / s24}


def _load(name: str, default):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def _save(name: str, obj) -> None:
    p = OUT / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(p)


def _append(name: str, row: dict) -> None:
    with (OUT / name).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def funding_paid(sym: str, lo: int, hi: int) -> float:
    """Sum of funding rates settled in (lo, hi] (a long pays a positive rate)."""
    try:
        r = D.get("/v5/market/funding/history", {"category": "linear", "symbol": sym, "startTime": lo + 1, "endTime": hi, "limit": 200})["list"]
    except RuntimeError:
        return 0.0
    return float(sum(float(x["fundingRate"]) for x in r if lo < int(x["fundingRateTimestamp"]) <= hi))


def manage(pos: dict, now: int) -> dict | None:
    """Check stop / target / time stop on 1m bars after the entry minute. Returns the closed trade or None."""
    start = (pos["entry_ts"] // 60_000 + 1) * 60_000
    bars = []
    s = start
    while s < now:
        k = klines(pos["symbol"], "1", 1000, start=s)
        k = k[(k[:, 0] >= s) & (k[:, 0] + 60_000 <= now)] if len(k) else k
        if not len(k):
            break
        bars.append(k)
        s = int(k[-1, 0]) + 60_000
        if len(k) < 1000:
            break
    k = np.vstack(bars) if bars else np.zeros((0, 6))
    exit_px, reason, exit_ts = None, None, None
    for row in k:
        ts, o, h, lo_ = int(row[0]), row[1], row[2], row[3]
        if ts >= pos["entry_ts"] + TIME_STOP_MS:
            exit_px, reason, exit_ts = o, "time", ts
            break
        if lo_ <= pos["stop"]:
            exit_px, reason, exit_ts = min(o, pos["stop"]), "stop", ts + 60_000   # gap through the stop fills at the open
            break
        if h >= pos["target"]:
            exit_px, reason, exit_ts = max(o, pos["target"]), "target", ts + 60_000
            break
    if exit_px is None:
        return None
    fund = funding_paid(pos["symbol"], pos["entry_ts"], exit_ts)
    gross = math.log(exit_px / pos["entry_px"])
    cost = pos["cost_side"] + side_cost(pos["turn24"], pos["sigma_d"])
    net = gross - cost - fund
    r_unit = STOP_SIG * pos["sigma4h"]
    return {**pos, "exit_ts": exit_ts, "exit_iso": _iso(exit_ts), "exit_px": exit_px, "reason": reason, "gross": gross,
            "cost": cost, "funding": fund, "net": net, "R": net / r_unit, "usd": Q_USD * (math.exp(net) - 1.0),
            "hold_h": (exit_ts - pos["entry_ts"]) / H1}


TRADE_COLS = ["symbol", "entry_iso", "exit_iso", "entry_px", "exit_px", "stop", "target", "reason", "gross", "cost", "funding",
              "net", "R", "usd", "hold_h", "score", "sigma4h", "turn24", "version"]


def summary() -> dict:
    p = OUT / "trades.csv"
    rows = list(csv.DictReader(p.open(encoding="utf-8"))) if p.exists() else []
    R = np.array([float(r["R"]) for r in rows]) if rows else np.zeros(0)
    usd = np.array([float(r["usd"]) for r in rows]) if rows else np.zeros(0)
    out = {"version": VERSION, "as_of": _iso(_now_ms()), "n_closed": len(rows), "open": len(_load("state.json", {"pos": []})["pos"])}
    if len(R):
        out.update({"mean_R": float(R.mean()), "t": float(R.mean() / (R.std(ddof=1) / math.sqrt(len(R)))) if len(R) > 1 else None,
                    "hit": float((R > 0).mean()), "sum_usd": float(usd.sum()),
                    "by_reason": {k: int(sum(r["reason"] == k for r in rows)) for k in ("stop", "target", "time")}})
    _save("summary.json", out)
    return out


def cycle() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    now = _now_ms()
    st = _load("state.json", {"pos": [], "last_exit": {}})
    # 1) manage open positions
    still = []
    for pos in st["pos"]:
        try:
            tr = manage(pos, now)
        except Exception as e:  # noqa: BLE001 - keep the position, retry next cycle
            print(f"manage {pos['symbol']} failed: {e!r}")
            still.append(pos)
            continue
        if tr is None:
            still.append(pos)
            continue
        new = not (OUT / "trades.csv").exists()
        with (OUT / "trades.csv").open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=TRADE_COLS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(tr)
        st["last_exit"][pos["symbol"]] = tr["exit_ts"]
        print(f"EXIT {pos['symbol']} {tr['reason']} R {tr['R']:+.2f} net {tr['net'] * 1e4:+.0f} bp")
    st["pos"] = still
    # 2) scan
    inst = _instruments()
    tick = {t["symbol"]: t for t in D.get("/v5/market/tickers", {"category": "linear"})["list"]}
    cands = []
    for s, t in tick.items():
        i = inst.get(s)
        if i is None or i["type"] != "" or s in EXCL:
            continue
        turn = float(t.get("turnover24h") or 0)
        if turn < MIN_TURN or float(t.get("price24hPcnt") or 0) >= MAX_R24 + 0.05:
            continue
        cands.append((s, turn, t))
    rows = []
    for s, turn, t in cands:
        try:
            f = features(klines(s, "15", 1000), now)
        except Exception as e:  # noqa: BLE001
            print(f"klines {s} failed: {e!r}")
            continue
        if f is None:
            continue
        f.update({"symbol": s, "turn24": turn, "last": float(t["lastPrice"]),
                  "quoted_spread_bp": (float(t["ask1Price"]) - float(t["bid1Price"])) / float(t["lastPrice"]) * 1e4 if float(t.get("bid1Price") or 0) > 0 else None,
                  "funding_rate": float(t.get("fundingRate") or 0)})
        f["pass"] = all(f[k] for k in ("ok_ema20", "ok_ema50h", "ok_r4", "ok_near_high", "ok_spike"))
        rows.append(f)
    ranked = sorted([r for r in rows if r["pass"]], key=lambda r: -r["score"])
    held = {p["symbol"] for p in st["pos"]}
    entries = []
    for r in ranked:
        if len(st["pos"]) >= MAX_POS:
            break
        s = r["symbol"]
        if s in held or now - st["last_exit"].get(s, 0) < COOLDOWN_MS:
            continue
        try:
            px = float(D.get("/v5/market/tickers", {"category": "linear", "symbol": s})["list"][0]["lastPrice"])
        except Exception:  # noqa: BLE001 - fall back to the scan snapshot
            px = r["last"]
        t_entry = _now_ms()
        cs = side_cost(r["turn24"], r["sigma_d"])
        pos = {"symbol": s, "entry_ts": t_entry, "entry_iso": _iso(t_entry), "entry_px": px, "stop": px * math.exp(-STOP_SIG * r["sigma4h"]),
               "target": px * math.exp(TGT_SIG * r["sigma4h"]), "cost_side": cs, "sigma4h": r["sigma4h"], "sigma_d": r["sigma_d"],
               "turn24": r["turn24"], "score": r["score"], "version": VERSION}
        st["pos"].append(pos)
        held.add(s)
        entries.append(pos)
        print(f"ENTRY {s} @ {px} score {r['score']:.2f} stop {pos['stop']:.6g} target {pos['target']:.6g} cost/side {cs * 1e4:.1f} bp")
    _append("picks.jsonl", {"ts": _iso(now), "version": VERSION, "n_universe": len(cands), "n_scored": len(rows), "n_pass": len(ranked),
                            "top10": [{k: r[k] for k in ("symbol", "score", "r24h", "r4h", "sigma4h", "turn24", "close")} for r in ranked[:10]],
                            "entries": [e["symbol"] for e in entries], "open": sorted(held)})
    _save("state.json", st)
    out = summary()
    _append("cycles.jsonl", {"ts": _iso(now), "secs": round((_now_ms() - now) / 1000, 1), "n_pass": len(ranked), "entries": len(entries),
                             "open": len(st["pos"])})
    print(json.dumps(out))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cycle", "status"])
    a = ap.parse_args()
    if a.cmd == "cycle":
        cycle()
    else:
        print(json.dumps({"state": _load("state.json", {}), "summary": summary()}, indent=1))


if __name__ == "__main__":
    main()
