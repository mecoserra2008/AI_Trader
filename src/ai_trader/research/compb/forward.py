"""COMPB-F forward paper marker: CBP-F, the Coinbase-premium combined book (H-CB-F1, research/hypotheses_pending/COMPB_F.yaml).
PAPER ONLY: public REST data (Coinbase Exchange and Binance spot daily candles, Bybit public 1h klines and funding history
for BTCUSDT linear), no keys, no orders, no venue writes.

Idempotent and first-seen: every cycle recomputes the frozen stream from public data, starting flat, with signal days
>= SIG_START, and appends ONLY book days not yet in the ledger; recorded rows are never rewritten.

    python -m ai_trader.research.compb.forward cycle     # one marking cycle (safe to repeat; daily after 01:10 UTC)
    python -m ai_trader.research.compb.forward status
    python -m ai_trader.research.compb.forward read      # on / after 2027-06-24 only
    python -m ai_trader.research.compb.forward freeze    # write forward/frozen_spec.json

Frozen rule (COMPB H-CB-CB1 primary): c_t = (Coinbase BTC-USD close - Binance BTCUSDT close) / Binance close (UTC days),
z vs trailing 365 days (>= 180 obs), SMA200 of the Binance close; R1 z > 2 long, R2 first positive day after >= 14
negative long, R3 z < -2 and close < SMA200 short, R4 first negative day after >= 14 positive short; H 30 days; entry at the
01:00 UTC Bybit BTCUSDT 1h close of day t+1; taker 5.5 + 2.0 bp per side; Bybit funding; book = mean of the four rule
sub-books. Book day d = return from 01:00 d-1 to 01:00 d.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ai_trader.research.compb import prem as PR

ROOT = Path(__file__).resolve().parents[4]
FWD = ROOT / "data" / "research" / "compb" / "forward"
MARKS = FWD / "marks.jsonl"
CYCLES = FWD / "cycles.jsonl"
FROZEN = FWD / "frozen_spec.json"
SIG_START = pd.Timestamp("2026-12-24")
START = pd.Timestamp("2026-12-25")
READ_DUE = pd.Timestamp("2027-06-24")
UA = {"User-Agent": "AI_Trader research (personal, low-rate)"}
CODE_FILES = ("src/ai_trader/research/compb/forward.py", "src/ai_trader/research/compb/prem.py")


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _append(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def code_sha() -> dict:
    return {f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in CODE_FILES}


def _daily_public() -> tuple[pd.Series, pd.Series]:
    from ai_trader.research.compb.download import binance_spot, coinbase

    start = (datetime.now(UTC) - timedelta(days=700)).strftime("%Y-%m-%d")
    cb = coinbase("BTC-USD", start=start)
    bn = binance_spot("BTCUSDT")
    s1 = pd.Series(cb["close"].astype(float).to_numpy(), index=pd.to_datetime(cb["day"]).dt.tz_localize(None).dt.normalize())
    s2 = pd.Series(bn["close"].astype(float).to_numpy(), index=pd.to_datetime(bn["day"]).dt.tz_localize(None).dt.normalize())
    return s1[~s1.index.duplicated()].sort_index(), s2[~s2.index.duplicated()].sort_index()


def _bybit(now: datetime) -> tuple[pd.Series, pd.Series]:
    t0 = int(pd.Timestamp("2026-12-20", tz="UTC").timestamp() * 1000)
    rows, start = [], t0
    while True:
        r = requests.get("https://api.bybit.com/v5/market/kline", params={"category": "linear", "symbol": "BTCUSDT", "interval": "60",
                                                                          "start": start, "limit": 1000}, headers=UA, timeout=30)
        r.raise_for_status()
        lst = r.json()["result"]["list"]
        if not lst:
            break
        rows += lst
        mx = max(int(x[0]) for x in lst)
        if len(lst) < 1000:
            break
        start = mx + 3_600_000
        time.sleep(0.3)
    k = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v", "tv"]).astype({"t": "int64", "c": float}).drop_duplicates("t")
    k["close_ts"] = pd.to_datetime(k["t"] + 3_600_000, unit="ms")
    now_ts = pd.Timestamp(now).tz_localize(None) if pd.Timestamp(now).tzinfo else pd.Timestamp(now)
    k = k[k["close_ts"] <= now_ts]
    k = k[k["close_ts"].dt.hour == 1]
    px = pd.Series(k["c"].to_numpy(), index=k["close_ts"].dt.normalize()).sort_index()
    f = requests.get("https://api.bybit.com/v5/market/funding/history", params={"category": "linear", "symbol": "BTCUSDT", "startTime": t0,
                                                                               "limit": 200}, headers=UA, timeout=30).json()["result"]["list"]
    fd = pd.DataFrame(f)
    if len(fd):
        t = pd.to_datetime(fd["fundingRateTimestamp"].astype("int64"), unit="ms")
        day = (t - pd.Timedelta(hours=1, milliseconds=1)).dt.normalize() + pd.Timedelta(days=1)
        fund = pd.Series(fd["fundingRate"].astype(float).to_numpy(), index=day).groupby(level=0).sum()
    else:
        fund = pd.Series(dtype=float)
    return px, fund


def stream(now: datetime) -> pd.Series:
    cb, bn = _daily_public()
    today = pd.Timestamp(now.date())
    idx = cb.index.intersection(bn.index)
    idx = idx[idx < today]                                  # complete UTC days only
    c = (cb.loc[idx] - bn.loc[idx]) / bn.loc[idx]
    sma = bn.rolling(200, min_periods=200).mean()
    below = (bn < sma).reindex(idx).fillna(False)
    sig = PR.cbp_signals(c, below, 2.0, 14)
    px, fund = _bybit(now)
    full = pd.date_range(px.index.min(), px.index.max(), freq="D")
    P, F = px.reindex(full), fund.reindex(full).fillna(0.0)
    subs = []
    for _r, s in sig.items():
        s = [(t, v) for t, v in s if t >= SIG_START]
        d, _ = PR.book(PR.take(s, 30), P, F)
        subs.append(d)
    comb = sum(subs) / 4
    return comb[(comb.index >= START) & P.reindex(comb.index).notna()]


def cycle(now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    seen = {r["date"] for r in _jsonl(MARKS)}
    s = stream(now)
    drift = None
    if FROZEN.exists():
        fz = json.loads(FROZEN.read_text())
        drift = {k: v for k, v in code_sha().items() if fz.get("code_sha", {}).get(k) != v}
    new = [{"date": str(d.date()), "stream": "CBP-F", "hyp": "H-CB-F1", "ret": float(v), "first_seen": now.isoformat(timespec="seconds"),
            "code_drift": bool(drift)} for d, v in s.items() if str(d.date()) not in seen]
    _append(MARKS, new)
    row = {"ts": now.isoformat(timespec="seconds"), "new_marks": len(new), "last_stream_day": str(s.index.max().date()) if len(s) else None,
           "code_drift": drift}
    _append(CYCLES, [row])
    return row


def status() -> dict:
    m = _jsonl(MARKS)
    v = np.array([r["ret"] for r in m]) if m else np.zeros(0)
    st = {"marks": len(m), "first": m[0]["date"] if m else None, "last": m[-1]["date"] if m else None,
          "mean_bp": float(v.mean() * 1e4) if len(v) else None, "active_days": int((v != 0).sum()) if len(v) else 0}
    FWD.mkdir(parents=True, exist_ok=True)
    (FWD / "status.json").write_text(json.dumps(st, indent=1))
    return st


def read() -> dict:
    if pd.Timestamp(datetime.now(UTC).date()) < READ_DUE:
        raise SystemExit("H-CB-F1 is read once, on or after 2027-06-24")
    from ai_trader.research.bookx.book import nw_t, p_one, sharpe

    m = _jsonl(MARKS)
    s = pd.Series([r["ret"] for r in m], index=pd.to_datetime([r["date"] for r in m]))
    s = s[(s.index >= START) & (s.index < READ_DUE)]
    t = nw_t(s.to_numpy(), 7)
    out = {"n": int(len(s)), "mean": float(s.mean()), "sharpe": sharpe(s.to_numpy()), "nw_t": t, "p_one": p_one(t, len(s)),
           "supports": bool(s.mean() > 0 and p_one(t, len(s)) < 0.15)}
    (FWD / "read.json").write_text(json.dumps(out, indent=1))
    return out


def freeze() -> dict:
    FWD.mkdir(parents=True, exist_ok=True)
    fz = {"block": "COMPB_F", "hyp": "H-CB-F1", "stream": "CBP-F", "sig_start": str(SIG_START.date()), "start": str(START.date()),
          "read_due": str(READ_DUE.date()), "params": {"z": 2.0, "streak": 14, "H": 30, "cost_side_bp": 7.5, "z_window": 365, "sma": 200},
          "code_sha": code_sha(), "written": datetime.now(UTC).isoformat(timespec="seconds")}
    FROZEN.write_text(json.dumps(fz, indent=1))
    return fz


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    print(json.dumps({"cycle": cycle, "status": status, "read": read, "freeze": freeze}[cmd](), indent=1, default=str))
