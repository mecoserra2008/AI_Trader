"""INTAKE1-F forward paper marker: MEF, VIX2 and the X6 CFD 5-10 h swing breakout (block INTAKE1F,
research/hypotheses_pending/INTAKE2.yaml). PAPER ONLY: public data (yfinance), no keys, no orders, no venue writes.

Idempotent and first-seen: every cycle recomputes the frozen streams from public data and appends ONLY dates (and X6F
trades) that are not yet in the ledger; recorded rows are never rewritten (later data revisions are ignored).

    python -m ai_trader.research.intake1.forward cycle     # one marking cycle (safe to repeat)
    python -m ai_trader.research.intake1.forward status    # ledger summary
    python -m ai_trader.research.intake1.forward read      # 26-week read (writes forward/read.json; records nothing)
    python -m ai_trader.research.intake1.forward freeze    # write forward/frozen_spec.json (code hashes, parameters)

Streams (frozen):
  MEF-F   INTAKE1 MEF primary (k 5, thr 0): IVV / TLT adjusted closes, daily net return.
  VIX2-F  INTAKE1 VIX2 primary (rv 10, s 1.0, lag 1): IVV, VIXY, ^VIX, ^VIX3M, ^IRX; daily excess over the T-bill.
  X6F     INTAKE1 X6 rule, k 1.0, mean of the 300- and 600-minute holds, net, on public yfinance 1m PROXIES of the 9 CFDs
          (NQ=F ES=F GC=F CL=F BZ=F EURUSD=X JPY=X EURJPY=X AUDUSD=X); daily = equal-weight mean over the 9 markets of the
          exit-day sums (0 for a market without exits). The BlackBull cache the effect was found on is not updated forward
          by any process this study may run, hence the proxies.
A date d is marked when d < the current UTC date and d >= START. MEF / VIX2 mark US trading days present in the data.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
FWD = ROOT / "data" / "research" / "intake1" / "forward"
BARS = FWD / "bars"
MARKS = FWD / "marks.jsonl"
TRADES = FWD / "trades_x6f.jsonl"
CYCLES = FWD / "cycles.jsonl"
FROZEN = FWD / "frozen_spec.json"
START = pd.Timestamp("2026-12-25")
READ_DUE = pd.Timestamp("2027-06-24")
PROXIES = {"NQ=F": ("fut", 0.25, 2.0, 0.62), "ES=F": ("fut", 0.25, 5.0, 0.62), "GC=F": ("fut", 0.10, 10.0, 0.62),
           "CL=F": ("fut", 0.01, 100.0, 0.62), "BZ=F": ("fut", 0.01, 100.0, 0.62), "EURUSD=X": ("bps",), "JPY=X": ("bps",),
           "EURJPY=X": ("bps",), "AUDUSD=X": ("bps",)}
X6F_K = 1.0
X6F_HOLDS = (300, 600)
STREAMS = ("MEF-F", "VIX2-F", "X6F")
CODE_FILES = ("src/ai_trader/research/intake1/forward.py", "src/ai_trader/research/intake1/others.py",
              "src/ai_trader/research/intake1/x6.py", "src/ai_trader/research/intake1/common.py")
HYP = {"MEF-F": "H-IN1F-01", "VIX2-F": "H-IN1F-02", "X6F": "H-IN1F-03"}


# ====================================================================== io
def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _append(p: Path, rows: list[dict]) -> None:
    if not rows:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")


def code_sha() -> dict:
    # line endings normalised (core.autocrlf checkouts must not count as code drift)
    return {f: hashlib.sha256((ROOT / f).read_bytes().replace(bytes([13, 10]), bytes([10]))).hexdigest() for f in CODE_FILES}


def _yf_daily(sym: str, col: str = "adj_close", period: str = "5y") -> pd.Series:
    import yfinance as yf

    if sym.upper().startswith("SPY"):
        raise ValueError("SPY is never used")
    for attempt in range(3):
        try:
            d = yf.download(sym, period=period, interval="1d", auto_adjust=False, progress=False, threads=False)
            break
        except Exception:                                    # noqa: BLE001 - network retry
            time.sleep(3 * (attempt + 1))
    else:
        raise RuntimeError(f"download failed: {sym}")
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [c[0] for c in d.columns]
    d.columns = [str(c).lower().replace(" ", "_") for c in d.columns]
    s = d[col].astype(float)
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")].sort_index().dropna()


# ====================================================================== MEF / VIX2
def stream_mef() -> pd.Series:
    from ai_trader.research.intake1.others import mef_cell

    return mef_cell(_yf_daily("IVV"), _yf_daily("TLT"), 5, 0.0)


def stream_vix2() -> pd.Series:
    from ai_trader.research.intake1.others import vix2_stream

    irx = _yf_daily("^IRX", "close") / 100
    rf = (1 + irx) ** (1 / 252) - 1
    s = vix2_stream(10, 1.0, 1, _yf_daily("IVV"), _yf_daily("VIXY"), _yf_daily("^VIX", "close"), _yf_daily("^VIX3M", "close"), rf)
    return s["excess"]


# ====================================================================== X6F (proxies)
def _bars_path(sym: str) -> Path:
    return BARS / f"{sym.replace('=', '_').replace('^', 'IDX_')}.parquet"


def update_bars(sym: str, now: datetime) -> dict:
    """Append first-seen 1m bars (yfinance; 7-day chunks, at most 29 days back) to the proxy cache."""
    import yfinance as yf

    p = _bars_path(sym)
    old = pl.read_parquet(p) if p.exists() else None
    last = int(old["ms"].max()) if old is not None and old.height else None
    lo = now - timedelta(days=29)
    t0 = max(lo, datetime.fromtimestamp(last / 1000, tz=UTC) - timedelta(hours=1)) if last else lo
    parts = []
    while t0 < now:
        t1 = min(t0 + timedelta(days=7), now)
        for attempt in range(3):
            try:
                d = yf.download(sym, start=t0.strftime("%Y-%m-%d"), end=(t1 + timedelta(days=1)).strftime("%Y-%m-%d"),
                                interval="1m", auto_adjust=False, progress=False, threads=False)
                break
            except Exception:                                # noqa: BLE001
                time.sleep(3 * (attempt + 1))
        else:
            d = None
        if d is not None and len(d):
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = [c[0] for c in d.columns]
            d.columns = [str(c).lower().replace(" ", "_") for c in d.columns]
            ms = (pd.to_datetime(d.index).tz_convert("UTC").astype("int64") // 10**6).to_numpy()
            parts.append(pl.DataFrame({"ms": ms.astype(np.int64), "open": d["open"].to_numpy(float), "high": d["high"].to_numpy(float),
                                       "low": d["low"].to_numpy(float), "close": d["close"].to_numpy(float)}))
        t0 = t1
        time.sleep(0.5)
    now_ms = int(now.timestamp() * 1000)
    new = pl.concat(parts).filter(pl.col("ms") < now_ms - 60_000) if parts else None   # drop the still-forming minute
    added = 0
    if new is not None and new.height:
        if old is not None:
            new = new.filter(~pl.col("ms").is_in(old["ms"]))
        out = pl.concat([old, new]) if old is not None else new
        out = out.unique("ms", keep="first").sort("ms")
        added = out.height - (old.height if old is not None else 0)
        BARS.mkdir(parents=True, exist_ok=True)
        out.write_parquet(p)
    return {"sym": sym, "added": int(added), "rows": int((pl.read_parquet(p).height) if p.exists() else 0)}


def x6f_trades(sym: str) -> list[dict]:
    from ai_trader.research.intake1.x6 import cost_frac, daily_atr, next_finite, zigzag_trades

    p = _bars_path(sym)
    if not p.exists():
        return []
    b = pl.read_parquet(p).sort("ms")
    t0 = int(b["ms"][0] // 86_400_000 * 86_400_000)
    n = int((b["ms"][-1] - t0) // 60_000) + 1
    i = ((b["ms"].to_numpy() - t0) // 60_000).astype(np.int64)
    A = {}
    for k, c in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close")):
        a = np.full(n, np.nan)
        a[i] = b[c].to_numpy()
        A[k] = a
    ms = t0 + np.arange(n, dtype=np.int64) * 60_000
    atr = daily_atr(ms, A)
    nf = next_finite(A["C"])
    tr, _, _ = zigzag_trades(A["H"], A["L"], A["O"], atr, X6F_K)
    spec = PROXIES[sym]
    out = []
    for e, sd, fill in tr:
        a = atr[e]
        if not (np.isfinite(a) and a > 0) or ms[e] < int(START.timestamp() * 1000):
            continue
        for hd in X6F_HOLDS:
            if e + hd >= n:
                continue                                    # exit minute not yet in the cache
            xi = nf[e + hd]
            if xi < 0:
                continue
            xp = A["C"][xi]
            gross = sd * math.log(xp / fill)
            c = float(cost_frac(spec, np.array([fill]), True)[0] + cost_frac(spec, np.array([xp]), False)[0])
            out.append({"mkt": sym, "hold": hd, "entry_ms": int(ms[e]), "exit_ms": int(ms[xi]), "side": int(sd),
                        "fill": float(fill), "exit_px": float(xp), "atr": float(a), "gross_R": gross / a, "net_R": (gross - c) / a})
    return out


# ====================================================================== cycle
def _marked() -> dict[str, set]:
    m: dict[str, set] = {s: set() for s in STREAMS}
    for r in _jsonl(MARKS):
        m[r["stream"]].add(r["date"])
    return m


def cycle(now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    today = pd.Timestamp(now.date())
    FWD.mkdir(parents=True, exist_ok=True)
    sha = code_sha()
    fz = json.loads(FROZEN.read_text()) if FROZEN.exists() else None
    drift = [f for f in CODE_FILES if fz and fz["code_sha256"].get(f) != sha[f]]
    marked = _marked()
    rows, info = [], {"ts": now.isoformat(timespec="seconds"), "code_drift": drift}
    for name, fn in (("MEF-F", stream_mef), ("VIX2-F", stream_vix2)):
        try:
            s = fn().dropna()
            new = [(d, v) for d, v in s.items() if START <= d < today and str(d.date()) not in marked[name]]
            rows += [{"stream": name, "date": str(d.date()), "value": float(v), "first_seen": now.isoformat(timespec="seconds"),
                      "hyp": HYP[name]} for d, v in new]
            info[name] = {"added": len(new), "last_data": str(s.index[-1].date())}
        except Exception as e:                               # noqa: BLE001 - a failed source must not stop the others
            info[name] = {"error": repr(e)[:200]}
    # X6F
    bars = []
    for sym in PROXIES:
        try:
            bars.append(update_bars(sym, now))
        except Exception as e:                               # noqa: BLE001
            bars.append({"sym": sym, "error": repr(e)[:200]})
    info["bars"] = bars
    old = {(t["mkt"], t["hold"], t["entry_ms"], t["side"]) for t in _jsonl(TRADES)}
    newt = []
    for sym in PROXIES:
        for t in x6f_trades(sym):
            key = (t["mkt"], t["hold"], t["entry_ms"], t["side"])
            if key not in old and t["exit_ms"] < int(today.timestamp() * 1000):
                t["first_seen"] = now.isoformat(timespec="seconds")
                newt.append(t)
    _append(TRADES, newt)
    info["X6F_trades_added"] = len(newt)
    allt = pd.DataFrame(_jsonl(TRADES))
    ok_bars = all("error" not in b for b in bars)
    added = 0
    if ok_bars:
        d = START
        while d < today:
            ds = str(d.date())
            if ds not in marked["X6F"]:
                if len(allt):
                    x = allt[pd.to_datetime(allt["exit_ms"], unit="ms").dt.normalize() == d]
                    per = {m: float(sum(x.loc[(x.mkt == m) & (x.hold == h), "net_R"].sum() for h in X6F_HOLDS) / len(X6F_HOLDS)) for m in PROXIES}
                else:
                    per = {m: 0.0 for m in PROXIES}
                rows.append({"stream": "X6F", "date": ds, "value": float(np.mean(list(per.values()))), "per_market": per,
                             "first_seen": now.isoformat(timespec="seconds"), "hyp": HYP["X6F"]})
                added += 1
            d += pd.Timedelta(days=1)
    info["X6F"] = {"added": added, "bars_ok": ok_bars}
    _append(MARKS, rows)
    _append(CYCLES, [info])
    st = status()
    (FWD / "status.json").write_text(json.dumps(st, indent=1, default=float))
    (FWD / "LATEST.md").write_text(markdown(st), encoding="utf-8")
    return info


# ====================================================================== status / read
def _stats(v: np.ndarray, ppy: int) -> dict:
    from ai_trader.research.bookx.book import nw_t, p_one, sharpe

    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {"n": int(len(v))}
    t = nw_t(v, 5) if len(v) >= 20 else float("nan")
    return {"n": int(len(v)), "mean": float(v.mean()), "sharpe": sharpe(v, ppy), "nw_t": t, "p_one": p_one(t, len(v))}


def status() -> dict:
    m = pd.DataFrame(_jsonl(MARKS))
    out = {"forward_start": str(START.date()), "read_due": str(READ_DUE.date()), "streams": {}}
    for s in STREAMS:
        x = m[m.stream == s] if len(m) else pd.DataFrame()
        ppy = 365 if s == "X6F" else 252
        out["streams"][s] = {"hyp": HYP[s], "days": int(len(x)), "last": (x["date"].max() if len(x) else None),
                             **(_stats(x["value"].to_numpy(float), ppy) if len(x) else {})}
    out["x6f_trades"] = len(_jsonl(TRADES))
    return out


def markdown(st: dict) -> str:
    lines = [f"# INTAKE1-F forward marker ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)", "",
             f"Start {st['forward_start']}, read due {st['read_due']}. Paper only.", "",
             "| stream | id | days | last | mean | Sharpe | t |", "|---|---|---|---|---|---|---|"]
    for s, v in st["streams"].items():
        f = lambda k: ("" if v.get(k) is None or (isinstance(v.get(k), float) and not math.isfinite(v[k])) else f"{v[k]:.4g}")  # noqa: E731
        lines.append(f"| {s} | {v['hyp']} | {v['days']} | {v.get('last') or ''} | {f('mean')} | {f('sharpe')} | {f('nw_t')} |")
    lines.append(f"\nX6F trades recorded: {st['x6f_trades']}")
    return "\n".join(lines) + "\n"


def read() -> dict:
    """26-week read: 3a rule per stream and the marginal contribution to the forward Book v1b marks (frozen scales)."""
    from ai_trader.research.bookx.book import _sb_index, sharpe

    fz = json.loads(FROZEN.read_text())
    m = pd.DataFrame(_jsonl(MARKS))
    bm = pd.DataFrame(_jsonl(ROOT / "data" / "research" / "bookv1" / "forward" / "book_marks.jsonl"))
    out = {"as_of": datetime.now(UTC).isoformat(timespec="seconds"), "due": str(READ_DUE.date()), "streams": {}}
    book = None
    if len(bm) and "books" in bm.columns:                 # Book v1b raw daily return (bookv1.forward book_marks.jsonl)
        book = pd.Series([float(b["v1b"]["raw"]) for b in bm["books"]], index=pd.to_datetime(bm["day"]))
    for s in STREAMS:
        x = m[m.stream == s]
        v = pd.Series(x["value"].astype(float).to_numpy(), index=pd.to_datetime(x["date"])) if len(x) else pd.Series(dtype=float)
        st = _stats(v.to_numpy(), 365 if s == "X6F" else 252)
        three_a = bool(st.get("mean", -1) > 0 and st.get("p_one", 1) < 0.15)
        res = {"stats": st, "tier3a_forward": three_a, "protocol_supports": bool(st.get("mean", -1) > 0 and st.get("p_one", 1) < 0.05)}
        if book is not None and len(v):
            sc = fz["marginal_scale"][s]
            c = v.groupby(v.index.normalize()).sum()
            c = c.reindex(pd.date_range(c.index.min(), c.index.max())).fillna(0.0) * sc
            df = pd.concat({"book": book, "c": c}, axis=1).dropna()
            if len(df) >= 60:
                b1 = df["book"] + df["c"] / math.sqrt(3)
                rng = np.random.default_rng(20261224)
                x2 = np.c_[b1.to_numpy(), df["book"].to_numpy()]
                d = np.array([sharpe(x2[ix, 0]) - sharpe(x2[ix, 1]) for ix in (_sb_index(len(x2), 20.0, rng) for _ in range(2000))])
                res["marginal"] = {"days": int(len(df)), "dSharpe": sharpe(x2[:, 0]) - sharpe(x2[:, 1]), "p_gain_le0": float((d <= 0).mean()),
                                   "corr_book": float(df["c"].corr(df["book"]))}
        out["streams"][s] = res
    (FWD / "read.json").write_text(json.dumps(out, indent=1, default=float))
    return out


# ====================================================================== freeze
def freeze() -> dict:
    """Frozen spec: parameters, code hashes and the ex-ante marginal scales (10 % / the stream's IS annual vol)."""
    from ai_trader.research.intake1 import analyse as A
    from ai_trader.research.intake1 import common as K

    oth = pd.read_parquet(A.RES / "streams_others.parquet")
    oth.index = pd.to_datetime(oth.index)
    tr = A.x6_trades(A.X6F)
    x6 = pd.concat([A.x6_book(tr, X6F_K, h, "net_R", False) for h in X6F_HOLDS], axis=1).fillna(0.0).mean(axis=1)
    vol = {"MEF-F": float(K.seg_split(oth["mef"])[0].std() * math.sqrt(252)),
           "VIX2-F": float(K.seg_split(oth["vix2"])[0].std() * math.sqrt(252)),
           "X6F": float(K.to_calendar(K.seg_split(x6)[0]).std() * math.sqrt(365))}
    fz = {"block": "INTAKE1F", "start": str(START.date()), "read_due": str(READ_DUE.date()), "streams": {
              "MEF-F": {"hyp": HYP["MEF-F"], "rule": "INTAKE1 MEF primary k 5 thr 0 (others.mef_cell)", "data": "yfinance IVV, TLT adj close"},
              "VIX2-F": {"hyp": HYP["VIX2-F"], "rule": "INTAKE1 VIX2 primary rv 10 s 1.0 lag 1 (others.vix2_stream)",
                         "data": "yfinance IVV, VIXY adj close; ^VIX, ^VIX3M, ^IRX close"},
              "X6F": {"hyp": HYP["X6F"], "rule": f"x6.zigzag_trades k {X6F_K}, holds {list(X6F_HOLDS)} averaged, net, cost_frac",
                      "proxies": {k: list(v) for k, v in PROXIES.items()}, "data": "yfinance 1m (first-seen cache), daily ATR from the cache"}},
          "is_ann_vol": vol, "marginal_scale": {k: 0.10 / v for k, v in vol.items()},
          "code_sha256": code_sha(), "frozen_at": datetime.now(UTC).isoformat(timespec="seconds")}
    FWD.mkdir(parents=True, exist_ok=True)
    FROZEN.write_text(json.dumps(fz, indent=1))
    return fz


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    r = {"cycle": cycle, "status": status, "read": read, "freeze": freeze}[cmd]()
    print(json.dumps(r, indent=1, default=float)[:4000])
