"""LATERBK later reads (IP-1; frozen at the premise commit). Each read re-runs the parent's frozen construction on data that
accrue after registration and scores the candidate itself on its window; nothing is downloaded here.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name laterbk --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.laterbk.later {voltf|cotx|carryx} [as_of]

LBK-VOLTF-EW4H-L  VOLTF|ew4h|pooled on 2027-01-01 .. 06-30: voltf_data.build_frames (AS_OF patched to 2027-07-01 00:00 UTC,
                  bars written under data/research/laterbk/voltf_fwd) from the kline cache + the lake's flow_3s, then
                  compare_build.build_voltf / load_voltf (CACHE -> laterbk, END -> 2027-06-30): the 105-rule ungated 4 h grid,
                  exit-booked, EW over rules. Supports iff window mean > 0 and one-sided NW (lag 10) p < 0.15; contradicts iff
                  mean < 0 and the mirrored p < 0.15. DATA-FAILED if the grid has bookings on fewer than 120 window days.
                  Refuses before 2027-07-15.
LBK-COTX-ENERGY-L COTX|CHANGE-fade-h5|cls|energy on trades entered 2027-01-01 .. 12-31 (exit by 2027-12-31 + 5 bdays):
                  cotx_data.build_panel (OUT -> laterbk/cotx_fwd) on whatever CFTC / yfinance files are on disk at the read,
                  premise.cotx_trades (cotx_books' frozen definition, trades_R) and premise.cotx_stream; the calendar stream
                  2027-01-01 .. 12-31 scored as above. DATA-FAILED if fewer than 10 energy trades in the window (the raw files
                  need a user refresh). Refuses before 2028-01-31.
LBK-CARRYX1-L     H-CARRYX-1's primary XS payer (universe W, q 0.20, W 7) on 2027-01-01 .. 06-30: carryx.xs' frozen functions
                  on a W panel built like xs.build_W with the end day moved to 2027-07-01 (w_panel below; nothing else changed)
                  from altwk/raw on disk at the read; daily (funding - cost). Supports iff mean > 0 and one-sided NW (lag 7)
                  p < 0.05; contradicts iff mean < 0 and the mirrored p < 0.05. DATA-FAILED if altwk/raw ends before
                  2027-07-01 or fewer than 150 window days are active. Refuses before 2027-07-15.
"""

from __future__ import annotations

import glob
import os
import sys
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from . import common as C

READ_FROM = {"voltf": pd.Timestamp("2027-07-15"), "cotx": pd.Timestamp("2028-01-31"), "carryx": pd.Timestamp("2027-07-15")}
WIN = {"voltf": ("2027-01-01", "2027-06-30"), "cotx": ("2027-01-01", "2027-12-31"), "carryx": ("2027-01-01", "2027-06-30")}


def verdict(x: np.ndarray, lag: int, alpha: float) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    t = C.nw_t(x, lag)
    p_up = C.p_one(t, len(x))
    p_dn = C.p_one(-t, len(x)) if np.isfinite(t) else float("nan")
    v = "supports" if (x.mean() > 0 and p_up < alpha) else ("contradicts" if (x.mean() < 0 and p_dn < alpha) else "inconclusive")
    return {"verdict": v, "n": int(len(x)), "mean": float(x.mean()), "nw_t": t, "p_up": p_up, "p_down": p_dn,
            "sharpe_365": float(x.mean() / x.std(ddof=1) * np.sqrt(365)) if x.std(ddof=1) > 0 else None}


def _refuse(k: str, as_of) -> pd.Timestamp:
    a = pd.Timestamp(as_of or pd.Timestamp.now("UTC").tz_localize(None).normalize())
    if a < READ_FROM[k]:
        raise SystemExit(f"LATERBK {k}: refuses before {READ_FROM[k].date()}")
    return a


def read_voltf(as_of=None) -> dict:
    from ai_trader.research import compare_build as CB
    from ai_trader.research import voltf_data as V

    a = _refuse("voltf", as_of)
    V.AS_OF = datetime(2027, 7, 1, tzinfo=UTC)
    V.OUT = C.guard(C.OUT / "voltf_fwd" / "x").parent
    V.BARS = V.OUT / "bars"
    V.BARS.mkdir(parents=True, exist_ok=True)
    for s in V.UNIVERSE_L:
        try:
            V.build_frames(s)
        except Exception as e:  # noqa: BLE001
            print("frames failed", s, repr(e)[-200:], flush=True)
    CB.CACHE = C.guard(C.OUT / "voltf_fwd" / "cache" / "x").parent
    CB.END = date(2027, 6, 30)
    CB.build_voltf()
    d = CB.load_voltf()
    w0, w1 = WIN["voltf"]
    r = d["r"].loc[w0:w1].fillna(0.0)
    active = int((d["n"].loc[w0:w1].fillna(0) > 0).sum())
    out = {"id": "LBK-VOLTF-EW4H-L", "as_of": str(a.date()), "active_days": active}
    out.update({"verdict": "inconclusive", "data_failed": True} if active < 120 else verdict(r.to_numpy(), 10, 0.15))
    C.save("later_voltf.json", out)
    return out


def read_cotx(as_of=None) -> dict:
    from ai_trader.research import cotx_data as CD

    from . import premise as P

    a = _refuse("cotx", as_of)
    CD.OUT = C.guard(C.OUT / "cotx_fwd" / "x").parent
    p = CD.build_panel()
    t = P.cotx_trades(p)
    t["entry"] = pd.to_datetime(t["entry"])
    w0, w1 = WIN["cotx"]
    e = t[(t.cls == "energy") & (t.entry >= w0) & (t.entry <= w1) & t.R.notna()]
    out = {"id": "LBK-COTX-ENERGY-L", "as_of": str(a.date()), "n_trades": int(len(e))}
    if len(e) < 10:
        out.update({"verdict": "inconclusive", "data_failed": True})
    else:
        s = P.cotx_stream(e, pd.Timestamp(w1) + pd.offsets.BDay(5))
        s = s.reindex(pd.date_range(w0, pd.Timestamp(w1) + pd.offsets.BDay(5), freq="D")).fillna(0.0)
        out.update(verdict(s.to_numpy(), 10, 0.15))
    C.save("later_cotx.json", out)
    return out


def w_panel(end: date):
    """carryx.xs.build_W with d1 = end (line for line otherwise)."""
    import polars as pl

    from ai_trader.research.carryx import xs as X

    syms = sorted(os.path.basename(f)[:-8] for f in glob.glob(str(X.ALTWK / "k15" / "*.parquet")))
    syms = [s for s in syms if s != "SPYUSDT"]
    d0 = (date(2024, 12, 1) - X.EPOCH).days
    d1 = (end - X.EPOCH).days
    parts = []
    for a in range(0, len(syms), 40):
        bars, fund = {}, {}
        for s in syms[a: a + 40]:
            d = pl.read_parquet(X.ALTWK / "k15" / f"{s}.parquet", columns=["ts", "close", "turnover"]).unique("ts", keep="last").sort("ts")
            bars[s] = (d["ts"].to_numpy().astype(np.int64), d["close"].to_numpy().astype(float), d["turnover"].to_numpy().astype(float))
            fp = X.ALTWK / "funding" / f"{s}.parquet"
            if fp.is_file():
                g = pl.read_parquet(fp).unique("ts", keep="last").sort("ts")
                fund[s] = (g["ts"].to_numpy().astype(np.int64), g["rate"].to_numpy().astype(float))
        parts.append(X._from_bars(syms[a: a + 40], bars, fund, d0, d1, 15 * 60_000))
        del bars
    return X.Daily([s for p in parts for s in p.syms], parts[0].days, np.hstack([p.C for p in parts]), np.hstack([p.fresh for p in parts]),
                   np.hstack([p.turn for p in parts]), np.hstack([p.F for p in parts]), np.concatenate([p.first for p in parts]),
                   {k: v for p in parts for k, v in p.fund.items()})


def read_carryx(as_of=None) -> dict:
    import polars as pl

    from ai_trader.research.carryx import xs as X

    a = _refuse("carryx", as_of)
    last = max((pl.read_parquet(f, columns=["ts"])["ts"].max() for f in glob.glob(str(X.ALTWK / "funding" / "*.parquet"))), default=0)
    out = {"id": "LBK-CARRYX1-L", "as_of": str(a.date()), "funding_last_ms": int(last or 0)}
    if not last or int(last) < int(datetime(2027, 7, 1, tzinfo=UTC).timestamp() * 1000):
        out.update({"verdict": "inconclusive", "data_failed": True, "why": "altwk/raw not refreshed through 2027-07-01 (user)"})
        C.save("later_carryx.json", out)
        return out
    dl = w_panel(date(2027, 7, 1))
    M30 = X.med30(dl.turn)
    Bt = X.betas(dl)
    q, w = X.PRIMARY
    S = X.signal(dl, w)
    E = X.eligibility(dl, S, "W", M30)
    b = X.run_book(dl, S, E, Bt, M30, q)
    lo = (date(2027, 1, 1) - X.EPOCH).days
    hi = (date(2027, 6, 30) - X.EPOCH).days
    k = (b.days >= lo) & (b.days <= hi)
    act = int(((b.n_long[k] + b.n_short[k]) > 0).sum())
    out["active_days"] = act
    out.update({"verdict": "inconclusive", "data_failed": True} if act < 150 else verdict((b.funding - b.cost)[k], X.NW_LAG, 0.05))
    C.save("later_carryx.json", out)
    return out


if __name__ == "__main__":
    k = sys.argv[1]
    print({"voltf": read_voltf, "cotx": read_cotx, "carryx": read_carryx}[k](sys.argv[2] if len(sys.argv) > 2 else None))
