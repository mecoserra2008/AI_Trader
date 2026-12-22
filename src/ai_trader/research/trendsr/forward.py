"""TRENDSR forward read H-TRENDSR-F1: the trend-only futures book (V11) marked daily on yfinance closes, forward only.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --name trendsr_fwd -- \
        .venv/Scripts/python.exe -m ai_trader.research.trendsr.forward cycle
    .venv/Scripts/python.exe -m ai_trader.research.trendsr.forward status

Frozen spec (registered, post-hoc, prior 0.2): V11 = the live trends-research book with the trend sleeve only
(0.5 TS-EWMAC {16/64, 32/128, 64/256} + 0.5 cross-sectional z of the 256d return), their normalisation, vol estimate,
vol / drawdown gates, correlation IDM, 10 % buffer, 1280-session warm-up, decided at the close and filled at the next open;
our 46 markets (39 yfinance futures + 7 index proxies), 'cal' roll handling, 1 tick + USD 2.50 per side (both legs on
rolls), compounding from USD 100m in 2005 exactly as the backtest (engine.Cfg(sleeves=("trend",))).

One cycle (idempotent, public data only, no orders, no persistent process):
  1. download the last 3 months of daily bars for every ticker (yfinance, keyless) and merge them over the frozen raw cache
     into data/research/trendsr/forward/raw (newest value per date wins);
  2. rebuild the whole book from the merged data (deterministic);
  3. append to forward/marks_firstseen.jsonl every session dated >= FORWARD_START that is not in it yet (point-in-time:
     the read uses these first-seen marks; later yfinance revisions are kept in forward/marks_latest.parquet only).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.trendsr import data as D
from ai_trader.research.trendsr import engine as E
from ai_trader.research.trendsr import run as R

FWD = D.OUT / "forward"
FRAW = FWD / "raw"
FORWARD_START = pd.Timestamp("2026-12-23")      # first session marked (positions decided at the 2026-12-22 close)
READ_AFTER_WEEKS = 26
FIRST = FWD / "marks_firstseen.jsonl"


def _tickers() -> list[str]:
    return [v[0] for v in D.UNIVERSE.values() if v[0] and v[2] in "FS"] + ["^IRX"]


def refresh() -> dict:
    import yfinance as yf

    FRAW.mkdir(parents=True, exist_ok=True)
    log = {}
    for tk in _tickers():
        assert tk.upper() not in D.FORBIDDEN
        base = D.load_px(tk)
        new = pd.DataFrame()
        for k in range(3):
            try:
                new = yf.Ticker(tk).history(period="3mo", auto_adjust=not tk.endswith("=F"), actions=False)
                break
            except Exception:  # noqa: BLE001
                time.sleep(2 + k)
        frames = []
        if base is not None:
            frames.append(base.reset_index()[["date", "open", "high", "low", "close", "volume"]])
        if new is not None and not new.empty:
            n = new.reset_index()
            n["date"] = pd.to_datetime(n["Date"]).dt.tz_localize(None).dt.normalize()
            frames.append(n[["date", "Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower))
        if not frames:
            log[tk] = "no data"
            continue
        m = pd.concat(frames).dropna(subset=["close"]).drop_duplicates("date", keep="last").sort_values("date")
        m.to_parquet(FRAW / D._fname(tk))
        log[tk] = str(m.date.max().date())
        time.sleep(0.3)
    return log


def _use_forward_raw() -> None:
    """Point the data loader at the merged forward cache first (frozen raw cache stays untouched)."""
    orig = D.raw_path

    def raw_path(tk: str):
        p = FRAW / D._fname(tk)
        return p if p.exists() else orig(tk)

    D.raw_path = raw_path


def book() -> pd.DataFrame:
    _use_forward_raw()
    rf = D.irx()
    fx = R.fx_dict()
    fr, meta0 = R.futures_frames("cal", "FS")
    meta = R.set_costs(meta0, "base")
    cfg = E.Cfg(sleeves=("trend",))
    P = E.build_panel(fr, meta, cfg, fx=fx)
    P.extras.pop("sigs", None)
    s = E.simulate(P, cfg, rf_next=E.rf_accrual(P.dates, rf))
    nav = pd.Series(s["nav"], index=s["dates"])
    base = nav.shift(1)
    df = pd.DataFrame({"net": s["net"], "gross": s["gross"], "cost_frac": pd.Series(s["cost"], index=s["dates"]) / base,
                       "nav": nav, "n_positions": (s["N"] != 0).sum(axis=1)}, index=s["dates"])
    return df


def cycle() -> dict:
    FWD.mkdir(parents=True, exist_ok=True)
    log = refresh()
    df = book()
    df.to_parquet(FWD / "marks_latest.parquet")
    seen = set()
    if FIRST.exists():
        seen = {json.loads(l)["date"] for l in FIRST.read_text(encoding="utf-8").splitlines() if l.strip()}
    added = []
    now = datetime.now(UTC).isoformat(timespec="seconds")
    # only complete sessions: drop the last row if it is today's still-open session (UTC date of the run, before 22:30 UTC)
    last_ok = df.index.max()
    if last_ok.normalize() == pd.Timestamp(datetime.now(UTC).date()) and datetime.now(UTC).hour < 23:
        last_ok = df.index[-2]
    with FIRST.open("a", encoding="utf-8") as f:
        for d, row in df[(df.index >= FORWARD_START) & (df.index <= last_ok)].iterrows():
            k = str(d.date())
            if k in seen:
                continue
            rec = {"date": k, "net": float(row.net), "gross": float(row.gross), "cost_frac": float(row.cost_frac),
                   "nav": float(row.nav), "n_positions": int(row.n_positions), "first_seen": now}
            f.write(json.dumps(rec) + "\n")
            added.append(k)
    out = {"ts": now, "added": added, "last_data": max(v for v in log.values() if v != "no data"), "n_marks": len(seen) + len(added)}
    with (FWD / "cycles.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out))
    return out


def status() -> dict:
    if not FIRST.exists():
        print("no marks yet")
        return {}
    m = pd.DataFrame([json.loads(l) for l in FIRST.read_text(encoding="utf-8").splitlines() if l.strip()])
    r = m.net.to_numpy()
    lr = np.log1p(r)
    t, p = R.nw_t(lr) if len(lr) >= 10 else (float("nan"), float("nan"))
    out = {"n": int(len(m)), "first": m.date.min(), "last": m.date.max(),
           "sharpe": float(r.mean() / r.std() * np.sqrt(252)) if len(r) > 2 and r.std() > 0 else None, "hac_t": t,
           "cost_pct_nav_yr": float(m.cost_frac.mean() * 252 * 100),
           "read_due": str((FORWARD_START + pd.Timedelta(weeks=READ_AFTER_WEEKS)).date())}
    print(json.dumps(out, default=str))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"cycle": cycle, "status": status}[cmd]()
