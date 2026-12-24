"""INTAKE1 / X3: Nasdaq-100 monthly momentum, top N, inverse-vol weights, market-trend filter (external_strategies.md X3).

Registered rule (research/hypotheses_pending/INTAKE1.yaml):
  * Universe on each signal date s (last trading day of the month): point-in-time NDX members (n100tickers change files),
    mapped to STOCK SCANNER security ids (read-only FUNDX extract), with >= L + 1 sessions of adjusted closes up to s.
  * Momentum = adj_close[s - skip] / adj_close[s - L] - 1 (primary L = 126, skip = 0). Top N (primary 5).
  * Weights proportional to 1 / sd(63 daily log returns), summing to 1. No stop-loss.
  * Market filter: ^NDX close[s] > SMA_F(^NDX close)[s] (primary F = 200); otherwise all cash (T-bill, ^IRX).
  * Execution at the close of s + 1 session; buy-and-hold drift until the next execution; a name that stops trading
    goes to cash at its last close. Costs 5 bp per side on traded weight.
  * Returns: daily, in excess of the T-bill.

    python -m ai_trader.research.intake1.x3
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.intake1 import ndx

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "intake1" / "x3"
EXT = ROOT / "data" / "raw" / "ext"
EXT1 = EXT / "intake1"
COST = 5e-4
LS = (63, 126, 189, 252)
NS = (3, 5, 7, 10)
FS = (100, 200)
PRIMARY = (126, 5, 200, 0)


def load_prices() -> tuple[pd.DataFrame, dict]:
    """Adjusted closes (dates x security ids) for every security that was ever a PIT member 2008-2026."""
    tmap = ndx.ticker_map()
    ever = set()
    d = date(2008, 1, 1)
    while d <= date(2026, 12, 31):
        ever |= set(ndx.members(d))
        d = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    sid = {t: ndx.resolve(t, tmap) for t in sorted(ever)}
    sids = sorted({s for s in sid.values() if s})
    px = (pl.scan_parquet(ndx.FUNDX_RAW / "daily.parquet").filter(pl.col("security_id").is_in(sids))
          .select("security_id", "date", "adj_close").collect())
    P = px.pivot(on="security_id", index="date", values="adj_close").sort("date").to_pandas().set_index("date")
    P.index = pd.to_datetime(P.index)
    return P, sid


def yf_close(path: Path, col: str = "close") -> pd.Series:
    d = pl.read_parquet(path).to_pandas()
    s = pd.Series(d[col].to_numpy(), index=pd.to_datetime(d["ts"]).dt.tz_localize(None).dt.normalize())
    return s[~s.index.duplicated(keep="last")].sort_index()


def signal_dates(idx: pd.DatetimeIndex) -> list[pd.Timestamp]:
    s = pd.Series(idx, index=idx)
    return list(s.groupby([idx.year, idx.month]).max())


def run(P: pd.DataFrame, sid: dict, L: int, N: int, F: int, skip: int, *, survivors: bool = False, ew_all: bool = False,
        no_filter: bool = False, ndxc: pd.Series, rf: pd.Series) -> dict:
    idx = P.index
    R = P.pct_change(fill_method=None)
    lr = np.log(P).diff()
    vol = lr.rolling(63, min_periods=40).std()
    nd = ndxc.reindex(idx).ffill()
    sma = nd.rolling(F, min_periods=F).mean()
    sigs = [s for s in signal_dates(idx) if s >= pd.Timestamp("2010-01-01")]
    last_members = {sid[t] for t in ndx.members(date(2026, 12, 21)) if sid.get(t)}
    pos = {s: i for i, s in enumerate(idx)}
    daily = pd.Series(0.0, index=idx)
    invested = pd.Series(False, index=idx)
    turn_cost = pd.Series(0.0, index=idx)
    w_prev = pd.Series(dtype=float)
    holdings = []
    cov = []
    for k, s in enumerate(sigs):
        i = pos[s]
        if i + 1 >= len(idx):
            break
        e = i + 1
        e_next = pos[sigs[k + 1]] + 1 if k + 1 < len(sigs) and pos[sigs[k + 1]] + 1 < len(idx) else len(idx) - 1
        mem = ndx.members(s.date())
        ids = last_members if survivors else {sid[t] for t in mem if sid.get(t)}
        ids = [c for c in ids if c in P.columns]
        ok = [c for c in ids if np.isfinite(P[c].iat[i]) and i - L >= 0 and np.isfinite(P[c].iat[i - L])
              and np.isfinite(vol[c].iat[i])]
        cov.append({"s": str(s.date()), "members": len(mem), "mapped": len(ids), "eligible": len(ok)})
        on = no_filter or (np.isfinite(sma.iat[i]) and nd.iat[i] > sma.iat[i])
        if on and ok:
            if ew_all:
                sel = ok
                w = pd.Series(1.0 / len(sel), index=sel)
            else:
                mom = pd.Series({c: P[c].iat[i - skip] / P[c].iat[i - L] - 1 for c in ok})
                sel = list(mom.sort_values(ascending=False).index[:N])
                iv = 1.0 / vol.loc[s, sel]
                w = iv / iv.sum()
        else:
            sel, w = [], pd.Series(dtype=float)
        # turnover vs drifted previous weights at execution
        allc = sorted(set(w.index) | set(w_prev.index))
        tv = float(np.abs(w.reindex(allc).fillna(0) - w_prev.reindex(allc).fillna(0)).sum())
        turn_cost.iat[e] += tv * COST
        # hold from e (exclusive) to e_next (inclusive)
        seg = idx[e + 1: e_next + 1]
        if len(w) and len(seg):
            rr = R.loc[seg, w.index].fillna(0.0)                 # a name that stops trading: 0 return (cash at last close)
            V = (1 + rr).cumprod().mul(w, axis=1)
            tot = V.sum(axis=1)
            prev = pd.concat([pd.Series([1.0], index=[idx[e]]), tot.iloc[:-1]])
            prev.index = seg
            daily.loc[seg] = (tot / prev.values - 1).values
            invested.loc[seg] = True
            w_prev = V.iloc[-1] / V.iloc[-1].sum()
        else:
            w_prev = pd.Series(dtype=float)
        holdings.append({"s": str(s.date()), "on": bool(on), "sel": [str(c) for c in sel]})
    rfd = rf.reindex(idx).ffill().fillna(0.0)
    gross = daily.where(invested, rfd)                          # cash earns the T-bill
    net = gross - turn_cost
    start = idx[pos[sigs[0]] + 1]
    ex = (net - rfd).loc[start:]
    return {"excess": ex, "net": net.loc[start:], "invested": invested.loc[start:], "coverage": cov, "holdings": holdings,
            "turnover_cost_ann": float(turn_cost.loc[start:].sum() / (len(ex) / 252))}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    P, sid = load_prices()
    ndxc = yf_close(EXT / "IDX_NDX_1d.parquet")
    irx = yf_close(EXT1 / "IDX_IRX_1d.parquet") / 100.0
    rf = (1 + irx) ** (1 / 252) - 1
    res = {}
    streams = {}
    for L in LS:
        for N in NS:
            for F in FS:
                r = run(P, sid, L, N, F, 0, ndxc=ndxc, rf=rf)
                streams[f"L{L}_N{N}_F{F}"] = r["excess"]
                if (L, N, F, 0) == PRIMARY[:3] + (0,):
                    res["primary_coverage"] = r["coverage"]
                    res["primary_holdings"] = r["holdings"]
                    res["primary_turnover_cost_ann"] = r["turnover_cost_ann"]
    streams["primary_skip21"] = run(P, sid, 126, 5, 200, 21, ndxc=ndxc, rf=rf)["excess"]
    streams["survivors_primary"] = run(P, sid, 126, 5, 200, 0, survivors=True, ndxc=ndxc, rf=rf)["excess"]
    streams["ew_members_filter"] = run(P, sid, 126, 5, 200, 0, ew_all=True, ndxc=ndxc, rf=rf)["excess"]
    streams["ew_members_nofilter"] = run(P, sid, 126, 5, 200, 0, ew_all=True, no_filter=True, ndxc=ndxc, rf=rf)["excess"]
    streams["primary_nofilter"] = run(P, sid, 126, 5, 200, 0, no_filter=True, ndxc=ndxc, rf=rf)["excess"]
    # controls on QQQ (adjusted close): buy-and-hold and timing-only (same filter, same execution lag)
    qqq = yf_close(EXT1 / "QQQ_1d.parquet", "adj_close")
    idx = streams["primary_skip21"].index
    qr = qqq.pct_change().reindex(idx).fillna(0.0)
    rfd = rf.reindex(idx).ffill().fillna(0.0)
    nd = ndxc.reindex(P.index).ffill()
    on = (nd > nd.rolling(200, min_periods=200).mean())
    sigs = [s for s in signal_dates(P.index) if s >= pd.Timestamp("2010-01-01")]
    state = pd.Series(np.nan, index=P.index)
    pos = {s: i for i, s in enumerate(P.index)}
    for s in sigs:
        if pos[s] + 1 < len(P.index):
            state.iat[pos[s] + 1] = float(on.loc[s])
    state = state.ffill().shift(1).reindex(idx).fillna(0.0)    # position decided at s, executed at close s+1
    sw = state.diff().abs().fillna(0.0)
    streams["qqq_bh"] = qr - rfd
    streams["qqq_timing"] = (state * qr + (1 - state) * rfd - sw * COST) - rfd
    if (EXT1 / "QQQE_1d.parquet").exists():
        qe = yf_close(EXT1 / "QQQE_1d.parquet", "adj_close")
        streams["qqqe_bh"] = qe.pct_change().reindex(idx) - rfd
    pd.DataFrame(streams).to_parquet(OUT / "streams.parquet")
    (OUT / "meta.json").write_text(json.dumps(res, indent=1, default=str))
    print("x3 done", len(streams), flush=True)


if __name__ == "__main__":
    main()
