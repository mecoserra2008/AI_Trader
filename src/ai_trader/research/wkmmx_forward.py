"""WKMMX forward-only books H-WKMMX-19 / H-WKMMX-20 (family WKMMX_F). No runner: this scores finished weekends only.

    uv run python -m ai_trader.research.wkmmx_forward klines --since 2026-12-11      (Bybit public 1 m klines, resumable)
    uv run python -m ai_trader.research.wkmmx_forward eval --since 2026-12-11 --min-weekends 8
        -> data/research/wkmmx/fwd/eval.json (+ rows.parquet). Prints only the weekend count until >= min-weekends exist.

Books (frozen at registration, 2026-12-12 18:57 UTC):
    F1 = geometric grid, 50 bp levels, one lot per level, no recentre, re-anchored every 60 min on the weekend VWAP-to-date
         (wkmmf_run._grid_vwap), reduce-only on both sides while bvc_vpin50_pct >= 0.6616 (WKMMF's frozen theta).
    F2 = geometric grid, 16 sigma_W levels, no recentre, anchored at P_ref for the whole weekend (wkmmf_sim.simulate_grid),
         reduce-only while H_local (DFA, W = 240, 15 min updates) >= 0.507 (WKMM's frozen theta).
Frozen WKMM fill model and the 97-book universe (data/research/wkmm/calib.json mm_universe); a book enters a weekend if
its W_q coverage >= 0.8, sigma_W (median sd of 1 m W_q returns, previous <= 4 weekends, >= 2) and P_ref exist, as in WKMM.
History before 2026-12-11 comes from the WKMM panel / k1m and the WKMMF BVC files (for sigma_W, the VPIN bucket size and
the VPIN percentile reference). The WKMM pipeline is capped at Friday 2026-12-11 and the shared NYSE calendar ends in
2026, so this module downloads its own forward klines and carries the 2027 NYSE holidays it needs.
Test: per-weekend mean net over books, NW (lag 2) t over the first `min_weekends` complete weekends, one-sided 5%, Holm
over the two ids; supports iff mean > 0 with Holm p < 0.05, contradicts iff mean < 0, else inconclusive.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_data as wd
from ai_trader.research import wkmm_hurst as wh
from ai_trader.research import wkmm_replay as wr
from ai_trader.research import wkmm_study as ws
from ai_trader.research import wkmmf_flow as wf
from ai_trader.research import wkmmf_run as wrun
from ai_trader.research import wkmmf_sim as sim
from ai_trader.research import wkmmx_common as xc

FWD = xc.OUT / "fwd"
NY = ZoneInfo("America/New_York")
SINCE = date(2026, 12, 11)
BVC_THETA = 0.661558985710144
H_THETA = 0.507
F1 = sim.Grid("F1", "geom", "bp", 50.0, "vwap", "none")
F2 = sim.Grid("F2", "geom", "sigma", 16.0, "pref", "none")
HOL_2027 = {date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31), date(2027, 6, 18),
            date(2027, 7, 5), date(2027, 9, 6), date(2027, 11, 25), date(2027, 12, 24)}


def is_holiday(d: date) -> bool:
    if d.year >= 2027:
        return d in HOL_2027
    return d in wd.NYSE_HOLIDAYS.get(d.year, frozenset())


def trading_day(d: date) -> bool:
    return d.weekday() < 5 and not is_holiday(d)


def times(fri: date, aclass: str, region: str = "") -> dict[str, pd.Timestamp]:
    """WKMM clock (wkmm_study.weekend_times) with a 2027 fallback (16:00 ET closes; no early closes in the window)."""
    try:
        return ws.weekend_times(fri, aclass, region)
    except (ValueError, KeyError):
        pass
    ltd = fri
    while not trading_day(ltd):
        ltd -= timedelta(days=1)
    et = lambda d, h, m=0: pd.Timestamp(datetime.combine(d, time(h, m), NY)).tz_convert(UTC)
    utc = lambda d, h, m=0: pd.Timestamp(datetime(d.year, d.month, d.day, h, m, tzinfo=UTC))
    sun, mon = fri + timedelta(days=2), fri + timedelta(days=3)
    if aclass in ("us_stock", "etf"):
        t_c = et(ltd, 16)
    elif aclass == "asia_equity":
        hh, mm = {"KR": (6, 30), "HK": (8, 0), "CN": (7, 0)}.get(region, (8, 0))
        t_c = utc(ltd, hh, mm)
    else:
        t_c = et(ltd, 17)
    return {"t_c": t_c, "ws": et(fri, 20), "sat12": et(fri + timedelta(days=1), 12), "t1": utc(sun, 0), "te": et(sun, 17),
            "t_open": utc(mon, 14, 35)}


def window(fri: date, start_hour: int) -> tuple[datetime, datetime]:
    start_day = fri - timedelta(days=1) if is_holiday(fri) else fri
    mon = fri + timedelta(days=3)
    end_day = mon + timedelta(days=1) if is_holiday(mon) else mon
    return (datetime(start_day.year, start_day.month, start_day.day, start_hour, tzinfo=UTC),
            datetime(end_day.year, end_day.month, end_day.day, 16, tzinfo=UTC))


def wq_slice(fri: date) -> slice:
    """W_q inside the tick-window minute axis [Fri 19:00 UTC, Mon 14:40 UTC) (wkmmf_flow.wq_slice with the 2027 clock)."""
    from ai_trader.research.wkmmf_ticks import window as tick_window
    t0, _ = tick_window(fri)
    tw = times(fri, "us_stock")
    off = int((tw["ws"] - t0) / pd.Timedelta(minutes=1))
    return slice(off, off + int((tw["te"] - tw["ws"]) / pd.Timedelta(minutes=1)))


def universe() -> pd.DataFrame:
    cal = json.loads((ws.OUT / "calib.json").read_text(encoding="utf-8"))
    u = ws.universe().set_index("symbol")
    syms = [s for s in cal["mm_universe"] if "SPY" not in s.upper()]
    return u.loc[syms]


def fridays(since: date, now: datetime | None = None) -> list[date]:
    now = now or datetime.now(UTC)
    out, d = [], since
    while window(d, 12)[1] <= now:
        out.append(d)
        d += timedelta(days=7)
    return out


def _kpath(fri: date, sym: str):
    return FWD / "k1m" / fri.isoformat() / f"{sym}.parquet"


def klines(since: date, workers: int = 4) -> None:
    u = universe()
    jobs = [(s, f) for f in fridays(since) for s in u.index if not _kpath(f, s).is_file()]
    print(f"{len(jobs)} symbol-weekends to fetch", flush=True)

    def one(job):
        s, f = job
        reg = u.region.get(s, "")
        start, end = window(f, 0 if isinstance(reg, str) and reg in ("KR", "HK", "CN") else 12)
        df = wd.klines_1m(s, start, end)
        p = _kpath(f, s)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(p, index=False)
        return s, f, len(df)
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            if i % 50 == 0:
                print(i, r, flush=True)


def load_bars(sym: str, fri: date) -> pd.DataFrame:
    p = _kpath(fri, sym)
    if p.is_file():
        df = pd.read_parquet(p)
    else:
        df = ws.load_k1m(sym)
        df = df[df.fri == fri.isoformat()] if len(df) else df
    if not len(df):
        return df
    df["t"] = pd.to_datetime(df.t, utc=True)
    return df.sort_values("t").reset_index(drop=True)


def sym_week(sym: str, fri: date, aclass: str, region: str) -> dict | None:
    b = load_bars(sym, fri)
    if not len(b):
        return None
    tt = times(fri, aclass, region)
    tw = times(fri, "us_stock")
    wq = b[(b.t >= tw["ws"]) & (b.t < tw["te"])]
    n = int((tw["te"] - tw["ws"]) / pd.Timedelta(minutes=1))
    g = ws.grid_close(b, tw["ws"], tw["te"])
    r1 = np.diff(np.log(g.values))
    tc = (b.t.values.astype("datetime64[ns]").astype("int64"), b.c.values)
    return {"bars": b, "cover": len(wq) / n, "p_ref": ws.price_at(tc, tt["t_c"], 15),
            "sig_sd": float(np.nanstd(r1)) if np.isfinite(r1).sum() > 30 else np.nan, "turn_wq": float(wq.to.sum())}


def history(fri: date, sym: str, fwd_stats: dict) -> tuple[float, float]:
    """(sigma_W, VPIN bucket USD) from the previous <= 4 weekends: WKMM panel rows before 2026-12-11, then forward."""
    panel = _panel()
    p = panel[(panel.symbol == sym) & (panel.fri < fri) & panel.complete & (panel.cover >= ws.MIN_COVER)]
    prev = [(r.fri, r.sig_wq_sd, r.turn_wq) for r in p.itertuples() if r.fri < SINCE]
    prev += [(f, d["sig_sd"], d["turn_wq"]) for (s, f), d in fwd_stats.items() if s == sym and f < fri and d["cover"] >= ws.MIN_COVER]
    prev = sorted(prev)[-4:]
    sig = float(np.median([x[1] for x in prev])) if len(prev) >= 2 else np.nan
    tw = times(fri, "us_stock")
    n = (tw["te"] - tw["ws"]) / pd.Timedelta(minutes=1)
    tv = [x[2] for x in prev if x[2] > 0]
    vb = float(wf.BUCKET_MIN * np.median(tv) / n) if tv else np.nan
    return sig, vb


_P: dict = {}


def _panel() -> pd.DataFrame:
    if "p" not in _P:
        p = pd.read_parquet(ws.OUT / "panel.parquet")
        p["fri"] = pd.to_datetime(p.fri).dt.date
        _P["p"] = p
    return _P["p"]


def bvc_hist(sym: str, before: date, fwd_vals: dict) -> np.ndarray:
    vals = []
    for f in sorted((wf.OUT / "bvc").glob("*.parquet")):
        d = date.fromisoformat(f.stem)
        if d >= min(before, SINCE):
            continue
        x = pd.read_parquet(f, columns=["symbol", "bvc_vpin50"])
        v = x[x.symbol == sym].bvc_vpin50.values
        vals.append(v[np.isfinite(v)])
    vals += [v for (s, f), v in fwd_vals.items() if s == sym and f < before]
    return np.sort(np.concatenate(vals)) if vals else np.zeros(0)


def build_weekend(fri: date, u: pd.DataFrame, li: pd.DataFrame, fwd_stats: dict, fwd_bvc: dict):
    tw = times(fri, "us_stock")
    idx = pd.date_range(tw["ws"], tw["te"] - pd.Timedelta(minutes=1), freq="1min")
    T = len(idx)
    keep, O, H, L, C, sig, pref, vwap, bvc = [], [], [], [], [], [], [], [], []
    for s in u.index:
        reg = u.region.get(s, "")
        d = sym_week(s, fri, u.aclass[s], reg if isinstance(reg, str) else "")
        if d is None:
            continue
        fwd_stats[(s, fri)] = d
        sg, vb = history(fri, s, fwd_stats)
        if d["cover"] < ws.MIN_COVER or not np.isfinite(sg) or sg <= 0 or not np.isfinite(d["p_ref"]):
            continue
        b = d["bars"].set_index("t")
        b = b[~b.index.duplicated()]
        g = b.reindex(idx)
        c = g.c.copy()
        prev = b[b.index < idx[0]].c
        if pd.isna(c.iloc[0]) and len(prev):
            c.iloc[0] = prev.iloc[-1]
        c = c.ffill()
        if c.isna().any():
            continue
        has = (g.v.fillna(0) > 0).values
        keep.append(s)
        O.append(np.where(has, g.o.values, c.values))
        H.append(np.where(has, g.h.values, c.values))
        L.append(np.where(has, g.l.values, c.values))
        C.append(c.values)
        sig.append(sg)
        pref.append(d["p_ref"])
        to, v = np.nan_to_num(g.to.values.astype(float)), np.nan_to_num(g.v.values.astype(float))
        ct, cv = np.cumsum(to), np.cumsum(v)
        vw = np.where(cv > 0, ct / np.where(cv > 0, cv, 1), np.nan)
        vwap.append(np.where(np.isfinite(vw), vw, c.values))
        fb = wf.bvc_features(d["bars"], fri, vb, sg)["bvc_vpin50"][wq_slice(fri)][:T]
        ref = bvc_hist(s, fri, fwd_bvc)
        pct = np.full(T, np.nan)
        ok = np.isfinite(fb)
        if len(ref):
            pct[ok] = np.searchsorted(ref, fb[ok], side="right") / len(ref)
        fwd_bvc[(s, fri)] = fb[ok]
        bvc.append(pct)
    if not keep:
        return None, None, None
    lk = li.loc[keep]
    fee = lk.fee.values
    bk = wr.Book(keep, idx, np.array(O).T, np.array(H).T, np.array(L).T, np.array(C).T, np.array(sig), np.array(pref),
                 lk.lot.values.astype(float), lk.tick.values.astype(float), lk.half_spread.values.astype(float),
                 np.array([wr.MAKER[f] for f in fee]), np.array([wr.TAKER[f] for f in fee]), list(lk.aclass.values))
    return bk, np.array(vwap).T, np.array(bvc).T


def books_for(bk, vw: np.ndarray, bvc: np.ndarray) -> dict[str, dict]:
    g1 = np.where(np.isfinite(bvc), bvc, -np.inf) >= BVC_THETA
    h = wh.h_local(bk.C, 240)
    g2 = np.where(np.isfinite(h), h, -np.inf) >= H_THETA
    return {"F1": wrun._grid_vwap(bk, F1, vw, gate_bid=g1, gate_ask=g1),
            "F2": sim.simulate_grid(bk, F2, gate_bid=g2, gate_ask=g2)}


def evaluate(since: date, min_weekends: int) -> dict:
    u = universe()
    li = wr.lot_info()
    frs = [f for f in fridays(since) if all(_kpath(f, s).is_file() for s in u.index)]
    print(f"complete forward weekends with klines: {len(frs)} (need {min_weekends})", flush=True)
    if len(frs) < min_weekends:
        return {"n_weekends": len(frs), "status": "waiting"}
    frs = frs[:min_weekends]
    fwd_stats: dict = {}
    fwd_bvc: dict = {}
    rows = []
    for fri in frs:
        bk, vw, bvc = build_weekend(fri, u, li, fwd_stats, fwd_bvc)
        if bk is None:
            continue
        for name, r in books_for(bk, vw, bvc).items():
            rows += sim.rows_from(bk, r, fri, "forward", name)
    df = pd.DataFrame(rows)
    FWD.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FWD / "rows.parquet", index=False)
    res = {"weekends": [f.isoformat() for f in frs], "ids": {}}
    p = {}
    for hid, nm in (("H-WKMMX-19", "F1"), ("H-WKMMX-20", "F2")):
        wk = df[df.strat == nm].groupby("fri").net.mean()
        m = xc.nw(wk.values)
        res["ids"][hid] = {"book": nm, **m, "summary": xc.summarize(df[df.strat == nm])}
        p[hid] = m["p_up"]
    adj = ws.holm(p)
    for hid, d in res["ids"].items():
        d["p_holm"] = adj[hid]
        d["verdict"] = xc.verdict(d["mean"] > 0, d["p_holm"], d["n"], min_w=min_weekends)
    (FWD / "eval.json").write_text(json.dumps(res, indent=1, default=xc.js), encoding="utf-8")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["klines", "eval", "list"])
    ap.add_argument("--since", default=SINCE.isoformat())
    ap.add_argument("--min-weekends", type=int, default=8)
    a = ap.parse_args(argv)
    since = date.fromisoformat(a.since)
    if since < SINCE:
        raise SystemExit("forward ids are scored only on weekends with Friday >= 2026-12-11")
    if a.cmd == "klines":
        klines(since)
    elif a.cmd == "list":
        print([f.isoformat() for f in fridays(since)])
    else:
        print(json.dumps(evaluate(since, a.min_weekends), indent=1, default=xc.js))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())