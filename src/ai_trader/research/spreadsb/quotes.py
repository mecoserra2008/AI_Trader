"""SPREADSB quote re-mark (H-SB-8) and recorded quoted spreads (H-SB-7 inputs).

Reads the spreadmm 1 s L1 recorder (data/research/spreadmm/forward/rec/<date>/rows_*.parquet: bid, ask, sizes, print
high / low, taker notional per second) for the PAXG / IBIT legs (recorded since 2026-12-09 12:01 UTC) and EWY / KODEX200
(since 23:34 UTC), builds 5m bars aligned with Bybit's kline grid, and compares them with the 5m last-price klines:
  (i)  on no-print bars of the thin leg: |last close - L1 mid| vs half the quoted spread;
  (ii) the frozen H-ED-5 VECM edge from L1 mids vs from last prices (same bars, same model);
  (iii) the frozen rule's trades on the window, filled at the last price (backtest) vs at the touch (taker buy at the ask,
       sell at the bid) and the half-spread haircut that implies.
Read-only on the recorder files.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ai_trader.research.ecmdtw import core as E
from ai_trader.research.ecmdtw import forward as EF
from ai_trader.research.spreads2 import core as C
from ai_trader.research.spreadsb import data as D

REC = C.ROOT / "data" / "research" / "spreadmm" / "forward" / "rec"
OUT = D.OUT / "quotes"
PAIRS = {"PAXG_USDC": ("PAXGUSDT", "PAXGPERP"), "IBIT_BTC": ("IBITUSDT", "BTCUSDT")}
THIN = {"PAXG_USDC": "PAXGPERP", "IBIT_BTC": "IBITUSDT"}


def rec_rows(syms: tuple[str, ...]) -> pd.DataFrame:
    fr = []
    for f in sorted(REC.glob("*/rows_*.parquet")):
        try:
            d = pd.read_parquet(f, columns=["t", "symbol", "bid", "ask", "bid_size", "ask_size", "mid", "high", "low",
                                            "buy_notional", "sell_notional", "n_buy", "n_sell"])
        except (OSError, ValueError):  # a file being written by the recorder, or truncated: skip it
            continue
        d = d[d.symbol.isin(syms)]
        if len(d):
            fr.append(d)
    if not fr:
        return pd.DataFrame()
    r = pd.concat(fr, ignore_index=True)
    r["ts"] = pd.to_datetime(r.t.astype("int64"), unit="s", utc=True)
    return r.sort_values(["symbol", "ts"]).reset_index(drop=True)


def bars5(r: pd.DataFrame, sym: str) -> pd.DataFrame:
    """5m bars keyed by the bar OPEN time (Bybit kline convention): touch at the bar's last recorded second, prints."""
    x = r[r.symbol == sym].set_index("ts")
    if x.empty:
        return pd.DataFrame()
    g = x.groupby(x.index.floor("5min"))
    out = pd.DataFrame({"bid": g.bid.last(), "ask": g.ask.last(), "mid": g.mid.last(), "bid_size": g.bid_size.last(),
                        "ask_size": g.ask_size.last(), "n_prints": g.n_buy.sum() + g.n_sell.sum(),
                        "notional": g.buy_notional.sum() + g.sell_notional.sum(), "secs": g.mid.count()})
    out["spread_bp"] = (out.ask - out.bid) / out.mid * 1e4
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def _legs_from(pa: np.ndarray, pb: np.ndarray) -> E.Legs:
    uA, uB = np.log(pa), np.log(pb)
    one = np.ones(len(pa))
    return E.Legs(uA, uB, np.r_[np.nan, np.diff(uA)], np.r_[np.nan, np.diff(uB)], one, one.copy(), pa, pb)


def pair_window(pid: str, r: pd.DataFrame) -> dict:
    a, b = PAIRS[pid]
    thin = THIN[pid]
    fz = json.loads((E.OUT / "forward" / "freeze.json").read_text(encoding="utf-8"))["pairs"][pid]
    m = EF._load(fz["vecm"])
    T, margin = int(fz["T"]), float(fz["margin"])
    ca, cb = fz["levels"]["MT"]
    cta, ctb = fz["levels"]["TT"]
    qa, qb = bars5(r, a), bars5(r, b)
    ka = D.load(f"recwin_5m_{a}").set_index("event_ts")
    kb = D.load(f"recwin_5m_{b}").set_index("event_ts")
    idx = qa.index.intersection(qb.index).intersection(ka.index).intersection(kb.index)
    idx = idx[(qa.secs.reindex(idx) >= 200).to_numpy() & (qb.secs.reindex(idx) >= 200).to_numpy()]
    if len(idx) < 20:
        return {"pid": pid, "bars": int(len(idx)), "note": "too few recorded bars"}
    qa, qb, ka, kb = qa.reindex(idx), qb.reindex(idx), ka.reindex(idx), kb.reindex(idx)
    q_thin, k_thin = (qa, ka) if thin == a else (qb, kb)
    noprint = ~(k_thin.volume.to_numpy(float) > 0)
    dev = np.abs(k_thin.close.to_numpy() / q_thin.mid.to_numpy() - 1) * 1e4
    half = q_thin.spread_bp.to_numpy() / 2
    outside = dev > half + 1e-9
    k_out, n_np = int((outside & noprint).sum()), int(noprint.sum())
    lo, hi = wilson(k_out, n_np)
    # (ii) edges: last vs mid, frozen model
    La = _legs_from(ka.close.to_numpy(float), kb.close.to_numpy(float))
    Lm = _legs_from(qa.mid.to_numpy(float), qb.mid.to_numpy(float))
    hedge = -np.ones(len(idx))
    el = E.edge_bp(*E.forecast(m, La, E.zseries(La, m.beta, m.mu), [T])[T], La, hedge)
    em = E.edge_bp(*E.forecast(m, Lm, E.zseries(Lm, m.beta, m.mu), [T])[T], Lm, hedge)
    ok = np.isfinite(el) & np.isfinite(em) & (np.arange(len(idx)) > m.p + 1) & (np.abs(el) > 1.0)
    ratio = np.abs(em[ok]) / np.abs(el[ok])
    from scipy.stats import binomtest

    nlt = int((ratio < 1).sum())
    sign_p = float(binomtest(nlt, int(len(ratio)), 0.5, alternative="greater").pvalue) if len(ratio) else float("nan")
    rt = 2 * (ca + cb)
    # (iii) the frozen rule on the window (last-price signals as the backtest / scorer), filled 3 ways
    live = np.ones(len(idx), bool)
    out_tr = []
    for label, e_sig in (("last_signal", el), ("mid_signal", em)):
        tr = C.find_trades(-e_sig, np.full(len(idx), rt), live, margin, T, 0, len(idx))
        for i, x, s in tr:
            f = i + 1
            last = 1e4 * s * ((ka.close.iloc[x] / ka.close.iloc[f] - 1) - (kb.close.iloc[x] / kb.close.iloc[f] - 1))
            mid = 1e4 * s * ((qa.mid.iloc[x] / qa.mid.iloc[f] - 1) - (qb.mid.iloc[x] / qb.mid.iloc[f] - 1))
            # taker at the touch: long A buys A at ask, sells at bid; short B sells B at bid, buys back at ask
            if s > 0:
                ta = qa.bid.iloc[x] / qa.ask.iloc[f] - 1
                tb = -(qb.ask.iloc[x] / qb.bid.iloc[f] - 1)
            else:
                ta = -(qa.ask.iloc[x] / qa.bid.iloc[f] - 1)
                tb = qb.bid.iloc[x] / qb.ask.iloc[f] - 1
            touch = 1e4 * (ta + tb)
            fees_tt = 2 * (D_FEE(a) + D_FEE(b))
            out_tr.append({"signal": label, "entry": str(idx[f]), "exit": str(idx[x]), "side": int(s),
                           "edge_bp": float(-e_sig[i] * s), "last_gross_bp": float(last), "mid_gross_bp": float(mid),
                           "touch_gross_bp": float(touch), "touch_net_bp": float(touch - fees_tt),
                           "last_net_MT_bp": float(last - rt), "last_net_TT_bp": float(last - 2 * (cta + ctb)),
                           "thin_printed_entry": bool(not noprint[f]), "thin_printed_exit": bool(not noprint[x])})
    return {"pid": pid, "thin": thin, "from": str(idx[0]), "to": str(idx[-1]), "bars": int(len(idx)),
            "noprint_bars": n_np, "noprint_outside_half_spread": k_out,
            "share_outside": k_out / n_np if n_np else None, "wilson95": [lo, hi],
            "dev_bp_noprint_median": float(np.median(dev[noprint])) if n_np else None,
            "dev_bp_print_median": float(np.median(dev[~noprint])) if (~noprint).any() else None,
            "half_spread_bp_median": float(np.nanmedian(half)), "quoted_spread_bp_median_thin": float(np.nanmedian(q_thin.spread_bp)),
            "edge_pairs": int(len(ratio)), "ratio_median": float(np.median(ratio)) if len(ratio) else None,
            "ratio_lt1": nlt, "sign_p": sign_p, "edge_last_abs_median": float(np.median(np.abs(el[ok]))) if ok.any() else None,
            "edge_mid_abs_median": float(np.median(np.abs(em[ok]))) if ok.any() else None, "rt_MT_bp": rt,
            "trades": out_tr, "stale_haircut_bp": float(np.median(dev[noprint])) if n_np else None}


def D_FEE(sym: str) -> float:
    return C.FEES[C.fee_class(sym)][1]


def session_of(ts: pd.DatetimeIndex) -> np.ndarray:
    """KRX open (00:00-06:30 UTC weekdays), NYSE open (09:30-16:00 America/New_York weekdays), weekend, both closed."""
    ny = ts.tz_convert("America/New_York")
    mins_ny = ny.hour * 60 + ny.minute
    wk = ts.dayofweek >= 5
    krx = (~wk) & ((ts.hour * 60 + ts.minute) < 390)
    nyse = (ny.dayofweek < 5) & (mins_ny >= 570) & (mins_ny < 960)
    return np.where(krx, "krx", np.where(nyse, "nyse", np.where(wk, "weekend", "closed")))


def session_spreads(r: pd.DataFrame, syms=("EWYUSDT", "KODEX200USDT")) -> dict:
    out = {}
    for s in syms:
        x = r[r.symbol == s].dropna(subset=["bid", "ask"])
        if x.empty:
            out[s] = {}
            continue
        sp = (x.ask - x.bid) / ((x.ask + x.bid) / 2) * 1e4
        ses = session_of(pd.DatetimeIndex(x.ts))
        d = {}
        for k in ("krx", "nyse", "closed", "weekend", "all"):
            m = (ses == k) if k != "all" else np.ones(len(x), bool)
            if m.sum():
                d[k] = {"minutes": float(m.sum() / 60), "spread_bp_median": float(np.median(sp[m])),
                        "spread_bp_p90": float(np.percentile(sp[m], 90)),
                        "l1_usd_median": float(np.median(((x.bid * x.bid_size + x.ask * x.ask_size) / 2)[m])),
                        "prints_per_min": float((x.n_buy + x.n_sell)[m].sum() / (m.sum() / 60)),
                        "from": str(x.ts[m].min()), "to": str(x.ts[m].max())}
        out[s] = d
    return out


def book_depth() -> dict:
    f = D.RAW / "books.jsonl"
    if not f.is_file():
        return {}
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("bids", "asks")} for r in rows])
    df["ts"] = pd.to_datetime(df.ts, utc=True)
    df["session"] = session_of(pd.DatetimeIndex(df.ts))
    cols = ["spread_bp", "l1_bid_usd", "l1_ask_usd", "depth_usd_10bp", "depth_usd_25bp", "depth_usd_50bp", "depth_usd_100bp"]
    out = {}
    for (s, ses), g in df.groupby(["symbol", "session"]):
        out.setdefault(s, {})[ses] = {"n": int(len(g)), **{c: float(g[c].median()) for c in cols if c in g}}
    return out


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    r = rec_rows(tuple(sorted({s for v in PAIRS.values() for s in v} | {"EWYUSDT", "KODEX200USDT"})))
    res = {"rec_from": str(r.ts.min()) if len(r) else None, "rec_to": str(r.ts.max()) if len(r) else None,
           "pairs": {pid: pair_window(pid, r) for pid in PAIRS}, "session_spreads": session_spreads(r),
           "books": book_depth()}
    (OUT / "quotes.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    res = run()
    for pid, d in res["pairs"].items():
        print(pid, {k: v for k, v in d.items() if k != "trades"})
        for t in d.get("trades", []):
            print("  ", t)
    print(json.dumps(res["session_spreads"], indent=1, default=float)[:3000])
