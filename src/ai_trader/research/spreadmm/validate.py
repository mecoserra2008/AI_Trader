"""Validate the 3 s candle fill model against a tick-level replay on one day (2026-11-13, inside CAL).

Reference (tick): every 3 s decision time T, a $25 post-only order joins the best bid (and, separately, the best ask) of
the archived ob200 book at T (1 s L1 from part-book); queue ahead = the real L1 size at T. It is live during (T, T + 3 s]
and fills on any public trade print strictly through its price, or once aggressor volume at its price has consumed the
queue ahead (no cancellation credit). Markout: ob200 mid 60 s after T + 3 s.
Model (3 s): the same order on the lake's flow_3s candle with the reconstructed touch and the depth-ratio queue (the
simulator's rules). The comparison is the fill probability and the markout of filled orders.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.validate
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research.spreadmm import data as D
from ai_trader.research.spreadmm.fills import Order, maker_fill

DAY = "2026-11-13"


def tick_reference(sym: str, day: str = DAY) -> pd.DataFrame:
    l1 = pd.read_parquet(D.OUT / "l1" / f"{sym}_{day}.parquet")
    l1["t"] = (l1.ts // 1000).astype(np.int64)
    l1 = l1.drop_duplicates("t", keep="last").set_index("t")
    tr = D.trades_tape(sym, day)
    tr["t_ms"] = tr.ts_ms
    d0 = int(pd.Timestamp(day, tz="UTC").timestamp())
    Ts = np.arange(d0 + 3, d0 + 86400 - 63, 3)
    Ts = Ts[np.isin(Ts, l1.index)]
    tt = tr.t_ms.to_numpy()
    px = tr.price.to_numpy()
    sz = tr["size"].to_numpy()
    sell = (tr.side == "Sell").to_numpy()
    out = []
    mids = l1.mid
    for T in Ts:
        b, a = l1.at[T, "bid1"], l1.at[T, "ask1"]
        qb, qa = l1.at[T, "bid1_size"] * b, l1.at[T, "ask1_size"] * a
        lo_i, hi_i = np.searchsorted(tt, T * 1000, "right"), np.searchsorted(tt, (T + 3) * 1000, "right")
        p, s, sl = px[lo_i:hi_i], sz[lo_i:hi_i], sell[lo_i:hi_i]
        tick = 1e-9 + 0.5 * (a - b)  # one-tick books: half a tick tolerance
        through_b = bool(np.any(p < b - 1e-9))
        through_a = bool(np.any(p > a + 1e-9))
        at_b = float((p[sl & (np.abs(p - b) < tick)] * s[sl & (np.abs(p - b) < tick)]).sum())
        at_a = float((p[~sl & (np.abs(p - a) < tick)] * s[~sl & (np.abs(p - a) < tick)]).sum())
        fb = through_b or at_b > qb
        fa = through_a or at_a > qa
        m60 = mids.get(T + 63, np.nan)
        out.append((T, fb, fa, b, a, m60, mids.get(T, np.nan)))
    r = pd.DataFrame(out, columns=["t", "fill_bid", "fill_ask", "bid", "ask", "mid60", "mid0"])
    r["mo60_bid"] = np.where(r.fill_bid, (r.mid60 - r.bid) / r.bid * 1e4, np.nan)
    r["mo60_ask"] = np.where(r.fill_ask, (r.ask - r.mid60) / r.ask * 1e4, np.nan)
    return r


def candle_model(sym: str, day: str = DAY) -> pd.DataFrame:
    d0 = D.utc(day)
    fl = D.load_leg(sym, d0, d0 + pd.Timedelta("1D"), d0 + pd.Timedelta("2D"))
    fl = fl[np.isfinite(fl.mid) & (fl.mid > 0)].reset_index(drop=True)
    sp = D.specs([sym], d0 + pd.Timedelta("2D"))[sym]
    bid, ask = D.touch(fl.mid.to_numpy(), fl.spread_bps.to_numpy(), sp.tick)
    ratio = D.load_l1cal().get(sym, {}).get("ratio", 0.05)
    out = []
    t = fl.t.to_numpy()
    mid = fl.mid.to_numpy()
    for k in range(len(fl) - 21):
        if t[k + 1] - t[k] != 3:
            continue
        ob = Order(0, 0, 1, bid[k], 25 / bid[k], 0, ratio * fl.depth_bid_25.iat[k])
        oa = Order(0, 0, -1, ask[k], 25 / ask[k], 0, ratio * fl.depth_ask_25.iat[k])
        r = fl.iloc[k + 1]
        qb, _ = maker_fill(ob, r.low, r.high, r.buy_notional, r.sell_notional, sp.tick)
        qa, _ = maker_fill(oa, r.low, r.high, r.buy_notional, r.sell_notional, sp.tick)
        j = np.searchsorted(t, t[k] + 63)
        m60 = mid[j] if j < len(t) and t[j] == t[k] + 63 else np.nan
        out.append((t[k] + 3, qb > 0, qa > 0, bid[k], ask[k], m60))  # decision at the candle close
    r = pd.DataFrame(out, columns=["t", "fill_bid", "fill_ask", "bid", "ask", "mid60"])
    r["mo60_bid"] = np.where(r.fill_bid, (r.mid60 - r.bid) / r.bid * 1e4, np.nan)
    r["mo60_ask"] = np.where(r.fill_ask, (r.ask - r.mid60) / r.ask * 1e4, np.nan)
    return r


def run() -> dict:
    res = {}
    for sym in sorted({p[k] for p in D.PAIRS.values() for k in ("A", "B")}):
        ref, mod = tick_reference(sym), candle_model(sym)
        common = np.intersect1d(ref.t, mod.t)
        ref, mod = ref[ref.t.isin(common)], mod[mod.t.isin(common)]
        res[sym] = {"n": int(len(common)),
                    "p_fill_tick": float((ref.fill_bid.mean() + ref.fill_ask.mean()) / 2),
                    "p_fill_model": float((mod.fill_bid.mean() + mod.fill_ask.mean()) / 2),
                    "both_fill_share": float(((ref.fill_bid & mod.fill_bid).sum() + (ref.fill_ask & mod.fill_ask).sum()) /
                                             max((mod.fill_bid.sum() + mod.fill_ask.sum()), 1)),
                    "mo60_tick_bp": float(np.nanmean(np.r_[ref.mo60_bid, ref.mo60_ask])),
                    "mo60_model_bp": float(np.nanmean(np.r_[mod.mo60_bid, mod.mo60_ask]))}
        print(sym, json.dumps({k: round(v, 4) for k, v in res[sym].items()}), flush=True)
    (D.OUT / "validate_fill_model.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    run()
