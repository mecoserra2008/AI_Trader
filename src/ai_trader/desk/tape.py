"""Tape domain (tape.json): what is printing now for the tokens in play. Descriptive only: R-FLOW-1 (|imbalance z| > 4 is
neither a vol nor a direction signal), R-FLOW-2 (don't fade a liquidation cluster within 60 min), R-FLOW-3, R-SIM-2 / R-SIM-3.

Per token, everything known at as_of:
  price      last / mark / index from the ticker snapshot (known_ts <= as_of)
  moves      100 ln(last / close of the 1m bar that closed at or before as_of - m) for m = 1, 5, 15, 60 minutes, and the
             last-60-minute range
  book       Bybit public REST order book (200 levels): spread 1e4 ln(ask / bid), USD depth within 10 / 25 / 100 bp of the
             mid per side (`span_bp` = how far the received levels reach; a band beyond it is marked truncated), imbalance
             (bid - ask) / (bid + ask) within 25 bp
  liq        lake `liquidations` (allLiquidation stream): USD of liquidated longs / shorts over 15m / 1h / 4h / 24h, the
             largest print, and the R-FLOW-2 cluster test on the last 60 minutes (a minute above the trailing-24h 99th
             percentile of 1m liquidation notional with >= 3 prints). Coverage (DCHK-9 D-LQ-COV): with the collector-alive
             minutes (a BTCUSDT flow_3s candle, as live.gates), each window carries the covered share, minutes the
             collector was down are unknown (NaN, not zero) in the 99th-percentile array, and a window with no covered
             minute has unknown sums (None). Without them (alive_min None) the old zero-filled reading is kept.
  flow       lake `flow_3s` (atx collect): taker buy / sell notional and imbalance (b - s) / (b + s) over the 5 / 15 / 60 min
             ending at the last flushed candle (flushes every 5 min; `lag_s` = as_of minus that end), the share of 3 s
             candles present (coverage), mean spread and 25 bp depth over its last 5 minutes
  players    the live.players read on the same inputs loaded in bulk (lake funding 90d, OI at 4h boundaries of the 1h
             REST series, lake liquidations 4h / 24h, DVOL via players.dvol) and the v0 cell of desk.xs.regime_cells.
             The printed words are players.v2 (DESKFIX-8, display only; TFRISK exact checks D-PLY-LIQ / D-PLY-2):
             live.players.pattern with (a) a USD 5k floor per side and window before a liquidation word, (b) 'liquidations
             unknown (collector down)' instead of the 24h / 4h liquidation words when the window holds a collector-down
             minute (liq_coverage < 1; coverage unknown keeps the words), (c) 'OI rising / falling (price change unknown)'
             when ret_24h_pct is missing. The funding words are pattern()'s, unchanged (the desk's funding guard reads
             'funding negative'). live.players.pattern itself is unchanged (hourly LATEST.md, frozen research replays);
             its line is kept as pattern_v1.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.desk.public import closed

MOVE_MIN = (1, 5, 15, 60)
BOOK_BANDS_BP = (10, 25, 100)
FLOW_WIN_MIN = (5, 15, 60)
LIQ_WIN = {"15m": timedelta(minutes=15), "1h": timedelta(hours=1), "4h": timedelta(hours=4), "24h": timedelta(hours=24)}


def _r(x, nd: int = 3):
    return None if x is None or not math.isfinite(x) else round(float(x), nd)


def moves(k1m: pl.DataFrame | None, last: float | None, as_of: datetime, minutes=MOVE_MIN) -> dict:
    if k1m is None or k1m.height == 0 or not last:
        return {"status": "none"}
    b = closed(k1m, as_of)
    if b.height == 0:
        return {"status": "none"}
    ct, c = b["close_ts"].to_list(), b["close"].to_numpy()
    out: dict = {"status": "ok", "pct": {}}
    for m in minutes:
        cut = as_of - timedelta(minutes=m)
        idx = [i for i, t in enumerate(ct) if t <= cut]
        if idx:
            out["pct"][f"{m}m"] = _r(100 * math.log(last / c[idx[-1]]), 3)
    w = b.filter(pl.col("event_ts") >= as_of - timedelta(minutes=60))
    if w.height:
        out["range_60m_pct"] = _r(100 * math.log(float(w["high"].max()) / float(w["low"].min())), 3)
        out["high_60m"], out["low_60m"] = float(w["high"].max()), float(w["low"].min())
    return out


def book_stats(ob: dict | None, as_of: datetime, bands=BOOK_BANDS_BP) -> dict:
    if not ob or not ob.get("bids") or not ob.get("asks"):
        return {"status": "none"}
    if ob.get("known_ts") and ob["known_ts"] > as_of:
        return {"status": "after as_of"}
    bids, asks = sorted(ob["bids"], key=lambda x: -x[0]), sorted(ob["asks"], key=lambda x: x[0])
    bb, ba = bids[0][0], asks[0][0]
    mid = 0.5 * (bb + ba)
    span = min(1e4 * math.log(mid / bids[-1][0]), 1e4 * math.log(asks[-1][0] / mid))
    out = {"status": "ok", "ts": ob["ts"].isoformat() if ob.get("ts") else None, "bid": bb, "ask": ba, "mid": mid,
           "spread_bp": _r(1e4 * math.log(ba / bb), 2), "l1_usd": {"bid": round(bids[0][0] * bids[0][1]), "ask": round(asks[0][0] * asks[0][1])},
           "span_bp": _r(span, 1), "depth_usd": {}}
    for bp in bands:
        lo, hi = mid * math.exp(-bp / 1e4), mid * math.exp(bp / 1e4)
        bd = sum(p * q for p, q in bids if p >= lo)
        ad = sum(p * q for p, q in asks if p <= hi)
        out["depth_usd"][f"{bp}bp"] = {"bid": round(bd), "ask": round(ad), "truncated": bool(span < bp),
                                       "imbalance": _r((bd - ad) / (bd + ad), 3) if bd + ad > 0 else None}
    return out


FLUSH_LAG_MIN = 10      # flow_3s is flushed every 5 min: minutes after the last alive one, up to as_of, count as alive


def _minute(t: datetime) -> int:
    return int(t.timestamp()) // 60


def alive_until_now(alive_min, as_of: datetime) -> np.ndarray:
    """Sorted unique alive minutes; when the newest is within FLUSH_LAG_MIN of as_of, the not-yet-flushed tail is alive."""
    a = np.unique(np.asarray(alive_min, dtype=np.int64))
    now_m = _minute(as_of)
    if a.size and 0 <= now_m - a[-1] <= FLUSH_LAG_MIN:
        a = np.concatenate([a, np.arange(a[-1] + 1, now_m + 1, dtype=np.int64)])
    return a


def liq_coverage(alive_min, as_of: datetime) -> dict | None:
    """Covered share of each LIQ_WIN window (minutes ending at as_of's minute) from collector-alive epoch minutes."""
    if alive_min is None:
        return None
    a = alive_until_now(alive_min, as_of)
    hi = _minute(as_of) + 1
    out = {}
    for k, w in LIQ_WIN.items():
        lo = hi - int(w.total_seconds() // 60)
        out[k] = _r(float(np.searchsorted(a, hi) - np.searchsorted(a, lo)) / (hi - lo), 3)
    return out


def liq_summary(liq: pl.DataFrame | None, as_of: datetime, alive_min=None) -> dict:
    """Liquidation prints of one symbol known at as_of (side = side of the liquidated position). alive_min: collector-alive
    epoch minutes (None = unknown, the old zero-filled reading)."""
    cov = liq_coverage(alive_min, as_of)

    def unknown(k: str) -> bool:
        return cov is not None and not cov.get(k)

    if liq is None or liq.height == 0:
        out0: dict = {"status": "no prints in 24h", **{k: ({"long_usd": None, "short_usd": None, "n": None} if unknown(k) else
                                                            {"long_usd": 0, "short_usd": 0, "n": 0}) for k in LIQ_WIN}}
        if cov is not None:
            out0["coverage"] = cov
        return out0
    d = liq.filter((pl.col("known_ts") <= as_of) & (pl.col("event_ts") > as_of - timedelta(hours=24))).with_columns(
        (pl.col("price") * pl.col("size")).alias("usd"))
    out: dict = {"status": "ok"}
    if cov is not None:
        out["coverage"] = cov
    for k, w in LIQ_WIN.items():
        x = d.filter(pl.col("event_ts") > as_of - w)
        if unknown(k) and x.height == 0:
            out[k] = {"long_usd": None, "short_usd": None, "n": None}
            continue
        out[k] = {"long_usd": round(float(x.filter(pl.col("side") == "long")["usd"].sum())),
                  "short_usd": round(float(x.filter(pl.col("side") == "short")["usd"].sum())), "n": x.height}
    if d.height:
        big = d.sort("usd").tail(1).row(0, named=True)
        out["largest_24h"] = {"usd": round(big["usd"]), "side": big["side"], "price": big["price"], "ts": big["event_ts"].isoformat()}
        m = d.with_columns(pl.col("event_ts").dt.truncate("1m").alias("m")).group_by("m").agg(pl.col("usd").sum(), pl.len().alias("n"))
        start = (as_of - timedelta(hours=24)).replace(second=0, microsecond=0)
        vals = np.zeros(1440)
        mins = {r["m"]: (r["usd"], r["n"]) for r in m.iter_rows(named=True)}
        for t, (u, _n) in mins.items():
            i = int((t - start).total_seconds() // 60)
            if 0 <= i < 1440:
                vals[i] += u
        if alive_min is not None:            # collector down = unknown, not zero (a minute with prints is known)
            a = alive_until_now(alive_min, as_of) - _minute(start)
            known = np.zeros(1440, dtype=bool)
            known[a[(a >= 0) & (a < 1440)]] = True
            vals = np.where(known | (vals > 0), vals, np.nan)
        thr = float(np.nanquantile(vals, 0.99)) if np.isfinite(vals).any() else 0.0
        hits = [(t, u, n) for t, (u, n) in mins.items() if t >= as_of - timedelta(minutes=60) and u > thr and n >= 3 and thr > 0]
        out["cluster_60m"] = {"fired": bool(hits), "threshold_usd": round(thr), "minutes": [{"ts": t.isoformat(), "usd": round(u), "n": n} for t, u, n in sorted(hits)][:5],
                              "rule": "R-FLOW-2: do not fade a liquidation cluster expecting a reversal within 60 min"}
    return out


def flow_summary(f3: pl.DataFrame | None, as_of: datetime, windows=FLOW_WIN_MIN) -> dict:
    if f3 is None or f3.height == 0:
        return {"status": "not collected"}
    d = f3.filter((pl.col("known_ts") <= as_of) & (pl.col("event_ts") + pl.duration(seconds=3) <= as_of))
    if d.height == 0:
        return {"status": "not collected"}
    last = d["event_ts"].max()
    end = last + timedelta(seconds=3)            # flow_3s is flushed every 5 min: windows end at the last flushed candle
    out: dict = {"status": "ok", "last_candle": last.isoformat(), "lag_s": round((as_of - end).total_seconds()), "windows": {}}
    for m in windows:
        x = d.filter(pl.col("event_ts") >= end - timedelta(minutes=m))
        b, s = float(x["buy_notional"].sum()), float(x["sell_notional"].sum())
        out["windows"][f"{m}m"] = {"buy_usd": round(b), "sell_usd": round(s), "imbalance": _r((b - s) / (b + s), 3) if b + s > 0 else None,
                                   "prints": int(x["n_buy"].sum() + x["n_sell"].sum()), "coverage": _r(x.height / (m * 20), 2)}
    x = d.filter(pl.col("event_ts") >= end - timedelta(minutes=5))
    if x.height:
        def mean(c):
            v = x[c].drop_nulls() if c in x.columns else None
            return _r(float(v.mean()), 2) if v is not None and len(v) else None
        out["book_5m"] = {"spread_bps": mean("spread_bps"), "depth_bid_25_usd": mean("depth_bid_25"), "depth_ask_25_usd": mean("depth_ask_25"),
                          "obi_5": mean("obi_5")}
    out["rule"] = "R-FLOW-1: imbalance extremes are not a vol or direction signal"
    return out


def _players_funding(fund: pl.DataFrame | None, as_of: datetime) -> dict:
    """live.players.funding on an already-loaded funding frame (same definition: last settlement, 90d percentile)."""
    from ai_trader.live.players import _pct

    if fund is None or fund.height == 0:
        return {"status": "none"}
    d = fund.filter((pl.col("known_ts") <= as_of) & (pl.col("event_ts") >= as_of - timedelta(days=90))).sort("event_ts")
    if d.height == 0:
        return {"status": "none"}
    r = d["rate"].cast(pl.Float64).to_numpy()
    ev = d["event_ts"].to_list()
    iv = (ev[-1] - ev[-2]).total_seconds() / 3600 if len(ev) > 1 else None
    return {"status": "ok", "ts": ev[-1].isoformat(), "rate_pct": 100 * float(r[-1]), "pct_90d": _pct(r, r[-1]), "n_90d": len(r), "interval_h": iv}


def _players_oi(oi: pl.DataFrame | None, as_of: datetime) -> dict:
    """live.players.open_interest on the 4h-boundary points of the 1h OI series (= Bybit's 4h snapshots)."""
    if oi is None or oi.height == 0:
        return {"status": "none"}
    d = oi.filter((pl.col("known_ts") <= as_of) & (pl.col("event_ts") <= as_of) & (pl.col("event_ts") >= as_of - timedelta(days=5))
                  & (pl.col("event_ts").dt.hour() % 4 == 0) & (pl.col("event_ts").dt.minute() == 0)).sort("event_ts")
    if d.height == 0:
        return {"status": "none"}
    t, v = d["event_ts"].to_list(), d["oi"].cast(pl.Float64).to_list()
    out = {"status": "ok", "ts": t[-1].isoformat(), "oi": v[-1]}
    for k in (24, 72):
        prev = [x for x, tt in zip(v, t, strict=True) if tt <= t[-1] - timedelta(hours=k)]
        out[f"chg_{k}h_pct"] = 100 * (v[-1] / prev[-1] - 1) if prev and prev[-1] > 0 else None
    w = [x for x, tt in zip(v, t, strict=True) if tt >= t[-1] - timedelta(hours=72)]
    prev72 = [x for x, tt in zip(v, t, strict=True) if tt <= t[-1] - timedelta(hours=72)]
    if w and prev72 and prev72[-1] > 0 and min(w) > 0:
        out["low_72h_pct"] = 100 * (min(w) / prev72[-1] - 1)
        out["from_low_pct"] = 100 * (v[-1] / min(w) - 1)
    return out


def _players_liq(liq: pl.DataFrame | None, as_of: datetime) -> dict:
    from ai_trader.live.players import LIQ_START

    out: dict = {"status": "ok", "partial_24h": as_of - timedelta(hours=24) < LIQ_START, "partial_4h": as_of - timedelta(hours=4) < LIQ_START}
    d = liq.filter(pl.col("known_ts") <= as_of).with_columns((pl.col("price") * pl.col("size")).alias("usd")) if liq is not None and liq.height else None
    for lab, h in (("4h", 4), ("24h", 24)):
        w = d.filter(pl.col("event_ts") > as_of - timedelta(hours=h)) if d is not None else None
        for side in ("long", "short"):
            out[f"{side}_{lab}_usd"] = float(w.filter(pl.col("side") == side)["usd"].sum()) if w is not None and w.height else 0.0
    return out


PLAYERS_VERSION = "players.v2"         # DESKFIX-8 (display only)
LIQ_WORD_FLOOR_USD = 5000.0             # D-PLY-LIQ: a side's window sum below this prints no liquidation word
LIQ_UNKNOWN_WORDS = "liquidations unknown (collector down)"


def _covered(cov: dict | None, k: str) -> bool:
    """Window k fully covered by the collector (coverage unknown = covered: the old reading, as liq_summary)."""
    return cov is None or (cov.get(k) is not None and cov[k] >= 1.0)


def players_pattern(p: dict, coverage: dict | None = None) -> str:
    """players.v2 words (descriptive only): live.players.pattern's rules and thresholds (PATTERN_RULES) with the three
    DESKFIX-8 display fixes of the module docstring. coverage: liq_coverage() shares by window (None = unknown)."""
    from ai_trader.live.players import PATTERN_RULES as R

    words = []
    lq, fu, oi, dv, rg = p["liq"], p["funding"], p["oi"], p["dvol"], p["regime"]

    def side(k: str) -> float:
        v = lq.get(k)
        return float(v) if v is not None and v >= LIQ_WORD_FLOOR_USD else 0.0

    l24, s24, l4, s4 = side("long_24h_usd"), side("short_24h_usd"), side("long_4h_usd"), side("short_4h_usd")
    if not _covered(coverage, "24h"):
        words.append(LIQ_UNKNOWN_WORDS)
    elif l24 > 0 and l24 >= R["liq_dominance"] * s24:
        words.append("long flush")
    elif s24 > 0 and s24 >= R["liq_dominance"] * l24:
        words.append("short squeeze")
    elif l24 + s24 > 0:
        words.append("two-sided liquidations")
    if fu.get("status") == "ok":               # = pattern(): the funding guard reads 'funding negative'
        if fu["rate_pct"] < 0:
            words.append("funding negative")
        elif (fu["pct_90d"] or 0) >= R["funding_rich_pct"]:
            words.append("funding rich")
        else:
            words.append("funding normal")
    if oi.get("status") == "ok" and oi.get("chg_24h_pct") is not None:
        c24, c72, r24 = oi["chg_24h_pct"], oi.get("chg_72h_pct"), rg.get("ret_24h_pct")
        lo, up = oi.get("low_72h_pct"), oi.get("from_low_pct")
        if lo is not None and up is not None and lo <= -R["oi_rebuild_pct"] and up >= R["oi_rebuild_pct"] and c24 > 0:
            words.append("OI rebuilding after a drop" + (" while price fell (new shorts)" if r24 is not None and r24 < 0 else ""))
        elif abs(c24) < R["oi_flat_pct"]:
            words.append("OI flat")
        elif c24 > 0 and c72 is not None and c72 < c24:
            words.append("OI rebuilding" + (" while price fell (new shorts)" if r24 is not None and r24 < 0 else ""))
        elif c24 > 0:
            words.append("OI rising" + (" (price change unknown)" if r24 is None else
                                        " with price (new longs)" if r24 >= 0 else " into the drop (new shorts)"))
        else:
            words.append("OI falling" + (" (price change unknown)" if r24 is None else
                                         " with price (deleveraging)" if r24 < 0 else " into the rise (short covering)"))
    if _covered(coverage, "4h"):               # 4h inside 24h: an uncovered 4h window already printed the unknown words
        if s4 > 0 and s4 >= R["liq_dominance"] * l4:
            words.append("short-liquidation burst (4h)")
        elif l4 > 0 and l4 >= R["liq_dominance"] * s4:
            words.append("long-liquidation burst (4h)")
    if dv.get("status") == "ok" and dv["pct_90d"] is not None:
        if dv["pct_90d"] >= R["dvol_high_pct"]:
            words.append("implied vol high")
        elif dv["pct_90d"] <= R["dvol_low_pct"]:
            words.append("implied vol low")
    return ", ".join(words) or "no clear pattern"


def player_read(as_of: datetime, regime: dict | None, *, funding: pl.DataFrame | None, oi: pl.DataFrame | None, liq: pl.DataFrame | None,
                dvol: dict | None = None, alive_min=None) -> dict:
    """The live.players read on inputs already loaded in bulk; `pattern` = players.v2 words (players_pattern), `pattern_v1`
    = live.players.pattern on the same inputs. alive_min: collector-alive epoch minutes (liq_coverage; None = unknown)."""
    from ai_trader.live.players import pattern

    p = {"regime": regime or {"status": "none"}, "funding": _players_funding(funding, as_of), "oi": _players_oi(oi, as_of),
         "liq": _players_liq(liq, as_of), "dvol": dvol or {"status": "no index"}}
    cov = liq_coverage(alive_min, as_of)
    out: dict = {}
    for k, fn in (("pattern", lambda: players_pattern(p, cov)), ("pattern_v1", lambda: pattern(p))):
        try:
            out[k] = fn()
        except Exception as e:  # noqa: BLE001
            out[k] = f"error: {type(e).__name__}"
    return {**out, "players_version": PLAYERS_VERSION, "cell": (regime or {}).get("cell"), "funding": p["funding"], "oi": p["oi"],
            "dvol": p["dvol"], "liq_4h_24h_usd": {k: round(v) for k, v in p["liq"].items() if k.endswith("_usd")},
            "liq_coverage": {k: cov[k] for k in ("4h", "24h")} if cov is not None else None}


def build_tape(as_of: datetime, tokens: dict[str, dict], *, reasons: dict[str, list[str]] | None = None, alive_min=None) -> dict:
    """tokens: sym -> {"ticker": dict, "ticker_known": dt, "k1m": frame, "book": dict, "liq": frame, "flow": frame, "players": dict}.
    alive_min: collector-alive epoch minutes over the last 24 h (liquidation coverage; None = unknown)."""
    rows = []
    for s, t in tokens.items():
        tk = t.get("ticker") or {}
        ok = t.get("ticker_known") is None or t["ticker_known"] <= as_of
        last = float(tk["lastPrice"]) if ok and tk.get("lastPrice") else None
        rows.append({
            "symbol": s, "why": (reasons or {}).get(s, []),
            "price": {"last": last, "mark": float(tk["markPrice"]) if ok and tk.get("markPrice") else None,
                      "index": float(tk["indexPrice"]) if ok and tk.get("indexPrice") else None,
                      "chg_24h_pct": _r(100 * math.log(1 + float(tk["price24hPcnt"])), 2) if ok and tk.get("price24hPcnt") else None},
            "moves": moves(t.get("k1m"), last, as_of),
            "book": book_stats(t.get("book"), as_of),
            "liq": liq_summary(t.get("liq"), as_of, alive_min),
            "flow": flow_summary(t.get("flow"), as_of),
            "players": t.get("players"),
        })
    return {"domain": "tape", "as_of": as_of.isoformat(),
            "note": "descriptive: R-FLOW-1/2/3, R-SIM-2/3; moves are log %, spreads / bands in bp, notional in USD", "tokens": rows}


__all__ = ["book_stats", "build_tape", "flow_summary", "liq_coverage", "liq_summary", "moves", "player_read", "players_pattern"]
