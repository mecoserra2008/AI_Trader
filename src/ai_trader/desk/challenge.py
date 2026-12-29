"""72 h challenge card: question every open (or candidate / prospective) trend position over the next ~3 days.

    python -m ai_trader.desk.challenge [--symbols SOLUSDT:short QQQUSDT:long ...] [--candidates N]
    python -m ai_trader.desk.challenge --calibrate            # rebuild the cached base rates + CORE calibration (H-CH3D-2)
    python -m ai_trader.desk.challenge --universe L --record  # cards for the unconstrained spec A stream (H-CH3D-1 rows)

writes data/desk/challenge/<YYYYmmddTHHMMZ>.json + .md and data/desk/challenge/LATEST.json; the desk snapshot adds the
compact section (challenge.md) from the latest card set known at its as_of.

Each card asks five questions of one position (side = the position's, or the side a prospective entry would take):
  1 momentum   spec A (trend_zoo_ew, 4h) level a = s x side and its slope over 6 x 4h, age vs the walk's trend life, v0
               cell, stop distance in 4h sigmas, and the HISTORICAL base rate of 72 h continuation for the current
               |s| bucket x slope bucket (universe L, cached by --calibrate; descriptive)
  2 flow       1 m rollups of flow_3s (flow_1m for compacted days): taker imbalance 4 / 24 / 72 h, CVD vs price
               (absorption = price makes a new extreme in the position's favour, CVD does not), large-print minutes
               (max trade notional >= the window's p95) and their imbalance; OI vs price (fuelled / exhausting /
               covering), funding level and its 90 d percentile, recorded liquidations by side, the nearest LQ3-map
               clusters still resting (bins already traded through since the map's as_of are dropped)
  3 levels     SRZ zones (research.srz.card) and plain pivots (prior day, 72 h / 7 d extremes, week open, round), all in
               sigma_24h; correlated drivers (BTC / ETH for crypto, CL <-> BZ, QQQ / SMH / TLT / USDJPY / gold) with
               30 d 1 h beta, their 72 h extremes and their own spec A slope
  4 news       SENT LLM tuples (data/research/sent_llm/tuples) of the last 72 h for the asset and its drivers, weighted
               polarity by 24 h bucket; scheduled catalysts in the next 72 h (events table, calendar files, deterministic
               recurring: Deribit / CME / NYSE, EIA / API / Baker Hughes, opex, TradFi weekend close)
  5 verdict    rule challenge3d.v1 (frozen in research/hypotheses.yaml, H-CH3D-1 / -2): points against the position,
               "continuation intact" / "at risk" / "reversal warning", the observations that drive it, if-then conditions
               and an ADVISORY action class (hold / no add / tighten stop / scale out; for entries: supported / wait / no
               entry). Never an order; sizing stays with the risk engine.

Point in time: REST fetches first, then as_of = the time the last response arrived; lake rows need known_ts <= as_of,
bars must have closed, tuples need knowledge_ts <= as_of, map / calendar files their own as_of <= as_of. Read-only: public
Bybit GET endpoints (desk.public whitelist) and local files; no keys, no account calls, no balances. Resources: <= 2
threads (POLARS / DuckDB), DuckDB 512 MB.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

os.environ.setdefault("POLARS_MAX_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import polars as pl

from ai_trader.storage import pit_order

VERSION = "challenge3d.v1"
HORIZON_H = 72
BARS_72H = 18
KNOWLEDGE_CUTOFF = datetime(2026, 7, 1, tzinfo=UTC)
OUT_REL = Path("data") / "desk" / "challenge"
BASE_FILE = "base_rates.json"
FORBIDDEN = {"SPYUSDT", "SPY"}
CANDIDATE_SKIP = ("LINKUSDT", "AVAXUSDT")   # user 2026-12-10 08:20 UTC: spec A resumes for NEW names only; LINK / AVAX stay out (--skip)

OIL = {"CLUSDT", "BZUSDT"}
EQUITY = {"QQQUSDT", "SPXLUSDT", "SMHUSDT", "SOXLUSDT", "IWMUSDT", "NVDAUSDT", "TSLAUSDT", "AAPLUSDT", "MSFTUSDT", "METAUSDT", "GOOGLUSDT",
          "AVGOUSDT", "ORCLUSDT", "AMDSTOCKUSDT", "INTCUSDT", "MUUSDT", "TSMUSDT", "COINUSDT", "HOODUSDT", "MSTRUSDT", "CRCLUSDT", "CRWVUSDT",
          "MARAUSDT", "IRENUSDT", "CORZUSDT", "GDXUSDT", "XLEUSDT", "TLTUSDT", "UVXYUSDT", "IBITUSDT"}
MACRO = {"USDJPYUSDT", "EURUSDUSDT", "XAUUSDT", "XAGUSDT", "XAUTUSDT", "PAXGUSDT"}

# ---- rule challenge3d.v1 thresholds (registered in research/hypotheses.yaml, H-CH3D-1 / H-CH3D-2; change = new version)
A_WEAK, A_EXIT = 0.30, 0.15
SLOPE_1, SLOPE_2 = -0.15, -0.30
STOP_NEAR_SIG = 1.5
FUND_PCT_LO, FUND_PCT_HI = 0.10, 0.90
OI_MIN, MOVE_MIN_SIG = 0.01, 0.5
IMB_AGAINST, LARGE_AGAINST = -0.03, -0.10
LIQ_RATIO = 2.0
LQ3_SHOW_MAX_AGE_D = 20.0     # display only (DCHK-9 D-LQ3-1; 7 -> 20 d after LIQMAP H-AUD-LQ3-DECAY): the card's LQ3 line is hidden once the map is older than this
LQ3_AGE_WARN_D = 7.0          # display only: past this age the LQ3 line carries an age warning (the map keeps ~87 % of its location value to 20 d)
ZONE_SIG1H, ZONE_CONF = 2.0, 2
DRIVER_SIG24 = 0.5
NEWS_MIN, NEWS_AGAINST = 3, -0.25
WARN_S, RISK_S, WARN_S_EXIT = 5, 2, 3
CORE_KEYS = ("M_level", "M_slope", "M_stop", "P_funding", "P_oi")
OI_SUSPECT = 1.0                   # |dln OI| above this in <= 72 h is treated as a data artefact (not scored)
SIG_DAYS = 500                     # 4h history handed to market_frame (>> the zoo 414-bar lookback; 2026-12-11 check: identical last-60 signals at 400-1000 days, sigma within 0.6 %)


def asset_class(sym: str) -> str:
    return "oil" if sym in OIL else "equity" if sym in EQUITY else "macro" if sym in MACRO else "crypto"


def drivers_for(sym: str) -> tuple[str | None, list[str]]:
    """(primary driver, all drivers) for a symbol."""
    c = asset_class(sym)
    if c == "oil":
        other = "BZUSDT" if sym == "CLUSDT" else "CLUSDT"
        return other, [other, "XLEUSDT", "USDJPYUSDT", "QQQUSDT", "XAUUSDT"]
    if c == "equity":
        if sym == "QQQUSDT":
            return "SMHUSDT", ["SMHUSDT", "NVDAUSDT", "TLTUSDT", "USDJPYUSDT", "XAUUSDT", "BTCUSDT"]
        return "QQQUSDT", ["QQQUSDT", "SMHUSDT", "TLTUSDT", "USDJPYUSDT", "XAUUSDT", "BTCUSDT"]
    if c == "macro":
        return "QQQUSDT", ["QQQUSDT", "TLTUSDT", "BTCUSDT"]
    if sym == "BTCUSDT":
        return "QQQUSDT", ["ETHUSDT", "QQQUSDT", "USDJPYUSDT", "XAUUSDT"]
    return "BTCUSDT", ["BTCUSDT", "ETHUSDT", "QQQUSDT", "USDJPYUSDT"]


def _r(x, nd: int = 4):
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, nd) if math.isfinite(x) else None


def _side_int(side: str) -> int:
    return 1 if str(side).lower() in ("long", "buy", "1", "+1") else -1


def _ms(ts: datetime) -> int:
    return int(ts.timestamp() * 1000)


# ====================================================================== pure scoring (rule challenge3d.v1)

def oi_class(fav_sig: float | None, dln_oi: float | None) -> tuple[int, str]:
    """(points, label) of the 24 h OI vs price read. fav_sig = side x 24 h log return / sigma_24h."""
    if fav_sig is None or dln_oi is None or not math.isfinite(fav_sig) or not math.isfinite(dln_oi):
        return 0, "n/a"
    if abs(dln_oi) < OI_MIN or abs(fav_sig) < MOVE_MIN_SIG:
        return 0, "neutral (small OI or price change)"
    if fav_sig > 0:
        return (0, "fuelled: price with the position, OI rising (new positioning on our side)") if dln_oi > 0 else \
               (1, "exhausting: price with the position, OI falling (the other side closing, not new sellers / buyers)")
    return (1, "covering: price against the position, OI falling (our side closing)") if dln_oi < 0 else \
           (1, "building against: price against the position, OI rising (new positions on the other side)")


def score_points(f: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Points against the position from a flat feature dict (missing inputs score 0). Keys as in H-CH3D-1."""
    p: dict[str, dict[str, Any]] = {}
    a, sl = f.get("a"), f.get("slope")

    def put(k, pts, obs):
        p[k] = {"pts": int(pts), "obs": obs}

    if a is not None and math.isfinite(a):
        put("M_level", 2 if a < A_EXIT else 1 if a < A_WEAK else 0, f"spec A a = s x side {a:+.2f} (entry needs 0.30, rule exit at 0)")
    if sl is not None and math.isfinite(sl):
        put("M_slope", 2 if sl <= SLOPE_2 else 1 if sl <= SLOPE_1 else 0, f"a changed {sl:+.2f} over 6 x 4h")
    st = f.get("stop_sig")
    if st is not None and math.isfinite(st):
        put("M_stop", 1 if st < STOP_NEAR_SIG else 0, f"stop {st:.1f} sigma_4h away")
    fp, side = f.get("fund_pct"), f.get("side", -1)
    if fp is not None and math.isfinite(fp):
        crowd = (side < 0 and fp <= FUND_PCT_LO) or (side > 0 and fp >= FUND_PCT_HI)
        put("P_funding", 1 if crowd else 0, f"funding at p{100 * fp:.0f} of its window" + (" (our side crowded / paying)" if crowd else ""))
    pts, lab = oi_class(f.get("fav_sig_24h"), f.get("dln_oi_24h"))
    if lab != "n/a":
        put("P_oi", pts, f"24h OI {100 * f['dln_oi_24h']:+.1f}% with price {f['fav_sig_24h']:+.1f} sigma in our favour: {lab}")
    imb = f.get("imb_24h")
    if imb is not None and math.isfinite(imb):
        put("F_imb", 1 if imb * side < IMB_AGAINST else 0, f"24h taker imbalance {imb:+.3f}")
    if f.get("cvd_div") is not None:
        put("F_cvd", 1 if f["cvd_div"] else 0, "price made a new 24h extreme in our favour but CVD did not (absorption)" if f["cvd_div"]
            else "CVD confirms the price extreme (or no new extreme)")
    li = f.get("large_imb")
    if li is not None and math.isfinite(li):
        put("F_large", 1 if li * side < LARGE_AGAINST else 0, f"large-print minutes imbalance {li:+.2f}")
    own, oth = f.get("liq_own_24h"), f.get("liq_other_24h")
    if own is not None and oth is not None:
        sq = own > LIQ_RATIO * oth and own > 0
        put("F_liq", 1 if sq else 0, f"24h liquidations our side ${own:,.0f} vs other ${oth:,.0f}" + (" (squeeze of our side)" if sq else ""))
    if f.get("zone_near") is not None:
        z = f["zone_near"]
        put("L_zone", 1 if z else 0, f.get("zone_obs") or ("reaction zone near on the favourable side" if z else "no strong zone within 2 sigma_1h"))
    if f.get("driver_flag") is not None:
        put("L_driver", 1 if f["driver_flag"] else 0, f.get("driver_obs") or "")
    nn, nt = f.get("news_net_24h"), f.get("news_n_24h", 0)
    if nn is not None and math.isfinite(nn):
        bad = nt >= NEWS_MIN and nn * side < NEWS_AGAINST
        put("N_net", 1 if bad else 0, f"SENT 24h net polarity {nn:+.2f} over {nt} tuples")
    return p


def verdict_of(points: dict[str, dict[str, Any]], keys=None) -> tuple[int, str]:
    ks = keys if keys is not None else points.keys()
    s = sum(points[k]["pts"] for k in ks if k in points)
    ml = points.get("M_level", {}).get("pts", 0)
    if s >= WARN_S or (ml == 2 and s >= WARN_S_EXIT):
        return s, "reversal warning"
    if s >= RISK_S:
        return s, "at risk"
    return s, "continuation intact"


def action_of(verdict: str, kind: str, points: dict[str, dict[str, Any]]) -> str:
    """Advisory action class only (never an order; the risk engine sizes, the rules exit)."""
    if kind != "open":
        return {"continuation intact": "entry supported (rule permitting)", "at risk": "wait / smaller (no chase)",
                "reversal warning": "no entry"}[verdict]
    ml = points.get("M_level", {}).get("pts", 0)
    if verdict == "continuation intact":
        return "hold"
    if verdict == "at risk":
        return "no add; tighten stop" if points.get("M_slope", {}).get("pts", 0) >= 1 and points.get("M_stop", {}).get("pts", 0) == 0 else "no add"
    return "scale out" if ml == 2 else "tighten stop / scale out"


# ====================================================================== pure feature helpers

def flow_features(m: pl.DataFrame, as_of: datetime, side: int) -> dict[str, Any]:
    """m: 1 m rows (event_ts, close, b, s, big) known at as_of, last 72 h. Returns the flow block."""
    out: dict[str, Any] = {"windows": {}}
    if m is None or m.height == 0:
        return {"status": "no flow rows", "windows": {}}
    m = m.sort("event_ts")
    for h in (4, 24, 72):
        x = m.filter(pl.col("event_ts") > as_of - timedelta(hours=h))
        b, s = float(x["b"].sum()), float(x["s"].sum())
        out["windows"][f"{h}h"] = {"imbalance": _r((b - s) / (b + s), 4) if b + s > 0 else None, "buy_usd": round(b), "sell_usd": round(s),
                                   "coverage": _r(x.height / (60 * h), 3)}
    h1 = (m.with_columns(pl.col("event_ts").dt.truncate("1h").alias("h")).group_by("h")
          .agg(pl.col("close").last(), (pl.col("b") - pl.col("s")).sum().alias("d")).sort("h"))
    h1 = h1.with_columns(pl.col("d").cum_sum().alias("cvd"))
    out["hourly_n"] = h1.height
    cut = as_of - timedelta(hours=24)
    last, prior = h1.filter(pl.col("h") >= cut), h1.filter(pl.col("h") < cut)
    div = None
    if last.height >= 6 and prior.height >= 12:
        if side < 0:
            new_px = float(last["close"].min()) < float(prior["close"].min())
            new_cvd = float(last["cvd"].min()) < float(prior["cvd"].min())
        else:
            new_px = float(last["close"].max()) > float(prior["close"].max())
            new_cvd = float(last["cvd"].max()) > float(prior["cvd"].max())
        div = bool(new_px and not new_cvd)
        out["cvd"] = {"price_new_extreme_24h": new_px, "cvd_new_extreme_24h": new_cvd, "divergence": div,
                      "cvd_24h_usd": round(float(last["d"].sum())), "cvd_72h_usd": round(float(h1["d"].sum())),
                      "price_24h_logpct": _r(100 * math.log(float(last["close"][-1]) / float(prior["close"][-1])), 3) if prior.height else None}
    out["cvd_div"] = div
    big = m.filter(pl.col("big").is_not_null())
    if big.height >= 60:
        thr = float(big["big"].quantile(0.95))
        lg = m.filter((pl.col("big") >= thr) & (pl.col("event_ts") > cut))
        tot = float(m.filter(pl.col("event_ts") > cut).select((pl.col("b") + pl.col("s")).sum()).item() or 0.0)
        lb, ls = float(lg["b"].sum()), float(lg["s"].sum())
        out["large"] = {"threshold_usd": round(thr), "minutes_24h": lg.height, "share_24h": _r((lb + ls) / tot, 3) if tot > 0 else None,
                        "imbalance_24h": _r((lb - ls) / (lb + ls), 3) if lb + ls > 0 else None,
                        "def": "minutes whose largest single trade notional >= the 72 h p95; share = their notional / all 24 h notional"}
    return out


def oi_features(oi: pl.DataFrame | None, bars1h: pl.DataFrame, as_of: datetime, side: int, sig24: float | None) -> dict[str, Any]:
    if oi is None or oi.height < 5:
        return {"status": "no OI"}
    o = oi.filter((pl.col("event_ts") <= as_of) & (pl.col("known_ts") <= as_of)).sort("event_ts")
    if o.height < 5:
        return {"status": "no OI"}
    t1 = o["event_ts"][-1]
    out: dict[str, Any] = {"last_ts": t1.isoformat(), "oi_last": float(o["oi"][-1])}
    px = dict(zip(bars1h["close_ts"].to_list(), bars1h["close"].to_list(), strict=True)) if bars1h.height else {}
    p1 = px.get(t1) or (float(bars1h["close"][-1]) if bars1h.height else None)
    for h in (4, 24, 72):
        prev = o.filter(pl.col("event_ts") <= t1 - timedelta(hours=h))
        if prev.height and p1:
            p0 = px.get(prev["event_ts"][-1])
            out[f"dln_oi_{h}h"] = _r(math.log(float(o["oi"][-1]) / float(prev["oi"][-1])), 4) if prev["oi"][-1] else None
            out[f"dln_px_{h}h"] = _r(math.log(p1 / p0), 4) if p0 else None
    bad = [h for h in (4, 24, 72) if out.get(f"dln_oi_{h}h") is not None and abs(out[f"dln_oi_{h}h"]) > OI_SUSPECT]
    if bad:   # an OI jump beyond e-fold in hours is a data artefact far more often than positioning (thin TradFi perps)
        out["suspect"] = f"|dln OI| > {OI_SUSPECT} at {bad} h: not scored"
        out["dln_oi_24h_raw"] = out.pop("dln_oi_24h", None)
    if out.get("dln_px_24h") is not None and sig24:
        out["fav_sig_24h"] = _r(side * out["dln_px_24h"] / sig24, 3)
    _, lab = oi_class(out.get("fav_sig_24h"), out.get("dln_oi_24h"))
    out["read_24h"] = lab
    return out


def funding_features(f: pl.DataFrame | None, as_of: datetime) -> dict[str, Any]:
    if f is None or f.height < 5:
        return {"status": "no funding"}
    f = f.filter((pl.col("event_ts") <= as_of) & (pl.col("known_ts") <= as_of)).sort("event_ts").filter(pl.col("event_ts") > as_of - timedelta(days=90))
    if f.height < 5:
        return {"status": "no funding"}
    r = f["rate"].to_numpy().astype(float)
    dt = np.diff(f["event_ts"].dt.epoch("s").to_numpy()) / 3600.0
    ih = float(np.median(dt)) if len(dt) else 8.0
    last = float(r[-1])
    prev = f.filter(pl.col("event_ts") <= f["event_ts"][-1] - timedelta(hours=72))
    return {"last_rate": last, "interval_h": _r(ih, 2), "ann_pct": _r(100 * last * 24 / ih * 365, 2), "pct": _r(float((r <= last).mean()), 3),
            "window_days": _r((f["event_ts"][-1] - f["event_ts"][0]).total_seconds() / 86400, 1),
            "ann_pct_72h_ago": _r(100 * float(prev["rate"][-1]) * 24 / ih * 365, 2) if prev.height else None,
            "mean_ann_pct_72h": _r(100 * float(np.mean(r[-max(1, int(72 / ih)):])) * 24 / ih * 365, 2)}


def liq_features(liq: pl.DataFrame | None, as_of: datetime, side: int) -> dict[str, Any]:
    if liq is None or liq.height == 0:
        return {"status": "no recorded liquidations in 72h", "24h": {"long_usd": 0, "short_usd": 0}, "72h": {"long_usd": 0, "short_usd": 0},
                "own_24h": 0.0, "other_24h": 0.0}
    x = liq.filter(pl.col("known_ts") <= as_of).with_columns((pl.col("price") * pl.col("size")).alias("usd"))
    out: dict[str, Any] = {}
    for h in (4, 24, 72):
        w = x.filter(pl.col("event_ts") > as_of - timedelta(hours=h))
        out[f"{h}h"] = {"long_usd": round(float(w.filter(pl.col("side") == "long")["usd"].sum())),
                        "short_usd": round(float(w.filter(pl.col("side") == "short")["usd"].sum())), "n": w.height}
    own, oth = ("long", "short") if side > 0 else ("short", "long")
    out["own_24h"], out["other_24h"] = float(out["24h"][f"{own}_usd"]), float(out["24h"][f"{oth}_usd"])
    out["note"] = "side = the liquidated position's side; 'own' = positions on the same side as ours"
    return out


def sigma_1h(b1: pl.DataFrame, n: int = 168) -> float | None:
    if b1 is None or b1.height < 30:
        return None
    c = b1["close"].tail(n + 1).to_numpy().astype(float)
    r = np.diff(np.log(c))
    r = r[np.isfinite(r)]
    return float(np.std(r, ddof=1)) if len(r) > 10 else None


def pivots(b1: pl.DataFrame, price: float, as_of: datetime, sig24: float | None) -> list[dict[str, Any]]:
    """Plain levels from closed 1h bars: prior UTC day H / L / C, today's open, week open, 72 h and 7 d extremes, round."""
    if b1 is None or b1.height < 24 or not price:
        return []
    rows: list[dict[str, Any]] = []
    d0 = datetime(as_of.year, as_of.month, as_of.day, tzinfo=UTC)
    pdy = b1.filter((pl.col("event_ts") >= d0 - timedelta(days=1)) & (pl.col("event_ts") < d0))
    if pdy.height:
        rows += [{"kind": "prior day high", "price": float(pdy["high"].max())}, {"kind": "prior day low", "price": float(pdy["low"].min())},
                 {"kind": "prior day close", "price": float(pdy["close"][-1])}]
    td = b1.filter(pl.col("event_ts") >= d0)
    if td.height:
        rows.append({"kind": "day open", "price": float(td["open"][0])})
    wk = b1.filter(pl.col("event_ts") >= d0 - timedelta(days=as_of.weekday()))
    if wk.height:
        rows.append({"kind": "week open", "price": float(wk["open"][0])})
    for h, lab in ((72, "72h"), (168, "7d")):
        w = b1.filter(pl.col("event_ts") >= as_of - timedelta(hours=h))
        if w.height:
            rows += [{"kind": f"{lab} high", "price": float(w["high"].max())}, {"kind": f"{lab} low", "price": float(w["low"].min())}]
    try:
        from ai_trader.desk.geometry import round_levels

        for k, v in round_levels(price).items():
            rows += [{"kind": f"round {k}", "price": v["below"]}, {"kind": f"round {k}", "price": v["above"]}]
    except Exception:  # noqa: BLE001, S110
        pass
    for r in rows:
        r["dist_logpct"] = _r(100 * math.log(r["price"] / price), 3) if r["price"] else None
        r["dist_sig24"] = _r(math.log(r["price"] / price) / sig24, 2) if r["price"] and sig24 else None
    return sorted(rows, key=lambda r: abs(r["dist_logpct"] or 1e9))


def lq_card(m: dict | None, price: float, b1: pl.DataFrame, sig24: float | None) -> dict[str, Any]:
    """Nearest still-resting clusters from an LQ3 per-symbol map (k USD per bin, a MODEL estimate). Bins traded through
    since the map's as_of are dropped (those positions were liquidated or closed)."""
    if not m:
        return {"status": "symbol not in the LQ3 map"}
    lo, bw, nb = float(m["lo"]), float(m["bin"]), int(m["nb"])
    t_map = datetime.fromtimestamp(int(m["as_of"]) / 1000, UTC)
    since = b1.filter(pl.col("event_ts") >= t_map) if b1 is not None and b1.height else None
    hi_s = max(price, float(since["high"].max())) if since is not None and since.height else price
    lo_s = min(price, float(since["low"].min())) if since is not None and since.height else price
    px = lo + (np.arange(nb) + 0.5) * bw
    L, S = np.asarray(m.get("nowL") or [0] * nb, dtype=float), np.asarray(m.get("nowS") or [0] * nb, dtype=float)
    out: dict[str, Any] = {"map_as_of": t_map.isoformat(), "fit": (m.get("fit") or {}).get("status"), "units": "k USD (model estimate)",
                           "swept_since_map": {"high": _r(hi_s, 8), "low": _r(lo_s, 8)}}

    def pick(mask, vals, near_side):
        idx = np.nonzero(mask & (vals > 0))[0]
        if len(idx) == 0:
            return None, None
        top = float(vals[idx].max())
        sig = idx[vals[idx] >= max(20.0, 0.10 * top)]
        nearest = int(sig[np.argmin(np.abs(px[sig] - price))]) if len(sig) else None
        biggest = int(idx[np.argmax(vals[idx])])

        def row(i):
            return None if i is None else {"price": _r(px[i], 8), "k_usd": round(float(vals[i])), "dist_logpct": _r(100 * math.log(px[i] / price), 2),
                                           "dist_sig24": _r(math.log(px[i] / price) / sig24, 2) if sig24 else None}
        return row(nearest), row(biggest)

    win = np.abs(np.log(px / price)) <= 0.10
    out["short_liq_above"] = dict(zip(("nearest", "largest_10pct"), pick((px > hi_s) & win, S, 1), strict=True))
    out["long_liq_below"] = dict(zip(("nearest", "largest_10pct"), pick((px < lo_s) & win, L, -1), strict=True))
    w5 = np.abs(np.log(px / price)) <= 0.05
    out["sum5_k_usd"] = {"short_above": round(float(S[w5 & (px > hi_s)].sum())), "long_below": round(float(L[w5 & (px < lo_s)].sum()))}
    out["note"] = "LQ3: clusters concentrate forced flow when hit (H-LQ2-4b) but do NOT attract price (H-LQ2-5b): places, not targets"
    return out


def news_features(t: pl.DataFrame | None, sym: str, drivers: list[str], cls: str, side: int, as_of: datetime) -> dict[str, Any]:
    """Weighted polarity of the relevant SENT tuples by 24 h bucket (weight = magnitude x certainty x novelty)."""
    if t is None or t.height == 0:
        return {"status": "no tuples", "n_24h": 0}
    rel_assets = {sym, *drivers}
    t = t.with_columns(pl.col("assets").list.eval(pl.element().is_in(list(rel_assets))).list.any().fill_null(False).alias("_hit"))
    if cls == "oil":
        mask = pl.col("_hit") | pl.col("title").fill_null("").str.contains(r"(?i)\b(oil|crude|opec|brent|wti|barrel|petroleum|gasoline)\b")
    elif cls == "crypto":
        mask = pl.col("_hit") | pl.col("scope").is_in(["crypto_wide", "macro"])
    else:
        mask = pl.col("_hit") | pl.col("scope").is_in(["macro"])
    x = t.filter(mask).with_columns((pl.col("magnitude").fill_null(0.5) * pl.col("certainty").fill_null(0.5) * pl.col("novelty").fill_null(1.0)).alias("w"))
    out: dict[str, Any] = {"n_72h": x.height, "def": "net = sum(w x polarity) / sum(w); polarity is for the tuple's target (asset / issuer / market)"}
    for lo_h, hi_h in ((0, 24), (24, 48), (48, 72)):
        w = x.filter((pl.col("knowledge_ts") > as_of - timedelta(hours=hi_h)) & (pl.col("knowledge_ts") <= as_of - timedelta(hours=lo_h)))
        sw = float(w["w"].sum())
        out[f"{lo_h}-{hi_h}h"] = {"n": w.height, "net": _r(float((w["w"] * w["polarity"]).sum()) / sw, 3) if sw > 0 else None}
    out["net_24h"], out["n_24h"] = out["0-24h"]["net"], out["0-24h"]["n"]
    top = x.sort("w", descending=True).head(5)
    out["top"] = [{"ts": r["knowledge_ts"].isoformat()[5:16], "scope": r["scope"], "pol": _r(r["polarity"], 2), "w": _r(r["w"], 2),
                   "assets": list(r["assets"] or [])[:3], "title": (r["title"] or "")[:110]} for r in top.iter_rows(named=True)]
    return out


# ====================================================================== catalysts

def _nth_weekday(y: int, m: int, wd: int, n: int) -> date:
    d = date(y, m, 1)
    d += timedelta(days=(wd - d.weekday()) % 7)
    return d + timedelta(days=7 * (n - 1))


def tradfi_schedule(as_of: datetime, hours: int = HORIZON_H) -> list[dict[str, Any]]:
    """Deterministic US schedule in ET: API / EIA / Baker Hughes, monthly opex, NYMEX / cash weekend.

    Holidays follow the 2026-2027 NYSE / CME table in desk.news (display only, DCHK5 D-CAL-3): nothing is printed on a
    closure; API / EIA slip one day in a Monday-holiday week (EIA to Thu 11:00 ET); Baker Hughes, the cash weekend
    close and monthly opex move to the last session before a Friday closure (Baker Hughes also before Thanksgiving);
    the cash close is 13:00 ET on early-close days; NYMEX's Friday close moves to the Thursday when CME is shut."""
    from zoneinfo import ZoneInfo

    from ai_trader.desk.news import CME_CLOSED, NYSE_CLOSED, monday_holiday_week, nyse_close_et, prev_nyse_session

    et = ZoneInfo("America/New_York")
    end = as_of + timedelta(hours=hours)
    out = []
    d0 = as_of.astimezone(et).date() - timedelta(days=1)
    for k in range(8):  # two days beyond the 72 h window: Friday events can move back to an in-window day
        d = d0 + timedelta(days=k)
        wd = d.weekday()
        ev = []  # (date, hh, mm, name, class)
        mh = monday_holiday_week(d)
        if (wd == 1 and not mh) or (wd == 2 and mh):
            ev.append((d, 16, 30, "API weekly crude inventories" + (" (holiday-delayed: Monday holiday)" if mh else ""), "oil"))
        if wd == 2 and not mh:
            ev.append((d, 10, 30, "EIA Weekly Petroleum Status Report", "oil"))
        if wd == 3 and mh:
            ev.append((d, 11, 0, "EIA Weekly Petroleum Status Report (holiday-delayed: Monday holiday, Thu 11:00 ET)", "oil"))
        if wd == 4:
            thu = d - timedelta(days=1)
            hol = [x for x in (thu, d) if x in NYSE_CLOSED]
            bh = prev_nyse_session(hol[0]) if hol else d
            ev.append((bh, 13, 0, "Baker Hughes rig count" + (" (holiday-shifted; day and time approximate)" if hol else ""), "oil"))
            if d in CME_CLOSED:
                ev.append((thu, 17, 0, "NYMEX last session before the Friday holiday: ends at or before 17:00 ET (early halt per the CME holiday calendar; "
                           "CL / BZ underlyings stop until Sun 18:00 ET): TradFi-perp weekend gap risk", "oil"))
            else:
                ev.append((d, 17, 0, "NYMEX weekend close (CL / BZ underlyings stop until Sun 18:00 ET): TradFi-perp weekend gap risk"
                           + (" (NYSE holiday; CME holiday hours may apply)" if d in NYSE_CLOSED else ""), "oil"))
            cd = d if d not in NYSE_CLOSED else prev_nyse_session(d)
            hh, mm = nyse_close_et(cd) or (16, 0)
            reopen = "Tue" if (d + timedelta(days=3)) in NYSE_CLOSED else "Mon"
            tag = " (Friday is an NYSE holiday)" if cd != d else (" (early close)" if (hh, mm) == (13, 0) else "")
            ev.append((cd, hh, mm, f"US cash weekend close (QQQ / SPXL underlyings stop until {reopen} 09:30 ET): TradFi-perp weekend gap risk{tag}", "equity"))
            if d == _nth_weekday(d.year, d.month, 4, 3):
                q = d.month in (3, 6, 9, 12)
                ev.append((cd, hh, mm, "US monthly options expiry" + (" (quarterly: index futures / options, 'quad witching')" if q else "")
                           + (" (moved: Friday is an NYSE holiday)" if cd != d else ""), "equity"))
        if wd == 6:
            ev.append((d, 18, 0, "NYMEX Sunday reopen (first CL / BZ futures print after the weekend)", "oil"))
        for dd, hh, mm, name, cls in ev:
            t = datetime(dd.year, dd.month, dd.day, hh, mm, tzinfo=et).astimezone(UTC)
            if as_of < t <= end:
                out.append({"ts": t.isoformat(), "name": name, "kind": "schedule", "class": cls})
    return sorted(out, key=lambda e: e["ts"])


def catalysts(root: Path, as_of: datetime, cls: str, hours: int = HORIZON_H) -> list[dict[str, Any]]:
    from ai_trader.desk import news as N

    ev: list[dict[str, Any]] = []
    try:
        ev += [{**e, "class": "macro"} for e in N.table_events(root / "data" / "research" / "news" / "events" / "events.parquet", as_of, hours)]
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        ev += [{**e, "class": "macro"} for e in N.calendar_events(root / "research" / "calendar", as_of, hours)]
    except Exception:  # noqa: BLE001, S110
        pass
    try:
        for e in N.recurring_events(as_of, hours):
            n = e["name"]
            c = "crypto" if ("Deribit" in n or "CME" in n) else "equity" if "NYSE" in n else "other"
            ev.append({**e, "class": c})
    except Exception:  # noqa: BLE001, S110
        pass
    ev += tradfi_schedule(as_of, hours)
    keep = {"crypto": {"macro", "crypto"}, "oil": {"macro", "oil"}, "equity": {"macro", "equity"}, "macro": {"macro", "equity"}}[cls]
    ev = [e for e in ev if e.get("class") in keep]
    if cls == "crypto":   # one line per Deribit expiry / CME session is enough
        ev = [e for e in ev if not ("daily break" in e["name"])]
    if cls == "equity":
        ev = [e for e in ev if "NYSE cash close" not in e["name"]]
    return sorted({e["ts"] + e["name"]: e for e in ev}.values(), key=lambda e: e["ts"])


# ====================================================================== data access (read-only)

class Data:
    """Bulk loaders: public REST (desk.public whitelist) + the lake + local research files. Nothing is written here."""

    def __init__(self, root: Path, http=None, lq_dir: Path | None = None):
        from ai_trader.desk.public import Bybit, Http

        self.root = root
        self.http = http or Http()
        self.by = Bybit(self.http)
        self._lake = None
        self.lq_dir = lq_dir
        self.errors: list[str] = []

    @property
    def lake(self):
        if self._lake is None:
            from ai_trader.storage.lake import Lake

            lk = Lake()
            lk.con.execute("SET threads = 2")
            lk.con.execute("SET memory_limit = '512MB'")
            self._lake = lk
        return self._lake

    def err(self, what: str, e: Exception) -> None:
        self.errors.append(f"{what}: {type(e).__name__}: {str(e)[:140]}")

    # ---- bars
    def bars_1h(self, syms: list[str], as_of: datetime, days: int = 200) -> dict[str, pl.DataFrame]:
        out: dict[str, pl.DataFrame] = {}
        try:
            d = self.lake.read_asof("bars", as_of, symbols=syms, start=as_of - timedelta(days=days), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                                    columns=["symbol", "event_ts", "close_ts", "open", "high", "low", "close", "volume", "known_ts"])
            if d.height:
                out = {k[0]: g.drop("symbol").sort("event_ts") for k, g in d.group_by(["symbol"])}
        except Exception as e:  # noqa: BLE001
            self.err("lake bars 1h", e)
        hour = as_of.replace(minute=0, second=0, microsecond=0)
        for s in syms:
            b = out.get(s)
            if b is None or b.height < 72 or b["close_ts"].max() < hour - timedelta(hours=1):
                try:
                    r = self.by.kline_n(s, "1h", 1000)
                    out[s] = r.select("event_ts", "close_ts", "open", "high", "low", "close", "volume", "known_ts")
                    out[s + "|src"] = pl.DataFrame({"src": ["rest"]})
                except Exception as e:  # noqa: BLE001
                    self.err(f"rest 1h {s}", e)
        return out

    def oi(self, s: str) -> pl.DataFrame | None:
        try:
            return self.by.open_interest(s, "1h", 200)
        except Exception as e:  # noqa: BLE001
            self.err(f"oi {s}", e)
            return None

    def funding(self, s: str) -> pl.DataFrame | None:
        try:
            return self.by.funding_history(s, 200)
        except Exception as e:  # noqa: BLE001
            self.err(f"funding {s}", e)
            return None

    def rest_4h(self, s: str) -> pl.DataFrame | None:
        try:
            return self.by.kline_n(s, "4h", 1000)
        except Exception as e:  # noqa: BLE001
            self.err(f"rest 4h {s}", e)
            return None

    # ---- lake flow / liquidations
    def _agg3s(self, files: list[str], syms: list[str] | None, start: datetime, as_of: datetime) -> pl.DataFrame:
        """flow_3s flush files -> mergeable 1 m partials (b, s sums; big max; close at the newest 3 s candle `lt`); every
        symbol when syms is None (the file reads dominate the cost, so the day cache keeps all symbols)."""
        if not files:
            return pl.DataFrame()
        source = f"read_parquet({sorted(files)!r}, union_by_name = true)"
        where, params = "known_ts <= ? AND event_ts >= ?", [as_of, start]
        if syms is not None:
            where, params = where + " AND symbol IN (SELECT unnest(?))", [*params, list(syms)]

        def sql(order: str) -> str:  # latest revision per 3 s candle in the Lake.read_asof order (storage.pit_order)
            return f"""SELECT symbol, time_bucket(INTERVAL '1 minute', event_ts) AS event_ts, arg_max(close, event_ts) AS close, max(event_ts) AS lt,
                  sum(buy_notional) AS b, sum(sell_notional) AS s, max(max_trade * close) AS big FROM (
                  SELECT symbol, event_ts, close, buy_notional, sell_notional, max_trade,
                         row_number() OVER (PARTITION BY symbol, event_ts ORDER BY {order}) AS _rn
                  FROM {source}
                  WHERE {where}) WHERE _rn = 1 GROUP BY 1, 2"""

        return pl.from_arrow(pit_order.query(self.lake.con, "flow_3s", source, sql, params))

    def _flow3s_day(self, day: date, p3: Path, syms: list[str], as_of: datetime, cache: Path | None) -> pl.DataFrame:
        """One uncompacted flow_3s day as 1 m partials, incrementally: a cache of the partials of the flush files already
        seen (keyed by the newest write-ms included and the count of files up to it, so a compaction that replaces the
        files invalidates it) is merged with the newer files. The cache is used only when it was built at or before as_of
        and holds every requested symbol. Rows are still filtered by known_ts <= as_of."""
        d0 = datetime(day.year, day.month, day.day, tzinfo=UTC)
        files = []
        for p in p3.glob("*.parquet"):
            try:
                ms = int(p.name.split("-")[1])
            except (IndexError, ValueError):
                ms = 0
            files.append((ms, p.as_posix()))
        files.sort()
        meta_p, data_p = (cache / f"flow1m_{day.isoformat()}.json", cache / f"flow1m_{day.isoformat()}.parquet") if cache else (None, None)
        old, upto = None, -1
        if meta_p is not None and meta_p.is_file() and data_p.is_file():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                ok = (datetime.fromisoformat(meta["built"]) <= as_of and meta.get("symbols") == "all"
                      and sum(1 for ms, _ in files if ms <= meta["upto_ms"]) == meta["n_files"])
                if ok:
                    old, upto = pl.read_parquet(data_p), int(meta["upto_ms"])
            except Exception:  # noqa: BLE001
                old, upto = None, -1
        new_files = [f for ms, f in files if ms > upto and ms <= _ms(as_of)]
        new = self._agg3s(new_files, None if cache is not None else syms, d0, as_of)
        parts = [x.with_columns(pl.col("event_ts").cast(pl.Datetime("us", "UTC")), pl.col("lt").cast(pl.Datetime("us", "UTC")),
                                *(pl.col(c).cast(pl.Float64) for c in ("close", "b", "s", "big"))) for x in (old, new) if x is not None and x.height]
        if not parts:
            return pl.DataFrame()
        m = (pl.concat(parts, how="vertical_relaxed").sort("lt").group_by(["symbol", "event_ts"])
             .agg(pl.col("close").last(), pl.col("lt").max(), pl.col("b").sum(), pl.col("s").sum(), pl.col("big").max()))
        if cache is not None and new_files:
            try:
                cache.mkdir(parents=True, exist_ok=True)
                m.write_parquet(data_p)
                used = [ms for ms, f in files if ms <= _ms(as_of)]
                meta_p.write_text(json.dumps({"built": as_of.isoformat(), "symbols": "all", "upto_ms": max(used) if used else -1,
                                              "n_files": len(used)}), encoding="utf-8")
            except Exception as e:  # noqa: BLE001
                self.err("flow cache write", e)
        return m.filter(pl.col("symbol").is_in(syms))

    def flow_1m(self, syms: list[str], start: datetime, as_of: datetime, cache: Path | None = None) -> dict[str, pl.DataFrame]:
        base = self.lake.root
        f1, frames = [], []
        d = start.date()
        while d <= as_of.date():
            p1 = base / "flow_1m" / "venue=bybit" / "category=linear" / f"date={d.isoformat()}"
            p3 = base / "flow_3s" / "venue=bybit" / "category=linear" / f"date={d.isoformat()}"
            if p1.is_dir() and any(p1.glob("*.parquet")):
                f1 += [p.as_posix() for p in p1.glob("*.parquet")]
            elif p3.is_dir():
                x = self._flow3s_day(d, p3, syms, as_of, cache)
                if x.height:
                    frames.append(x.drop("lt"))
            d += timedelta(days=1)
        if f1:
            source = f"read_parquet({sorted(f1)!r}, union_by_name = true)"

            def sql(order: str) -> str:  # the Lake.read_asof per-key order (storage.pit_order)
                return f"""SELECT symbol, event_ts, close, buy_notional AS b, sell_notional AS s, max_trade * close AS big FROM (
                      SELECT *, row_number() OVER (PARTITION BY symbol, event_ts ORDER BY {order}) AS _rn
                      FROM {source}
                      WHERE known_ts <= ? AND event_ts >= ? AND symbol IN (SELECT unnest(?))) WHERE _rn = 1"""

            frames.append(pl.from_arrow(pit_order.query(self.lake.con, "flow_1m", source, sql, [as_of, start, list(syms)])))
        frames = [f.select("symbol", pl.col("event_ts").cast(pl.Datetime("us", "UTC")), *(pl.col(c).cast(pl.Float64) for c in ("close", "b", "s", "big")))
                  for f in frames if f.height]
        if not frames:
            return {}
        d = (pl.concat(frames, how="vertical_relaxed").filter((pl.col("event_ts") >= start) & (pl.col("event_ts") <= as_of))
             .unique(["symbol", "event_ts"], keep="first").sort(["symbol", "event_ts"]))
        return {k[0]: g.drop("symbol") for k, g in d.group_by(["symbol"])}

    def liquidations(self, syms: list[str], start: datetime, as_of: datetime, cache: Path | None = None) -> dict[str, pl.DataFrame]:
        """Recorded liquidations (lake, known_ts <= as_of) of the last window. Parts are named part-<write ms>; parts
        written at or before as_of that were already read are kept in an incremental cache (rows of every symbol, last
        HORIZON_H + 24 h), validated by the count of parts up to its watermark."""
        try:
            base = self.lake.root / "liquidations" / "venue=bybit"
            lo = _ms(start - timedelta(hours=1))
            allf = []
            for p in base.rglob("part-*.parquet"):
                try:
                    ms = int(p.name.split("-")[1])
                except (IndexError, ValueError):
                    ms = lo                                   # unnamed part: always read
                if ms <= _ms(as_of):
                    allf.append((ms, p.as_posix()))
            allf.sort()
            files = [(ms, f) for ms, f in allf if ms >= lo]
            meta_p, data_p = (cache / "liq.json", cache / "liq.parquet") if cache else (None, None)
            old, upto = None, -1
            if meta_p is not None and meta_p.is_file() and data_p.is_file():
                try:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                    same = sum(1 for ms, _ in allf if meta["files_lo_ms"] <= ms <= meta["upto_ms"]) == meta["n_files"]
                    if datetime.fromisoformat(meta["built"]) <= as_of and same and meta["files_lo_ms"] <= lo:
                        old, upto = pl.read_parquet(data_p), int(meta["upto_ms"])
                except Exception:  # noqa: BLE001
                    old, upto = None, -1
            new_files = [f for ms, f in files if ms > upto]
            parts = [old] if old is not None and old.height else []
            if new_files:
                sql = f"""SELECT symbol, event_ts, side, price, size, max(known_ts) AS known_ts FROM read_parquet({new_files!r}, union_by_name = true)
                          WHERE known_ts <= ? AND event_ts >= ? GROUP BY 1, 2, 3, 4, 5"""
                parts.append(pl.from_arrow(self.lake.con.sql(sql, params=[as_of, start - timedelta(hours=24)]).to_arrow_table()))
            parts = [x.with_columns(pl.col("event_ts").cast(pl.Datetime("us", "UTC")), pl.col("known_ts").cast(pl.Datetime("us", "UTC")),
                                    pl.col("price").cast(pl.Float64), pl.col("size").cast(pl.Float64)) for x in parts if x.height]
            if not parts:
                return {}
            d = pl.concat(parts, how="vertical_relaxed").unique(["symbol", "event_ts", "side", "price", "size"], keep="first")
            if cache is not None and new_files:
                try:
                    cache.mkdir(parents=True, exist_ok=True)
                    keep = d.filter(pl.col("event_ts") >= as_of - timedelta(hours=HORIZON_H + 24))
                    keep.write_parquet(data_p)
                    flo = files[0][0] if files else lo
                    meta_p.write_text(json.dumps({"built": as_of.isoformat(), "upto_ms": files[-1][0] if files else -1, "files_lo_ms": flo,
                                                  "n_files": len(files)}), encoding="utf-8")
                except Exception as e:  # noqa: BLE001
                    self.err("liq cache write", e)
            d = d.filter((pl.col("event_ts") >= start) & pl.col("symbol").is_in(syms)).sort(["symbol", "event_ts"])
            return {k[0]: g.drop("symbol") for k, g in d.group_by(["symbol"])}
        except Exception as e:  # noqa: BLE001
            self.err("lake liquidations", e)
            return {}

    # ---- research files
    def lq_map(self, as_of: datetime) -> tuple[Path | None, dict | None]:
        cands = []
        dirs = [self.lq_dir] if self.lq_dir else []
        env = os.environ.get("AI_TRADER_LQ_MAP_DIR")
        if env:
            dirs.append(Path(env))
        dirs += sorted((self.root / "data" / "research" / "lq2").glob("site*"))
        for d in dirs:
            p = d / "index.json"
            if p.is_file():
                try:
                    ix = json.loads(p.read_text(encoding="utf-8"))
                    t = datetime.fromtimestamp(int(ix["as_of"]) / 1000, UTC)
                    if t <= as_of:
                        cands.append((t, d, ix))
                except Exception:  # noqa: BLE001, S112
                    continue
        if not cands:
            return None, None
        t, d, ix = max(cands, key=lambda c: c[0])
        return d, ix

    def lq_symbol(self, d: Path | None, sym: str) -> dict | None:
        if d is None:
            return None
        p = d / "data" / f"{sym}.json"
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None

    def tuples(self, as_of: datetime, hours: int = HORIZON_H) -> pl.DataFrame | None:
        base = self.root / "data" / "research" / "sent_llm" / "tuples"
        files = []
        for k in range(hours // 24 + 2):
            dd = base / (as_of - timedelta(days=k)).date().isoformat()
            files += [p for p in dd.glob("*.parquet")] if dd.is_dir() else []
        if not files:
            return None
        cols = ["doc_id", "k", "title", "knowledge_ts", "polarity", "magnitude", "novelty", "certainty", "assets", "scope", "event_class"]
        try:
            fr = [pl.read_parquet(p, columns=cols) for p in files]
            t = pl.concat(fr, how="diagonal_relaxed")
        except Exception as e:  # noqa: BLE001
            self.err("sent tuples", e)
            return None
        return (t.filter((pl.col("knowledge_ts") <= as_of) & (pl.col("knowledge_ts") > as_of - timedelta(hours=hours)))
                .unique(["doc_id", "k"], keep="first"))


# ====================================================================== spec A signals

def spec_a(data: Data, syms: list[str], as_of: datetime) -> dict[str, Any]:
    """SymbolSignals per symbol: the lake (agent.trend_sleeves) when warm there, else Bybit REST 4h bars through the
    same market_frame (marked source 'rest')."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.frame import market_frame

    out: dict[str, Any] = {}
    pf = None
    try:   # one lake read of the last SIG_DAYS
        pf = TS._Prefetched(data.lake.read_asof("bars", as_of, symbols=syms, start=as_of - timedelta(days=SIG_DAYS),
                                                filters={"venue": "bybit", "price_type": "last", "freq": "4h"}))
    except Exception as e:  # noqa: BLE001
        data.err("spec A lake 4h", e)
    for s in syms:
        sg = None
        try:
            if pf is not None:
                sg = TS.signals_from_frame(s, market_frame(s, "4h", as_of, funding=False, oi=False, lake=pf), as_of)
        except Exception as e:  # noqa: BLE001
            data.err(f"spec A {s}", e)
        if sg is not None and sg.warm:
            out[s] = (sg, "lake")
            continue
        b4 = data.rest_4h(s)
        if b4 is None or b4.height < 50:
            out[s] = (sg, "lake (not warm)") if sg is not None and len(sg) else (None, "no 4h history")
            continue
        try:
            from ai_trader.desk.public import closed
            from ai_trader.research.frame import market_frame

            b4 = closed(b4, as_of).with_columns(pl.lit(s).alias("symbol"))
            f4 = market_frame(s, "4h", as_of, funding=False, oi=False, lake=TS._Prefetched(b4))
            sg2 = TS.signals_from_frame(s, f4, as_of)
            out[s] = (sg2, "rest" if sg2.warm else "rest (not warm)")
        except Exception as e:  # noqa: BLE001
            data.err(f"spec A rest {s}", e)
            out[s] = (sg, "error")
    return out


def momentum_block(sg, src: str, side: int, as_of: datetime, entry_ms: int | None, base: dict | None) -> dict[str, Any]:
    if sg is None or len(sg) < 8:
        return {"status": f"no spec A signal ({src})"}
    s = sg.s["zoo_ew"]
    a = side * s
    out = {"source": src, "warm": bool(sg.warm), "bar_close": sg.last_close().isoformat() if sg.last_close() else None,
           "s_last7": [_r(x, 3) for x in s[-7:]], "s": _r(s[-1], 3), "a": _r(a[-1], 3), "slope_6": _r(a[-1] - a[-7], 3),
           "sigma_4h": _r(sg.sigma4[-1], 5)}
    sig = sg.sigma4[np.isfinite(sg.sigma4)]
    if len(sig) > 200:
        out["sigma_4h_pct_180d"] = _r(float((sig[-1080:] <= sig[-1]).mean()), 3)
    if entry_ms:
        out["age_h"] = _r((_ms(as_of) - entry_ms) / 3.6e6, 1)
        k = np.nonzero(sg.close_ms >= entry_ms)[0]
        if len(k):
            out["a_at_entry_close"] = _r(a[k[0]], 3)
    if base:
        out["base_rate"] = base_lookup(base, float(a[-1]), float(a[-1] - a[-7]))
        life = base.get("life") or {}
        if life:
            out["trend_life_days"] = life
    if not sg.warm:
        out["warning"] = "spec A needs 414 4h bars; this value uses a short history (not the live rule's signal)"
    return out


def base_bucket(a: float, slope: float) -> str:
    ab = "0.30-0.50" if a < 0.5 else "0.50-0.70" if a < 0.7 else ">=0.70"
    sb = "fading" if slope <= -0.15 else "strengthening" if slope >= 0.15 else "flat"
    return f"{ab}|{sb}"


def base_lookup(base: dict, a: float, slope: float) -> dict[str, Any]:
    if a < 0.30:
        return {"bucket": f"a {a:+.2f} below entry threshold: no base-rate bucket (spec A would not hold a fresh entry here)"}
    k = base_bucket(a, slope)
    return {"bucket": k, **{seg: (base.get("base", {}).get(seg, {}) or {}).get(k) for seg in ("llm_in_sample", "clean_holdout")},
            "built": base.get("built"), "note": "history of universe L 4h states with |s| >= 0.30 (descriptive, overlapping 72 h windows)"}


# ====================================================================== the card

def _stop_sig(price: float, stop: float | None, sigma4: float | None) -> float | None:
    if not stop or not price or not sigma4 or sigma4 <= 0:
        return None
    return abs(math.log(stop / price)) / sigma4


def driver_block(sym: str, side: int, b1: dict[str, pl.DataFrame], sigs: dict[str, Any], as_of: datetime) -> tuple[list[dict], dict | None]:
    prim, drv = drivers_for(sym)
    me = b1.get(sym)
    out, prim_row = [], None
    for d in drv:
        b = b1.get(d)
        if b is None or b.height < 48:
            out.append({"symbol": d, "status": "no bars"})
            continue
        c = float(b["close"][-1])
        s1 = sigma_1h(b)
        s24 = s1 * math.sqrt(24) if s1 else None
        row: dict[str, Any] = {"symbol": d, "primary": d == prim, "price": c, "bar_close": b["close_ts"][-1].isoformat()}
        for h in (24, 72):
            p0 = b.filter(pl.col("close_ts") <= b["close_ts"][-1] - timedelta(hours=h))
            row[f"ret_{h}h_logpct"] = _r(100 * math.log(c / float(p0["close"][-1])), 2) if p0.height else None
        w = b.filter(pl.col("event_ts") >= as_of - timedelta(hours=72))
        hi, lo = float(w["high"].max()), float(w["low"].min())
        row["hi72"], row["lo72"] = hi, lo
        if s24:
            row["to_hi72_sig24"], row["to_lo72_sig24"] = _r(math.log(hi / c) / s24, 2), _r(math.log(lo / c) / s24, 2)
        beta = None
        if me is not None and me.height > 100:
            j = (me.select("close_ts", pl.col("close").alias("a")).join(b.select("close_ts", pl.col("close").alias("d")), on="close_ts")
                 .sort("close_ts").tail(721))
            if j.height > 100:
                ra, rd = np.diff(np.log(j["a"].to_numpy())), np.diff(np.log(j["d"].to_numpy()))
                ok = np.isfinite(ra) & np.isfinite(rd) & (rd != 0)
                ra, rd = ra[ok], rd[ok]
                if len(ra) > 50 and np.var(rd) > 0:
                    beta = float(np.cov(ra, rd)[0, 1] / np.var(rd, ddof=1))
                    row["beta_30d_1h"], row["corr_30d_1h"] = _r(beta, 2), _r(float(np.corrcoef(ra, rd)[0, 1]), 2)
        sg = (sigs.get(d) or (None, ""))[0]
        if sg is not None and len(sg) > 7:
            ds = sg.s["zoo_ew"]
            row["spec_a_s"], row["spec_a_slope6"] = _r(ds[-1], 3), _r(ds[-1] - ds[-7], 3)
        # favourable direction of the driver for our position: side x sign(beta) (beta unknown -> +1)
        fav = side * (1 if beta is None or beta >= 0 else -1)
        row["fav_dir"] = "up" if fav > 0 else "down"
        if s24:
            gap = (math.log(hi / c) if fav > 0 else math.log(c / lo)) / s24       # distance left to the 72 h extreme in our favour
            row["at_extreme_in_our_favour"] = bool(gap <= DRIVER_SIG24)
        if "spec_a_s" in row:
            da = fav * row["spec_a_s"]
            row["spec_a_a_for_us"] = _r(da, 3)
            row["spec_a_fading"] = bool(da < A_WEAK and fav * row["spec_a_slope6"] <= SLOPE_1)
        out.append(row)
        if d == prim:
            prim_row = row
    return out, prim_row


def build_card(pos: dict, ctx: dict) -> dict[str, Any]:
    """pos: {symbol, side, kind (open / candidate / prospective), source, entry, stop, entry_ms}; ctx: loaded data."""
    sym, side = pos["symbol"], _side_int(pos["side"])
    as_of: datetime = ctx["as_of"]
    cls = asset_class(sym)
    b1 = ctx["b1"].get(sym)
    card: dict[str, Any] = {"symbol": sym, "side": "long" if side > 0 else "short", "kind": pos.get("kind", "open"), "source": pos.get("source"),
                            "entry": pos.get("entry"), "stop": pos.get("stop"), "entry_ts": datetime.fromtimestamp(pos["entry_ms"] / 1000, UTC).isoformat() if pos.get("entry_ms") else None,
                            "asset_class": cls, "as_of": as_of.isoformat(), "version": VERSION}
    if b1 is None or b1.height < 30:
        card["status"] = "no 1h bars"
        return card
    price = float(ctx["last"].get(sym) or b1["close"][-1])
    s1 = sigma_1h(b1)
    s24 = s1 * math.sqrt(24) if s1 else None
    card["price"] = price
    card["sigma_pct"] = {"1h": _r(100 * s1, 3) if s1 else None, "24h": _r(100 * s24, 3) if s24 else None}
    if card["entry"]:
        card["pnl_logpct"] = _r(100 * side * math.log(price / float(card["entry"])), 2)
    sg, src = ctx["sigs"].get(sym) or (None, "n/a")
    mom = momentum_block(sg, src, side, as_of, pos.get("entry_ms"), ctx.get("base"))
    reg = ctx["regimes"].get(sym) or {}
    mom["v0"] = {k: reg.get(k) for k in ("cell", "label", "dir_state", "vol_state", "status")}
    sig4 = mom.get("sigma_4h") or ((s1 * 2) if s1 else None)
    stop_sig = _stop_sig(price, card["stop"], sig4)
    mom["stop_dist_sig4h"] = _r(stop_sig, 2)
    if card["stop"]:
        mom["stop_dist_logpct"] = _r(100 * abs(math.log(float(card["stop"]) / price)), 2)
    card["momentum"] = mom
    # flow + positioning
    fl = flow_features(ctx["flow"].get(sym), as_of, side)
    oi = oi_features(ctx["oi"].get(sym), b1, as_of, side, s24)
    fu = funding_features(ctx["funding"].get(sym), as_of)
    lq = liq_features(ctx["liq"].get(sym), as_of, side)
    card["flow"] = fl
    card["positioning"] = {"oi": oi, "funding": fu, "liquidations": lq,
                           "lq3_map": lq_card(ctx["lq"].get(sym), price, b1, s24) if ctx.get("lq_dir") else {"status": "no LQ3 map known at as_of"}}
    try:
        from ai_trader.desk.geometry import liq_map

        o = ctx["oi"].get(sym)
        card["positioning"]["oi_model_7d"] = liq_map(b1, o, as_of, price) if o is not None else {"status": "no OI"}
    except Exception as e:  # noqa: BLE001
        card["positioning"]["oi_model_7d"] = {"status": f"error {type(e).__name__}"}
    # levels
    zc = ctx["zones"].get(sym) or {}
    lv: dict[str, Any] = {"pivots": pivots(b1, price, as_of, s24)[:14], "srz": zc}
    zone_near, zone_obs = None, None
    if zc and not zc.get("status"):
        key = "below" if side < 0 else "above"
        zs = (zc.get("zones") or {}).get(key) or []
        hits = [z for z in zs if z.get("d_sigma") is not None and z["d_sigma"] <= ZONE_SIG1H and (z.get("confluence") or 0) >= ZONE_CONF]
        zone_near = bool(hits)
        if hits:
            z = hits[0]
            zone_obs = (f"SRZ zone {z['lo']:.6g}-{z['hi']:.6g} [{'+'.join(z.get('groups') or [])}] {z['d_sigma']} sigma_1h {key}: touch 24h "
                        f"{z['p_touch']['24h']:.0%}, hold-if-touched {z['p_hold_if_touched']:.0%} (null {z['p_hold_null']:.0%})")
        elif zs:
            z = zs[0]
            zone_obs = f"nearest SRZ zone {key} {z['lo']:.6g}-{z['hi']:.6g} at {z['d_sigma']} sigma_1h (confluence {z.get('confluence')})"
    card["levels"] = lv
    drv, prim = driver_block(sym, side, ctx["b1"], ctx["sigs"], as_of)
    card["drivers"] = drv
    driver_flag, driver_obs = None, None
    if prim is not None and "at_extreme_in_our_favour" in prim:
        driver_flag = bool(prim["at_extreme_in_our_favour"] or prim.get("spec_a_fading"))
        bits = []
        if prim["at_extreme_in_our_favour"]:
            lvl = prim["lo72"] if prim["fav_dir"] == "down" else prim["hi72"]
            bits.append(f"{prim['symbol'][:-4]} within {DRIVER_SIG24} sigma_24h of its 72h {'low' if prim['fav_dir'] == 'down' else 'high'} {lvl:.6g} (a level test)")
        if prim.get("spec_a_fading"):
            bits.append(f"{prim['symbol'][:-4]} spec A for us {prim['spec_a_a_for_us']:+.2f}, fading")
        driver_obs = "; ".join(bits) or f"{prim['symbol'][:-4]} not at a 72h extreme in our favour (beta {prim.get('beta_30d_1h')})"
    # news + catalysts
    nw = news_features(ctx["tuples"], sym, drivers_for(sym)[1], cls, side, as_of)
    card["news"] = nw
    card["catalysts"] = ctx["catalysts"].get(cls, [])
    # points / verdict
    feats = {"side": side, "a": mom.get("a"), "slope": mom.get("slope_6"), "stop_sig": stop_sig, "fund_pct": fu.get("pct"),
             "fav_sig_24h": oi.get("fav_sig_24h"), "dln_oi_24h": oi.get("dln_oi_24h"), "imb_24h": (fl.get("windows", {}).get("24h") or {}).get("imbalance"),
             "cvd_div": fl.get("cvd_div"), "large_imb": (fl.get("large") or {}).get("imbalance_24h"),
             "liq_own_24h": lq.get("own_24h"), "liq_other_24h": lq.get("other_24h"), "zone_near": zone_near, "zone_obs": zone_obs,
             "driver_flag": driver_flag, "driver_obs": driver_obs, "news_net_24h": nw.get("net_24h"), "news_n_24h": nw.get("n_24h", 0)}
    if (fl.get("windows", {}).get("24h") or {}).get("coverage", 0) is not None and (fl.get("windows", {}).get("24h") or {}).get("coverage", 0) < 0.5:
        for k in ("imb_24h", "cvd_div", "large_imb"):
            feats[k] = None                                     # flow too thin to score (recorder gap / closed market)
        card["flow"]["scored"] = False
    pts = score_points(feats)
    S, verdict = verdict_of(pts)
    cS, cverdict = verdict_of(pts, CORE_KEYS)
    card["points"] = pts
    card["score"], card["verdict"] = S, verdict
    card["core_score"], card["core_verdict"] = cS, cverdict
    card["action"] = action_of(verdict, card["kind"], pts)
    card["key_obs"] = [f"{k}: {v['obs']}" for k, v in sorted(pts.items(), key=lambda kv: -kv[1]["pts"]) if v["pts"] > 0][:4]
    card["supportive"] = supportive(card, feats, pts)
    card["conditions"] = conditions(card, prim, s24)
    if ctx.get("base") and ctx["base"].get("core"):
        card["core_calibration"] = {seg: (ctx["base"]["core"].get(seg) or {}).get(cverdict) for seg in ("llm_in_sample", "clean_holdout")}
    return card


def supportive(card: dict, f: dict, pts: dict) -> list[str]:
    side = f["side"]
    out = []
    if f.get("a") is not None and f["a"] >= 0.5:
        out.append(f"spec A strong for the position (a {f['a']:+.2f})")
    if f.get("slope") is not None and f["slope"] >= 0.15:
        out.append(f"signal strengthening ({f['slope']:+.2f} over 24h)")
    lab = card["positioning"]["oi"].get("read_24h", "")
    if lab.startswith("fuelled"):
        out.append("OI rising with the move (new positioning on our side)")
    if f.get("imb_24h") is not None and f["imb_24h"] * side > 0.03:
        out.append(f"24h taker flow with us ({f['imb_24h']:+.3f})")
    if f.get("cvd_div") is False and (card["flow"].get("cvd") or {}).get("price_new_extreme_24h"):
        out.append("CVD confirmed the new price extreme")
    lq = card["positioning"]["liquidations"]
    if lq.get("other_24h", 0) > LIQ_RATIO * max(lq.get("own_24h", 0), 1) and lq.get("other_24h", 0) > 0:
        out.append(f"other side being liquidated (${lq['other_24h']:,.0f} vs ${lq['own_24h']:,.0f} in 24h)")
    if f.get("news_net_24h") is not None and f.get("news_n_24h", 0) >= NEWS_MIN and f["news_net_24h"] * side > 0.25:
        out.append(f"news flow with us (net {f['news_net_24h']:+.2f}, n {f['news_n_24h']})")
    return out[:4]


def conditions(card: dict, prim: dict | None, s24: float | None) -> list[str]:
    side = 1 if card["side"] == "long" else -1
    price = card["price"]
    out = []
    mom = card["momentum"]
    if mom.get("a") is not None:
        out.append(f"if a 4h close puts s x side <= 0 (now {mom['a']:+.2f}) -> the spec A rule exits (taker at that close)")
    piv = card["levels"]["pivots"]
    far = [p for p in piv if p.get("dist_sig24") is not None and abs(p["dist_sig24"]) >= 0.25]   # a level, not noise around the price
    up = sorted([p for p in far if p["price"] > price and p["kind"] in ("72h high", "prior day high", "7d high", "week open")], key=lambda p: p["price"])
    dn = sorted([p for p in far if p["price"] < price and p["kind"] in ("72h low", "prior day low", "7d low", "week open")], key=lambda p: -p["price"])
    adv, fav = (up, dn) if side < 0 else (dn, up)
    if adv:
        p = adv[0]
        out.append(f"if price 4h-closes {'above' if side < 0 else 'below'} {p['price']:.6g} ({p['kind']}, {p['dist_sig24']:+.1f} sigma_24h) -> "
                   f"short-term structure turns against the position: escalate one class")
    if fav:
        p = fav[0]
        out.append(f"if price breaks {'below' if side < 0 else 'above'} {p['price']:.6g} ({p['kind']}) with OI rising and taker flow with us -> continuation; hold")
    if card.get("stop"):
        out.append(f"exchange stop {float(card['stop']):.6g} ({mom.get('stop_dist_sig4h')} sigma_4h, {mom.get('stop_dist_logpct')}%) is the hard exit")
    if prim is not None and prim.get("hi72") is not None:
        lvl = prim["hi72"] if prim["fav_dir"] == "down" else prim["lo72"]
        out.append(f"if {prim['symbol'][:-4]} 4h-closes {'above' if prim['fav_dir'] == 'down' else 'below'} its 72h {'high' if prim['fav_dir'] == 'down' else 'low'} "
                   f"{lvl:.6g} -> the driver turns against us (beta {prim.get('beta_30d_1h')}): at risk at least")
    fw = (card["flow"].get("windows") or {}).get("24h") or {}
    if fw.get("imbalance") is not None:
        out.append(f"if 24h taker imbalance moves past {'+' if side < 0 else '-'}0.03 (now {fw['imbalance']:+.3f}) with OI rising -> "
                   f"the other side is building: at risk")
    return out[:6]


# ====================================================================== positions

def open_positions(root: Path, as_of: datetime, max_age_days: int = 14) -> list[dict]:
    """Open live trades from data/live/state.json (closed_ms empty, submitted within max_age_days). Read-only; only symbol,
    side, entry, stop and times are used (no balances, no P&L fields)."""
    p = root / "data" / "live" / "state.json"
    if not p.is_file():
        return []
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for t in d.get("trades") or []:
        if t.get("closed_ms") is not None or not t.get("symbol"):
            continue
        t0 = t.get("first_fill_ms") or t.get("entry_done_ms") or t.get("submitted_ms")
        if not t0 or t0 > _ms(as_of) or t0 < _ms(as_of - timedelta(days=max_age_days)):
            continue
        iid = str(t.get("intent_id") or "")
        out.append({"symbol": t["symbol"], "side": str(t.get("side")).lower(), "kind": "open", "entry": t.get("avg_entry"), "stop": t.get("stop"),
                    "entry_ms": int(t0), "source": "live main: spec A" if "-zoo-" in iid else f"live main: {iid[:40]}"})
    return out


def mm_positions(root: Path, as_of: datetime, fresh_min: int = 30) -> list[dict]:
    """Symbols of a live short-only MM run (newest data/mm/mainnet-mm*/ with a leaderboard written in the last 30 min) with
    the hard stop from config/mm_oil_short.yaml. Inventory and entry are not read (no account call)."""
    runs = sorted((root / "data" / "mm").glob("mainnet-mm*"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for r in runs[:3]:
        lb = r / "leaderboard.json"
        st = r / "symbols.txt"
        if not (lb.is_file() and st.is_file()) or datetime.fromtimestamp(lb.stat().st_mtime, UTC) < as_of - timedelta(minutes=fresh_min):
            continue
        syms = [s.strip() for s in st.read_text(encoding="utf-8").split() if s.strip()]
        bias = {}
        try:
            import yaml

            bias = (yaml.safe_load((root / "config" / "mm_oil_short.yaml").read_text(encoding="utf-8")) or {}).get("bias") or {}
        except Exception:  # noqa: BLE001, S110
            pass
        for s in syms:
            b = bias.get(s) or {}
            if b.get("short_only"):
                out.append({"symbol": s, "side": "short", "kind": "open", "entry": None, "stop": b.get("stop_above"), "entry_ms": None,
                            "source": f"oil MM short-only ({r.name}; stop_above from config)"})
        break
    return out


def parse_symbols(items: list[str] | None) -> list[dict]:
    out = []
    for it in items or []:
        parts = it.split(":")
        s = parts[0].upper()
        if s in FORBIDDEN or s.startswith("SPY"):
            raise SystemExit(f"{s}: never SPY / SPYUSDT (standing rule)")
        out.append({"symbol": s, "side": parts[1].lower() if len(parts) > 1 else None, "kind": parts[2] if len(parts) > 2 else "prospective",
                    "entry": None, "stop": float(parts[3]) if len(parts) > 3 else None, "entry_ms": None, "source": "cli"})
    return out


def session_candidates(root: Path, as_of: datetime, max_age_h: float = 5.0) -> list[dict] | None:
    """Gate-passed spec A (trend_zoo_ew) candidates of the newest decision session known at as_of (data/sessions/S*/
    candidates.json, session as_of <= as_of and <= max_age_h old), strongest |s| first, with the session's proposed
    entry and stop. None when no such session exists."""
    best = None
    for d in (root / "data" / "sessions").glob("S*"):
        sj, cj = d / "session.json", d / "candidates.json"
        if not (sj.is_file() and cj.is_file()):
            continue
        try:
            t = datetime.fromisoformat(json.loads(sj.read_text(encoding="utf-8"))["as_of"])
        except Exception:  # noqa: BLE001, S112
            continue
        if t <= as_of and (best is None or t > best[0]):
            best = (t, d)
    if best is None or (as_of - best[0]).total_seconds() > max_age_h * 3600:
        return None
    try:
        rows = json.loads((best[1] / "candidates.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    out = []
    for c in rows if isinstance(rows, list) else []:
        if c.get("sleeve") != "trend_zoo_ew" or (c.get("gate") or {}).get("decision") != "pass" or c.get("blocked"):
            continue
        out.append({"symbol": c["symbol"], "side": c["side"], "kind": "candidate", "entry": None, "stop": c.get("stop"), "entry_ms": None,
                    "proposed_entry": c.get("entry"), "s": c.get("sleeve_signal"),
                    "source": f"spec A candidate, session {best[1].name} (gate pass; stop = the session's proposal)"})
    return sorted(out, key=lambda c: -abs(c.get("s") or 0))


# ====================================================================== run

def run(root: Path | None = None, *, positions: list[dict] | None = None, candidates: int = 2, live: bool = True, write: bool = True,
        out_dir: Path | None = None, lq_dir: Path | None = None, as_of_override: datetime | None = None, srz_all: bool = False,
        skip: tuple[str, ...] = CANDIDATE_SKIP, log=print) -> dict[str, Any]:
    from ai_trader.core.config import load
    from ai_trader.desk.public import closed

    root = root or load().root
    t0 = time.monotonic()
    timings: dict[str, float] = {}

    def lap(k, t=[t0]):  # noqa: B006
        timings[k] = round(time.monotonic() - t[0], 2)
        t[0] = time.monotonic()

    now = as_of_override or datetime.now(UTC)
    data = Data(root, lq_dir=lq_dir)
    pos = list(positions or [])
    if live:
        have = {p["symbol"] for p in pos}
        pos += [p for p in open_positions(root, now) + mm_positions(root, now) if p["symbol"] not in have]
    for p in pos:
        if p["symbol"] in FORBIDDEN:
            raise SystemExit("never SPY / SPYUSDT")
    pos_syms = [p["symbol"] for p in pos]
    # spec A candidates: the newest decision session's gate-passed spec A candidates (<= 5 h old, known at as_of);
    # without one, a scan of universe L (slower: one market_frame per symbol)
    from ai_trader.agent import trend_sleeves as TS

    cand: list[dict] = []
    scan = False
    if candidates > 0:
        sc = session_candidates(root, now)
        if sc is None:
            scan = True
        else:
            cand = [c for c in sc if c["symbol"] not in pos_syms and c["symbol"] not in skip][:candidates]
    prim = sorted({drivers_for(s)[0] for s in pos_syms + [c["symbol"] for c in cand] if drivers_for(s)[0]} | {"BTCUSDT"})
    sig_syms = list(dict.fromkeys(pos_syms + [c["symbol"] for c in cand] + prim + (list(TS.UNIVERSE_L) if scan else [])))
    sigs = spec_a(data, sig_syms, now)
    lap("spec_a")
    if scan:
        rows = []
        for s in TS.UNIVERSE_L:
            sg = (sigs.get(s) or (None, ""))[0]
            if s in pos_syms or s in skip or sg is None or not sg.warm:
                continue
            v = sg.last("zoo_ew")
            if abs(v) >= TS.THETA:
                rows.append((abs(v), s, "long" if v > 0 else "short"))
        for _, s, sd in sorted(rows, reverse=True)[:candidates]:
            cand.append({"symbol": s, "side": sd, "kind": "candidate", "entry": None, "stop": None, "entry_ms": None,
                         "source": "spec A candidate (|s| >= 0.30, universe L scan; gate not checked)"})
    for p in pos:
        if not p.get("side"):
            sg = (sigs.get(p["symbol"]) or (None, ""))[0]
            p["side"] = ("long" if sg.last("zoo_ew") >= 0 else "short") if sg is not None and len(sg) else "long"
    allpos = pos + cand
    card_syms = [p["symbol"] for p in allpos]
    drv = sorted({d for s in card_syms for d in drivers_for(s)[1]} - set(card_syms))
    # REST first (as the snapshot: as_of = the time the last response arrived)
    tk = {}
    try:
        tl, _ = data.by.tickers()
        tk = {x["symbol"]: float(x["lastPrice"]) for x in tl if x.get("symbol") in set(card_syms + drv)}
    except Exception as e:  # noqa: BLE001
        data.err("tickers", e)
    oi = {s: data.oi(s) for s in card_syms}
    fund = {s: data.funding(s) for s in card_syms}
    lap("rest")
    b1raw = data.bars_1h(card_syms + drv, now)
    lap("bars")
    as_of = as_of_override or max(data.http.last_known or now, datetime.now(UTC))
    b1 = {k: closed(v, as_of) for k, v in b1raw.items() if "|" not in k}
    src_rest = {k.split("|")[0] for k in b1raw if "|" in k}
    from ai_trader.desk.xs import regime_cells

    try:
        regimes = regime_cells({s: b1[s] for s in card_syms if s in b1 and s not in src_rest}, as_of)
    except Exception as e:  # noqa: BLE001
        data.err("regime", e)
        regimes = {}
    lap("regime")
    try:
        flow = data.flow_1m(card_syms, as_of - timedelta(hours=HORIZON_H), as_of, cache=(out_dir or (root / OUT_REL)) / "cache" if write else None)
    except Exception as e:  # noqa: BLE001
        data.err("flow", e)
        flow = {}
    lap("flow")
    liq = data.liquidations(card_syms, as_of - timedelta(hours=HORIZON_H), as_of, cache=(out_dir or (root / OUT_REL)) / "cache" if write else None)
    lq_d, lq_ix = data.lq_map(as_of)
    lq = {s: data.lq_symbol(lq_d, s) for s in card_syms}
    lap("liq_lq")
    zones: dict[str, Any] = {}
    try:
        from ai_trader.research.srz.card import _evidence, load_model, zone_card

        srz_model, srz_ev = load_model(), _evidence()

        for s in [p["symbol"] for p in allpos if srz_all or p.get("kind") == "open"]:
            if s in src_rest:
                zones[s] = {"status": "no lake 1h history (SRZ needs 30 days in the lake)"}
                continue
            try:
                zones[s] = zone_card(s, as_of, lake=data.lake, model=srz_model, evidence=srz_ev)
            except Exception as e:  # noqa: BLE001
                zones[s] = {"status": f"error {type(e).__name__}: {str(e)[:80]}"}
    except Exception as e:  # noqa: BLE001
        data.err("srz", e)
    lap("srz")
    tuples = data.tuples(as_of)
    cats = {c: catalysts(root, as_of, c) for c in {asset_class(s) for s in card_syms}}
    base = load_base(root)
    lap("news_cal")
    ctx = {"as_of": as_of, "b1": b1, "last": tk, "sigs": sigs, "regimes": regimes, "flow": flow, "oi": oi, "funding": fund, "liq": liq,
           "lq": lq, "lq_dir": lq_d, "zones": zones, "tuples": tuples, "catalysts": cats, "base": base}
    cards = []
    for p in allpos:
        try:
            cards.append(build_card(p, ctx))
        except Exception as e:  # noqa: BLE001
            cards.append({"symbol": p["symbol"], "side": p.get("side"), "kind": p.get("kind"), "status": f"error {type(e).__name__}: {str(e)[:160]}"})
            data.err(f"card {p['symbol']}", e)
    lap("cards")
    doc = {"version": VERSION, "as_of": as_of.isoformat(), "started": now.isoformat(), "runtime_s": round(time.monotonic() - t0, 1), "timings_s": timings,
           "lq3_map": {"dir": str(lq_d.relative_to(root)) if lq_d and lq_d.is_relative_to(root) else (str(lq_d) if lq_d else None),
                       "as_of": datetime.fromtimestamp(int(lq_ix["as_of"]) / 1000, UTC).isoformat() if lq_ix else None},
           "base_rates": {"built": (base or {}).get("built"), "file": str(OUT_REL / BASE_FILE)} if base else {"status": "not built (run --calibrate)"},
           "http_calls": data.http.calls, "errors": data.errors, "cards": cards,
           "note": "advisory, descriptive cards (rule challenge3d.v1; H-CH3D-1 forward, H-CH3D-2 history); never an order"}
    lines = digest(doc)
    if write:
        od = out_dir or (root / OUT_REL)
        od.mkdir(parents=True, exist_ok=True)
        stem = as_of.strftime("%Y%m%dT%H%MZ")
        (od / f"{stem}.json").write_text(json.dumps(doc, default=str, indent=1), encoding="utf-8")
        (od / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (od / "LATEST.json").write_text(json.dumps({"file": f"{stem}.json", "as_of": doc["as_of"]}, indent=1), encoding="utf-8")
        doc["files"] = [str(od / f"{stem}.json"), str(od / f"{stem}.md")]
    log(f"challenge3d: {len(cards)} cards as_of {as_of:%Y-%m-%d %H:%M:%S}Z in {doc['runtime_s']}s ({data.http.calls} calls, {len(data.errors)} errors)")
    return {"doc": doc, "digest": lines}


# ====================================================================== digest

def _f(x, fmt="+.2f", na="-"):
    return na if x is None else format(x, fmt)


def _lq3_age_d(map_as_of: str | None, as_of: datetime | None) -> float | None:
    """Age in days of an LQ3 map at the card set's as_of (display only)."""
    if not map_as_of or as_of is None:
        return None
    try:
        return (as_of - datetime.fromisoformat(map_as_of)).total_seconds() / 86400
    except (TypeError, ValueError):
        return None


def card_lines(c: dict, as_of: datetime | None = None) -> list[str]:
    if c.get("status"):
        return [f"### {c['symbol']} {c.get('side')}: {c['status']}"]
    m, fl, po = c["momentum"], c["flow"], c["positioning"]
    w = fl.get("windows") or {}
    head = (f"### {c['symbol'][:-4]} {c['side']} ({c['kind']}; {c.get('source') or ''}) -> **{c['verdict'].upper()}** "
            f"(S {c['score']}, core {c['core_score']} {c['core_verdict']}); action: {c['action']}")
    L = [head]
    v0 = m.get("v0") or {}
    life = m.get("trend_life_days") or {}
    L.append(f"- momentum: s {_f(m.get('s'))} a {_f(m.get('a'))} slope6 {_f(m.get('slope_6'))} [{', '.join(_f(x) for x in m.get('s_last7') or [])}] "
             f"({m.get('source', '-')}); cell {v0.get('cell') or '-'} {v0.get('label') or ''}; sigma4h {_f(100 * m['sigma_4h'] if m.get('sigma_4h') else None, '.2f')}%"
             + (f" (p{100 * m['sigma_4h_pct_180d']:.0f} 180d)" if m.get("sigma_4h_pct_180d") is not None else "")
             + (f"; age {m['age_h']:.0f}h vs trend life median {life.get('p50')}d p75 {life.get('p75')}d" if m.get("age_h") is not None and life else "")
             + (f"; stop {m.get('stop_dist_sig4h')} sigma4h ({m.get('stop_dist_logpct')}%)" if m.get("stop_dist_sig4h") is not None else "")
             + (f"; P&L {c['pnl_logpct']:+.2f}%" if c.get("pnl_logpct") is not None else ""))
    br = m.get("base_rate") or {}
    if br.get("clean_holdout") or br.get("llm_in_sample"):
        def bfmt(x):
            return "-" if not x else f"P(cont) {x['p_cont']:.0%} z {x['mean_z']:+.2f} P(rule exit) {x['p_exit']:.0%} P(stop) {x['p_stop']:.0%} n {x['n']}"
        L.append(f"- base rate 72h [{br['bucket']}] (descriptive): IS {bfmt(br.get('llm_in_sample'))} | HO {bfmt(br.get('clean_holdout'))}")
    elif br:
        L.append(f"- base rate: {br.get('bucket')}")
    cv = fl.get("cvd") or {}
    lg = fl.get("large") or {}
    L.append(f"- flow: imb 4h/24h/72h {_f((w.get('4h') or {}).get('imbalance'), '+.3f')}/{_f((w.get('24h') or {}).get('imbalance'), '+.3f')}/"
             f"{_f((w.get('72h') or {}).get('imbalance'), '+.3f')} (cov24 {_f((w.get('24h') or {}).get('coverage'), '.2f')}); CVD 24h ${_f(cv.get('cvd_24h_usd'), ',.0f')}"
             f", px new extreme {cv.get('price_new_extreme_24h')}, CVD new {cv.get('cvd_new_extreme_24h')} -> divergence {cv.get('divergence')}; "
             f"large-print share {_f(lg.get('share_24h'), '.2f')} imb {_f(lg.get('imbalance_24h'), '+.2f')}" + ("" if fl.get("scored", True) else " (NOT scored: coverage < 0.5)"))
    oi, fu, lq = po["oi"], po["funding"], po["liquidations"]
    L.append(f"- positioning: OI 4h/24h/72h {_f(100 * oi['dln_oi_4h'] if oi.get('dln_oi_4h') is not None else None, '+.1f')}/"
             f"{_f(100 * oi['dln_oi_24h'] if oi.get('dln_oi_24h') is not None else None, '+.1f')}/{_f(100 * oi['dln_oi_72h'] if oi.get('dln_oi_72h') is not None else None, '+.1f')}% "
             f"-> {oi.get('read_24h', oi.get('status', '-'))}; funding {_f(fu.get('ann_pct'), '+.1f')}% ann (p{_f(100 * fu['pct'] if fu.get('pct') is not None else None, '.0f')}, "
             f"72h ago {_f(fu.get('ann_pct_72h_ago'), '+.1f')}%); liq 24h long ${(lq.get('24h') or {}).get('long_usd', 0):,} / short ${(lq.get('24h') or {}).get('short_usd', 0):,}")
    lm = po.get("lq3_map") or {}
    lq_age = _lq3_age_d(lm.get("map_as_of"), as_of)
    if lm.get("short_liq_above") is not None and lq_age is not None and lq_age > LQ3_SHOW_MAX_AGE_D:
        L.append(f"- LQ3 map hidden: {lq_age:.1f} d old (> {LQ3_SHOW_MAX_AGE_D:.0f} d; refresh with scripts/lq2_build.py)")
    elif lm.get("short_liq_above") is not None:
        def lrow(x):
            return "-" if not x else f"{x['price']:.6g} ({x['dist_logpct']:+.1f}%, {_f(x.get('dist_sig24'), '+.1f')}s24) {x['k_usd']}k"
        age_txt = f", {lq_age:.1f} d old" if lq_age is not None else ""
        if lq_age is not None and lq_age > LQ3_AGE_WARN_D:
            age_txt += f" WARNING > {LQ3_AGE_WARN_D:.0f} d (LIQMAP: ~87 % of location value kept to {LQ3_SHOW_MAX_AGE_D:.0f} d; refresh with scripts/lq2_build.py)"
        L.append(f"- LQ3 map ({lm['map_as_of'][5:16]}{age_txt}, model): shorts above nearest {lrow(lm['short_liq_above'].get('nearest'))}, largest "
                 f"{lrow(lm['short_liq_above'].get('largest_10pct'))}; longs below nearest {lrow(lm['long_liq_below'].get('nearest'))}, largest "
                 f"{lrow(lm['long_liq_below'].get('largest_10pct'))}; +-5% {lm['sum5_k_usd']['short_above']}k S / {lm['sum5_k_usd']['long_below']}k L (places, not targets)")
    om = po.get("oi_model_7d") or {}
    if om.get("status") == "ok":   # printed text only (LIQMAP H-AUD-LQMAP-CAL): oi_model_7d's numbers as stored, unrounded, plus the label
        from ai_trader.desk.geometry import LIQ_EST_LABEL

        def orow(rows):
            return "-" if not rows else f"{rows[0]['price']} ({rows[0]['dist_pct']}%) ${rows[0]['est_usd']}"
        L.append(f"- OI model 7d, {LIQ_EST_LABEL}: largest longs below {orow(om.get('long_liq_below'))}; shorts above "
                 f"{orow(om.get('short_liq_above'))}; total ${om['total_est_usd']['long_below']} L / ${om['total_est_usd']['short_above']} S (places, not targets)")
    piv = c["levels"]["pivots"][:5]
    L.append("- levels: " + "; ".join(f"{p['kind']} {p['price']:.6g} ({_f(p['dist_sig24'], '+.1f')}s24)" for p in piv))
    zc = c["levels"].get("srz") or {}
    if zc and not zc.get("status"):
        zz = []
        for key in ("above", "below"):
            for z in (zc.get("zones") or {}).get(key, [])[:1]:
                zz.append(f"{key} {z['lo']:.6g}-{z['hi']:.6g} {z['d_sigma']}s1h conf {z['confluence']} touch24 {z['p_touch']['24h']:.0%} hold {z['p_hold_if_touched']:.0%}")
        L.append("- SRZ: " + " | ".join(zz))
    elif zc.get("status"):
        L.append(f"- SRZ: {zc['status']}")
    dl = []
    for d in c["drivers"]:
        if d.get("status"):
            continue
        dl.append(f"{d['symbol'][:-4]}{'*' if d.get('primary') else ''} {d['price']:.6g} 24h {_f(d.get('ret_24h_logpct'), '+.1f')}% 72h {_f(d.get('ret_72h_logpct'), '+.1f')}% "
                  f"beta {_f(d.get('beta_30d_1h'), '+.2f')}" + (f" sA {_f(d.get('spec_a_s'))}" if d.get("spec_a_s") is not None else "")
                  + (" AT-72h-EXTREME" if d.get("at_extreme_in_our_favour") else ""))
    L.append("- drivers (* primary): " + "; ".join(dl))
    nw = c["news"]
    L.append(f"- news (SENT): net 0-24h {_f((nw.get('0-24h') or {}).get('net'))} (n {(nw.get('0-24h') or {}).get('n', 0)}), 24-48h {_f((nw.get('24-48h') or {}).get('net'))}, "
             f"48-72h {_f((nw.get('48-72h') or {}).get('net'))}; top: " + " | ".join(f"{t['ts']} {t['pol']:+.1f} {t['title'][:70]}" for t in (nw.get("top") or [])[:2]))
    cat = c.get("catalysts") or []
    L.append("- next 72h: " + ("; ".join(f"{e['ts'][5:16]} {e['name'][:70]}" for e in cat[:6]) or "no scheduled catalyst known in the repo"))
    L.append("- against: " + ("; ".join(c["key_obs"]) or "none") + " || with: " + ("; ".join(c["supportive"]) or "none"))
    L += [f"  - {x}" for x in c["conditions"][:5]]
    cc = c.get("core_calibration")
    if cc and (cc.get("clean_holdout") or cc.get("llm_in_sample")):
        def cf(x):
            return "-" if not x else f"mean R72 {x['mean_R']:+.2f} P(R<0) {x['p_neg']:.0%} P(stop) {x['p_stop']:.0%} n {x['n']}"
        L.append(f"- core-verdict history ({c['core_verdict']}): IS {cf(cc.get('llm_in_sample'))} | HO {cf(cc.get('clean_holdout'))}")
    return L


def digest(doc: dict) -> list[str]:
    try:
        as_of = datetime.fromisoformat(doc["as_of"])
    except (KeyError, TypeError, ValueError):
        as_of = None
    lq_age = _lq3_age_d(doc["lq3_map"].get("as_of"), as_of)
    lq_txt = "" if lq_age is None else (f" ({lq_age:.1f} d old" + (f"; hidden on the cards, > {LQ3_SHOW_MAX_AGE_D:.0f} d)" if lq_age > LQ3_SHOW_MAX_AGE_D else
                                                                  (f"; WARNING > {LQ3_AGE_WARN_D:.0f} d, shown to {LQ3_SHOW_MAX_AGE_D:.0f} d)" if lq_age > LQ3_AGE_WARN_D else ")")))
    L = [f"# 72h challenge {doc['as_of'][:16]}Z ({doc['version']}; advisory, never an order)",
         (f"LQ3 map as of {doc['lq3_map'].get('as_of') or '-'}{lq_txt}; base rates {doc['base_rates'].get('built') or doc['base_rates'].get('status')}; "
          f"runtime {doc['runtime_s']}s; errors {len(doc['errors'])}"),
         "| sym | side | kind | verdict | S (core) | action | a / slope6 | key against |", "|" + "---|" * 8]
    for c in doc["cards"]:
        if c.get("status"):
            L.append(f"| {c['symbol']} | {c.get('side')} | {c.get('kind')} | {c['status'][:40]} | | | | |")
            continue
        m = c["momentum"]
        L.append(f"| {c['symbol'][:-4]} | {c['side']} | {c['kind']} | {c['verdict']} | {c['score']} ({c['core_score']}) | {c['action']} | "
                 f"{_f(m.get('a'))} / {_f(m.get('slope_6'))} | {'; '.join(k.split(':')[0] for k in c['key_obs']) or '-'} |")
    for c in doc["cards"]:
        L.append("")
        L += card_lines(c, as_of)
    return L


def compact_section(root: Path, as_of: datetime, max_age_h: float = 5.0) -> list[str]:
    """For the desk snapshot: the latest card set known at as_of (file as_of <= as_of, at most max_age_h old)."""
    d = root / OUT_REL
    best = None
    for p in d.glob("*T*Z.json"):
        try:
            ts = datetime.strptime(p.stem, "%Y%m%dT%H%MZ").replace(tzinfo=UTC)
        except ValueError:
            continue
        if ts <= as_of and (best is None or ts > best[0]):
            best = (ts, p)
    if best is None:
        return ["# 72h challenge: no card set yet (python -m ai_trader.desk.challenge)"]
    try:
        doc = json.loads(best[1].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["# 72h challenge: unreadable card file"]
    t = datetime.fromisoformat(doc["as_of"])
    if t > as_of:
        return ["# 72h challenge: latest card set newer than as_of; not used"]
    age = (as_of - t).total_seconds() / 3600
    L = [f"# 72h challenge {doc['as_of'][:16]}Z ({age:.1f} h old{'; STALE' if age > max_age_h else ''}; {doc['version']}; advisory)"]
    for c in doc["cards"]:
        if c.get("status"):
            L.append(f"- {c['symbol']}: {c['status'][:80]}")
            continue
        L.append(f"- {c['symbol'][:-4]} {c['side']} ({c['kind']}): **{c['verdict']}** S {c['score']} -> {c['action']}; "
                 + ("; ".join(x.split(': ', 1)[-1][:70] for x in c["key_obs"][:2]) or "nothing against"))
    return L


# ====================================================================== calibration (history; H-CH3D-2 + base rates)

def load_base(root: Path) -> dict | None:
    p = root / OUT_REL / BASE_FILE
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _fund_pct_series(close_ms: np.ndarray, f_ms: np.ndarray, f_rate: np.ndarray, known_ms: np.ndarray) -> np.ndarray:
    """Percentile of the last funding rate known at each close within the trailing 90 days of known rates."""
    out = np.full(len(close_ms), np.nan)
    order = np.argsort(known_ms)
    k_ms, r = known_ms[order], f_rate[order]
    win = 90 * 86_400_000
    for i, t in enumerate(close_ms):
        j = int(np.searchsorted(k_ms, t, side="right"))
        if j < 10:
            continue
        lo = int(np.searchsorted(k_ms, t - win, side="left"))
        w = r[lo:j]
        out[i] = float((w <= r[j - 1]).mean())
    return out


def history_states(sym: str, close_ms, close, s, sigma4, hi, lo, op, fund_pct, oi_ln) -> tuple[list[dict], list[dict], list[float]]:
    """Base-rate rows (every |s| >= 0.30 state) and position states of the WS16 walk (4h bars), with 72 h outcomes."""
    from ai_trader.agent.trend_sleeves import STOP_K, walk

    n = len(close_ms)
    base_rows, pos_rows = [], []
    lc = np.log(close)
    for t in range(6, n - BARS_72H):
        st = s[t]
        if not np.isfinite(st) or abs(st) < 0.30 or not np.isfinite(sigma4[t]) or sigma4[t] <= 0:
            continue
        sd = 1 if st > 0 else -1
        a, sl = sd * st, sd * st - sd * s[t - 6]
        r72 = sd * (lc[t + BARS_72H] - lc[t])
        stop = close[t] * math.exp(-sd * STOP_K * sigma4[t])
        seg_h = hi[t + 1:t + 1 + BARS_72H] if sd < 0 else lo[t + 1:t + 1 + BARS_72H]
        hit = bool(np.any(seg_h >= stop)) if sd < 0 else bool(np.any(seg_h <= stop))
        base_rows.append({"t": int(close_ms[t]), "k": base_bucket(a, sl), "cont": r72 > 0, "z": r72 / (sigma4[t] * math.sqrt(BARS_72H)),
                          "exit": bool(np.any(sd * s[t + 1:t + 1 + BARS_72H] <= 0)), "stop": hit})
    path = {"ts": close_ms - 4 * 3_600_000, "o": op, "h": hi, "l": lo, "c": close}
    w = walk(close_ms, close, s, sigma4, path)
    durs = []
    for tr in w["trades"]:
        durs.append((tr["exit_ms"] - tr["entry_ms"]) / 86_400_000)
        sd, e, stp = tr["side"], tr["entry"], tr["stop"]
        risk = abs(math.log(stp / e))
        idx = np.nonzero((close_ms >= tr["entry_ms"]) & (close_ms < tr["exit_ms"]))[0]
        for t in idx:
            if t < 6 or t + BARS_72H >= n:
                continue
            a, sl = sd * s[t], sd * s[t] - sd * s[t - 6]
            px = None
            for i in range(t + 1, t + 1 + BARS_72H):
                if (sd > 0 and lo[i] <= stp) or (sd < 0 and hi[i] >= stp):
                    gap = (sd > 0 and op[i] < stp) or (sd < 0 and op[i] > stp)
                    px, hit = (op[i] if gap else stp), True
                    break
            else:
                hit = False
            px = px if px is not None else close[t + BARS_72H]
            R = sd * (math.log(px) - lc[t]) / risk if risk > 0 else float("nan")
            fav = sd * (lc[t] - lc[t - 6]) / (sigma4[t] * math.sqrt(6)) if sigma4[t] > 0 else float("nan")
            dln = oi_ln[t] - oi_ln[t - 6] if np.isfinite(oi_ln[t]) and np.isfinite(oi_ln[t - 6]) else float("nan")
            f = {"side": sd, "a": a, "slope": sl, "stop_sig": abs(math.log(stp / close[t])) / sigma4[t], "fund_pct": fund_pct[t] if np.isfinite(fund_pct[t]) else None,
                 "fav_sig_24h": fav, "dln_oi_24h": dln if np.isfinite(dln) else None}
            pts = score_points(f)
            S, v = verdict_of(pts, CORE_KEYS)
            pos_rows.append({"t": int(close_ms[t]), "sym": sym, "trade": f"{sym}|{tr['entry_ms']}", "R": R, "stop": hit, "S": S, "v": v,
                             **{k: pts.get(k, {}).get("pts", 0) for k in CORE_KEYS}})
    return base_rows, pos_rows, durs


def _boot_diff(rows: list[dict], a: str, b: str, n_boot: int = 2000, seed: int = 20261211) -> dict[str, Any]:
    """Mean R(a) - mean R(b) with a day-block bootstrap (resample UTC days with replacement), one-sided p = P(diff >= 0)."""
    if not rows:
        return {"n": 0}
    day = np.array([r["t"] // 86_400_000 for r in rows])
    R = np.array([r["R"] for r in rows])
    va = np.array([r["v"] == a for r in rows])
    vb = np.array([r["v"] == b for r in rows])
    if va.sum() < 5 or vb.sum() < 5:
        return {"n_a": int(va.sum()), "n_b": int(vb.sum()), "status": "too few"}
    days, inv = np.unique(day, return_inverse=True)
    nd = len(days)
    sa = np.bincount(inv, weights=R * va, minlength=nd)
    ca = np.bincount(inv, weights=va.astype(float), minlength=nd)
    sb = np.bincount(inv, weights=R * vb, minlength=nd)
    cb = np.bincount(inv, weights=vb.astype(float), minlength=nd)
    diff = float(R[va].mean() - R[vb].mean())
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for i in range(n_boot):
        k = rng.integers(0, nd, nd)
        d[i] = (sa[k].sum() / max(ca[k].sum(), 1)) - (sb[k].sum() / max(cb[k].sum(), 1))
    return {"diff": diff, "p_one_sided": float((d >= 0).mean()), "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))],
            "n_a": int(va.sum()), "n_b": int(vb.sum()), "days": nd, "days_a": int((ca > 0).sum())}


def calibrate(root: Path | None = None, *, as_of: datetime | None = None, symbols: list[str] | None = None, write: bool = True, record: bool = False,
              log=print) -> dict[str, Any]:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.core.config import load

    root = root or load().root
    as_of = as_of or datetime.now(UTC)
    syms = list(symbols or TS.UNIVERSE_L)
    t0 = time.monotonic()
    TS.prefetch(syms, as_of)
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET threads = 2")
    b4 = lk.read_asof("bars", as_of, symbols=syms, filters={"venue": "bybit", "price_type": "last", "freq": "4h"},
                      columns=["symbol", "close_ts", "open", "high", "low"])
    fu = lk.read_asof("funding", as_of, symbols=syms, filters={"venue": "bybit"}, columns=["symbol", "event_ts", "rate", "known_ts"])
    oi = lk.read_asof("open_interest", as_of, symbols=syms, filters={"venue": "bybit", "interval": "4h"}, columns=["symbol", "event_ts", "open_interest", "known_ts"])
    split = _ms(KNOWLEDGE_CUTOFF)
    base_all, pos_all, durs = [], [], []
    for s in syms:
        sg = TS.symbol_signals(s, as_of)
        if not sg.warm:
            continue
        bb = b4.filter(pl.col("symbol") == s).with_columns(pl.col("close_ts").dt.epoch("ms").alias("ms"))
        m = dict(zip(bb["ms"].to_list(), zip(bb["open"].to_list(), bb["high"].to_list(), bb["low"].to_list(), strict=True), strict=True))
        cm = sg.close_ms
        ohl = np.array([m.get(int(t), (np.nan, np.nan, np.nan)) for t in cm], dtype=float)
        op, hi, lo = ohl[:, 0], ohl[:, 1], ohl[:, 2]
        ok = np.isfinite(hi)
        hi, lo, op = np.where(ok, hi, sg.close), np.where(ok, lo, sg.close), np.where(ok, op, sg.close)
        ff = fu.filter(pl.col("symbol") == s).sort("known_ts")
        fp = _fund_pct_series(cm, ff["event_ts"].dt.epoch("ms").to_numpy(), ff["rate"].to_numpy().astype(float), ff["known_ts"].dt.epoch("ms").to_numpy()) \
            if ff.height else np.full(len(cm), np.nan)
        oo = oi.filter(pl.col("symbol") == s).sort("known_ts")
        oi_ln = np.full(len(cm), np.nan)
        if oo.height:
            kms, val = oo["known_ts"].dt.epoch("ms").to_numpy(), oo["open_interest"].to_numpy().astype(float)
            j = np.searchsorted(kms, cm, side="right") - 1
            okj = (j >= 0)
            v = np.where(okj, val[np.clip(j, 0, None)], np.nan)
            stale = np.where(okj, cm - kms[np.clip(j, 0, None)] > 8 * 3_600_000, True)
            oi_ln = np.where(~stale & (v > 0), np.log(np.where(v > 0, v, 1.0)), np.nan)
        br, pr, du = history_states(s, cm, sg.close, sg.s["zoo_ew"], sg.sigma4, hi, lo, op, fp, oi_ln)
        base_all += br
        pos_all += pr
        durs += du
    seg = {"llm_in_sample": lambda r: r["t"] < split, "clean_holdout": lambda r: r["t"] >= split}
    base: dict[str, dict] = {}
    for name, fn in seg.items():
        rows = [r for r in base_all if fn(r)]
        g: dict[str, list] = {}
        for r in rows:
            g.setdefault(r["k"], []).append(r)
        base[name] = {k: {"n": len(v), "days": len({x["t"] // 86_400_000 for x in v}), "p_cont": float(np.mean([x["cont"] for x in v])),
                          "mean_z": float(np.mean([x["z"] for x in v])), "p_exit": float(np.mean([x["exit"] for x in v])),
                          "p_stop": float(np.mean([x["stop"] for x in v]))} for k, v in sorted(g.items()) if len(v) >= 20}
    core: dict[str, dict] = {}
    tests: dict[str, Any] = {}
    for name, fn in seg.items():
        rows = [r for r in pos_all if fn(r) and np.isfinite(r["R"])]
        core[name] = {}
        for v in ("continuation intact", "at risk", "reversal warning"):
            x = [r for r in rows if r["v"] == v]
            if x:
                core[name][v] = {"n": len(x), "trades": len({r["trade"] for r in x}), "days": len({r["t"] // 86_400_000 for r in x}),
                                 "mean_R": float(np.mean([r["R"] for r in x])), "median_R": float(np.median([r["R"] for r in x])),
                                 "p_neg": float(np.mean([r["R"] < 0 for r in x])), "p_stop": float(np.mean([r["stop"] for r in x]))}
        tests[name] = _boot_diff(rows, "reversal warning", "continuation intact")
        pts_rate = {k: float(np.mean([r[k] > 0 for r in rows])) if rows else None for k in CORE_KEYS}
        core[name]["_point_rates"] = pts_rate
    life = {f"p{q}": round(float(np.percentile(durs, q)), 1) for q in (25, 50, 75, 90)} if durs else {}
    doc = {"version": VERSION, "built": datetime.now(UTC).isoformat(), "as_of": as_of.isoformat(), "universe": syms, "split": KNOWLEDGE_CUTOFF.isoformat(),
           "base": base, "core": core, "tests_H-CH3D-2": tests, "life": life, "n_trades": len(durs), "n_states": len(pos_all), "n_base": len(base_all),
           "runtime_s": round(time.monotonic() - t0, 1),
           "def": {"base": "every 4h close with |s| >= 0.30 in universe L: side = sign(s); P(cont) = P(side x 72h log return > 0); z = that / (sigma_4h sqrt 18); "
                           "P(rule exit) = P(s x side <= 0 at any of the next 18 closes); P(stop) = P(4h high / low reaches 4 sigma_4h from this close)",
                   "core": "states of open positions of the WS16 walk on 4h bars (every close from entry to before exit); R72 per H-CH3D-1; CORE score of rule challenge3d.v1"}}
    if write:
        od = root / OUT_REL
        od.mkdir(parents=True, exist_ok=True)
        (od / BASE_FILE).write_text(json.dumps(doc, indent=1, default=float), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec

        ho, is_ = tests.get("clean_holdout", {}), tests.get("llm_in_sample", {})
        for segname, t in (("llm_in_sample", is_), ("clean_holdout", ho)):
            if "diff" not in t:
                verdict = "inconclusive"
            elif segname == "clean_holdout":
                verdict = ("supports" if (t["diff"] < 0 and t["p_one_sided"] < 0.05 and is_.get("diff", 1) < 0)
                           else "contradicts" if t["diff"] >= 0 else "inconclusive")
            else:
                verdict = "supports" if t["diff"] < 0 and t["p_one_sided"] < 0.05 else "contradicts" if t["diff"] >= 0 else "inconclusive"
            rec("H-CH3D-2", segname, verdict, {**t, "core": core[segname]}, note="challenge3d.v1 CORE on the WS16 4h walk, universe L",
                data=f"lake bars/funding/open_interest as of {as_of.isoformat()}")
    log(f"calibrate: {len(durs)} trades, {len(pos_all)} position states, {len(base_all)} base states in {doc['runtime_s']}s")
    return doc


# ====================================================================== forward stream rows (H-CH3D-1)

def stream_positions(as_of: datetime) -> list[dict]:
    """Open positions of the unconstrained spec A stream (universe L, the WS16 trade layer walked from WALK_START as in
    trend_sleeves.stream), including positions carried from before FORWARD_START (H-CH3D-1 scores every open state)."""
    from ai_trader.agent import trend_sleeves as TS

    TS.prefetch(TS.UNIVERSE_L, as_of)
    walk_ms = _ms(TS.WALK_START)
    out = []
    for sym in TS.UNIVERSE_L:
        try:
            sg = TS.symbol_signals(sym, as_of)
            if not sg.warm:
                continue
            k0 = int(np.searchsorted(sg.close_ms, walk_ms, side="left"))
            w = TS.walk(sg.close_ms[k0:], sg.close[k0:], sg.s["zoo_ew"][k0:], sg.sigma4[k0:], TS.path_1h(sym, as_of))
        except Exception:  # noqa: BLE001, S112
            continue
        op = w["open"]
        if op:
            out.append({"symbol": sym, "side": "long" if op["side"] > 0 else "short", "kind": "open", "entry": float(op["entry"]), "stop": float(op["stop"]),
                        "entry_ms": int(op["entry_ms"]), "source": "unconstrained spec A stream (universe L walk)"})
    return out


def record_rows(root: Path, doc: dict) -> int:
    p = root / OUT_REL / "forward.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("a", encoding="utf-8") as f:
        for c in doc["cards"]:
            if c.get("status") or c.get("kind") != "open":
                continue
            row = {"as_of": doc["as_of"], "bar_close": c["momentum"].get("bar_close"), "symbol": c["symbol"], "side": c["side"], "entry": c["entry"],
                   "stop": c["stop"], "entry_ts": c["entry_ts"], "price": c["price"], "verdict": c["verdict"], "S": c["score"], "core_verdict": c["core_verdict"],
                   "points": {k: v["pts"] for k, v in c["points"].items()}, "source": c.get("source"), "version": VERSION, "replayed": False}
            f.write(json.dumps(row) + "\n")
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ai_trader.desk.challenge", description=__doc__.split("\n")[0])
    ap.add_argument("--symbols", nargs="*", help="SYMBOL[:side[:kind[:stop]]], e.g. QQQUSDT:long or CLUSDT:short:open:85")
    ap.add_argument("--candidates", type=int, default=2, help="top spec A candidates (|s| >= 0.30, not held) to add (0 = none)")
    ap.add_argument("--no-live", action="store_true", help="do not add the open positions from data/live/state.json and the live MM")
    ap.add_argument("--universe", choices=["L"], help="cards for the open positions of the unconstrained spec A stream (H-CH3D-1)")
    ap.add_argument("--record", action="store_true", help="with --universe L: append the rows to data/desk/challenge/forward.jsonl; "
                                                          "with --calibrate: record H-CH3D-2 results")
    ap.add_argument("--calibrate", action="store_true", help="rebuild base_rates.json (history, universe L)")
    ap.add_argument("--skip", default=",".join(CANDIDATE_SKIP), help="symbols never offered as candidates (comma list)")
    ap.add_argument("--srz-all", action="store_true", help="SRZ zone cards for candidates / prospective entries too (about 7 s each)")
    ap.add_argument("--lq-map-dir", help="LQ3 map folder (index.json + data/); default: newest data/research/lq2/site*")
    ap.add_argument("--out", help="output folder (default data/desk/challenge)")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args(argv)
    if a.calibrate:
        calibrate(write=not a.no_write, record=a.record)
        return 0
    pos = parse_symbols(a.symbols)
    live = not a.no_live
    cand = a.candidates
    if a.universe == "L":
        pos, live, cand = stream_positions(datetime.now(UTC)), False, 0
    r = run(positions=pos, candidates=cand, live=live, write=not a.no_write, out_dir=Path(a.out) if a.out else None,
            lq_dir=Path(a.lq_map_dir) if a.lq_map_dir else None, srz_all=a.srz_all, skip=tuple(x.strip().upper() for x in a.skip.split(",") if x.strip()))
    if a.universe == "L" and a.record and not a.no_write:
        from ai_trader.core.config import load

        n = record_rows(load().root, r["doc"])
        print(f"recorded {n} stream rows")
    sys.stdout.write("\n".join(r["digest"][:4 + len(r["doc"]["cards"])]) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
