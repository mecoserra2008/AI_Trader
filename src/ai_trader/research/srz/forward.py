"""SRZ forward-evidence rows for the dynamic bias ledger (research/biases.py, built in parallel; schema in the SRZ report).

    rows = emit(symbol, as_of)            # predictions only (from zone_card); pure, read-only
    row  = resolve(row, as_of)            # fills `outcome` once the windows have closed (lake 1h bars; hold / break from the
                                          # lake's flow_1m rollups, else 1m bars, origins >= FORWARD_FROM only; pending until
                                          # the 1m window is covered); pure, read-only
The forward runner that stores rows and statuses is research.srz.runner (hourly bias loop).

One row per (origin hour, symbol, side, rank) with the frozen model's predictions and, for each SRZ hypothesis, the quantity the
hypothesis is about, so a ledger can accumulate per-bias forward statistics with the registered sign:
  H-SRZ-1  ll_ref - ll_zone of the 4h / 24h touch (> 0 supports)      H-SRZ-2  y24 - p_touch_vol_ref (> 0, confluence >= 2 rows)
  H-SRZ-3  hold - p_null (< 0 supports; compare with placebo rows)    H-SRZ-4..8 the hold-model covariate of the row (conf, first,
           vol_high, speed, weekend) with hold - p_hold_model as the residual (sign of the covariate x residual relation)
H-SRZ-4 forward: the daily contrast of hold - p_null between confluence >= 2 and single-kind zones (summarize).
Writing rows to the ledger is the ledger's job; nothing here writes files.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

SCHEMA = "srz.forward.v1"
B_SIG = 1.0


def emit(symbol: str, as_of: datetime, *, lake=None, model: dict | None = None) -> list[dict]:
    from ai_trader.research.srz.card import zone_card

    c = zone_card(symbol, as_of, lake=lake, model=model, evidence={})
    if c.get("status"):
        return []
    out = []
    for key, side in (("above", 1), ("below", -1)):
        for rank, z in enumerate(c["zones"][key]):
            out.append({
                "schema": SCHEMA, "row_id": f"{symbol}|{c['origin']}|{key}|{rank}", "symbol": symbol, "origin_ts": c["origin"],
                "emitted_ts": c["as_of"], "side": key, "rank": rank, "model_version": c["model"],
                "context": {"price": c["price"], "sigma_1h": c["sigma_1h_pct"] / 100, "v0_vol": c["v0_vol"], "cell": c["cell"]},
                "zone": {k: z[k] for k in ("lo", "hi", "kinds", "groups", "confluence", "d_sigma", "width_sigma", "age_h", "prior_tests")},
                "pred": {"p_touch_4h": z["p_touch"]["4h"], "p_touch_24h": z["p_touch"]["24h"],
                         "p_touch_vol_ref_4h": z["p_touch_vol_only"]["4h"], "p_touch_vol_ref_24h": z["p_touch_vol_only"]["24h"],
                         "p_hold": z["p_hold_if_touched"], "p_null": z["p_hold_null"]},
                "biases": _bias_tags(z),
                "resolve_after": {"touch_4h": _iso(c["origin"], 4), "touch_24h": _iso(c["origin"], 24), "hold": _iso(c["origin"], 48)},
                "outcome": None,
            })
    return out


def _bias_tags(z: dict) -> list[str]:
    tags = ["H-SRZ-1", "H-SRZ-3", "H-SRZ-4", "H-SRZ-5", "H-SRZ-6", "H-SRZ-7", "H-SRZ-8"]
    if z["confluence"] >= 2:
        tags.insert(1, "H-SRZ-2")
    return tags


def _iso(origin: str, h: int) -> str:
    return (datetime.fromisoformat(origin) + timedelta(hours=h)).isoformat()


def resolve(row: dict, as_of: datetime, *, lake=None, minutes=None) -> dict:
    """Outcome from bars known at as_of: touch within 4h / 24h of the near edge (lake 1h bars, exact) and, when the touch
    happened, hold / break at B_SIG sigma within 24 h of the touch minute from 1m bars: the lake's flow_1m rollups (Bybit
    linear, our own collector, compacted daily), else lake 1m bars. 1m data are read point in time and only for origins
    >= FORWARD_FROM (clean_holdout period: forward use only). While the 1m window is not covered yet (daily compaction lag)
    the hold / break stays pending (`hold_pending`) and a later call fills it. `minutes(sym, start, end, as_of)` may be
    injected (tests): -> (covered event_ts ms, priced event_ts ms, high, low, source) as minute_rows."""
    import numpy as np

    from ai_trader.research.srz.build import lake_1h

    o = datetime.fromisoformat(row["origin_ts"])
    if as_of < o + timedelta(hours=4):
        return row
    side = 1 if row["side"] == "above" else -1
    near = row["zone"]["lo"] if side > 0 else row["zone"]["hi"]
    far = row["zone"]["hi"] if side > 0 else row["zone"]["lo"]
    end = min(as_of, o + timedelta(hours=24)).replace(minute=0, second=0, microsecond=0)
    b = lake_1h(row["symbol"], end, o, lake, known_by=as_of)
    ext = b["high"].to_numpy() if side > 0 else -b["low"].to_numpy()
    hit = ext >= side * near
    first = int(np.argmax(hit)) + 1 if hit.any() else None
    out = {"touch_4h": bool(first is not None and first <= 4) if b.height >= 4 else None,
           "touch_24h": (first is not None) if b.height >= 24 else (True if first else None), "touch_hour": first}
    s = row["context"]["sigma_1h"]
    p4, p24 = row["pred"]["p_touch_4h"], row["pred"]["p_touch_24h"]
    r4, r24 = row["pred"]["p_touch_vol_ref_4h"], row["pred"]["p_touch_vol_ref_24h"]

    def ll(p, y):
        p = min(max(p, 1e-6), 1 - 1e-6)
        return -(math.log(p) if y else math.log(1 - p))

    sc = {}
    if out["touch_4h"] is not None:
        sc["dll_4h"] = ll(r4, out["touch_4h"]) - ll(p4, out["touch_4h"])
    if out["touch_24h"] is not None and b.height >= 24:
        sc["dll_24h"] = ll(r24, out["touch_24h"]) - ll(p24, out["touch_24h"])
        sc["y24_minus_ref"] = float(out["touch_24h"]) - r24
    if first is not None and row["origin_ts"] >= FORWARD_FROM:
        t_from = o + timedelta(hours=first - 1)
        t_end = t_from + timedelta(hours=25)
        hb = _hold_break(row["symbol"], side, near, far, s, t_from, min(t_end, as_of), t_end, as_of, lake, minutes)
        out.update(hb)
        if hb.get("hold_break") in ("hold", "break"):
            sc["hold_minus_null"] = float(hb["hold_break"] == "hold") - row["pred"]["p_null"]
            sc["hold_minus_model"] = float(hb["hold_break"] == "hold") - row["pred"]["p_hold"]
    row = dict(row)
    row["outcome"] = {**out, "scores": sc, "resolved_ts": as_of.astimezone(UTC).isoformat()}
    return row


MIN_COVER = 0.98   # share of the minutes up to the decision point that 1m rows must cover


def minute_rows(sym: str, start: datetime, end: datetime, as_of: datetime, lake=None):
    """1m bars with start <= event_ts < end known at as_of: flow_1m first, else lake 1m bars. Returns (covered event_ts ms,
    priced event_ts ms, high, low, source): a flow_1m minute without trades has null high / low; it is covered, not priced."""
    import numpy as np
    import polars as pl

    lk = lake or _lake()
    m, src = pl.DataFrame(), None
    for table, filt in (("flow_1m", {"venue": "bybit", "category": "linear"}), ("bars", {"venue": "bybit", "price_type": "last", "freq": "1m"})):
        try:
            m = lk.read_asof(table, as_of, symbols=[sym], start=start, end=end, filters=filt, columns=["event_ts", "high", "low"])
        except Exception:  # noqa: BLE001 - a missing table is the same as no rows
            m = pl.DataFrame()
        if m.height:
            src = "flow_1m" if table == "flow_1m" else "bars_1m"
            break
    if not m.height:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0), np.zeros(0), None
    m = m.sort("event_ts").unique("event_ts", keep="last", maintain_order=True)
    cov = m["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    m = m.filter(pl.col("high").is_not_null() & pl.col("low").is_not_null() & (pl.col("low") > 0))
    return cov, m["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), m["high"].to_numpy().astype(float), m["low"].to_numpy().astype(float), src


def _hold_break(sym, side, near, far, s, t_from, t_avail, t_end, as_of, lake, minutes) -> dict:
    """hold / break / censored / unresolved from the first 1m touch of the near edge, decided only once 1m rows cover >= 98 %
    of the minutes up to the deciding minute (the whole window for 'unresolved' / 'no_1m_touch'); else {'hold_pending': why}."""
    import numpy as np

    cov, ts, hi, lo, src = (minutes or (lambda *a: minute_rows(*a, lake=lake)))(sym, t_from, t_avail, as_of)
    if not len(ts):
        return {"hold_pending": "no 1m rows yet"}
    t0, t_e = int(t_from.timestamp() * 1000), int(t_end.timestamp() * 1000)

    def covered(t_dec: int) -> bool:
        return int(np.sum(cov <= t_dec)) >= MIN_COVER * ((t_dec - t0) // 60_000 + 1)

    full = t_avail >= t_end and covered(t_e - 60_000)
    fwd = np.log(hi) if side > 0 else -np.log(lo)
    back = np.log(lo) if side > 0 else -np.log(hi)
    tch = fwd >= side * math.log(near)
    if not tch.any():
        return {"hold_break": "no_1m_touch", "hold_src": src} if full else {"hold_pending": f"no 1m touch yet ({len(cov)} rows)"}
    t_i = int(np.argmax(tch))
    brk = fwd[t_i:] >= side * math.log(far) + B_SIG * s
    hld = back[t_i:] <= side * math.log(near) - B_SIG * s
    fb = int(np.argmax(brk)) if brk.any() else 10 ** 9
    fh = int(np.argmax(hld)) if hld.any() else 10 ** 9
    k = min(fb, fh)
    if k < 10 ** 9 and not covered(int(ts[t_i + k])):
        return {"hold_pending": f"1m coverage gap before {datetime.fromtimestamp(int(ts[t_i + k]) / 1000, UTC):%m-%d %H:%M}"}
    if k >= 10 ** 9 and not full:
        return {"hold_pending": f"window not fully covered ({len(cov)} rows)"}
    res = "censored" if (fh == 0 or (fb == fh and fb < 10 ** 9)) else ("hold" if fh < fb else ("break" if fb < fh else "unresolved"))
    return {"hold_break": res, "hold_src": src, "touch_minute": datetime.fromtimestamp(int(ts[t_i]) / 1000, UTC).isoformat()}


def _lake():
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '350MB'")
    return lk


# ------------------------------------------------------------------ ledger summary (forward_tests/status.json "tests" entries)

CRITERIA = {
    "H-SRZ-1": ("dll_mean", ">", "mean over 4h / 24h of LL(vol reference) - LL(card) > 0 (zone information beyond distance)"),
    "H-SRZ-2": ("y24_minus_ref", ">", "touch24 - p_vol_ref > 0 on confluence >= 2 zones (magnet)"),
    "H-SRZ-3": ("hold_minus_null", "<", "hold - p_null < 0 (zones break more than the geometric null; compare placebo)"),
    # BIAS stage 2 (2026-12-07, set before any forward hold / break was resolved): the forward form of H-SRZ-4 is a daily
    # contrast of the hold residual against the geometric null between confluence >= 2 zones and single-kind zones
    "H-SRZ-4": ("conf_contrast", ">", "mean(hold - p_null | confluence >= 2) - mean(hold - p_null | confluence 1) > 0 per day (confluence raises hold)"),
}
FORWARD_FROM = "2026-12-07T00:00:00+00:00"
NEED_DAYS = 60


def summarize(rows: list[dict], as_of: datetime) -> list[dict]:
    """Per-hypothesis interim statistics in the bias ledger's forward-test entry format (data/research/forward_tests/
    status.json `tests` items): daily means of the row scores, Newey-West t (lag 5), oriented by the registered sign."""
    import numpy as np

    from ai_trader.research.fpt.common import nw_mean

    out = []
    for hid, (key, sign, crit) in CRITERIA.items():
        by_day: dict[str, list[float]] = {}
        for r in rows:
            o = r.get("outcome") or {}
            sc = o.get("scores") or {}
            if hid not in r.get("biases", []) or r["origin_ts"] < FORWARD_FROM:
                continue
            if key == "conf_contrast":
                v = sc.get("hold_minus_null")
                if v is not None and math.isfinite(v):
                    by_day.setdefault(r["origin_ts"][:10], []).append((float(v), r["zone"]["confluence"] >= 2))
                continue
            v = (np.mean([sc[k] for k in ("dll_4h", "dll_24h") if k in sc]) if key == "dll_mean" and any(k in sc for k in ("dll_4h", "dll_24h"))
                 else sc.get(key))
            if v is None or not math.isfinite(v):
                continue
            by_day.setdefault(r["origin_ts"][:10], []).append(float(v))
        if key == "conf_contrast":
            by_day = {d: [float(np.mean([v for v, c in xs if c]) - np.mean([v for v, c in xs if not c]))]
                      for d, xs in by_day.items() if any(c for _, c in xs) and any(not c for _, c in xs)}
        days = sorted(by_day)
        st = nw_mean([float(np.mean(by_day[d])) for d in days]) if days else {"mean": float("nan"), "t": float("nan"), "se": float("nan")}
        t = st["t"]
        out.append({"hypothesis": hid, "registered": "2026-12-06", "forward_from": FORWARD_FROM, "need": NEED_DAYS,
                    "unit": "forward origin dates", "criterion": crit, "n": len(days), "n_obs": sum(len(v) for v in by_day.values()),
                    "est": st["mean"], "t": t, "se": st["se"],
                    "interim_sign": ("+" if t > 0 else "-") if t == t else None,
                    "z_claim": (t if sign == ">" else -t) if t == t else None,
                    "verdict": "pending", "status": "collecting" if len(days) < NEED_DAYS else "ready", "as_of": as_of.isoformat()})
    return out


__all__ = ["CRITERIA", "FORWARD_FROM", "SCHEMA", "emit", "minute_rows", "resolve", "summarize"]
