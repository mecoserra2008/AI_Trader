"""SRZ forward-evidence rows for the dynamic bias ledger (research/biases.py, built in parallel; schema in the SRZ report).

    rows = emit(symbol, as_of)            # predictions only (from zone_card); pure, read-only
    row  = resolve(row, as_of)            # fills `outcome` once the windows have closed (lake 1h bars; 1m only if the lake has
                                          # them, else the hold / break part stays unresolved); pure, read-only

One row per (origin hour, symbol, side, rank) with the frozen model's predictions and, for each SRZ hypothesis, the quantity the
hypothesis is about, so a ledger can accumulate per-bias forward statistics with the registered sign:
  H-SRZ-1  ll_ref - ll_zone of the 4h / 24h touch (> 0 supports)      H-SRZ-2  y24 - p_touch_vol_ref (> 0, confluence >= 2 rows)
  H-SRZ-3  hold - p_null (< 0 supports; compare with placebo rows)    H-SRZ-4..8 the hold-model covariate of the row (conf, first,
           vol_high, speed, weekend) with hold - p_hold_model as the residual (sign of the covariate x residual relation)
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


def resolve(row: dict, as_of: datetime, *, lake=None) -> dict:
    """Outcome from bars with close <= as_of: touch within 4h / 24h of the near edge (1h bars, exact) and, when the touch
    happened and 1m bars exist in the lake, hold / break at B_SIG sigma within 24 h of the touch minute."""
    import numpy as np
    import polars as pl

    from ai_trader.research.srz.build import lake_1h

    o = datetime.fromisoformat(row["origin_ts"])
    if as_of < o + timedelta(hours=4):
        return row
    side = 1 if row["side"] == "above" else -1
    near = row["zone"]["lo"] if side > 0 else row["zone"]["hi"]
    far = row["zone"]["hi"] if side > 0 else row["zone"]["lo"]
    end = min(as_of, o + timedelta(hours=24)).replace(minute=0, second=0, microsecond=0)
    b = lake_1h(row["symbol"], end, o, lake)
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
    if first is not None and as_of >= o + timedelta(hours=first + 24):
        t_from = o + timedelta(hours=first - 1)
        try:
            m = (lake or _lake()).read_asof("bars", as_of, symbols=[row["symbol"]], start=t_from, end=t_from + timedelta(hours=25),
                                            filters={"venue": "bybit", "price_type": "last", "freq": "1m"},
                                            columns=["event_ts", "high", "low"]).sort("event_ts")
        except Exception:  # noqa: BLE001
            m = pl.DataFrame()
        if m.height:
            lh, ll_ = np.log(m["high"].to_numpy()), np.log(m["low"].to_numpy())
            fwd = lh if side > 0 else -ll_
            back = ll_ if side > 0 else -lh
            t_i = int(np.argmax(fwd >= side * math.log(near))) if (fwd >= side * math.log(near)).any() else None
            if t_i is not None:
                brk = fwd[t_i:] >= side * math.log(far) + B_SIG * s
                hld = back[t_i:] <= side * math.log(near) - B_SIG * s
                fb = int(np.argmax(brk)) if brk.any() else 10 ** 9
                fh = int(np.argmax(hld)) if hld.any() else 10 ** 9
                res = "censored" if (fh == 0 or (fb == fh and fb < 10 ** 9)) else ("hold" if fh < fb else ("break" if fb < fh else "unresolved"))
                out["hold_break"] = res
                if res in ("hold", "break"):
                    sc["hold_minus_null"] = float(res == "hold") - row["pred"]["p_null"]
                    sc["hold_minus_model"] = float(res == "hold") - row["pred"]["p_hold"]
    row = dict(row)
    row["outcome"] = {**out, "scores": sc, "resolved_ts": as_of.astimezone(UTC).isoformat()}
    return row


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
            v = (np.mean([sc[k] for k in ("dll_4h", "dll_24h") if k in sc]) if key == "dll_mean" and any(k in sc for k in ("dll_4h", "dll_24h"))
                 else sc.get(key))
            if v is None or not math.isfinite(v):
                continue
            by_day.setdefault(r["origin_ts"][:10], []).append(float(v))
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


__all__ = ["CRITERIA", "SCHEMA", "emit", "resolve", "summarize"]
