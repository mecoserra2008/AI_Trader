"""SRZ zone card: the nearest support / resistance zones of one token with calibrated touch and hold probabilities.

    from ai_trader.research.srz.card import zone_card
    zone_card("BTCUSDT", as_of)          # pure, point in time, read-only (lake 1h bars <= as_of, frozen model JSON)

Per side (above = resistance, below = support), the two nearest zones (SRZ zones from the desk's level chain, srz.zones) with:
  p_touch {4h, 24h}      frozen card touch model (fit.card_fit; in-sample; inputs: distance in desk sigma, side, v0 vol state,
                         6-hour UTC block, weekend, zone features); `p_touch_vol_only` = the Student-t vol model alone at the
                         same distance (what the distance implies with no zone information)
  p_hold_if_touched      the registered hold model (H-SRZ-3..8 specification, in-sample fit): P(price backs off 1 sigma from
                         the near edge before trading 1 sigma beyond the far edge | the zone is touched now); p_null = the same
                         under a driftless random walk (geometry only)
  evidence               grades from the recorded SRZ verdicts (A: supported in both segments; B: in-sample supported, holdout
                         right sign but not significant; C: in-sample only / descriptive; D: not supported or contradicted)
The card describes places and odds, not a trade (R-PX-4, R-GEO-2); sizes come from the risk engine.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from scipy import special, stats

from ai_trader.research.srz import zones as Z

HOUR_US = 3_600_000_000


def model_path() -> Path:
    from ai_trader.core.config import load

    return load().root / "data" / "models" / "srz" / "card_v1.json"


@lru_cache(maxsize=2)
def _load(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_model() -> dict:
    p = model_path()
    return _load(str(p), p.stat().st_mtime)


def touch_prob_rows(model: dict, h: int, d, side, ts, v0vol, rows: pl.DataFrame) -> np.ndarray:
    from ai_trader.research.srz import fit as F

    m = model["touch"][str(h)]
    tf = model["tfit"][str(h)]
    X, names = F.card_X(np.asarray(d, float), np.asarray(side), np.asarray(ts, np.int64), np.asarray(v0vol, float), rows)
    if names != model["names"]:
        raise ValueError("card design does not match the frozen model")
    Zs = np.nan_to_num((X - np.asarray(m["mu"])) / np.asarray(m["sd"]), nan=0.0)
    th = np.asarray(m["theta"])
    off = F.logit(np.minimum(1.0, 2 * stats.t.sf(np.asarray(d, float) / math.sqrt(h) / tf["c"], tf["nu"])))
    return special.expit(Zs @ th[:-1] + th[-1] + off)


def hold_prob_X(model: dict, X: np.ndarray, off: np.ndarray, names: list[str]) -> np.ndarray:
    c = model["hold"]["coef"]
    if names != model["hold"]["names"]:
        raise ValueError("hold design does not match the frozen model")
    beta = np.array([c[n] for n in names])
    return special.expit(c["const"] + X @ beta + off)


def _evidence() -> dict:
    """Latest recorded SRZ verdicts -> grades (read-only)."""
    from ai_trader.research.hypotheses import results

    grades = {}
    for i in range(1, 9):
        hid = f"H-SRZ-{i}"
        rows = results(hid)
        a = [r for r in rows if r["segment"] == "llm_in_sample"]
        b = [r for r in rows if r["segment"] == "clean_holdout"]
        va = a[-1]["verdict"] if a else None
        vb = b[-1]["verdict"] if b else None
        pb = (b[-1].get("metrics") or {}).get("p") if b else None
        if va == "supports" and vb == "supports":
            g = "A"
        elif va == "supports" and pb is not None and pb < 0.5 and (b[-1].get("metrics") or {}).get("read"):
            g = "B"
        elif va == "supports":
            g = "C"
        else:
            g = "D"
        grades[hid] = {"grade": g, "in_sample": va, "holdout": vb}
    return grades


def _bars(sym: str, as_of: datetime, days: int = 210, lake=None) -> pl.DataFrame:
    from ai_trader.research.srz.build import lake_1h

    # bars whose close <= as_of: event_ts < floor(as_of to the hour) (the forming bar is excluded)
    end = as_of.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    return lake_1h(sym, end, end - timedelta(days=days), lake, known_by=min(as_of.astimezone(UTC), end + timedelta(minutes=10)))


def _desk_sigma_and_vol(sym: str, as_of: datetime, lake=None) -> tuple[float | None, float | None, str | None]:
    """Desk sigma (robust_bc sigma_risk_next of the last closed 1h bar) and its v0 vol state (0 low / 1 normal / 2 high)."""
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    f = market_frame(sym, "1h", as_of, start=as_of - timedelta(days=400), funding=False, oi=False, lake=lake)
    if f.height == 0:
        return None, None, None
    f = f.sort("event_ts").filter(pl.col("close_ts") <= as_of)
    lab = label(f, bar_hours=1.0)
    s = lab["sigma_risk_next"][-1]
    vs = lab["vol_state"][-1]
    v = {"low": 0.0, "normal": 1.0, "high": 2.0}.get(vs)
    return (float(s) if s is not None else None), v, lab["cell"][-1]


def zone_card(symbol: str, as_of: datetime, *, n: int = 2, lake=None, model: dict | None = None, evidence: dict | None = None) -> dict:
    """Nearest zones above / below with calibrated P(touch 4h / 24h), P(hold | touch) and evidence grades. Read-only."""
    from ai_trader.research.srz import fit as F

    as_of = as_of.astimezone(UTC)
    model = model or load_model()
    bars = _bars(symbol, as_of, lake=lake)
    if bars.height < 24 * 30:
        return {"symbol": symbol, "as_of": as_of.isoformat(), "status": "too few 1h bars"}
    t0 = int(bars["t"].min())
    from ai_trader.research.srz.build import grid

    n_h = int((int(bars["t"].max()) - t0) // HOUR_US) + 1
    b = grid(bars, t0, n_h)
    g = n_h - 1
    origin_us = t0 + (g + 1) * HOUR_US
    s1, v0, cell = _desk_sigma_and_vol(symbol, as_of, lake)
    if not s1 or not math.isfinite(b["close"][g]):
        return {"symbol": symbol, "as_of": as_of.isoformat(), "status": "no desk sigma or last close"}
    levels = next(Z.iterate(t0, b["open"], b["high"], b["low"], b["close"], b["volume"], [g]))[1]
    c0 = math.log(b["close"][g])
    zs = Z.cluster(levels, c0, s1)
    mv4 = c0 - math.log(b["close"][g - 4]) if math.isfinite(b["close"][g - 4]) else 0.0
    ev = evidence if evidence is not None else _evidence()
    out = {"symbol": symbol, "as_of": as_of.isoformat(), "origin": datetime.fromtimestamp(origin_us / 1e6, UTC).isoformat(),
           "price": float(b["close"][g]), "sigma_1h_pct": round(100 * s1, 3), "v0_vol": {0.0: "low", 1.0: "normal", 2.0: "high"}.get(v0),
           "cell": cell, "model": model["version"], "zones": {"above": [], "below": []},
           "note": "places and odds, not trades: R-PX-4 (zones break slightly more often than generic prices), R-GEO-2; size from the risk engine"}
    for side, key in ((1, "above"), (-1, "below")):
        near = Z.nearest(zs, c0, side, n, 0.0, s1)
        if not near:
            continue
        feats = [Z.zone_features(z, g, c0, s1, b["high"], b["low"]) for z in near]
        rows = pl.DataFrame({k: [f[k] for f in feats] for k in ("conf", "groups", "age_h", "ptests", "width", "n_mem", "major")}
                            ).with_columns(pl.Series("rank", list(range(len(feats)))))
        d = np.array([f["d_near"] for f in feats])
        dclip = np.clip(d, F.CARD_D[0], F.CARD_D[1])
        ts = np.full(len(d), origin_us, dtype=np.int64)
        vv = np.full(len(d), np.nan if v0 is None else v0)
        pt = {h: touch_prob_rows(model, h, dclip, np.full(len(d), side), ts, vv, rows) for h in (4, 24)}
        tf = model["tfit"]
        # hold model inputs at as_of (the registered specification, as if touched now)
        hn = model["hold"]["names"]
        hr = (origin_us // HOUR_US) % 24
        dow = ((origin_us // (24 * HOUR_US)) + 3) % 7
        for i, (z, f) in enumerate(zip(near, feats, strict=True)):
            w = f["width"]
            p_null = (w + F.O.B_SIG) / (w + 2 * F.O.B_SIG)
            xv = {"conf": min(f["conf"], 4) - 1, "first": float(f["ptests"] == 0), "vol_low": float(v0 == 0), "vol_high": float(v0 == 2),
                  "speed": float(np.clip(side * mv4 / (2 * s1), -4, 4)), "weekend": float(dow >= 5), "up": float(side > 0),
                  "log_w": math.log(w + 0.05), "d": f["d_near"], "hb_6": float(6 <= hr < 12), "hb_12": float(12 <= hr < 18), "hb_18": float(hr >= 18)}
            ph = float(hold_prob_X(model, np.array([[xv[k] for k in hn]]), np.array([F.logit(p_null)]), hn)[0])
            row = {"lo": round(math.exp(z.lo), 8), "hi": round(math.exp(z.hi), 8), "kinds": z.kinds(), "groups": z.groups(),
                   "confluence": f["conf"], "d_sigma": round(f["d_near"], 2), "dist_pct": round(100 * side * f["d_near"] * s1, 3),
                   "width_sigma": round(w, 2), "age_h": f["age_h"], "prior_tests": f["ptests"],
                   "p_touch": {"4h": round(float(pt[4][i]), 3), "24h": round(float(pt[24][i]), 3)},
                   "p_touch_vol_only": {f"{h}h": round(float(min(1.0, 2 * stats.t.sf(dclip[i] / math.sqrt(h) / tf[str(h)]["c"], tf[str(h)]["nu"]))), 3)
                                        for h in (4, 24)},
                   "p_hold_if_touched": round(ph, 3), "p_hold_null": round(p_null, 3),
                   "evidence": {"touch": _grade(ev, ("H-SRZ-1", "H-SRZ-2") if f["conf"] >= 2 else ("H-SRZ-1",)),
                                "hold": _grade(ev, ("H-SRZ-3", "H-SRZ-4", "H-SRZ-5", "H-SRZ-6", "H-SRZ-7"))}}
            if f["d_near"] > F.CARD_D[1]:
                row["note"] = "beyond the fitted distance range: probabilities at 6 sigma"
            out["zones"][key].append(row)
    return out


def _grade(ev: dict, ids) -> str:
    """The grade of the primary claim (first id: H-SRZ-1 for touch, H-SRZ-3 for hold), with the related claims listed."""
    gs = [ev.get(i, {}).get("grade", "D") for i in ids]
    return f"{gs[0]} ({', '.join(f'{i[6:]}:{g}' for i, g in zip(ids, gs, strict=True))})"


def card_lines(card: dict) -> list[str]:
    """The proposed geometry-digest rendering (see the SRZ report): one line per side."""
    if card.get("status"):
        return [f"{card['symbol'][:-4]} zones: {card['status']}"]
    L = [f"**{card['symbol'][:-4]} zones** (sig1h {card['sigma_1h_pct']}%, vol {card['v0_vol']}, {card['model']})"]
    for key, arrow in (("above", "up"), ("below", "dn")):
        parts = []
        for z in card["zones"][key]:
            parts.append(f"{z['lo']:.6g}-{z['hi']:.6g} [{'+'.join(z['groups'])}] {z['d_sigma']}s: touch 4h {z['p_touch']['4h']:.0%} "
                         f"(vol {z['p_touch_vol_only']['4h']:.0%}) 24h {z['p_touch']['24h']:.0%}; hold {z['p_hold_if_touched']:.0%} "
                         f"(null {z['p_hold_null']:.0%}) ev {z['evidence']['touch'][0]}/{z['evidence']['hold'][0]}")
        L.append(f"  {arrow}: " + " || ".join(parts))
    return L


__all__ = ["card_lines", "hold_prob_X", "load_model", "touch_prob_rows", "zone_card"]
