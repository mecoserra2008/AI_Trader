"""H-AUD-FLD: are the BTC field card's printed touch probabilities calibrated in the large?

Comparator: src/ai_trader/live/nn.py:470-495 field_card (the newest field file in data/models/field/index.json 'latest' =
btc_field_2026-11-13.json, fit_as_of 2026-11-13 22:00 UTC; state_asof(as_of) filtered to known_ts <= as_of, COORDS
non-null; field.cards.card(fld, st, last row, moves=(0.01, 0.02, 0.03), n_paths=4000, seed=0); p_touch rounded to 4
decimals and written to data/journal/live_nn), read by desk/geometry.py:257-279 (touch prices close x (1 + x %)) and
printed by desk/snapshot.py:266-268.

Replay: the BTC 1h market frame is loaded once (field.state.load_frame, as of the read time) and, per origin, filtered to
rows known at as_of; the profile and the state recursion are rebuilt per origin exactly as state_asof does. The premise
reproduced printed lines exactly this way.

Truth: Bybit BTCUSDT 1h last bars from the lake. touched(+m, h) = max high of the h bars opening in [T, T + h) >=
close x (1 + m); touched(-m, h) = min low <= close x (1 - m); T = the card's last bar close, close = the card's close
(the same bar's close). An origin needs all h bars present.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

FIELD_DIR = C.ROOT / "data" / "models" / "field"
LIVE_FIELD = "btc_field_2026-11-13.json"
CUTOFF_FIELD = "btc_field_cutoff_2026-07-01.json"
LINES_DIR = C.ROOT / "data" / "journal" / "live_nn"
HORIZONS = (1, 4, 24)
MOVES = (0.01, 0.02, 0.03)
LEVELS = tuple(f"{100 * s * m:+.0f}%" for s in (1, -1) for m in MOVES)   # card keys '+1%' .. '-3%'
BAND = 0.03
LAG = {1: 6, 4: 6, 24: 12}                     # NW lags in 4h origins (24 h windows overlap 6 origins; vol clustering)
IS = (C.ms(2024, 1, 1), C.ms(2026, 6, 30))     # 4h origins T with T + 24 h <= 2026-07-01
HO = (C.ms(2026, 7, 1), C.ms(2026, 12, 28))    # 4h origins T with T + 24 h <= data end 2026-12-29 00:00
PILOT = (C.ms(2023, 1, 1), C.ms(2023, 12, 31))  # power pilot (outside both segments; only SEs are kept)
OUT_OF_FIT = C.ms(2026, 11, 14)                # first 4h origin after the live field's fit_as_of (2026-11-13 22:00)
LATER = (C.ms(2027, 1, 1), C.ms(2027, 4, 1))   # IP-1 later read on printed lines (as_of in [2027-01-01, 2027-04-01))
NU_T = 3.53                                    # frozen 4h Student-t nu (descriptive analytic-t comparison only)
AS_OF_OFFSET = timedelta(minutes=3)            # replay as_of = T + 3 min (the live lines are written at hh:03)


def load_field(name: str = LIVE_FIELD):
    from ai_trader.field.model import Field

    return Field.load(FIELD_DIR / name)


def printed_lines(lo: datetime | None = None, hi: datetime | None = None) -> list[dict]:
    out = []
    for p in sorted(LINES_DIR.glob("*.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.startswith('{"id": "nn-'):
                try:
                    x = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if not x.get("field"):
                    continue
                a = datetime.fromisoformat(x["as_of"])
                if (lo is None or a >= lo) and (hi is None or a < hi):
                    out.append(x)
    return out


def frame(as_of: datetime):
    from ai_trader.field.state import load_frame
    from ai_trader.storage.lake import Lake

    return load_frame(as_of, lake=Lake())


def replay(fld, fr: pl.DataFrame, as_of: datetime) -> dict | None:
    """live/nn.py field_card's p_touch for one as_of (rounded to 4 decimals as written), its close and state time."""
    from ai_trader.field.cards import card
    from ai_trader.field.state import COORDS, StateConfig, build_state, hour_profile

    f = fr.filter(pl.col("known_ts") <= as_of)
    if f.height < 1000:
        return None
    prof = hour_profile(f, as_of)
    st = build_state(f, prof, StateConfig()).filter(pl.col("known_ts") <= as_of).drop_nulls(list(COORDS))
    if st.height == 0:
        return None
    c = card(fld, st, st.height - 1, moves=MOVES, n_paths=4000, seed=0)
    T = st["close_ts"][-1] if "close_ts" in st.columns else None
    sig = st["sigma_risk_next"][-1] if "sigma_risk_next" in st.columns else None
    return {"close": c["close"], "state_known_ts": c["as_of"], "T": T, "sigma_1h": None if sig is None else float(sig),
            "p": {f"{h}h": {k: round(float(v), 4) for k, v in c["horizons"][f"{h}h"]["p_touch_pct"].items()} for h in HORIZONS}}


def btc_bars(as_of: datetime = C.AS_OF) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", as_of, symbols=[C.BTC], start=datetime(2022, 12, 1, tzinfo=C.UTC),
                         filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["event_ts", "high", "low", "close"])
    return b.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), "high", "low", "close").sort("ts")


def truth(bars: pl.DataFrame, T_ms: int, close: float) -> dict | None:
    """touched per horizon and level for an origin whose last bar closed at T_ms; None where a bar is missing."""
    ts, hi, lo = bars["ts"].to_numpy(), bars["high"].to_numpy(), bars["low"].to_numpy()
    i = int(np.searchsorted(ts, T_ms))
    out = {}
    for h in HORIZONS:
        if i + h > len(ts) or ts[i] != T_ms or ts[i + h - 1] != T_ms + (h - 1) * C.H1:
            out[f"{h}h"] = None
            continue
        H, L = float(hi[i:i + h].max()), float(lo[i:i + h].min())
        out[f"{h}h"] = {f"+{int(100 * m)}%": int(H >= close * (1 + m)) for m in MOVES} | {f"-{int(100 * m)}%": int(L <= close * (1 - m)) for m in MOVES}
    return out


def origins_4h(lo: int, hi: int) -> list[int]:
    """4h-grid bar closes T in [lo, hi) (00:00, 04:00, ... UTC)."""
    t = lo + (-lo) % (4 * C.H1)
    return list(range(t, hi, 4 * C.H1))


def run_origins(fld, fr: pl.DataFrame, bars: pl.DataFrame, Ts: list[int], tag: str = "", sig_col: bool = True) -> pl.DataFrame:
    rows = []
    for T in Ts:
        r = replay(fld, fr, C.dt(T) + AS_OF_OFFSET)
        if r is None:
            continue
        Tm = int(r["T"].timestamp() * 1000) if r["T"] is not None else None
        if Tm != T:          # the newest bar known at as_of must be the one that closed at T
            continue
        y = truth(bars, T, r["close"])
        for h in HORIZONS:
            yy = y[f"{h}h"]
            for k in LEVELS:
                rows.append({"T": T, "h": h, "level": k, "p": r["p"][f"{h}h"][k], "y": None if yy is None else yy[k],
                             "sigma_1h": r["sigma_1h"], "close": r["close"], "tag": tag})
    return pl.DataFrame(rows, schema={"T": pl.Int64, "h": pl.Int64, "level": pl.Utf8, "p": pl.Float64, "y": pl.Int64,
                                      "sigma_1h": pl.Float64, "close": pl.Float64, "tag": pl.Utf8})


def analytic_t(df: pl.DataFrame) -> np.ndarray:
    """Descriptive comparison: unit-variance Student-t (nu 3.53) reflection touch at the house sigma, V = h sigma_1h^2."""
    from scipy import stats

    m = np.array([abs(float(k.rstrip("%"))) / 100 for k in df["level"].to_list()])
    up = np.array([k.startswith("+") for k in df["level"].to_list()])
    d = np.where(up, np.log1p(m), -np.log1p(-m))
    sd = df["sigma_1h"].to_numpy() * np.sqrt(df["h"].to_numpy())
    c = math.sqrt((NU_T - 2) / NU_T)
    return np.minimum(1.0, 2.0 * stats.t.sf(d / (sd * c), NU_T))


def horizon_stats(df: pl.DataFrame) -> dict:
    """Per horizon: bias = mean of (y - p) over origins and the six levels; NW SE on the per-origin mean; one-sided p of
    |bias| > 0.03 (the 90 % CI outside the band); Holm over the three horizons."""
    out = {}
    d = df.filter(pl.col("y").is_not_null())
    for h in HORIZONS:
        g = d.filter(pl.col("h") == h).with_columns((pl.col("y") - pl.col("p")).alias("e"))
        po = g.group_by("T").agg(pl.col("e").mean().alias("e"), pl.len().alias("k")).filter(pl.col("k") == len(LEVELS)).sort("T")
        st = C.nw_mean(po["e"].to_numpy(), LAG[h])
        b, se = st["mean"], st["se"]
        ok = math.isfinite(se) and se > 0
        p = C.norm_sf((abs(b) - BAND) / se) if ok else 1.0
        lo90, hi90 = (b - 1.645 * se, b + 1.645 * se) if ok else (float("nan"), float("nan"))
        lev = {k: float(g.filter(pl.col("level") == k)["e"].mean()) for k in LEVELS}
        brier = float(((g["y"] - g["p"]) ** 2).mean()) if g.height else None
        bt = analytic_t(g) if g.height and g["sigma_1h"].null_count() == 0 else None
        out[f"{h}h"] = {"bias": b, "se": se, "origins": int(po.height), "p_outside_band": float(p), "ci90": [lo90, hi90],
                        "inside_band": bool(ok and hi90 < BAND and lo90 > -BAND), "mean_p": float(g["p"].mean()) if g.height else None,
                        "mean_y": float(g["y"].mean()) if g.height else None, "per_level_bias": lev, "brier": brier,
                        "brier_analytic_t": float(np.mean((g["y"].to_numpy() - bt) ** 2)) if bt is not None else None,
                        "reliability": reliability(g)}
    ph = C.holm({k: v["p_outside_band"] for k, v in out.items()})
    for k in out:
        out[k]["p_holm"] = ph[k]
        out[k]["fires"] = bool(ph[k] is not None and ph[k] < 0.05)
    return out


def reliability(g: pl.DataFrame, bins: int = 10) -> list[dict]:
    if g.height == 0:
        return []
    b = np.minimum((g["p"].to_numpy() * bins).astype(int), bins - 1)
    y, p = g["y"].to_numpy().astype(float), g["p"].to_numpy()
    return [{"bin": int(k), "n": int((b == k).sum()), "mean_p": float(p[b == k].mean()), "mean_y": float(y[b == k].mean())}
            for k in range(bins) if (b == k).any()]


def segment_verdicts(is_st: dict, ho_st: dict) -> dict:
    """Supports iff some horizon fires (Holm) in BOTH segments with the same sign of bias; contradicts iff every horizon's
    90 % CI lies inside +-0.03 in both segments; else inconclusive. Segment labels: supports if a horizon fires,
    contradicts if all inside, else inconclusive."""
    def seg(st):
        if any(v["fires"] for v in st.values()):
            return "supports"
        if all(v["inside_band"] for v in st.values()):
            return "contradicts"
        return "inconclusive"

    both = [h for h in is_st if is_st[h]["fires"] and ho_st[h]["fires"] and np.sign(is_st[h]["bias"]) == np.sign(ho_st[h]["bias"])]
    allin = all(v["inside_band"] for v in is_st.values()) and all(v["inside_band"] for v in ho_st.values())
    ov = "supports" if both else ("contradicts" if allin else "inconclusive")
    return {"llm_in_sample": seg(is_st), "clean_holdout": seg(ho_st), "overall": ov, "horizons_firing_both": both}


def decisive_p(st: dict) -> float:
    """The id-level p of a segment for the block's Holm: the smallest Holm-adjusted horizon p."""
    return float(min(v["p_holm"] for v in st.values()))


def line_as_of(x: dict) -> datetime:
    """The data cutoff a printed line used: its data_max_ts when present (catch-up lines are written after their forecast
    hour on data up to it), else its as_of."""
    a = datetime.fromisoformat(x["as_of"])
    if x.get("data_max_ts"):
        a = min(a, datetime.fromisoformat(x["data_max_ts"]))
    return a


def replay_lines(lines: list[dict], fr: pl.DataFrame) -> dict:
    """RB-1 check: every printed line's p_touch and close equal the replay at the line's data cutoff (to 1e-6)."""
    fl = load_field()
    n_eq, worst, bad, late = 0, 0.0, [], 0
    for x in lines:
        a = line_as_of(x)
        late += a < datetime.fromisoformat(x["as_of"]) - timedelta(minutes=30)
        r = replay(fl if x["field"].get("file") == LIVE_FIELD else load_field(x["field"]["file"]), fr, a)
        pr = x["field"]["horizons"]
        d = max(abs(r["p"][h][k] - pr[h]["p_touch"][k]) for h in pr for k in pr[h]["p_touch"]) if r else float("inf")
        ok_close = r is not None and abs(r["close"] - x["field"]["close"]) < 1e-9
        worst = max(worst, d)
        if d <= 1e-6 and ok_close:
            n_eq += 1
        elif len(bad) < 10:
            bad.append({"id": x["id"], "max_diff": d, "close_ok": ok_close})
    return {"lines": len(lines), "equal_to_1e-6": n_eq, "max_abs_diff": worst, "unequal_examples": bad,
            "catch_up_lines_data_cutoff_30min_before_as_of": int(late)}
