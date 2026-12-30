"""DESKNUM part 2 (IDEATION-18 2026-12-30g programme 4, section 6 item 16; charter v4): AUD-SRZ-HOLD-BN and its premise
D-SRZHOLD-P. Is the SRZ card's printed hold-if-touched probability (srz-card-v1, fit in-sample on 23 Bybit perps) calibrated
on Binance coins outside those 23?

Pipeline per coin and calendar-year window (zones built per coin-year, memory freed per coin):
  bars    casclong/bn1h (+ bn1h_refresh after the main file's last bar) through vovrep.data.bn_bars (filler runs >= 3 h
          removed: stresscorr.data.valid_bars), OHLC on a regular hourly grid; the hourly BASE volume (the lake's Bybit
          `volume` is base volume) is the sum of the Binance 1m klines' volume in the hour (relx/binance_klines_1m, the
          files bn1h was aggregated from).
  sigma   the desk sigma of the fit: robust_bc sigma_risk_next of bar t-1 (tailx.data.house_frame = market_frame's house
          path without a symbol, so always robust_bc) and its v0 vol state (regimes.label on the same frame, bar t-1).
  zones   srz.build.symbol_rows (frozen; zones.iterate / cluster / nearest / zone_features unchanged) fed with the bn1h grid
          and a label frame built here (ts = origin, s, U1..U24 / D1..D24 running extremes as fpt.labels.hourly_symbol).
          This is the scratch adapter: no src/ai_trader/desk or srz file is edited and nothing is monkeypatched.
  events  srz.outcomes.symbol_events' zone filter (nearest zone on a side, rank 0, first-passage hour fh = 1).
  printed the card's p_hold_if_touched for that zone at the origin: srz.card.hold_prob_X with the frozen card_v1.json
          hold coefficients, the card's inputs (srz.card.zone_card: conf, first, v0 vol, speed, weekend, up, log_w, d,
          6-hour block; offset logit p_null, p_null = (w + 1) / (w + 2)), rounded to 3 dp as zone_card prints it.
  outcome srz.outcomes.resolve (frozen; B_SIG 1, 1,440 min) on the Binance 1m klines (REPL-2 filler rule: filler rows set
          missing). HOLD / BREAK resolved events only (codes 1 / 0); censored and unresolved events are counted.

Ids: D-SRZHOLD-P (premise outputs, descriptive) and AUD-SRZ-HOLD-BN (desk audit, prior 0.30). Part 1's modules (common, data,
premise, run, later, record) are imported for nothing except relgap's frozen helpers; their code paths are unchanged.
Outputs data/research/desknum2/ (guarded, < 20 MB). Nothing is downloaded; the lake (RB-1 Bybit check: read only),
config/, crates/, the desk, srz code and every live file are read only.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.relgap.common import holm, jsonable, norm_sf, sidak  # noqa: F401  (frozen helpers)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "desknum2"
CAP = OUT / "append"
EVD = OUT / "events"
BNK = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
VERSION = "desknum2.v1"
PROGRAMME = "DESKNUM"
SEED = 20261832
H1 = 3_600_000
DAY = 86_400_000
MIN = 60_000
HOUR_US = 3_600_000_000


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def iso(t) -> str | None:
    return None if t is None else datetime.fromtimestamp(int(t) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------------------------------- design (fixed)
CUT = ms(2026, 7, 1)
ERAS = {"E1": (ms(2021, 1, 1), ms(2023, 1, 1)), "E2": (ms(2023, 1, 1), ms(2024, 7, 1)), "HO": (CUT, ms(2026, 12, 19))}
# HO origins end 2026-12-18 00:00 so that origin + 25 h + 1,440 min lies inside the 1m klines (last minute 2026-12-19 23:59)
IS_ERAS = ("E1", "E2")
WARM_D = 210                  # srz.card._bars: 210 days of 1h bars before the origin
MIN_WARM_BARS = 24 * 30       # srz.card.zone_card: 'too few 1h bars' below 720 bars in that window
MARGIN = 0.05                 # TOST margin on mean(hold - printed)
H0_ERR = 0.08                 # the ideation's H0 |mean error| (power / null design)
Z90 = 1.6448536269514722
MIN_COINS = 10                # an era with fewer out-of-universe coins carrying resolved events is inconclusive
MIN_CLUSTERS = 200            # ... or fewer coin-day clusters
IDS = ("D-SRZHOLD-P", "AUD-SRZ-HOLD-BN")
PRIOR = {"AUD-SRZ-HOLD-BN": 0.300}
FIT23 = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT",
         "DOTUSDT", "BNBUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT",
         "SUIUSDT", "ENAUSDT", "HYPEUSDT")


# Day sampling (fixed before any outcome; compute budget): an origin is used iff its UTC day is selected for its coin,
# sha256("desknum2|<sym>|<day index>") mod K == 0, K = 3 for out-of-universe coins in E1 / E2, 6 in HO, 8 for the fit coins.
K_OUT_IS, K_OUT_HO, K_FIT = 3, 6, 8
HOUSE_LOOKBACK_D = 400        # srz.card._desk_sigma_and_vol: market_frame from as_of - 400 days


def k_of(group: str, era: str) -> int:
    if group == "fit":
        return K_FIT
    return K_OUT_HO if era == "HO" else K_OUT_IS


def day_selected(sym: str, day: int, k: int) -> bool:
    import hashlib

    return int(hashlib.sha256(f"desknum2|{sym}|{int(day)}".encode()).hexdigest()[:12], 16) % k == 0


def era_of(t_ms: int) -> str | None:
    for e, (a, b) in ERAS.items():
        if a <= t_ms < b - (DAY if e == "HO" else 0):
            return e
    return None


def year_windows() -> list[tuple[int, int]]:
    """Calendar-year (or part-year) origin windows covering the eras: zones are built per coin and window."""
    w = [(ms(2021, 1, 1), ms(2022, 1, 1)), (ms(2022, 1, 1), ms(2023, 1, 1)), (ms(2023, 1, 1), ms(2024, 1, 1)),
         (ms(2024, 1, 1), ms(2024, 7, 1)), (CUT, ms(2026, 12, 18))]
    return w


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/desknum2/" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/desknum2/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    """RB-1: refuse to run the test before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("DESKNUM part 2: premise.json missing (run D-SRZHOLD-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"DESKNUM part 2: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


# ============================================================================ data
def fit23() -> list[str]:
    from ai_trader.research.fpt import common as FC

    return [str(s) for s in FC.load_panel_is(("symbols",))["symbols"]]


def bn_coins() -> list[str]:
    from ai_trader.research.stresscorr.data import bn_universe

    return bn_universe()


def _kline_years(sym: str, lo_ms: int, hi_ms: int) -> list[Path]:
    y0, y1 = datetime.fromtimestamp(lo_ms / 1000, UTC).year, datetime.fromtimestamp((hi_ms - 1) / 1000, UTC).year
    return [p for p in sorted((BNK / sym).glob("*.parquet")) if p.stem.isdigit() and y0 <= int(p.stem) <= y1]


def minutes(sym: str, lo_ms: int, hi_ms: int) -> pl.DataFrame:
    """Binance 1m klines with lo <= ts < hi (repl2.common.read_raw decoding), REPL-2 filler rows flagged (`fill`)."""
    from ai_trader.research.repl2.common import FILLER_N, filler_mask

    fs = _kline_years(sym, lo_ms, hi_ms)
    if not fs:
        return pl.DataFrame(schema={"ts": pl.Int64, "high": pl.Float64, "low": pl.Float64, "volume": pl.Float64, "fill": pl.Boolean})
    cols = ["ts", "px_exp", "open", "high", "low", "close", "volume", "quote_vol", "n_trades"]
    d = (pl.concat([pl.read_parquet(f, columns=cols).filter((pl.col("ts") >= lo_ms) & (pl.col("ts") < hi_ms)) for f in fs])
         .sort("ts").unique("ts", keep="last", maintain_order=True))
    sc = pl.lit(10.0).pow(-pl.col("px_exp").cast(pl.Float64))
    d = d.with_columns(*[(pl.col(k).cast(pl.Float64) * sc).alias(k) for k in ("open", "high", "low", "close")]).drop("px_exp")
    if d.height == 0:
        return d.select("ts", "high", "low", pl.col("volume").cast(pl.Float64), pl.lit(False).alias("fill"))
    mask, _ = filler_mask(d["ts"].to_numpy(), d["open"].to_numpy(), d["high"].to_numpy(), d["low"].to_numpy(), d["close"].to_numpy(),
                          d["volume"].to_numpy(), d["n_trades"].to_numpy(), d["quote_vol"].to_numpy(), FILLER_N)
    return d.select("ts", "high", "low", pl.col("volume").cast(pl.Float64)).with_columns(pl.Series("fill", mask))


def minute_grid(m: pl.DataFrame) -> tuple[int, np.ndarray, np.ndarray]:
    """srz.outcomes.load_1m's layout: (t0_us, log high, log low) on a regular minute grid; missing and filler rows NaN."""
    m = m.filter(~pl.col("fill") & (pl.col("low") > 0) & (pl.col("high") >= pl.col("low")))
    if m.height == 0:
        return 0, np.array([]), np.array([])
    t = m["ts"].to_numpy().astype(np.int64) * 1000
    t0 = int(t.min())
    n = int((int(t.max()) - t0) // 60_000_000) + 1
    lh, ll = np.full(n, np.nan), np.full(n, np.nan)
    i = (t - t0) // 60_000_000
    lh[i] = np.log(m["high"].to_numpy())
    ll[i] = np.log(m["low"].to_numpy())
    return t0, lh, ll


def coin_bars(sym: str) -> tuple[pl.DataFrame, dict]:
    """bn1h (+ refresh) through vovrep.data.bn_bars, screened (filler runs >= 3 h removed)."""
    from ai_trader.research.vovrep.data import bn_bars

    return bn_bars(sym, screen=True)


def house(bars: pl.DataFrame) -> pl.DataFrame:
    """Desk sigma and v0 vol state per bar (event_ts ms): sigma_risk_next (robust_bc) and vol_state of the bar."""
    from ai_trader.research.regimes import label
    from ai_trader.research.tailx.data import house_frame

    b = bars.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                    pl.from_epoch(pl.col("ts") + H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                    "open", "high", "low", "close")
    f = house_frame(b)
    if f.height == 0:
        return pl.DataFrame(schema={"ts": pl.Int64, "sig": pl.Float64, "v0": pl.Float64})
    lab = label(f.sort("event_ts"), bar_hours=1.0)
    return lab.select(pl.col("event_ts").dt.epoch("ms").alias("ts"), pl.col("sigma_risk_next").cast(pl.Float64).alias("sig"),
                      pl.when(pl.col("vol_state") == "low").then(0.0).when(pl.col("vol_state") == "normal").then(1.0)
                      .when(pl.col("vol_state") == "high").then(2.0).otherwise(None).alias("v0"))


def window_inputs(bars: pl.DataFrame, hs: pl.DataFrame, vol: pl.DataFrame, lo: int, hi: int, sel=None) -> tuple[pl.DataFrame, pl.DataFrame] | None:
    """(bars for srz.build.symbol_rows, label frame) for origins lo <= t < hi. Bars: [lo - 210 d, hi + 25 h) with t in us and
    the hourly base volume from the 1m klines (NaN if the hour has none). Origins kept: bar t-1 present with a finite desk sigma
    > 0, >= 720 bars in [t - 210 d, t) (the card's rule)."""
    from ai_trader.research.fpt.labels import NJ

    a, b = lo - WARM_D * DAY, hi + 25 * H1
    w = bars.filter((pl.col("ts") >= a) & (pl.col("ts") < b)).select("ts", "open", "high", "low", "close")
    if w.height < MIN_WARM_BARS:
        return None
    w = w.join(vol, on="ts", how="left").with_columns((pl.col("ts") * 1000).alias("t"))
    t0 = int(w["t"].min())
    n = int((int(w["t"].max()) - t0) // HOUR_US) + 1
    gi = ((w["t"].to_numpy() - t0) // HOUR_US).astype(np.int64)
    lh, ll, lc = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    lh[gi], ll[gi], lc[gi] = np.log(w["high"].to_numpy()), np.log(w["low"].to_numpy()), np.log(w["close"].to_numpy())
    pres = np.zeros(n, bool)
    pres[gi] = True
    cnt = np.r_[0, np.cumsum(pres)]
    sig = np.full(n, np.nan)
    v0 = np.full(n, np.nan)
    h = hs.filter((pl.col("ts") >= a) & (pl.col("ts") < b))
    hi_ = ((h["ts"].to_numpy().astype(np.int64) * 1000 - t0) // HOUR_US).astype(np.int64)
    ok = (hi_ >= 0) & (hi_ < n)
    sig[hi_[ok]] = h["sig"].to_numpy()[ok]
    v0[hi_[ok]] = h["v0"].fill_null(np.nan).to_numpy()[ok]
    # origins t = t0 + (g + 1) h with g = bar t-1
    g_all = np.arange(n - 1)
    ts_us = t0 + (g_all + 1) * HOUR_US
    ts_ms = ts_us // 1000
    warm = cnt[g_all + 1] - cnt[np.maximum(0, g_all + 1 - WARM_D * 24)]
    keep = (ts_ms >= lo) & (ts_ms < hi) & pres[g_all] & np.isfinite(sig[g_all]) & (sig[g_all] > 0) & np.isfinite(lc[g_all]) & (warm >= MIN_WARM_BARS)
    if sel is not None:
        keep &= np.array([bool(sel(int(t) // DAY)) for t in ts_ms])
    g = g_all[keep]
    if not len(g):
        return None
    c0 = lc[g]
    U = np.full((len(g), NJ), np.nan)
    D = np.full((len(g), NJ), np.nan)
    cu, cd = np.full(len(g), -np.inf), np.full(len(g), np.inf)
    for i in range(NJ):
        k = g + 1 + i
        inb = k < n
        hh = np.where(inb, lh[np.minimum(k, n - 1)], np.nan)
        lw = np.where(inb, ll[np.minimum(k, n - 1)], np.nan)
        cu = np.where(np.isfinite(hh), np.maximum(cu, hh), np.nan)
        cd = np.where(np.isfinite(lw), np.minimum(cd, lw), np.nan)
        U[:, i] = cu - c0
        D[:, i] = cd - c0
    cols = {"ts": ts_us[keep].astype(np.int64), "s": sig[g].astype(np.float32), "v0": v0[g]}
    for i in range(NJ):
        cols[f"U{i + 1}"] = U[:, i].astype(np.float32)
    for i in range(NJ):
        cols[f"D{i + 1}"] = D[:, i].astype(np.float32)
    lab = pl.DataFrame(cols)
    bb = w.filter(pl.col("ts") < hi).select("t", "open", "high", "low", "close", pl.col("volume").cast(pl.Float64))
    return bb, lab


def hourly_volume(m: pl.DataFrame) -> pl.DataFrame:
    return (m.filter(~pl.col("fill")).with_columns((pl.col("ts") // H1 * H1).alias("hts"))
            .group_by("hts").agg(pl.col("volume").sum().alias("volume"), pl.len().alias("n1m")).rename({"hts": "ts"}).sort("ts"))


# ============================================================================ events and the printed probability
def zone_events(rows: pl.DataFrame) -> pl.DataFrame:
    """srz.outcomes.symbol_events' zone filter: the nearest zone on a side (rank 0) first touched in the origin's hour."""
    return rows.filter((pl.col("rank") == 0) & (pl.col("fh") == 1))


def printed_hold(ev: pl.DataFrame, v0: np.ndarray, model: dict) -> np.ndarray:
    """srz.card.zone_card's hold inputs for the zone at the origin (as if touched now) -> hold_prob_X, rounded to 3 dp."""
    from ai_trader.research.srz import fit as F
    from ai_trader.research.srz.card import hold_prob_X

    ts = ev["ts"].to_numpy().astype(np.int64)
    s = ev["s"].to_numpy().astype(np.float64)
    side = ev["side"].to_numpy().astype(np.float64)
    w = ev["width"].to_numpy().astype(np.float64)
    mv4 = ev["mv4"].to_numpy().astype(np.float64)
    hr = (ts // HOUR_US) % 24
    dow = ((ts // (24 * HOUR_US)) + 3) % 7
    p_null = (w + F.O.B_SIG) / (w + 2 * F.O.B_SIG)
    xv = {"conf": np.minimum(ev["conf"].to_numpy(), 4) - 1, "first": (ev["ptests"].to_numpy() == 0).astype(float),
          "vol_low": (v0 == 0).astype(float), "vol_high": (v0 == 2).astype(float),
          # zone_card: speed from mv4 = c0 - log C_{g-4} (0.0 when that close is missing)
          "speed": np.clip(side * np.nan_to_num(mv4, nan=0.0) / (2 * s), -4, 4), "weekend": (dow >= 5).astype(float),
          "up": (side > 0).astype(float), "log_w": np.log(w + 0.05), "d": ev["d_near"].to_numpy().astype(np.float64),
          "hb_6": ((hr >= 6) & (hr < 12)).astype(float), "hb_12": ((hr >= 12) & (hr < 18)).astype(float), "hb_18": (hr >= 18).astype(float)}
    names = model["hold"]["names"]
    X = np.stack([np.asarray(xv[k], dtype=np.float64) for k in names], 1)
    ph = hold_prob_X(model, X, F.logit(p_null), names)
    return np.round(ph, 3), p_null


def card_model() -> dict:
    from ai_trader.research.srz.card import load_model

    return load_model()


def coin_window_events(sym: str, bars: pl.DataFrame, hs: pl.DataFrame, lo: int, hi: int, model: dict, sel=None) -> tuple[pl.DataFrame, dict]:
    """Zone rows (frozen srz.build.symbol_rows) and touch events with the printed hold for one coin and origin window
    (origins on the days `sel` accepts)."""
    from ai_trader.research.srz import build as B

    m = minutes(sym, lo - WARM_D * DAY, hi + 25 * H1)
    vol = hourly_volume(m)
    del m
    wi = window_inputs(bars, hs, vol, lo, hi, sel)
    info = {"sym": sym, "lo": iso(lo), "hi": iso(hi)}
    if wi is None:
        return pl.DataFrame(), info | {"origins": 0}
    bb, lab = wi
    rows = B.symbol_rows(sym, lab.drop("v0"), bb)
    info |= {"origins": lab.height, "zone_rows": rows.height, "vol_hours_missing": int(bb["volume"].is_null().sum() + bb["volume"].is_nan().sum())}
    if rows.height == 0:
        return pl.DataFrame(), info
    ev = zone_events(rows)
    info["events"] = ev.height
    if ev.height == 0:
        return pl.DataFrame(), info
    v0 = ev.select("ts").join(lab.select("ts", "v0"), on="ts", how="left")["v0"].fill_null(np.nan).to_numpy()
    p, p_null = printed_hold(ev, v0, model)
    t_ms = ev["ts"].to_numpy() // 1000
    ev = ev.with_columns(pl.Series("v0", v0), pl.Series("p", p), pl.Series("p_null", p_null.astype(np.float32)),
                         pl.Series("era", [era_of(int(t)) for t in t_ms]), pl.Series("day", (t_ms // DAY).astype(np.int64)))
    keep = ["ts", "sym", "era", "day", "side", "rank", "d_near", "d_far", "width", "near_log", "far_log", "n_mem", "conf", "groups", "kinds",
            "age_h", "ptests", "major", "c0", "s", "mv4", "v0", "p", "p_null"]
    return ev.select(keep).filter(pl.col("era").is_not_null()), info


EV_COLS = ["ts", "sym", "era", "day", "side", "d_near", "width", "near_log", "far_log", "conf", "groups", "ptests", "s", "v0", "p", "p_null"]


def build_coin(sym: str, group: str, model: dict) -> dict:
    """Premise build for one coin: per origin window (eras of the design), zone rows and touch events with the printed hold
    on the selected days -> data/research/desknum2/events/<sym>.parquet (no outcome). Memory freed per window and coin."""
    import gc

    p = EVD / f"{sym}.parquet"
    ip = EVD / f"{sym}.json"
    if p.is_file() and ip.is_file():
        return json.loads(ip.read_text(encoding="utf-8"))
    bars, binfo = coin_bars(sym)
    info = {"sym": sym, "group": group, "bars": binfo, "windows": []}
    if bars.height == 0:
        save(f"events/{sym}.json", info)
        return info
    wins = []
    for lo, hi in year_windows():
        e = era_of(lo)
        if e is None or bars.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi)).height < 24 * 30:
            continue
        wins.append((lo, hi, e))
    if not wins:
        save(f"events/{sym}.json", info)
        return info
    h0 = min(w[0] for w in wins) - HOUSE_LOOKBACK_D * DAY
    hs = house(bars.filter(pl.col("ts") >= h0))
    parts = []
    for lo, hi, e in wins:
        k = k_of(group, e)
        ev, wi = coin_window_events(sym, bars, hs, lo, hi, model, sel=lambda d, k=k: day_selected(sym, d, k))
        info["windows"].append(wi | {"era": e, "k": k})
        if ev.height:
            parts.append(ev.select(EV_COLS))
        gc.collect()
    out = pl.concat(parts) if parts else pl.DataFrame()
    if out.height:
        out = out.with_columns(pl.col("s").cast(pl.Float32), pl.col("d_near").cast(pl.Float32), pl.col("width").cast(pl.Float32),
                               pl.col("v0").cast(pl.Float32), pl.col("p").cast(pl.Float32))
        out.write_parquet(guard(p), compression="zstd", compression_level=12)
    info["events"] = out.height
    save(f"events/{sym}.json", info)
    del bars, hs, out, parts
    gc.collect()
    return info


def resolve_events(ev: pl.DataFrame, sym: str) -> pl.DataFrame:
    """srz.outcomes.resolve (frozen) on the Binance 1m klines for one coin's events (any eras)."""
    from ai_trader.research.srz import outcomes as O

    if ev.height == 0:
        return ev
    lo = int(ev["ts"].min()) // 1000
    hi = int(ev["ts"].max()) // 1000 + H1 + (O.HORIZON_MIN + 2) * MIN
    m = minutes(sym, lo, hi)
    t0, lh, ll = minute_grid(m)
    del m
    if len(lh) == 0:
        z = np.full(ev.height, O.CENS_NOTOUCH, np.int8)
        return ev.with_columns(pl.Series("code", z), pl.lit(-1).cast(pl.Int16).alias("tmin"), pl.lit(-1).cast(pl.Int32).alias("tres"),
                               pl.lit(None).cast(pl.Float32).alias("over_log"))
    s = ev["s"].to_numpy().astype(np.float64)
    r = O.resolve(t0, lh, ll, ev["ts"].to_numpy(), ev["side"].to_numpy(), ev["near_log"].to_numpy(), ev["far_log"].to_numpy(), O.B_SIG * s,
                  chunk=500)
    return ev.with_columns(*[pl.Series(k, v) for k, v in r.items()])


# ============================================================================ statistics (registered)
def cluster_mean(e, cl) -> dict:
    """Mean of e over events with the CR1 cluster-robust SE of the ratio estimator (clusters = cl) and the normal 90 %
    interval (5 / 95 %). The TOST at alpha 0.05 with margin 0.05 passes iff the 90 % interval lies inside [-0.05, 0.05]."""
    e, cl = np.asarray(e, float), np.asarray(cl)
    ok = np.isfinite(e)
    e, cl = e[ok], cl[ok]
    if len(e) == 0:
        return {"n": 0, "clusters": 0, "mean": None, "se": None, "lb90": None, "ub90": None}
    u, inv = np.unique(cl, return_inverse=True)
    s = np.bincount(inv, weights=e)
    n = np.bincount(inv).astype(float)
    m = float(e.mean())
    G = len(u)
    r = s - m * n
    se = math.sqrt(G / (G - 1) * float((r ** 2).sum())) / float(n.sum()) if G > 1 else float("nan")
    se_iid = float(e.std(ddof=1) / math.sqrt(len(e))) if len(e) > 1 else float("nan")
    p_tost = max(norm_sf((m + MARGIN) / se), norm_sf((MARGIN - m) / se)) if se and math.isfinite(se) and se > 0 else None
    return {"n": int(len(e)), "clusters": int(G), "mean": m, "se": se, "lb90": m - Z90 * se, "ub90": m + Z90 * se,
            "deff": (se / se_iid) ** 2 if se_iid and se_iid > 0 else None, "p_tost": p_tost}


def era_rule(r: dict, coins: int) -> tuple[bool, bool]:
    """(passes, fails) for one era: passes iff the 90 % interval lies inside [-0.05, 0.05] with >= MIN_COINS coins and
    >= MIN_CLUSTERS clusters; fails iff it lies wholly outside (lb90 > 0.05 or ub90 < -0.05)."""
    if r.get("mean") is None or coins < MIN_COINS or r.get("clusters", 0) < MIN_CLUSTERS:
        return False, False
    return bool(-MARGIN <= r["lb90"] and r["ub90"] <= MARGIN), bool(r["lb90"] > MARGIN or r["ub90"] < -MARGIN)


def two_era_verdict(a: tuple[bool, bool], b: tuple[bool, bool]) -> str:
    if a[0] and b[0]:
        return "supports"
    if a[1] or b[1]:
        return "contradicts"
    return "inconclusive"


def era_verdict(a: tuple[bool, bool]) -> str:
    return "supports" if a[0] else ("contradicts" if a[1] else "inconclusive")


# ============================================================================ null simulation (PS-1(d))
def sim_rates(p: np.ndarray, cl: np.ndarray, deltas, tau: float, n_sim: int, seed: int) -> dict:
    """Holds simulated from the printed p on the real event design: y ~ Bernoulli(clip(p + delta + u_g)), u_g ~ N(0, tau^2)
    per cluster (a shared cluster shock calibrated to the design effect); the registered era rule's pass / fail rates."""
    rng = np.random.default_rng(seed)
    u, inv = np.unique(cl, return_inverse=True)
    out = {}
    for d in deltas:
        ps, fs, ms_, ws = 0, 0, [], []
        for _ in range(n_sim):
            sh = rng.normal(0.0, tau, len(u))[inv] if tau > 0 else 0.0
            q = np.clip(p + d + sh, 0.0, 1.0)
            y = (rng.random(len(p)) < q).astype(float)
            r = cluster_mean(y - p, cl)
            a, f = era_rule(r, MIN_COINS)
            ps += a
            fs += f
            ms_.append(r["mean"])
            ws.append(r["ub90"] - r["lb90"])
        out[f"{d:+.3f}"] = {"pass": ps / n_sim, "fail": fs / n_sim, "mean": float(np.mean(ms_)), "width90": float(np.mean(ws))}
    return out


def calibrate_tau(p: np.ndarray, cl: np.ndarray, deff_target: float, seed: int, grid=(0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.13, 0.16, 0.2, 0.25)) -> dict:
    """tau whose simulated design effect (cluster SE / iid SE)^2 under delta 0 matches the target (fit sample's)."""
    rng = np.random.default_rng(seed)
    u, inv = np.unique(cl, return_inverse=True)
    res = []
    for t in grid:
        dd = []
        for _ in range(3):
            q = np.clip(p + (rng.normal(0.0, t, len(u))[inv] if t > 0 else 0.0), 0, 1)
            y = (rng.random(len(p)) < q).astype(float)
            dd.append(cluster_mean(y - p, cl)["deff"])
        res.append((t, float(np.mean(dd))))
    best = min(res, key=lambda x: abs(math.log(max(x[1], 1e-9)) - math.log(deff_target)))
    return {"tau": best[0], "deff_sim": best[1], "deff_target": deff_target, "grid": res}


# ============================================================================ captured appends
def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def origin_registry(rev: str = "origin/main") -> dict:
    from ai_trader.research.relgap.common import origin_registry as _o

    return _o(rev)


def diary(kind: str, title: str, body: str, hyps=(), tags=("DESKNUM",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes (or a new file header); stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
