"""SRZ touch events and their hold / break outcome at 1-minute resolution (registered in H-SRZ-3..8).

    python scripts/ops/governor.py run --mb 1500 --slots heavy --threads 2 --name srz -- \
        uv run python -m ai_trader.research.srz.outcomes is          # tokens whose 1m backfill is complete
        uv run python -m ai_trader.research.srz.outcomes ho          # same tokens, IX 1m files (clean_holdout; logged)

Zone event: an origin whose NEAREST zone on a side is touched within the origin's first hour (hourly tier fh = 1). Touch minute
tau = first 1m bar of that hour reaching the near edge. With b = B_SIG x sig_1 and the zone's far / near edges: BREAK = a later
trade b beyond the far edge, HOLD = a trade b back outside the near edge, first within 24 h of tau. Censored: a hold hit inside
the touch minute (its order with the touch is unknown), both hits in the same minute, a missing minute before resolution, no
1m bar reaching the near edge in the hour. A break hit inside the touch minute (without a hold hit) is a break: the touch is on
the way. Unresolved = neither within 24 h. Geometric null p_null = (w + b) / (w + 2 b) (driftless BM from the near edge).
Placebo events: vol barriers at c0 +- q sig_1, q in {0.5, 1.0}, touched within the first hour, w = 0, the same rule.
Also stored: overshoot = max excursion beyond the far edge within 4 h of tau (sig_1 units; breaks and holds), minutes to
resolution, touch minute within the hour.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.fpt import common as C
from ai_trader.research.srz import build as B

B_SIG = 1.0
HORIZON_MIN = 1440
OVERSHOOT_MIN = 240
PLACEBO_Q = (0.5, 1.0)
MIN_US = 60_000_000
# outcome codes
HOLD, BREAK, UNRES, CENS_TOUCHMIN, CENS_SAME, CENS_GAP, CENS_NOTOUCH = 1, 0, 2, 3, 4, 5, 6


def complete_1m_tokens() -> list[str]:
    """Tokens whose backfill holds every month from the first listed day to 2026-06."""
    root = C.sub("1m")
    meta = root / "first_day.json"
    fd = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
    out = []
    for sym, d in fd.items():
        months = pd.date_range(pd.Timestamp(d).to_period("M").to_timestamp(), "2026-06-01", freq="MS")
        have = {p.stem for p in (root / sym).glob("*.parquet")} if (root / sym).is_dir() else set()
        if all(f"{m:%Y-%m}" in have for m in months):
            out.append(sym)
    return sorted(out)


def load_1m(sym: str, seg: str) -> tuple[int, np.ndarray, np.ndarray]:
    """(t0_us, log high, log low) on a regular minute grid (NaN = missing)."""
    if seg == "is":
        from ai_trader.research.fpt.kline1m import load

        df = load(sym, end=C.KNOWLEDGE_CUTOFF)
    else:
        p = C.root().parent / "ix" / "raw" / "k1m" / f"{sym}.parquet"
        lo = pl.lit(C.KNOWLEDGE_CUTOFF).cast(pl.Datetime("us", "UTC"))
        hi = pl.lit(C.HO_END).cast(pl.Datetime("us", "UTC"))
        df = (pl.scan_parquet(p).with_columns(pl.col("event_ts").cast(pl.Datetime("us", "UTC")))
              .filter((pl.col("event_ts") >= lo) & (pl.col("event_ts") < hi)).select("event_ts", "high", "low").collect()
              .unique("event_ts", keep="last").sort("event_ts"))
    t = df["event_ts"].dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    if seg == "is" and len(t) and int(t.max()) >= C.CUT:
        raise PermissionError(f"{sym}: 1m bar at/after the cutoff")
    t0 = int(t.min())
    n = int((int(t.max()) - t0) // MIN_US) + 1
    lh, ll = np.full(n, np.nan), np.full(n, np.nan)
    i = (t - t0) // MIN_US
    with np.errstate(all="ignore"):
        lh[i] = np.log(df["high"].cast(pl.Float64).to_numpy())
        ll[i] = np.log(df["low"].cast(pl.Float64).to_numpy())
    return t0, lh, ll


def resolve(t0: int, lh: np.ndarray, ll: np.ndarray, hour_us: np.ndarray, side: np.ndarray, near: np.ndarray, far: np.ndarray,
            b: np.ndarray, chunk: int = 2000) -> dict[str, np.ndarray]:
    """Vectorised hold / break resolution (see module doc). All inputs per event; near / far / b in log price."""
    n = len(hour_us)
    code = np.full(n, CENS_NOTOUCH, dtype=np.int8)
    tmin = np.full(n, -1, dtype=np.int16)
    tres = np.full(n, -1, dtype=np.int32)
    over = np.full(n, np.nan, dtype=np.float32)
    N = len(lh)
    for a in range(0, n, chunk):
        sl = slice(a, min(n, a + chunk))
        m0 = (hour_us[sl] - t0) // MIN_US
        sd = side[sl].astype(np.float64)[:, None]
        nr, fr, bb = near[sl][:, None], far[sl][:, None], b[sl][:, None]
        # touch minute within the hour
        idx = m0[:, None] + np.arange(60)[None, :]
        ok = (idx >= 0) & (idx < N)
        idc = np.clip(idx, 0, N - 1)
        fwd = np.where(ok, np.where(sd > 0, lh[idc], -ll[idc]), np.nan)  # side * forward extreme
        t_hit = fwd >= sd * nr  # side * ext >= side * near
        has = t_hit.any(1)
        tm = np.where(has, t_hit.argmax(1), -1)
        tmin[sl] = tm
        # scan from the touch minute (inclusive) for HORIZON_MIN minutes
        start = m0 + np.maximum(tm, 0)
        idx = start[:, None] + np.arange(HORIZON_MIN + 1)[None, :]
        ok = (idx >= 0) & (idx < N)
        idc = np.clip(idx, 0, N - 1)
        hi_, lo_ = np.where(ok, lh[idc], np.nan), np.where(ok, ll[idc], np.nan)
        fwd = np.where(sd > 0, hi_, -lo_)  # side * forward extreme
        back = np.where(sd > 0, lo_, -hi_)  # side * backward extreme
        brk = fwd >= sd * fr + bb
        hld = back <= sd * nr - bb
        gap = ~np.isfinite(fwd)
        W = HORIZON_MIN + 1
        fb = np.where(brk.any(1), brk.argmax(1), W)
        fhd = np.where(hld.any(1), hld.argmax(1), W)
        fg = np.where(gap.any(1), gap.argmax(1), W)
        first = np.minimum(fb, fhd)
        c = np.full(len(m0), UNRES, dtype=np.int8)
        c[fb < fhd] = BREAK
        c[fhd < fb] = HOLD
        c[(fb == fhd) & (fb < W)] = CENS_SAME
        c[fhd == 0] = CENS_TOUCHMIN
        c[(fg <= first) & (fg < W)] = CENS_GAP
        c[~has] = CENS_NOTOUCH
        code[sl] = c
        tres[sl] = np.where(first < W, first, -1)
        with np.errstate(all="ignore"):
            ov = np.nanmax(np.where(np.arange(W)[None, :] <= OVERSHOOT_MIN, fwd, -np.inf), axis=1) - (sd[:, 0] * fr[:, 0])
        over[sl] = np.where(has, ov, np.nan)
    return {"code": code, "tmin": tmin, "tres": tres, "over_log": over}


def symbol_events(sym: str, seg: str) -> pl.DataFrame:
    rows = pl.read_parquet(B.sub(f"rows_{seg}") / f"{sym}.parquet")
    z = rows.filter((pl.col("rank") == 0) & (pl.col("fh") == 1))
    folder = "labels_h" if seg == "is" else "labels_ho"
    lab = pl.read_parquet(C.sub(folder) / f"{sym}.parquet", columns=["ts", "s", "U1", "D1"])
    t0, lh, ll = load_1m(sym, seg)
    # zone events
    s = z["s"].to_numpy().astype(np.float64)
    zr = resolve(t0, lh, ll, z["ts"].to_numpy(), z["side"].to_numpy(), z["near_log"].to_numpy(), z["far_log"].to_numpy(), B_SIG * s)
    w = (z["far_log"].to_numpy() - z["near_log"].to_numpy()) * z["side"].to_numpy()
    ze = z.with_columns(pl.lit("zone").alias("kind"), pl.lit(0.0).cast(pl.Float32).alias("q"),
                        *[pl.Series(k, v) for k, v in zr.items()],
                        pl.Series("p_null", ((w + B_SIG * s) / (w + 2 * B_SIG * s)).astype(np.float32)))
    # placebo events from the label paths (c0 of the labels = log C_{t-1}, the same c0 as the zone rows)
    c0 = rows.filter(pl.col("rank") == 0).unique("ts").select("ts", "c0")
    lab = lab.join(c0, on="ts", how="inner")
    pe = []
    for q in PLACEBO_Q:
        for side, col in ((1, "U1"), (-1, "D1")):
            sl_ = lab["s"].to_numpy().astype(np.float64)
            ext = lab[col].to_numpy().astype(np.float64)
            hit = np.isfinite(ext) & (side * ext >= q * sl_)
            L_ = lab.filter(pl.Series(hit))
            if not L_.height:
                continue
            ss = L_["s"].to_numpy().astype(np.float64)
            lvl = L_["c0"].to_numpy() + side * q * ss
            r = resolve(t0, lh, ll, L_["ts"].to_numpy(), np.full(L_.height, side), lvl, lvl, B_SIG * ss)
            pe.append(pl.DataFrame({"ts": L_["ts"], "side": np.full(L_.height, side, dtype=np.int8), "s": ss.astype(np.float32),
                                    "near_log": lvl, "far_log": lvl, "c0": L_["c0"], "kind": "placebo", "q": np.float32(q),
                                    **r, "p_null": np.full(L_.height, 0.5, dtype=np.float32)}))
    cols = ["ts", "side", "s", "near_log", "far_log", "c0", "kind", "q", "code", "tmin", "tres", "over_log", "p_null"]
    zcols = ze.select(*cols, "d_near", "d_far", "width", "n_mem", "conf", "groups", "kinds", "age_h", "ptests", "major", "mv4")
    out = pl.concat([zcols, *[p.select(cols) for p in pe]], how="diagonal_relaxed")
    return out.with_columns(pl.lit(sym).alias("sym"))


def build(seg: str, symbols: list[str] | None = None) -> None:
    toks = complete_1m_tokens()
    if seg == "ho":
        C.log_holdout_access(f"SRZ stage B: IX 1m bars 2026-07-01..HO_END for SRZ touch events ({', '.join(toks)}); H-SRZ-3..8")
    out = B.sub(f"events_{seg}")
    (out / "tokens.json").write_text(json.dumps(toks), encoding="utf-8")
    for sym in toks:
        if symbols and sym not in symbols:
            continue
        p = out / f"{sym}.parquet"
        if p.is_file() or not (B.sub(f"rows_{seg}") / f"{sym}.parquet").is_file():
            continue
        t1 = time.time()
        df = symbol_events(sym, seg)
        df.write_parquet(p, compression="zstd", compression_level=9)
        print(seg, sym, df.height, f"{time.time() - t1:.0f}s", flush=True)


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2:] or None)
