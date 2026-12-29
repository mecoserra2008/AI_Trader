"""STOPTAPE event loading: MSTAPE's per-event tape aggregates joined to COSTAUD's decision class, the registered slip S,
the exclusions (counted), the 3 s pairing (MEC-3SCAL) and the mark-trigger bracket (1m mark klines + COSTAUD's c3 cache).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ai_trader.research.stoptape import common as C

EV_COLS = ["i", "side", "k", "level", "j", "tier", "symbol", "ms_j", "q", "found", "t_trig_us", "dt_trig_ms", "trig_rpi",
           "gap_bp", "beyond_0", "beyond_100", "beyond_300", "beyond_1000", "beyond_3000", "worst_1000", "worst_3000",
           "px_q", "t_q_ms", "notional_3000"]


def symbols() -> list[str]:
    return sorted(p.stem for p in C.MSTAPE.glob("*.parquet") if p.stem not in C.REFUSED)


def _cls(sym: str) -> pl.DataFrame:
    f = C.MEAS / "taker" / f"{sym}.parquet"
    cols = [c for c in ("i", "cls", "stype") if c in pl.read_parquet_schema(f)]
    t = pl.read_parquet(f, columns=cols).unique("i", keep="first")
    if "stype" not in t.columns:
        t = t.with_columns(pl.lit("").alias("stype"))
    return t.with_columns(pl.col("stype").fill_null(""))


def raw_events() -> pl.DataFrame:
    """Every MSTAPE event row (SPYUSDT refused), with COSTAUD's decision class, trigger day, part and S."""
    parts = []
    for s in symbols():
        e = pl.read_parquet(C.MSTAPE / f"{s}.parquet", columns=EV_COLS)
        parts.append(e.join(_cls(s), on="i", how="left"))
    E = pl.concat(parts, how="diagonal_relaxed")
    S = C.tape_slip(E["px_q"].to_numpy(), E["worst_3000"].to_numpy(), E["beyond_300"].to_numpy(), E["level"].to_numpy(),
                    E["side"].to_numpy())
    sq = C.slip_bp(E["px_q"].to_numpy(), E["level"].to_numpy(), E["side"].to_numpy())
    t_trig = np.where(E["t_trig_us"].fill_null(-1).to_numpy() >= 0, E["t_trig_us"].fill_null(-1).to_numpy() // 1000, E["ms_j"].to_numpy())
    E = E.with_columns(pl.Series("S", S), pl.Series("slip_q", sq), pl.Series("t_trig", t_trig),
                       (pl.col("ms_j") // C.DAY).alias("dayi"), pl.Series("part", C.part_of(E["ms_j"].to_numpy())))
    return E.drop("t_trig_us", "trig_rpi", "gap_bp", "worst_1000", "t_q_ms", "notional_3000")


def exclusions(E: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Registered exclusions in order: TradFi decisions (cls != crypto; AUD-STOPB-TF's sample), no through-print found,
    S not finite. Returns (crypto sample, TradFi sample, counts)."""
    cnt = {"raw": {C.TIER_NAME[t]: int((E["tier"] == t).sum()) for t in (C.MID, C.ILL)}}
    cr = E.filter(pl.col("cls") == "crypto")
    tf = E.filter(pl.col("cls") == "tradfi")
    other = E.filter(~pl.col("cls").is_in(["crypto", "tradfi"]) | pl.col("cls").is_null())
    cnt["tradfi_removed"] = {C.TIER_NAME[t]: int((tf["tier"] == t).sum()) for t in (C.MID, C.ILL)}
    cnt["other_class_removed"] = {C.TIER_NAME[t]: int((other["tier"] == t).sum()) for t in (C.MID, C.ILL)}
    nf = cr.filter(~pl.col("found").fill_null(False))
    cnt["not_found_removed"] = {C.TIER_NAME[t]: int((nf["tier"] == t).sum()) for t in (C.MID, C.ILL)}
    cr = cr.filter(pl.col("found").fill_null(False))
    bad = cr.filter(~pl.col("S").is_finite())
    cnt["S_nan_removed"] = {C.TIER_NAME[t]: int((bad["tier"] == t).sum()) for t in (C.MID, C.ILL)}
    cr = cr.filter(pl.col("S").is_finite())
    tf = tf.filter(pl.col("found").fill_null(False) & pl.col("S").is_finite())
    cnt["final_crypto"] = {C.TIER_NAME[t]: int((cr["tier"] == t).sum()) for t in (C.MID, C.ILL)}
    cnt["final_tradfi"] = {C.TIER_NAME[t]: int((tf["tier"] == t).sum()) for t in (C.MID, C.ILL)}
    return cr, tf, cnt


def sample() -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    return exclusions(raw_events())


# ============================================================================ 3 s pairing (MEC-3SCAL)
def paired_3s(cr: pl.DataFrame) -> pl.DataFrame:
    """Join COSTAUD's 3 s stop slip (meas/full/stop 'slip') to each crypto event on (symbol, i, side, k, j)."""
    parts = []
    for s in cr["symbol"].unique().sort().to_list():
        st = pl.read_parquet(C.MEAS / "stop" / f"{s}.parquet", columns=["i", "side", "k", "j", "slip"]).filter(pl.col("j") >= 0)
        parts.append(st.with_columns(pl.lit(s).alias("symbol")))
    S3 = pl.concat(parts).rename({"slip": "slip3"}).with_columns(pl.col("side").cast(pl.Int8), pl.col("k").cast(pl.Float32))
    return cr.join(S3, on=["symbol", "i", "side", "k", "j"], how="left")


# ============================================================================ mark-trigger bracket
def markk_symbols() -> list[str]:
    return sorted(p.stem for p in C.MARKK.glob("*.parquet") if p.stem not in C.REFUSED)


def mark_cross(ev: pl.DataFrame, mk: pl.DataFrame) -> np.ndarray:
    """For each event: the open time of the first 1m mark bar in {trigger minute, next minute} whose low (long) / high (short)
    is at or through the level; -1 if neither (a MarkPrice stop would not have fired by then)."""
    ts = mk["ts"].to_numpy()
    hi = mk["high"].to_numpy()
    lo = mk["low"].to_numpy()
    m0 = (ev["t_trig"].to_numpy() // C.MIN) * C.MIN
    lv = ev["level"].to_numpy()
    sd = ev["side"].to_numpy()
    out = np.full(len(ev), -1, np.int64)
    for off in (1, 0):                       # the earlier minute wins (assigned last)
        m = m0 + off * C.MIN
        k = np.searchsorted(ts, m)
        kc = np.minimum(k, len(ts) - 1)
        ok = (k < len(ts)) & (ts[kc] == m)
        hit = ok & np.where(sd > 0, lo[kc] <= lv, hi[kc] >= lv)
        out = np.where(hit, m, out)
    return out


def _c3_day(day_idx: int, syms: list[str]) -> pl.DataFrame | None:
    from datetime import UTC, datetime

    d = datetime.fromtimestamp(day_idx * 86400, UTC).strftime("%Y-%m-%d")
    f = C.C3 / f"{d}.parquet"
    if not f.exists():
        return None
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    keep = pa.array(syms)
    parts = []
    for b in pq.ParquetFile(f).iter_batches(batch_size=200_000, columns=["symbol", "ms", "low", "high", "db25", "da25"]):
        b = b.filter(pc.is_in(b.column("symbol"), value_set=keep))
        if b.num_rows:
            parts.append(pl.from_arrow(b))
    return pl.concat(parts) if parts else None


def upper_bracket(ev: pl.DataFrame, cross_m: np.ndarray, c3: pl.DataFrame) -> np.ndarray:
    """Worst last price (3 s trade low for longs / high for shorts) over candles [trigger candle, end of the mark-cross
    minute), plus the walk at the tier notional at that candle (12.5 q / depth25, COSTAUD walk_bp); slip vs the level.
    NaN where no candle with a trade exists in the span."""
    ms = c3["ms"].to_numpy()
    lo = c3["low"].to_numpy()
    hi = c3["high"].to_numpy()
    db = c3["db25"].to_numpy().astype(float)
    da = c3["da25"].to_numpy().astype(float)
    a_ms = ev["ms_j"].to_numpy()
    b_ms = cross_m + C.MIN
    sd = ev["side"].to_numpy()
    lv = ev["level"].to_numpy()
    q = ev["q"].to_numpy()
    best = np.full(len(ev), np.nan)
    ia = np.searchsorted(ms, a_ms)
    ib = np.searchsorted(ms, b_ms)
    n_max = int(np.max(ib - ia)) if len(ev) else 0
    for off in range(max(n_max, 0)):
        k = ia + off
        live = k < ib
        kc = np.minimum(k, len(ms) - 1)
        px = np.where(sd > 0, lo[kc], hi[kc])
        dep = np.where(sd > 0, db[kc], da[kc])
        with np.errstate(divide="ignore", invalid="ignore"):
            walk = np.where(dep > 0, 12.5 * q / dep, 0.0)
        s = C.slip_bp(px, lv, sd) + walk
        s = np.where(live & np.isfinite(s), s, np.nan)
        best = np.fmax(best, s)
    return best


def mark_bracket(cr: pl.DataFrame, tiers=(C.MID, C.ILL)) -> pl.DataFrame:
    """Events of `tiers` on the markk coins, with mark_m (cross minute, -1 = no cross in the trigger or next minute) and, for
    crossing events, S_up = max(S, upper bracket)."""
    mks = set(markk_symbols())
    ev = cr.filter(pl.col("symbol").is_in(sorted(mks)) & pl.col("tier").is_in(list(tiers)))
    if ev.height == 0:
        return ev.with_columns(pl.lit(-1).alias("mark_m"), pl.lit(None, pl.Float64).alias("S_up"))
    parts = []
    for s in ev["symbol"].unique().sort().to_list():
        mk = pl.read_parquet(C.MARKK / f"{s}.parquet", columns=["ts", "high", "low"]).sort("ts")
        e = ev.filter(pl.col("symbol") == s)
        parts.append(e.with_columns(pl.Series("mark_m", mark_cross(e, mk))))
    ev = pl.concat(parts)
    syms = ev["symbol"].unique().sort().to_list()
    ups = []
    for d in ev.filter(pl.col("mark_m") >= 0)["dayi"].unique().sort().to_list():
        c3 = _c3_day(d, syms)
        nx = _c3_day(d + 1, syms)
        if nx is not None:
            c3 = nx.filter(pl.col("ms") < (d + 1) * C.DAY + 300_000) if c3 is None else pl.concat([c3, nx.filter(pl.col("ms") < (d + 1) * C.DAY + 300_000)])
        e_d = ev.filter((pl.col("dayi") == d) & (pl.col("mark_m") >= 0))
        for s in e_d["symbol"].unique().to_list():
            e = e_d.filter(pl.col("symbol") == s)
            if c3 is None:
                ub = np.full(e.height, np.nan)
            else:
                c = c3.filter(pl.col("symbol") == s).sort("ms")
                ub = upper_bracket(e, e["mark_m"].to_numpy(), c) if c.height else np.full(e.height, np.nan)
            ups.append(e.select("symbol", "i", "side", "k", "j").with_columns(pl.Series("ub3", ub)))
        del c3
    U = pl.concat(ups) if ups else pl.DataFrame(schema={"symbol": pl.String, "i": pl.Int64, "side": pl.Int8, "k": pl.Float32, "j": pl.Int64, "ub3": pl.Float64})
    ev = ev.join(U, on=["symbol", "i", "side", "k", "j"], how="left")
    return ev.with_columns(pl.when(pl.col("mark_m") >= 0).then(pl.max_horizontal(pl.col("S"), pl.col("ub3").fill_nan(None))).otherwise(None).alias("S_up"))
