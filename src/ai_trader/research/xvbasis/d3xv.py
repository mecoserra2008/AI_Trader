"""REP-D3SE-XV (and its later read REP-D3SE-XV-L): does the Bybit-fed D3 jump gate flag jumps on other venues' prices?

State (the live gate on Bybit inputs, replayed point in time with GATEAUD's path): gates.replay on the gate's own 1m cache
data/live/gates_cache (symbol, minute, close, n3) with lake liquidations (gateaud.d3.read_liq: prints known more than 60 s
after their minute are dropped) and the release calendar (repl2.d3bn.releases_ms). Per coin and minute: ratio = release
multiplier + self-excitation / M4b baseline + liquidation term; elevated = ratio >= gates.THRESHOLD (1.5429); state_ok =
the Bybit minute is valid (n3 >= 17) and the ratio finite.
  - Pool coins on the tape (BTC, ETH, SOL, XRP, DOGE, SUI, HYPE): their own entry.
  - Fallback coins (ZEC, KAVA, SOPH, RARE; outside gates.POOL): the live path. gates.build writes a proxy entry (BTC's release
    + self components plus the coin's own liquidation kernel) when the coin had a minute with >= 3 liquidation prints in the
    previous 420 minutes; otherwise crates/at-risk live.rs falls back to BTCUSDT's own entry (BTC's liquidation term
    included). State validity is BTC's.
Outcome (the gate's own definition on the venue's mids): per venue-coin, the tape's 1-minute mid (finite, > 0, no poll error)
-> gates.five_minute -> gates.self_series: LM 5m jump y and the venue's own M4b baseline mu (point in time); z from
ws05_tails.lm_detect. Bin b is ok iff the Bybit state is ok at b's open minute, z is finite and mu finite > 0.
Statistic per part: R_el = sum y / sum mu over elevated ok bins, pooled over coins (gateaud.d3.part_stats: UTC-day cluster
bootstrap, 2,000 draws); a part passes iff lb95 > 1 and R_el >= 1.5429; fails up iff ub95 < 1.5429. Companions: the delta
method on ln R_el with the day-cluster sandwich (d3x.common.delta_ratio, H1 R > 1) and the Mantel-Haenszel rate ratio of
elevated vs other ok bins over coin x UTC-hour strata (tfrisk.stats.mh_rr, Greenland-Robins SE).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.xvbasis import common as C

VENUE_KEYS = ("by", "hl", "ok", "bn")


# ============================================================================ tape mids (float64)
def read_mids(lo: datetime, hi: datetime) -> pl.DataFrame:
    """Per (coin, minute) from data/journal/xvenue day files: Bybit perp mid (by; NaN on a poll error), the top-level bybit
    mark / index, and the hl / ok / bn mids (NaN when missing, <= 0 or with a poll error). ts floored to the minute; one row
    per (coin, minute), the last line kept."""
    t0, t1 = C.ms(lo), C.ms(hi)
    frames = []
    for f in sorted(C.XVJ.glob("*.jsonl")):
        try:
            d = datetime.strptime(f.stem, "%Y-%m-%d").replace(tzinfo=UTC)
        except ValueError:
            continue
        if C.ms(d) + C.DAY <= t0 - C.DAY or C.ms(d) >= t1 + C.DAY:
            continue
        rows: dict[str, list] = {k: [] for k in ("ms", "coin", "mark", "index", *VENUE_KEYS)}
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("sym") not in C.COINS:
                    continue
                t = int(datetime.strptime(r["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp() * 1000) // C.MIN * C.MIN
                if t < t0 or t >= t1:
                    continue
                V = r.get("venues") or {}
                top = r.get("bybit") or {}
                rows["ms"].append(t)
                rows["coin"].append(r["sym"])
                rows["mark"].append(float(top.get("mark") or np.nan))
                rows["index"].append(float(top.get("index") or np.nan))
                for v in VENUE_KEYS:
                    dv = V.get(v) or {}
                    m = dv.get("mid")
                    rows[v].append(float(m) if (m is not None and m > 0 and dv.get("err") is None) else np.nan)
        if rows["ms"]:
            frames.append(pl.DataFrame(rows))
        del rows
    if not frames:
        return pl.DataFrame(schema={"ms": pl.Int64, "coin": pl.Utf8, "mark": pl.Float64, "index": pl.Float64} | {v: pl.Float64 for v in VENUE_KEYS})
    return pl.concat(frames).unique(["coin", "ms"], keep="last", maintain_order=True).sort(["coin", "ms"])


# ============================================================================ Bybit state (live gate replay)
def _has_recent_cluster_capable(liq: pl.DataFrame, sym: str, grid: np.ndarray, back: int = C.PROXY_SCORE_MIN) -> np.ndarray:
    """Per grid minute m: the symbol had a minute with >= 3 liquidation prints in [m - back, m)."""
    if liq.height == 0:
        return np.zeros(len(grid), bool)
    q = liq.filter(pl.col("symbol") == sym)
    if q.height == 0:
        return np.zeros(len(grid), bool)
    mins = (q["event_ts"].dt.epoch("ms").to_numpy() // C.MIN).astype(np.int64)
    u, c = np.unique(mins, return_counts=True)
    cap = u[c >= 3]
    if len(cap) == 0:
        return np.zeros(len(grid), bool)
    cs = np.searchsorted(cap, grid, side="left")            # cluster-capable minutes < m
    cs0 = np.searchsorted(cap, grid - back, side="left")    # ... < m - back
    return (cs - cs0) > 0


def _self_rel(m1: pl.DataFrame, sym: str, t1_min: int) -> pl.DataFrame:
    from ai_trader.live import gates as G

    d = m1.filter(pl.col("symbol") == sym).sort("minute")
    mn, n3 = d["minute"].to_numpy().astype(np.int64), d["n3"].to_numpy().astype(int)
    bt, r5 = G.five_minute(mn, d["close"].to_numpy().astype(float), n3, t1_min - 1)
    ss = G.self_series(bt, r5, sym)
    mu = ss["mu"]
    with np.errstate(divide="ignore", invalid="ignore"):
        sr = np.where(mu > 0, ss["self_abs"] / np.where(mu > 0, mu, 1.0), np.nan)
    return pl.DataFrame({"minute": (bt // C.MIN).astype(np.int64), "self_rel": sr})


def bybit_states(lo_ms: int, hi_ms: int, coins=C.COINS) -> tuple[pl.DataFrame, dict]:
    """Per (coin, minute) in [lo_ms, hi_ms): ratio, elevated, state_ok, proxy_on (fallback coins), self_rel at 5m bin opens.
    The cache is read from its first file to hi_ms (the replay's self-excitation and baseline need the whole history)."""
    from ai_trader.live import gates as G
    from ai_trader.research.gateaud import d3 as GD
    from ai_trader.research.repl2 import d3bn

    rel = d3bn.releases_ms()
    m1 = GD.read_cache(hi_ms=hi_ms)
    t0c, t1c = int(m1["minute"].min()), int(m1["minute"].max()) + 1
    pool = sorted({f"{c}USDT" for c in coins if f"{c}USDT" in G.POOL} | {G.PROXY})
    fb = [f"{c}USDT" for c in coins if f"{c}USDT" not in G.POOL]
    liq, info = GD.read_liq(t0c * C.MIN - 31 * C.H1, hi_ms, pool + fb)
    mp = m1.filter(pl.col("symbol").is_in(pool))
    rp = G.replay(mp, liq, rel, pool)
    out = []
    lo_min, hi_min = lo_ms // C.MIN, hi_ms // C.MIN
    sr_btc = _self_rel(mp, G.PROXY, t1c)
    for sym in pool:
        coin = sym[:-4]
        if coin not in coins:
            continue
        r = rp.filter((pl.col("symbol") == sym) & (pl.col("minute") >= lo_min) & (pl.col("minute") < hi_min))
        r = r.join(_self_rel(mp, sym, t1c), on="minute", how="left")
        out.append(r.select(pl.lit(coin).alias("coin"), "minute", "ratio", "elevated", pl.col("valid").alias("state_ok"),
                            pl.lit(False).alias("proxy_on"), "self_rel"))
    btc = rp.filter(pl.col("symbol") == G.PROXY).select("minute", pl.col("ratio").alias("r_btc"), pl.col("valid").alias("v_btc"))
    proxy_share = {}
    if fb:
        mb = m1.filter(pl.col("symbol") == G.PROXY)
        m_fb = pl.concat([mb.with_columns(pl.lit(s).alias("symbol")) for s in fb])
        rpx = G.replay(m_fb, liq.filter(pl.col("symbol").is_in(fb)), rel, fb)
        grid = np.arange(t0c, t1c, dtype=np.int64)
        for sym in fb:
            coin = sym[:-4]
            has = _has_recent_cluster_capable(liq, sym, grid)
            px = rpx.filter(pl.col("symbol") == sym).select("minute", pl.col("ratio").alias("r_px")).sort("minute")
            g = pl.DataFrame({"minute": grid, "proxy_on": has}).join(px, on="minute", how="left").join(btc, on="minute", how="left")
            g = g.with_columns(pl.when(pl.col("proxy_on")).then(pl.col("r_px")).otherwise(pl.col("r_btc")).alias("ratio"))
            g = g.filter((pl.col("minute") >= lo_min) & (pl.col("minute") < hi_min)).join(sr_btc, on="minute", how="left")
            g = g.with_columns((pl.col("ratio") >= G.THRESHOLD).fill_null(False).alias("elevated"),
                               (pl.col("v_btc").fill_null(False) & pl.col("ratio").is_finite().fill_null(False)).alias("state_ok"))
            proxy_share[coin] = float(g["proxy_on"].mean()) if g.height else None
            out.append(g.select(pl.lit(coin).alias("coin"), "minute", "ratio", "elevated", "state_ok", "proxy_on", "self_rel"))
    st = pl.concat(out).sort(["coin", "minute"])
    meta = {"cache_minutes": [C.iso(t0c * C.MIN), C.iso(t1c * C.MIN)], "liq": info, "liq_prints_by_symbol": {s: int(liq.filter(pl.col("symbol") == s).height) for s in pool + fb},
            "proxy_on_share": proxy_share, "pool_symbols": pool, "fallback_symbols": fb}
    return st, meta


# ============================================================================ venue panel and statistics
def venue_panel(mids: pl.DataFrame, venue: str, states: pl.DataFrame, lo_ms: int, hi_ms: int, *, outcome: bool = True) -> pl.DataFrame:
    """Per coin and 5m bin in [lo_ms, hi_ms) of the venue's mids: y (dropped unless outcome), mu, z_ok, the Bybit state at
    the bin-open minute, ok, day, lam = mu x ratio."""
    parts = []
    for coin in C.COINS:
        d = mids.filter(pl.col("coin") == coin).select("ms", pl.col(venue)).sort("ms")
        if d.height == 0 or not np.isfinite(d[venue].to_numpy()).any():
            continue
        vb = C.venue_bins(d["ms"].to_numpy(), d[venue].to_numpy(), hi_ms, f"{coin}_{venue}")
        if len(vb["bin_ms"]) == 0:
            continue
        b = pl.DataFrame({"coin": [coin] * len(vb["bin_ms"]), "bin_ms": vb["bin_ms"], "y": vb["y"], "mu": vb["mu"], "z_ok": vb["z_ok"]})
        b = b.filter((pl.col("bin_ms") >= lo_ms) & (pl.col("bin_ms") < hi_ms)).with_columns((pl.col("bin_ms") // C.MIN).alias("minute"))
        s = states.filter(pl.col("coin") == coin).select("minute", "ratio", "elevated", "state_ok", "proxy_on", "self_rel")
        b = b.join(s, on="minute", how="left")
        parts.append(b)
    if not parts:
        return pl.DataFrame()
    p = pl.concat(parts)
    p = p.with_columns(
        (pl.col("state_ok").fill_null(False) & pl.col("z_ok") & pl.col("mu").is_finite() & (pl.col("mu") > 0)
         & pl.col("ratio").is_finite().fill_null(False)).alias("ok"),
        pl.col("elevated").fill_null(False),
        (pl.col("bin_ms") // C.DAY).alias("day"),
        (pl.col("mu") * pl.col("ratio")).alias("lam"),
        pl.lit(venue).alias("venue"))
    if not outcome:
        p = p.drop("y")
    return p


def part_rule(p: pl.DataFrame, lo: int, hi: int, seed: int) -> dict:
    """One part: gateaud.d3.part_stats (R_el, day bootstrap, pass / fail_up at gates.THRESHOLD) + delta-method and MH
    companions."""
    from scipy.stats import norm

    from ai_trader.research.gateaud import d3 as GD

    r = GD.part_stats(p, lo, hi, seed=seed)
    q = p.filter((pl.col("bin_ms") >= lo) & (pl.col("bin_ms") < hi) & pl.col("ok"))
    el = q.filter(pl.col("elevated"))
    if el.height:
        ds = el.group_by("day").agg(pl.col("y").sum(), pl.col("mu").sum())
        r["delta"] = C.delta_ratio(ds["y"].to_numpy(), ds["mu"].to_numpy(), 1.0)
    else:
        r["delta"] = {"p_gt": None}
    if q.height:
        strata = (q["coin"] + "_" + (q["bin_ms"] // C.H1 % 24).cast(pl.Utf8)).to_numpy()
        rr, se = C.mh_rr(q["y"].to_numpy() > 0, q["elevated"].to_numpy(), strata)
        r["mh_rr"] = rr
        r["mh_se_ln"] = se
        r["mh_p_gt1"] = float(norm.sf(math.log(rr) / se)) if (se and np.isfinite(rr) and rr > 0) else None
    r["coins"] = int(q["coin"].n_unique()) if q.height else 0
    r["elevated_share"] = float(el.height / q.height) if q.height else None
    if r.get("lb95") is not None and r.get("ub95") is not None and r["lb95"] > 0:
        r["se_ln_from_band"] = (math.log(r["ub95"]) - math.log(r["lb95"])) / (2 * 1.6448536269514722)
    return r


def two_part(p: pl.DataFrame, lo: int, split: int, hi: int, seed: int) -> dict:
    from ai_trader.research.gateaud import d3 as GD

    a, b = part_rule(p, lo, split, seed), part_rule(p, split, hi, seed + 1)
    v = GD.verdict(a, b)
    pa = [x.get("p_le1") for x in (a, b)]
    pd = [x["delta"].get("p_gt") for x in (a, b)]
    return {"A": a, "B": b, "verdict": v, "pass_": bool(a.get("pass") and b.get("pass")), "contra": bool(a.get("fail_up") and b.get("fail_up")),
            "decisive_p": max(x if x is not None else 1.0 for x in pa), "decisive_p_analytic": max(x if x is not None else 1.0 for x in pd)}


def run_window(lo: datetime, split: datetime | None, hi: datetime, venues=(C.D3_VENUE, C.D3_ARM), seed: int = C.SEED,
               warm_days: int = 5) -> dict:
    """The REP-D3SE-XV statistic on [lo, hi) (split None = one part). Tape read from lo - warm_days (venue baseline
    history), Bybit states from the cache."""
    from datetime import timedelta

    mids = read_mids(lo - timedelta(days=warm_days), hi)
    st, meta = bybit_states(C.ms(lo), C.ms(hi))
    out = {"meta": meta, "venues": {}}
    for i, v in enumerate(venues):
        p = venue_panel(mids, v, st, C.ms(lo), C.ms(hi))
        if p.height == 0:
            out["venues"][v] = {"empty": True}
            continue
        if split is None:
            r = part_rule(p, C.ms(lo), C.ms(hi), seed + 10 * i)
            r["verdict"] = "supports" if r.get("pass") else "contradicts" if r.get("fail_up") else "inconclusive"
            out["venues"][v] = r
        else:
            out["venues"][v] = two_part(p, C.ms(lo), C.ms(split), C.ms(hi), seed + 10 * i)
        del p
    return out


def run() -> dict:
    C.gate()
    out = run_window(C.D3_START, C.D3_SPLIT, C.D3_END, venues=(C.D3_VENUE, C.D3_ARM, C.D3_PILOT))
    out["REP-D3SE-XV"] = out["venues"][C.D3_VENUE]
    out["okx_arm"] = out["venues"][C.D3_ARM]
    out["binance_descriptive"] = out["venues"][C.D3_PILOT]
    C.save("res_d3.json", out)
    return out


if __name__ == "__main__":
    r = run()
    x = r["REP-D3SE-XV"]
    keys = ("ratio_el", "lb95", "ub95", "p_le1", "jumps_el", "elevated_bins", "mh_rr", "mh_p_gt1", "coins")
    print(json.dumps(C.jsonable({v: {"verdict": r["venues"][v].get("verdict"), "A": {k: r["venues"][v]["A"].get(k) for k in keys},
                                     "B": {k: r["venues"][v]["B"].get(k) for k in keys}} for v in r["venues"] if "A" in r["venues"][v]}), indent=1))
