"""H-AUD-LQ3-DECAY: how fast does the challenge card's LQ3 liquidation map go stale?

REP-LQ4F's event-minus-placebo d (research/readaud/lq4f.py), applied to the LQ3 map as the challenge card prints it, by the
map's age. For each LQ3 map (site, as_of 2026-11-29 06:00 = Part A; site_lq3, as_of 2026-12-09 15:00 = Part B) and each of
its symbols with flow_1m, every UTC hour h with age = h - as_of in [0, 20] days:
  - the card replay: the live desk.challenge.lq_card(map, price = the hour's open, bars since the map's as_of and before h)
    gives the printed clusters (nearest significant and largest within 10 %, per side; bins swept since as_of dropped);
  - long event iff a printed long cluster p < open and the hour's low <= p + bin / 2; short iff p > open and high >= p - bin / 2;
    excursion ln(open / low) or ln(high / open); rows with excursion < 0.001 dropped (LQ4F);
  - eligible iff all 60 minutes of the hour are covered (COVERAGE RULE); Y = ln(1 + same-side deduplicated USD / 1000);
  - placebo: same map, symbol, side and age bucket, a non-event eligible hour nearest in ln excursion (caliper 0.25), with
    replacement; d = Y_event - Y_placebo.
Hourly paths: minute high / low / close from flow_1m (open = the previous minute's close, else the first close); the swept
range since the map's as_of also takes lake 1h bars where the lake has them (complete through collector downtime).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D

HOURS = "decay_hours.parquet"
MAX_AGE_D = 20.0
YOUNG = (0.0, 3.0)
OLD = (7.0, 20.0)
CALIPER = 0.25
MIN_EXC = 0.001
PARTS = {"A": "site", "B": "site_lq3"}   # descriptive per-map values; the verdict pools both maps (premise: map A's
                                           # young bucket has 2 covered days, too few for a day-cluster test on its own)


def bucket(age_d: float) -> str:
    if YOUNG[0] <= age_d < YOUNG[1]:
        return "young"
    if OLD[0] <= age_d <= OLD[1]:
        return "old"
    return "mid"


def hourly_from_flow(fm: pl.DataFrame, cov_min: np.ndarray) -> pl.DataFrame:
    """Hourly open / high / low / close and the covered-minute count from flow_1m minutes."""
    f = fm.with_columns(pl.col("close").shift(1).alias("prev"))
    f = f.with_columns((pl.col("minute") * C.MIN // C.H1 * C.H1).alias("h"),
                       pl.col("minute").is_in(cov_min.tolist()).alias("cov"))
    return (f.group_by("h", maintain_order=True)
            .agg(pl.col("prev").first().alias("prev0"), pl.col("close").drop_nulls().first().alias("c0"),
                 pl.col("high").max(), pl.col("low").min(), pl.col("close").drop_nulls().last().alias("close"),
                 pl.col("cov").sum().alias("ncov"), pl.len().alias("nrow"))
            .with_columns(pl.coalesce("prev0", "c0").alias("open")).drop("prev0", "c0").sort("h"))


def map_hours(name: str, mp: dict, sym: str, hb: pl.DataFrame, lake1h: pl.DataFrame | None) -> list[dict]:
    """Rows (hour, side, event, exc, age) for one symbol and map from the live lq_card replay."""
    from ai_trader.desk.challenge import lq_card

    t_map = int(mp["as_of"])
    m = mp["symbols"][sym]
    bw = float(m["bin"])
    # swept-range source: flow hours, overridden by lake 1h bars where present
    sw = hb.select(pl.col("h").alias("t"), "high", "low").drop_nulls()
    if lake1h is not None and lake1h.height:
        lk = lake1h.select("t", "high", "low")
        sw = pl.concat([sw.filter(~pl.col("t").is_in(lk["t"].to_list())), lk]).sort("t")
    sw = sw.filter(pl.col("t") >= t_map)
    st, shi, slo = sw["t"].to_numpy().astype(np.int64), sw["high"].to_numpy(), sw["low"].to_numpy()
    rows = []
    hb = hb.filter((pl.col("h") >= t_map) & (pl.col("h") <= t_map + int(MAX_AGE_D * C.DAY)) & (pl.col("h") < C.AS_OF - C.H1))
    for h, o, hi, lo, ncov in zip(hb["h"].to_list(), hb["open"].to_list(), hb["high"].to_list(), hb["low"].to_list(),
                                  hb["ncov"].to_list(), strict=True):
        if o is None or hi is None or lo is None or not (o > 0 and lo > 0) or ncov < 60:
            continue
        j = np.searchsorted(st, h)
        since = pl.DataFrame({"event_ts": pl.from_epoch(pl.Series(st[:j]), time_unit="ms").dt.replace_time_zone("UTC"),
                              "high": shi[:j], "low": slo[:j]})
        card = lq_card(m, float(o), since, None)
        longs = [card["long_liq_below"][k]["price"] for k in ("nearest", "largest_10pct") if card["long_liq_below"].get(k)]
        shorts = [card["short_liq_above"][k]["price"] for k in ("nearest", "largest_10pct") if card["short_liq_above"].get(k)]
        age = (h - t_map) / C.DAY
        rows.append({"map": name, "symbol": sym, "h": int(h), "side": "long", "age_d": age,
                     "event": any(p < o and lo <= p + bw / 2 for p in longs), "exc": math.log(o / lo), "n_printed": len(longs)})
        rows.append({"map": name, "symbol": sym, "h": int(h), "side": "short", "age_d": age,
                     "event": any(p > o and hi >= p - bw / 2 for p in shorts), "exc": math.log(hi / o), "n_printed": len(shorts)})
    return rows


def build_hours(force: bool = False) -> pl.DataFrame:
    p = C.OUT / HOURS
    if p.is_file() and not force:
        return pl.read_parquet(p)
    M = D.lq3_maps()
    hours = D.covered_hours()
    fsyms = set(D.flow_symbols())
    syms = sorted((set(M["site"]["symbols"]) | set(M["site_lq3"]["symbols"])) & fsyms)
    l1 = D.bars("1h", syms, start_ms=min(v["as_of"] for v in M.values()))
    rows = []
    for s in syms:
        fm = D.flow_minutes(s)
        hb = hourly_from_flow(fm, D.covered_minutes(fm, hours))
        lk = l1.filter(pl.col("symbol") == s)
        for name, mp in M.items():
            if s in mp["symbols"]:
                rows += map_hours(name, mp, s, hb, lk)
        C.log("decay hours", s, len(rows))
    df = pl.DataFrame(rows).with_columns(pl.col("age_d").map_elements(bucket, return_dtype=pl.Utf8).alias("bucket"),
                                         (pl.col("h") // C.DAY).alias("day"))
    df = df.filter(pl.col("exc") >= MIN_EXC)
    df.write_parquet(C.out(HOURS))
    return df


def attach_y(df: pl.DataFrame, liq: pl.DataFrame | None = None) -> pl.DataFrame:
    liq = D.liq_prints() if liq is None else liq
    y = (liq.with_columns((pl.col("ts") // C.H1 * C.H1).alias("h")).group_by(["symbol", "h", "side"]).agg(pl.col("usd").sum()))
    return (df.join(y, on=["symbol", "h", "side"], how="left").with_columns(pl.col("usd").fill_null(0.0))
              .with_columns((pl.col("usd") / 1000).log1p().alias("Y"), pl.col("exc").log().alias("le")))


def match(df: pl.DataFrame) -> pl.DataFrame:
    """Placebo match within (map, symbol, side, bucket): d per matched event."""
    out = []
    for (mp, sym, side, bk), g in df.group_by(["map", "symbol", "side", "bucket"]):
        ev, pc = g.filter(pl.col("event")), g.filter(~pl.col("event"))
        if ev.height == 0 or pc.height == 0:
            continue
        pe, py = pc["le"].to_numpy(), pc["Y"].to_numpy()
        for le, Y, h, day, age in zip(ev["le"].to_list(), ev["Y"].to_list(), ev["h"].to_list(), ev["day"].to_list(), ev["age_d"].to_list(), strict=True):
            j = int(np.argmin(np.abs(pe - le)))
            if abs(pe[j] - le) > CALIPER:
                continue
            out.append({"map": mp, "symbol": sym, "side": side, "bucket": bk, "h": h, "day": day, "age_d": age, "d": float(Y - py[j]),
                        "dist": float(abs(pe[j] - le))})
    return pl.DataFrame(out, infer_schema_length=None)


def decay_stats(d: np.ndarray, bk: np.ndarray, day: np.ndarray, B: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """POOLED over both maps (the registered verdict): T = mean d(old) - 0.5 mean d(young). UTC-day cluster bootstrap that
    resamples days jointly (a day can hold young events of one map and old events of the other). Pass iff ub95(T) < 0 and
    mean d(young) > 0; fail iff lb95(T) > 0; p = share of draws >= 0 (floor 1 / 2001). Needs >= 10 matched events and
    >= 3 days in each bucket, else inconclusive. Analytic: T over its linearised day-cluster SE, p = P(Z < z)."""
    d, bk, day = np.asarray(d, float), np.asarray(bk), np.asarray(day)
    yo, ol = bk == "young", bk == "old"
    ny, no = int(yo.sum()), int(ol.sum())
    dy_, do_ = len(np.unique(day[yo])), len(np.unique(day[ol]))
    base = {"n_young": ny, "n_old": no, "days_young": dy_, "days_old": do_}
    if ny < 10 or no < 10 or dy_ < 3 or do_ < 3:
        return {**base, "T": None, "pass": False, "fail": False, "p": 1.0, "analytic": {"p": None},
                "note": "fewer than 10 matched events or 3 days in a bucket"}
    ug, inv = np.unique(day, return_inverse=True)
    G = len(ug)
    sy = np.bincount(inv, weights=np.where(yo, d, 0.0), minlength=G)
    cy = np.bincount(inv, weights=yo.astype(float), minlength=G)
    so = np.bincount(inv, weights=np.where(ol, d, 0.0), minlength=G)
    co = np.bincount(inv, weights=ol.astype(float), minlength=G)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(B)]).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        T = (W @ so) / (W @ co) - 0.5 * (W @ sy) / (W @ cy)
    lb, ub = C.q05_q95(T)
    my, mo = float(sy.sum() / cy.sum()), float(so.sum() / co.sum())
    t0 = mo - 0.5 * my
    infl = (so - mo * co) / co.sum() - 0.5 * (sy - my * cy) / cy.sum()
    se = math.sqrt(float(infl @ infl) * G / max(G - 1, 1))
    z = t0 / se if se > 0 else None
    return {**base, "days": G, "mean_d_young": my, "mean_d_old": mo, "ratio_old_young": (mo / my) if my else None, "T": t0,
            "lb95": lb, "ub95": ub, "p": C.p_ge(T, 0.0), "pass": bool(ub is not None and ub < 0 and my > 0),
            "fail": bool(lb is not None and lb > 0), "analytic": {"se": se, "z": z, "p": (1.0 - C.norm_sf(z)) if z is not None else None}}


def map_as_of_iso() -> dict:
    return {k: datetime.fromtimestamp(v["as_of"] / 1000, UTC).isoformat() for k, v in D.lq3_maps().items()}
