"""H-FWDREG-F3B: spot-vs-perp taker divergence predicts the perp in the spot direction, January 2027 onward (forward read
of the H-F3 Part B lead, block FWDREG).

Definitions are UNTESTED-1's H-F3 run (untested1.flow.f3_features / h_f3), reproduced here: flow_1m venue bybit, the 20
Tier-A spot symbols paired with their perps; minute taker delta D = buy - sell notional (missing minutes 0); E = EMA of D
(span 15, carried); z = (E - mean) / sd over the trailing 1,440 minutes of observed E (>= 720, sd > 0). Event at minute m:
|z_spot| > 1.5 and |z_perp| > 1.5 with opposite signs; no event of the same perp in the 60 minutes before. Outcome
z_h = sign(z_spot) (ln mid(m + h) - ln mid(m)) / (sigma1 sqrt h), sigma1 = RMS of 1-minute perp mid log returns over
m-59 .. m (>= 45), h in {5, 15, 30, 60}. Per horizon: events averaged within the UTC hour of m, NW t (lag 1) over the
time-ordered hourly means, Student t(n - 1). Holm over the four horizons.

Forward sample: the first 120 VALID UTC days from 2027-01-01 (valid: >= 10 of the 20 pairs have >= 720 minutes present
on both legs, and the next day's partitions exist). All events with m in [2027-01-01 00:00, end of the 120th valid day).
Features warm up on 2026-12-31 (no outcome is computed there). read() refuses until the 120th valid day is complete.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.fwdreg.f3b status
"""

from __future__ import annotations

import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.fwdreg import common as C

HID = "H-FWDREG-F3B"
SPOT = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "HYPEUSDT", "NEARUSDT", "PEPEUSDT", "ENAUSDT", "DOGEUSDT", "SUIUSDT",
        "TRUMPUSDT", "WLDUSDT", "UNIUSDT", "LINKUSDT", "BNBUSDT", "AAVEUSDT", "LITUSDT", "XAUTUSDT", "BEAMUSDT", "PUMPUSDT"]
PERP_OF = {s: s for s in SPOT} | {"PEPEUSDT": "1000PEPEUSDT", "PUMPUSDT": "PUMPFUNUSDT"}
PERPS = [PERP_OF[s] for s in SPOT]
HORIZONS = (5, 15, 30, 60)
COLS = ["symbol", "event_ts", "buy_notional", "sell_notional", "mid", "known_ts"]
MIN_PAIRS, MIN_MINUTES = 10, 720
BATCH = 5  # pairs per load (memory)

# Published H-F3 numbers by part (data/research/untested1/flow_results.json; report research/reports/untested1_2026-12-29.md).
REPRO_START, REPRO_PART_B, REPRO_END = datetime(2026, 11, 7, tzinfo=UTC), datetime(2026, 12, 3, tzinfo=UTC), datetime(2026, 12, 28, tzinfo=UTC)
PUBLISHED = {
    "A_n_events": 210, "B_n_events": 650,
    "A_h5_mean": 0.038493713096697836, "A_h5_t": 0.36386196290766865, "A_h15_mean": -0.018325207821016893, "A_h15_t": -0.1998728458859544,
    "A_h30_mean": -0.017780630974446814, "A_h30_t": -0.1880781147310286, "A_h60_mean": -0.09572225265607466, "A_h60_t": -0.9654742532028198,
    "B_h5_mean": 0.11989506484633168, "B_h5_t": 1.9633983783913205, "B_h15_mean": 0.11414980884270956, "B_h15_t": 1.8413858984496727,
    "B_h30_mean": 0.07569784311513547, "B_h30_t": 1.5592662017740289, "B_h60_mean": 0.08148781876047788, "B_h60_t": 1.7643270995026834,
}
REPRO_TOL = 1e-6


def f3_features(g: pl.DataFrame) -> pl.DataFrame:
    """Verbatim untested1.flow.f3_features."""
    a = 2 / (15 + 1)
    return g.sort("event_ts").with_columns(
        (pl.col("buy_notional").fill_null(0) - pl.col("sell_notional").fill_null(0)).alias("D")
    ).with_columns(pl.col("D").ewm_mean(alpha=a, adjust=False).alias("E")).with_columns(
        pl.when(pl.col("present")).then(pl.col("E")).otherwise(None).alias("E_obs")
    ).with_columns(
        pl.col("E_obs").shift(1).rolling_mean(1440, min_samples=720).alias("E_mu"),
        pl.col("E_obs").shift(1).rolling_std(1440, min_samples=720).alias("E_sd"),
    ).with_columns(pl.when(pl.col("E_sd") > 0).then((pl.col("E") - pl.col("E_mu")) / pl.col("E_sd")).otherwise(None).alias("z"))


def pair_events(spot_g: pl.DataFrame, perp_g: pl.DataFrame, s: str) -> list[dict]:
    """The h_f3 event loop for one pair (cells omitted: descriptive only in UNTESTED-1)."""
    p = PERP_OF[s]
    a = f3_features(spot_g).select("event_ts", pl.col("z").alias("zs"))
    b = f3_features(perp_g).select("event_ts", pl.col("z").alias("zp"), "mid", "present")
    d = b.join(a, on="event_ts", how="left").sort("event_ts")
    lm = np.log(d["mid"].to_numpy().astype(float))
    r1 = np.r_[np.nan, np.diff(lm)]
    sig1 = pl.Series(r1 ** 2).shift(0).rolling_mean(60, min_samples=45).sqrt().to_numpy()
    zs, zp = d["zs"].to_numpy().astype(float), d["zp"].to_numpy().astype(float)
    flag = (np.abs(zs) > 1.5) & (np.abs(zp) > 1.5) & (np.sign(zs) != np.sign(zp)) & np.isfinite(zs) & np.isfinite(zp)
    last = -10**9
    ts = d["event_ts"].to_list()
    n = len(lm)
    out = []
    for i in np.flatnonzero(flag):
        if i - last <= 60:
            continue
        last = i
        if not (np.isfinite(sig1[i]) and sig1[i] > 0 and np.isfinite(lm[i])):
            continue
        rec = {"symbol": p, "event_ts": ts[i], "sign": float(np.sign(zs[i]))}
        for h in HORIZONS:
            if i + h < n and np.isfinite(lm[i + h]):
                r = lm[i + h] - lm[i]
                rec[f"z{h}"] = np.sign(zs[i]) * r / (sig1[i] * np.sqrt(h))
                rec[f"bp{h}"] = np.sign(zs[i]) * 1e4 * r
            else:
                rec[f"z{h}"] = rec[f"bp{h}"] = np.nan
        out.append(rec)
    return out


def build_events(start: datetime, end: datetime, as_of: datetime) -> pl.DataFrame:
    """All events on the grid [start, end) (the grid start is the warm-up start)."""
    evs: list[dict] = []
    for k in range(0, len(SPOT), BATCH):
        ss = SPOT[k:k + BATCH]
        pp = [PERP_OF[s] for s in ss]
        sp = C.grid(C.read_flow("spot", ss, start, end, as_of, COLS), ss, start, end)
        li = C.grid(C.read_flow("linear", pp, start, end, as_of, COLS), pp, start, end)
        for s in ss:
            evs += pair_events(sp.filter(pl.col("symbol") == s), li.filter(pl.col("symbol") == PERP_OF[s]), s)
        del sp, li
    schema = {"symbol": pl.Utf8, "event_ts": pl.Datetime("us", "UTC"), "sign": pl.Float64} | {f"{p}{h}": pl.Float64 for h in HORIZONS for p in ("z", "bp")}
    if not evs:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(evs, schema=schema).sort("event_ts", "symbol")


def horizon_stats(e: pl.DataFrame) -> dict:
    """Per horizon: hourly-cluster means, NW t (lag 1) (as h_f3)."""
    e = e.with_columns(pl.col("event_ts").dt.truncate("1h").alias("hour"))
    res = {"n_events": e.height}
    for h in HORIZONS:
        c = e.filter(pl.col(f"z{h}").is_not_nan()).group_by("hour").agg(pl.col(f"z{h}").mean(), pl.col(f"bp{h}").mean()).sort("hour")
        t = C.nw_t(c[f"z{h}"].to_numpy(), 1)
        res[f"h{h}"] = {**t, "mean_bp": float(c[f"bp{h}"].mean()) if c.height else float("nan"), "n_hours": c.height}
    return res


def decide(res: dict) -> dict:
    """Holm over the four one-sided p in the registered direction (> 0) and, separately, the opposite direction."""
    hp = C.holm({f"h{h}": res[f"h{h}"]["p_gt"] for h in HORIZONS})
    hn = C.holm({f"h{h}": res[f"h{h}"]["p_lt"] for h in HORIZONS})
    sup = [k for k in hp if res[k]["mean"] > 0 and hp[k] < C.ALPHA]
    con = [k for k in hn if res[k]["mean"] < 0 and hn[k] < C.ALPHA]
    v = "supports" if sup and not con else "contradicts" if con and not sup else "inconclusive"
    return {"verdict": v, "holm_p_gt": hp, "holm_p_lt": hn, "supporting": sup, "contradicting": con}


def valid_days(as_of: datetime, upto: date) -> list[date]:
    """Valid UTC days in [F3B_FROM, upto] (presence only)."""
    out = []
    d = C.F3B_FROM
    while d <= upto:
        nxt = d + timedelta(days=1)
        if not (C.partition_exists(nxt, "spot") and C.partition_exists(nxt, "linear")):
            break
        ms, ml = C.minutes_present(d, "spot", SPOT, as_of), C.minutes_present(d, "linear", PERPS, as_of)
        if sum(ms.get(s, 0) >= MIN_MINUTES and ml.get(PERP_OF[s], 0) >= MIN_MINUTES for s in SPOT) >= MIN_PAIRS:
            out.append(d)
        d = nxt
    return out


def status(as_of: datetime | None = None) -> dict:
    as_of = as_of or datetime.now(UTC)
    v = valid_days(as_of, as_of.date())
    return {"id": HID, "as_of": as_of, "valid_days": len(v), "need": C.N_F3B_DAYS, "last_valid": v[-1] if v else None}


def reproduce(as_of: datetime = C.REPRO_AS_OF) -> dict:
    """H-F3 Parts A and B as published, through this module (pre-registration data; a reproduction, not a result)."""
    e = build_events(REPRO_START, REPRO_END, as_of)
    A, B = horizon_stats(e.filter(pl.col("event_ts") < REPRO_PART_B)), horizon_stats(e.filter(pl.col("event_ts") >= REPRO_PART_B))
    got = {"A_n_events": A["n_events"], "B_n_events": B["n_events"]}
    for part, r in (("A", A), ("B", B)):
        for h in HORIZONS:
            got[f"{part}_h{h}_mean"], got[f"{part}_h{h}_t"] = r[f"h{h}"]["mean"], r[f"h{h}"]["t"]
    return {"got": got, "A": A, "B": B}


def check(rep: dict) -> dict:
    return C.check_repro(HID, rep["got"], PUBLISHED, REPRO_TOL)


def read(as_of: datetime | None = None, today: date | None = None) -> dict:
    today = C.today_utc(today)
    as_of = as_of or datetime.now(UTC)
    days = valid_days(as_of, as_of.date())
    n = C.count_gate(HID, len(days), C.N_F3B_DAYS, today)
    rep = reproduce()
    check(rep)
    used = days[:n]
    start = datetime(C.F3B_FROM.year, C.F3B_FROM.month, C.F3B_FROM.day, tzinfo=UTC)
    end = datetime(used[-1].year, used[-1].month, used[-1].day, tzinfo=UTC) + timedelta(days=1)
    e = build_events(start - timedelta(days=1), end + timedelta(minutes=max(HORIZONS) + 1), as_of)
    e = e.filter((pl.col("event_ts") >= start) & (pl.col("event_ts") < end))
    res = horizon_stats(e)
    dec = decide(res)
    return {"id": HID, "segment": "clean_holdout", **dec, "stats": res, "window": [start, end], "valid_days": n,
            "backstop_read": n < C.N_F3B_DAYS, "reproduction": rep["got"], "as_of": as_of}


if __name__ == "__main__":
    import json

    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    fn = {"status": status, "read": read, "reproduce": lambda: {**reproduce(), "check": check(reproduce())}}[cmd]
    print(json.dumps(C.jsonable(fn()), indent=1, default=str))
