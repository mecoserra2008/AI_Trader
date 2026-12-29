"""REP-GX7-F (OPTREC; forward replication of H-GX-7): the XAUT option delivery price equals the mean of the XAUT index's
1-minute closes 07:30..07:59 UTC, on the GX recorder's new expiries.

H-GX-7 (supports both segments, 176 / 176 within 2 bp, 2026-12-05) used Bybit's public delivery-price endpoint and the
XAUTUSDT index-price klines (scripts/gx_facts.py:127-128). The forward read uses only what the GX recorder wrote
(crates/at-gx): `delivery` (delivery price per expiry, fetched by the recorder after 08:00) and `ref` (the XAUTUSDT linear
perp ticker polled every 2 s; its `index` field is the XAUT index, `srv_ts` Bybit's server time). A minute's close is the
last ref index with srv_ts in [m, m + 60 s); the minute is covered iff that observation is at or after m + 45 s.

An expiry E (08:00 UTC, E >= 2026-12-30) QUALIFIES iff the recorder wrote its delivery price and all 30 minutes
07:30..07:59 of E's date are covered. Read once at the 40th qualifying expiry, or on 2027-03-02 (the recorder stops at
2027-03-01) with whatever qualifies (gate 20). VOID if the user stops the GX recorder before the read (decision 12g).
"""

from __future__ import annotations

import glob
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from . import common as C

FIRST_E = date(2026, 12, 30)              # first expiry after the 2026-12-29 11:09 UTC restart (12-29 08:00 was not recorded)
N_READ = 40
BACKSTOP = datetime(2027, 3, 2, 10, tzinfo=UTC)
MIN_BACKSTOP = 20
BAND_BP = 2.0
SHARE_PASS, SHARE_CONTRA = 0.95, 0.80
MIN_LAST_S = 45.0                         # a minute is covered iff its last index observation is at or after m + 45 s
WINDOW = (7, 30)                          # 07:30 .. 07:59 closes


def _read(table: str, d: date, hours: tuple[str, ...] | None = None) -> pl.DataFrame:
    files = sorted(glob.glob(str(C.GX / table / f"date={d:%Y-%m-%d}" / "*.parquet")))
    if hours is not None:
        files = [f for f in files if f.replace("\\", "/").rsplit("/", 1)[1][:2] in hours]
    if not files:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")


def deliveries(first: date = FIRST_E, last: date | None = None) -> dict[date, float]:
    """Delivery price per expiry date from gx/raw/delivery (all date partitions; one value per expiry)."""
    out: dict[date, float] = {}
    for f in sorted(glob.glob(str(C.GX / "delivery" / "date=*" / "*.parquet"))):
        x = pl.read_parquet(f)
        for r in x.iter_rows(named=True):
            e = datetime.fromtimestamp(r["expiry_ms"] / 1000, tz=UTC)
            if e.hour != 8 or e.minute != 0:
                continue
            d = e.date()
            if d < first or (last is not None and d > last):
                continue
            v = r["delivery_price"]
            if v is not None and math.isfinite(v) and v > 0:
                out.setdefault(d, float(v))
    return out


def minute_closes(ref: pl.DataFrame, d: date) -> dict[int, tuple[float, float]]:
    """minute index (0 = 07:30) -> (close, seconds into the minute of the last observation) for 07:30..07:59 of d."""
    if ref.height == 0:
        return {}
    t0 = int(C.utc(d, *WINDOW).timestamp() * 1000)
    x = ref.filter((pl.col("category") == "linear") & (pl.col("symbol") == "XAUTUSDT") & pl.col("index").is_not_null() &
                   (pl.col("index") > 0) & (pl.col("srv_ts") >= t0) & (pl.col("srv_ts") < t0 + 30 * 60_000))
    x = x.unique(subset=["srv_ts"], keep="last").sort("srv_ts").with_columns(((pl.col("srv_ts") - t0) // 60_000).alias("m"))
    out = {}
    for (m,), g in x.group_by(["m"]):
        last = g.row(g.height - 1, named=True)
        out[int(m)] = (float(last["index"]), (last["srv_ts"] - t0 - int(m) * 60_000) / 1000.0)
    return out


def qualify(closes: dict[int, tuple[float, float]], has_delivery: bool) -> bool:
    return has_delivery and all(m in closes and closes[m][1] >= MIN_LAST_S for m in range(30))


def expiry_row(d: date, deliv: dict[date, float]) -> dict:
    ref = _read("ref", d, hours=("07",))
    cl = minute_closes(ref, d)
    row = {"expiry": d, "has_delivery": d in deliv, "minutes": len(cl), "minutes_covered": sum(1 for v in cl.values() if v[1] >= MIN_LAST_S)}
    row["qualifies"] = qualify(cl, d in deliv)
    return row


def deviation_bp(delivery: float, closes: dict[int, tuple[float, float]]) -> float:
    m = float(np.mean([closes[k][0] for k in range(30)]))
    return 1e4 * abs(math.log(delivery / m))


def statistic(dev_bp: list[float]) -> dict:
    """Share within 2 bp; exact binomial p vs 0.80 (P(X >= k)); Wilson 95 % interval."""
    from scipy.stats import binom

    n = len(dev_bp)
    if n == 0:
        return {"n": 0}
    k = int(sum(1 for v in dev_bp if v <= BAND_BP))
    s = k / n
    z = 1.959963984540054
    den = 1 + z * z / n
    c = (s + z * z / (2 * n)) / den
    h = z * math.sqrt(s * (1 - s) / n + z * z / (4 * n * n)) / den
    p = float(binom.sf(k - 1, n, SHARE_CONTRA))
    return {"n": n, "k": k, "share": s, "wilson_lo": c - h, "wilson_hi": c + h, "p_exact_vs_0.80": p,
            "max_bp": float(max(dev_bp)), "mean_bp": float(np.mean(dev_bp))}


def verdict(st: dict, gate: int) -> str:
    if st.get("n", 0) < gate:
        return "inconclusive"
    if st["share"] >= SHARE_PASS and st["p_exact_vs_0.80"] < 0.05:
        return "supports"
    if st["share"] < SHARE_CONTRA:
        return "contradicts"
    return "inconclusive"


def scan(now: datetime | None = None) -> list[dict]:
    now = now or datetime.now(UTC)
    deliv = deliveries()
    rows, d = [], FIRST_E
    while C.utc(d, 8, 30) <= now:
        rows.append(expiry_row(d, deliv))
        d += timedelta(days=1)
    return rows


def read(now: datetime | None = None, recorder_stopped_by_user: bool = False) -> dict:
    """The registered read (refuses before 40 qualifying expiries unless at the backstop; RB-1)."""
    now = now or datetime.now(UTC)
    if not (C.exists("premise_D-OPTREC-P.json") and C.load("premise_D-OPTREC-P.json").get("all_passed")):
        raise RuntimeError("RB-1: premise D-OPTREC-P missing or not passed")
    if recorder_stopped_by_user:
        res = {"verdict": "inconclusive", "run": False, "void": "the user stopped the GX recorder before the read (decision 12g)"}
        C.save("gx7_read.json", res)
        return res
    rows = scan(now)
    q = [r for r in rows if r["qualifies"]]
    if len(q) < N_READ and now < BACKSTOP:
        raise RuntimeError(f"REP-GX7-F read refused: {len(q)} qualifying expiries < {N_READ} before {BACKSTOP.isoformat()}")
    q = q[:N_READ]
    deliv = deliveries()
    devs = []
    for r in q:
        cl = minute_closes(_read("ref", r["expiry"], hours=("07",)), r["expiry"])
        devs.append(deviation_bp(deliv[r["expiry"]], cl))
    st = statistic(devs)
    gate = N_READ if len(q) >= N_READ else MIN_BACKSTOP
    res = {"expiries_seen": len(rows), "qualifying": len(q), "gate": gate, **st, "verdict": verdict(st, gate),
           "expiries": [str(r["expiry"]) for r in q], "dev_bp": devs}
    C.save("gx7_read.json", res)
    return res
