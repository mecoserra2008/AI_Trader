"""P2REREAD (block P2REREAD, registered c67950b): forward re-read of H-O6F-P2 on the 2027 FOMC dates.

Same statistic and code path as H-O6F-P2: per (coin, event D) z_pre = o6fomc.perp.rec(P, D, off)["z_pre"], event-date unit =
o6fomc.analyse.pool (mean over BTC / ETH with a finite z), statistics = o6fomc.analyse.seg_stats (mean, NW HAC lag 1 t,
one-sided p from the normal CDF as in O6FOMC, Student-t location). Perp opens = the OPTX splice (Deribit perpetual 1 h until
the first Bybit 1 h bar, Bybit after), read point in time with Lake.read_asof(as_of).

    reread(as_of)                 the registered read; refuses to run before READ_AT (2027-12-31 00:00 UTC)
    reread(as_of, dry_run=True)   pipeline check on PAST (pre-2027) dates only; never computes a 2027 statistic

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.o6fomc.p2_reread --dry-run

The reader records H-P2RR-1 / H-P2RR-2 (segment clean_holdout) with ai_trader.research.hypotheses.record. Research only.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from ai_trader.research.o6fomc import analyse as A
from ai_trader.research.o6fomc import events as EV
from ai_trader.research.o6fomc import perp as PERP

READ_AT = datetime(2027, 12, 31, tzinfo=UTC)
YEAR = 2027
# frozen at registration (statement hour, UTC; 14:00 ET)
DATES_2027 = ((date(2027, 1, 27), 19), (date(2027, 3, 17), 18), (date(2027, 4, 28), 18), (date(2027, 6, 9), 18),
              (date(2027, 7, 28), 18), (date(2027, 9, 15), 18), (date(2027, 10, 27), 18), (date(2027, 11, 17), 19))
REF = (date(2024, 1, 1), EV.CUT)          # 2024-26H1 reference window of the decay alternative
Z_REF = 0.0323                            # registered pooled mean over the 20 reference dates
RECORDED_IS_MEAN = 0.2789380060203383     # H-O6F-P2 llm_in_sample row (2026-12-27)
COINS = A.COINS
VENUE_SYM = {"bybit": {"BTC": "BTCUSDT", "ETH": "ETHUSDT"}, "deribit": {"BTC": "BTC-PERPETUAL", "ETH": "ETH-PERPETUAL"}}
ALPHA = 0.05
MIN_N = 5


def _utc(t: datetime) -> datetime:
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


def _ms(t: datetime) -> int:
    return int(_utc(t).timestamp() * 1000)


def make_perp(ms, op) -> PERP.Perp:
    P = PERP.Perp.__new__(PERP.Perp)
    P.ms, P.op = np.asarray(ms, np.int64), np.asarray(op, float)
    return P


def truncate(P: PERP.Perp, as_of: datetime) -> PERP.Perp:
    keep = P.ms <= _ms(as_of)
    return make_perp(P.ms[keep], P.op[keep])


def lake_perp(coin: str, as_of: datetime, L=None) -> PERP.Perp:
    """Hourly opens knowable at as_of: Deribit perpetual before the first Bybit 1 h bar, Bybit after (OPTX splice)."""
    if L is None:
        from ai_trader.storage.lake import Lake

        L = Lake()

    def bars(venue: str) -> pl.DataFrame:
        b = L.read_asof("bars", _utc(as_of), symbols=[VENUE_SYM[venue][coin]],
                        filters={"venue": venue, "price_type": "last", "freq": "1h"}, columns=["event_ts", "open"])
        b = b.sort("event_ts").unique("event_ts", keep="last").sort("event_ts")
        return b.select(pl.col("event_ts").dt.epoch("ms").alias("ms"), pl.col("open").cast(pl.Float64))

    by, de = bars("bybit"), bars("deribit")
    t_split = int(by["ms"].min())
    h = pl.concat([de.filter(pl.col("ms") < t_split), by]).sort("ms")
    return truncate(make_perp(h["ms"].to_numpy(), h["open"].to_numpy()), as_of)


def frozen_schedule(path=EV.EVENTS) -> tuple[list[tuple[date, int]], list[str]]:
    """Registered 2027 dates still scheduled at their registered hour in the events file; dropped dates (moved / cancelled)."""
    sched, _ = EV.schedule(path)
    got = {(d, s) for d, s in sched if d.year == YEAR}
    want = [(d, EV.ms_of(d, h)) for d, h in DATES_2027]
    return [x for x in want if x in got], [str(d) for d, s in want if (d, s) not in got]


def z_pre(perps: dict[str, PERP.Perp], sched: list[tuple[date, int]]) -> dict[str, dict[date, float]]:
    return {c: {D: PERP.rec(P, D, s - EV.ms_of(D))["z_pre"] for D, s in sched} for c, P in perps.items()}


def _vals(series: dict[date, float]) -> np.ndarray:
    return np.array([series[k] for k in sorted(series) if np.isfinite(series[k])], float)


def verdict_primary(st: dict) -> str:
    n, m = st.get("n", 0), st.get("mean", float("nan"))
    if n < MIN_N or not np.isfinite(m):
        return "inconclusive"
    if m > 0 and st["p"] < ALPHA and np.isfinite(st.get("tloc_loc", np.nan)) and st["tloc_loc"] > 0:
        return "supports"
    if m < 0 and st["p_neg"] < ALPHA:
        return "contradicts"
    return "inconclusive"


def decay_test(v27: np.ndarray, vref: np.ndarray, z_ref: float = Z_REF) -> dict:
    """H-P2RR-2: d = mean_2027 - z_ref; Welch one-sided p for d > 0 (2027 dates vs the reference dates)."""
    from scipy import stats as sps

    if len(v27) == 0:
        return {"d": float("nan"), "p_welch": float("nan"), "verdict": "inconclusive"}
    d = float(v27.mean() - z_ref)
    p = float(sps.ttest_ind(v27, vref, equal_var=False, alternative="greater").pvalue) if len(v27) > 1 and len(vref) > 1 else float("nan")
    v = "supports" if d <= 0 else ("contradicts" if np.isfinite(p) and p < ALPHA else "inconclusive")
    return {"d": d, "p_welch": p, "verdict": v}


def reread(as_of: datetime, *, dry_run: bool = False, perps: dict[str, PERP.Perp] | None = None, events_path=EV.EVENTS,
           L=None) -> dict:
    as_of = _utc(as_of)
    if not dry_run and as_of < READ_AT:
        raise RuntimeError(f"P2REREAD: the registered read is on/after {READ_AT.isoformat()}; use dry_run=True before that")
    perps = {c: (lake_perp(c, as_of, L) if perps is None else truncate(perps[c], as_of)) for c in COINS}
    sched_all, _ = EV.schedule(events_path)
    past = [(d, s) for d, s in sched_all if d.year < YEAR and s <= _ms(as_of)]
    ref_sched = [(d, s) for d, s in past if REF[0] <= d < REF[1]]
    ref = A.pool(z_pre(perps, ref_sched))
    ref_st = A.seg_stats(ref)["IS"]
    out = {"as_of": as_of.isoformat(), "ref": {"window": [str(REF[0]), str(REF[1])], "registered_z_ref": Z_REF, **ref_st},
           "last_bar": {c: (datetime.fromtimestamp(P.ms[-1] / 1000, UTC).isoformat() if len(P.ms) else None) for c, P in perps.items()}}
    if dry_run:
        pooled = A.pool(z_pre(perps, past))                      # pre-2027 dates only: no 2027 value is ever computed here
        st = A.seg_stats(pooled)
        sched27, dropped = frozen_schedule(events_path)
        out.update({"mode": "dry_run", "past_IS": st["IS"], "past_HO": st["HO"],
                    "recorded_IS_mean": RECORDED_IS_MEAN, "IS_mean_diff": st["IS"]["mean"] - RECORDED_IS_MEAN,
                    "z_ref_diff": ref_st["mean"] - Z_REF if ref_st["n"] else float("nan"),
                    "schedule_2027": [str(d) for d, _ in sched27], "schedule_2027_dropped": dropped})
        return out
    sched, dropped = frozen_schedule(events_path)
    sched = [(d, s) for d, s in sched if s <= _ms(as_of)]
    per_coin = z_pre(perps, sched)
    pooled = A.pool(per_coin)
    st = A.seg_stats(pooled)["HO"]
    out.update({"mode": "read", "dates": [str(d) for d, _ in sched], "dropped": dropped,
                "z_by_date": {str(d): v for d, v in sorted(pooled.items())},
                "per_coin": {c: A.seg_stats(per_coin[c])["HO"] for c in COINS},
                "H-P2RR-1": {**st, "verdict": verdict_primary(st)},
                "H-P2RR-2": decay_test(_vals(pooled), _vals(ref))})
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, float | np.floating):
        return float(o) if np.isfinite(o) else None
    return o


if __name__ == "__main__":
    dry = "--dry-run" in sys.argv
    print(json.dumps(_clean(reread(datetime.now(UTC), dry_run=dry)), indent=1))
