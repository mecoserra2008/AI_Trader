"""FOMCW (block FOMCW, registered 50c73bc): forward re-read of the FUT-TAIL FOMC-week lead on Book v1c in 2027.

The statistic is FUT-TAIL's, frozen (research/hypotheses_pending/FOMCW.yaml):

- week      Monday..Sunday UTC calendar week, sum of the 7 daily book returns, complete weeks only (sqzh.common.weekly);
- bad week  week value <= THR = -0.012793194730999841, the IS bottom decile of weekly v1c 2021-2026H1 (sqzh.common.bad_weeks,
            FUT-TAIL label L-V1C), never re-estimated;
- FOMC week [Monday, Monday + 7 d) contains a scheduled FOMC statement (futtail.stage0.event_counts rule, FOMC only);
- test      one-sided Fisher exact (alternative 'greater') of P(bad | FOMC week) > P(bad | other week).

Forward series: data/research/bookv1/forward/book_marks_v1c.jsonl, field v1c_raw (the H-BOOKV1-Fc series), first row per day,
rows first seen at or before as_of only.

    reread(as_of)                 the registered read (H-FOMCW-1); refuses to run before READ_AT (2027-12-31 00:00 UTC)
    reread(as_of, dry_run=True)   pipeline check on the llm_in_sample weeks only: reproduces FUT-TAIL's 9/44 vs 20/242 table
                                  and THR from book_daily_v1c.parquet; never reads or computes a 2027 value
    record(out)                   appends the H-FOMCW-1 clean_holdout row (read mode only)

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.futtail.fomcw_reread --dry-run
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.futtail.fomcw_reread [--record]    # on/after 2027-12-31

Research only: reads files, writes nothing except the results row when record() is called. Nothing trades from it (D-FOMCW-R).
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.sqzh import common as SQ

ROOT = Path(__file__).resolve().parents[4]
MARKS = ROOT / "data" / "research" / "bookv1" / "forward" / "book_marks_v1c.jsonl"
V1C_DAILY = ROOT / "data" / "research" / "bookv1" / "book_daily_v1c.parquet"
EVENTS = ROOT / "data" / "research" / "news" / "events" / "events.parquet"

READ_AT = datetime(2027, 12, 31, tzinfo=UTC)
YEAR = 2027
THR = -0.012793194730999841                                    # frozen FUT-TAIL L-V1C threshold (IS bottom decile)
WEEKS = pd.date_range("2026-12-28", "2027-12-20", freq="W-MON")  # the 52 frozen 2027 weeks (Mondays)
FOMC_2027 = (date(2027, 1, 27), date(2027, 3, 17), date(2027, 4, 28), date(2027, 6, 9), date(2027, 7, 28), date(2027, 9, 15),
             date(2027, 10, 27), date(2027, 11, 17))           # frozen scheduled statements (all Wednesdays)
FUT_STREAM = "TRENDSR|FUT|V11_trendonly"
ALPHA = 0.05
MIN_FOMC, MIN_OTHER = 6, 30
# the FUT-TAIL reproduction target (D-FUTTAIL-3, L-V1C_fomc_2017; llm_in_sample weeks only)
IS_FROM = pd.Timestamp("2017-01-30")
IS_TABLE = [[9, 35], [20, 222]]
IS_P_TWO_SIDED = 0.025547328393181475


def _utc(t: datetime) -> datetime:
    return t.replace(tzinfo=UTC) if t.tzinfo is None else t.astimezone(UTC)


# ---------------------------------------------------------------------------------------------------- pure pieces
def monday_of(d) -> pd.Timestamp:
    return SQ.week_start(pd.DatetimeIndex([pd.Timestamp(d)]))[0]


def flag_weeks(mondays: pd.DatetimeIndex, statements: pd.DatetimeIndex) -> np.ndarray:
    """True where [Monday, Monday + 7 d) contains a statement (naive UTC timestamps)."""
    st = np.sort(pd.DatetimeIndex(statements).to_numpy())
    m = pd.DatetimeIndex(mondays).to_numpy()
    lo = np.searchsorted(st, m, "left")
    hi = np.searchsorted(st, m + np.timedelta64(7, "D"), "left")
    return hi > lo


def table(bad: np.ndarray, flag: np.ndarray) -> list[list[int]]:
    bad, flag = np.asarray(bad, bool), np.asarray(flag, bool)
    return [[int((flag & bad).sum()), int((flag & ~bad).sum())], [int((~flag & bad).sum()), int((~flag & ~bad).sum())]]


def fisher(tab: list[list[int]]) -> dict:
    """Rates, odds ratio (Haldane +0.5 when a cell is 0) and the one-sided Fisher p values of a [[bF, nbF], [bO, nbO]] table."""
    from scipy.stats import fisher_exact

    (a, b), (c, d) = tab
    nF, nO = a + b, c + d
    cells = (a, b, c, d)
    h = 0.5 if min(cells) == 0 else 0.0
    orr = ((a + h) * (d + h)) / ((b + h) * (c + h)) if (b + h) * (c + h) > 0 else math.inf
    return {"table": tab, "n_fomc": nF, "n_other": nO, "p_bad_fomc": a / nF if nF else math.nan,
            "p_bad_other": c / nO if nO else math.nan, "odds_ratio": float(orr), "haldane": bool(h),
            "p_greater": float(fisher_exact(tab, alternative="greater")[1]) if nF and nO else math.nan,
            "p_less": float(fisher_exact(tab, alternative="less")[1]) if nF and nO else math.nan,
            "p_two_sided": float(fisher_exact(tab)[1]) if nF and nO else math.nan}


def verdict(st: dict) -> str:
    """H-FOMCW-1 success rule (coverage, then the one-sided Fisher test in the registered direction)."""
    if st["n_fomc"] < MIN_FOMC or st["n_other"] < MIN_OTHER:
        return "inconclusive"
    pf, po = st["p_bad_fomc"], st["p_bad_other"]
    if pf > po and st["p_greater"] < ALPHA:
        return "supports"
    if pf < po and st["p_less"] < ALPHA:
        return "contradicts"
    return "inconclusive"


def label(note_verdict: str, st: dict) -> str:
    if note_verdict != "inconclusive":
        return note_verdict
    if st["n_fomc"] < MIN_FOMC or st["n_other"] < MIN_OTHER:
        return "inconclusive (coverage)"
    if not (st["p_bad_fomc"] > st["p_bad_other"]):
        return "inconclusive, no sign of the lead"
    return "inconclusive (right sign, not significant)"


# ---------------------------------------------------------------------------------------------------- loaders
def fomc_events(path=EVENTS) -> pd.DataFrame:
    e = pd.read_parquet(path)
    e = e[e["kind"] == "fomc"].copy()
    e["s"] = pd.to_datetime(e["scheduled_ts"], utc=True).dt.tz_localize(None)
    e["k"] = pd.to_datetime(e["schedule_known_ts"], utc=True).dt.tz_localize(None)
    return e[["s", "k"]].sort_values("s").reset_index(drop=True)


def is_fomc_flags(mondays: pd.DatetimeIndex, ev: pd.DataFrame) -> np.ndarray:
    """FUT-TAIL rule (stage0.event_counts, FOMC only): a statement in [m, m + 7 d) whose schedule was known by Monday m."""
    out = np.zeros(len(mondays), bool)
    for i, m in enumerate(pd.DatetimeIndex(mondays)):
        w = ev[(ev["s"] >= m) & (ev["s"] < m + pd.Timedelta(days=7)) & (ev["k"] <= m)]
        out[i] = len(w) > 0
    return out


def schedule_2027(path=EVENTS) -> tuple[list[date], list[date], list[date]]:
    """(frozen dates still scheduled, frozen dates dropped = moved / cancelled, 2027 scheduled dates not in the frozen list)."""
    got = {ts.date() for ts in fomc_events(path)["s"] if ts.year == YEAR}
    kept = [d for d in FOMC_2027 if d in got]
    dropped = [d for d in FOMC_2027 if d not in got]
    extra = sorted(d for d in got if d not in FOMC_2027)
    return kept, dropped, extra


def load_marks(as_of: datetime, path=MARKS) -> pd.DataFrame:
    """v1c forward rows first seen at or before as_of (first row per day), indexed by book day."""
    as_of = _utc(as_of)
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            fs = r.get("first_seen")
            if fs is not None and _utc(datetime.fromisoformat(fs)) > as_of:
                continue
            day = pd.Timestamp(r["day"])
            if day > pd.Timestamp(as_of.date()):
                continue
            rows.append({"day": day, "v1c_raw": float(r["v1c_raw"]), "fut_missing": FUT_STREAM in (r.get("missing") or [])})
    if not rows:
        return pd.DataFrame(columns=["v1c_raw", "fut_missing"], index=pd.DatetimeIndex([], name="day"))
    df = pd.DataFrame(rows).drop_duplicates("day", keep="first").set_index("day").sort_index()
    return df


# ---------------------------------------------------------------------------------------------------- dry run
def pipeline_check(v1c_path=V1C_DAILY, events_path=EVENTS, marks_path=MARKS, expected_table=None, expected_thr: float = THR,
            expected_p: float | None = IS_P_TWO_SIDED) -> dict:
    """Pipeline check on llm_in_sample weeks only. No 2027 value is read: marks rows are cut at 2026-12-31 before use."""
    expected_table = IS_TABLE if expected_table is None else expected_table
    v1c = pd.read_parquet(v1c_path)["v1c"]
    v1c = v1c.loc[: pd.Timestamp("2026-12-31")]
    w, thr = SQ.bad_weeks(v1c)
    ev = fomc_events(events_path)
    ev_past = ev[ev["s"] < pd.Timestamp(f"{YEAR}-01-01")]
    iw = w[(w["seg"] == "IS") & (w.index >= IS_FROM)]
    flags = is_fomc_flags(iw.index, ev_past)
    bad_rule = (iw["v1c"] <= THR).to_numpy()                   # the frozen threshold, as the read applies it
    tab = table(iw["bad"].to_numpy(), flags)
    st = fisher(tab)
    kept, dropped, extra = schedule_2027(events_path)
    f27 = flag_weeks(WEEKS, pd.DatetimeIndex([pd.Timestamp(d) for d in FOMC_2027]))
    m26 = load_marks(datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC), marks_path)
    m26 = m26.loc[: pd.Timestamp("2026-12-31")]
    out = {"mode": "dry_run", "is_weeks": int(len(iw)), "is_first_week": str(iw.index.min().date()) if len(iw) else None,
           "is_last_week": str(iw.index.max().date()) if len(iw) else None,
           "thr": thr, "thr_diff": thr - expected_thr, "thr_ok": bool(abs(thr - expected_thr) < 1e-12),
           "frozen_thr_labels_identical": bool((bad_rule == iw["bad"].to_numpy()).all()),
           "is_table": tab, "is_table_ok": tab == expected_table, "is_rates": [st["p_bad_fomc"], st["p_bad_other"]],
           "is_odds_ratio": st["odds_ratio"], "is_p_two_sided": st["p_two_sided"],
           "is_p_ok": (expected_p is None) or bool(abs(st["p_two_sided"] - expected_p) < 1e-9),
           "schedule_2027_kept": [str(d) for d in kept], "schedule_2027_dropped": [str(d) for d in dropped],
           "schedule_2027_extra": [str(d) for d in extra],
           "weeks_2027": int(len(WEEKS)), "fomc_weeks_2027": [str(m.date()) for m in WEEKS[f27]],
           "marks_file_exists": bool(Path(marks_path).exists()), "marks_rows_2026": int(len(m26))}
    out["all_ok"] = bool(out["thr_ok"] and out["is_table_ok"] and out["is_p_ok"] and out["frozen_thr_labels_identical"]
                         and len(WEEKS) == 52 and int(f27.sum()) == 8)
    return out


# ---------------------------------------------------------------------------------------------------- the read
def reread(as_of: datetime, *, dry_run: bool = False, marks_path=MARKS, events_path=EVENTS, v1c_path=V1C_DAILY) -> dict:
    as_of = _utc(as_of)
    if dry_run:
        return {"as_of": as_of.isoformat(), **pipeline_check(v1c_path, events_path, marks_path)}
    if as_of < READ_AT:
        raise RuntimeError(f"FOMCW: the registered read is on/after {READ_AT.isoformat()}; use dry_run=True before that")
    kept, dropped, extra = schedule_2027(events_path)
    marks = load_marks(as_of, marks_path)
    lo, hi = WEEKS[0], WEEKS[-1] + pd.Timedelta(days=6)
    d = marks.loc[lo:hi]
    if len(d):
        full = pd.date_range(lo, hi, freq="D")
        present = pd.Series(1, index=d.index).reindex(full).fillna(0)
        n_days = present.groupby(SQ.week_start(full)).sum()
        wk = d["v1c_raw"].groupby(SQ.week_start(d.index)).sum().reindex(WEEKS)
        fut_miss = d["fut_missing"].groupby(SQ.week_start(d.index)).any().reindex(WEEKS).fillna(False).astype(bool)
        complete = (n_days.reindex(WEEKS).fillna(0) == 7).to_numpy()
    else:
        wk = pd.Series(np.nan, index=WEEKS)
        fut_miss = pd.Series(False, index=WEEKS)
        complete = np.zeros(len(WEEKS), bool)
    fomc = flag_weeks(WEEKS, pd.DatetimeIndex([pd.Timestamp(x) for x in kept]))
    excluded = flag_weeks(WEEKS, pd.DatetimeIndex([pd.Timestamp(x) for x in dropped + extra]))   # moved / cancelled: both groups
    use = complete & ~excluded
    bad = (wk.to_numpy() <= THR) & use
    tab = table(bad[use], fomc[use])
    st = fisher(tab)
    v = verdict(st)
    use_nf = use & ~fut_miss.to_numpy()
    st_nf = fisher(table(bad[use_nf], fomc[use_nf]))
    out = {"as_of": as_of.isoformat(), "mode": "read", "thr": THR, "weeks": int(len(WEEKS)), "weeks_complete": int(complete.sum()),
           "weeks_used": int(use.sum()), "schedule_kept": [str(x) for x in kept], "schedule_dropped": [str(x) for x in dropped],
           "schedule_extra": [str(x) for x in extra], "fomc_weeks": [str(m.date()) for m in WEEKS[fomc & use]],
           "base_bad_rate": float(bad[use].mean()) if use.any() else math.nan,
           "bad_weeks": {str(m.date()): float(x) for m, x, b in zip(WEEKS, wk.to_numpy(), bad) if b},
           "bad_weeks_fomc": [str(m.date()) for m, b, f in zip(WEEKS, bad, fomc) if b and f],
           "fut_missing_weeks": {"fomc": int((use & fut_miss.to_numpy() & fomc).sum()), "other": int((use & fut_miss.to_numpy() & ~fomc).sum())},
           "H-FOMCW-1": {**st, "verdict": v, "label": label(v, st)},
           "info_without_fut_missing_weeks": st_nf}
    return out


def record(out: dict) -> dict:
    """Append the H-FOMCW-1 clean_holdout row (only from a real read)."""
    if out.get("mode") != "read":
        raise RuntimeError("FOMCW: record() takes the output of a real read, not a dry run")
    from ai_trader.research import hypotheses as H

    r = out["H-FOMCW-1"]
    metrics = {k: r[k] for k in ("table", "n_fomc", "n_other", "p_bad_fomc", "p_bad_other", "odds_ratio", "haldane", "p_greater",
                                 "p_less", "p_two_sided")}
    metrics.update({"thr": out["thr"], "weeks_used": out["weeks_used"], "base_bad_rate": out["base_bad_rate"],
                    "bad_weeks_fomc": out["bad_weeks_fomc"], "schedule_dropped": out["schedule_dropped"], "as_of": out["as_of"]})
    return H.record("H-FOMCW-1", "clean_holdout", r["verdict"], metrics, note=f"FOMCW read (block 50c73bc): {r['label']}",
                    data="book_marks_v1c.jsonl v1c_raw (H-BOOKV1-Fc series)")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, float | np.floating):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.bool_ | np.integer):
        return o.item()
    return o


if __name__ == "__main__":
    res = reread(datetime.now(UTC), dry_run="--dry-run" in sys.argv)
    print(json.dumps(_clean(res), indent=1))
    if "--record" in sys.argv and res.get("mode") == "read":
        print(json.dumps(_clean(record(res)), indent=1))
