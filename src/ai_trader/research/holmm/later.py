"""HOLMM later reads (IP-1), frozen at the premise commit: MEC-TFPERP-HOL-L (read here) and MNT-HOLMM-L (rule fixed in the
registration; its replay job is written and committed before the read, see read_mm) and the IP-1 amendment MEC-USHOL-VOLU-L
(read_volu).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.holmm.later [--as-of YYYY-MM-DD]

MEC-TFPERP-HOL-L. Holidays: USHOL's rule-based list (ushol.data.hand_holidays(2027, 2027)) on or after 2027-01-18 (9 days).
Names: the frozen list in data/research/holmm/pins_later.json ('tf_names': lake Bybit linear perps whose instruments
symbol_type is stock / ETF / commodity / forex, SPY excluded, with >= 180 UTC days of LAST 1h bars before 2027-01-01).
RV_c(d) = the sum of the 24 squared 1h log close-to-close returns of the bars opening on UTC day d (each return needs the
previous hour's bar; Lake.read_asof('bars', read time, venue bybit, price_type last, freq 1h)). Per name and day
x_c(d) = ln RV_c(d) - mean ln RV_c(matched) (holopt.stats.diffs: USHOL's 'frozen' matched rule with hand_holidays(2026, 2028)
and events.parquet's release calendar; >= 2 matched days). X(d) = mean over names holding x_c(d), kept iff >= MIN_NAMES names.
lr = mean X(H) over usable holidays. Null: 2027 ordinary weekdays' X (not a holiday or release day) as weekday x month
pseudo-holiday sets (holopt.stats.null_pool / null_draws, 20,000) and cluster-shift placebo worlds (holopt.stats.placebo_worlds,
4,000); lines = the more conservative of the two. Supports iff >= 5 usable holidays, lr < 0 and lr < the pass line (q05);
contradicts iff >= 5 and lr > the contradiction line (q95); inconclusive otherwise; data-failed (inconclusive, run false) when
no bar of BTCUSDT opens on or after 2028-01-03 or the calendar has no 2027 CPI row. Descriptive beside it: the pooled OLS beta
of the names' 1h returns on BTCUSDT's over holiday hours vs matched-day hours. Refuses before 2028-01-10 00:00 UTC, without
the premise's all_pass (RB-1), or when a pinned file changed.

MEC-USHOL-VOLU-L (IP-1 amendment: the parent's holdout has 3 holidays, premise power 0.15 at -0.20). The parent's v = RV24 /
QV24 on the lake's Bybit BTCUSDT LAST 1h bars (RV as daily_rv, QV24 = the summed turnover of the 24 bars of the UTC day),
x_H against USHOL's 'frozen' matched days (holopt.stats.diffs, >= 2), on the same 9 holidays; null and lines as
MEC-TFPERP-HOL-L (2027 ordinary weekdays, weekday x month sets and placebo worlds, the more conservative); supports iff >= 5
usable holidays, mean < 0 and < q05; contradicts iff >= 5 and mean > q95; data-failed as MEC-TFPERP-HOL-L.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import UTC, date, datetime, timedelta

import numpy as np

from . import common as C

MIN_EV_L = 5
MIN_NAMES = 5
TF_TYPES = ("stock", "ETF", "commodity", "forex")
TF_EXCLUDED = frozenset({"SPY", "SPYUSDT"})
MIN_DAYS = 180
IDS_L = ("MEC-TFPERP-HOL-L", "MNT-HOLMM-L", "MEC-USHOL-VOLU-L")
PINS = ("src/ai_trader/research/holmm/later.py", "src/ai_trader/research/holmm/common.py", "src/ai_trader/research/holopt/stats.py",
        "src/ai_trader/research/holopt/common.py", "src/ai_trader/research/ushol/data.py", "src/ai_trader/research/wkmm_replay.py")


def _sha(rel: str) -> str:
    return hashlib.sha256((C.ROOT / rel).read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def pins_now() -> dict:
    return {k: _sha(k) for k in PINS}


def holidays_2027() -> list[date]:
    from ai_trader.research.ushol import data as UD

    return sorted(d for d in UD.hand_holidays(2027, 2027) if d >= C.FIRST_L and d.weekday() < 5)


def tf_candidates(as_of: datetime) -> dict:
    """{symbol: n UTC days with a LAST 1h bar in [2026-01-01, as_of date)} for the TradFi-type linear perps (registration)."""
    import duckdb

    root = str(C.ROOT / "data" / "lake").replace("\\", "/")
    t = dict(duckdb.sql(f"select symbol, any_value(symbol_type) from read_parquet('{root}/instruments/**/*.parquet', union_by_name=true) group by symbol").fetchall())
    q = (f"select symbol, count(distinct date_trunc('day', timezone('UTC', event_ts))) from read_parquet('{root}/bars/venue=bybit/price_type=last/freq=1h/year=2026/*.parquet') "
         f"where known_ts <= '{as_of.isoformat()}' group by symbol")
    return {s: int(n) for s, n in duckdb.sql(q).fetchall() if t.get(s) in TF_TYPES and s not in TF_EXCLUDED}


def daily_rv(sym: str, as_of: datetime, start: datetime, end: datetime) -> tuple[dict, dict]:
    """{date: RV of the UTC day} (complete 24-bar days only) and {hour_ms: 1h log return}."""
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", as_of, symbols=[sym], start=start, end=end, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                         columns=["event_ts", "close"])
    if b.height == 0:
        return {}, {}
    b = b.sort("event_ts").unique("event_ts", keep="last").sort("event_ts")
    ts = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    c = b["close"].to_numpy().astype(float)
    r = np.full(len(ts), np.nan)
    ok = np.r_[False, np.diff(ts) == 3_600_000] & np.r_[False, (c[1:] > 0) & (c[:-1] > 0)]
    r[ok] = np.log(c[1:][ok[1:]] / c[:-1][ok[1:]])
    rets = {int(t): float(v) for t, v in zip(ts, r, strict=True) if np.isfinite(v)}
    day = ts // 86_400_000
    out = {}
    for dd in np.unique(day):
        m = day == dd
        rr = r[m]
        if m.sum() == 24 and np.all(np.isfinite(rr)):
            out[datetime.fromtimestamp(int(dd) * 86_400, UTC).date()] = float(np.sum(rr * rr))
    return out, rets


def panel_x(names: list[str], days: list[date], hol: set, cal: dict, as_of: datetime, start: datetime, end: datetime) -> tuple[dict, dict, dict]:
    """X(d) (mean of x_c over names, >= MIN_NAMES), names per day, and each name's hourly returns."""
    from ai_trader.research.holopt import stats as HS

    acc, rets = {}, {}
    for s in names:
        rv, rt = daily_rv(s, as_of, start, end)
        rets[s] = rt
        rv = {d: v for d, v in rv.items() if v > 0}
        for e in HS.diffs([d for d in days if d in rv], rv, hol, cal):
            acc.setdefault(e["date"], []).append(e["x"])
    return {d: float(np.mean(a)) for d, a in acc.items() if len(a) >= MIN_NAMES}, {d: len(a) for d, a in acc.items()}, rets


def beta(rets: dict, btc: dict, days: list[date]) -> dict:
    hrs = {int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000) + 3_600_000 * h for d in days for h in range(24)}
    xs, ys = [], []
    for rt in rets.values():
        for t, v in rt.items():
            if t in hrs and t in btc:
                xs.append(btc[t])
                ys.append(v)
    if len(xs) < 30:
        return {"n": len(xs), "beta": None}
    x, y = np.asarray(xs), np.asarray(ys)
    x0 = x - x.mean()
    return {"n": len(xs), "beta": float(np.sum(x0 * (y - y.mean())) / np.sum(x0 * x0))}


def read_tfperp(names: list[str], as_of: datetime, seed) -> dict:
    from ai_trader.research.holopt import stats as HS
    from ai_trader.research.ushol import data as UD

    cal = C_calendar()
    hol_all = set(UD.hand_holidays(2026, 2028))
    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    start, end = datetime(2026, 11, 1, tzinfo=UTC), datetime(2028, 1, 29, tzinfo=UTC)
    wd = [d for d in (date(2026, 11, 1) + timedelta(days=i) for i in range(455)) if d.weekday() < 5]
    X, nn, rets = panel_x(names, wd, hol_all, cal, as_of, start, end)
    _, btc = daily_rv("BTCUSDT", as_of, start, end)
    hd = holidays_2027()
    ev = [{"date": d, "seg": None, "wd": d.weekday(), "month": d.month, "x": X[d]} for d in hd if d in X]
    xmap = {d: x for d, x in X.items() if date(2027, 1, 1) <= d < date(2028, 1, 1) and d not in hol_all and d not in rel}
    if len(ev) < MIN_EV_L:
        return {"verdict": "inconclusive", "run": True, "n": len(ev), "why": f"{len(ev)} usable holidays (< {MIN_EV_L})"}
    pool = HS.null_pool(xmap)
    keys = [(e["seg"], e["wd"], e["month"]) for e in ev]
    nd = HS.null_draws(keys, pool, C.N_NULL, (seed, 1))
    pw = HS.placebo_worlds([e["date"] for e in ev], xmap, C.N_PLACEBO, (seed, 4))
    q05 = min(float(np.quantile(nd, 0.05)), float(np.quantile(pw["pooled"], 0.05)) if pw["n"] else np.inf)
    q95 = max(float(np.quantile(nd, 0.95)), float(np.quantile(pw["pooled"], 0.95)) if pw["n"] else -np.inf)
    m = float(np.mean([e["x"] for e in ev]))
    v = "supports" if (m < 0 and m < q05) else "contradicts" if m > q95 else "inconclusive"
    matched = sorted({x for d in hd for x in C_matched(d, hol_all, cal)})
    return {"verdict": v, "run": True, "n": len(ev), "lr": m, "q05": q05, "q95": q95, "p_low_iid": HS.p_low(nd, m),
            "p_low_placebo": HS.p_low(pw["pooled"], m) if pw["n"] else None, "names_per_holiday": {str(d): nn.get(d) for d in hd},
            "per_day": [(str(e["date"]), round(e["x"], 5)) for e in ev],
            "beta_holiday": beta(rets, btc, [e["date"] for e in ev]), "beta_matched": beta(rets, btc, matched)}


def btc_ratio(as_of: datetime, start: datetime, end: datetime) -> dict:
    """{date: RV24 / QV24} of the lake's Bybit BTCUSDT LAST 1h bars (complete 24-bar days, positive turnover)."""
    from ai_trader.storage.lake import Lake

    rv, _ = daily_rv("BTCUSDT", as_of, start, end)
    b = Lake().read_asof("bars", as_of, symbols=["BTCUSDT"], start=start, end=end, filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                         columns=["event_ts", "turnover"]).sort("event_ts").unique("event_ts", keep="last")
    ts = b["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64) // 86_400_000
    tv = b["turnover"].fill_null(np.nan).to_numpy().astype(float)
    out = {}
    for dd in np.unique(ts):
        m = ts == dd
        d = datetime.fromtimestamp(int(dd) * 86_400, UTC).date()
        if m.sum() == 24 and np.all(np.isfinite(tv[m])) and tv[m].sum() > 0 and d in rv:
            out[d] = rv[d] / float(tv[m].sum())
    return out


def read_volu(as_of: datetime, seed) -> dict:
    from ai_trader.research.holopt import stats as HS
    from ai_trader.research.ushol import data as UD

    cal = C_calendar()
    hol_all = set(UD.hand_holidays(2026, 2028))
    rel = cal["fomc"] | cal["cpi"] | cal["nfp"]
    val = btc_ratio(as_of, datetime(2026, 11, 1, tzinfo=UTC), datetime(2028, 1, 29, tzinfo=UTC))
    wd = [d for d in (date(2027, 1, 1) + timedelta(days=i) for i in range(365)) if d.weekday() < 5 and d not in hol_all and d not in rel]
    xmap = {e["date"]: e["x"] for e in HS.diffs(wd, val, hol_all, cal)}
    ev = [{"date": e["date"], "seg": None, "wd": e["wd"], "month": e["month"], "x": e["x"]} for e in HS.diffs(holidays_2027(), val, hol_all, cal)]
    if len(ev) < MIN_EV_L:
        return {"verdict": "inconclusive", "run": True, "n": len(ev), "why": f"{len(ev)} usable holidays (< {MIN_EV_L})"}
    pool = HS.null_pool(xmap)
    keys = [(e["seg"], e["wd"], e["month"]) for e in ev]
    nd = HS.null_draws(keys, pool, C.N_NULL, (seed, 1))
    pw = HS.placebo_worlds([e["date"] for e in ev], xmap, C.N_PLACEBO, (seed, 4))
    q05 = min(float(np.quantile(nd, 0.05)), float(np.quantile(pw["pooled"], 0.05)) if pw["n"] else np.inf)
    q95 = max(float(np.quantile(nd, 0.95)), float(np.quantile(pw["pooled"], 0.95)) if pw["n"] else -np.inf)
    m = float(np.mean([e["x"] for e in ev]))
    v = "supports" if (m < 0 and m < q05) else "contradicts" if m > q95 else "inconclusive"
    return {"verdict": v, "run": True, "n": len(ev), "mean": m, "q05": q05, "q95": q95, "p_low_iid": HS.p_low(nd, m),
            "p_low_placebo": HS.p_low(pw["pooled"], m) if pw["n"] else None, "per_day": [(str(e["date"]), round(e["x"], 5)) for e in ev]}


def C_calendar() -> dict:
    from ai_trader.research.ushol import data as UD

    return UD.calendar()


def C_matched(d: date, hol: set, cal: dict) -> list[date]:
    from ai_trader.research.holopt import common as HC

    return HC.matched(d, hol, cal)


def read_mm(as_of: datetime) -> dict:
    """MNT-HOLMM-L: the replay job (frozen wkmm_replay.simulate on flow_1m books of the frozen config's symbols; registration
    text) is written and committed before the read; until then this returns data-failed."""
    return {"verdict": "inconclusive", "run": False, "why": "MNT-HOLMM-L replay job not yet committed (registration: written before the read)"}


def read(as_of: str | None = None) -> dict:
    now = date.fromisoformat(as_of) if as_of else datetime.now(UTC).date()
    if now < date.fromisoformat(C.LATER_READ):
        raise SystemExit(f"HOLMM later read refuses before {C.LATER_READ}")
    C.gate()
    frozen = C.load("pins_later.json")
    if pins_now() != frozen["pins"]:
        raise SystemExit(f"HOLMM later read: code pins changed {pins_now()} vs {frozen['pins']}")
    t = datetime(now.year, now.month, now.day, tzinfo=UTC)
    cal = C_calendar()
    _, btc = daily_rv("BTCUSDT", t, datetime(2028, 1, 3, tzinfo=UTC), datetime(2028, 2, 1, tzinfo=UTC))
    if not btc or not any(d.year == 2027 for d in cal["cpi"]):
        tf = {"verdict": "inconclusive", "run": False, "why": "no BTCUSDT 1h bar on or after 2028-01-03, or no 2027 CPI row"}
    else:
        tf = read_tfperp(frozen["tf_names"], t, C.SEED + 20273)
    vl = read_volu(t, C.SEED + 20274) if tf.get("run") else dict(tf)
    out = {"MEC-TFPERP-HOL-L": tf, "MNT-HOLMM-L": read_mm(t), "MEC-USHOL-VOLU-L": vl}
    C.save("res_later.json", out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of")
    print(read(ap.parse_args().as_of))
