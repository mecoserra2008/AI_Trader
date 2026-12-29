"""H-L2-R9F (block LEADS2, Arm F): FORWARD read. After a v0 cell R9 (down x high vol) hour on the 23-perp FPT universe,
unambiguous first-passage exits of the symmetric pairs are down-first in more than half of cases (exit-weighted, UTC-day
clusters), on origins from 2027-01-01 00:00 UTC: new time, which the lead (H-FPT-8, origins to 2026-12-04) never saw.

Frozen at registration (research/hypotheses_pending/LEADS2.yaml). Never writes to data/lake; every lake read is
Lake.read_asof (point in time). read() refuses before its count; status() returns counts only.

Definitions (H-FPT-8's, on the forward pipeline of H-FPT-21):
  - Origin t = open of hour bar t, t >= 2027-01-01 00:00 UTC, on the FPT universe (nnx_data.universe(), 23 perps; SPYUSDT is
    excluded by fpt.common.EXCLUDED). Inputs from fpt.forward.panel_at(as_of, origins): desk sigma s, hour-of-week factors
    lfac (1, 4, 24 h), c0 = log close of bar t-1, `present`, and the v0 state of bar t-1 (regimes.label on the 1h market
    frame). R9 <=> v0_dir = -1 (down) and v0_vol = 2 (high), present, finite s > 0, lfac and c0.
  - Path: Bybit last 1h bars t .. t+23 read at as_of; U_j = max log High over bars t .. t+j-1 - c0, D_j likewise with lows;
    a missing bar makes the rest of the path unknown (fpt.labels.hourly_symbol convention).
  - Pairs k in {1, 1.5, 2} x sig_h, h in {4, 24} h, sig_h = s sqrt(h exp(lfac_h)); outcomes fpt.targets.pair_outcome.
  - Qualifying day: a UTC date d >= 2027-01-01 whose 24 origin hours all have closed windows (as_of >= d + 48 h + 10 min) and
    with at least one unambiguous exit (code 1 or 2) among its R9 origins. Sample: the FIRST 60 qualifying days.
  - Statistic: x_d = (down-first) - (up-first) exits over all R9 origins and pairs of day d; mean x_d > 0 <=> exit-weighted
    pooled down share > 1/2. Newey-West t, lag 5 (H-FPT-8's lag), Student t(n - 1), one-sided.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.leads2.r9f status
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.leads2.r9f read     # refuses until due
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.leads2 import common as C

HID = "H-L2-R9F"
FROM = datetime(2027, 1, 1, tzinfo=UTC)
FIRST_READ = date(2027, 3, 2)          # 60 days + the last day's 24 h windows, at the earliest
N_DAYS = 60
BACKSTOP = date(2028, 6, 30)
MIN_AT_BACKSTOP = 30
LAG = timedelta(minutes=10)
PAIRS = [(k, h) for h in (4, 24) for k in (1.0, 1.5, 2.0)]
NW_LAG = 5
HOUR_US = 3_600_000_000

FROZEN_SETTINGS = {"confirm_bars": 3, "v0": {"direction_threshold": 0.5, "direction_horizons_hours": [24, 72, 240],
                                             "vol_window_hours": 4320, "vol_low_quantile": 0.33, "vol_high_quantile": 0.67}}
# H-FPT-8 as published (data/research/untested2/fpt8_stageA.json / fpt8_stageB.json; UNTESTED-2 report).
PUBLISHED = {"is_up": 49315, "is_down": 73464, "ho_up": 5427, "ho_down": 7868}
# SHA-256 of the cell definition at registration (src/ai_trader/research/regimes.py); a change ends the read.
REGIMES_SHA256 = "c7d1d442dfe2804a78f2cabaee111480e5745c9e8af17bf6b151718a3c18a3a7"


def _sha(path) -> str:
    return hashlib.sha256(open(path, "rb").read().replace(b"\r\n", b"\n")).hexdigest()


def check_frozen() -> dict:
    from ai_trader.core.config import load

    s = load().settings["regimes"]
    got = {"confirm_bars": s["confirm_bars"], "v0": dict(s["v0"])}
    if got != FROZEN_SETTINGS:
        C_refuse(f"v0 settings changed since registration: {got} != {FROZEN_SETTINGS}")
    sha = _sha(C.ROOT / "src" / "ai_trader" / "research" / "regimes.py")
    if sha != REGIMES_SHA256:
        C_refuse(f"regimes.py changed since registration ({sha[:12]} != {REGIMES_SHA256[:12]}): the cell definition moved")
    return {"settings": "frozen", "regimes_sha256": sha}


def C_refuse(msg: str) -> None:
    raise SystemExit(f"{HID}: the read refuses: {msg}")


# ------------------------------------------------------------------ outcomes
def exits_from_paths(U: np.ndarray, D: np.ndarray, s: np.ndarray, lf: np.ndarray) -> np.ndarray:
    """(n, 6) outcome codes for PAIRS (fpt.targets.pair_outcome); lf columns = lfac 1 / 4 / 24 h."""
    from ai_trader.research.fpt import targets as TG

    out = np.zeros((len(s), len(PAIRS)), dtype=np.int8)
    for c, (k, h) in enumerate(PAIRS):
        j = {4: 1, 24: 2}[h]
        sig = s * np.sqrt(h * np.exp(lf[:, j]))
        o, _fu, _fd = TG.pair_outcome(U, D, sig, k, h)
        out[:, c] = o
    return out


def day_stat(day: np.ndarray, codes: np.ndarray) -> dict:
    """Exit-weighted daily statistic: x_d = down - up per day; NW t (lag 5); pooled down share."""
    up = (codes == 1).sum(1).astype(float)
    dn = (codes == 2).sum(1).astype(float)
    g = pl.DataFrame({"day": day, "u": up, "d": dn}).group_by("day").agg(pl.col("u").sum(), pl.col("d").sum()).sort("day")
    g = g.filter((pl.col("u") + pl.col("d")) > 0)
    x = (g["d"] - g["u"]).to_numpy()
    r = C.nw_t(x, NW_LAG)
    U, Dn = int(up.sum()), int(dn.sum())
    r.update(days=int(g.height), exits=U + Dn, up=U, down=Dn, down_share=Dn / (U + Dn) if U + Dn else None,
             first_day=str(g["day"].min()) if g.height else None, last_day=str(g["day"].max()) if g.height else None)
    return r


def reproduce_fpt8() -> dict:
    """H-FPT-8's published exit counts from its own label files through this module's outcome code (pre-registration data;
    a reproduction, not a result)."""
    from ai_trader.research.fpt import common as FC

    out = {}
    for seg, folder in (("is", "labels_h"), ("ho", "labels_ho")):
        cols = ["ts", "s", "lf1", "lf4", "lf24", "cell"] + [f"U{i}" for i in range(1, 25)] + [f"D{i}" for i in range(1, 25)]
        fs = sorted(FC.sub(folder).glob("*.parquet"))
        up = dn = 0
        for f in fs:
            df = pl.scan_parquet(f).select(cols).filter(pl.col("cell") == 9).collect()
            if not df.height:
                continue
            U = df.select([f"U{i}" for i in range(1, 25)]).to_numpy().astype(np.float64)
            D = df.select([f"D{i}" for i in range(1, 25)]).to_numpy().astype(np.float64)
            lf = df.select("lf1", "lf4", "lf24").to_numpy().astype(np.float64)
            cd = exits_from_paths(U, D, df["s"].to_numpy().astype(np.float64), lf)
            up += int((cd == 1).sum())
            dn += int((cd == 2).sum())
        out[f"{seg}_up"], out[f"{seg}_down"] = up, dn
    diff = max(abs(out[k] - PUBLISHED[k]) for k in PUBLISHED)
    return {"got": out, "want": PUBLISHED, "max_abs_diff": diff, "pass": diff == 0}


# ------------------------------------------------------------------ forward rows
def _bars(sym: str, start: datetime, end: datetime, as_of: datetime, lake) -> dict[int, tuple[float, float]]:
    b = lake.read_asof("bars", as_of, symbols=[sym], start=start, end=end,
                       filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["event_ts", "high", "low", "close_ts"])
    if not b.height:
        return {}
    b = b.filter(pl.col("close_ts") <= as_of)
    t = b["event_ts"].dt.convert_time_zone("UTC").dt.replace_time_zone(None).cast(pl.Datetime("us")).cast(pl.Int64).to_numpy()
    hi, lo = b["high"].to_numpy().astype(float), b["low"].to_numpy().astype(float)
    return {int(a): (float(h), float(l_)) for a, h, l_ in zip(t, hi, lo, strict=True)}


def forward_rows(as_of: datetime, last_day: date | None = None, lake=None) -> dict:
    """R9 origins from FROM to the last complete day (or last_day) and their outcome codes. Pure, read-only."""
    from ai_trader.research.fpt import common as FC
    from ai_trader.research.fpt.forward import panel_at
    from ai_trader.storage.lake import Lake

    lake = lake or Lake()
    as_of = as_of.astimezone(UTC)
    complete = (as_of - LAG - timedelta(hours=48)).date()     # day d complete iff d + 48 h + LAG <= as_of
    last = min(complete, last_day) if last_day else complete
    if last < FROM.date():
        return {"days": np.array([], dtype=object), "codes": np.zeros((0, len(PAIRS)), np.int8), "last_complete": str(last)}
    origins = []
    t = FROM
    end = datetime(last.year, last.month, last.day, tzinfo=UTC) + timedelta(days=1)
    while t < end:
        origins.append(t)
        t += timedelta(hours=1)
    P = panel_at(as_of, origins, lake)
    syms = P["syms"]
    vdir, vvol = P["F"]["v0_dir"], P["F"]["v0_vol"]
    s, lf, c0, pres = P["s"], P["lfac"], P["c0"], P["present"]
    r9 = (vdir == -1) & (vvol == 2) & pres & np.isfinite(s) & (s > 0) & np.isfinite(c0) & np.all(np.isfinite(lf), -1)
    o_us = np.array([int(o.timestamp() * 1e6) for o in origins], dtype=np.int64)
    days, codes = [], []
    for j, sym in enumerate(syms):
        if sym in FC.EXCLUDED or not r9[:, j].any():
            continue
        ii = np.flatnonzero(r9[:, j])
        bars = _bars(sym, origins[ii[0]], origins[ii[-1]] + timedelta(hours=25), as_of, lake)
        U = np.full((len(ii), 24), np.nan)
        D = np.full((len(ii), 24), np.nan)
        for r, i in enumerate(ii):
            cu, cd = -np.inf, np.inf
            for q in range(24):
                hl = bars.get(int(o_us[i] + q * HOUR_US))
                if hl is None:
                    break
                cu, cd = max(cu, np.log(hl[0])), min(cd, np.log(hl[1]))
                U[r, q], D[r, q] = cu - c0[i, j], cd - c0[i, j]
        codes.append(exits_from_paths(U, D, s[ii, j], lf[ii, j]))
        days += [origins[i].date().isoformat() for i in ii]
    cd = np.concatenate(codes) if codes else np.zeros((0, len(PAIRS)), np.int8)
    return {"days": np.array(days, dtype=object), "codes": cd, "last_complete": str(last), "n_r9_origins": int(len(days))}


def qualifying_days(rows: dict) -> list[str]:
    ex = ((rows["codes"] == 1) | (rows["codes"] == 2)).any(1)
    return sorted(set(rows["days"][ex].tolist()))


def status(as_of: datetime | None = None) -> dict:
    """Counts only (no direction, no statistic)."""
    as_of = as_of or datetime.now(UTC)
    if as_of < FROM + timedelta(hours=48, minutes=10):
        return {"id": HID, "as_of": as_of, "qualifying_days": 0, "need": N_DAYS, "note": "no complete forward day yet"}
    rows = forward_rows(as_of)
    q = qualifying_days(rows)
    return {"id": HID, "as_of": as_of, "qualifying_days": len(q), "need": N_DAYS, "r9_origins": rows["n_r9_origins"],
            "last_complete_day": rows["last_complete"]}


def read(as_of: datetime | None = None, today: date | None = None) -> dict:
    """The one read: refuses before FIRST_READ, on changed settings / cell code, before 60 qualifying days (backstop rule),
    or if the H-FPT-8 reproduction fails. Then the statistic on exactly the first n qualifying days."""
    today = today or datetime.now(UTC).date()
    as_of = as_of or datetime.now(UTC)
    if today < FIRST_READ:
        C_refuse(f"not before {FIRST_READ}")
    frozen = check_frozen()
    rows = forward_rows(as_of)
    q = qualifying_days(rows)
    if len(q) >= N_DAYS:
        n = N_DAYS
    elif today >= BACKSTOP and len(q) >= MIN_AT_BACKSTOP:
        n = len(q)
    else:
        C_refuse(f"{len(q)} of {N_DAYS} qualifying days so far (backstop {BACKSTOP}, minimum {MIN_AT_BACKSTOP})")
    rep = reproduce_fpt8()
    if not rep["pass"]:
        C_refuse(f"the H-FPT-8 reproduction failed: {rep}")
    keep = set(q[:n])
    m = np.array([d in keep for d in rows["days"]], dtype=bool)
    r = day_stat(rows["days"][m], rows["codes"][m])
    est = r["mean"]
    verdict = C.seg_verdict(est > 0, r["p_gt"], r["p_lt"], est < 0)
    return {"id": HID, "segment": "clean_holdout", "verdict": verdict, "stat": r, "n_days_used": n,
            "backstop_read": n < N_DAYS, "reproduction": rep, "frozen": frozen, "as_of": as_of}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    out = {"status": status, "read": read, "reproduce": reproduce_fpt8}[cmd]()
    print(json.dumps(C.jsonable(out), indent=1, default=str))
