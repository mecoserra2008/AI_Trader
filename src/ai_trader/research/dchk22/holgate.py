"""D-HOLGATE: the calm-MM vol gate proxies (G1 trailing-168 h RV <= its 90-day median; G1-fri; G2 no 3-sigma 1h shock), as
registered (a5e4f67), on the 30 MM symbols' casclong by1h bars, NYSE holidays / Saturdays / Sundays / weekdays 2025-01-01 ..
2026-12-27. Counts only. config/mm_weekend_auto.yaml is read as YAML text only.

    $G .venv/Scripts/python.exe -m ai_trader.research.dchk22.holgate
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import date, timedelta

import numpy as np
import polars as pl
import yaml

from . import common as C

BY1H = C.ROOT / "data" / "research" / "casclong" / "by1h"
D0, D1 = date(2025, 1, 1), date(2026, 12, 27)
H = 3_600_000


def symbols() -> dict:
    p = C.ROOT / "config" / "mm_weekend_auto.yaml"
    b = p.read_bytes()
    wc = yaml.safe_load(b.decode("utf-8"))["symbols"]
    ob = C.git("show", "origin/main:config/mm_weekend_auto.yaml").encode("utf-8")
    org = yaml.safe_load(ob.decode("utf-8"))["symbols"]
    fz = C.ROOT / "data" / "research" / "holmm" / "mm_weekend_auto.frozen.yaml"
    return {"working": wc, "origin": org, "sha_working": hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:16],
            "sha_working_raw": hashlib.sha256(b).hexdigest()[:16], "sha_origin": hashlib.sha256(ob).hexdigest()[:16],
            "sha_holmm_frozen": hashlib.sha256(fz.read_bytes()).hexdigest()[:16] if fz.exists() else None}


def day_types() -> dict[date, str]:
    from ai_trader.research.ushol.data import hand_holidays

    hol = {d for d in hand_holidays(2025, 2026) if d.weekday() < 5}
    out = {}
    d = D0
    while d <= D1:
        out[d] = "holiday" if d in hol else ("saturday" if d.weekday() == 5 else "sunday" if d.weekday() == 6 else "weekday")
        d += timedelta(days=1)
    return out


def sym_days(sym: str, types: dict[date, str]) -> list[dict] | None:
    p = BY1H / f"{sym}.parquet"
    if not p.exists():
        return None
    b = pl.read_parquet(p, columns=["ts", "close"]).sort("ts")
    ts = b["ts"].to_numpy().astype(np.int64)
    if ts.max() < 10**12:                      # seconds -> ms (defensive)
        ts = ts * 1000
    c = b["close"].to_numpy().astype(float)
    # regular hourly grid; returns only between consecutive hours
    t0 = ts[0] - ts[0] % H
    idx = ((ts - t0) // H).astype(np.int64)
    n = int(idx.max()) + 1
    close = np.full(n, np.nan)
    close[idx] = c
    r = np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[1:] = np.log(close[1:] / close[:-1])
    r2 = r * r
    ok = np.isfinite(r2)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, r2, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
    from datetime import datetime, UTC

    def hour_of(d: date) -> int:
        return int((datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp() * 1000 - t0) // H)

    def rv7(h: int):
        lo, hi = h - 168, h                      # bars opening in [t - 168 h, t): returns at hours lo .. hi-1
        if lo < 1 or hi > n:
            return None
        k = cn[hi] - cn[lo]
        return (cs[hi] - cs[lo]) * 168 / k if k >= 150 else None

    first = D0 - timedelta(days=95)
    rvd = {}
    d = first
    while d <= D1:
        rvd[d] = rv7(hour_of(d))
        d += timedelta(days=1)
    out = []
    for d, ty in types.items():
        cur = rvd.get(d)
        prior = [rvd.get(d - timedelta(days=j)) for j in range(1, 91)]
        prior = [x for x in prior if x is not None]
        g1 = None if cur is None or len(prior) < 60 else bool(cur <= float(np.median(prior)))
        # G1-fri: weekend days take the Friday 00:00 decision
        g1f = g1
        if ty in ("saturday", "sunday") or (ty == "holiday" and False):
            fri = d - timedelta(days=d.weekday() - 4)
            cf = rvd.get(fri)
            pf = [rvd.get(fri - timedelta(days=j)) for j in range(1, 91)]
            pf = [x for x in pf if x is not None]
            g1f = None if cf is None or len(pf) < 60 else bool(cf <= float(np.median(pf)))
        # G2: no bar opening in d with |r| > 3 sqrt(mean r^2 over the 240 bars before it)
        h0 = hour_of(d)
        g2 = None
        if h0 - 241 >= 1 and h0 + 24 <= n:
            shocks, judged = 0, 0
            for h in range(h0, h0 + 24):
                if not ok[h]:
                    continue
                k = cn[h] - cn[h - 240]
                if k < 200:
                    continue
                s = np.sqrt((cs[h] - cs[h - 240]) / k)
                judged += 1
                shocks += int(abs(r[h]) > 3 * s)
            g2 = None if judged < 20 else bool(shocks == 0)
        out.append({"day": d, "type": ty, "g1": g1, "g1fri": g1f, "g2": g2})
    return out


def share(xs) -> dict:
    j = [x for x in xs if x is not None]
    return {"admitted": int(sum(j)), "judged": len(j), "share": (sum(j) / len(j)) if j else None}


def main() -> dict:
    sy = symbols()
    types = day_types()
    per_sym, missing = {}, []
    for s in sy["working"]:
        rows = sym_days(s, types)
        if rows is None:
            missing.append(s)
            continue
        per_sym[s] = rows
        C.log(s, "ok")
    tys = ("holiday", "saturday", "sunday", "weekday")
    pooled = {}
    for g in ("g1", "g1fri", "g2", "g1_and_g2"):
        pooled[g] = {}
        for ty in tys:
            for yr in (None, 2025, 2026):
                xs = []
                for rows in per_sym.values():
                    for r in rows:
                        if r["type"] != ty or (yr and r["day"].year != yr):
                            continue
                        v = (None if r["g1"] is None or r["g2"] is None else (r["g1"] and r["g2"])) if g == "g1_and_g2" else r[g]
                        xs.append(v)
                pooled[g][f"{ty}{'' if yr is None else '_' + str(yr)}"] = share(xs)
    by_sym = {s: {ty: {g: share([r[g] for r in rows if r["type"] == ty]) for g in ("g1", "g2")} for ty in tys} for s, rows in per_sym.items()}
    # book level: per day, share of judged symbols admitted
    day_sh: dict = defaultdict(lambda: {"g1": [], "g2": [], "g1fri": []})
    for rows in per_sym.values():
        for r in rows:
            for g in ("g1", "g2", "g1fri"):
                if r[g] is not None:
                    day_sh[r["day"]][g].append(r[g])
    book = {}
    for g in ("g1", "g1fri", "g2"):
        book[g] = {}
        for ty in tys:
            ds = [d for d in types if types[d] == ty]
            fr = [np.mean(day_sh[d][g]) for d in ds if len(day_sh[d][g]) >= 10]
            book[g][ty] = {"days": len(ds), "judged_days": len(fr), "ge50": int(sum(f >= 0.5 for f in fr)), "ge75": int(sum(f >= 0.75 for f in fr)),
                           "mean_share": float(np.mean(fr)) if fr else None}
    hol = []
    for d in sorted(x for x in types if types[x] == "holiday"):
        hol.append({"day": d, "g1": share(day_sh[d]["g1"]), "g2": share(day_sh[d]["g2"]),
                    "g1_and_g2": share([(r["g1"] and r["g2"]) if r["g1"] is not None and r["g2"] is not None else None
                                        for rows in per_sym.values() for r in rows if r["day"] == d])})
    out = {"symbols": sy, "missing_by1h": missing, "n_symbols": len(per_sym), "window": [D0, D1], "day_counts": {ty: sum(v == ty for v in types.values()) for ty in tys},
           "pooled": pooled, "book": book, "holidays": hol, "by_symbol": by_sym,
           "config_has_day_gate": False, "config_intraday_rules": {"shock_pause_sigma": 3.0, "shock_cooldown_s": 120, "tox_pause_sigma": 0.75, "sigma_floor_bps": 20.0}}
    C.save("d_holgate.json", out)
    C.log("symbols", len(per_sym), "missing", missing)
    for g in ("g1", "g1fri", "g2", "g1_and_g2"):
        C.log(g, {k: (v["admitted"], v["judged"], round(v["share"], 3) if v["share"] is not None else None) for k, v in pooled[g].items() if "_" not in k})
    C.log("book", book)
    return out


if __name__ == "__main__":
    main()
