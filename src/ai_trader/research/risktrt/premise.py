"""RISKTRT premise step D-RISKTRT-P and reproductions D-RISKTRT-0 (charter v3 PS-1 / RB-1). Counts, mechanics, live
comparators and reproductions only: no RISKTRT target statistic (no NAE ratio, no per-coin disagreement share, no per-coin
guard share) is computed here.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name risktrt_premise --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.risktrt.premise <part> [...]
    parts: decay fphi markgap fguard pit
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.risktrt import common as C

RNG = np.random.default_rng(C.SEED)


def _save(part: str, checks: dict, counts: dict) -> dict:
    r = {"part": part, "checks": {k: bool(v) for k, v in checks.items()}, "all_pass": bool(all(checks.values())), "counts": counts}
    C.save(f"premise_{part}.json", r)
    return r


# ============================================================================ decay_cost (TRT-FPHI's comparator)
def part_decay() -> dict:
    from ai_trader.desk import xs as X
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.risktrt import fphi as FP

    checks, counts = {}, {}
    # (a1) live xs.decay_cost = the vectorised decay24 on random READAUD origins (1 h / 4 h / 8 h intervals)
    df = pl.read_parquet(C.ROOT / "data" / "research" / "readaud" / "fread_origins.parquet").filter(pl.col("interval_h").is_finite())
    sm = df.sample(300, seed=C.SEED)
    v = FP.decay24(sm["last"].to_numpy(), sm["mean_90"].to_numpy(), sm["interval_h"].to_numpy(), FP.PHI_POOL)
    live = np.array([X.decay_cost(a, b, c, 24.0) for a, b, c in zip(sm["last"].to_list(), sm["mean_90"].to_list(), sm["interval_h"].to_list(), strict=True)])
    checks["decay24_equals_live_decay_cost"] = bool(np.allclose(v, live, rtol=1e-12, atol=1e-15))
    checks["phi_pool_equals_live"] = X.FUNDING_PHI_8H == FP.PHI_POOL
    counts["decay24_vs_live"] = {"n": 300, "max_abs_diff": float(np.max(np.abs(v - live))), "intervals": sorted(set(sm["interval_h"].to_list()))}
    # (a2) recorded xs.json decay_24h_pct for lake perps with a 90-day lake window = recomputed from lake funding at as_of
    rows = []
    snaps = [s for s in RC.snapshot_dirs(C.utc(2026, 12, 29), C.utc(2026, 12, 29, 9)) if (s / "xs.json").is_file()]   # printed from 07:39
    fl = RC.lake_funding(None, C.utc(2026, 9, 15), as_of=C.utc(2026, 12, 29, 9, 30))       # every print known by the snapshots
    lk = {}
    for (sym,), g in fl.group_by(["symbol"]):
        g = g.sort("event_ts")
        lk[sym] = (g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), g["rate"].to_numpy().astype(float))
    for s in snaps:
        d = json.loads((s / "xs.json").read_text(encoding="utf-8"))
        a = datetime.fromisoformat(d["as_of"])
        t = RC.ms(a)
        for tok in d["tokens"]:
            fu = tok.get("funding") or {}
            if fu.get("decay_24h_pct") is None or tok["symbol"] not in lk or (fu.get("window_days") or 0) < 89:
                continue
            ts, r = lk[tok["symbol"]]
            m = (ts <= t - 2000) & (ts > t - 90 * C.DAY)                 # lake known_ts = ts + 2 s
            if m.sum() < 3:
                continue
            w = r[m]
            iv = fu.get("interval_h") or (ts[m][-1] - ts[m][-2]) / C.H1          # the printed interval (ticker or spacing)
            rec = 100.0 * X.decay_cost(float(w[-1]), float(np.mean(w)), iv, 24.0)
            ok = abs(fu["decay_24h_pct"] - round(rec, 4)) <= 1e-4 + 1e-12
            lag_ok = False
            if not ok:                                   # the desk's source may not yet hold the latest settlement (lake write lag)
                m2 = m & (ts < ts[m][-1])
                w2 = r[m2]
                if len(w2) >= 3:
                    rec2 = 100.0 * X.decay_cost(float(w2[-1]), float(np.mean(w2)), iv, 24.0)
                    lag_ok = abs(fu["decay_24h_pct"] - round(rec2, 4)) <= 1e-4 + 1e-12
            rows.append({"symbol": tok["symbol"], "as_of": d["as_of"], "printed": fu["decay_24h_pct"], "recomputed": round(rec, 4),
                         "ok": bool(ok), "lagged_print_ok": bool(lag_ok)})
    counts["printed_decay_24h"] = {"checked": len(rows), "ok": int(sum(r["ok"] for r in rows)), "lagged_print_ok": int(sum(r["lagged_print_ok"] for r in rows)), "snapshots": len(snaps),
                                   "examples": rows[:6], "mismatches": [r for r in rows if not r["ok"]][:6]}
    checks["printed_decay_24h_reproduced"] = len(rows) >= 3 and all(r["ok"] or r["lagged_print_ok"] for r in rows)
    # (b) READAUD's published descriptive decay-adjusted 7 d medians (0.64 IS / 0.50 HO) from its origins file
    pub = json.loads((C.ROOT / "data" / "research" / "readaud" / "fread.json").read_text(encoding="utf-8"))["7D_DECAY"]
    el = F.eligible(pl.read_parquet(C.ROOT / "data" / "research" / "readaud" / "fread_origins.parquet"))
    rep = {}
    for sg in ("IS", "HO"):
        y, _g = F.arm_values(el.filter(pl.col("seg") == sg), "7D_DECAY")
        rep[sg] = {"n": int(len(y)), "median": float(np.median(y)), "pub_n": pub[sg]["n"], "pub_median": pub[sg]["median"]}
    checks["readaud_decay7_exact"] = all(r["n"] == r["pub_n"] and abs(r["median"] - r["pub_median"]) < 1e-12 for r in rep.values())
    counts["readaud_decay7"] = rep
    return _save("decay", checks, counts)


# ============================================================================ TRT-FPHI counts
def part_fphi() -> dict:
    from ai_trader.research.risktrt import fphi as FP

    df = FP.origins_all()
    df.write_parquet(C.out("fphi_origins.parquet"))
    cnt = FP.counts(df)
    # metric sanity: NAE's denominator |last| x n > 0 on every eligible origin; decay24 finite; real24 finite
    den = np.abs(df["last"].to_numpy()) * np.rint(24.0 / df["interval_h"].to_numpy())
    checks = {"nae_denominator_positive": bool((den > 0).all()), "real24_finite": bool(np.isfinite(df["real24"].to_numpy()).all()),
              "is_coins_ge_6": cnt["IS"]["eligible_coins"] >= 6, "ho_coins_ge_6": cnt["HO"]["eligible_coins"] >= 6}
    cnt["origins_total"] = df.height
    cnt["intervals"] = df.group_by("interval_h").len().sort("interval_h").to_dicts()
    return _save("fphi", checks, cnt)


# ============================================================================ TRT-MARKGAP counts
def part_markgap() -> dict:
    from ai_trader.research.repl2b import common as R2C
    from ai_trader.research.risktrt import markgap as MG

    df = MG.units()
    cnt = MG.counts(df)
    p = R2C.OUT / "premise_wick.json"
    wick_ok = p.is_file() and json.loads(p.read_text(encoding="utf-8")).get("all_pass")
    checks = {"units_builder_reproduced_in_D_REPL2B_0": bool(wick_ok), "crypto_coins_ge_10": cnt["crypto"]["eligible"] >= 10}
    return _save("markgap", checks, cnt)


# ============================================================================ TRT-FGUARD: comparator and counts
def part_fguard() -> dict:
    from ai_trader.live import players as PL
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.readaud import fread as F
    from ai_trader.research.risktrt import fguard as FG
    from ai_trader.research.risktrt import fphi as FP

    lk = RC.lake()
    rows = []
    lser = F._lake_series()
    lake_syms = sorted(s for s in lser if s in set(FP.crypto_symbols()))
    tries = 0
    while len(rows) < 12 and tries < 200:
        tries += 1
        s = str(RNG.choice(lake_syms))
        ts_l, _ = lser[s]
        tau0 = int(RNG.integers(C.ms(2026, 7, 1), C.ms(2026, 12, 15))) // C.H1 * C.H1 + FG.TAU_OFF
        if not ((ts_l > tau0 - 90 * C.DAY) & (ts_l + FG.KNOWN_LAG <= tau0)).any():
            continue                                        # the lake holds no print in the guard's 90-day read: not comparable
        ts, r = F.merged_series(s)
        tau = datetime.fromtimestamp(tau0 / 1000, C.utc(2026, 1, 1).tzinfo)
        live = PL.funding(s, tau, lk)
        i = np.searchsorted(ts + FG.KNOWN_LAG, tau0, "right") - 1
        ok = live.get("status") == "ok" and i >= 0 and (live["rate_pct"] < 0) == (r[i] < 0) and abs(live["rate_pct"] / 100 - r[i]) < 1e-12
        rows.append({"symbol": s, "tau": tau.isoformat(), "live_rate_pct": live.get("rate_pct"), "mine": float(r[i]) if i >= 0 else None, "ok": bool(ok)})
    p = FG.panel()
    cnt = FG.counts(p)
    checks = {"players_funding_sign_equal": len(rows) >= 10 and all(x["ok"] for x in rows), "is_coins_ge_6": cnt["IS"]["eligible"] >= 6, "ho_coins_ge_6": cnt["HO"]["eligible"] >= 6}
    return _save("fguard", checks, {"players_funding": rows, **cnt})


# ============================================================================ PIT: lake funding, altwk vs lake
def part_pit(k: int = 12) -> dict:
    from ai_trader.research.readaud import common as RC

    lk = RC.lake()
    rows = []
    syms = [s for s in RC.altwk_symbols() if s in {"BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT", "AVAXUSDT",
                                                   "ADAUSDT", "BNBUSDT", "LTCUSDT", "SUIUSDT", "ENAUSDT"}]
    for sym in syms[:k]:
        ts, r = RC.altwk_funding(sym)
        i = int(RNG.integers(len(ts) // 2, len(ts)))
        t = datetime.fromtimestamp(ts[i] / 1000, C.utc(2026, 1, 1).tzinfo)
        a = lk.read_asof("funding", t + timedelta(seconds=60), symbols=[sym], start=t, end=t + timedelta(seconds=1), filters={"venue": "bybit"})
        b = lk.read_asof("funding", t - timedelta(seconds=1), symbols=[sym], start=t, end=t + timedelta(seconds=1), filters={"venue": "bybit"})
        rows.append(a.height == 1 and abs(float(a["rate"][0]) - r[i]) < 1e-12 and b.height == 0)
    # lake funding known_ts - event_ts (the 2 s lag fguard assumes)
    f = lk.read_asof("funding", RC.LAKE_AS_OF, start=C.utc(2026, 12, 1), filters={"venue": "bybit"}, columns=["symbol", "event_ts", "known_ts"])
    lag = (f["known_ts"] - f["event_ts"]).dt.total_milliseconds().to_numpy()
    res = {"funding_altwk_vs_lake": {"checked": len(rows), "ok": int(sum(rows))},
           "lake_known_lag_ms": {"n": int(len(lag)), "min": float(lag.min()), "median": float(np.median(lag)), "max": float(lag.max())}}
    checks = {"funding_altwk_vs_lake": all(rows) and len(rows) >= 10, "known_lag_ge_0": bool(lag.min() >= 0)}
    return _save("pit", checks, res)


PARTS = {"decay": part_decay, "fphi": part_fphi, "markgap": part_markgap, "fguard": part_fguard, "pit": part_pit}


def gate(parts=("decay", "fphi", "markgap", "fguard", "pit")) -> None:
    for p in parts:
        f = C.OUT / f"premise_{p}.json"
        if not f.is_file() or not json.loads(f.read_text(encoding="utf-8")).get("all_pass"):
            raise SystemExit(f"RB-1: premise part {p} missing or failed")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = PARTS[p]()
        print(json.dumps(C.jsonable({"part": p, "checks": r["checks"], "all_pass": r["all_pass"]})), flush=True)
