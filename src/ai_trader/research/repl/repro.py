"""D-REPL-0 (META2 rule 5 / charter v3 RB-1): reproduce every survivor's published number with its own code before REPL
reuses that code, plus the point-in-time spot checks. Nothing is written to the survivors' output folders (UNTESTED-2's
writers are redirected, TAILX / FCAP / FIX are re-run in memory).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name repl_repro --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.repl.repro fix5|tailx|fcap|as1|rv4|pit|all

Each part writes data/research/repl/repro_<part>.json with `pass` per check; `gate()` is what the tests call (RB-1).
"""

from __future__ import annotations

import gc
import json
import math
import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.repl import common as C

TOL = 1e-9


def _close(a, b, tol=TOL) -> bool:
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


# ------------------------------------------------------------------------------------------------------------ FIX-5
def fix5() -> dict:
    """Rebuild FIX's Bybit events from altwk funding with fix.study's own functions (bars are not needed for z) and re-run
    H-FIX-5's day-cluster bootstrap; compare with data/research/fix/study.json (published -0.98 / -0.89)."""
    from ai_trader.research.fix import common as FC
    from ai_trader.research.fix import study as S

    U = S.universe()
    evs = []
    for p in sorted(FC.ALTF.glob("*.parquet")):
        ts, r = S.funding(p.stem)
        for ev in S.raw_events(p.stem, ts, r):
            if ev["tau"] is None:
                continue
            ev.update(S.event_metrics(ev, ts, r, None, U.get(p.stem, {})))
            evs.append(ev)
    E = pl.DataFrame(evs, infer_schema_length=None).with_columns((pl.col("t_on") // FC.DAY).alias("on_day"))
    E = E.with_columns(pl.len().over(["on_day", "m_prev", "m_new"]).alias("batch_n"))
    E = E.with_columns(((pl.col("r_prev").abs() >= S.CAP) & (pl.col("batch_n") < S.BATCH)).alias("event"),
                       pl.Series("seg", FC.segment(E["tau"].to_numpy()).tolist()), (pl.col("tau") // FC.DAY).alias("day"))
    E = E.filter(pl.col("event") & (pl.col("seg") != "") & (pl.col("r_tau") != 0))
    z = S.clip_log(E["P24"].to_numpy() / E["D"].to_numpy())
    E = E.with_columns(pl.Series("z", np.where(np.isnan(E["P24"].to_numpy()), np.nan, z)))
    pub = json.loads((FC.OUT / "study.json").read_text(encoding="utf-8"))["H-FIX-5"]
    out = {"checks": {}}
    for s in ("IS", "HO"):
        d = E.filter((pl.col("seg") == s) & pl.col("z").is_not_nan())
        b = S.boot(d["z"].to_numpy(), d["day"].to_numpy(), "median", 0.0)
        cm = C.cluster_mean(d["z"].to_numpy(), d["day"].to_numpy())
        ok = (b["n"] == pub[s]["n"]) and _close(b["stat"], pub[s]["stat"]) and _close(b["p_lt"], pub[s]["p_lt"])
        out["checks"][f"H-FIX-5 {s}"] = {"got": {"n": b["n"], "median_z": b["stat"], "p_lt": b["p_lt"], "cluster_t": cm.get("t")},
                                         "published": {"n": pub[s]["n"], "median_z": pub[s]["stat"], "p_lt": pub[s]["p_lt"],
                                                       "cluster_t": pub[s]["check_cluster_mean"].get("t")}, "pass": bool(ok)}
    out["pass"] = all(v["pass"] for v in out["checks"].values())
    C.save("repro_fix5.json", out)
    return out


# ------------------------------------------------------------------------------------------------------------ TAILX-1
def tailx() -> dict:
    """(1) walk_nb on TAILX's cached P1 table and z sample equals model.json's primary (+0.0571, HLN t 3.82);
    (2) the P1 origin rows of 3 coins rebuilt from the lake through tailx.data (house_frame, standardise, origin_rows) equal
    the cached tab_P1 rows."""
    from ai_trader.research.tailx import common as TC
    from ai_trader.research.tailx import data as TD
    from ai_trader.research.tailx import model as TM

    tab, zev, zz = TM.load_panel("P1")
    r = TM.walk_nb(tab, zev, zz, TC.LAKE_END)
    pub = TC.load("model.json")["primary"]["seg"]
    out = {"checks": {}}
    for s in ("llm_in_sample", "clean_holdout"):
        g, p = r["seg"][s], pub[s]
        ok = _close(g["mean_d"], p["mean_d"], 1e-8) and _close(g["t_hln"], p["t_hln"], 1e-8) and g["n_origins"] == p["n_origins"]
        out["checks"][f"H-TAILX-1 {s}"] = {"got": {k: g[k] for k in ("mean_d", "t_hln", "p_gt", "n_origins")},
                                           "published": {k: p[k] for k in ("mean_d", "t_hln", "p_gt", "n_origins")}, "pass": bool(ok)}
    lk = TD._lake()
    for sym in ("BTCUSDT", "HYPEUSDT", "AAVEUSDT"):
        rows = TD.origin_rows(sym, TD.standardise(TD.house_frame(TD.lake_bars(sym, "1h", lk))), "P1").sort("t")
        cached = tab.filter(pl.col("sym") == sym).sort("t")
        cols = ["t", "n_own", "n_tgt", "O", "N"]
        same = rows.height == cached.height and all(np.array_equal(rows[c].to_numpy(), cached[c].to_numpy()) for c in cols)
        out["checks"][f"tab_P1 rebuild {sym}"] = {"rows": rows.height, "cached": cached.height, "pass": bool(same)}
        gc.collect()
    out["pass"] = all(v["pass"] for v in out["checks"].values())
    C.save("repro_tailx.json", out)
    return out


# ------------------------------------------------------------------------------------------------------------ FCAP-2
def fcap() -> dict:
    """(1) fcap2.walk on FCAP's cached f2_panel equals fcap2.json (Brier 0.1275 -> 0.1262, HLN t 5.35);
    (2) fcap2.perp_features for 3 perps rebuilt from altwk funding + by1h equals the cached panel rows."""
    from ai_trader.research.fcap import common as FCC
    from ai_trader.research.fcap import fcap2 as F2

    P = pl.read_parquet(FCC.out("f2_panel.parquet"))
    r = F2.walk(P, True)
    pub = FCC.load("fcap2.json")["primary"]
    out = {"checks": {}}
    for s in ("llm_in_sample", "clean_holdout"):
        g, p = r[s], pub[s]
        ok = _close(g["brier_model"], p["brier_model"], 1e-9) and _close(g["brier_markov"], p["brier_markov"], 1e-9) and \
            _close(g["dm"]["t_hln"], p["dm"]["t_hln"], 1e-6)
        out["checks"][f"H-FCAP-2 {s}"] = {"got": {"brier_model": g["brier_model"], "brier_markov": g["brier_markov"], "t_hln": g["dm"]["t_hln"],
                                                  "perp_origins": g["perp_origins"]},
                                          "published": {"brier_model": p["brier_model"], "brier_markov": p["brier_markov"], "t_hln": p["dm"]["t_hln"],
                                                        "perp_origins": p["perp_origins"]}, "pass": bool(ok)}
    for sym in ("ARBUSDT", "WIFUSDT", "ONDOUSDT"):
        a = F2.perp_features(sym).sort("t")
        b = P.filter(pl.col("sym") == sym).sort("t")
        cols = ["t", "pct", "pct_fut", "dloi24", "r24z"]
        same = a.height == b.height and all(np.allclose(a[c].to_numpy(), b[c].to_numpy(), equal_nan=True) for c in cols)
        out["checks"][f"f2_panel rebuild {sym}"] = {"rows": a.height, "cached": b.height, "pass": bool(same)}
    out["pass"] = all(v["pass"] for v in out["checks"].values())
    C.save("repro_fcap.json", out)
    return out


# ------------------------------------------------------------------------------------------------------------ AS1 / RV4
def _u2_redirect():
    from ai_trader.research.untested2 import flow3s as U

    captured: dict = {}
    U.save_json = lambda name, obj: captured.setdefault(name, obj)
    U.guard = lambda p: C.out(f"u2_redirect_{p.name}")
    return U, captured


def as1() -> dict:
    """H-AS1 re-run with its own frozen function on UNTESTED-2's 3 s cache (writes redirected): +0.4358 / +0.4414 bp."""
    U, _ = _u2_redirect()
    r = U.as1()
    pub = json.loads((C.ROOT / "data/research/untested2/as1_results.json").read_text(encoding="utf-8"))
    out = {"checks": {}}
    for part in ("A", "B"):
        for h in (30, 60):
            g, p = r[part][f"h{h}"], pub[part][f"h{h}"]
            out["checks"][f"H-AS1 {part} h{h}"] = {"got": {"mean": g["mean"], "t": g["t"]}, "published": {"mean": p["mean"], "t": p["t"]},
                                                  "pass": bool(_close(g["mean"], p["mean"], 1e-9) and _close(g["t"], p["t"], 1e-9))}
    out["n_events"] = r["all"]["n_events"]
    out["pass"] = all(v["pass"] for v in out["checks"].values())
    C.save("repro_as1.json", out)
    return out


def rv4() -> dict:
    """H-RV4 re-run with its own frozen function on UNTESTED-2's 3 s cache (writes redirected): 0.85 / 0.88."""
    U, _ = _u2_redirect()
    r = U.rv4()
    pub = json.loads((C.ROOT / "data/research/untested2/rv4_results.json").read_text(encoding="utf-8"))
    out = {"checks": {}}
    for part in ("A", "B"):
        g, p = r[part], pub[part]
        out["checks"][f"H-RV4 {part}"] = {"got": {k: g[k] for k in ("median_over_pairs", "t", "n_pairs", "n_events")},
                                          "published": {k: p[k] for k in ("median_over_pairs", "t", "n_pairs", "n_events")},
                                          "pass": bool(_close(g["median_over_pairs"], p["median_over_pairs"]) and _close(g["t"], p["t"])
                                                       and g["n_events"] == p["n_events"])}
    out["pass"] = all(v["pass"] for v in out["checks"].values())
    C.save("repro_rv4.json", out)
    return out


# ------------------------------------------------------------------------------------------------------------ PIT
def pit() -> dict:
    """Point-in-time spot checks. Lake.read_asof is the reference wherever the lake holds the same instrument; Binance USDT-M
    perp funding and bars have no lake counterpart (the lake's Binance bars are ETHUSDT spot), so those sources get timing and
    internal-consistency checks instead (stated in the block header)."""
    from ai_trader.research.relx_data import prices_f64
    from ai_trader.storage.lake import Lake

    rng = np.random.default_rng(C.SEED)
    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    out: dict = {}
    # (1) DCX Bybit 5m vs lake 5m last bars (BTCUSDT, the only lake 5m symbol): close equal; invisible before known_ts
    b5 = pl.read_parquet(C.DCX5 / "BTCUSDT.parquet", columns=["ts", "close"]).filter((pl.col("ts") >= C.ms(2025, 1, 1)) & (pl.col("ts") < C.ms(2026, 9, 1)))
    rows = []
    for k in rng.choice(b5.height, 12, replace=False):
        t, c = int(b5["ts"][int(k)]), float(b5["close"][int(k)])
        ev = datetime.fromtimestamp(t / 1000, UTC)
        df = lk.read_asof("bars", ev + timedelta(minutes=10), symbols=["BTCUSDT"], start=ev, end=ev + timedelta(seconds=1),
                          filters={"venue": "bybit", "price_type": "last", "freq": "5m"}, columns=["event_ts", "close", "known_ts"])
        early = lk.read_asof("bars", ev + timedelta(minutes=4), symbols=["BTCUSDT"], start=ev, end=ev + timedelta(seconds=1),
                             filters={"venue": "bybit", "price_type": "last", "freq": "5m"}, columns=["event_ts", "close"])
        rows.append({"ts": t, "dcx": c, "lake": float(df["close"][0]) if df.height else None, "invisible_before_close": early.height == 0,
                     "pass": bool(df.height == 1 and abs(float(df["close"][0]) - c) < 1e-9 and early.height == 0)})
    out["dcx5_vs_lake5m_BTC"] = rows
    # (2) DCX Bybit 5m aggregated to 1h (last close) vs lake 1h last bars for 12 random lake perps / hours
    rows = []
    for sym in ("ETHUSDT", "SOLUSDT", "DOGEUSDT", "LINKUSDT", "AAVEUSDT", "SUIUSDT", "ENAUSDT", "HYPEUSDT", "ADAUSDT", "XRPUSDT", "AVAXUSDT", "NEARUSDT"):
        b = pl.read_parquet(C.DCX5 / f"{sym}.parquet", columns=["ts", "close"])
        t0 = int(b["ts"][int(rng.integers(5000, b.height - 5000))]) // C.H1 * C.H1
        last = b.filter(pl.col("ts") == t0 + 55 * C.MIN)
        ev = datetime.fromtimestamp(t0 / 1000, UTC)
        df = lk.read_asof("bars", ev + timedelta(hours=1, minutes=1), symbols=[sym], start=ev, end=ev + timedelta(seconds=1),
                          filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, columns=["close"])
        ok = last.height == 1 and df.height == 1 and abs(float(df["close"][0]) - float(last["close"][0])) < 1e-9
        rows.append({"sym": sym, "hour": t0, "dcx_last5m": float(last["close"][0]) if last.height else None,
                     "lake_1h": float(df["close"][0]) if df.height else None, "pass": bool(ok)})
    out["dcx5_to_1h_vs_lake1h"] = rows
    # (3) altwk Bybit funding (FIX's events) vs lake funding: visible at ts + 60 s with the same rate, invisible at ts - 1 s
    rows = []
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "SUIUSDT", "ENAUSDT", "HYPEUSDT", "LINKUSDT", "AVAXUSDT", "BNBUSDT", "TRXUSDT"):
        f = pl.read_parquet(C.ROOT / "data/research/altwk/raw/funding" / f"{sym}.parquet").sort("ts")
        k = int(rng.integers(100, f.height - 10))
        t, rate = int(f["ts"][k]), float(f["rate"][k])
        ev = datetime.fromtimestamp(t / 1000, UTC)
        a = lk.read_asof("funding", ev + timedelta(seconds=60), symbols=[sym], start=ev, end=ev + timedelta(seconds=1), columns=["rate"])
        e = lk.read_asof("funding", ev - timedelta(seconds=1), symbols=[sym], start=ev, end=ev + timedelta(seconds=1), columns=["rate"])
        rows.append({"sym": sym, "ts": t, "altwk": rate, "lake": float(a["rate"][0]) if a.height else None,
                     "pass": bool(a.height == 1 and abs(float(a["rate"][0]) - rate) < 1e-12 and e.height == 0)})
    out["altwk_funding_vs_lake"] = rows
    # (4) Binance funding timing: calc_ts within [ts, ts + 60 s] for every print; spacing grid (no lake counterpart)
    lag_bad, n = 0, 0
    for sym in C.bn_symbols():
        f = pl.read_parquet(C.BNF / f"{sym}.parquet", columns=["ts", "calc_ts"])
        d = (f["calc_ts"] - f["ts"]).to_numpy()
        lag_bad += int(np.sum((d < 0) | (d > 60_000)))
        n += len(d)
    out["binance_funding_calc_lag"] = {"prints": n, "outside_0_60s": lag_bad, "pass": lag_bad == 0}
    # (5) bn1h vs Binance 1m klines: hourly close = the hour's last 1m close, 12 random perp-hours (internal consistency)
    rows = []
    syms = sorted(p.stem for p in C.BN1H.glob("*.parquet"))
    for sym in rng.choice(syms, 12, replace=False):
        h = pl.read_parquet(C.BN1H / f"{sym}.parquet", columns=["ts", "close"]).filter(pl.col("ts") < C.ms(2026, 12, 1))
        t0 = int(h["ts"][int(rng.integers(24 * 200, h.height - 24))])
        yr = datetime.fromtimestamp(t0 / 1000, UTC).year
        k = prices_f64(pl.read_parquet(C.BNK / sym / f"{yr}.parquet").filter(pl.col("ts") == t0 + 59 * C.MIN))
        c1 = float(h.filter(pl.col("ts") == t0)["close"][0])
        rows.append({"sym": str(sym), "hour": t0, "bn1h": c1, "kline_last": float(k["close"][0]) if k.height else None,
                     "pass": bool(k.height == 1 and abs(float(k["close"][0]) - c1) <= 1e-9 * max(1.0, c1))})
    out["bn1h_vs_klines"] = rows
    # (6) flow_3s: UNTESTED-2 cache rows (AS1F's frozen input format) vs Lake.read_asof on the day partition, 10 rows
    from ai_trader.research.untested2 import flow3s as U

    rows = []
    days = sorted((U.F3 / "linear").glob("*.parquet"))
    for k in range(10):
        f = days[int(rng.integers(0, len(days)))]
        sym = U.PERPS[int(rng.integers(0, len(U.PERPS)))]
        d = pl.scan_parquet(f).filter(pl.col("symbol") == sym).select("event_ts", "mid", "ofi").collect()
        if d.height == 0:
            continue
        row = d.row(int(rng.integers(0, d.height)), named=True)
        day = datetime.fromisoformat(f.stem).replace(tzinfo=UTC)
        part = U.DayPart(lk, day, "linear")
        g = part.read_asof("flow_3s", U.AS_OF, symbols=[sym], start=row["event_ts"], end=row["event_ts"] + timedelta(seconds=1),
                           filters={"venue": "bybit", "category": "linear"}, columns=["event_ts", "mid", "ofi", "known_ts"])
        ok = g.height == 1 and g["mid"][0] == row["mid"] and g["ofi"][0] == row["ofi"] and g["known_ts"][0] <= U.AS_OF
        rows.append({"sym": sym, "event_ts": str(row["event_ts"]), "pass": bool(ok)})
        del d, g
    out["flow3s_cache_vs_lake"] = rows
    out["pass"] = all((all(r["pass"] for r in v) if isinstance(v, list) else v["pass"]) for v in out.values())
    out["n_checks"] = {k: (len(v) if isinstance(v, list) else 1) for k, v in out.items() if k != "pass"}
    C.save("repro_pit.json", out)
    return out


PARTS = {"fix5": fix5, "tailx": tailx, "fcap": fcap, "as1": as1, "rv4": rv4, "pit": pit}


def gate(parts=("fix5", "tailx", "fcap", "rv4", "pit")) -> dict:
    """RB-1: every REPL test calls this first and refuses unless each needed reproduction exists and passed."""
    res = {}
    for p in parts:
        f = C.OUT / f"repro_{p}.json"
        res[p] = bool(f.exists() and json.loads(f.read_text(encoding="utf-8")).get("pass"))
    if not all(res.values()):
        raise SystemExit(f"REPL RB-1: reproductions missing or failed: {res}")
    return res


if __name__ == "__main__":
    for a in (sys.argv[1:] or ["all"]):
        for k in (PARTS if a == "all" else [a]):
            r = PARTS[k]()
            print(k, json.dumps(C.jsonable({kk: vv for kk, vv in r.items() if kk in ("pass", "checks", "n_checks")}), default=str)[:3000], flush=True)
            gc.collect()
