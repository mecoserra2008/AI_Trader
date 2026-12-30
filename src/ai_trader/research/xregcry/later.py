"""XREGCRY IP-1 later read OSA-CORR-2160-L (frozen at the premise commit; registered with the block when the premise's stated
holdout power of OSA-CORR-2160 is below 0.5).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name xregcry_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.xregcry.later read [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.xregcry.later record <registration commit>

Refuses before 2027-07-06 00:00 UTC, unless the XREGCRY premise passed (RB-1), and when a pinned function or the constants
changed since the premise (--allow-changed runs anyway and records every changed pin as a deviation).

Data: Lake.read_asof('bars', 2027-07-06 01:00 UTC), Bybit LAST 1h, bars opening 2026-07-01 .. before 2027-07-01 and closing by
the read time; universe = BTCUSDT plus the crypto linear perps of Lake.read_asof('instruments', same time) (symbol_type '' or
innovation; pegged tokens and SPYUSDT out) with bars in the window. Panel arithmetic = stresscorr.data.build_panel's (filler runs
of >= 3 h invalid, grid log returns); stress clock = gateaud.corr.stress_flags on the panel's BTC (H-AUD-CORR's definition).
Statistic: OSA-CORR-2160's frozen segment (xregcry.data.osa_rows + xregcry.run.osa_segment, seed SEED + 900) on Monday origins
2027-01-04 .. 2027-05-31 (the outcome window ends by 2027-06-30). Supports iff the mean per-origin Spearman gain of L2160 over
the live 720 h L is > 0 with decisive p (max of the circular block bootstrap and the Newey-West p) < 0.05; contradicts iff the
larger one-sided 95 % upper bound is below 0; inconclusive otherwise, with fewer than 15 scored origins, or (run false) when BTC
has no bar opening on or after 2027-06-30. One clean_holdout row. Read regardless of the parent's verdict.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.xregcry import common as C
from ai_trader.research.xregcry import data as D

L_ORIGINS = (C.ms(2027, 1, 4), C.ms(2027, 6, 1))     # Monday origins 2027-01-04 .. 2027-05-31
L_GRID = (C.ms(2026, 7, 1), C.ms(2027, 7, 1))        # panel grid (stress clock burn-in and the 2,160 h window before the first origin)
L_READ = C.ms(2027, 7, 6)
L_AS_OF = C.ms(2027, 7, 6, 1)
L_LAST_BAR = C.ms(2027, 6, 30)
L_MIN_ORIGINS = 15
L_SEED = C.SEED + 900
PINS = ("xregcry.data.osa_rows", "xregcry.data.per_origin", "xregcry.run.osa_segment", "xregcry.common.mean_test", "stresscorr.common.mean_test",
        "stresscorr.common.hac_se_mean", "stresscorr.common.circ_block_index", "stresscorr.data.pearson_cols", "stresscorr.data.pair_counts",
        "stresscorr.data._var_ratio", "stresscorr.data.mondays", "stresscorr.data.valid_bars", "gateaud.corr.stress_flags", "gateaud.corr._pearson_cols",
        "xregcry.later.corr_l", "xregcry.later.lake_panel", "constants")


def _now_ms() -> int:
    from ai_trader.core.time import now

    return int(now().timestamp() * 1000)


def lake_crypto(as_of_ms: int, start_ms: int, end_ms: int) -> list[str]:
    """Crypto linear perps (instruments as of as_of; symbol_type '' or innovation; pegged and SPYUSDT out) with Bybit LAST 1h
    lake bars opening in [start_ms, end_ms)."""
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    inst = lk.read_asof("instruments", C.dt(as_of_ms), columns=["symbol", "category", "symbol_type"]).filter(pl.col("category") == "linear")
    ty = dict(zip(inst["symbol"].to_list(), inst["symbol_type"].to_list(), strict=True))
    b = lk.read_asof("bars", C.dt(as_of_ms), start=C.dt(start_ms), end=C.dt(end_ms), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                     columns=["symbol"])
    s = sorted(b["symbol"].unique().to_list())
    return [x for x in s if ty.get(x) in ("", "innovation") and x not in C.PEGGED and x not in C.EXCLUDED]


def lake_panel(symbols: list[str], t0: int, t1: int, as_of_ms: int) -> dict:
    """stresscorr.data.build_panel's arithmetic on lake bars: R (grid log returns; bars inside filler runs of >= 3 h invalid),
    BTC first, first = index of the first finite return; bars must close by as_of."""
    from ai_trader.research.stresscorr.data import valid_bars
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '400MB'")
    lk.con.execute("SET threads = 1")
    syms = [C.BTC] + sorted(s for s in symbols if s != C.BTC)
    ts = np.arange(t0, t1, C.H1, dtype=np.int64)
    T = len(ts)
    R = np.full((T, len(syms)), np.nan)
    last = {}
    for j, s in enumerate(syms):
        b = lk.read_asof("bars", C.dt(as_of_ms), symbols=[s], start=C.dt(t0), end=C.dt(t1), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                         columns=["event_ts", "open", "high", "low", "close", "turnover"])
        if b.height == 0:
            continue
        df = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).filter(pl.col("ts") + C.H1 <= as_of_ms)
        df = df.select("ts", "open", "high", "low", "close", pl.col("turnover").alias("qv")).sort("ts").unique("ts", keep="last").sort("ts")
        if df.height == 0:
            continue
        v = valid_bars(df)
        t = df["ts"].to_numpy().astype(np.int64)
        keep = v & ((t - t0) % C.H1 == 0) & (t >= t0) & (t < t1)
        cl = np.full(T, np.nan)
        cl[((t[keep] - t0) // C.H1).astype(np.int64)] = df["close"].to_numpy()[keep]
        R[1:, j] = np.log(cl[1:] / cl[:-1])
        last[s] = int(t.max())
    first = np.array([int(np.argmax(np.isfinite(R[:, j]))) if np.isfinite(R[:, j]).any() else T for j in range(len(syms))])
    return {"venue": "lake_bybit", "symbols": syms, "ts": ts, "R": R, "first": first, "last": last}


def premise_info() -> dict:
    """Counts at registration (no outcome): the lake's crypto 1h perps with bars in 2026-12 and those with a bar before
    2026-12-05 (>= 720 h of history at the first origin if they keep trading)."""
    as_of = C.ms(2026, 12, 30, 6)
    dec = lake_crypto(as_of, C.ms(2026, 12, 1), C.ms(2026, 12, 29))
    early = set(lake_crypto(as_of, C.ms(2026, 7, 1), C.ms(2026, 12, 5)))
    return {"lake_crypto_dec": dec, "n_dec": len(dec), "n_with_720h_by_2027_01_04": len([s for s in dec if s in early]),
            "origins": int(len(_mondays(*L_ORIGINS))), "read": C.iso(L_READ)}


def _mondays(lo: int, hi: int) -> np.ndarray:
    from ai_trader.research.stresscorr.data import mondays

    return mondays(lo, hi)


def _pins_now() -> dict:
    from ai_trader.research.gateaud import corr as G
    from ai_trader.research.stresscorr import common as SC
    from ai_trader.research.stresscorr import data as SD
    from ai_trader.research.xregcry import run as R

    m = {"xregcry.data.osa_rows": D.osa_rows, "xregcry.data.per_origin": D.per_origin, "xregcry.run.osa_segment": R.osa_segment,
         "xregcry.common.mean_test": C.mean_test, "stresscorr.common.mean_test": SC.mean_test, "stresscorr.common.hac_se_mean": SC.hac_se_mean,
         "stresscorr.common.circ_block_index": SC.circ_block_index, "stresscorr.data.pearson_cols": SD.pearson_cols, "stresscorr.data.pair_counts": SD.pair_counts,
         "stresscorr.data._var_ratio": SD._var_ratio, "stresscorr.data.mondays": SD.mondays, "stresscorr.data.valid_bars": SD.valid_bars,
         "gateaud.corr.stress_flags": G.stress_flags, "gateaud.corr._pearson_cols": G._pearson_cols, "xregcry.later.corr_l": corr_l,
         "xregcry.later.lake_panel": lake_panel}
    out = {k: C.src_sha(f) for k, f in m.items()}
    out["constants"] = C.src_sha(C)
    return out


def corr_l(allow_changed: bool = False) -> dict:
    """OSA-CORR-2160-L: the frozen statistic on the lake's Bybit crypto 1h perps, 2027-01-04 .. 05-31 origins."""
    if _now_ms() < L_READ:
        raise SystemExit(f"OSA-CORR-2160-L: refuses before {C.iso(L_READ)}")
    pr = C.gate()
    now = _pins_now()
    changed = sorted(k for k in PINS if pr["pins"].get(k) != now.get(k))
    if changed and not allow_changed:
        raise SystemExit(f"OSA-CORR-2160-L: pinned code changed since the premise: {changed} (use --allow-changed to record deviations)")
    syms = lake_crypto(L_AS_OF, *L_GRID)
    P = lake_panel(syms, *L_GRID, L_READ)
    from ai_trader.research.gateaud.corr import stress_flags
    from ai_trader.research.xregcry.run import osa_segment

    st = stress_flags({"R": P["R"][:, :1]})
    run_ok = bool(P["last"].get(C.BTC, 0) >= L_LAST_BAR)
    rows = D.osa_rows(P, st, *L_ORIGINS, with_target=True)
    rows.write_parquet(C.guard(C.OUT / "later_corr_rows.parquet"), compression="zstd")
    r = osa_segment(rows, L_SEED)
    if not run_ok or r["origins"] < L_MIN_ORIGINS:
        verdict = "inconclusive"
    else:
        verdict = "supports" if r["pass"] else ("contradicts" if r["fail"] else "inconclusive")
    out = {"verdict": verdict, "run": run_ok, "deviations": changed, "symbols": len(syms), "segment": r, "read_at": datetime.now(UTC).isoformat(timespec="seconds")}
    C.save("res_later_corr.json", out)
    return out


def record(reg_commit: str) -> dict:
    r = C.load("res_later_corr.json")
    s = r["segment"]
    t = s["test"]
    m = {"registered": reg_commit, "run": r["run"], "deviations": r["deviations"], "symbols": r["symbols"], "origins": s["origins"],
         "coin_origins": s["coin_origins"], "test": t, "breakeven_switch_share": s["breakeven_switch_share"], "arms": s["arms"],
         "family": C.FAMILY["OSA-CORR-2160-L"]}
    note = (f"XREGCRY OSA-CORR-2160-L (later read, lake Bybit crypto 1h, origins 2027-01-04 .. 05-31): {r['verdict']}; mean per-origin Spearman gain "
            f"of L2160 over L {t.get('mean')}, decisive p {t.get('decisive_p')} (HAC {t.get('p_hac')}), {s['origins']} origins, {s['coin_origins']} coin-origins")
    return C.record("OSA-CORR-2160-L", "clean_holdout", r["verdict"], m, note=note, data="data/research/xregcry/res_later_corr.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "read":
        print(corr_l(allow_changed="--allow-changed" in a)["verdict"])
    elif a and a[0] == "record":
        print(record(a[1]))
    elif a and a[0] == "info":
        print(premise_info())
