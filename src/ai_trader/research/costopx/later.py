"""COSTOPX later reads, frozen at the COSTOPX premise commit (registered with block COSTOPX before any statistic and before any
2027 data): REP-COSTOP-L (the 2027 H1 Bybit co-stop level) and, when the premise's IP-1 asks for it, MEC-COSTOP-TRAIL-L (the
trailing forecast's 2027 H1 error).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name costopx_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costopx.later read [--allow-changed] [--record]

Data: Lake.read_asof('bars', 2027-07-30 00:00 UTC), Bybit LAST 1h closes of BTCUSDT and the 22 coins of L_SET (H-AUD-CORR's HO
crypto coins: the symbols with a scored row in gateaud's HO origins 2026-07-06 .. 11-23, pegged tokens out), hourly grid from
2020-09-01 (gateaud.corr.load_panel's arithmetic restricted to these symbols). Rows = gateaud.corr.classify_all (the live 720 h
same-bet class at each Monday origin) + gateaud.corr.outcomes (co-stops: BTC and the coin both down > 2 trailing 720 h sd in the
same hour over the next 720 h; BTC down hours), Monday origins 2021-01-04 .. 2027-06-28. Per-origin aggregates as
costopx.data.per_origin (stress_corr not null; non-btc_beta vs btc_beta and not unknown).

REP-COSTOP-L: the pooled ratio over origins 2027-01-04 .. 06-28 with killfut.costop.ratio_boot's circular block bootstrap (block
min(8, T // 4), 2,000 draws, seed SEED + 800). Supports iff ratio < 0.86 and q95 < 0.86; contradicts iff q05 > 0.86; inconclusive
otherwise, or (run false) with fewer than 20 scored origins, fewer than 15 L_SET coins scored in the window, or BTC without a bar
opening on or after 2027-07-28.

MEC-COSTOP-TRAIL-L: costopx.common.ho_cell on the same aggregates with [lo, hi) = the 2027 origins: F = the trailing 52-week ratio
of closed origins at 2027-01-04, X = the expanding ratio (every closed origin from 2021-01-04), Y = the 2027 pooled ratio; supports
iff the 90 % circular-block interval of ln F / Y lies inside [ln 0.8, ln 1.25] and |ln F / Y| < |ln X / Y|; contradicts iff it
lies wholly outside on one side; same run conditions.

Refuses before 2027-07-30 00:00 UTC, unless the COSTOPX premise passed (RB-1), and when a pinned function or the constants changed
(--allow-changed runs anyway and records every changed pin as a deviation). One clean_holdout row per id; read once, regardless of
the parents' verdicts.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C

L_SET = ("AAVEUSDT", "ADAUSDT", "ATOMUSDT", "AVAXUSDT", "BCHUSDT", "BNBUSDT", "DOGEUSDT", "DOTUSDT", "ENAUSDT", "ETCUSDT", "ETHUSDT",
         "FILUSDT", "HYPEUSDT", "LINKUSDT", "LTCUSDT", "NEARUSDT", "SOLUSDT", "SUIUSDT", "TRXUSDT", "UNIUSDT", "XLMUSDT", "XRPUSDT")
BTC = "BTCUSDT"
GRID_FROM = C.ms(2020, 9, 1)
ROWS_FROM = C.ms(2021, 1, 4)
LDIR = C.OUT / "later"
SEED_L = C.SEED + 800
LAST_BAR = C.ms(2027, 7, 28)
PINS: dict[str, str] = {          # sha256 of the pinned sources at the premise (premise.pins())
    "costopx.common.ratio_of": "51a2724d34ab3bcee8525247fdf1b69aa7d2f7bc8eace328ef62fb522648c35f",
    "costopx.common.window_ratio": "c7446d8e80b0bbcd1e6fdeddeb07c67c94f63b3efc5964bc41c7a04f3cd876d5",
    "costopx.common.trailing": "eedca88117e7816da25c39fc939d18ebf84a67466e9cc3a4ff1148a68511a880",
    "costopx.common.ho_cell": "e5eb913684f96f1db309eb84b710483073df8682d46c501b9af16f6210c572e8",
    "costopx.data.per_origin": "657bb6f76dba67ed73ca38b3c42518905fd7b80106a1f1c399ffb07d7900a66c",
    "costopx.later.lake_panel": "cccae4c8c0ac666adcc3a910ef77eed7a171fd30f3449d53a4f8b8fb060a8fa9",
    "costopx.later.lake_rows": "6dbb6c161df6aff52ac7f675e1577c9eac32fc67b162b4a5882b4a21f3bd8c4a",
    "costopx.later.read_l": "b2dfdf5bec34e22689d9c8f4a186a6a56f68e6b90aeb9f4f9f1bd065412cbf87",
    "gateaud.corr.classify_all": "2ad15084848af82ed0423354c8a074e1a923f7562f6a249c03228607d36c95dc",
    "gateaud.corr.outcomes": "1ec75c0343f0856597924098df5ff5bf972955dc7584b10cef70a67e9da72ccf",
    "gateaud.corr.stress_flags": "62f1f5dbf4c0fa775aa3b4993683b6099158a7e547a9a01af5d6d9e393d24f54",
    "gateaud.corr._pearson_cols": "66d16dc937680b83248fa41502c5a85d39038d07b27b071929ca0c78a057b8d7",
    "gateaud.common.mondays": "2da108cb1ba5da0d630ac50888598015c14116435aa723b6d7e6541361dbf832",
    "killfut.costop.ratio_boot": "302817cedd24fb993b7013705d5e662525d0aeef64c20ebca719745c27debe63",
    "stresscorr.common.block_len": "96c354682b92c2f0bf5d78e9f2b92140d28a55ff5b7a29c2f878e9eae26bab6e",
    "stresscorr.common.circ_block_index": "d2fd779066d99bc98b78634bc066aa79ba6af9519442f533f09a774245657354",
    "constants": "L_ORIGINS=(1799020800000, 1814227200000);L_READ=1816905600000;L_BAR=0.86;L_MIN_ORIGINS=20;L_MIN_COINS=15;LO=-0.2231435513142097;HI=0.22314355131420976;TRAIL_W=31449600000;W_OUT=2592000000;SEED=20261600;B=2000;SET=AAVEUSDT,ADAUSDT,ATOMUSDT,AVAXUSDT,BCHUSDT,BNBUSDT,DOGEUSDT,DOTUSDT,ENAUSDT,ETCUSDT,ETHUSDT,FILUSDT,HYPEUSDT,LINKUSDT,LTCUSDT,NEARUSDT,SOLUSDT,SUIUSDT,TRXUSDT,UNIUSDT,XLMUSDT,XRPUSDT;CORR_W=720;CORR_MIN_OBS=300;CORR_THR=0.7;CORR_STRESS_LOOKBACK=2160;CORR_MIN_STRESS=30",
}


def lake_panel(as_of: datetime, symbols=L_SET, t0: int = GRID_FROM) -> dict:
    """gateaud.corr.load_panel's arithmetic on BTC + symbols: lake Bybit LAST 1h closes as of `as_of`, hourly grid from t0, grid
    log returns ln(c_h / c_{h-1}) where both bars exist; first = index of the first finite return."""
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '500MB'")
    lk.con.execute("SET threads = 1")
    syms = [BTC] + sorted(s for s in symbols if s != BTC)
    b = lk.read_asof("bars", as_of, symbols=syms, start=C.dt(t0), filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                     columns=["symbol", "event_ts", "close"])
    b = b.with_columns(pl.col("event_ts").dt.epoch("ms").alias("ts")).filter(pl.col("close") > 0).select("symbol", "ts", "close")
    t1 = int(b["ts"].max())
    ts = np.arange(t0, t1 + C.H1, C.H1, dtype=np.int64)
    R = np.full((len(ts), len(syms)), np.nan, dtype=np.float64)
    for j, s in enumerate(syms):
        g = b.filter(pl.col("symbol") == s).sort("ts").unique("ts", keep="last").sort("ts")
        if g.height == 0:
            continue
        tt = g["ts"].to_numpy()
        ok = (tt >= t0) & ((tt - t0) % C.H1 == 0)
        cl = np.full(len(ts), np.nan)
        cl[((tt[ok] - t0) // C.H1).astype(np.int64)] = g["close"].to_numpy()[ok]
        lr = np.full(len(ts), np.nan)
        lr[1:] = np.log(cl[1:] / cl[:-1])
        R[:, j] = lr
    first = np.array([np.argmax(np.isfinite(R[:, j])) if np.isfinite(R[:, j]).any() else len(ts) for j in range(len(syms))])
    return {"symbols": syms, "ts": ts, "R": R, "first": first, "last_btc_bar": int(b.filter(pl.col("symbol") == BTC)["ts"].max())}


def lake_rows(P: dict, lo: int = ROWS_FROM, hi: int = C.L_ORIGINS[1]) -> pl.DataFrame:
    """H-AUD-CORR's rows on the panel: gateaud.corr.classify_all + gateaud.corr.outcomes for Monday origins in [lo, hi)."""
    from ai_trader.research.gateaud import corr as G

    cls = G.classify_all(P, lo, hi)
    return G.outcomes(P, cls)


def read_l(allow_changed: bool = False, now_ms: int | None = None, record: bool = False, P: dict | None = None) -> dict:
    from ai_trader.research.killfut import costop as K

    from . import data as D
    from . import premise as PR

    now_ms = int(datetime.now(UTC).timestamp() * 1000) if now_ms is None else now_ms
    if now_ms < C.L_READ:
        raise SystemExit("COSTOPX later reads: refuse to read before 2027-07-30 00:00 UTC")
    pr = C.gate()
    cur = PR.pins()
    ref = PINS or pr["pins"]
    changed = sorted(k for k in set(cur) | set(ref) if cur.get(k) != ref.get(k))
    if changed and not allow_changed:
        raise SystemExit(f"COSTOPX later reads: pinned functions changed {changed} (rerun with --allow-changed to record them as deviations)")
    P = lake_panel(C.L_AS_OF) if P is None else P
    df = lake_rows(P)
    lo, hi = C.L_ORIGINS
    w = df.filter((pl.col("origin") >= lo) & (pl.col("origin") < hi) & pl.col("stress_corr").is_not_null())
    A = D.per_origin(df)
    n_orig = int(((A["o"] >= lo) & (A["o"] < hi)).sum())
    coins = int(w["symbol"].n_unique())
    run_ok = bool(n_orig >= C.L_MIN_ORIGINS and coins >= C.L_MIN_COINS and P["last_btc_bar"] >= LAST_BAR)
    res = {"origins": n_orig, "coins": coins, "last_btc_bar": C.iso(P["last_btc_bar"]), "run": run_ok, "deviations": changed}
    rb = K.ratio_boot(df, lo, hi, SEED_L) if run_ok else {}
    if not run_ok:
        v_rep = v_mec = "inconclusive"
        mec = {}
    else:
        r, q05, q95 = rb["ratio"], rb["ratio_q05"], rb["ratio_q95"]
        v_rep = "supports" if (r < C.L_BAR and q95 < C.L_BAR) else ("contradicts" if q05 > C.L_BAR else "inconclusive")
        mec = C.ho_cell(*D.agg_arrays(A), lo, hi, SEED_L + 1)
        v_mec = "supports" if mec["pass"] else ("contradicts" if mec["contra"] else "inconclusive")
    res |= {"REP-COSTOP-L": {"ratio_boot": rb, "verdict": v_rep}, "MEC-COSTOP-TRAIL-L": {"cell": mec, "verdict": v_mec}}
    p = C.guard(LDIR / "res_later.json")
    p.write_text(json.dumps(C.jsonable(res), indent=1), encoding="utf-8", newline="\n")
    if record:
        base = {"origins": n_orig, "coins": coins, "run": run_ok, "deviations": changed}
        C.record("REP-COSTOP-L", "clean_holdout", v_rep, base | {k: rb.get(k) for k in ("ratio", "ratio_q05", "ratio_q95", "block")},
                 note="COSTOPX later read REP-COSTOP-L (frozen at the premise; one read)", data="data/research/costopx/later/res_later.json")
        reg = C.origin_registry()
        if "MEC-COSTOP-TRAIL-L" in reg:
            C.record("MEC-COSTOP-TRAIL-L", "clean_holdout", v_mec, base | {k: mec.get(k) for k in ("e_trail", "e_exp", "ci90", "F_trail", "F_exp", "Y")},
                     note="COSTOPX later read MEC-COSTOP-TRAIL-L (frozen at the premise; one read)", data="data/research/costopx/later/res_later.json",
                     registry=reg)
    return res


if __name__ == "__main__":
    if sys.argv[1:2] == ["read"]:
        r = read_l(allow_changed="--allow-changed" in sys.argv, record="--record" in sys.argv)
        print(r["REP-COSTOP-L"]["verdict"], r["MEC-COSTOP-TRAIL-L"]["verdict"], r["origins"], r["coins"])
