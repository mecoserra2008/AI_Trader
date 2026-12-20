"""DCXT Part C: the DC engine battery on the BlackBull cTrader cache (data/raw/blackbull_cache, scripts/ctrader/cache_extract.py).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcxt_cache minutes NAS100 XAUUSD ...   -> t1 per-minute aggregates
    ... spread  NAS100 ...                -> hour-of-week (New York) spread model from the symbol's own pre-cutoff t1 minutes
    ... bars    NAS100 ...                -> BC bars (m1 bid + model spread, S1 and S2) and TC bars (t1 mid, real spread)
    ... run     --set BC --sym NAS100 --comm C6 --spr S1 --tf 1m 5m 15m 1h        -> runs/C_BC_<SYM>_<comm>_<spr>_<tf>.*
    ... run     --set TC --sym NAS100 --comm C6 --tf 1m 5m 15m 1h                 -> runs/C_TC_<SYM>_<comm>_<tf>.*
    ... eval    (same selectors)          -> eval/C_*.json (DCX validation battery; day arrays for calendar pooling)

Registered in research/hypotheses.yaml (block "DCXT Part C", H-DCXT-C1..C7, commit 036ccff) before any of this ran:
  * BC: m1 BID bars; mid OHLC = bid x (1 + hs_med(cell)); hs_fill / hs_med / hs_p90 per minute = the model of the minute's
    hour-of-week cell in New York time, fitted on the symbol's OWN t1 minutes dated < 2026-07-01 (median over minutes per
    cell; < 30 minutes -> same NY hour over all days -> global median). S2 = all half-spreads x 2. USOIL.F / UKBRENT.F
    have no t1: assumed flat full spread 5 bp (hs 2.5 bp, p90 3.75 bp), flagged.
  * TC: t1 -> Part B per-minute aggregates (streamed one parquet row group = one day at a time) -> Part B bars.
  * sessions, segments (holes > 5 days), warm-up, swap, C0 / C6 and the engine are Part B's (dcxt_ticks, dcxt_study).
  * split: always the knowledge cutoff; series that end before it have an empty holdout (entirely llm_in_sample).
"""

from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ai_trader.research import dcx_eval as E
from ai_trader.research import dcxt_data as D
from ai_trader.research import dcxt_eval as V
from ai_trader.research import dcxt_study as St
from ai_trader.research import dcxt_ticks as K

CACHE = D.A.ROOT / "data" / "raw" / "blackbull_cache"
OUT = D.OUT / "cache"
RUNS = St.RUNS
EVAL = V.EVAL
DAY = D.DAY
CUTOFF_MS = D.CUTOFF_MS
M1 = 60_000
TFS = ("1m", "5m", "15m", "1h")
TFK = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}
BC_SYMS = ("NAS100", "SPX500", "XAUUSD", "USOIL.F", "UKBRENT.F", "EURUSD")
TC_SYMS = ("NAS100", "SPX500", "XAUUSD", "EURUSD")
NO_T1_HS = {"hs_fill": 2.5e-4, "hs_med": 2.5e-4, "hs_p90": 3.75e-4}     # registered assumption (5 bp full spread), oil only
CONTRACT = {**K.CONTRACT, "EURUSD": 100_000.0}
MIN_CELL_MIN = 30
SPR_MULT = {"S1": 1.0, "S2": 2.0}
_SHORT = V.schemes_short
_DCX_SCHEMES = E.schemes          # captured at import (dcxt_eval.patched swaps E.schemes during evaluation)


def refuse_spy(syms) -> None:
    for s in syms:
        if "SPY" in s.upper():
            raise ValueError(f"{s}: SPY / SPYUSDT is never used (standing rule)")


# ------------------------------------------------------------------ t1 -> per-minute aggregates


def fill_one_sided(d: pl.DataFrame, last: tuple | None) -> tuple[pl.DataFrame, tuple | None]:
    """cTrader cache ticks are one-sided updates: a 0 bid / ask means "this side did not change". Forward-fill each side from
    its last quote inside the same session (gap <= 15 min; `last` = (t, bid, ask) carried from the previous day); a side
    never seen in the session stays null (the caller drops the row). DEVIATION from Part B's drop rule, found before any
    result (diary 2026-12-20). d: (t ms, bid, ask) sorted by t."""
    d = d.with_columns(pl.when(pl.col("bid") > 0).then(pl.col("bid")).alias("bid"), pl.when(pl.col("ask") > 0).then(pl.col("ask")).alias("ask"))
    carry = last is not None and d.height > 0 and d["t"][0] - last[0] <= K.GAP_MS
    if carry:
        d = pl.concat([pl.DataFrame({"t": [last[0]], "bid": [last[1]], "ask": [last[2]]}, schema=d.schema), d])
    d = d.with_columns((pl.col("t").diff().fill_null(0) > K.GAP_MS).cum_sum().alias("sid"))
    d = d.with_columns(pl.col("bid").forward_fill().over("sid"), pl.col("ask").forward_fill().over("sid")).drop("sid")
    if carry:
        d = d.slice(1)
    if d.height:
        last = (int(d["t"][-1]), d["bid"][-1], d["ask"][-1])          # values after the in-session fill (None if never seen)
    return d, last


def t1_minutes(sym: str) -> dict:
    """Stream t1.parquet one row group (= one UTC day) at a time -> Part B per-minute aggregates."""
    refuse_spy([sym])
    f = pq.ParquetFile(CACHE / sym / "t1.parquet")
    parts, tick, last = [], None, None
    info = {"row_groups": f.metadata.num_row_groups, "rows": 0, "ticks": 0, "dupes": 0, "one_sided": 0, "unknown_side_dropped": 0, "crossed": 0}
    for i in range(f.metadata.num_row_groups):
        d = pl.from_arrow(f.read_row_group(i))
        info["rows"] += d.height
        d = d.with_columns(pl.col("time_utc").dt.epoch("ms").alias("t")).select("t", "bid", "ask").drop_nulls().sort("t", maintain_order=True)
        n0 = d.height
        d = d.unique(maintain_order=True)
        info["dupes"] += n0 - d.height
        info["one_sided"] += int(((d["bid"] <= 0) | (d["ask"] <= 0)).sum())
        d, last = fill_one_sided(d, last)
        n1 = d.height
        d = d.drop_nulls()
        info["unknown_side_dropped"] += n1 - d.height
        ok = (pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid"))
        info["crossed"] += d.filter(~ok).height
        d = d.filter(ok)
        if not d.height:
            continue
        if tick is None and d.height > 100:
            v = np.unique(np.round(d["bid"].to_numpy(), 8))
            dv = np.diff(v)
            tick = float(np.min(dv[dv > 1e-9])) if np.any(dv > 1e-9) else 1e-8
        info["ticks"] += d.height
        parts.append(K.minute_agg(d))
    m = pl.concat(parts).sort("ts")
    if m["ts"].n_unique() != m.height:
        m = m.group_by("ts", maintain_order=True).agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(),
                                                      pl.col("n").sum(), pl.col("t_first").min(), pl.col("t_last").max(), pl.col("hs_first").first(),
                                                      pl.col("hs_last").last(), pl.col("hs_med").median(), pl.col("hs_p90").max())
    d = OUT / "minutes"
    d.mkdir(parents=True, exist_ok=True)
    m.write_parquet(d / f"{sym}_t1.parquet")
    info.update({"tick": tick, "minutes": m.height, "first": int(m["ts"].min()), "last": int(m["ts"].max())})
    (d / f"{sym}_t1.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    return info


# ------------------------------------------------------------------ spread model


def how_ny(ts_ms: np.ndarray) -> np.ndarray:
    """Hour-of-week in America/New_York local time, Monday 00:00 = 0."""
    s = pl.Series("ts", ts_ms).cast(pl.Datetime("ms")).dt.replace_time_zone("UTC").dt.convert_time_zone("America/New_York")
    return ((s.dt.weekday() - 1) * 24 + s.dt.hour()).cast(pl.Int64).to_numpy()


def fit_spread(sym: str) -> dict:
    """Registered model: per NY hour-of-week cell, median over in-sample tick-minutes of hs_first / hs_med / hs_p90."""
    if not (OUT / "minutes" / f"{sym}_t1.parquet").exists():
        model = {"symbol": sym, "measured": False, "assumption": "flat 5 bp full spread (registered, no t1 in the cache)",
                 "cells": {k: [v] * 168 for k, v in NO_T1_HS.items()}}
    else:
        m = pl.read_parquet(OUT / "minutes" / f"{sym}_t1.parquet")
        m = m.with_columns(pl.Series("how", how_ny(m["ts"].to_numpy()))).with_columns((pl.col("how") % 24).alias("hod"))
        ins, ho = m.filter(pl.col("ts") < CUTOFF_MS), m.filter(pl.col("ts") >= CUTOFF_MS)
        cols = {"hs_fill": "hs_first", "hs_med": "hs_med", "hs_p90": "hs_p90"}
        g = ins.group_by("how").agg([pl.col(c).median().alias(k) for k, c in cols.items()] + [pl.len().alias("n")])
        gh = ins.group_by("hod").agg([pl.col(c).median().alias(k) for k, c in cols.items()])
        glob = {k: float(ins[c].median()) for k, c in cols.items()}
        cells, src = {k: [None] * 168 for k in cols}, [None] * 168
        gd = {r["how"]: r for r in g.iter_rows(named=True)}
        hd = {r["hod"]: r for r in gh.iter_rows(named=True)}
        for h in range(168):
            r = gd.get(h)
            if r and r["n"] >= MIN_CELL_MIN:
                src[h] = "cell"
                for k in cols:
                    cells[k][h] = float(r[k])
            elif h % 24 in hd:
                src[h] = "hod"
                for k in cols:
                    cells[k][h] = float(hd[h % 24][k])
            else:
                src[h] = "global"
                for k in cols:
                    cells[k][h] = glob[k]
        model = {"symbol": sym, "measured": True, "fit_minutes": ins.height, "fit_first": int(ins["ts"].min()) if ins.height else None,
                 "fit_last": int(ins["ts"].max()) if ins.height else None, "cells": cells, "source": src,
                 "n_cell": sum(s == "cell" for s in src), "n_hod": sum(s == "hod" for s in src), "n_global": sum(s == "global" for s in src),
                 "is_median_full_bp": 2e4 * glob["hs_med"], "is_fill_median_bp": 2e4 * glob["hs_fill"]}
        if ho.height:      # check only (registered): the measured post-cutoff spread vs what the model predicts for those minutes
            pred = np.array(cells["hs_med"])[ho["how"].to_numpy()]
            model["ho_check"] = {"minutes": ho.height, "measured_median_full_bp": 2e4 * float(ho["hs_med"].median()),
                                 "model_median_full_bp": 2e4 * float(np.median(pred)),
                                 "measured_fill_median_bp": 2e4 * float(ho["hs_first"].median())}
    d = OUT / "spread"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{sym}.json").write_text(json.dumps(model, indent=1), encoding="utf-8")
    return model


# ------------------------------------------------------------------ bars


def finish(b: pl.DataFrame, sym: str) -> pl.DataFrame:
    cs = CONTRACT.get(sym, 1.0)
    return b.with_columns(pl.lit(K.TURN_SENTINEL).alias("turnover"), (K.COMM_SIDE_USD / (cs * pl.col("close"))).alias("comm6"),
                          (2e4 * pl.col("hs_med")).alias("spread_med_bp"), (2e4 * pl.col("hs_p90")).alias("spread_p90_bp")).select(
        "ts", "open", "high", "low", "close", "volume", "turnover", "hs_fill", "hs_med", "hs_p90", "comm6", "spread_med_bp", "spread_p90_bp", "sess")


def write_bars(name: str, sym: str, m1: pl.DataFrame, meta: dict) -> dict:
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "symbol": sym, "set": name, "session_minutes": m1.height, "sessions": int(m1["sess"].n_unique()),
            "first_ms": int(m1["ts"].min()), "last_ms": int(m1["ts"].max()), "bars": {}, "contract": CONTRACT.get(sym, 1.0)}
    for tf, k in TFK.items():
        b = finish(K.aggregate(m1, k), sym)
        b.write_parquet(out / f"{tf}.parquet")
        meta["bars"][tf] = b.height
    live = m1.filter(pl.col("volume") > 0)
    meta["spread_bp"] = {"median_full": float(2e4 * live["hs_med"].median()), "fill_median_full": float(2e4 * live["hs_fill"].median())}
    K.rollovers(meta["first_ms"], meta["last_ms"]).write_parquet(out / "swap.parquet")
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def build_tc(sym: str) -> dict:
    m = pl.read_parquet(OUT / "minutes" / f"{sym}_t1.parquet")
    info = json.loads((OUT / "minutes" / f"{sym}_t1.json").read_text(encoding="utf-8"))
    return write_bars(f"TC_{sym}", sym, K.session_minutes(m), {"source": "t1", "tick": info["tick"], "tick_minutes": m.height})


def build_bc(sym: str, spr: str) -> dict:
    refuse_spy([sym])
    model = json.loads((OUT / "spread" / f"{sym}.json").read_text(encoding="utf-8"))
    mult = SPR_MULT[spr]
    cells = {k: np.asarray(v, float) * mult for k, v in model["cells"].items()}
    b = pl.read_parquet(CACHE / sym / "m1.parquet").with_columns(pl.col("time_utc").dt.epoch("ms").alias("ts")).sort("ts")
    b = b.unique("ts", keep="first", maintain_order=True).filter((pl.col("low") > 0) & (pl.col("high") >= pl.col("low")))
    v = np.unique(np.round(b["close"].to_numpy()[:200_000], 8))
    dv = np.diff(v)
    tick = float(np.min(dv[dv > 1e-9])) if np.any(dv > 1e-9) else 1e-8
    h = how_ny(b["ts"].to_numpy())
    hm = cells["hs_med"][h]
    up = 1.0 + hm
    m = pl.DataFrame({"ts": b["ts"], "open": b["open"].to_numpy() * up, "high": b["high"].to_numpy() * up, "low": b["low"].to_numpy() * up,
                      "close": b["close"].to_numpy() * up, "n": b["tick_volume"].cast(pl.Float64), "t_first": b["ts"], "t_last": b["ts"] + (M1 - 1),
                      "hs_first": cells["hs_fill"][h], "hs_last": cells["hs_fill"][h], "hs_med": hm, "hs_p90": cells["hs_p90"][h]})
    m1 = K.session_minutes(m)
    h1 = how_ny(m1["ts"].to_numpy())                       # carried minutes get their own cell's model values
    m1 = m1.with_columns(pl.Series("hs_fill", cells["hs_fill"][h1]), pl.Series("hs_med", cells["hs_med"][h1]), pl.Series("hs_p90", cells["hs_p90"][h1]))
    return write_bars(f"BC_{sym}_{spr}", sym, m1, {"source": "m1 bid + spread model", "spr": spr, "mult": mult, "tick": tick,
                                                    "spread_measured": model["measured"], "m1_rows": b.height})


# ------------------------------------------------------------------ engine runs


def split(meta: dict) -> dict:
    """Always the knowledge cutoff; a series ending before it gets an empty holdout (entirely llm_in_sample)."""
    day0 = meta["first_ms"] // DAY * DAY
    end = meta["last_ms"] // DAY * DAY + DAY - 1
    cd = (CUTOFF_MS - day0) // DAY
    n_days = int(max((end - day0) // DAY + 1, cd + 1))
    return {"day0_ms": int(day0), "start_ms": int(day0 + 7 * DAY), "cutoff_ms": CUTOFF_MS, "end_ms": int(end), "n_days": n_days, "split": "cutoff",
            "is_days": int((min(CUTOFF_MS, end) - day0 - 7 * DAY) // DAY), "has_holdout": bool(end >= CUTOFF_MS)}


def bars_dir(set_: str, sym: str, spr: str) -> Path:
    return OUT / (f"BC_{sym}_{spr}" if set_ == "BC" else f"TC_{sym}")


def prefix(set_: str, sym: str, comm: str, spr: str) -> str:
    """Run stem; '.' in a symbol (USOIL.F) becomes '-' because Path.with_suffix in dcxt_study would cut the stem at the dot."""
    s = sym.replace(".", "-")
    return f"C_BC_{s}_{comm}_{spr}" if set_ == "BC" else f"C_TC_{s}_{comm}"


def run(set_: str, sym: str, tf: str, comm: str, spr: str = "S1") -> Path | None:
    refuse_spy([sym])
    base = bars_dir(set_, sym, spr)
    meta = json.loads((base / "meta.json").read_text(encoding="utf-8"))
    sp = split(meta)
    b = pl.read_parquet(base / f"{tf}.parquet")
    if b.height < 300:
        print(f"{set_} {sym} {tf}: only {b.height} bars, skipped")
        return None
    b = b.with_columns((pl.col("comm6") if comm == "C6" else pl.lit(0.0)).alias("comm")).select(
        "ts", "open", "high", "low", "close", "volume", "turnover", "hs_fill", "hs_med", "hs_p90", "comm")
    segs = St.segments(pl.read_parquet(base / "1m.parquet", columns=["ts"])["ts"].to_numpy())
    stem = RUNS / f"{prefix(set_, sym, comm, spr)}_{tf}"
    RUNS.mkdir(parents=True, exist_ok=True)
    seg_dir = base / "seg"
    seg_dir.mkdir(exist_ok=True)
    rows, tiers = [], []
    for k, (lo, hi) in enumerate(segs):
        part = b.filter((pl.col("ts") >= lo) & (pl.col("ts") <= hi))
        if part.height < 200:
            continue
        vp = seg_dir / f"{tf}_{comm}_s{k}.parquet"
        part.write_parquet(vp)
        rows.append({"sym": f"{sym}#{k}", "path": str(vp), "funding": str(base / "swap.parquet"), "tick": meta["tick"]})
        t = np.zeros(sp["n_days"], dtype=np.uint8)
        d0 = (lo - sp["day0_ms"]) // DAY + St.SEG_WARM_DAYS
        d1 = (hi - sp["day0_ms"]) // DAY
        t[max(d0, 0):d1 + 1] = 1
        tiers.append(t)
    if not rows:
        return None
    np.ascontiguousarray(np.vstack(tiers)).tofile(stem.with_suffix(".tiers"))
    man = {"tf": tf, "src": tf, "start_ms": sp["day0_ms"], "cutoff_ms": sp["cutoff_ms"], "day0_ms": sp["day0_ms"], "n_days": sp["n_days"],
           "n_weeks": sp["n_days"] // 7 + 1, "threads": 1, "tiers": str(stem.with_suffix(".tiers")), "symbols": rows,
           "cost": St.cfd_cost(), "split": {**sp, "segments": segs, "seg_warm_days": St.SEG_WARM_DAYS}}
    return St._run(stem, man)


# ------------------------------------------------------------------ evaluation


def schemes_c(T: int, e: int) -> dict:
    """Registered: DCX windows (180/30, 270/60) when the cell has >= 360 in-sample days, else Part A/B's (60/20, 90/30)."""
    return _DCX_SCHEMES(T, e) if T >= 360 else _SHORT(T, e)


@contextlib.contextmanager
def c_schemes():
    old = V.schemes_short
    V.schemes_short = schemes_c
    try:
        yield
    finally:
        V.schemes_short = old


def evaluate(set_: str, sym: str, tf: str, comm: str, spr: str = "S1") -> dict | None:
    pre = prefix(set_, sym, comm, spr)
    stem = RUNS / f"{pre}_{tf}"
    if not Path(f"{stem}.json").exists():
        return None
    Dd = V.load(stem)
    man = Dd["man"]
    sd, cd, ed = V.day_index(man)
    act = V.active_days(man)
    n_is = int(np.sum((Dd["tiers"][:, sd:cd] > 0).any(0)))
    with c_schemes():
        r = V.evaluate_cell(Dd, "SYM", [0], 1.0, n_is >= V.MIN_IS_DAYS)
    d0 = man["day0_ms"] // DAY
    r["split"] = man["split"]
    r["day0_ms"] = man["day0_ms"]
    r["is_days_with_member"] = n_is
    r["abs_days"] = {"is": (V._days(sd, cd, act) + d0).tolist(), "ho": (V._days(cd, ed + 1, act) + d0).tolist()}
    out = {"set": pre, "tf": tf, "cells": {"SYM": r}, "errors": Dd["h"]["errors"], "bars": Dd["h"]["bars"]}
    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / f"{pre}_{tf}.json").write_text(json.dumps(out, default=float), encoding="utf-8")
    f = r.get("families", {}).get("II")
    if f:
        print(f"{pre} {tf}: II K5 {f['schemes']['K5']['sharpe']:+.2f} (n {f['schemes']['K5']['trades']}) CPCV {f['schemes']['CPCV']['median']:+.2f} "
              f"HO {f['final_ho']['sharpe']:+.2f} (n {f['final_ho']['trades']}); E0 IS {r['fixed']['II']['is']['sharpe']:+.2f} "
              f"(n {r['fixed']['II']['is']['trades']}) HO {r['fixed']['II']['ho']['sharpe']:+.2f}", flush=True)
    else:
        print(f"{pre} {tf}: no in-sample ({n_is} days)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["minutes", "spread", "bars", "run", "eval"])
    ap.add_argument("symbols", nargs="*")
    ap.add_argument("--set", nargs="+", default=["BC", "TC"])
    ap.add_argument("--sym", nargs="+", default=[])
    ap.add_argument("--comm", nargs="+", default=["C6"])
    ap.add_argument("--spr", nargs="+", default=["S1"])
    ap.add_argument("--tf", nargs="+", default=list(TFS))
    a = ap.parse_args()
    if a.cmd == "minutes":
        for s in a.symbols:
            print(s, json.dumps(t1_minutes(s)), flush=True)
    elif a.cmd == "spread":
        for s in a.symbols:
            m = fit_spread(s)
            print(s, json.dumps({k: v for k, v in m.items() if k not in ("cells", "source")}), flush=True)
    elif a.cmd == "bars":
        for s in a.symbols:
            if s in TC_SYMS and (OUT / "minutes" / f"{s}_t1.parquet").exists():
                mt = build_tc(s)
                print(s, "TC", json.dumps(mt["bars"]), mt["spread_bp"], flush=True)
            for spr in ("S1", "S2"):
                mt = build_bc(s, spr)
                print(s, "BC", spr, json.dumps(mt["bars"]), mt["spread_bp"], flush=True)
    else:
        for set_ in a.set:
            syms = a.sym or list(BC_SYMS if set_ == "BC" else TC_SYMS)
            for s in syms:
                if set_ == "TC" and s not in TC_SYMS:
                    continue
                for c in a.comm:
                    for spr in (a.spr if set_ == "BC" else ["S1"]):
                        for tf in a.tf:
                            (run if a.cmd == "run" else evaluate)(set_, s, tf, c, spr)


if __name__ == "__main__":
    main()
