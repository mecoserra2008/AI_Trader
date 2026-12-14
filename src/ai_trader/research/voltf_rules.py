"""VOLTF stage 2 runner: builds the Rust replay inputs and runs crates/at-voltf (grid, BRK, spec A/B).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_rules grid --cls L --freq 4h
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_rules brk
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_rules spec

Why Rust: the registered grid is 105 rules x 5 gate modes per symbol and bar; at 5 m that is ~5 x 10^5 bars x 525 walks
x 23 symbols (~6 x 10^9 bar-steps plus the stop path), far beyond a Python loop; the kernel runs it in minutes.
Rule bars: L 5m (5 m cache + flow_3s), 15m (complete groups of three 5 m bars), 1h / 4h (lake market_frame); T 1h / 4h.
sigma_bar: sigma_risk_next (1 h / 4 h frames) or robust_bc on the 5 m / 15 m frame (research.frame.add_robust_vol).
Stop path: 5 m bars for 5m/15m/1h rules, the 1 h bars for 4h rules (WS16) and for T. Gate p: the stage-1 P2 at the
rule-bar close (voltf_vol gate files), NaN where no forecast exists (no trading in any mode there).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import voltf_data as V

RUST = V.OUT / "rust"
BIN = V.ROOT / "target" / "release" / ("atx-voltf.exe" if (V.ROOT / "target" / "release" / "atx-voltf.exe").exists() else "atx-voltf")
FREQ_H = {"5m": "30m", "15m": "1h", "1h": "4h", "4h": "24h"}
FREQ_MS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}
H_MS = {"30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000, "24h": 86_400_000}
STOP_K = 3.93
MODES_GRID = [0, 1, 2, 3, 4]
MODES_SPEC = [0, 1, 2, 3, 4, 5]
BRK_K = [0.5, 1.0]
DAY_MS = 86_400_000


def write_arrays(stem: Path, f64: dict[str, np.ndarray], i64: dict[str, np.ndarray], meta: dict) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    arrs = []
    with open(stem.with_suffix(".bin"), "wb") as fh:
        for k, v in i64.items():
            a = np.ascontiguousarray(np.asarray(v, dtype="<i8"))
            fh.write(a.tobytes())
            arrs.append({"name": k, "len": len(a), "dtype": "i64"})
        for k, v in f64.items():
            a = np.ascontiguousarray(np.asarray(v, dtype="<f8"))
            fh.write(a.tobytes())
            arrs.append({"name": k, "len": len(a), "dtype": "f64"})
    stem.with_suffix(".json").write_text(json.dumps({"arrays": arrs, "meta": meta}), encoding="utf-8")


def _ms(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ms").to_numpy().astype(np.int64)


def bars_5m(sym: str) -> pl.DataFrame:
    return pl.read_parquet(V.BARS / f"{sym}_5m.parquet").sort("event_ts")


def rule_frame(sym: str, cls: str, freq: str) -> pl.DataFrame:
    """event_ts, close_ts, OHLC, sigma (per-bar risk sigma) for the rule bars."""
    from ai_trader.research.frame import add_robust_vol, enrich_bars

    if cls == "T" and freq == "4h":
        # the lake's 4 h table holds only a few weeks for the TradFi perps: complete groups of four 1 h bars (UTC 4 h grid)
        f1 = pl.read_parquet(V.BARS / f"{sym}_1h.parquet").sort("event_ts")
        g = (f1.with_columns(pl.col("event_ts").dt.truncate("4h").alias("_g")).group_by("_g")
             .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(), pl.len().alias("_n"))
             .filter(pl.col("_n") == 4).rename({"_g": "event_ts"}).drop("_n").sort("event_ts")
             .with_columns((pl.col("event_ts") + timedelta(hours=4)).alias("close_ts"), pl.lit(0.0).alias("volume"), pl.lit(0.0).alias("turnover")))
        e = add_robust_vol(enrich_bars(g))
        return e.select("event_ts", "close_ts", "open", "high", "low", "close", pl.col("sigma_risk_next").alias("sigma"))
    if freq in ("1h", "4h"):
        f = pl.read_parquet(V.BARS / f"{sym}_{freq}.parquet")
        return f.select("event_ts", "close_ts", "open", "high", "low", "close", pl.col("sigma_risk_next").alias("sigma")).sort("event_ts")
    d = bars_5m(sym)
    if freq == "15m":
        d = (d.with_columns(pl.col("event_ts").dt.truncate("15m").alias("_g")).group_by("_g")
             .agg(pl.col("open").first(), pl.col("high").max(), pl.col("low").min(), pl.col("close").last(), pl.len().alias("_n"))
             .filter(pl.col("_n") == 3).rename({"_g": "event_ts"}).drop("_n").sort("event_ts"))
    step = timedelta(minutes=5 if freq == "5m" else 15)
    d = d.with_columns((pl.col("event_ts") + step).alias("close_ts"))
    e = add_robust_vol(enrich_bars(d.with_columns(pl.lit(0.0).alias("volume"), pl.lit(0.0).alias("turnover"))))
    return e.select("event_ts", "close_ts", "open", "high", "low", "close", pl.col("sigma_risk_next").alias("sigma"))


def path_frame(sym: str, cls: str, freq: str) -> tuple[pl.DataFrame, int]:
    if cls == "L" and freq in ("5m", "15m", "1h"):
        return bars_5m(sym).select("event_ts", "open", "high", "low", "close"), 300_000
    f = pl.read_parquet(V.BARS / f"{sym}_1h.parquet")
    return f.select("event_ts", "open", "high", "low", "close").sort("event_ts"), 3_600_000


def gate_p(sym: str, h: str, close_ms: np.ndarray) -> np.ndarray:
    p = V.OUT / "gate" / f"{sym}_{h}.parquet"
    if not p.exists():
        return np.full(len(close_ms), np.nan)
    g = pl.read_parquet(p).select(pl.col("ms").cast(pl.Int64), pl.col("p").cast(pl.Float64))
    m = dict(zip(g["ms"].to_list(), g["p"].to_list(), strict=True))
    return np.array([m.get(int(t), np.nan) for t in close_ms], dtype=float)


def theta_med(h: str) -> float:
    o = pl.read_parquet(V.OUT / "stage1" / "L" / f"origins_{h}.parquet").select("ms", "P2")
    o = o.filter((pl.col("ms") < int(V.CUTOFF.timestamp() * 1000)) & pl.col("P2").is_not_nan() & pl.col("P2").is_not_null())
    return float(np.median(o["P2"].to_numpy()))


def sym_inputs(sym: str, cls: str, freq: str, stem: Path) -> dict:
    rf = rule_frame(sym, cls, freq)
    pf, pms = path_frame(sym, cls, freq)
    cms = _ms(rf["close_ts"])
    p = gate_p(sym, FREQ_H[freq], cms)
    fts, fcum = V.funding_index(sym)
    write_arrays(stem, {"close": rf["close"].to_numpy(), "high": rf["high"].to_numpy(), "low": rf["low"].to_numpy(),
                        "sigma": np.nan_to_num(rf["sigma"].to_numpy().astype(float), nan=np.nan), "p": p,
                        "path_o": pf["open"].to_numpy(), "path_h": pf["high"].to_numpy(), "path_l": pf["low"].to_numpy(),
                        "path_c": pf["close"].to_numpy(), "fund_cum": fcum},
                 {"close_ms": cms, "path_ts": _ms(pf["event_ts"]), "fund_ts": fts}, {"path_bar_ms": pms, "symbol": sym})
    return {"bars": rf.height, "p_finite": int(np.isfinite(p).sum())}


def n_days() -> tuple[int, int]:
    d0 = int(V.START.timestamp() * 1000)
    return d0, int((int(V.AS_OF.timestamp() * 1000) - d0) // DAY_MS) + 1


def run_grid(cls: str, freq: str, keep_inputs: bool = False) -> dict:
    syms = V.UNIVERSE_L if cls == "L" else V.UNIVERSE_T
    V.refuse_spy(list(syms))
    tmp = RUST / f"in_{cls}_{freq}"
    entries, info = [], {}
    for s in syms:
        if not (V.BARS / f"{s}_{'5m' if (cls == 'L' and freq in ('5m', '15m')) else freq}.parquet").exists():
            continue
        info[s] = sym_inputs(s, cls, freq, tmp / s)
        g = (0 if s in V.D8 else 1) if cls == "L" else 0
        entries.append({"symbol": s, "stem": str(tmp / s), "group": g})
    d0, nd = n_days()
    h = FREQ_H[freq]
    th = theta_med(h)
    man = {"out": str(RUST / f"grid_{cls}_{freq}"), "n_groups": 2 if cls == "L" else 1, "day0_ms": d0, "n_days": nd,
           "cut_ms": int(V.CUTOFF.timestamp() * 1000), "stop_k": STOP_K, "gap_aware": True, "theta_med": th, "modes": MODES_GRID,
           "symbols": entries}
    mp = RUST / f"grid_{cls}_{freq}_manifest.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    r = subprocess.run([str(BIN), "grid", "--manifest", str(mp)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    if not keep_inputs:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"cls": cls, "freq": freq, "theta_med": th, "inputs": info, "stderr_tail": r.stderr[-500:]}


def run_brk() -> dict:
    """L only: BRK(k, h) on the 5 m path at the stage-1 origins (sigma_h from M2, p = P2)."""
    tmp = RUST / "in_brk"
    entries = []
    th = []
    origins = {h: pl.read_parquet(V.OUT / "stage1" / "L" / f"origins_{h}.parquet").select("symbol", "ms", "f_M2", "P2") for h in H_MS}
    for h in H_MS:
        th.append(theta_med(h))
    for s in V.UNIVERSE_L:
        pf = bars_5m(s)
        pts = _ms(pf["event_ts"])
        cl = dict(zip((pts + 300_000).tolist(), pf["close"].to_list(), strict=True))   # close by close time
        f64 = {"path_o": pf["open"].to_numpy(), "path_h": pf["high"].to_numpy(), "path_l": pf["low"].to_numpy(), "path_c": pf["close"].to_numpy()}
        i64 = {"path_ts": pts}
        for h in H_MS:
            o = origins[h].filter(pl.col("symbol") == s)
            oms = o["ms"].to_numpy().astype(np.int64)
            f64[f"o{h}_c"] = np.array([cl.get(int(t), np.nan) for t in oms])
            f64[f"o{h}_sig"] = np.sqrt(o["f_M2"].to_numpy().astype(float))
            f64[f"o{h}_p"] = o["P2"].to_numpy().astype(float)
            i64[f"o{h}_ms"] = oms
        fts, fcum = V.funding_index(s)
        f64["fund_cum"], i64["fund_ts"] = fcum, fts
        write_arrays(tmp / s, f64, i64, {"path_bar_ms": 300_000, "symbol": s})
        entries.append({"symbol": s, "stem": str(tmp / s), "group": 0 if s in V.D8 else 1})
    d0, nd = n_days()
    man = {"out": str(RUST / "brk_L"), "n_groups": 2, "day0_ms": d0, "n_days": nd, "cut_ms": int(V.CUTOFF.timestamp() * 1000),
           "horizons": list(H_MS), "h_ms": list(H_MS.values()), "theta_med": th, "k": BRK_K, "modes": MODES_GRID, "symbols": entries}
    mp = RUST / "brk_L_manifest.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    r = subprocess.run([str(BIN), "brk", "--manifest", str(mp)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    shutil.rmtree(tmp, ignore_errors=True)
    return {"theta_med": th, "stderr_tail": r.stderr[-300:]}


def run_spec() -> dict:
    """Spec A (zoo_ew) and spec B (tsmom_30d) on lake 4h frames (market_frame as WS16), 1 h path, stop 4.0, price fills."""
    from ai_trader.agent.trend_sleeves import compute_signals
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    lake = Lake()
    tmp = RUST / "in_spec"
    entries = []
    for s in V.UNIVERSE_L:
        f4 = market_frame(s, "4h", V.AS_OF, lake=lake, funding=False, oi=False)
        sig = compute_signals(f4)
        pf, pms = path_frame(s, "L", "4h")
        cms = _ms(f4["close_ts"])
        fts, fcum = V.funding_index(s)
        write_arrays(tmp / s, {"close": f4["close"].to_numpy(), "sigma": f4["sigma_risk_next"].to_numpy().astype(float),
                               "p": gate_p(s, "24h", cms), "z_zoo_ew": sig["zoo_ew"], "z_tsmom_30d": sig["tsmom_30d"],
                               "path_o": pf["open"].to_numpy(), "path_h": pf["high"].to_numpy(), "path_l": pf["low"].to_numpy(),
                               "path_c": pf["close"].to_numpy(), "fund_cum": fcum},
                     {"close_ms": cms, "path_ts": _ms(pf["event_ts"]), "fund_ts": fts}, {"path_bar_ms": pms, "symbol": s})
        entries.append({"symbol": s, "stem": str(tmp / s)})
    man = {"out": str(RUST / "spec_trades.csv"), "theta": 0.30, "stop_k": 4.0, "theta_med": theta_med("24h"), "gap_aware": False,
           "modes": MODES_SPEC, "signals": ["zoo_ew", "tsmom_30d"], "symbols": entries}
    mp = RUST / "spec_manifest.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    r = subprocess.run([str(BIN), "spec", "--manifest", str(mp)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])
    shutil.rmtree(tmp, ignore_errors=True)
    return {"theta_med": man["theta_med"]}


# ====================================================================== loading outputs
def load_out(stem: str) -> tuple[dict, np.ndarray, np.ndarray]:
    """(header, stats (G, C, M, D, S), hold (C, M, 2, bins))."""
    p = RUST / stem
    hdr = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    st = np.fromfile(p.with_suffix(".bin"), dtype="<f8").reshape(hdr["n_groups"], hdr["n_cfg"], hdr["n_modes"], hdr["n_days"], hdr["n_stats"])
    ho = np.fromfile(RUST / f"{stem}_hold.bin", dtype="<f8").reshape(hdr["n_cfg"], hdr["n_modes"], 2, hdr["hold_bins"])
    return hdr, st, ho


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "brk", "spec"])
    ap.add_argument("--cls", default="L")
    ap.add_argument("--freq", nargs="*", default=None)
    a = ap.parse_args(argv)
    RUST.mkdir(parents=True, exist_ok=True)
    if a.cmd == "grid":
        fqs = a.freq or (["4h", "1h", "15m", "5m"] if a.cls == "L" else ["4h", "1h"])
        for fq in fqs:
            out = run_grid(a.cls, fq)
            (RUST / f"grid_{a.cls}_{fq}_run.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
            print(json.dumps({k: v for k, v in out.items() if k != "inputs"}), flush=True)
    elif a.cmd == "brk":
        print(json.dumps(run_brk()), flush=True)
    else:
        print(json.dumps(run_spec()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
