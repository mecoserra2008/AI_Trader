"""DCX study driver: point-in-time liquidity tiers, engine-grid manifests, Rust replays (crates/at-dcx, atx-dcx).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.dcx_study tiers            -> data/research/dcx/tiers.npz
    ... run --set T1 --tf 1m 5m 15m 1h 4h                                                 -> data/research/dcx/runs/<set>_<tf>.*
    ... run --set ALT --tf 15m 1h 4h 5m

Tiers (registered, H-DCX block): day-d score = median daily turnover (sum of 15m turnover per UTC day) over the 30 complete
days before d (>= 7 days); alts ranked by score among perps with bars on d: T1 = BTC/ETH (code 1), alt ranks 1-8 -> 2,
9-28 -> 3, 29-98 -> 4, 99+ -> 5 (6 if the perp is in the Innovation Zone today: a current status, flagged, not PIT).
Grid (registered): 27 engines (kL x hMult x cusumH); each carries Type II books {aligned, agree} x {dc, half}; engines with
cusumH 14 also carry Type I (limQ 0.25 / 0.5 / 0.75) and GPS books; the page default E0 (1.5, 3, 14) also a TP(q75) book.
Leg statistics (overshoot law, Type I skill) on kL {1, 1.5, 2} at hMult 3, cusumH 14, each with a sign-randomised null twin.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import altwk_data as A
from ai_trader.research import dcx_data as X

OUT = X.OUT
RUNS = OUT / "runs"
BIN = A.ROOT / "target" / "release" / "atx-dcx.exe"
DAY = 86_400_000
DAY0 = datetime(2024, 12, 1, tzinfo=UTC)
DAY0_MS = int(DAY0.timestamp() * 1000)
START_MS = int(datetime(2025, 1, 1, tzinfo=UTC).timestamp() * 1000)
CUTOFF_MS = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
END_MS = X.HI_MS
N_DAYS = (END_MS - DAY0_MS) // DAY + 1
N_WEEKS = N_DAYS // 7 + 1
T1 = ("BTCUSDT", "ETHUSDT")
EXCL = {"ETHBTCUSDT", "SPYUSDT"}
TIER_EDGES = (8, 28, 98)       # alt ranks: 1-8 T2, 9-28 T3, 29-98 T4, 99+ T5
KL, HM, CH = (1.0, 1.5, 2.0), (2.0, 3.0, 4.0), (8.0, 14.0, 20.0)
E0 = (1.5, 3.0, 14.0)
LIMQ = (0.25, 0.5, 0.75)
TFS = ("1m", "5m", "15m", "1h", "4h")


def symbols() -> list[dict]:
    u = A.universe()["symbols"]
    rows = [r for s, r in sorted(u.items()) if s not in EXCL]
    A.refuse_spy([r["symbol"] for r in rows])
    return rows


# ------------------------------------------------------------------ tiers


def tiers() -> dict:
    syms = symbols()
    n = len(syms)
    turn = np.full((n, N_DAYS), np.nan)
    for i, r in enumerate(syms):
        p = A.RAW / "k15" / f"{r['symbol']}.parquet"
        if not p.exists():
            continue
        d = pl.read_parquet(p, columns=["ts", "turnover"])
        if d.height == 0:
            continue
        g = d.with_columns(((pl.col("ts") - DAY0_MS) // DAY).alias("d")).group_by("d").agg(pl.col("turnover").sum()).filter(
            (pl.col("d") >= 0) & (pl.col("d") < N_DAYS))
        turn[i, g["d"].to_numpy()] = g["turnover"].to_numpy()
    codes = np.zeros((n, N_DAYS), dtype=np.uint8)
    score = np.full((n, N_DAYS), np.nan)
    for d in range(N_DAYS):
        w = turn[:, max(0, d - 30):d]
        ok = np.sum(np.isfinite(w), axis=1) >= 7
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(np.isfinite(w), w, np.nan), axis=1) if w.shape[1] else np.full(n, np.nan)
        score[:, d] = np.where(ok, med, np.nan)
    is_t1 = np.array([r["symbol"] in T1 for r in syms])
    innov = np.array([r["type"].lower() == "innovation" for r in syms])
    for d in range(N_DAYS):
        live = np.isfinite(turn[:, d])
        codes[is_t1 & live, d] = 1
        alt = (~is_t1) & live & np.isfinite(score[:, d])
        idx = np.flatnonzero(alt)
        order = idx[np.argsort(-score[idx, d], kind="stable")]
        rank = np.empty(len(order), dtype=int)
        rank[:] = np.arange(1, len(order) + 1)
        for s_i, rk in zip(order, rank):
            codes[s_i, d] = 2 if rk <= TIER_EDGES[0] else 3 if rk <= TIER_EDGES[1] else 4 if rk <= TIER_EDGES[2] else (6 if innov[s_i] else 5)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "tiers.npz", codes=codes, score=score, turn=turn, symbols=np.array([r["symbol"] for r in syms]),
                        day0_ms=DAY0_MS, innov=innov)
    cnt = {f"T{k}" if k < 6 else "T5i": [int(x) for x in (codes == k).sum(0)] for k in range(1, 7)}
    summ = {"n_sym": n, "n_days": N_DAYS, "median_count": {k: float(np.median([c for c in v if c > 0] or [0])) for k, v in cnt.items()},
            "ever_in": {f"T{k}" if k < 6 else "T5i": int(((codes == k).any(1)).sum()) for k in range(1, 7)}}
    (OUT / "tiers_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ))
    return summ


# ------------------------------------------------------------------ grid


def grid() -> tuple[list[dict], list[dict]]:
    """Engines with their books, and the flat book table (id, family, params)."""
    engines, books = [], []

    def add(eng: dict, **kw) -> None:
        b = {"id": len(books), **kw}
        books.append({**b, "kl": eng["kl"], "hmult": eng["hmult"], "cusum_h": eng["cusum_h"]})
        eng["books"].append(b)

    for kl in KL:
        for hm in HM:
            for ch in CH:
                e0 = (kl, hm, ch) == E0
                eng = {"kl": kl, "hmult": hm, "cusum_h": ch, "legs": ch == 14.0 and hm == 3.0, "detect": e0, "null": False, "books": []}
                for agree in (False, True):
                    for half in (False, True):
                        add(eng, kind="II", agree=agree, half=half, tp_q=0.0, emit=e0 and not half)
                if ch == 14.0:
                    for lq in LIMQ:
                        add(eng, kind="I", lim_q=lq, stop_mult=1.0, emit=e0 and lq == 0.5)
                    add(eng, kind="GPS", stop_mult=1.0, emit=e0)
                if e0:
                    add(eng, kind="II", agree=False, half=False, tp_q=0.75, emit=True)
                engines.append(eng)
    for kl in KL:
        engines.append({"kl": kl, "hmult": 3.0, "cusum_h": 14.0, "legs": True, "detect": False, "null": True, "books": []})
    return engines, books


def leg_engines(engines: list[dict]) -> list[dict]:
    return [{"kl": e["kl"], "null": e["null"]} for e in engines if e["legs"]]


def family(b: dict) -> str:
    if b["kind"] == "II":
        return "TP" if b.get("tp_q", 0) > 0 else "II"
    return b["kind"]


# ------------------------------------------------------------------ runs


def src_for(tf: str, sym: str) -> tuple[str, Path] | None:
    p1 = X.RAW / "k1" / f"{sym}.parquet"
    if tf in ("1m", "5m") and p1.exists():          # finest available: T1 5m bars are aggregated from its 1m bars
        return ("1m", p1)
    if tf == "1m":
        return None
    if tf == "5m":
        p = X.RAW / "k5" / f"{sym}.parquet"
        return ("5m", p) if p.exists() and p.stat().st_size > 0 else None
    p = A.RAW / "k15" / f"{sym}.parquet"
    return ("15m", p) if p.exists() else None


def run(set_: str, tf: str, threads: int = 4) -> Path:
    z = np.load(OUT / "tiers.npz")
    codes, names = z["codes"], list(z["symbols"])
    syms = {r["symbol"]: r for r in symbols()}
    pick = [s for s in names if (s in T1) == (set_ == "T1")]
    rows, trows, src = [], [], None
    for s in pick:
        sp = src_for(tf, s)
        if sp is None:
            continue
        src = sp[0]
        rows.append({"sym": s, "path": str(sp[1]), "funding": str(A.RAW / "funding" / f"{s}.parquet"), "tick": float(syms[s]["tick"])})
        trows.append(codes[names.index(s)])
    if not rows:
        raise SystemExit(f"no data for {set_} {tf}")
    RUNS.mkdir(parents=True, exist_ok=True)
    stem = RUNS / f"{set_}_{tf}"
    np.ascontiguousarray(np.vstack(trows).astype(np.uint8)).tofile(stem.with_suffix(".tiers"))
    engines, books = grid()
    man = {"tf": tf, "src": src, "start_ms": START_MS, "cutoff_ms": CUTOFF_MS, "day0_ms": DAY0_MS, "n_days": int(N_DAYS), "n_weeks": int(N_WEEKS),
           "threads": threads, "tiers": str(stem.with_suffix(".tiers")), "symbols": rows, "engines": engines, "out": str(stem)}
    mp = stem.with_suffix(".manifest.json")
    mp.write_text(json.dumps(man), encoding="utf-8")
    (RUNS / "books.json").write_text(json.dumps({"books": books, "leg_engines": leg_engines(engines)}, indent=0), encoding="utf-8")
    t0 = time.time()
    subprocess.run([str(BIN), "run", "--manifest", str(mp)], check=True)
    print(f"{set_} {tf}: {len(rows)} symbols in {time.time() - t0:.0f}s")
    return stem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tiers", "run"])
    ap.add_argument("--set", default="T1", choices=["T1", "ALT"])
    ap.add_argument("--tf", nargs="+", default=list(TFS))
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "tiers":
        tiers()
    else:
        for tf in a.tf:
            if a.set == "ALT" and tf == "1m":
                print("1m skipped for ALT: no 1m cache spans the study period (registered)")
                continue
            run(a.set, tf, a.threads)


if __name__ == "__main__":
    main()
