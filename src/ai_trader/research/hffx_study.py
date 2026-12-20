"""HFFX study driver: manifests for the Rust kernels (crates/at-hffx, atx-hffx) and loaders for their outputs.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.hffx_study passA     -> data/research/hffx/runs/A_*  (P1 data)
    ... passB                                                                       -> data/research/hffx/runs/B_*  (P2, gated)

Pass A (P0/P1): per class-battery instrument x timeframe (>= its F0 minimum bar): F1 forecast origins (W 100 / 250 / 500),
the extension fade (m 2 / 3, gates ADX > 45 / all / VOLTF proxy; H-HFFX-6 reads it, H-HFFX-7 only if -6 is not
contradicted) and bar dumps at 1h / 4h / 1d (F4); F2 markets: dumps at their F2 bar size; the H-HFFX-5 reproduction.
Pass B (P2, only for families whose P1 is not contradicted): F1 rules with surrogate bands, the F2 session grid for
market x session x L with in-sample VR < 1, the SmartGrid base variant.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import hffx_data as HD

RUNS = HD.OUT / "runs"
BIN = HD.ROOT / "target" / "release" / "atx-hffx.exe"
F1_W = (100, 250, 500)
FADE_M = (2.0, 3.0)
F4_TFS = ("1h", "4h", "1d")
TRADE_COLS = ["item", "job", "var", "side", "sig_ts", "entry_ts", "exit_ts", "gross", "cost", "fund", "risk", "sig", "hold", "reason", "flags",
              "extra", "win", "tier"]
INT_COLS = {"item", "job", "var", "side", "sig_ts", "entry_ts", "exit_ts", "hold", "reason", "flags", "win", "tier"}
# F2 markets (registered operational list): (name, legs, bar)
F2_MARKETS = {
    "NAS100": (["NAS100"], "1m"), "SPX500": (["SPX500"], "1m"), "US500": (["US500"], "1m"), "QQQUSDT": (["QQQUSDT"], "5m"),
    "NVDAUSDT": (["NVDAUSDT"], "1m"), "BTCUSDT": (["BTCUSDT"], "1m"), "ETHUSDT": (["ETHUSDT"], "1m"), "SOLUSDT": (["SOLUSDT"], "5m"),
    "BTC/ETH": (["BTCUSDT", "ETHUSDT"], "1m"), "XAUUSD": (["XAUUSD"], "1m"), "XAUUSDT": (["XAUUSDT"], "1m"), "EURUSD": (["EURUSD"], "1m"),
    "XAU/XAG": (["XAUUSDT", "XAGUSDT"], "1m"), "USOIL.F": (["USOIL.F"], "1m"), "UKBRENT.F": (["UKBRENT.F"], "1m"), "CLUSDT": (["CLUSDT"], "1m"),
}
SESSIONS = {
    "US": {"code": 0, "tz": "NY", "minute": 570, "wd": 0b0011111,
           "markets": ["NAS100", "SPX500", "US500", "QQQUSDT", "NVDAUSDT", "BTCUSDT", "ETHUSDT", "SOLUSDT", "BTC/ETH"]},
    "EU": {"code": 1, "tz": "LON", "minute": 480, "wd": 0b0011111, "markets": ["XAUUSD", "XAUUSDT", "EURUSD", "BTCUSDT", "ETHUSDT", "XAU/XAG"]},
    "ASIA": {"code": 2, "tz": "UTC", "minute": 0, "wd": 0b1111111, "markets": ["BTCUSDT", "ETHUSDT", "SOLUSDT"]},
    "CME": {"code": 3, "tz": "NY", "minute": 1080, "wd": 0b1001111, "markets": ["XAUUSD", "USOIL.F", "UKBRENT.F", "XAUUSDT", "CLUSDT"]},
}
F2_L = (30, 55, 120)
F2_N = (2, 3, 5)
F2_C = (0.5, 1.0)
INSAMPLE_ONLY_F2 = {"NAS100", "SPX500", "US500"}


def ms(y: int, m: int, d: int) -> int:
    return int(datetime(y, m, d, tzinfo=UTC).timestamp() * 1000)


def leg_json(lg: dict, name: str, tf: str, max_tier: int) -> dict:
    return {"path": str(HD.bar_path(name, tf)), "funding": lg["funding"], "tick": lg["tick"], "cost": lg["cost"], "thr_hc": lg["thr_hc"],
            "max_tier": max_tier}


def item(i: int, name: str, legs: list[str], tf: str, start_ms: int, lgs: dict, any_tier: bool = False, **jobs) -> dict:
    """any_tier: F2 markets are a fixed registered list, eligible whatever their liquidity tier (pairs: any live day)."""
    pair = len(legs) == 2
    return {"id": i, "name": f"{name}|{tf}", "tf": tf, "bar_ms": HD.TF_MS[tf], "start_ms": start_ms,
            "legs": [leg_json(lgs[x], x, tf, 255 if (pair or any_tier) else lgs[x]["max_tier"]) for x in legs], **jobs}


def minbars() -> dict:
    p = HD.OUT / "f0" / "minbar.json"
    return json.loads(p.read_text(encoding="utf-8"))


def battery_cells() -> list[tuple[str, dict, str]]:
    ins, mb = HD.instruments(), minbars()
    out = []
    for name, inst in ins.items():
        m = mb.get(name, {}).get("min_bar") or inst["tfs"][0]
        for tf in inst["tfs"]:
            if HD.TF_MS[tf] >= HD.TF_MS[m]:
                out.append((name, inst, tf))
    return out


def run_manifest(stem: Path, items: list[dict], threads: int = 2) -> Path:
    RUNS.mkdir(parents=True, exist_ok=True)
    man = {"out": str(stem), "threads": threads, "items": items}
    mp = stem.with_suffix(".manifest.json")
    mp.write_text(json.dumps(man), encoding="utf-8")
    subprocess.run([str(BIN), "run", "--manifest", str(mp)], check=True)
    (Path(f"{stem}.items.json")).write_text(json.dumps([{k: it[k] for k in ("id", "name", "tf", "bar_ms", "start_ms")} for it in items]),
                                            encoding="utf-8")
    return stem


def pass_a(f2_markets: bool = True) -> None:
    lgs = HD.legs()
    items, i = [], 0
    for name, inst, tf in battery_cells():
        items.append(item(i, name, inst["legs"], tf, inst["start_ms"], lgs, f1p1=list(F1_W), fade=list(FADE_M), dump=tf in F4_TFS))
        i += 1
    meta = {it["id"]: {"name": it["name"].split("|")[0], "tf": it["tf"]} for it in items}
    ins = HD.instruments()
    for it in items:
        nm = meta[it["id"]]["name"]
        it_cls = ins[nm]["cls"]
        meta[it["id"]]["cls"] = it_cls
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "A_battery_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    run_manifest(RUNS / "A_battery", items)
    if not f2_markets:
        return
    # F2 markets: dumps at the F2 bar size; H-HFFX-5 on SPX500
    f2 = []
    for k, (name, (legs, tf)) in enumerate(F2_MARKETS.items()):
        st = max(lgs[x]["start_ms"] for x in legs)
        extra = {}
        if name == "SPX500":
            extra["gfix"] = {"alpha": 0.007, "n": 2, "L": 55, "t0": ms(2024, 8, 1), "t1": ms(2025, 8, 6)}
        f2.append(item(k, name, legs, tf, st, lgs, any_tier=True, dump=True, **extra))
    run_manifest(RUNS / "A_f2", f2, threads=1)


def load_trades(stem: Path) -> pl.DataFrame:
    a = np.fromfile(f"{stem}.trades.bin", dtype="<f8").reshape(-1, len(TRADE_COLS))
    d = pl.DataFrame({c: a[:, k] for k, c in enumerate(TRADE_COLS)})
    return d.with_columns([pl.col(c).cast(pl.Int64) for c in INT_COLS])


def load_f1p1(stem: Path) -> pl.DataFrame:
    cols = ["item", "w", "ts", "H", "rho_tr", "rho_f", "vr_f", "tier"]
    a = np.fromfile(f"{stem}.f1p1.bin", dtype="<f8").reshape(-1, len(cols))
    d = pl.DataFrame({c: a[:, k] for k, c in enumerate(cols)})
    return d.with_columns(pl.col("item").cast(pl.Int64), pl.col("w").cast(pl.Int64), pl.col("ts").cast(pl.Int64))


def load_dump(stem: Path, i: int) -> pl.DataFrame:
    cols = ["ts", "o", "h", "l", "c", "fill", "cost", "maker", "thr", "tier"]
    a = np.fromfile(f"{stem}_{i}.dump.bin", dtype="<f8").reshape(-1, len(cols))
    return pl.DataFrame({c: a[:, k] for k, c in enumerate(cols)}).with_columns(pl.col("ts").cast(pl.Int64))


def items_of(stem: Path) -> list[dict]:
    return json.loads(Path(f"{stem}.items.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ pass B


def pass_b(f1_bands: dict | None, f2_cells: list[tuple[str, str, int]] | None, sgrid: bool) -> None:
    """f1_bands: {"name|tf": [[w, lo, hi], ...]}; f2_cells: [(market, session, L)] that passed the VR gate; sgrid: run the
    SmartGrid base variant on the battery."""
    lgs = HD.legs()
    if f1_bands is not None or sgrid:
        items, i = [], 0
        for name, inst, tf in battery_cells():
            jobs = {}
            b = (f1_bands or {}).get(f"{name}|{tf}")
            if b:
                jobs["f1"] = {"bands": b, "k": [1.0, 2.0]}
            if sgrid:
                jobs["sgrid"] = {"n": 2, "c": 1.0, "win": 60}
            if jobs:
                items.append(item(i, name, inst["legs"], tf, inst["start_ms"], lgs, **jobs))
                i += 1
        run_manifest(RUNS / "B_battery", items)
    if f2_cells:
        items = []
        for k, (name, (legs, tf)) in enumerate(F2_MARKETS.items()):
            sess = []
            for sn, sp in SESSIONS.items():
                ls = sorted({L for (m, s, L) in f2_cells if m == name and s == sn})
                if ls:
                    sess.append({"code": sp["code"], "tz": sp["tz"], "minute": sp["minute"], "wd": sp["wd"], "L": ls, "n": list(F2_N),
                                 "c": list(F2_C), "placebo": True})
            if sess:
                st = max(lgs[x]["start_ms"] for x in legs)
                items.append(item(k, name, legs, tf, st, lgs, any_tier=True, sess=sess))
        run_manifest(RUNS / "B_f2", items, threads=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["passA", "passB"])
    ap.add_argument("--battery-only", action="store_true")
    a = ap.parse_args()
    if a.cmd == "passA":
        pass_a(not a.battery_only)
    else:
        # gates (registered): F1 P2 only if H-HFFX-1 is not contradicted, F3 P2 only if H-HFFX-6 is not contradicted, F2 P2 for
        # market x session x L with in-sample VR < 1 if H-HFFX-3 is not contradicted
        p1 = HD.OUT / "p1"
        f1 = json.loads((p1 / "f1.json").read_text(encoding="utf-8"))
        f2 = json.loads((p1 / "f2.json").read_text(encoding="utf-8"))
        f3 = json.loads((p1 / "f3.json").read_text(encoding="utf-8"))
        if f1["verdict_is"] != "contradicts":
            raise SystemExit("F1 P2 needs the surrogate bands step (not reached in the 2026-12-20 run: H-HFFX-1 contradicted)")
        cells = [tuple(x) for x in f2["p2_cells"]] if f2["verdict_is"] != "contradicts" else None
        pass_b(None, cells, sgrid=f3["verdict_is"] != "contradicts")


if __name__ == "__main__":
    main()
