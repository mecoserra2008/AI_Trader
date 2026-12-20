"""SHMM: manifests and readers for the Rust bar engine (crates/at-shmm, atx-shmm).

The engine replays grid configs over every DCX tier 4-6 symbol-day on 5m klines with pessimistic trade-through fills
(see crates/at-shmm/src/lib.rs). This module writes the manifest (symbols, PIT drift prior mu_hat / qn, trailing VR_hat,
optional 15m gate series and event windows) and reads the outputs back.
"""

from __future__ import annotations

import json
import math
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import shmm_data as D

BIN = D.ROOT / "data" / "research" / "shmm" / "bin" / "atx-shmm.exe"            # tier-A build (kept for reproduction)
BIN_B = D.ROOT / "data" / "research" / "shmm" / "bin" / "atx-shmm-b.exe"        # tier-B build (SHMM-B options; tier A = defaults)
RUNS = D.OUT / "runs"
LAST_FULL_DAY = (D.HI_MS - D.DAY0_MS) // D.DAY - 1          # 2026-12-17
STAGE2_IS_START = (int(datetime(2025, 4, 1, tzinfo=UTC).timestamp() * 1000) - D.DAY0_MS) // D.DAY
COLS = ["n", "net", "net2", "markout", "inventory", "fees", "funding", "exitcost", "invpen", "fills", "stops", "min_net", "net_out", "inv_usd_end",
        "spread", "inv2"]                     # spread / inv2 only in tier-B builds (atx-shmm-b)
SD_COLS = ["cfg", "sym", "day", "net", "markout", "inventory", "fees", "funding", "exitcost", "fills", "stops", "q_end", "inv_usd_end", "spread"]


def tiers_bin() -> Path:
    p = RUNS / "tiers.bin"
    codes, _, _ = D.tiers()
    RUNS.mkdir(parents=True, exist_ok=True)
    p.write_bytes(np.ascontiguousarray(codes.astype(np.uint8)).tobytes())
    return p


def qn_norm() -> float:
    """M = |5th percentile| of mu_hat / sigma_30d^2 over IS tier 4-6 formation rows (features / PIT fit only)."""
    R = pl.read_parquet(D.OUT / "mu_hat.parquet").filter(pl.col("mu").is_not_nan() & pl.col("tier").is_in([4, 5, 6])
                                                         & (pl.col("t") < D.CUT_MS))
    x = (R["mu"] / (R["sd30"] ** 2 * 96 * 30)).to_numpy()       # mu over 30 d / variance over 30 d
    return float(abs(np.quantile(x[np.isfinite(x)], 0.05)))


def mu_series() -> dict[str, list]:
    R = pl.read_parquet(D.OUT / "mu_hat.parquet").filter(pl.col("mu").is_not_nan())
    M = qn_norm()
    out: dict[str, list] = {}
    for s, t, mu, sd in R.select("symbol", "t", "mu", "sd30").iter_rows():
        v30 = sd * sd * 96 * 30
        qn = (mu / v30) / M if v30 > 0 else 0.0
        out.setdefault(s, []).append([int(t), float(mu), float(qn)])
    for v in out.values():
        v.sort()
    return out


def vr_series() -> dict[str, list]:
    """VR_hat known from the end of each token-week: median trade-bar VR(16) of the symbol's last 4 token-weeks."""
    W = pl.read_parquet(D.OUT / "weeks.parquet").filter(pl.col("vr").is_not_nan()).sort(["symbol", "week"])
    out: dict[str, list] = {}
    for (s,), g in W.group_by(["symbol"], maintain_order=True):
        wk, vr = g["week"].to_numpy(), g["vr"].to_numpy()
        rows = []
        for i in range(len(wk)):
            end_ms = D.DAY0_MS + (1 + 7 * int(wk[i]) + 7) * D.DAY
            rows.append([int(end_ms), float(np.median(vr[max(0, i - 3):i + 1]))])
        out[s] = rows
    return out


def symbols_block(gates: dict[str, tuple[int, Path]] | None = None, windows: dict[str, list] | None = None) -> list[dict]:
    _, tsyms, _ = D.tiers()
    tix = {s: i for i, s in enumerate(tsyms)}
    u = D.universe()
    mus, vrs = mu_series(), vr_series()
    out = []
    for s in D.symbols():
        k5 = D.K5 / f"{s}.parquet"
        if not k5.exists():
            continue
        try:
            tick = float(u[s].get("tick") or 0.0)
        except ValueError:
            tick = 0.0
        row = {"sym": s, "k5": str(k5), "funding": str(D.A.RAW / "funding" / f"{s}.parquet"), "tier_row": tix[s], "tick": tick,
               "mu": mus.get(s, []), "vr": vrs.get(s, []), "gate": None, "gate_t0": 0, "windows": []}
        if gates and s in gates:
            row["gate_t0"], row["gate"] = int(gates[s][0]), str(gates[s][1])
        if windows and s in windows:
            row["windows"] = windows[s]
        out.append(row)
    return out


def global_block(start_day: int, end_day: int, **kw) -> dict:
    g = {"maker": 2.0e-4, "taker": 5.5e-4, "slip": 2.0e-4, "c_rt": 4.0e-4, "lot_usd": 5.0, "min_turn_mult": 5.0, "hs_a": 6.21, "hs_b": -0.309,
         "x_min": 0.75, "hc_h": 4.0, "sigma_floor": 0.002, "day0_ms": D.DAY0_MS, "start_day": int(start_day), "end_day": int(end_day)}
    g.update(kw)
    return g


def cfg(id_: int, mode: str = "grid", k: float = 1.0, g: float = 1.0, J: int = 3, w_mu: float = 0.0, q_long: float = 1.0, q_short: float = 3.0,
        omega: float = 0.25, k_stop: float = 2.0, drift_centre: bool = True, gate_bits: int = 0, lots: float = 1.0, cost_mult: float = 1.0,
        emit: bool = False, rc: str = "daily", hc_h: float = 4.0, tau_h: float = 1.0, stop: str = "kstop", m_stop: float = 0.0) -> dict:
    """One engine config; rc / hc_h / tau_h / stop / m_stop are the SHMM-B options (defaults = tier A)."""
    return {"id": id_, "mode": mode, "k": k, "g": g, "J": J, "w_mu": w_mu, "q_long": q_long, "q_short": q_short, "omega": omega,
            "k_stop": k_stop, "drift_centre": drift_centre, "gate_bits": gate_bits, "lots": lots, "cost_mult": cost_mult, "emit": emit,
            "rc": rc, "hc_h": hc_h, "tau_h": tau_h, "stop": stop, "m_stop": m_stop}


def run(name: str, configs: list[dict], start_day: int, end_day: int, symbols: list[dict] | None = None, n_events: int = 0,
        threads: int = 2, gkw: dict | None = None, bin_: Path | None = None) -> dict:
    RUNS.mkdir(parents=True, exist_ok=True)
    stem = RUNS / name
    m = {"global": global_block(start_day, end_day, **(gkw or {})), "n_days": int(D.tiers()[0].shape[1]), "threads": threads,
         "tiers": str(tiers_bin()), "symbols": symbols if symbols is not None else symbols_block(), "n_events": n_events,
         "configs": configs, "out": str(stem)}
    mp = RUNS / f"{name}.manifest.json"
    mp.write_text(json.dumps(m), encoding="utf-8")
    subprocess.run([str(bin_ or BIN), "run", "--manifest", str(mp)], check=True)
    return load(name)


def load(name: str, mmap: bool = False) -> dict:
    stem = RUNS / name
    hdr = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    n_cfg, n_days, nc = hdr["n_cfg"], hdr["n_days"], hdr["nc"]
    if mmap:
        daily = np.memmap(stem.with_suffix(".daily.bin"), dtype="<f8", mode="r", shape=(n_cfg, n_days, nc))
    else:
        daily = np.fromfile(stem.with_suffix(".daily.bin"), dtype="<f8").reshape(n_cfg, n_days, nc)
    out = {"hdr": hdr, "daily": daily}
    if hdr["n_events"]:
        out["events"] = np.fromfile(stem.with_suffix(".events.bin"), dtype="<f8").reshape(n_cfg, hdr["n_events"])
    sd = np.fromfile(stem.with_suffix(".symday.bin"), dtype="<f8")
    nsd = len(hdr.get("sd_cols", SD_COLS))
    out["symday"] = sd.reshape(-1, nsd) if sd.size else np.zeros((0, nsd))
    return out


def per_day_mean(daily: np.ndarray, col: str = "net") -> tuple[np.ndarray, np.ndarray]:
    """Daily mean per symbol-day (USD per lot) and the symbol-day counts, for each config: (n_cfg, n_days)."""
    n = daily[:, :, 0]
    v = daily[:, :, COLS.index(col)]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, v / np.maximum(n, 1), np.nan), n


def sqrt(x: float) -> float:
    return math.sqrt(x)
