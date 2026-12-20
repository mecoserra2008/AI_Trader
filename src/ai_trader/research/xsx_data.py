"""XSX data: point-in-time 1h panel for the cross-sectional multiverse study (block XSX, H-XSX-1..5, S1, S2).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsx_data build   -> data/research/xsx/panel.npz

Registered (research/hypotheses.yaml, XSX block + operational clarifications, commit cf5366e):
  * universe = every perp with DCX PIT tier code 1-4 on any UTC day from 2025-03-01 (data/research/dcx/tiers.npz; books use
    codes 1-3 only, T4 feeds the cluster fits and the descriptive replications), delisted perps included;
  * ALTWK 15m klines (data/research/altwk/raw/k15, from 2024-12-01) -> UTC 1h closes (the last 15m close inside the hour,
    forward-filled inside the perp's life; NaN before the first and after the last bar), 1h turnover sums;
  * ALTWK funding: a settlement at time s is booked on the hour whose close time is the first >= s (a settlement exactly
    at an hour close belongs to the hour ending there, i.e. to the position held into it);
  * no downloads (existing caches only); SPYUSDT is refused.
Row j of the 1h grid is the hour [T0 + j h, T0 + (j + 1) h); its close is known at T0 + (j + 1) h.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import altwk_data as A

ROOT = A.ROOT
OUT = ROOT / "data" / "research" / "xsx"
TIERS = ROOT / "data" / "research" / "dcx" / "tiers.npz"
H_MS, DAY_MS = 3_600_000, 86_400_000
M15 = 900_000
T0 = int(datetime(2024, 12, 1, tzinfo=UTC).timestamp() * 1000)
AS_OF = int(datetime(2026, 12, 18, 21, 0, tzinfo=UTC).timestamp() * 1000)
EVAL0 = int(datetime(2025, 3, 1, tzinfo=UTC).timestamp() * 1000)          # first decision time
EVAL1 = int(datetime(2026, 12, 18, tzinfo=UTC).timestamp() * 1000)        # last 4h bar ends here (day 2026-12-17 is the last)
CUT = int(datetime(2026, 7, 1, tzinfo=UTC).timestamp() * 1000)
N_H = (AS_OF - T0) // H_MS


def refuse_spy(symbols: list[str]) -> list[str]:
    if "SPYUSDT" in symbols:
        raise ValueError("SPYUSDT is never used")
    return symbols


def sectors(symbols: list[str]) -> list[str]:
    """config/sectors.yaml as read by xs_network_study.sectors (overrides on top of the CoinGecko map, unmapped -> other)."""
    import yaml

    y = yaml.safe_load((ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8"))
    base, ov = y.get("sectors", {}), y.get("overrides", {})
    return [ov.get(s, base.get(s, "other")) for s in symbols]


def hourly(d: pl.DataFrame, t0: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """15m bars (ts = open ms) -> (1h last close forward-filled inside the life, 1h turnover sum); NaN outside the life."""
    c = np.full(n, np.nan)
    to = np.zeros(n, dtype=np.float32)
    if d.height == 0:
        return c, to
    d = d.filter(pl.col("ts") + M15 <= t0 + n * H_MS)
    g = (d.with_columns(((pl.col("ts") - t0) // H_MS).alias("h")).filter(pl.col("h") >= 0)
         .group_by("h").agg(pl.col("close").sort_by("ts").last(), pl.col("turnover").sum()).sort("h"))
    if g.height == 0:
        return c, to
    h = g["h"].to_numpy()
    c[h] = g["close"].to_numpy()
    to[h] = g["turnover"].to_numpy().astype(np.float32)
    ok = np.isfinite(c) & (c > 0)
    c[~ok] = np.nan
    first, last = int(np.argmax(ok)), int(n - 1 - np.argmax(ok[::-1]))
    idx = np.where(np.isfinite(c), np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    f = c[idx]
    f[:first] = np.nan
    f[last + 1:] = np.nan
    return f, to


def funding_hourly(sym: str, t0: int, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.float32)
    p = A.RAW / "funding" / f"{sym}.parquet"
    if not p.exists():
        return out
    f = pl.read_parquet(p)
    if f.height == 0:
        return out
    s = f["ts"].to_numpy().astype(np.int64)
    j = -(-(s - t0) // H_MS) - 1          # hour whose close time is the first >= s
    ok = (j >= 0) & (j < n)
    np.add.at(out, j[ok], f["rate"].to_numpy()[ok].astype(np.float32))
    return out


def build() -> dict:
    z = np.load(TIERS)
    codes, names, day0 = z["codes"], [str(s) for s in z["symbols"]], int(z["day0_ms"])
    d_eval0 = (EVAL0 - day0) // DAY_MS
    keep = np.flatnonzero(((codes[:, d_eval0:] >= 1) & (codes[:, d_eval0:] <= 4)).any(1))
    syms = refuse_spy([names[i] for i in keep])
    n = int(N_H)
    X = np.full((n, len(syms)), np.nan)
    TO = np.zeros((n, len(syms)), dtype=np.float32)
    FU = np.zeros((n, len(syms)), dtype=np.float32)
    for j, s in enumerate(syms):
        p = A.RAW / "k15" / f"{s}.parquet"
        if p.exists():
            c, to = hourly(pl.read_parquet(p, columns=["ts", "close", "turnover"]), T0, n)
            X[:, j] = np.log(c)
            TO[:, j] = to
        FU[:, j] = funding_hourly(s, T0, n)
    d_t0 = (T0 - day0) // DAY_MS
    n_days = n // 24
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "panel.npz", X=X, TO=TO, FU=FU, syms=np.array(syms), t0=T0, sector=np.array(sectors(syms)),
             codes=codes[keep][:, d_t0:d_t0 + n_days], score=z["score"][keep][:, d_t0:d_t0 + n_days])
    summ = {"n_sym": len(syms), "n_hours": n, "t0": T0, "as_of": AS_OF, "ever_t13": int(((codes[keep][:, d_eval0:] >= 1) & (codes[keep][:, d_eval0:] <= 3)).any(1).sum()),
            "missing_k15": [s for s in syms if not (A.RAW / "k15" / f"{s}.parquet").exists()]}
    (OUT / "panel_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps(summ))
    return summ


def load_panel() -> dict:
    z = np.load(OUT / "panel.npz")
    return {k: z[k] for k in z.files}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.parse_args()
    build()


if __name__ == "__main__":
    main()
