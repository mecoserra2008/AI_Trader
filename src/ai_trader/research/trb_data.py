"""TRB data: per-pair panels from the TRX outputs (no recompute of rules), the BTC daily factor, the XSD LV90 stream and the
H-INTX-11 weekend continuation stream (block TRB, registered 87ab719).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trb_data panel 4h     -> data/research/trb/panel_4h.npz
    ... panel 1d
    ... weekend                                                                      -> data/research/trb/weekend_pairs.parquet
    ... delay                                                                        -> data/research/trb/weekend_delay.parquet

Panel (universe C of TRX, bars from 2021-01-01): T x N matrices on the union grid of bar opens: lev (TRX ew_lev, the EW-of-10
vol-targeted position), ret = ln(O_{j+1}/O_j) (0 when the next bar follows a > 5 d hole, as trx_rules.sym_arrays), fund (funding
settled in the bar), cost (per unit turnover at the bar's open), active (TRX `active`: warm and member). Missing bars: active
False, lev 0.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from ai_trader.research import trx_data as D
from ai_trader.research import trx_rules as RU

OUT = D.ROOT / "data" / "research" / "trb"
XSD_STREAM = D.ROOT / "data" / "research" / "xsd" / "stream_H-XSD-1.npy"
DAY = D.DAY


def build_panel(tf: str) -> dict:
    import pyarrow.parquet as pq

    grid = np.unique(pq.read_table(D.BARS / f"C_{tf}.parquet", columns=["ts"]).column("ts").to_numpy())
    grid = grid[grid >= D.START_MS]
    T = len(grid)
    syms, cols = [], {k: [] for k in ("lev", "ret", "fund", "cost", "active")}
    bars = D.sym_frames(D.BARS / f"C_{tf}.parquet", ["sym", "ts", "open", "cost", "fund", "gap"])
    bsym, b = next(bars)
    for sym, p in D.sym_frames(RU.PNL / f"C_{tf}.parquet", ["sym", "ts", "active", "ew_lev"]):
        while bsym != sym:
            bsym, b = next(bars)
        D.refuse_spy([sym])
        b = b.sort("ts")
        o = b["open"].to_numpy()
        gap = b["gap"].to_numpy()
        ret = np.r_[np.log(o[1:] / o[:-1]), np.nan]
        valid = np.r_[~gap[1:], False] & np.isfinite(ret)
        ret = np.where(valid, ret, 0.0)
        j = b.join(p.select("ts", "active", "ew_lev"), on="ts", how="left")
        ts = j["ts"].to_numpy()
        keep = ts >= D.START_MS
        if not keep.any():
            continue
        idx = np.searchsorted(grid, ts[keep])
        rows = {"lev": np.nan_to_num(j["ew_lev"].to_numpy().astype(float))[keep], "ret": ret[keep],
                "fund": np.nan_to_num(j["fund"].to_numpy())[keep], "cost": np.nan_to_num(j["cost"].to_numpy())[keep],
                "active": j["active"].fill_null(False).to_numpy()[keep]}
        for k, v in rows.items():
            full = np.zeros(T, dtype=bool if k == "active" else float)
            full[idx] = v
            cols[k].append(full)
        syms.append(sym)
    out = {k: np.column_stack(v) for k, v in cols.items()}
    out["lev"] = np.where(out["active"], out["lev"], 0.0)
    out["ts"] = grid
    out["syms"] = np.array(syms)
    return out


def panel_path(tf: str):
    return OUT / f"panel_{tf}.npz"


def save_panel(tf: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = build_panel(tf)
    np.savez_compressed(panel_path(tf), **p)
    a = p["active"]
    seg = D.segment(p["ts"])
    print(json.dumps({"tf": tf, "T": int(a.shape[0]), "N": int(a.shape[1]), "active_is": int(a[seg == 0].sum()),
                      "active_ho": int(a[seg == 1].sum()), "max_active": int(a.sum(1).max())}))


def load_panel(tf: str) -> dict:
    z = np.load(panel_path(tf), allow_pickle=False)
    return {k: z[k] for k in z.files}


def pair_stream(p: dict) -> np.ndarray:
    """The pair's own net trend stream (= TRX ew_base on active bars): lev ret - lev fund - cost |d lev|."""
    lev = p["lev"]
    dl = np.abs(np.diff(np.vstack([np.zeros((1, lev.shape[1])), lev]), axis=0))
    x = lev * p["ret"] - lev * p["fund"] - p["cost"] * dl
    return np.where(p["active"], x, 0.0)


# ------------------------------------------------------------------ factors and other streams


def btc_daily() -> pl.DataFrame:
    """BTCUSDT daily log return keyed by UTC day index: the sum of its 4h-bar ln(O_{j+1}/O_j) over the bars opening that day
    (= ln(O_{d+1}/O_d) on complete days; covers the partial last day exactly like the 4h books)."""
    p = load_panel("4h")
    j = list(p["syms"]).index("BTCUSDT")
    f = pl.DataFrame({"day": p["ts"] // DAY, "btc": p["ret"][:, j]})
    return f.group_by("day").agg(pl.col("btc").sum()).sort("day")


def xsd_lv90() -> pl.DataFrame:
    a = np.load(XSD_STREAM)
    return pl.DataFrame({"day": a[0].astype(np.int64), "lv": a[1]})


def weekend_stream() -> pl.DataFrame:
    """H-INTX-11 rule as a tradable stream: per weekend, pairs that are TRX C members (DCX tier 1-3) on the Saturday 00:00 bar,
    BTC excluded; d = sign(ln O_Sun12 / O_Sat00); net = d (O_Mon00 / O_Sun12 - 1) - cost_Sun12 - cost_Mon00 - d x funding of the
    Sun 12 / 16 / 20 bars; equal-notional mean over pairs; booked on the Sunday (UTC day index)."""
    from datetime import UTC, datetime

    H = D.HOUR
    sat0 = int(datetime(2025, 1, 4, tzinfo=UTC).timestamp() * 1000)
    sat1 = int(datetime(2026, 12, 12, tzinfo=UTC).timestamp() * 1000)
    sats = np.arange(sat0, sat1 + 1, 7 * DAY, dtype=np.int64)
    rows = []
    for sym, b in D.sym_frames(D.BARS / "C_4h.parquet", ["sym", "ts", "open", "cost", "fund", "member"]):
        if sym == "BTCUSDT" or "SPY" in sym.upper():
            continue
        b = b.filter((pl.col("ts") >= sat0) & (pl.col("ts") <= sat1 + 2 * DAY)).sort("ts")
        if b.height == 0:
            continue
        ix = {int(t): i for i, t in enumerate(b["ts"].to_numpy())}
        o, c, f, m = (b[k].to_numpy() for k in ("open", "cost", "fund", "member"))
        for s in sats:
            k0, k12, k16, k20, k24 = (ix.get(int(s + h * H)) for h in (0, 36, 40, 44, 48))
            if None in (k0, k12, k16, k20, k24) or not m[k0]:
                continue
            a = np.log(o[k12] / o[k0])
            d = float(np.sign(a))
            if d == 0:
                continue
            g = d * (o[k24] / o[k12] - 1.0)
            fund = d * (f[k12] + f[k16] + f[k20])
            rows.append((sym, int(s), int((s + DAY) // DAY), d, g, c[k12] + c[k24], fund, g - c[k12] - c[k24] - fund))
    w = pl.DataFrame(rows, schema={"sym": pl.Utf8, "sat": pl.Int64, "day": pl.Int64, "d": pl.Float64, "gross": pl.Float64,
                                   "cost": pl.Float64, "fund": pl.Float64, "net": pl.Float64}, orient="row")
    return w


def save_weekend() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w = weekend_stream()
    w.write_parquet(OUT / "weekend_pairs.parquet")
    seg = D.segment(w["sat"].to_numpy())
    print(json.dumps({"pair_weekends": w.height, "is": int((seg == 0).sum()), "ho": int((seg == 1).sum()),
                      "weekends": w["sat"].n_unique(), "symbols": w["sym"].n_unique()}))


def weekend_delay(delays_min: tuple[int, ...] = (0, 5, 15, 30)) -> pl.DataFrame:
    """Robustness (reported, not a verdict input): the same pair-weekends priced from DCX 5m closes (the INTX price definition:
    close of the 5m bar ending at the boundary); signal from the Sat 00:00 and Sun 12:00 closes, entry and exit each delayed by
    `delay` minutes after Sun 12:00 / Mon 00:00; costs and funding as in weekend_pairs."""
    w = pl.read_parquet(OUT / "weekend_pairs.parquet")
    k5dir = D.ROOT / "data" / "research" / "dcx" / "raw" / "k5"
    FIVE, H = 300_000, D.HOUR
    out = []
    for (sym,), g in w.group_by("sym"):
        p = k5dir / f"{sym}.parquet"
        if not p.exists():
            continue
        k = pl.read_parquet(p, columns=["ts", "close"]).sort("ts")
        ix = {int(t): c for t, c in zip(k["ts"].to_numpy(), k["close"].to_numpy(), strict=True)}

        def px(t_end):
            return ix.get(int(t_end - FIVE), np.nan)
        for r in g.iter_rows(named=True):
            s = r["sat"]
            a = np.log(px(s + 36 * H) / px(s))
            if not np.isfinite(a) or a == 0:
                continue
            d = float(np.sign(a))
            row = {"sym": sym, "sat": s, "same_dir_as_4h": d == r["d"]}
            for dm in delays_min:
                e, x = px(s + 36 * H + dm * 60_000), px(s + 48 * H + dm * 60_000)
                row[f"net_d{dm}"] = d * (x / e - 1.0) - r["cost"] - r["fund"] * d * r["d"] if np.isfinite(e) and np.isfinite(x) else np.nan
            out.append(row)
        del k, ix
    return pl.DataFrame(out)


def weekend_daily() -> pl.DataFrame:
    w = pl.read_parquet(OUT / "weekend_pairs.parquet")
    return w.group_by("day").agg(pl.col("net").mean().alias("wk"), pl.col("gross").mean().alias("wk_gross"), pl.len().alias("n")).sort("day")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["panel", "weekend", "delay"])
    ap.add_argument("tf", nargs="?")
    a = ap.parse_args()
    if a.cmd == "panel":
        save_panel(a.tf)
    elif a.cmd == "weekend":
        save_weekend()
    else:
        d = weekend_delay()
        d.write_parquet(OUT / "weekend_delay.parquet")
        print(d.drop("sym").mean())


if __name__ == "__main__":
    main()
