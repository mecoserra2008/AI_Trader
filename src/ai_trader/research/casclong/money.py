"""CASCLONG monetisation (H-CASCLONG-M1..M3) and the daily R streams for the Book v1c test.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name ccl_m -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.casclong.money       # -> data/research/casclong/trades_*.parquet, money.json

Trade per event (one position per symbol at a time; an event while a position is open is skipped), long, held to the close
t + 24 h:
  M1 taker entry at the event price (close t), time stop only;
  M2 as M1 plus a stop at entry x exp(-3.97 sigma4_t), checked on the 1h bars of the hold (fill = min(stop, the bar's open):
     gap-aware, worst case);
  M3 maker entry: a limit at the close t, filled iff a 1h low in [t, t + 4 h) <= close x (1 - 1 bp); exit taker at t + 24 h.
Dollar P&L in simple returns (labelled): gross = P_exit / P_entry - 1; costs per leg: taker 5.5 bp + liquidity tier on the
trailing 30-day median daily quote volume of the signal venue (Binance: 2 bp >= 400 M USD, 6 bp >= 80 M, 16 bp else; Bybit
turnover: 2 / 6 / 16 bp at 100 M / 20 M); maker leg 3.3 bp (2.0 fee + 1.3 peg slip, PAYSCAN); S0: 7.5 bp per taker leg
(PAYSCAN). Funding paid by the long: the venue's settled rates in (entry, exit] (S0: PAYSCAN rule, the latest settled rate
at t x 3; after the end of a funding file: its last rate x the settlements due). R = net / (1 - exp(-3.97 sigma4_t)): the
loss at the 3.97-sigma stop is 1 R in both M1 and M2 (fixed risk per trade, risk-engine convention).
Daily stream: mean net R of the trades whose exit falls on the UTC day (0 on days without exits), calendar days.
"""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl

from ai_trader.research.casclong import data as D
from ai_trader.research.casclong import study as S

OUT = D.OUT
H, DAY = D.H, D.DAY
STOP_K = 3.97
TAKER, MAKER = 5.5e-4, 3.3e-4
S0_LEG = 7.5e-4
HOLD = 24 * H


def tier(qvd: float, venue: str) -> float:
    a, b = (400e6, 80e6) if venue == "bn" else (100e6, 20e6)
    if not np.isfinite(qvd):
        return 16e-4
    return 2e-4 if qvd >= a else (6e-4 if qvd >= b else 16e-4)


def hourly(sid: str, sym: str) -> pl.DataFrame:
    venue = S.SETS[sid][0]
    if venue == "l20":
        p = pl.read_parquet(S.MODX / f"{sym}_path.parquet")
        return p.select(pl.col("ts").cast(pl.Int64), pl.col("o").alias("open"), pl.col("l").alias("low"), pl.col("c").alias("close"))
    return pl.read_parquet(OUT / f"{venue}1h" / f"{sym}.parquet").select("ts", "open", "low", "close")


def funding(sid: str, sym: str) -> tuple[np.ndarray, np.ndarray, float]:
    venue = S.SETS[sid][0]
    if venue == "bn":
        p = D.RELX / "binance_funding" / f"{sym}.parquet"
        if not p.exists():
            return np.zeros(0, np.int64), np.zeros(0), 8.0
        f = pl.read_parquet(p).sort("ts")
        iv = float(f["interval_h"][-1]) if f.height else 8.0
        return f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float), iv
    if venue == "by":
        p = D.ALTWK / "funding" / f"{sym}.parquet"
        if not p.exists():
            return np.zeros(0, np.int64), np.zeros(0), 8.0
        f = pl.read_parquet(p).sort("ts")
        ts = f["ts"].to_numpy().astype(np.int64)
        iv = float(np.median(np.diff(ts[-10:])) / H) if len(ts) > 10 else 8.0
        return ts, f["rate"].to_numpy().astype(float), iv
    return np.zeros(0, np.int64), np.zeros(0), 8.0


def fund_cost(ts: np.ndarray, rate: np.ndarray, iv: float, t0: int, t1: int) -> float:
    if len(ts) == 0:
        return 0.0
    last = ts[-1]
    a, b = np.searchsorted(ts, t0, side="right"), np.searchsorted(ts, t1, side="right")
    c = float(rate[a:b].sum())
    if t1 > last:     # beyond the file: last rate x settlements due
        n_due = int((t1 - max(t0, last)) // int(iv * H))
        c += float(rate[-1]) * n_due
    return c


def trade_one(hts: np.ndarray, hop: np.ndarray, hlo: np.ndarray, hcl: np.ndarray, t: int, pe: float, sig: float, stop: bool) -> tuple[float, int]:
    """Exit price and exit time for a long entered at the close t at pe, held to t + 24 h (1h bars [t, t + 24 h))."""
    a = np.searchsorted(hts, t, side="left")
    b = np.searchsorted(hts, t + HOLD, side="left")
    if b <= a or hts[b - 1] != t + HOLD - H:
        return float("nan"), t + HOLD
    if stop:
        sp = pe * math.exp(-STOP_K * sig)
        lo = hlo[a:b]
        hit = np.where(lo <= sp)[0]
        if len(hit):
            k = a + hit[0]
            op = hop[k] if np.isfinite(hop[k]) else sp
            return float(min(sp, op)), int(hts[k] + H)
    return float(hcl[b - 1]), t + HOLD


def run_set(sid: str) -> pl.DataFrame:
    venue = S.SETS[sid][0]
    e = pl.read_parquet(OUT / f"ev_{sid}.parquet").sort("sym", "close_ms")
    rows = []
    for sym in e["sym"].unique().sort().to_list():
        es = e.filter(pl.col("sym") == sym)
        h = hourly(sid, sym)
        hts, hop, hlo, hcl = (h[c].to_numpy() for c in ("ts", "open", "low", "close"))
        hts = hts.astype(np.int64)
        fts, frt, fiv = funding(sid, sym)
        fl_last = None
        if venue == "l20":
            pan = S.l20_panel(sym)
            fl_last = dict(zip(pan["close_ms"].to_list(), pan["last"].to_list()))
            cpx = dict(zip(pan["close_ms"].to_list(), pan["c"].to_list()))
        else:
            pan = pl.read_parquet(OUT / f"{venue}4h" / f"{sym}.parquet").select("close_ms", "c", "p15")
            cpx = dict(zip(pan["close_ms"].to_list(), pan["p15" if S.SETS[sid][1] == "N" else "c"].to_list()))
        busy = {"M1": -1, "M2": -1, "M3": -1}
        for r in es.iter_rows(named=True):
            t, sig = int(r["close_ms"]), float(r["sigma4"])
            pe = cpx.get(t)
            if pe is None or not np.isfinite(pe) or not (sig > 0):
                continue
            leg = S0_LEG if venue == "l20" else TAKER + tier(float(r["qvd30"]) if r["qvd30"] is not None else float("nan"), venue)
            rden = 1 - math.exp(-STOP_K * sig)
            if venue == "l20":
                fr = fl_last.get(t)
                fc_full = (float(fr) if fr is not None and np.isfinite(fr) else 0.0) * 3
            for m in (("M1", "M2", "M3") if S.SETS[sid][1] != "N" else ("M1", "M2")):
                if t < busy[m]:
                    continue
                entry_cost = leg
                if m == "M3":
                    a = np.searchsorted(hts, t, side="left")
                    b = np.searchsorted(hts, t + 4 * H, side="left")
                    if b <= a or not (np.nanmin(hlo[a:b]) <= pe * (1 - 1e-4)):
                        rows.append({"model": m, "sym": sym, "close_ms": t, "dir": r["dir"], "seg": r["seg"], "filled": False})
                        continue
                    entry_cost = MAKER
                px, tx = trade_one(hts, hop, hlo, hcl, t, pe, sig, stop=(m == "M2"))
                if not np.isfinite(px):
                    continue
                gross = px / pe - 1
                fc = fc_full * (tx - t) / HOLD if venue == "l20" else fund_cost(fts, frt, fiv, t, tx)
                net = gross - entry_cost - leg - fc
                busy[m] = tx
                rows.append({"model": m, "sym": sym, "close_ms": t, "exit_ms": tx, "dir": r["dir"], "seg": r["seg"], "filled": True,
                             "gross": gross, "cost": entry_cost + leg, "fund": fc, "net": net, "R": net / rden, "R_gross": gross / rden,
                             "stopped": bool(tx < t + HOLD)})
    tr = pl.DataFrame(rows)
    tr.write_parquet(OUT / f"trades_{sid}.parquet")
    return tr


def summarize(tr: pl.DataFrame) -> dict:
    from ai_trader.research.casclong import common as C

    out = {}
    for m in ("M1", "M2", "M3"):
        x = tr.filter((pl.col("model") == m))
        o = {}
        for seg, sv in (("IS", 0), ("HO", 1)):
            xs = x.filter(pl.col("seg") == sv)
            f = xs.filter(pl.col("filled"))
            if f.height == 0:
                o[seg] = {"n": 0}
                continue
            day = f["close_ms"].to_numpy() // DAY
            o[seg] = {"n": f.height, "fill_rate": f.height / max(1, xs.height), "R": C.cluster_mean(f["R"].to_numpy(), day),
                      "R_gross": float(f["R_gross"].mean()), "net_bp": float(f["net"].mean() * 1e4), "gross_bp": float(f["gross"].mean() * 1e4),
                      "cost_bp": float(f["cost"].mean() * 1e4), "fund_bp": float(f["fund"].mean() * 1e4), "stopped_share": float(f["stopped"].mean()),
                      "flush_R": float(f.filter(pl.col("dir") < 0)["R"].mean()) if (f["dir"] < 0).any() else None,
                      "squeeze_R": float(f.filter(pl.col("dir") > 0)["R"].mean()) if (f["dir"] > 0).any() else None,
                      "win_rate": float((f["net"] > 0).mean())}
            yrs = f.with_columns(pl.from_epoch("close_ms", time_unit="ms").dt.year().alias("y")).group_by("y").agg(pl.col("R").mean(), pl.len().alias("n")).sort("y")
            o[seg]["per_year"] = {str(r["y"]): [round(r["R"], 4), r["n"]] for r in yrs.to_dicts()}
        out[m] = o
    return out


def daily_stream(tr: pl.DataFrame, model: str = "M1", direction: int | None = None, end_ms: int | None = None) -> "pd.Series":
    import pandas as pd

    x = tr.filter((pl.col("model") == model) & pl.col("filled"))
    if direction is not None:
        x = x.filter(pl.col("dir") == direction)
    d = x.with_columns((pl.col("exit_ms") // DAY).alias("d")).group_by("d").agg(pl.col("R").mean()).sort("d")
    s = pd.Series(d["R"].to_numpy(), index=pd.to_datetime(d["d"].to_numpy() * DAY, unit="ms"))
    end = pd.Timestamp(end_ms, unit="ms").normalize() if end_ms else s.index.max()
    return s.reindex(pd.date_range(s.index.min(), end, freq="D")).fillna(0.0)


def main() -> None:
    res = {}
    for sid in ("S1", "S0", "S2", "S3", "S4"):
        if not (OUT / f"ev_{sid}.parquet").exists():
            continue
        tr = run_set(sid)
        res[sid] = summarize(tr)
        print(sid, json.dumps({m: {s: res[sid][m][s].get("R", {}).get("mean") for s in ("IS", "HO")} for m in res[sid]}, default=float), flush=True)
    (OUT / "money.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
