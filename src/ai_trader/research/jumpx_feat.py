"""JUMPX outcomes and kline / funding / OI / CoinGecko factors per event (block JUMPX, operational clarification).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.jumpx_feat build   -> data/research/jumpx/panel.parquet

Outcomes (from P0 = open of the bar starting at t0, log units): MFE_h / MAE_h over the 5m bars opening in [t0, t0 + h),
h in {1, 4, 12, 24} h and to Sunday 20:00 ET (WKND); R_h = log(last close in the window / P0); FP_k (k = 3, 5, 10 %, log
barriers +-k/100, 24 h horizon; a bar touching both is resolved on 1m klines, then by the extreme nearer the bar open);
GB = 1 - R_sun / MFE_sun (MFE_sun > 0). sigma = sd of the 168 trailing hourly log returns (5m closes on the hour grid).

Factors use bars with close <= t0 only (the trigger bar closes at t0).
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import polars as pl

from ai_trader.research import altwk_data as A
from ai_trader.research import jumpx_data as J

HS = (1, 4, 12, 24)
KS = (3, 5, 10)
M5, H1, DAY = J.M5, J.H1, J.DAY


# ------------------------------------------------------------------ pure helpers (unit-tested)


def first_passage(o: np.ndarray, h: np.ndarray, lo: np.ndarray, p0: float, k: float) -> tuple[int, int]:
    """(+1 up first / -1 down first / 0 none / 2 ambiguous, bar index of the resolution) on bars in time order."""
    up, dn = p0 * math.exp(k), p0 * math.exp(-k)
    hu = np.flatnonzero(h >= up)
    hd = np.flatnonzero(lo <= dn)
    iu = int(hu[0]) if len(hu) else 10**9
    idn = int(hd[0]) if len(hd) else 10**9
    if iu == idn == 10**9:
        return 0, -1
    if iu < idn:
        return 1, iu
    if idn < iu:
        return -1, idn
    return 2, iu


def resolve_by_open(o: float, h: float, lo: float) -> int:
    """Ambiguous bar: the extreme nearer the bar open is assumed to come first."""
    return 1 if (h - o) <= (o - lo) else -1


def outcome_row(ts: np.ndarray, o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, t0: int, sun_ms: int) -> dict | None:
    """Outcomes of one event; None if there is no bar at / after t0 within 1 h (no entry) or the 24 h window is cut."""
    i0 = int(np.searchsorted(ts, t0))
    if i0 >= len(ts) or ts[i0] - t0 >= H1:
        return None
    p0 = float(o[i0])
    if not p0 > 0:
        return None
    end24 = t0 + 24 * H1
    if ts[-1] + M5 < end24:
        return None                                   # delisted / data ends inside the 24 h window
    r: dict = {"p0": p0, "entry_lag_min": (int(ts[i0]) - t0) / 60_000}
    for hh in HS:
        i1 = int(np.searchsorted(ts, t0 + hh * H1))
        if i1 <= i0:
            return None
        r[f"mfe_{hh}"] = math.log(float(np.max(h[i0:i1])) / p0)
        r[f"mae_{hh}"] = math.log(float(np.min(lo[i0:i1])) / p0)
        r[f"r_{hh}"] = math.log(float(c[i1 - 1]) / p0)
    if sun_ms > 0:
        i1 = int(np.searchsorted(ts, sun_ms))
        if i1 > i0:
            r["mfe_sun"] = math.log(float(np.max(h[i0:i1])) / p0)
            r["mae_sun"] = math.log(float(np.min(lo[i0:i1])) / p0)
            r["r_sun"] = math.log(float(c[i1 - 1]) / p0)
            r["gb"] = 1.0 - r["r_sun"] / r["mfe_sun"] if r["mfe_sun"] > 0 else None
            r["hours_to_sun"] = (sun_ms - t0) / H1
    i24 = int(np.searchsorted(ts, end24))
    for k in KS:
        s, j = first_passage(o[i0:i24], h[i0:i24], lo[i0:i24], p0, k / 100)
        r[f"fp_{k}_raw"] = s
        r[f"fp_{k}_bar"] = int(ts[i0 + j]) if j >= 0 else -1
        r[f"fp_{k}_t"] = ((int(ts[i0 + j]) - t0) / H1) if j >= 0 else None
        if sun_ms > 0:
            isun = int(np.searchsorted(ts, sun_ms))
            s2, _ = first_passage(o[i0:isun], h[i0:isun], lo[i0:isun], p0, k / 100)
            r[f"fpsun_{k}_raw"] = s2
    return r


def hourly_sigma(cms: np.ndarray, lc: np.ndarray, t0: int) -> float:
    grid = t0 - np.arange(168, -1, -1, dtype=np.int64) * H1
    idx = np.searchsorted(cms, grid, side="right") - 1
    if idx[0] < 0:
        idx = idx[idx >= 0]
    if len(idx) < 101:
        return float("nan")
    r = np.diff(lc[idx])
    return float(np.std(r, ddof=1))


# ------------------------------------------------------------------ per symbol


def symbol_rows(sym: str, ev: pl.DataFrame, k: pl.DataFrame, fu: pl.DataFrame | None, oi4: pl.DataFrame | None) -> list[dict]:
    ts = k["ts"].to_numpy()
    o, h, lo, c, tv = (k[x].to_numpy().astype(np.float64) for x in ("open", "high", "low", "close", "turnover"))
    cms = ts + M5
    lc = np.log(c)
    ctv = np.r_[0.0, np.cumsum(tv)]
    fts = fu["ts"].to_numpy() if fu is not None and fu.height else np.zeros(0, np.int64)
    frt = fu["rate"].to_numpy() if fu is not None and fu.height else np.zeros(0)
    ots = (oi4["ts"].to_numpy() + 4 * H1) if oi4 is not None and oi4.height else np.zeros(0, np.int64)
    ov = oi4["oi"].to_numpy() if oi4 is not None and oi4.height else np.zeros(0)
    out = []
    for e in ev.iter_rows(named=True):
        t0 = int(e["t0"])
        r = outcome_row(ts, o, h, lo, c, t0, int(e["sun_ms"]))
        if r is None:
            out.append({"symbol": sym, "band": e["band"], "t0": t0, "ok": False})
            continue
        it = int(np.searchsorted(cms, t0, side="right")) - 1          # trigger bar (close == t0)
        d0 = (t0 - M5) // DAY * DAY
        sig = hourly_sigma(cms, lc, t0)
        r["sigma1h"] = sig
        for kk in list(r):
            if kk.startswith(("mfe_", "mae_", "r_")) and r[kk] is not None and sig and math.isfinite(sig) and sig > 0:
                r[kk + "_s"] = r[kk] / sig
        # turnover: trailing 24 h, median hourly over 7 d
        j24 = int(np.searchsorted(cms, t0 - DAY, side="right"))
        r["turn24"] = float(ctv[it + 1] - ctv[j24])
        g = t0 - np.arange(168, -1, -1, dtype=np.int64) * H1
        gi = np.searchsorted(cms, g, side="right")
        hv = np.diff(ctv[gi])
        r["turn1h_med7d"] = float(np.median(hv)) if len(hv) else float("nan")
        # speed
        ds = int(np.searchsorted(cms, d0, side="right"))               # first bar closing after day open
        if it >= ds:
            base = np.searchsorted(cms, cms[ds:it + 1] - H1, side="right") - 1
            okb = base >= 0
            r1 = np.where(okb, lc[ds:it + 1] - lc[np.maximum(base, 0)], np.nan)
            r["max1h"] = float(np.nanmax(r1)) if np.isfinite(r1).any() else float("nan")
        else:
            r["max1h"] = float("nan")
        r["min_from_open"] = (t0 - d0) / 60_000
        # 30-day high before the trigger day
        a30 = int(np.searchsorted(ts, d0 - 30 * DAY))
        b30 = int(np.searchsorted(ts, d0))
        if b30 > a30:
            hi30 = float(np.max(h[a30:b30]))
            r["dist_30d_high"] = math.log(c[it] / hi30)
            r["new_30d_high"] = bool(c[it] > hi30)
            r["hist_days_30"] = (d0 - ts[a30]) / DAY
        # funding (last settled <= t0) and 90d percentile
        jf = int(np.searchsorted(fts, t0, side="right")) - 1
        if jf >= 0:
            r["fund"] = float(frt[jf])
            jf0 = int(np.searchsorted(fts, t0 - 90 * DAY, side="right"))
            win = frt[jf0:jf + 1]
            r["fund_pct90"] = float(np.mean(win < frt[jf]) + 0.5 * np.mean(win == frt[jf])) if len(win) >= 30 else None
        # 4h OI fallback (known at bucket + 4 h)
        jo = int(np.searchsorted(ots, t0, side="right")) - 1
        if jo >= 0:
            r["oi4_t0"] = float(ov[jo])
            j00 = int(np.searchsorted(ots, d0, side="right")) - 1
            j4 = int(np.searchsorted(ots, t0 - 4 * H1, side="right")) - 1
            r["dloi4_day"] = math.log(ov[jo] / ov[j00]) if j00 >= 0 and ov[j00] > 0 and ov[jo] > 0 else None
            r["dloi4_4h"] = math.log(ov[jo] / ov[j4]) if j4 >= 0 and ov[j4] > 0 and ov[jo] > 0 else None
        r["close_t0"] = float(c[it])
        r.update({"symbol": sym, "band": e["band"], "t0": t0, "ok": True})
        out.append(r)
    return out


def ambiguous_1m(sym: str, bar_ts: int, p0: float, k: float) -> int:
    """Resolve a 5m bar touching both barriers on Bybit 1m klines (public API); 2 if still ambiguous."""
    rows = A.get("/v5/market/kline", {"category": "linear", "symbol": sym, "interval": "1", "start": bar_ts,
                                      "end": bar_ts + M5 - 1, "limit": 10})["list"]
    rows = sorted(rows, key=lambda x: int(x[0]))
    up, dn = p0 * math.exp(k), p0 * math.exp(-k)
    for x in rows:
        hh, ll = float(x[2]), float(x[3])
        if hh >= up and ll <= dn:
            return 2
        if hh >= up:
            return 1
        if ll <= dn:
            return -1
    return 2


def build() -> pl.DataFrame:
    ev = J.study_events()
    J.refuse_spy(ev["symbol"].unique().to_list())
    parts = []
    for sym, g in ev.group_by("symbol", maintain_order=True):
        sym = sym[0]
        k = J.load_k5(sym)
        fp = A.RAW / "funding" / f"{sym}.parquet"
        op = A.RAW / "oi" / f"{sym}.parquet"
        fu = pl.read_parquet(fp).sort("ts") if fp.exists() else None
        oi4 = pl.read_parquet(op).sort("ts") if op.exists() else None
        rows = symbol_rows(sym, g, k, fu, oi4)
        if rows:
            parts.append(pl.DataFrame(rows, infer_schema_length=None))
        del k, rows
    p = pl.concat(parts, how="diagonal_relaxed")
    p = ev.join(p, on=["symbol", "band", "t0"], how="left")
    p.write_parquet(J.OUT / "panel_k.parquet")
    return p


def resolve_ambiguous() -> dict:
    """1m resolution of every ambiguous FP bar (cached); remaining ties by the extreme nearer the bar open."""
    p = pl.read_parquet(J.OUT / "panel_k.parquet")
    cache_p = J.OUT / "amb1m.json"
    cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
    stats = {}
    for kk in KS:
        col = f"fp_{kk}_raw"
        amb = p.filter(pl.col(col) == 2)
        n1m = nopen = 0
        for r in amb.iter_rows(named=True):
            key = f"{r['symbol']}|{r[f'fp_{kk}_bar']}|{kk}"
            if key not in cache:
                try:
                    cache[key] = ambiguous_1m(r["symbol"], int(r[f"fp_{kk}_bar"]), float(r["p0"]), kk / 100)
                except Exception:  # noqa: BLE001 - falls back to the open rule
                    cache[key] = 2
        cache_p.write_text(json.dumps(cache))
        res = []
        for r in p.select("symbol", "p0", col, f"fp_{kk}_bar").iter_rows():
            sym, _p0, raw, bar = r
            if raw != 2:
                res.append(raw)
                continue
            v = cache.get(f"{sym}|{bar}|{kk}", 2)
            if v == 2:
                nopen += 1
                res.append(None)      # filled by the open rule below
            else:
                n1m += 1
                res.append(v)
        stats[kk] = {"ambiguous": amb.height, "resolved_1m": n1m, "by_open_rule": nopen}
        p = p.with_columns(pl.Series(f"fp_{kk}_res", res, dtype=pl.Int64))
    # open rule needs the bar OHLC: fetch from k5
    need = p.filter(pl.any_horizontal([(pl.col(f"fp_{kk}_raw") == 2) & pl.col(f"fp_{kk}_res").is_null() for kk in KS]))
    fix = {}
    for sym, g in need.group_by("symbol"):
        k = J.load_k5(sym[0])
        ts = k["ts"].to_numpy()
        for r in g.iter_rows(named=True):
            for kk in KS:
                if r[f"fp_{kk}_raw"] == 2 and r[f"fp_{kk}_res"] is None:
                    i = int(np.searchsorted(ts, r[f"fp_{kk}_bar"]))
                    fix[(sym[0], r["band"], r["t0"], kk)] = resolve_by_open(float(k["open"][i]), float(k["high"][i]), float(k["low"][i]))
    for kk in KS:
        vals = [fix.get((s, b, t, kk), v) for s, b, t, v in p.select("symbol", "band", "t0", f"fp_{kk}_res").iter_rows()]
        p = p.with_columns(pl.Series(f"fp_{kk}_res", vals, dtype=pl.Int64)).with_columns(
            pl.when(pl.col(f"fp_{kk}_res") == 1).then(1.0).when(pl.col(f"fp_{kk}_res") == -1).then(0.0).otherwise(None).alias(f"fp_{kk}"),
            pl.when(pl.col(f"fp_{kk}_raw") == 2).then(0.0).when(pl.col(f"fp_{kk}_raw") == 1).then(1.0)
            .when(pl.col(f"fp_{kk}_raw") == -1).then(0.0).otherwise(None).alias(f"fp_{kk}_cons"))
        if f"fpsun_{kk}_raw" in p.columns:
            p = p.with_columns(pl.when(pl.col(f"fpsun_{kk}_raw") == 1).then(1.0).when(pl.col(f"fpsun_{kk}_raw").is_in([-1, 2])).then(
                pl.when(pl.col(f"fpsun_{kk}_raw") == 2).then(None).otherwise(0.0)).otherwise(None).alias(f"fpsun_{kk}"))
    p.write_parquet(J.OUT / "panel_k.parquet")
    (J.OUT / "amb_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


# ------------------------------------------------------------------ merge: OI15, flow, book, CoinGecko, spread, breadth


def _oi15_cols(p: pl.DataFrame) -> pl.DataFrame:
    rows = []
    d = J.OUT / "oi15"
    for sym, g in p.group_by("symbol"):
        f = d / f"{sym[0]}.parquet"
        if not f.exists():
            continue
        o = pl.read_parquet(f).unique(["ts"]).sort("ts")
        if o.height == 0:
            continue
        kts = o["ts"].to_numpy() + 15 * 60_000           # known at stamp + 15 min
        ov = o["oi"].to_numpy()
        for t0, band in zip(g["t0"], g["band"]):
            d0 = (t0 - M5) // DAY * DAY
            j = int(np.searchsorted(kts, t0, side="right")) - 1
            j0 = int(np.searchsorted(kts, d0, side="right")) - 1
            j4 = int(np.searchsorted(kts, t0 - 4 * H1, side="right")) - 1
            ok = j >= 0 and kts[j] > t0 - H1 and ov[j] > 0
            rows.append({"symbol": sym[0], "band": band, "t0": t0, "oi15_t0": float(ov[j]) if ok else None,
                         "dloi_day15": math.log(ov[j] / ov[j0]) if ok and j0 >= 0 and kts[j0] > d0 - H1 and ov[j0] > 0 else None,
                         "dloi_4h15": math.log(ov[j] / ov[j4]) if ok and j4 >= 0 and kts[j4] > t0 - 5 * H1 and ov[j4] > 0 else None})
    return pl.DataFrame(rows, schema={"symbol": pl.Utf8, "band": pl.Utf8, "t0": pl.Int64, "oi15_t0": pl.Float64,
                                      "dloi_day15": pl.Float64, "dloi_4h15": pl.Float64})


def _cg_cols(p: pl.DataFrame) -> pl.DataFrame:
    from ai_trader.research import altwk_study as S

    mp, hist = S._cg_tables()
    rows = []
    for sym, g in p.group_by("symbol"):
        sym = sym[0]
        m, h = mp.get(sym), hist.get(sym)
        if m is None or h is None:
            continue
        k = J.load_k5(sym)
        f = k.select((pl.col("ts") + M5).alias("close_ms"), "close")
        err = S._validate_cg(f, h, m["mult"])
        if err is None or err > 0.10:
            continue
        cap = m.get("max") or m.get("total")
        t0 = g["t0"].to_numpy().astype(np.int64)
        sup = S._supply(f, t0, g["close_t0"].to_numpy().astype(float), h, m["mult"], cap)
        for i in range(len(t0)):
            rows.append({"symbol": sym, "band": g["band"][i], "t0": int(t0[i]), "mcap": float(sup["mcap"][i]),
                         "ovh": float(sup["ovh"][i]), "mcap_pit": bool(sup["mcap_pit"][i])})
    return pl.DataFrame(rows, schema={"symbol": pl.Utf8, "band": pl.Utf8, "t0": pl.Int64, "mcap": pl.Float64, "ovh": pl.Float64,
                                      "mcap_pit": pl.Boolean})


def merge() -> pl.DataFrame:
    from ai_trader.research import altwk_study as S

    p = pl.read_parquet(J.OUT / "panel_k.parquet").filter(pl.col("ok"))
    # BTC / ETH 4h and 24h returns at t0
    t0 = p["t0"].to_numpy()
    bc, bcl = J.ref_series("BTCUSDT")
    ec, ecl = J.ref_series("ETHUSDT")
    p = p.with_columns(btc4=pl.Series(J.ret_at(bc, bcl, t0, 4 * H1)), eth4=pl.Series(J.ret_at(ec, ecl, t0, 4 * H1)))
    # breadth: other eligible symbols whose first >= 10 % crossing of the UTC day is <= t0
    ev = pl.read_parquet(J.OUT / "events.parquet").filter(pl.col("eligible") & pl.col("band").is_in(["B2", "B3", "B4", "B5"]))
    first = ev.group_by("symbol", "date").agg(pl.col("t0").min().alias("tc")).sort("tc")
    by_day: dict = {}
    for s, d, tc in first.iter_rows():
        by_day.setdefault(d, ([], []))
        by_day[d][0].append(tc)
        by_day[d][1].append(s)
    br = []
    for s, d, t in p.select("symbol", "date", "t0").iter_rows():
        tcs, ss = by_day.get(d, ([], []))
        n = int(np.searchsorted(np.asarray(tcs), t, side="right"))
        own = any(ss[i] == s for i in range(n))
        br.append(n - int(own))
    p = p.with_columns(breadth=pl.Series(br, dtype=pl.Int64))
    # OI 15 min, flow, book, CoinGecko
    p = p.join(_oi15_cols(p), on=["symbol", "band", "t0"], how="left")
    fl = J.OUT / "flow.parquet"
    if fl.exists():
        f = pl.read_parquet(fl).filter(pl.col("status") == "ok").select(
            "symbol", "t0", "buy_usd", "sell_usd").unique(["symbol", "t0"])
        p = p.join(f, on=["symbol", "t0"], how="left").with_columns(
            flow_imb=(pl.col("buy_usd") - pl.col("sell_usd")) / (pl.col("buy_usd") + pl.col("sell_usd")))
    obp = J.OUT / "ob.parquet"
    if obp.exists():
        o = pl.read_parquet(obp).filter((pl.col("status") == "ok") & pl.col("ok")).select(
            "symbol", "t0", "spread_bp", "dep_b_10", "dep_a_10", "dep_b_5", "dep_a_5", "dep_b_20", "dep_a_20",
            "buy_cost_bp", "sell_cost_bp", "last_ts").unique(["symbol", "t0"])
        p = p.join(o, on=["symbol", "t0"], how="left").with_columns(
            depth1=pl.col("dep_b_10") + pl.col("dep_a_10"),
            ob_stale_s=(pl.col("t0") - pl.col("last_ts")) / 1000)
        p = p.with_columns(thin=(pl.col("turn1h_med7d") / pl.col("depth1")).log())
    p = p.join(_cg_cols(p), on=["symbol", "band", "t0"], how="left")
    # spread: measured (book) else the ALTWK cost model (log spread on log 24 h turnover)
    cm = S._cost_model(1.0)
    sp_model = np.exp(cm.a + cm.b * np.log(np.maximum(p["turn24"].to_numpy(), 1.0)))
    p = p.with_columns(spread_model_bp=pl.Series(sp_model))
    if "spread_bp" in p.columns:
        p = p.with_columns(spread_use_bp=pl.coalesce("spread_bp", "spread_model_bp"), spread_measured=pl.col("spread_bp").is_not_null())
    else:
        p = p.with_columns(spread_use_bp=pl.col("spread_model_bp"), spread_measured=pl.lit(False))
    p = p.with_columns(
        dloi_day=pl.coalesce("dloi_day15", "dloi4_day"), dloi_4h=pl.coalesce("dloi_4h15", "dloi4_4h"),
        oi_src=pl.when(pl.col("dloi_day15").is_not_null()).then(pl.lit("15m")).when(pl.col("dloi4_day").is_not_null())
        .then(pl.lit("4h")).otherwise(pl.lit("none")),
        oi_turn=(pl.coalesce("oi15_t0", "oi4_t0") * pl.col("close_t0") / pl.col("turn24")).log(),
        att=(pl.col("turn24") / pl.col("mcap")).log(), lmcap=pl.col("mcap").log(),
        new=pl.col("age_d") < 90, hour=((pl.col("t0") - M5) // H1 % 24).cast(pl.Int32),
        fund_neg=pl.col("fund") < 0,
    )
    p.write_parquet(J.OUT / "panel.parquet")
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "ambiguous", "merge"])
    a = ap.parse_args()
    if a.cmd == "build":
        p = build()
        print(p.height, int(p["ok"].sum()))
    elif a.cmd == "merge":
        p = merge()
        print(p.height, p.columns)
    else:
        print(json.dumps(resolve_ambiguous()))


if __name__ == "__main__":
    main()
