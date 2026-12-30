"""FUNDDECAY data: the allperp Bybit origin panel (READAUD's frozen origin features), Binance's H-AUD-DECAY rows, the generic
H-AUD-DECAY row builder (used on Deribit's F8 series) and the lake funding reader of the later read.

Panel (OSA-FPHI-REFIT): every allperp funding file (data/research/allperp/funding, 1,127 perps incl. 288 closed), prints with
ts < 2026-12-30 00:00, sorted, one print per ts. Origins = readaud.fread.origins (00:00 UTC settlements with a full 90-day
history); features = readaud.fread.origin_features (pct = mid-rank of the last print in the 90-day window rounded to 3
decimals, last, mean_90 = mu, interval_h from the last two prints); decile extreme = pct >= 0.90 or <= 0.10; eligible =
extreme, last != 0, no interval switch in [t - 7 d, t + 7 d], every expected settlement in (t, t + 7 d] and (t, t + 24 h]
present. Type from data/research/allperp/universe.json ('' and 'innovation' = crypto; stock / ETF / commodity / forex =
TradFi). counts_only / realised=False never reads a rate after t (the eligibility mechanics come from timestamps only).
"""

from __future__ import annotations

import gc
import hashlib
import json

import numpy as np
import polars as pl

from . import common as C

AP = C.ROOT / "data" / "research" / "allperp"
APF = AP / "funding"
BN = C.ROOT / "data" / "research" / "relx" / "binance_funding"
HAUD_ROWS = C.ROOT / "data" / "research" / "deskaud2" / "out" / "decay_rows.parquet"
DBT_IN = C.ROOT / "data" / "research" / "dbtfund" / "in" / "funding"


def universe() -> dict:
    return json.loads((AP / "universe.json").read_text(encoding="utf-8"))["symbols"]


def kind_of(u: dict) -> str:
    return "tradfi" if (u.get("type") or "") in C.TRADFI else "crypto"


def files() -> list:
    return sorted(APF.glob("*.parquet"))


def manifest() -> dict:
    """sha256 over (name, file sha256) of every allperp funding file and the universe file: the frozen input."""
    h = hashlib.sha256()
    n = 0
    for f in files():
        h.update(f.name.encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
        n += 1
    h.update(hashlib.sha256((AP / "universe.json").read_bytes()).digest())
    return {"files": n, "sha256": h.hexdigest()}


def series(path, cut: int = C.FP_CUT) -> tuple[np.ndarray, np.ndarray]:
    d = pl.read_parquet(path, columns=["ts", "rate"]).filter(pl.col("ts") < cut)
    ts = d["ts"].to_numpy().astype(np.int64)
    r = d["rate"].to_numpy().astype(float)
    o = np.argsort(ts, kind="stable")
    ts, r = ts[o], r[o]
    keep = np.r_[np.diff(ts) != 0, True] if len(ts) else np.array([], bool)
    return ts[keep], r[keep]


def panel(realised: bool = False, symbols: list[str] | None = None, seg_fn=C.segment) -> tuple[pl.DataFrame, dict]:
    """Decile-extreme origins of every allperp perp in a segment (IS / HO), with eligibility, mu30, type and closed flag;
    realised adds real24 / real7 and READAUD's own eligibility columns (the run). counts covers all origins."""
    from ai_trader.research.readaud import fread as F

    uni = universe()
    rows = []
    cnt: dict = {}
    for f in files():
        s = f.stem
        if symbols is not None and s not in symbols:
            continue
        ts, r = series(f)
        o = F.origins(ts)
        if not len(o):
            continue
        seg = seg_fn(ts[o])
        keep = seg != ""
        o, seg = o[keep], seg[keep]
        if not len(o):
            continue
        u = uni.get(s, {})
        kd = kind_of(u)
        feat = F.origin_features(ts, r, o, realised=realised)
        ext = (feat["pct"] >= F.DECILE_HI) | (feat["pct"] <= F.DECILE_LO)
        for sg in ("IS", "HO"):
            m = seg == sg
            c = cnt.setdefault(f"{kd}|{sg}", {"origins": 0, "extreme": 0, "symbols": 0, "symbols_extreme": 0})
            c["origins"] += int(m.sum())
            c["extreme"] += int((m & ext).sum())
            c["symbols"] += int(m.any())
            c["symbols_extreme"] += int((m & ext).any())
        if not ext.any():
            continue
        oe, sge = o[ext], seg[ext]
        d = {"symbol": [s] * len(oe), "t": ts[oe], "seg": list(sge), "kind": [kd] * len(oe), "type": [u.get("type") or ""] * len(oe),
             "closed": [bool(u.get("end_ms") is not None or u.get("status") != "Trading")] * len(oe)}
        for k in ("pct", "last", "mean_90", "interval_h"):
            d[k] = feat[k][ext]
        el = C.eligibility_ts(ts, oe)
        for k in ("switch", "n7_exp", "n7_act", "n24_act", "n24_exp"):
            d[f"{k}_ts"] = el[k]
        if realised:
            for k in ("switch", "n7_exp", "n7_act", "n24_act", "real24", "real7", "decay7"):
                d[k] = feat[k][ext]
        d["mu30"] = C.window_mean(ts, r, oe, C.WIN30)
        rows.append(pl.DataFrame(d))
        del ts, r
    gc.collect()
    df = pl.concat(rows, how="vertical_relaxed") if rows else pl.DataFrame()
    return df, cnt


def eligible(df: pl.DataFrame) -> pl.DataFrame:
    """Registered eligibility (timestamp mechanics; equal to readaud.fread.eligible plus the 24 h count)."""
    return df.filter((pl.col("last") != 0) & (pl.col("switch_ts") == 0) & (pl.col("n7_act_ts") == pl.col("n7_exp_ts"))
                     & (pl.col("n24_act_ts") == pl.col("n24_exp_ts")) & pl.col("interval_h").is_finite() & (pl.col("interval_h") > 0))


def with_s(df: pl.DataFrame, mu_col: str = "mean_90") -> pl.DataFrame:
    """Adds in_S (C.in_scored_set with the chosen decay target) and E085 = s x decay_sum(0.85) (desk comparator, known at t)."""
    if df.height == 0:
        return df.with_columns(pl.lit(False).alias("in_S"), pl.lit(None, dtype=pl.Float64).alias("E085"))
    last, mu, iv = (df[c].to_numpy() for c in ("last", mu_col, "interval_h"))
    s = np.sign(last)
    return df.with_columns(pl.Series("in_S", C.in_scored_set(last, mu, iv)), pl.Series("E085", s * C.decay_sum(last, mu, iv, 24.0, C.PHI_DESK)))


# ---------------------------------------------------------------------------------------------- Binance (H-AUD-DECAY)
def haud_rows_stored() -> pl.DataFrame:
    return pl.read_parquet(HAUD_ROWS)


def haud_build(sym: str, ts: np.ndarray, kt: np.ndarray, r: np.ndarray, counts_only: bool = False) -> pl.DataFrame:
    """deskaud2.decay.build's rows for any (ts, known_ts, rate) series (same code path, the input swapped): 00:00 UTC
    settlements with >= 90 days of prints before them, known within 60 s; pct = desk pct_rank rounded to 3 decimals;
    interval from the last two prints; mu = the 90-day window mean; switch over [t - 7 d, t + 7 d]; full7; n24 counts;
    decay24 = desk decay_cost(last, mu, iv, 24); real24 = the rates settled in (t, t + 24 h] (not with counts_only)."""
    from ai_trader.desk.xs import decay_cost, pct_rank
    from ai_trader.research.deskaud2 import decay as DD

    if len(ts) < 10:
        return pl.DataFrame()
    last_ts = int(ts[-1])
    idx = np.flatnonzero((ts % C.DAY == 0) & (ts - ts[0] >= DD.WIN90))
    rows = []
    for i in idx:
        t = int(ts[i])
        if kt[i] > t + DD.KNOWN_LAG:
            continue
        lo = np.searchsorted(ts, t - DD.WIN90, "right")
        w = r[lo:i + 1]
        last = float(r[i])
        pct = round(pct_rank(w, last), 3)
        iv = (ts[i] - ts[i - 1]) / C.H1 if i > 0 else float("nan")
        mu = float(np.mean(w))
        j7 = np.searchsorted(ts, t - DD.WIN7, "left")
        k7 = np.searchsorted(ts, t + DD.WIN7, "right")
        k24 = np.searchsorted(ts, t + C.DAY, "right")
        sp = np.diff(ts[j7:k7])
        switch = (len(np.unique(sp)) > 1) if len(sp) else True
        full7 = t + DD.WIN7 <= last_ts
        n24_exp = int(round(24 / iv)) if iv > 0 else -1
        n24_act = int(k24 - i - 1)
        row = {"symbol": sym, "t": t, "pct": pct, "last": last, "mu": mu, "interval_h": iv, "switch": bool(switch),
               "full7": bool(full7), "n24_exp": n24_exp, "n24_act": n24_act}
        row["decay24"] = decay_cost(last, mu, iv, 24.0) if iv > 0 else float("nan")
        if not counts_only:
            row["real24"] = float(np.sum(r[i + 1:k24]))
        rows.append(row)
    return pl.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- Deribit (DBTFUND's F8)
def dbt_series(check_lake: bool = True) -> tuple[dict, dict]:
    """DBTFUND's frozen F8 inputs (ts = 8h grid point T, rate = sum of the eight 1h prints over [T - 8 h, T)); with
    check_lake, dbtfund.run.inputs_unchanged rebuilds them from the lake on DBTFUND's cut and stops on any difference."""
    chk = {}
    if check_lake:
        from ai_trader.research.dbtfund.run import inputs_unchanged

        chk = inputs_unchanged()
    out = {}
    for e in ("BTC", "ETH"):
        f = pl.read_parquet(DBT_IN / f"{e}.parquet")
        out[e] = (f["ts"].to_numpy().astype(np.int64), f["rate"].to_numpy().astype(float))
    return out, chk


def dbt_rows(series_: dict, counts_only: bool = False) -> pl.DataFrame:
    """H-AUD-DECAY rows on the F8 series (known at T + 2 s, inside the 60 s rule) with DESKAUD-2's segments."""
    from ai_trader.research.deskaud2 import decay as DD

    rows = []
    for e, (ts, r) in series_.items():
        d = haud_build(e, ts, ts.copy(), r, counts_only=counts_only)
        if d.height:
            rows.append(d)
    df = pl.concat(rows, how="vertical_relaxed")
    return df.with_columns(pl.Series("seg", DD.segment_of(df["t"].to_numpy())))


# ---------------------------------------------------------------------------------------------- lake funding (later read)
def lake_series(as_of, start_ms: int) -> tuple[dict, dict]:
    """Bybit funding from the lake (Lake.read_asof('funding', as_of), venue bybit, known_ts <= as_of) per crypto symbol
    (latest instruments snapshot's symbol_type not in C.TRADFI), prints from start_ms, one per event_ts (last kept)."""
    from datetime import UTC, datetime

    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET memory_limit = '500MB'")
    lk.con.execute("SET threads = 1")
    d = lk.read_asof("funding", as_of, start=datetime.fromtimestamp(start_ms / 1000, UTC), filters={"venue": "bybit"},
                     columns=["symbol", "event_ts", "rate", "known_ts"])
    d = d.filter(pl.col("known_ts") <= as_of).sort(["symbol", "event_ts"]).unique(["symbol", "event_ts"], keep="last", maintain_order=True)
    ins = lk.read_asof("instruments", as_of, columns=None)
    types = {}
    if ins.height and "symbol_type" in ins.columns:
        t = ins.sort("event_ts").group_by("symbol").agg(pl.col("symbol_type").last())
        types = {s: (x or "") for s, x in zip(t["symbol"].to_list(), t["symbol_type"].to_list(), strict=True)}
    out, info = {}, {"symbols": 0, "tradfi_excluded": 0}
    for (s,), g in d.group_by(["symbol"]):
        if types.get(s, "") in C.TRADFI:
            info["tradfi_excluded"] += 1
            continue
        out[s] = (g["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), g["rate"].cast(pl.Float64).to_numpy())
        info["symbols"] += 1
    return out, info


def allperp_map(cut: int, need_last: int) -> tuple[dict, dict]:
    """Crypto allperp series with prints ts < cut (the later read's source if the user refreshed allperp): {symbol: (ts, r)}
    and the count of crypto perps whose last print is >= need_last."""
    uni = universe()
    out, n_reach = {}, 0
    for f in files():
        if kind_of(uni.get(f.stem, {})) != "crypto":
            continue
        ts, r = series(f, cut)
        if len(ts):
            out[f.stem] = (ts, r)
            n_reach += int(ts[-1] >= need_last)
    return out, {"crypto_files": len(out), "reaching": n_reach}


def panel_from_series(ser: dict, seg_fn, realised: bool) -> pl.DataFrame:
    """The allperp panel's construction for an in-memory {symbol: (ts, rate)} map (later read); kind = crypto."""
    from ai_trader.research.readaud import fread as F

    rows = []
    for s, (ts, r) in ser.items():
        o = F.origins(ts)
        if not len(o):
            continue
        seg = seg_fn(ts[o])
        keep = seg != ""
        o = o[keep]
        if not len(o):
            continue
        feat = F.origin_features(ts, r, o, realised=realised)
        ext = (feat["pct"] >= F.DECILE_HI) | (feat["pct"] <= F.DECILE_LO)
        if not ext.any():
            continue
        oe = o[ext]
        d = {"symbol": [s] * len(oe), "t": ts[oe], "seg": list(seg[keep][ext]), "kind": ["crypto"] * len(oe)}
        for k in ("pct", "last", "mean_90", "interval_h"):
            d[k] = feat[k][ext]
        el = C.eligibility_ts(ts, oe)
        for k in ("switch", "n7_exp", "n7_act", "n24_act", "n24_exp"):
            d[f"{k}_ts"] = el[k]
        if realised:
            for k in ("real24", "real7"):
                d[k] = feat[k][ext]
        d["mu30"] = C.window_mean(ts, r, oe, C.WIN30)
        rows.append(pl.DataFrame(d))
    return pl.concat(rows, how="vertical_relaxed") if rows else pl.DataFrame()
