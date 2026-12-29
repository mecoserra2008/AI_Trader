"""LIFE data: notices, the union daily-bar universe (trendx 614 + by1h-only perps), funding and OI, and the weekly
coin-origin panel with H-LIFE-1 features and targets (registered: research/hypotheses_pending/LIFE.yaml, ee63330).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 \
        --name life_data -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.life.data
        -> data/research/life/{panel.parquet, notices.parquet, symbols.parquet, listings.parquet, data_meta.json}

Read-only inputs; nothing is downloaded; data/lake is only read (instruments snapshot for the TradFi filter).
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.life import common as C

TX = C.ROOT / "data" / "research" / "trendx" / "daily_panel.parquet"
BY1H = C.ROOT / "data" / "research" / "casclong" / "by1h"
ALTF = C.ROOT / "data" / "research" / "altwk" / "raw" / "funding"
WMS_F = C.ROOT / "data" / "research" / "wms" / "funding.parquet"
WMS_OI = C.ROOT / "data" / "research" / "wms" / "oi.parquet"
WMN = C.ROOT / "data" / "research" / "wmn" / "events.parquet"
WMN_BUILT = C.ms(2026, 11, 27) + int(22.6 * 3_600_000)      # events.parquet mtime 2026-11-27 22:40 UTC (approx.)

EXCL_TITLE = re.compile(r"updated|relisting|migration|swap|inverse|\bUSDC Perpetual|termination|grid bot|\bUSD\b", re.I)
MIGRATIONS = ("RNDR", "FET", "OCEAN", "AGIX", "GAL", "KLAY", "FTM", "TOMO", "MKR", "LIT", "DAR", "BNX", "AI16Z", "BUSD", "FDUSD")
BNX_2025 = C.ms(2025, 1, 1)
FEATS_BASE = ["lt30", "dlt90", "rk"]
FEATS_FULL = FEATS_BASE + ["loi", "oi_miss", "lage", "age_cens", "dd90", "ddv", "lpx", "lrv", "fmean", "fext", "fund_miss",
                           "spot90", "x90"]
ORIG0 = C.T0_TRAIN
ORIG1 = C.ms(2026, 12, 7)


def _base(sym: str) -> str:
    b = sym[:-4] if sym.endswith("USDT") else sym
    b = re.sub(r"^1(0)+", "", b)
    return b


def is_migration(sym: str, kt: int) -> bool:
    b = _base(sym)
    if b == "BNX":
        return kt >= BNX_2025
    return b in MIGRATIONS


# ------------------------------------------------------------------------------------------------------------ notices
def _kt(row) -> int:
    kt = int(row["known_ts"])
    if row["precision"] == "1ms_date":
        kt = kt // C.DAY * C.DAY + C.DAY - 1000          # 23:59:59 UTC of the date
    return kt


def notices() -> pd.DataFrame:
    """One row per (kind, symbol, known_ts): kind in {perp (qualifying), spot, x, lperp, lspot}."""
    e = pd.read_parquet(WMN)
    rows = []
    for _, r in e[e["category"].isin(["delist_perp", "delist_spot", "listing_perp", "listing_spot"]) & (e["source"] == "bybit_ann")].iterrows():
        cat = r["category"]
        kt = _kt(r)
        if cat == "delist_perp" and EXCL_TITLE.search(r["title"] or ""):
            continue
        kind = {"delist_perp": "perp", "delist_spot": "spot", "listing_perp": "lperp", "listing_spot": "lspot"}[cat]
        for s in r["symbols"]:
            rows.append((kind, s, kt, r["title"]))
    for _, r in e[(e["category"] == "x_delist")].iterrows():
        kt = int(r["known_ts"])
        if r["source"] == "okx_ann":
            try:
                bp = int(json.loads(r["extra"]).get("businessPTime") or 0)
            except (ValueError, TypeError):
                bp = 0
            if bp and bp < kt - 30 * C.DAY:
                continue
        for s in r["symbols"]:
            rows.append(("x", s, kt, r["title"]))
    N = pd.DataFrame(rows, columns=["kind", "sym", "kt", "title"]).sort_values(["kind", "sym", "kt"]).reset_index(drop=True)
    # qualifying perp notices: drop repeats of the same symbol within 30 days of an earlier kept one
    keep = []
    last: dict[str, int] = {}
    for i, r in N.iterrows():
        if r["kind"] != "perp":
            keep.append(True)
            continue
        p = last.get(r["sym"])
        if p is not None and r["kt"] - p <= 30 * C.DAY:
            keep.append(False)
            continue
        last[r["sym"]] = r["kt"]
        keep.append(True)
    N = N[np.array(keep)].reset_index(drop=True)
    # spot notices within 24 h before a qualifying perp notice of the same symbol are excluded
    perp = N[N["kind"] == "perp"].groupby("sym")["kt"].apply(lambda s: np.sort(s.to_numpy())).to_dict()
    drop = []
    for i, r in N[N["kind"] == "spot"].iterrows():
        pk = perp.get(r["sym"])
        if pk is not None and np.any((pk >= r["kt"]) & (pk - r["kt"] <= C.DAY)):
            drop.append(i)
    N = N.drop(index=drop).reset_index(drop=True)
    N["migration"] = [is_migration(s, k) if kd == "perp" else False for kd, s, k in zip(N["kind"], N["sym"], N["kt"])]
    return N


# ------------------------------------------------------------------------------------------------------------ bars
def tradfi_symbols() -> set[str]:
    from ai_trader.storage.lake import Lake

    try:
        df = Lake().read_asof("instruments", pd.Timestamp("2026-12-29T00:00:00Z").to_pydatetime(),
                              columns=["symbol", "symbol_type", "category"])
    except Exception as ex:  # noqa: BLE001
        print("instruments read failed:", ex)
        return set()
    df = df.filter(pl.col("category") == "linear")
    return set(df.filter(~pl.col("symbol_type").fill_null("").is_in(["", "innovation"]))["symbol"].to_list())


def by1h_daily(sym: str) -> pl.DataFrame:
    h = pl.read_parquet(BY1H / f"{sym}.parquet", columns=["ts", "open", "high", "low", "close", "qv"]).sort("ts")
    return (h.with_columns((pl.col("ts") // C.DAY).alias("bday"))
            .group_by("bday").agg(pl.col("open").first().alias("o"), pl.col("high").max().alias("h"), pl.col("low").min().alias("l"),
                                  pl.col("close").last().alias("c"), pl.col("qv").sum().alias("turnover"))
            .sort("bday"))


def by1h_oi(sym: str) -> tuple[np.ndarray, np.ndarray]:
    h = pl.read_parquet(BY1H / f"{sym}.parquet", columns=["ts", "oi"]).drop_nulls("oi").sort("ts")
    return h["ts"].to_numpy() + 4 * C.H1, h["oi"].to_numpy().astype(float)


def funding_days(rates_ts: np.ndarray, rates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Observed bar days (bar day = (s - 1) // DAY) and their daily sums."""
    if len(rates_ts) == 0:
        return np.array([], np.int64), np.array([])
    bd = ((rates_ts - 1) // C.DAY).astype(np.int64)
    u, inv = np.unique(bd, return_inverse=True)
    return u, np.bincount(inv, weights=rates)


def load_bars() -> tuple[dict, dict]:
    """Per symbol: dict(bday, o, h, l, c, turnover, src); and symbol meta."""
    tf = tradfi_symbols()
    P = pl.read_parquet(TX, columns=["sym", "bday", "o", "h", "l", "c", "turnover"])
    bars, meta = {}, {}
    for (sym,), g in P.group_by("sym", maintain_order=True):
        if sym in tf:
            continue
        g = g.sort("bday")
        bars[sym] = {k: g[k].to_numpy() for k in ("bday", "o", "h", "l", "c", "turnover")}
        bars[sym]["bday"] = bars[sym]["bday"].astype(np.int64)
        meta[sym] = {"src": "trendx"}
    del P
    gc.collect()
    by_syms = sorted(p.stem for p in BY1H.glob("*.parquet"))
    for sym in by_syms:
        meta.setdefault(sym, {"src": None})
        meta[sym]["in_by"] = True
        if sym in tf or sym in bars:
            continue
        d = by1h_daily(sym)
        bars[sym] = {k: d[k].to_numpy() for k in ("bday", "o", "h", "l", "c", "turnover")}
        bars[sym]["bday"] = bars[sym]["bday"].astype(np.int64)
        meta[sym]["src"] = "by1h"
    for s in list(meta):
        if s not in bars:
            meta.pop(s)
    return bars, meta


def load_funding(syms) -> dict:
    out = {}
    w = pl.read_parquet(WMS_F).sort("symbol", "ts")
    wd = {s: g for (s,), g in w.group_by("symbol")}
    for s in syms:
        ts, r = [], []
        g = wd.get(s)
        if g is not None:
            g = g.filter(pl.col("ts") < C.BY1H_START)
            ts.append(g["ts"].to_numpy())
            r.append(g["rate"].to_numpy().astype(float))
        p = ALTF / f"{s}.parquet"
        if p.exists():
            a = pl.read_parquet(p).filter(pl.col("ts") >= C.BY1H_START).sort("ts")
            ts.append(a["ts"].to_numpy())
            r.append(a["rate"].to_numpy().astype(float))
        if ts:
            t = np.concatenate(ts).astype(np.int64)
            rr = np.concatenate(r)
            o = np.argsort(t, kind="stable")
            out[s] = funding_days(t[o], rr[o])
        else:
            out[s] = (np.array([], np.int64), np.array([]))
    return out


def load_oi(syms, meta) -> dict:
    w = pl.read_parquet(WMS_OI).sort("symbol", "ts")
    wd = {s: g for (s,), g in w.group_by("symbol")}
    out = {}
    for s in syms:
        ks, vs = [], []
        g = wd.get(s)
        if g is not None:
            ks.append(g["ts"].to_numpy() + C.DAY)
            vs.append(g["oi"].to_numpy().astype(float))
        if meta.get(s, {}).get("in_by"):
            k, v = by1h_oi(s)
            ks.append(k)
            vs.append(v)
        if ks:
            k = np.concatenate(ks).astype(np.int64)
            v = np.concatenate(vs)
            o = np.argsort(k, kind="stable")
            out[s] = (k[o], v[o])
        else:
            out[s] = (np.array([], np.int64), np.array([]))
    return out


def listing_dates(bars: dict, meta: dict, N: pd.DataFrame) -> dict:
    lp = N[N["kind"] == "lperp"].groupby("sym")["kt"].min().to_dict()
    res = {}
    for s, b in bars.items():
        fb = int(b["bday"][0]) * C.DAY
        src_start = C.TX_START if meta[s]["src"] == "trendx" else C.BY1H_START
        L = fb
        n_kt = lp.get(s)
        if n_kt is not None and n_kt < L:
            L = int(n_kt)
        cens = (fb - src_start < 7 * C.DAY) and not (n_kt is not None and n_kt < fb)
        res[s] = (L, bool(cens), fb)
    return res


# ------------------------------------------------------------------------------------------------------------ panel
def _med(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def build_panel(orig0: int = ORIG0, orig1: int = ORIG1, out_name: str = "panel.parquet") -> dict:
    N = notices()
    bars, meta = load_bars()
    syms = sorted(bars)
    fund = load_funding(syms)
    oi = load_oi(syms, meta)
    lst = listing_dates(bars, meta, N)
    origins = C.mondays(orig0, orig1)
    perp = {s: np.sort(g["kt"].to_numpy()) for s, g in N[N["kind"] == "perp"].groupby("sym")}
    spot = {s: np.sort(g["kt"].to_numpy()) for s, g in N[N["kind"] == "spot"].groupby("sym")}
    xd = {s: np.sort(g["kt"].to_numpy()) for s, g in N[N["kind"] == "x"].groupby("sym")}
    mig = {s: np.sort(g["kt"].to_numpy()) for s, g in N[(N["kind"] == "perp") & N["migration"]].groupby("sym")}
    end_day = max(int(b["bday"][-1]) for b in bars.values())
    rows = []
    n_assert = 0
    for s in syms:
        b = bars[s]
        bd, o, h, lo, c, tu = b["bday"], b["o"].astype(float), b["h"].astype(float), b["l"].astype(float), b["c"].astype(float), b["turnover"].astype(float)
        tu = np.where(np.isfinite(tu), tu, 0.0)
        typ = (h + lo + c) / 3.0
        k30 = min(30, len(bd))
        vw30 = float(np.sum(tu[:k30] * typ[:k30]) / np.sum(tu[:k30])) if np.sum(tu[:k30]) > 0 else float(np.mean(typ[:k30]))
        lr = np.r_[np.nan, np.diff(np.log(np.where(c > 0, c, np.nan)))]
        fdays, fsum = fund[s]
        ok_, ov = oi[s]
        L, cens, fb = lst[s]
        pk = perp.get(s, np.array([], np.int64))
        sk = spot.get(s, np.array([], np.int64))
        xk = xd.get(s, np.array([], np.int64))
        last_day = int(bd[-1])
        # matched stop: the perp stopped >= 30 d before the end and a qualifying notice lies within 90 d before its last bar
        stopped = last_day < end_day - 30
        matched = bool(np.any((pk <= (last_day + 7) * C.DAY) & (pk >= (last_day - 90) * C.DAY)))
        for t in origins:
            td = t // C.DAY
            j = int(np.searchsorted(bd, td - 1, side="right")) - 1
            if j < 0 or bd[j] < td - 3 or j + 1 < 30 or bd[0] * C.DAY > t - 30 * C.DAY:
                continue
            if np.any((pk > t - 120 * C.DAY) & (pk <= t)):
                continue
            assert (bd[j] + 1) * C.DAY <= t
            n_assert += 1
            y = int(np.any((pk > t) & (pk <= t + C.H56)))
            w = slice(j - 29, j + 1)
            m30 = _med(tu[w])
            lt30 = float(np.log(max(m30, 1.0)))
            sel = (bd >= td - 120) & (bd < td - 90)
            dlt90 = float(lt30 - np.log(max(_med(tu[sel]), 1.0))) if sel.sum() >= 10 else float("nan")
            sel90 = bd >= td - 90
            sel90[j + 1:] = False
            dd90 = float(np.log(c[j] / np.nanmax(h[sel90]))) if sel90.any() else float("nan")
            ddv = float(np.log(c[j] / vw30)) if vw30 > 0 else float("nan")
            r30 = lr[w]
            r30 = r30[np.isfinite(r30)]
            lrv = float(np.log(max(np.std(r30, ddof=1) * np.sqrt(365), 1e-6))) if len(r30) >= 10 else float("nan")
            fsel = (fdays >= bd[j - 29]) & (fdays <= bd[j])
            nf = int(fsel.sum())
            fmean = float(np.mean(fsum[fsel])) if nf >= 10 else float("nan")
            fext = float(np.mean(np.abs(fsum[fsel]) >= 0.003)) if nf >= 10 else float("nan")
            q = int(np.searchsorted(ok_, t, side="right")) - 1
            if q >= 0 and ok_[q] >= t - 7 * C.DAY and ov[q] > 0 and m30 > 0:
                loi = float(np.log(ov[q] * c[j] / m30))
                oim = 0
            else:
                loi, oim = float("nan"), 1
            age = (t - L) / C.DAY
            rows.append((s, int(t), y, lt30, dlt90, loi, oim, float(np.log(max(age, 1.0))), int(cens), dd90, ddv,
                         float(np.log(c[j])), lrv, fmean, fext, int(nf < 10),
                         int(np.any((sk > t - 90 * C.DAY) & (sk <= t))), int(np.any((xk > t - 90 * C.DAY) & (xk <= t))),
                         meta[s]["src"], int(stopped and not matched), last_day,
                         int(np.any((mig.get(s, np.array([], np.int64)) > t) & (mig.get(s, np.array([], np.int64)) <= t + C.H56))),
                         int(np.any((mig.get(s, np.array([], np.int64)) > t - 120 * C.DAY) & (mig.get(s, np.array([], np.int64)) <= t + C.H56)))))
    cols = ["sym", "t", "y", "lt30", "dlt90", "loi", "oi_miss", "lage", "age_cens", "dd90", "ddv", "lpx", "lrv", "fmean", "fext",
            "fund_miss", "spot90", "x90", "src", "unmatched_stop", "last_day", "y_mig", "mig_any"]
    D = pd.DataFrame(rows, columns=cols)
    D["rk"] = D.groupby("t")["lt30"].rank(pct=True)
    D.to_parquet(C.out(out_name), index=False)
    if out_name != "panel.parquet":            # H-LIFE-1L rebuild: do not overwrite the registered study's files
        return {"rows": len(D), "origins": int(D["t"].nunique()) if len(D) else 0, "max_bybit_notice_kt": int(N["kt"].max()),
                "end_day": end_day, "panel": D}
    N.to_parquet(C.out("notices.parquet"), index=False)
    S = pd.DataFrame([{"sym": s, "src": meta[s]["src"], "in_by": bool(meta[s].get("in_by", False)), "first_day": int(bars[s]["bday"][0]),
                       "last_day": int(bars[s]["bday"][-1]), "n_bars": len(bars[s]["bday"]), "L": lst[s][0], "cens": lst[s][1]} for s in syms])
    S.to_parquet(C.out("symbols.parquet"), index=False)
    pq = N[N["kind"] == "perp"]
    info = {
        "n_syms": len(syms), "by_src": S["src"].value_counts().to_dict(), "rows": len(D), "origins": int(D["t"].nunique()),
        "assertions_passed": n_assert, "end_day": end_day,
        "notices_qualifying": int(len(pq)), "notices_qualifying_in_universe": int(pq["sym"].isin(syms).sum()),
        "events_by_year": D.groupby(pd.to_datetime(D["t"], unit="ms").dt.year)["y"].sum().to_dict(),
        "max_notice_kt": int(N["kt"].max()), "wmn_built_ms": WMN_BUILT, "wmn_built_ge_max_kt": bool(WMN_BUILT >= int(N["kt"].max())),
        "unmatched_stoppers": int(S.merge(D.groupby("sym")["unmatched_stop"].max().reset_index(), on="sym")["unmatched_stop"].sum()),
    }
    C.save("data_meta.json", info)
    return info


def build_listings() -> dict:
    """H-LIFE-8 table: one row per true listing (L >= 2021-01-01, not left-censored), day-30 features and the 182-day target."""
    N = pd.read_parquet(C.out("notices.parquet"))
    S = pd.read_parquet(C.out("symbols.parquet"))
    bars, meta = load_bars()
    fund = load_funding(sorted(bars))
    perp = {s: np.sort(g["kt"].to_numpy()) for s, g in N[N["kind"] == "perp"].groupby("sym")}
    lspot = N[N["kind"] == "lspot"].groupby("sym")["kt"].min().to_dict()
    rows = []
    for _, r in S.iterrows():
        s = r["sym"]
        if r["cens"] or r["L"] < C.ms(2021, 1, 1):
            continue
        b = bars[s]
        bd = b["bday"]
        d0 = int(bd[0])                      # listing day (day 0)
        t30 = (d0 + 31) * C.DAY              # end of day 30 (bars of days 0..30 closed)
        k = (bd >= d0 + 1) & (bd <= d0 + 30)
        if k.sum() < 20:
            continue
        tu = np.where(np.isfinite(b["turnover"]), b["turnover"], 0.0).astype(float)
        lev = (bd >= d0 + 24) & (bd <= d0 + 30)
        level = float(np.log(max(_med(tu[lev]), 1.0))) if lev.any() else float("nan")
        x = (bd[k] - d0).astype(float)
        yv = np.log(np.maximum(tu[k], 1.0))
        traj = float(np.polyfit(x, yv, 1)[0]) if len(x) >= 10 else float("nan")
        i1 = np.where(bd == d0 + 1)[0]
        j30 = np.where(bd <= d0 + 30)[0][-1]
        typ1 = float((b["h"][i1[0]] + b["l"][i1[0]] + b["c"][i1[0]]) / 3) if len(i1) else float("nan")
        ddv1 = float(np.log(b["c"][j30] / typ1)) if len(i1) and typ1 > 0 else float("nan")
        fdays, fsum = fund[s]
        fs = (fdays >= d0 + 1) & (fdays <= d0 + 30)
        fund30 = float(np.mean(fsum[fs])) if fs.sum() >= 10 else float("nan")
        sp = lspot.get(s)
        spotf = int(sp is not None and sp <= t30)
        pk = perp.get(s, np.array([], np.int64))
        prior_notice = bool(np.any(pk <= t30))
        y = int(np.any((pk > t30) & (pk <= t30 + 182 * C.DAY)))
        rows.append((s, d0, t30, y, level, traj, ddv1, fund30, int(fs.sum() < 10), spotf, r["src"], prior_notice))
    Lt = pd.DataFrame(rows, columns=["sym", "d0", "t30", "y", "level", "traj", "ddv1", "fund30", "fund_miss", "spot", "src", "prior_notice"])
    Lt.to_parquet(C.out("listings.parquet"), index=False)
    return {"listings": len(Lt), "events": int(Lt["y"].sum())}


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "panel"
    r = build_panel() if what == "panel" else build_listings()
    print(json.dumps(C.jsonable(r), indent=1, default=str))
