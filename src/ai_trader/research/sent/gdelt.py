"""Read-only GDELT readers for the STOCK SCANNER lake and the SENT daily features (registered in research/hypotheses.yaml,
block SENT; definitions there are authoritative).

Rules (the user's separate project):
  * read parquet files only, with these readers (pyarrow, one month at a time, column projection + row filters);
  * never import its code, run its processes, read its config / secrets, or write anything under its folder.
Outputs go to data/research/sent/ in this repo.

Point in time
-------------
A GDELT day d (DATEADDED / GKG UTC date) is usable from d+1 00:00 UTC. Every feature row is keyed by `date` = d and
carries `known_ts` = d+1 00:00 UTC; consumers must join on known_ts <= decision time. Missing source days are NaN.
Baselines are trailing windows [d-90, d-1] (min 30 non-missing observations), so a value at d never uses d itself.

Event-level consistency
-----------------------
gdelt_event_labels keeps full detail for the last ~180 days and compacts older months to salient rows. Only rows with
salience >= SALIENCE_MIN are used: that level is kept on both sides of the compaction boundary (audit 2026-12-08).
"""

from __future__ import annotations

import glob
import json
import os
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SCANNER = Path(os.environ.get("STOCK_SCANNER_DATA", str(Path.home() / "Documents" / "STOCK SCANNER" / "data")))
ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "sent"
SALIENCE_MIN = 1000
BASE_WIN, BASE_MIN = 90, 30
START = date(2024, 9, 16)  # first complete GDELT day in the source (2024-09 has 15 days)

TICKERS = ["TSLA", "NVDA", "MSTR", "COIN", "CRWV", "MU", "SNDK", "GOOGL", "AAPL", "INTC", "IREN", "CORZ", "HOOD", "MARA",
           "CRCL", "AMD", "AVGO", "META", "MSFT", "ORCL"]
# TSM (registered in the universe of 21) is excluded: the source's issuer dictionary has no US listing of TSMC (only
# 2330.TW, a Taipei listing whose session closes at 05:30 UTC, so the stock-day PIT window would differ). Disclosed in
# the diary before any statistic.
MARKET = "QQQ"  # market proxy for abnormal returns (SPY is never used)
EU27 = ["AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR", "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL",
        "PL", "PT", "RO", "SK", "SI", "ES", "SE"]
THEME_GEO = [9, 24, 25, 26]  # sanctions, armed conflict, terrorism, geopolitical tension
THEME_CRYPTO = 37
THEME_REG = 14


def _files(table: str) -> list[str]:
    return sorted(glob.glob(os.path.join(SCANNER, table, "**", "*.parquet"), recursive=True))


def _assert_read_only(path: Path) -> None:
    if str(path.resolve()).lower().startswith(str(SCANNER.parent.resolve()).lower()):
        raise PermissionError("SENT never writes into the STOCK SCANNER folder")


# ====================================================================== dictionaries

def dictionary(kind: str) -> pd.DataFrame:
    f = sorted(glob.glob(os.path.join(SCANNER, "reference", "event_labels", f"dict_type={kind}", "*.parquet")))
    return pq.read_table(f[0]).to_pandas()


def issuer_map() -> pd.DataFrame:
    """ticker -> issuer id (event_labels) and security_id (prices_daily), US primary listings."""
    d = dictionary("issuer")
    ex = d["extra"].map(lambda s: json.loads(s) if isinstance(s, str) else {})
    d = d.assign(ticker=ex.map(lambda e: e.get("ticker")), region=ex.map(lambda e: e.get("region")), security_id=ex.map(lambda e: e.get("security_id")))
    m = d[d["ticker"].isin([*TICKERS, MARKET]) & (d["region"] == "US")]
    return m[["id", "ticker", "security_id", "name"]].rename(columns={"id": "issuer_id"}).reset_index(drop=True)


def country_ids() -> dict[str, int]:
    d = dictionary("country")
    return dict(zip(d["code"], d["id"].astype(int), strict=True))


# ====================================================================== raw daily reads

def read_event_daily_agg(issuer_ids: list[int], themes: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(issuer x day rows for theme -1, country x theme x day rows for `themes`), month by month."""
    cols = ["date", "label_type", "label_id", "theme", "ev_n", "ev_mentions", "ev_articles", "ev_conflict_n", "ev_goldstein",
            "ev_tone", "art_n", "art_tone", "art_neg_share"]
    iss, cty = [], []
    for f in _files("features/event_daily_agg"):
        t = pq.read_table(f, columns=cols, filters=[("label_type", "=", "issuer"), ("theme", "=", -1), ("label_id", "in", issuer_ids)])
        iss.append(t.to_pandas())
        t = pq.read_table(f, columns=cols, filters=[("label_type", "=", "country"), ("theme", "in", themes)])
        cty.append(t.to_pandas())
    a, b = pd.concat(iss, ignore_index=True), pd.concat(cty, ignore_index=True)
    # day files and compacted months may overlap: keep one row per primary key
    key = ["date", "label_type", "label_id", "theme"]
    return a.drop_duplicates(subset=key, keep="last"), b.drop_duplicates(subset=key, keep="last")


def read_salient_events(issuer_ids: list[int]) -> pd.DataFrame:
    """Issuer-linked event rows with salience >= SALIENCE_MIN (exploded to one row per linked issuer of interest)."""
    cols = ["date", "event_id", "quad", "goldstein_x10", "tone_x100", "n_articles", "issuer_ids", "issuer_conf", "salience", "theme_mask"]
    out = []
    ids = set(issuer_ids)
    for f in _files("normalized/gdelt_event_labels"):
        t = pq.read_table(f, columns=cols, filters=[("salience", ">=", SALIENCE_MIN)]).to_pandas()
        t = t[t["issuer_ids"].map(lambda v: v is not None and len(v) > 0 and bool(ids.intersection(v)))]
        if t.empty:
            continue
        t = t.explode(["issuer_ids", "issuer_conf"])
        t = t[t["issuer_ids"].isin(ids)]
        out.append(t)
    e = pd.concat(out, ignore_index=True).rename(columns={"issuer_ids": "issuer_id", "issuer_conf": "conf"})
    e = e.drop_duplicates(subset=["event_id", "issuer_id"])
    e["issuer_id"] = e["issuer_id"].astype(int)
    return e


def read_crypto_reg_events() -> pd.DataFrame:
    """Daily count of salience >= SALIENCE_MIN events whose theme mask has both crypto and regulation (descriptive)."""
    out = []
    bit_c, bit_r = np.int64(1) << THEME_CRYPTO, np.int64(1) << THEME_REG
    for f in _files("normalized/gdelt_event_labels"):
        t = pq.read_table(f, columns=["date", "event_id", "theme_mask"], filters=[("salience", ">=", SALIENCE_MIN)]).to_pandas()
        m = t["theme_mask"].to_numpy()
        t = t[((m & bit_c) != 0)]
        t = t.assign(reg=((t["theme_mask"].to_numpy() & bit_r) != 0)).drop_duplicates("event_id")
        out.append(t.groupby("date").agg(crypto_hs_n=("event_id", "size"), crypto_reg_hs_n=("reg", "sum")).reset_index())
    return pd.concat(out).groupby("date").sum().reset_index()


def read_prices(security_ids: list[str], years: tuple[int, ...] = (2023, 2024, 2025, 2026)) -> pd.DataFrame:
    cols = ["security_id", "date", "open", "high", "low", "close", "adj_factor", "dq_flags"]
    out = []
    for f in _files("normalized/prices_daily"):
        if "region=US" not in f and "region=ETF" not in f:
            continue
        yr = int(f.split("year=")[1][:4])
        if yr not in years:
            continue
        out.append(pq.read_table(f, columns=cols, filters=[("security_id", "in", security_ids)]).to_pandas())
    p = pd.concat(out, ignore_index=True).drop_duplicates(["security_id", "date"], keep="last")
    return p.sort_values(["security_id", "date"]).reset_index(drop=True)


# ====================================================================== features

def _grid(last: date) -> pd.DatetimeIndex:
    return pd.date_range(START, last, freq="D")


def trailing_z(s: pd.Series) -> pd.Series:
    """(x_d - mean[d-90, d-1]) / sd[d-90, d-1], min 30 non-missing; NaN-aware (missing days skipped)."""
    prev = s.shift(1)
    m = prev.rolling(BASE_WIN, min_periods=BASE_MIN).mean()
    sd = prev.rolling(BASE_WIN, min_periods=BASE_MIN).std()
    return (s - m) / sd.where(sd > 0)


def trailing_q(s: pd.Series, q: float) -> pd.Series:
    return s.shift(1).rolling(BASE_WIN, min_periods=BASE_MIN).quantile(q)


def build(last: date | None = None, write: bool = True) -> dict[str, pd.DataFrame]:
    """Daily issuer and market feature panels keyed by GDELT day d (usable from d+1 00:00 UTC)."""
    im = issuer_map()
    stocks = im[im["ticker"].isin(TICKERS)]
    ids = stocks["issuer_id"].astype(int).tolist()
    cid = country_ids()
    themes = [-1, *THEME_GEO, THEME_CRYPTO]
    iss, cty = read_event_daily_agg(ids, themes)
    iss["date"], cty["date"] = pd.to_datetime(iss["date"]), pd.to_datetime(cty["date"])
    have_days = set(cty.loc[cty["theme"] == -1, "date"].dt.date)
    last = last or max(have_days)
    grid = _grid(last)
    missing = grid[~grid.to_series().dt.date.isin(have_days).to_numpy()]

    # ---- global totals and regional / thematic sums over country rows
    def csum(mask: pd.Series, theme: int) -> pd.DataFrame:
        x = cty[mask & (cty["theme"] == theme)].copy()
        x["gold_sum"] = x["ev_goldstein"].astype(float) * x["ev_n"]
        x["tone_w"] = x["art_tone"].astype(float).fillna(0) * x["art_n"]
        g = x.groupby("date").agg(ev_n=("ev_n", "sum"), art_n=("art_n", "sum"), conf_n=("ev_conflict_n", "sum"),
                                  gold_sum=("gold_sum", "sum"), tone_w=("tone_w", "sum"))
        return g.reindex(grid)

    allc = pd.Series(True, index=cty.index)
    tot = csum(allc, -1)
    tot.loc[missing] = np.nan
    log_tot = np.log1p(tot["ev_n"] + tot["art_n"])
    mk = pd.DataFrame(index=grid)
    regions = {"GLOBAL": allc, "US": cty["label_id"] == cid["US"], "CN": cty["label_id"] == cid["CN"],
               "EU": cty["label_id"].isin([cid[c] for c in EU27 if c in cid])}
    for r, msk in regions.items():
        a = csum(msk, -1)
        geo = sum(csum(msk, th)["ev_n"].fillna(0) for th in THEME_GEO)
        a.loc[missing] = np.nan
        cs = a["conf_n"] / a["ev_n"]
        gs = geo.where(a["ev_n"].notna()) / a["ev_n"]
        gm = -(a["gold_sum"] / a["ev_n"])
        zc, zg, zm = trailing_z(cs), trailing_z(gs), trailing_z(gm)
        mk[f"gri_{r}"] = pd.concat([zc, zg, zm], axis=1).mean(axis=1, skipna=False)
        mk[f"conf_share_{r}"], mk[f"geo_share_{r}"], mk[f"neg_gold_{r}"] = cs, gs, gm
    cr = csum(allc, THEME_CRYPTO)
    cr.loc[missing] = np.nan
    mk["att_crypto"] = trailing_z(np.log1p(cr["ev_n"] + cr["art_n"]) - log_tot)
    tone_c = cr["tone_w"] / cr["art_n"].where(cr["art_n"] > 0)
    mk["tone_crypto"] = tone_c
    mk["tone_crypto_surp"] = trailing_z(tone_c)
    creg = read_crypto_reg_events()
    creg["date"] = pd.to_datetime(creg["date"])
    mk = mk.join(creg.set_index("date").reindex(grid).fillna(0))
    mk.loc[missing, ["crypto_hs_n", "crypto_reg_hs_n"]] = np.nan
    mk["total_log_n"] = log_tot
    mk.index.name = "date"

    # ---- issuers
    ev = read_salient_events(ids)
    ev["date"] = pd.to_datetime(ev["date"])
    G = ev["goldstein_x10"].astype(float) / 10.0
    w = np.log1p(ev["n_articles"].astype(float))
    q = ev["quad"].astype(int)
    ev = ev.assign(conf=(q.isin([3, 4]) * G.abs() * w), matconf=((q == 4) * G.abs() * w), coop=(q.isin([1, 2]) * G.clip(lower=0) * w),
                   net=G * w, neg=((G < 0) * G.abs() * w), negn=(G < 0).astype(int), tone=ev["tone_x100"].astype(float) / 100)
    ed = ev.groupby(["issuer_id", "date"]).agg(conf_int=("conf", "sum"), matconf_int=("matconf", "sum"), coop_int=("coop", "sum"),
                                               net_dir=("net", "sum"), neg_dir=("neg", "sum"), neg_n=("negn", "sum"),
                                               hs_n=("event_id", "size"), tone_disp=("tone", lambda s: s.std() if len(s) >= 3 else np.nan))
    rows = []
    for _, r in stocks.iterrows():
        i = int(r["issuer_id"])
        a = iss[iss["label_id"] == i].set_index("date").reindex(grid)
        has = a["ev_n"].notna() | a["art_n"].notna()
        ev_n, art_n = a["ev_n"].fillna(0).where(~grid.isin(missing)), a["art_n"].fillna(0).where(~grid.isin(missing))
        f = pd.DataFrame(index=grid)
        f["n"] = ev_n + art_n
        f["att_z"] = trailing_z(np.log1p(f["n"]) - log_tot)
        tone = a["art_tone"].astype(float).where(has & (a["art_n"].fillna(0) > 0))
        f["tone"] = tone
        f["tone_surp"] = trailing_z(tone)
        f["gold_sum"] = (a["ev_goldstein"].astype(float) * a["ev_n"]).fillna(0).where(~grid.isin(missing))
        f["conf_share"] = (a["ev_conflict_n"] / a["ev_n"]).where(a["ev_n"] > 0)
        e = ed.loc[i].reindex(grid) if i in ed.index.get_level_values(0) else pd.DataFrame(index=grid, columns=ed.columns, dtype=float)
        for c in ["conf_int", "matconf_int", "coop_int", "net_dir", "neg_dir", "neg_n", "hs_n"]:
            f[c] = e[c].astype(float).fillna(0).where(~grid.isin(missing))
        f["tone_disp"] = e["tone_disp"].astype(float)
        f["neg_dir_q95"] = trailing_q(f["neg_dir"], 0.95)
        f["ticker"], f["issuer_id"] = r["ticker"], i
        f.index.name = "date"
        rows.append(f.reset_index())
    fi = pd.concat(rows, ignore_index=True)
    mk = mk.reset_index()
    fi["known_ts"] = (fi["date"] + pd.Timedelta(days=1)).dt.tz_localize("UTC")
    mk["known_ts"] = (mk["date"] + pd.Timedelta(days=1)).dt.tz_localize("UTC")
    meta = {"start": str(START), "last": str(last), "missing_days": [str(d.date()) for d in missing], "salience_min": SALIENCE_MIN,
            "issuers": stocks[["ticker", "issuer_id"]].to_dict("records"), "n_salient_issuer_events": int(len(ev))}
    if write:
        _assert_read_only(OUT)
        OUT.mkdir(parents=True, exist_ok=True)
        fi.to_parquet(OUT / "features_issuer.parquet", index=False)
        mk.to_parquet(OUT / "features_market.parquet", index=False)
        (OUT / "features_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return {"issuer": fi, "market": mk, "meta": meta}


def stock_targets(write: bool = True) -> pd.DataFrame:
    """Per security and trading date: log return (split/dividend adjusted), RV = overnight gap^2 + Garman-Klass."""
    im = issuer_map()
    p = read_prices(im["security_id"].tolist())
    p = p.merge(im[["security_id", "ticker"]], on="security_id")
    bad = p["dq_flags"].map(lambda v: v is not None and len(v) > 0 and "ohlc_inconsistent" in list(v))
    for c in ["open", "high", "low", "close"]:
        p[c] = p[c].where((p[c] > 0) & ~bad)
    lo, lh, ll, lc = (np.log(p[c] * p["adj_factor"]) for c in ["open", "high", "low", "close"])
    p["lc"] = lc
    p["lo"] = lo
    p = p.sort_values(["ticker", "date"])
    prev_c = p.groupby("ticker")["lc"].shift(1)
    gap2 = (lo - prev_c) ** 2
    gk = 0.5 * (lh - ll) ** 2 - (2 * np.log(2) - 1) * (lc - lo) ** 2
    p["rv"] = np.maximum(gap2 + gk, 1e-8)
    p["ret"] = lc - prev_c
    p["log_rv"] = np.log(p["rv"])
    out = p[["ticker", "date", "ret", "rv", "log_rv"]].copy()
    out["date"] = pd.to_datetime(out["date"])
    if write:
        _assert_read_only(OUT)
        OUT.mkdir(parents=True, exist_ok=True)
        out.to_parquet(OUT / "stock_targets.parquet", index=False)
    return out


if __name__ == "__main__":
    import sys

    b = build()
    print("issuer rows", len(b["issuer"]), "market rows", len(b["market"]), "missing", len(b["meta"]["missing_days"]))
    t = stock_targets()
    print("stock target rows", len(t), t.groupby("ticker")["date"].agg(["min", "max", "count"]).to_string())
    sys.exit(0)
