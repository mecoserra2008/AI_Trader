"""FUNDX monthly panel: universe, PIT characteristics / signals and forward (abnormal) returns.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_panel build

Definitions are the registered ones (research/hypotheses_pending/FUNDX.yaml):
* month-end D = last US trading day of the month; period m = close(first trading day after D_m) -> close(first trading
  day after D_m+1) (one-day skip); h5 = close(D+1) -> close(D+6); h63 = three consecutive periods.
* every characteristic uses rows with knowledge_date <= D - 2 calendar days (LAG_DAYS); scanner scores use as_of <= D.
* eligibility at D: alive (traded within the last 5 sessions), close >= 5, >= 250 sessions of history, median 21-day
  dollar volume >= 1 M USD, PIT market cap >= 300 M USD (shares from the latest filing x split ratio x close).
Outputs: data/research/fundx/panel.parquet (one row per security x D), mats.npz (daily wide matrices), events_*.parquet.
"""

from __future__ import annotations

import gc
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from ai_trader.research.fundx_data import OUT, RAW

LAG_DAYS = 2
D0 = date(2010, 12, 31)
MIN_HIST, MIN_PX, MIN_DV, MIN_MCAP = 250, 5.0, 1e6, 3e8
BAD_JUMP = np.log(3.0)     # |daily log return| above this with a reversal the next day = bad print (masked)
TAX = 0.21


# ------------------------------------------------------------------ daily wide matrices


def build_mats() -> dict:
    secs = pl.read_parquet(RAW / "secs.parquet")
    ids = secs["security_id"].to_list()
    col = {s: i for i, s in enumerate(ids)}
    t = pq.read_table(RAW / "daily.parquet", columns=["date"])
    dates_all = t.column("date").to_numpy()
    del t
    ud, counts = np.unique(dates_all, return_counts=True)
    days = ud[counts >= 300]                                   # trading calendar (>= 300 US names printed)
    row = {d: i for i, d in enumerate(days)}
    del dates_all
    nd, ns = len(days), len(ids)
    out = {k: np.full((nd, ns), np.nan, dtype=np.float32) for k in ("close", "ladj", "sf", "dv")}
    pf = pq.ParquetFile(RAW / "daily.parquet")
    dmap = pl.DataFrame({"date": days, "r": np.arange(nd, dtype=np.int32)})
    smap = pl.DataFrame({"security_id": ids, "c": np.arange(ns, dtype=np.int32)})
    for b in range(pf.num_row_groups):
        df = pl.from_arrow(pf.read_row_group(b)).join(dmap, on="date").join(smap, on="security_id")
        r, c = df["r"].to_numpy(), df["c"].to_numpy()
        out["close"][r, c] = df["close"].to_numpy()
        out["ladj"][r, c] = np.log(df["adj_close"].to_numpy())
        out["sf"][r, c] = df["sf"].to_numpy()
        out["dv"][r, c] = (df["close"] * df["volume"]).to_numpy()
    # bad prints: a jump > log 3 that reverses the next day -> mask that day
    la = out["ladj"]
    r1 = np.diff(la, axis=0)
    bad = (np.abs(r1[:-1]) > BAD_JUMP) & (np.abs(r1[1:]) > BAD_JUMP) & (np.sign(r1[:-1]) != np.sign(r1[1:]))
    bi, bj = np.nonzero(bad)
    la[bi + 1, bj] = np.nan
    out["close"][bi + 1, bj] = np.nan
    print(f"mats: {nd} days x {ns} securities; masked {len(bi)} bad prints", flush=True)
    np.savez(OUT / "mats.npz", days=days.astype("datetime64[D]"), ids=np.array(ids), **out)
    return {"days": days.astype("datetime64[D]"), "ids": np.array(ids), **out}


def load_mats() -> dict:
    z = np.load(OUT / "mats.npz", allow_pickle=False)
    return {k: z[k] for k in z.files}


def ffill(a: np.ndarray) -> np.ndarray:
    """Forward fill along axis 0 (NaN before the first observation stays NaN)."""
    idx = np.where(~np.isnan(a), np.arange(a.shape[0], dtype=np.int32)[:, None], np.int32(0))
    np.maximum.accumulate(idx, axis=0, out=idx)
    f = a[idx, np.arange(a.shape[1])]
    first = np.argmax(~np.isnan(a), axis=0)
    never = np.isnan(a).all(axis=0)
    mask = np.arange(a.shape[0])[:, None] < first[None, :]
    f[mask] = np.nan
    f[:, never] = np.nan
    return f


# ------------------------------------------------------------------ PIT snapshots


def asof_latest(df: pl.DataFrame, d: date, keys: list[str], period_col: str = "period_end", kd: str = "knowledge_date") -> pl.DataFrame:
    """Rows known at d - LAG: latest version per (keys, period), then the latest period per keys."""
    cut = d - timedelta(days=LAG_DAYS)
    s = df.filter(pl.col(kd) <= cut).sort(kd).unique(keys + [period_col], keep="last")
    return s.sort(period_col).unique(keys, keep="last")


def asof_versions(df: pl.DataFrame, d: date, keys: list[str], period_col: str = "period_end") -> pl.DataFrame:
    """All periods known at d - LAG, latest version of each."""
    cut = d - timedelta(days=LAG_DAYS)
    return df.filter(pl.col("knowledge_date") <= cut).sort("knowledge_date").unique(keys + [period_col], keep="last")


def month_ends(days: np.ndarray) -> list[int]:
    """Row index of the last trading day of each calendar month (the last month only if complete)."""
    m = days.astype("datetime64[M]")
    idx = np.nonzero(m[1:] != m[:-1])[0]
    return [int(i) for i in idx]


def sue_events(fund: pl.DataFrame) -> pl.DataFrame:
    """Seasonal random-walk EPS surprise per quarter, first-reported values, dated at the first filing."""
    q = (fund.filter((pl.col("period_kind") == "Q") & pl.col("eps_diluted").is_not_null())
         .sort("knowledge_date").unique(["issuer_id", "period_end"], keep="first")
         .select("issuer_id", "period_end", "knowledge_date", "eps_diluted").sort("issuer_id", "period_end"))
    lag = q.select(pl.col("issuer_id"), (pl.col("period_end") + pl.duration(days=365)).alias("pe_target"),
                   pl.col("eps_diluted").alias("eps_ly"), pl.col("period_end").alias("pe_ly"))
    j = q.sort("period_end").join_asof(lag.sort("pe_target"), left_on="period_end", right_on="pe_target", by="issuer_id",
                                       strategy="nearest", tolerance=timedelta(days=25))
    j = j.with_columns((pl.col("eps_diluted") - pl.col("eps_ly")).alias("ue")).filter(pl.col("ue").is_not_null()).sort("issuer_id", "period_end")
    j = j.with_columns(pl.col("ue").shift(1).rolling_std(8, min_samples=6).over("issuer_id").alias("ue_sd"))
    j = j.with_columns((pl.col("ue") / pl.col("ue_sd")).clip(-10, 10).alias("sue")).filter(pl.col("sue").is_finite())
    return j.select("issuer_id", "period_end", "knowledge_date", "sue")


def build_panel(only: list[date] | None = None, open_end: date | None = None) -> None:
    """Build the monthly panel. Defaults reproduce the registered run. FUNDX-FEED forward use (fundx_feed.cross_section):
    `only` restricts the written month-ends; `open_end` = a month-end D that is the LAST day of the price data (snapshot
    taken on D + 1): D is then treated as a month-end and its cross-section written with empty forward returns."""
    try:
        M = load_mats()
    except FileNotFoundError:
        M = build_mats()
    days, ids = M["days"], M["ids"]
    nd, ns = M["ladj"].shape
    secs = pl.read_parquet(RAW / "secs.parquet")
    assert secs["security_id"].to_list() == ids.tolist()
    traded = ~np.isnan(M["ladj"])
    la = ffill(M.pop("ladj"))
    cl = ffill(M.pop("close"))
    sf = ffill(M.pop("sf"))
    # alive: traded within the last 5 sessions; history: sessions since first print
    last_tr = np.where(traded, np.arange(nd, dtype=np.int32)[:, None], np.int32(-10**6))
    np.maximum.accumulate(last_tr, axis=0, out=last_tr)
    alive = (np.arange(nd, dtype=np.int32)[:, None] - last_tr) <= 5
    del last_tr
    nhist = np.cumsum(traded, axis=0, dtype=np.int16)
    dv = M.pop("dv")
    del M
    # sector daily EW log returns (alive common stocks, close >= 5) for event abnormal returns
    sec_of = secs["sector_id"].fill_null("_none").to_numpy()
    is_common = (secs["security_type"] != "etf").to_numpy()
    r1 = np.vstack([np.full((1, ns), np.nan, np.float32), np.diff(la, axis=0)])
    r1[~traded] = np.nan
    sectors = sorted(set(sec_of[is_common]))
    sec_ret = np.zeros((nd, len(sectors)), np.float32)
    okpx = cl >= MIN_PX
    for k, s in enumerate(sectors):
        m = (sec_of == s) & is_common
        x = np.where(okpx[:, m] & traded[:, m], r1[:, m], np.nan)
        with np.errstate(all="ignore"):
            sec_ret[:, k] = np.nan_to_num(np.nanmean(x, axis=1))
    sec_idx = np.array([sectors.index(s) if s in sectors else -1 for s in sec_of])
    sec_cum = np.vstack([np.zeros((1, len(sectors)), np.float64), np.cumsum(sec_ret[1:], axis=0, dtype=np.float64)])
    np.save(OUT / "sector_cum.npy", sec_cum)
    pl.DataFrame({"sector": sectors}).write_parquet(OUT / "sectors.parquet")
    me = month_ends(days)
    if open_end is not None and days[-1] == np.datetime64(open_end, "D") and (not me or me[-1] != nd - 1):
        me.append(nd - 1)
    me = [i for i in me if days[i] >= np.datetime64(D0)]
    # month-end slices of the daily-derived state, then free the big daily matrices
    alive_me = alive[me]
    nhist_me = nhist[me]
    dvm_me = np.empty((len(me), ns), np.float32)
    vol_me = np.empty((len(me), ns), np.float32)
    with np.errstate(all="ignore"):
        for j, d_i in enumerate(me):
            dvm_me[j] = np.nanmedian(dv[max(0, d_i - 20):d_i + 1], axis=0)
            vol_me[j] = np.nanstd(r1[max(0, d_i - 125):d_i + 1], axis=0) * np.sqrt(252)
    del alive, nhist, dv, r1, okpx, traded, sec_ret
    gc.collect()
    # ------------------------------------------------------------------ inputs
    fund = pl.read_parquet(RAW / "fund.parquet", columns=["issuer_id", "period_kind", "period_end", "knowledge_date", "currency", "net_income",
                           "net_income_common", "fcf", "cfo", "gross_profit", "revenue", "ebit", "ebitda", "total_assets", "total_equity_parent",
                           "total_equity", "invested_capital", "net_debt", "shares_outstanding", "eps_diluted"]).with_columns(pl.col("period_end").cast(pl.Date), pl.col("knowledge_date").cast(pl.Date))
    usd_iss = set(fund.filter(pl.col("currency") == "USD")["issuer_id"].unique().to_list())
    fund = fund.filter(pl.col("issuer_id").is_in(usd_iss))
    ttm = fund.filter(pl.col("period_kind") == "TTM")
    qtr = fund.filter(pl.col("period_kind") == "Q")
    shr = fund.filter(pl.col("shares_outstanding").is_not_null() & (pl.col("shares_outstanding") > 0)).select(
        "issuer_id", "period_end", "knowledge_date", "shares_outstanding")
    debt = pl.read_parquet(RAW / "debt.parquet").filter(pl.col("refi_share_24m").is_not_null())
    sue = sue_events(fund)
    del fund
    si = pl.read_parquet(RAW / "short_interest.parquet").filter(pl.col("short_interest_shares").is_not_null())
    ftd = pl.read_parquet(RAW / "ftd.parquet", columns=["security_id", "settlement_date", "knowledge_date", "quantity_fails"])
    ins = pl.read_parquet(RAW / "insider.parquet")
    moat = pl.read_parquet(RAW / "moat.parquet")
    sent = pl.read_parquet(RAW / "sentiment.parquet").filter(pl.col("sentiment_z").is_not_null())
    conf = pl.read_parquet(RAW / "conformal.parquet").filter(pl.col("breakaway_member").is_not_null())
    act = pl.read_parquet(RAW / "activist.parquet")
    earn = pl.read_parquet(RAW / "earnings.parquet").filter(pl.col("reaction_date").is_not_null())
    dcf = pl.read_parquet(RAW / "dcf.parquet").filter(pl.col("scenario") == "base")

    sid_of_iss = secs.filter(pl.col("security_type") != "etf").select("security_id", "issuer_id")
    col_of = {s: i for i, s in enumerate(ids)}
    day_idx = {np.datetime64(d, "D"): i for i, d in enumerate(days)}

    # earnings reaction (EAR): sector-adjusted [-1, +1] around the reaction day; usable after day +1
    ev = earn.select("security_id", "reaction_date").unique()
    ev_rows = []
    for s, rd in ev.iter_rows():
        c = col_of.get(s)
        i = day_idx.get(np.datetime64(rd, "D"))
        if c is None or i is None or i < 2 or i + 64 >= nd or sec_idx[c] < 0:
            if c is not None and i is not None and i >= 2 and i + 1 < nd and sec_idx[c] >= 0:
                k = sec_idx[c]
                ear = (la[i + 1, c] - la[i - 2, c]) - (sec_cum[i + 1, k] - sec_cum[i - 2, k])
                ev_rows.append((s, rd, i, float(ear), np.nan, np.nan))
            continue
        k = sec_idx[c]
        ear = (la[i + 1, c] - la[i - 2, c]) - (sec_cum[i + 1, k] - sec_cum[i - 2, k])
        car21 = (la[i + 21, c] - la[i + 1, c]) - (sec_cum[i + 21, k] - sec_cum[i + 1, k])
        car63 = (la[i + 63, c] - la[i + 1, c]) - (sec_cum[i + 63, k] - sec_cum[i + 1, k])
        ev_rows.append((s, rd, i, float(ear), float(car21), float(car63)))
    evdf = pl.DataFrame(ev_rows, schema=["security_id", "reaction_date", "i_react", "ear", "car_2_21", "car_2_63"], orient="row")
    evdf.write_parquet(OUT / "events_earnings.parquet")
    # activist 13D event study: CAR(0, +1) from close(day -1) and drift (+2, +63)
    act_rows = []
    for s, fd in act.select("security_id", "filed_date").unique().iter_rows():
        c = col_of.get(s)
        if c is None or sec_idx[c] < 0:
            continue
        ii = np.searchsorted(days, np.datetime64(fd, "D"))
        if ii < 1 or ii + 1 >= nd:
            continue
        k = sec_idx[c]
        car01 = (la[ii + 1, c] - la[ii - 1, c]) - (sec_cum[ii + 1, k] - sec_cum[ii - 1, k])
        dr = ((la[ii + 63, c] - la[ii + 1, c]) - (sec_cum[ii + 63, k] - sec_cum[ii + 1, k])) if ii + 63 < nd else np.nan
        act_rows.append((s, fd, int(ii), float(car01), float(dr), float(cl[ii - 1, c]) if not np.isnan(cl[ii - 1, c]) else np.nan))
    pl.DataFrame(act_rows, schema=["security_id", "filed_date", "i_file", "car_0_1", "car_2_63", "px_before"], orient="row").write_parquet(OUT / "events_activist.parquet")

    parts = OUT / "panel_parts"
    if parts.exists():
        for f_old in parts.glob("*.parquet"):
            f_old.unlink()
    for mi, d_i in enumerate(me):
        D = days[d_i].astype(object)
        k0 = d_i + 1                                        # first trading day after D (return start)
        k1 = me[mi + 1] + 1 if mi + 1 < len(me) and me[mi + 1] + 1 < nd else None
        k3 = me[mi + 3] + 1 if mi + 3 < len(me) and me[mi + 3] + 1 < nd else None
        if only is not None and D not in only:
            continue
        if k0 >= nd and not (open_end is not None and D == open_end):
            break
        elig = (alive_me[mi] & (cl[d_i] >= MIN_PX) & (nhist_me[mi] >= MIN_HIST) & is_common)
        dvm = dvm_me[mi]
        elig &= dvm >= MIN_DV
        cols = np.nonzero(elig)[0]
        if len(cols) == 0:
            continue
        base = pl.DataFrame({"security_id": ids[cols], "c": cols.astype(np.int32)})
        base = base.join(sid_of_iss, on="security_id", how="left")
        # PIT shares (latest filing with a share count) -> market cap with split ratio sf(D) / sf(period_end)
        sh = asof_latest(shr.filter(pl.col("period_end").is_between(D - timedelta(days=550), D)), D, ["issuer_id"])
        base = base.join(sh.select("issuer_id", pl.col("period_end").alias("sh_pe"), "shares_outstanding"), on="issuer_id", how="left")
        pe_idx = np.searchsorted(days, base["sh_pe"].fill_null(date(1900, 1, 1)).to_numpy().astype("datetime64[D]"), side="right") - 1
        pe_idx = np.clip(pe_idx, 0, nd - 1)
        cc = base["c"].to_numpy()
        ratio = sf[d_i, cc] / sf[pe_idx, cc]
        mcap = base["shares_outstanding"].to_numpy() * ratio * cl[d_i, cc]
        base = base.with_columns(pl.Series("mcap", mcap), pl.Series("close", cl[d_i, cc]), pl.Series("dv21", dvm[cc]))
        base = base.filter(pl.col("mcap").is_finite() & (pl.col("mcap") >= MIN_MCAP))
        if base.height < 50:
            continue
        cc = base["c"].to_numpy()
        # returns
        def fwd(a: int | None, b: int | None) -> np.ndarray:
            if a is None or b is None or b >= nd:
                return np.full(len(cc), np.nan)
            return (la[b, cc] - la[a, cc]).astype(np.float64)
        r21 = fwd(k0, k1)
        r63 = fwd(k0, k3)
        r5 = fwd(k0, k0 + 5 if k0 + 5 < nd else None)
        mom = (la[d_i - 21, cc] - la[max(d_i - 252, 0), cc]) if d_i >= 252 else np.full(len(cc), np.nan)
        rev = la[d_i, cc] - la[d_i - 21, cc]
        vol = vol_me[mi, cc]
        base = base.with_columns(pl.Series("r5", r5), pl.Series("r21", r21), pl.Series("r63", r63),
                                 pl.Series("mom", mom), pl.Series("rev1m", rev), pl.Series("vol6m", vol))
        # fundamentals
        t = asof_latest(ttm.filter(pl.col("period_end").is_between(D - timedelta(days=270), D)), D, ["issuer_id"])
        qv = asof_versions(qtr.filter(pl.col("period_end").is_between(D - timedelta(days=4 * 365), D)), D, ["issuer_id"])
        q_now = qv.sort("period_end").unique(["issuer_id"], keep="last").select("issuer_id", pl.col("period_end").alias("q_pe"), pl.col("total_assets").alias("ta_now"))
        q_ly = (qv.join(q_now, on="issuer_id").filter((pl.col("period_end") <= pl.col("q_pe") - pl.duration(days=330)) & (pl.col("period_end") >= pl.col("q_pe") - pl.duration(days=400)))
                .sort("period_end").unique(["issuer_id"], keep="last").select("issuer_id", pl.col("total_assets").alias("ta_ly")))
        gm = (qv.filter((pl.col("revenue") > 0) & pl.col("gross_profit").is_not_null()).sort("period_end")
              .group_by("issuer_id").agg((pl.col("gross_profit") / pl.col("revenue")).tail(12).alias("g"))
              .with_columns(pl.col("g").list.len().alias("n_g"), pl.col("g").list.std().alias("gm_sd")).filter(pl.col("n_g") >= 8)
              .select("issuer_id", "gm_sd"))
        f = (t.select("issuer_id", pl.col("period_end").alias("ttm_pe"), pl.coalesce("net_income_common", "net_income").alias("ni"), "fcf", "cfo",
                      "gross_profit", "revenue", "ebit", "ebitda", "total_assets", pl.coalesce("total_equity_parent", "total_equity").alias("be"),
                      "invested_capital", "net_debt")
             .join(q_now, on="issuer_id", how="left").join(q_ly, on="issuer_id", how="left").join(gm, on="issuer_id", how="left"))
        base = base.join(f, on="issuer_id", how="left")
        db = asof_latest(debt.filter(pl.col("period_end").is_between(D - timedelta(days=550), D)), D, ["issuer_id"]).select("issuer_id", "refi_share_24m")
        base = base.join(db, on="issuer_id", how="left")
        su = sue.filter((pl.col("knowledge_date") <= D - timedelta(days=LAG_DAYS)) & (pl.col("knowledge_date") > D - timedelta(days=126)))
        su = su.sort("knowledge_date").unique(["issuer_id"], keep="last").select("issuer_id", "sue")
        base = base.join(su, on="issuer_id", how="left")
        # EAR: latest reaction with day +1 <= D within 63 sessions
        e = evdf.filter((pl.col("i_react") + 1 <= d_i) & (pl.col("i_react") >= d_i - 63)).sort("i_react").unique(["security_id"], keep="last").select("security_id", "ear")
        base = base.join(e, on="security_id", how="left")
        # insider (scanner as_of <= D; Form-4 filing-dated net open-market buys over 90 days; no activity -> 0)
        ii = ins.filter(pl.col("as_of_date") <= D)
        if ii.height and (D - ii["as_of_date"].max()).days <= 45:
            last = ii["as_of_date"].max()
            ii = ii.filter(pl.col("as_of_date") == last).select("security_id", "net_buy_value_usd_90d")
            base = base.join(ii, on="security_id", how="left").with_columns(pl.col("net_buy_value_usd_90d").fill_null(0.0))
        else:
            base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("net_buy_value_usd_90d"))
        # short interest and FTD (publication-dated)
        s_ = si.filter(pl.col("knowledge_date") <= D - timedelta(days=LAG_DAYS))
        if s_.height:
            s_ = s_.sort("settlement_date").unique(["security_id"], keep="last").filter(pl.col("settlement_date") >= D - timedelta(days=45))
            base = base.join(s_.select("security_id", "short_interest_shares", "days_to_cover"), on="security_id", how="left")
        else:
            base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("short_interest_shares"), pl.lit(None, dtype=pl.Float64).alias("days_to_cover"))
        f_ = ftd.filter(pl.col("knowledge_date") <= D - timedelta(days=LAG_DAYS))
        if f_.height:
            kd = f_["knowledge_date"].max()
            f_ = f_.filter(pl.col("settlement_date") > kd - timedelta(days=35)).group_by("security_id").agg(pl.col("quantity_fails").mean().alias("ftd_mean"))
            base = base.join(f_, on="security_id", how="left").with_columns(pl.col("ftd_mean").fill_null(0.0))
            if (D - kd).days > 45:
                base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("ftd_mean"))
        else:
            base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("ftd_mean"))
        a_ = act.filter((pl.col("filed_date") <= D) & (pl.col("filed_date") > D - timedelta(days=30))).select("security_id").unique().with_columns(pl.lit(1.0).alias("act13d"))
        base = base.join(a_, on="security_id", how="left")
        if D >= date(2022, 1, 31):
            base = base.with_columns(pl.col("act13d").fill_null(0.0))
        mo = moat.filter(pl.col("as_of_date") <= D)
        if mo.height:
            mo = mo.filter(pl.col("as_of_date") == mo["as_of_date"].max()).select("issuer_id", "moat_score")
            base = base.join(mo, on="issuer_id", how="left")
        else:
            base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("moat_score"))
        se = sent.filter((pl.col("date") <= D - timedelta(days=1)) & (pl.col("date") >= D - timedelta(days=6)))
        se = se.sort("date").unique(["security_id"], keep="last").select("security_id", "sentiment_z", "news_count_z")
        base = base.join(se, on="security_id", how="left")
        co = conf.filter(pl.col("as_of_date") <= D)
        if co.height:
            co = co.filter(pl.col("as_of_date") == co["as_of_date"].max())
            co = co.filter(pl.col("as_of_date") >= D - timedelta(days=10)).group_by("breakaway_member").agg(pl.col("breakaway_z").max()).rename({"breakaway_member": "security_id"})
            base = base.join(co, on="security_id", how="left")
        else:
            base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("breakaway_z"))
        dc = dcf.filter(pl.col("as_of_date") <= D)
        if dc.height:
            dc = dc.filter(pl.col("as_of_date") == dc["as_of_date"].max()).filter(pl.col("as_of_date") >= D - timedelta(days=21))
            base = base.join(dc.select("security_id", pl.col("upside_pct").alias("dcf_upside")).unique("security_id"), on="security_id", how="left")
        else:
            base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("dcf_upside"))
        base = base.with_columns(pl.lit(D).alias("D"), pl.lit(mi).alias("m"), pl.lit(d_i).alias("d_i"))
        parts.mkdir(parents=True, exist_ok=True)
        base.write_parquet(parts / f"m{mi:04d}.parquet")
        del base
        gc.collect()
        if mi % 24 == 0:
            print(f"  {D}: eligible written", flush=True)
    del la, cl, sf, ttm, qtr, shr, ftd, sent, ins
    gc.collect()
    panel = pl.concat([pl.read_parquet(f) for f in sorted(parts.glob("*.parquet"))], how="diagonal_relaxed")
    panel = panel.join(secs.select("security_id", "ticker", "sector_id", "subsector_id"), on="security_id", how="left")
    # signals (registered definitions; high = predicted higher abnormal return)
    avg_ta = (pl.col("total_assets") + pl.coalesce("ta_ly", "total_assets")) / 2
    panel = panel.with_columns(
        (pl.col("be") / pl.col("mcap")).alias("S1_bm"),
        (pl.col("ni") / pl.col("mcap")).alias("S2_ey"),
        (pl.col("fcf") / pl.col("mcap")).alias("S3_fcfy"),
        (pl.col("gross_profit") / pl.col("total_assets")).alias("S4_gpa"),
        pl.when(pl.col("invested_capital") > 0).then(pl.col("ebit") * (1 - TAX) / pl.col("invested_capital")).alias("S5_roic"),
        (-pl.col("gm_sd")).alias("S6_gmstab"),
        (-(pl.col("ni") - pl.col("cfo")) / avg_ta).alias("S7_acc"),
        pl.when(pl.col("ta_ly") > 0).then(-(pl.col("ta_now") / pl.col("ta_ly") - 1)).alias("S8_ag"),
        (-pl.col("refi_share_24m")).alias("S9_refi"),
        pl.col("moat_score").alias("S10_moat"),
        pl.col("dcf_upside").alias("S11_dcf"),
        pl.col("ear").alias("S12_ear"),
        pl.col("sue").alias("S13_sue"),
        (pl.col("net_buy_value_usd_90d") / pl.col("mcap") * 1e4).alias("S14_ins"),
        (-(pl.col("short_interest_shares") / (pl.col("mcap") / pl.col("close")))).alias("S15_si"),
        (-(pl.col("ftd_mean") / (pl.col("mcap") / pl.col("close")))).alias("S16_ftd"),
        pl.col("act13d").alias("S17_act"),
        pl.col("sentiment_z").alias("S18_sent"),
        (-pl.col("breakaway_z")).alias("S19_conf"),
        pl.col("mcap").log().alias("lnmcap"),
    )
    # abnormal returns vs sector EW (within the eligible cross-section of the same D)
    for h in ("r5", "r21", "r63"):
        panel = panel.with_columns((pl.col(h) - pl.col(h).mean().over("D", "sector_id")).alias(f"ar_{h}"))
    panel.write_parquet(OUT / "panel.parquet")
    print(f"panel: {panel.height} rows, {panel['D'].n_unique()} month-ends, {panel['security_id'].n_unique()} securities", flush=True)


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["build"]
    if a[0] == "mats":
        build_mats()
    elif a[0] == "build":
        build_panel()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
