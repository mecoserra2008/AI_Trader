"""EQ: build the stage-1 tables from what the pull scripts left on disk (no network).

    .venv/Scripts/python.exe scripts/eq_tables.py

Inputs (data/research/eq/): instruments_info.csv, book_samples/*.parquet (REST sampler), archive_book/<day>/*.parquet
(quote-saver minute grid), big360_map.csv + big360/raw/*.json (BiG360 GETs).
Outputs (data/research/eq/):
    liquidity.csv   one row per perp: weekday 24h turnover, OI, funding, leverage, tick, min notional, US-hours and
                    off-hours medians of the touch spread and of the worst-side $1k / $5k / $20k slippage, premium
                    mid vs index by session, and the bucket (tradeable / marginal / not_tradeable, rules below)
    big360.csv      one row per perp that BiG360 covers: composite, factor scores, ML rank, valuation, trend, vol, earnings
    universe.csv    liquidity x big360

Bucket rules (stage 1, fixed before the shortlist and before H-EQ-1..3 are run):
    tradeable      US-hours median touch spread <= 5 bp AND US-hours median worst-side $5k slippage <= 10 bp
                   AND weekday 24h turnover >= $2M AND off-hours median touch spread <= 15 bp
    marginal       not tradeable, but US-hours spread <= 15 bp AND $5k slippage <= 25 bp AND turnover >= $0.5M
    not_tradeable  the rest
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EQ = ROOT / "data" / "research" / "eq"
NY = ZoneInfo("America/New_York")
SEOUL, HK, SH = ZoneInfo("Asia/Seoul"), ZoneInfo("Asia/Hong_Kong"), ZoneInfo("Asia/Shanghai")
HALF_DAYS = {"2026-11-27", "2026-07-03", "2026-12-24"}
HOLIDAYS = {"2026-11-26", "2026-12-25", "2026-09-07", "2026-07-03"}


def us_session(ts_ms: pd.Series) -> pd.Series:
    """regular / extended (pre 04:00-09:30, post 16:00-20:00 ET) / overnight (20:00-04:00 ET weeknights) / closed."""
    t = pd.to_datetime(ts_ms, unit="ms", utc=True).dt.tz_convert(NY)
    mins = (t.dt.hour * 60 + t.dt.minute).to_numpy()
    dow = t.dt.day_of_week.to_numpy()
    day = t.dt.strftime("%Y-%m-%d")
    close = np.where(day.isin(HALF_DAYS).to_numpy(), 13 * 60, 16 * 60)
    wk = (dow < 5) & ~day.isin(HOLIDAYS).to_numpy()
    reg = wk & (mins >= 570) & (mins < close)
    ext = wk & (((mins >= 240) & (mins < 570)) | ((mins >= close) & (mins < 1200)))
    # US overnight venues: Sunday 20:00 ET -> Friday 04:00 ET, outside the extended / regular windows
    on = (((dow <= 3) | (dow == 6)) & (mins >= 1200)) | ((dow <= 4) & (mins < 240))
    out = np.full(len(t), "closed", dtype=object)
    out[on] = "overnight"
    out[ext] = "extended"
    out[reg] = "regular"
    return pd.Series(out, index=ts_ms.index)


def asia_regular(ts_ms: pd.Series, region: str) -> pd.Series:
    t = pd.to_datetime(ts_ms, unit="ms", utc=True)
    if region == "KR":
        lt = t.dt.tz_convert(SEOUL)
        m = lt.dt.hour * 60 + lt.dt.minute
        return (lt.dt.day_of_week < 5) & (m >= 540) & (m < 930)
    lt = t.dt.tz_convert(HK if region == "HK" else SH)
    m = lt.dt.hour * 60 + lt.dt.minute
    if region == "HK":
        return (lt.dt.day_of_week < 5) & (((m >= 570) & (m < 720)) | ((m >= 780) & (m < 960)))
    return (lt.dt.day_of_week < 5) & (((m >= 570) & (m < 690)) | ((m >= 780) & (m < 900)))


def liquidity() -> pd.DataFrame:
    info = pd.read_csv(EQ / "instruments_info.csv")
    files = sorted((EQ / "book_samples").glob("*.parquet"))
    bs = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    bs = bs.merge(info[["symbol", "region"]], on="symbol")
    bs["slip1k"] = bs[["slip_buy_1k_bp", "slip_sell_1k_bp"]].max(axis=1)
    bs["slip5k"] = bs[["slip_buy_5k_bp", "slip_sell_5k_bp"]].max(axis=1)
    bs["slip20k"] = bs[["slip_buy_20k_bp", "slip_sell_20k_bp"]].max(axis=1)
    bs["prem_bp"] = 1e4 * np.log(bs["mid"] / bs["index"])
    bs["mark_prem_bp"] = 1e4 * np.log(bs["mark"] / bs["index"])
    bs["sess"] = us_session(bs["ts"])  # the desk's trading window is US hours for every perp, Asia underlyings included
    # weekday turnover: the latest sample taken on a weekday after the US close (24h window inside the week)
    wd = bs[pd.to_datetime(bs["ts"], unit="ms", utc=True).dt.day_of_week.isin([1, 2, 3, 4])]
    last = (wd if len(wd) else bs).sort_values("ts").groupby("symbol").tail(1).set_index("symbol")
    out = info.set_index("symbol")[["symbolType", "region", "underlying", "launch_ms", "tick", "qty_step", "min_qty",
                                    "min_notional", "max_lev", "funding_min", "upper_funding", "lower_funding"]].copy()
    out["turnover24h_usd"] = last["turnover24h"]
    out["oi_usd"] = last["oi_value"]
    out["funding_rate_last"] = last["funding_rate"]
    out["last_price"] = last["last"]
    out["tick_bp"] = 1e4 * out["tick"] / out["last_price"]
    out["min_order_usd"] = np.maximum(out["min_notional"], out["min_qty"] * out["last_price"])
    reg = bs[bs["sess"] == "regular"]
    off = bs[bs["sess"] != "regular"]
    for name, df in (("rest_us", reg), ("rest_off", off)):
        g = df.groupby("symbol")
        out[f"{name}_n"] = g.size()
        for c in ("spread_bp", "slip1k", "slip5k", "slip20k", "prem_bp", "mark_prem_bp"):
            out[f"{name}_{c}"] = g[c].median()
        out[f"{name}_depth25_usd"] = g[["depth_bid_25bp_usd", "depth_ask_25bp_usd"]].median().min(axis=1)
    # archive minute grids, US regular hours of each archive day
    arch = []
    for f in sorted((EQ / "archive_book").glob("*/*.parquet")):
        a = pd.read_parquet(f)
        if not len(a):
            continue
        a["symbol"], a["day"] = f.stem, f.parent.name
        arch.append(a)
    if arch:
        A = pd.concat(arch, ignore_index=True)
        A["sess"] = us_session(A["t"])
        A["slip1k"] = A[["sa1k", "sb1k"]].max(axis=1)
        A["slip5k"] = A[["sa5k", "sb5k"]].max(axis=1)
        A["slip20k"] = A[["sa20k", "sb20k"]].max(axis=1)
        A["depth25"] = A[["db25", "da25"]].min(axis=1)
        for sess, tag in (("regular", "arch_us"), ("overnight", "arch_night"), ("closed", "arch_closed"), ("extended", "arch_ext")):
            g = A[A["sess"] == sess].groupby("symbol")
            out[f"{tag}_min"] = g.size()
            for c in ("spread_bp", "slip1k", "slip5k", "slip20k"):
                out[f"{tag}_{c}"] = g[c].median()
            out[f"{tag}_spread_p90"] = g["spread_bp"].quantile(0.9)
            out[f"{tag}_depth25_usd"] = g["depth25"].median()
        out["arch_days"] = A.groupby("symbol")["day"].nunique()
        # Asia underlyings: the book in their home regular session (KRX / HKEX / SSE hours), from the archive grid
        A = A.merge(info[["symbol", "region"]], on="symbol")
        home = np.zeros(len(A), dtype=bool)
        for reg in ("KR", "HK", "CN"):
            m = (A["region"] == reg).to_numpy()
            if m.any():
                home[m] = asia_regular(A.loc[m, "t"], reg).to_numpy()
        g = A[home].groupby("symbol")
        out["arch_home_min"] = g.size()
        out["arch_home_spread_bp"] = g["spread_bp"].median()
        out["arch_home_slip5k"] = g["slip5k"].median()
    # combined US-hours estimate: archive minutes when present, else the REST samples
    def pick(a: str, r: str) -> pd.Series:
        return out[a].where(out.get(a).notna(), out[r]) if a in out else out[r]

    out["us_spread_bp"] = pick("arch_us_spread_bp", "rest_us_spread_bp")
    out["us_slip5k_bp"] = pick("arch_us_slip5k", "rest_us_slip5k")
    out["us_slip1k_bp"] = pick("arch_us_slip1k", "rest_us_slip1k")
    out["us_slip20k_bp"] = pick("arch_us_slip20k", "rest_us_slip20k")
    off_sp = out["rest_off_spread_bp"]
    if "arch_night_spread_bp" in out:
        off_sp = pd.concat([out["rest_off_spread_bp"], out["arch_night_spread_bp"], out["arch_closed_spread_bp"]], axis=1).max(axis=1)
    out["off_spread_bp"] = off_sp
    asia = out["region"].isin(["KR", "HK", "CN"])
    tr = ((out["us_spread_bp"] <= 5) & (out["us_slip5k_bp"] <= 10) & (out["turnover24h_usd"] >= 2e6) & (out["off_spread_bp"] <= 15))
    mg = ((out["us_spread_bp"] <= 15) & (out["us_slip5k_bp"] <= 25) & (out["turnover24h_usd"] >= 5e5))
    out["bucket"] = np.where(tr, "tradeable", np.where(mg, "marginal", "not_tradeable"))
    out["bucket_note"] = np.where(asia, "Asia underlying: 'us_*' columns are the US-hours book, not the home session", "")
    return out.reset_index()


def _f(x, *ks):
    for k in ks:
        if not isinstance(x, dict):
            return None
        x = x.get(k)
    return x


def detail(raw: Path, sym: str) -> dict:
    """Fields from the per-name detail GETs (earnings, sentiment, technicals, 1M model), when pulled."""
    out: dict = {}
    p = raw / f"{sym}__model.json"
    if p.exists():
        m = json.loads(p.read_text(encoding="utf-8"))
        out.update(ml1m_rank_pct=m.get("rank_pct"), ml1m_decile=m.get("decile"), ml1m_exp_excess=m.get("expected_excess_return"),
                   ml1m_model=m.get("model_type"), ml1m_rank_ic=_f(m, "model_metrics", "rank_ic_mean"))
    p = raw / f"{sym}__technicals.json"
    if p.exists():
        t = json.loads(p.read_text(encoding="utf-8"))
        s = t.get("setup") or {}
        out.update(setup_bias=s.get("bias"), tech_score=s.get("technical_score"), structure=s.get("structure_state"),
                   setup_note=s.get("note"), rsi14=_f(t, "indicators", "rsi14"), sma50=_f(t, "indicators", "sma50"),
                   sma200=_f(t, "indicators", "sma200"), last_close_tech=t.get("last_close"))
    p = raw / f"{sym}__sentiment.json"
    if p.exists():
        s = json.loads(p.read_text(encoding="utf-8"))
        daily = [d for d in (s.get("daily") or []) if d.get("news_count")]
        last = daily[-1] if daily else {}
        items = sorted(s.get("items") or [], key=lambda x: x.get("published_at") or "", reverse=True)
        out.update(sent_score=s.get("sentiment_score"), sent_ewm7=last.get("sentiment_ewm_7d"), sent_ewm30=last.get("sentiment_ewm_30d"),
                   attention_z=last.get("attention_z"), news_last_day=last.get("date"), news_count_last=last.get("news_count"),
                   headlines=" || ".join(f"{(i.get('published_at') or '')[:10]} [{i.get('sentiment_label')}] {i.get('title')}"
                                         for i in items if (i.get("relevance") or 0) >= 0.5)[:900])
    p = raw / f"{sym}__earnings.json"
    if p.exists():
        e = json.loads(p.read_text(encoding="utf-8"))
        nxt = (e.get("next") or [{}])[0]
        ev = [c for c in (e.get("corporate_events") or []) if c.get("upcoming")]
        out.update(earn_next_e=nxt.get("date"), earn_next_session=nxt.get("session"), earn_next_src=nxt.get("date_source"),
                   earn_window=f"{nxt.get('window_lo')}..{nxt.get('window_hi')}" if nxt.get("window_lo") else "",
                   corp_upcoming=" | ".join(f"{c.get('date')} {c.get('event_type')} {c.get('title')}" for c in ev[:4]),
                   pead_decile=_f(e, "pead", "decile"), react_mean_abs=_f(e, "reaction_stats", "mean_abs_car_m1_p1"))
    return out


def big360() -> pd.DataFrame:
    m = pd.read_csv(EQ / "big360_map.csv", dtype=str)
    raw = EQ / "big360" / "raw"
    rows = []
    for r in m.itertuples():
        row = {"symbol": r.symbol, "security_id": r.security_id, "big_ticker": r.big_ticker, "big_name": r.big_name,
               "sector": r.sector, "subsector": r.subsector}
        p = raw / f"{r.symbol}__overview.json"
        if p.exists():
            ov = json.loads(p.read_text(encoding="utf-8"))
            row.update(as_of=ov.get("as_of"), data_status=ov.get("data_status"), mcap_usd=_f(ov, "quote", "market_cap_usd"),
                       close=_f(ov, "quote", "close"), fx_to_usd=ov.get("fx_to_usd") or 1.0,
                       close_usd=(_f(ov, "quote", "close") or float("nan")) * (ov.get("fx_to_usd") or 1.0),
                       chg_1m=_f(ov, "quote", "chg_1m"), chg_ytd=_f(ov, "quote", "chg_ytd"),
                       high_52w=_f(ov, "quote", "high_52w"), low_52w=_f(ov, "quote", "low_52w"),
                       adv20_usd=_f(ov, "quote", "avg_dollar_volume_20d_usd"),
                       pe_ntm=_f(ov, "valuation", "pe_ntm"), ev_ebitda=_f(ov, "valuation", "ev_ebitda"),
                       fcf_yield=_f(ov, "valuation", "fcf_yield"),
                       composite=_f(ov, "composite", "score"), grade=_f(ov, "composite", "grade"),
                       comp_rank_full=_f(ov, "composite", "rank_global_full"), comp_n_full=_f(ov, "composite", "n_global_full"),
                       comp_validated=_f(ov, "composite", "validated"),
                       ml_rank_pct=_f(ov, "ml", "rank_pct"), ml_decile=_f(ov, "ml", "decile"), ml_scope=_f(ov, "ml", "scope"),
                       fv_upside=_f(ov, "fair_value", "upside_pct"), fv_conf=_f(ov, "fair_value", "valuation_confidence"),
                       moat=_f(ov, "moat", "moat_class"), beta_1y=ov.get("beta_1y"),
                       badges=",".join(ov.get("badges") or []))
            for f in ov.get("factors") or []:
                row[f"f_{f['factor_id']}"] = f.get("score")
                row[f"d1m_{f['factor_id']}"] = f.get("delta_1m")
            tz = ov.get("top_zone") or {}
            row.update(zone_side=tz.get("side"), zone_entry=tz.get("entry"), zone_inval=tz.get("invalidation"), zone_target=tz.get("target"))
        p = raw / f"{r.symbol}__context.json"
        if p.exists():
            cx = json.loads(p.read_text(encoding="utf-8"))
            row.update(trend_daily=_f(cx, "trend", "daily"), trend_weekly=_f(cx, "trend", "weekly"), trend_align=_f(cx, "trend", "alignment"),
                       close_vs_sma50=_f(cx, "trend", "daily_close_vs_sma50"), adx=_f(cx, "adx", "adx"), adx_dir=_f(cx, "adx", "direction"),
                       rvol20=_f(cx, "realised_vol", "vol"), rvol_pct=_f(cx, "realised_vol", "percentile"), atr_pct=_f(cx, "atr", "atr_pct"),
                       earn_next=_f(cx, "earnings", "next_date"), earn_session=_f(cx, "earnings", "session"),
                       earn_src=_f(cx, "earnings", "date_source"), earn_sessions_ahead=_f(cx, "earnings", "sessions_ahead"),
                       earn_typ_move=_f(cx, "earnings", "typical_abs_move"), earn_last=_f(cx, "earnings", "last_release"))
        row.update(detail(raw, r.symbol))
        p = raw / f"{r.symbol}__instrument.json"
        if p.exists():
            ins = json.loads(p.read_text(encoding="utf-8"))
            row.update(as_of=ins.get("last_date"), close=ins.get("last"), close_usd=ins.get("last"), chg_1m=ins.get("chg_1m"), chg_ytd=ins.get("chg_ytd"),
                       etf_group=ins.get("group"), etf_vol_1y=ins.get("vol_1y"))
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    liq = liquidity()
    liq.to_csv(EQ / "liquidity.csv", index=False, lineterminator="\n")
    print(liq["bucket"].value_counts().to_string())
    if (EQ / "big360_map.csv").exists():
        b = big360()
        b.to_csv(EQ / "big360.csv", index=False, lineterminator="\n")
        u = liq.merge(b, on="symbol", how="left")
        u["move_since_big360_pct"] = 100 * (u["last_price"] / u["close_usd"] - 1)
        u.to_csv(EQ / "universe.csv", index=False, lineterminator="\n")
        print(f"big360 rows {len(b)}, covered {b['security_id'].notna().sum()}")
    print(f"built {datetime.now(UTC):%Y-%m-%d %H:%M} UTC")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
