"""FUNDX data layer: read-only extraction from the user's STOCK SCANNER (BiG360) parquet lake.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_data extract     # scanner -> data/research/fundx/raw
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_data french      # Ken French factors (public)
    ... fundx_data extract --out DIR / macro --out DIR    # write the same tables into DIR instead of raw/ (FUNDX-FEED)
    ... fundx_data snapshot --month-end D                 # month-end snapshot (ai_trader.research.fundx_feed)

Registered in research/hypotheses_pending/FUNDX.yaml before any return was computed. The scanner folder is never
written: every read goes through DuckDB `read_parquet` on its files (no serving DuckDB, no API, no .env); outputs land in
data/research/fundx/ (git-ignored). Point-in-time keys kept for every table (knowledge_date = SEC filed date for
filings / fundamentals, FINRA / SEC publication for short interest / FTD, as_of for scanner scores, release
knowledge_date for macro vintages).
Every table is written atomically (unique temp file in the target directory, row-count read-back, os.replace), so a
reader never sees a partial parquet (FUNDX-FEED, 2026-12-27).
"""

from __future__ import annotations

import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import duckdb
import polars as pl

from ai_trader.core.atomic import _tmp_for

SCANNER = Path(os.environ.get("STOCK_SCANNER_DATA", str(Path.home() / "Documents" / "STOCK SCANNER" / "data")))
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "research" / "fundx"
RAW = OUT / "raw"
START = "2009-01-01"
US_MICS = ("XNYS", "XNAS", "XASE", "ARCX", "BATS")
FUND_COLS = ["net_income", "net_income_common", "fcf", "cfo", "gross_profit", "revenue", "ebit", "ebitda", "total_assets",
             "total_equity_parent", "total_equity", "invested_capital", "net_debt", "total_debt", "shares_outstanding",
             "eps_diluted", "income_tax", "pretax_income"]
FRENCH = {"ff5": "F-F_Research_Data_5_Factors_2x3_CSV", "mom": "F-F_Momentum_Factor_CSV", "ind12": "12_Industry_Portfolios_CSV"}


def _assert_out(path: Path) -> None:
    if str(path.resolve()).lower().startswith(str(SCANNER.parent.resolve()).lower()):
        raise PermissionError("FUNDX never writes into the STOCK SCANNER folder")


def src(table: str) -> str:
    p = (SCANNER / table).as_posix()
    return f"read_parquet('{p}/**/*.parquet', hive_partitioning=true, union_by_name=true)"


def con(mem: str = "1000MB") -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    tmp = OUT / "duck_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    c.execute(f"SET memory_limit='{mem}'; SET threads=2; SET temp_directory='{tmp.as_posix()}'; SET preserve_insertion_order=false;")
    return c


def copy(c: duckdb.DuckDBPyConnection, sql: str, name: str, out_dir: Path | None = None) -> int:
    """COPY the query to <out_dir>/<name>.parquet atomically (temp file in the same directory, read back, os.replace)."""
    out_dir = Path(out_dir) if out_dir is not None else RAW
    out = out_dir / f"{name}.parquet"
    _assert_out(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_for(out)
    try:
        c.execute(f"COPY ({sql}) TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
        n = c.execute(f"SELECT count(*) FROM read_parquet('{tmp.as_posix()}')").fetchone()[0]
        os.replace(tmp, out)
    finally:
        if tmp.exists():
            tmp.unlink()
    print(f"{name}: {n} rows", flush=True)
    return n


def extract(out_dir: Path | None = None) -> dict[str, int]:
    """Scanner -> out_dir (default raw/). Returns {table: rows}."""
    out_dir = Path(out_dir) if out_dir is not None else RAW
    _assert_out(out_dir)
    rows: dict[str, int] = {}

    def copy(c_, sql, name):                                  # local wrapper: same call sites as before, writes to out_dir
        rows[name] = _copy(c_, sql, name, out_dir)
        return rows[name]
    c = con()
    mics = ",".join(f"'{m}'" for m in US_MICS)
    # securities: US primary listings, common + ETF (ETFs only for the portfolio block), incl. inactive (delisted)
    copy(c, f"""
        SELECT s.security_id, s.issuer_id, s.security_type, s.display_ticker AS ticker, l.local_symbol, s.name,
               l.mic, s.is_active, s.last_trade_date, s.delisting_reason, i.sector_id, i.subsector_id, i.sic_code,
               i.reporting_currency, i.cik
        FROM {src('reference/securities_master')} s
        JOIN {src('reference/listings')} l ON l.listing_id = s.primary_listing_id
        LEFT JOIN {src('reference/issuers')} i ON i.issuer_id = s.issuer_id
        WHERE l.exchange_country = 'US' AND l.mic IN ({mics}) AND s.security_type IN ('common', 'etf', 'adr')
        QUALIFY row_number() OVER (PARTITION BY s.security_id ORDER BY i.updated_at DESC NULLS LAST) = 1
    """, "secs")
    secs = f"read_parquet('{(out_dir / 'secs.parquet').as_posix()}')"
    copy(c, f"""
        SELECT p.security_id, p.date, CAST(p.close AS DOUBLE) AS close, CAST(p.close AS DOUBLE) * p.adj_factor AS adj_close,
               p.split_factor AS sf, p.volume
        FROM {src('normalized/prices_daily/region=US')} p
        WHERE p.date >= DATE '{START}' AND p.security_id IN (SELECT security_id FROM {secs}) AND p.close > 0
    """, "daily")
    issuers = f"(SELECT DISTINCT issuer_id FROM {secs} WHERE security_type <> 'etf')"
    cols = ", ".join(FUND_COLS)
    copy(c, f"""
        SELECT issuer_id, period_kind, fiscal_year, fiscal_period, period_end, knowledge_date, knowledge_date_estimated,
               currency, {cols}
        FROM {src('features/fundamentals_wide/currency_basis=LOCAL')}
        WHERE period_kind IN ('Q', 'TTM', 'FY') AND issuer_id IN {issuers} AND period_end >= DATE '2005-01-01'
          AND period_end < DATE '2100-01-01'
    """, "fund")
    copy(c, f"""
        SELECT issuer_id, period_end, period_kind, knowledge_date, knowledge_date_estimated, total_debt, refi_share_24m,
               net_debt_to_ebitda, interest_coverage, mat_source
        FROM {src('features/company_debt')} WHERE issuer_id IN {issuers} AND period_end >= DATE '2005-01-01'
    """, "debt")
    copy(c, f"""
        SELECT issuer_id, security_id, period_end, release_date, release_ts, session, reaction_date, date_source,
               knowledge_date
        FROM {src('features/earnings_events')} WHERE security_id IN (SELECT security_id FROM {secs})
          AND reaction_date >= DATE '{START}'
    """, "earnings")
    copy(c, f"""
        SELECT security_id, settlement_date, knowledge_date, short_interest_shares, avg_daily_volume, days_to_cover
        FROM {src('normalized/short_interest')} WHERE security_id IN (SELECT security_id FROM {secs})
    """, "short_interest")
    copy(c, f"""
        SELECT security_id, settlement_date, knowledge_date, quantity_fails, price
        FROM {src('normalized/fails_to_deliver')} WHERE security_id IN (SELECT security_id FROM {secs})
    """, "ftd")
    copy(c, f"""
        SELECT filing_id, form_type, is_amendment, filed_date, knowledge_date, issuer_id, security_id, filer_name
        FROM {src('normalized/activist_filings')}
        WHERE form_type IN ('SC 13D', 'SCHEDULE 13D') AND NOT coalesce(is_amendment, false) AND security_id IS NOT NULL
    """, "activist")
    copy(c, f"""
        SELECT as_of_date, security_id, issuer_id, net_buy_mcap_bps_90d, net_buy_value_usd_90d, n_buyers_90d,
               cluster_buy, opportunistic_buy_value_usd_90d, opportunistic_sell_value_usd_90d
        FROM {src('scores/insider_signals')} WHERE security_id IN (SELECT security_id FROM {secs})
    """, "insider")
    copy(c, f"""
        SELECT as_of_date, issuer_id, moat_class, moat_score, confidence, computed_at
        FROM {src('scores/moat')} WHERE issuer_id IN {issuers}
    """, "moat")
    copy(c, f"""
        SELECT as_of_date, security_id, issuer_id, scenario, upside_pct, fair_value_per_share, price, valuation_confidence,
               model, computed_at
        FROM {src('scores/forecast_valuation')} WHERE security_id IN (SELECT security_id FROM {secs})
    """, "dcf")
    copy(c, f"""
        SELECT date, security_id, news_count, news_count_z, sentiment_z, sentiment_ewm_30d, coverage_ok, computed_at
        FROM {src('features/sentiment_daily')} WHERE security_id IN (SELECT security_id FROM {secs})
    """, "sentiment")
    copy(c, f"""
        SELECT as_of_date, group_id, n_members, breakaway_member, breakaway_z, anomaly_90, score_pct, computed_at
        FROM {src('features/conformal_peer_scores')} WHERE region_bloc = 'US'
    """, "conformal")
    copy(c, f"""
        SELECT date, count(*) AS n_articles, count(DISTINCT url_hash) AS n_unique,
               sum(CASE WHEN len(issuer_ids) > 0 THEN 1 ELSE 0 END) AS n_tagged
        FROM {src('normalized/ccnews_articles')} GROUP BY 1
    """, "ccnews_daily")
    # macro: US series (vintage rows kept), central-bank scores
    copy(c, f"""
        SELECT o.series_id, o.date, o.value, o.knowledge_date, o.knowledge_date_estimated, m.frequency, m.release_lag_days
        FROM {src('normalized/macro_observations')} o JOIN {src('normalized/macro_series')} m USING (series_id)
        WHERE m.country = 'US' AND o.date >= DATE '1955-01-01'
    """, "macro_obs")
    copy(c, f"SELECT * FROM {src('scores/cb_policy_rates')} WHERE bank = 'fed'", "cb_rates")
    copy(c, f"SELECT bank, date, phase, last_change_date, last_change_bp, policy_rate FROM {src('scores/cb_rate_cycle')} WHERE bank = 'fed'", "cb_cycle")
    copy(c, f"SELECT * EXCLUDE (computed_at) FROM {src('scores/cb_stance')} WHERE bank = 'fed'", "cb_stance")
    copy(c, f"SELECT bank, date, doc_type, tone_lexicon, tone_model, hawkish_share, dovish_share FROM {src('scores/cb_tone')} WHERE bank = 'fed'", "cb_tone")
    copy(c, f"""SELECT bank, as_of, point_type, label, target_date, implied_rate, policy_rate, change_bp, moves_priced
        FROM {src('scores/cb_implied_paths')} WHERE bank = 'fed'""", "cb_paths")
    copy(c, f"""SELECT date, region_scope, regime_label, probabilities, state_labels, model_id
        FROM {src('scores/macro_regimes')} WHERE region_scope = 'US'""", "scanner_regimes")
    c.close()
    return rows


def extract_macro(out_dir: Path | None = None) -> dict[str, int]:
    out_dir = Path(out_dir) if out_dir is not None else RAW
    _assert_out(out_dir)
    c = con()
    n = copy(c, f"""
        SELECT o.series_id, o.date, o.value, o.knowledge_date, o.knowledge_date_estimated, m.frequency, m.release_lag_days
        FROM {src('normalized/macro_observations')} o JOIN {src('normalized/macro_series')} m USING (series_id)
        WHERE m.country = 'US' AND o.date >= DATE '1955-01-01'
    """, "macro_obs", out_dir)
    c.close()
    return {"macro_obs": n}


_copy = copy


def _french_csv(name: str) -> pl.DataFrame:
    """Monthly block of a Ken French CSV zip (first table, YYYYMM rows), returns in decimals."""
    url = f"https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{name}.zip"
    raw = urllib.request.urlopen(url, timeout=60).read()  # noqa: S310 - fixed public https URL
    zf = zipfile.ZipFile(io.BytesIO(raw))
    txt = zf.read(zf.namelist()[0]).decode("latin-1").splitlines()
    rows, header, started = [], None, False
    for line in txt:
        parts = [p.strip() for p in line.split(",")]
        if not started:
            if len(parts) > 1 and parts[0] == "" and header is None:
                header = parts[1:]
                started = True
            continue
        if len(parts) < 2 or not parts[0].isdigit() or len(parts[0]) != 6:
            if rows:
                break
            continue
        rows.append([int(parts[0])] + [float(x) / 100 for x in parts[1:]])
    df = pl.DataFrame(rows, schema=["yyyymm"] + header, orient="row")
    return df


def french() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    ff5 = _french_csv(FRENCH["ff5"])
    mom = _french_csv(FRENCH["mom"]).rename(lambda c: "UMD" if c.strip().lower().startswith("mom") else c)
    ind = _french_csv(FRENCH["ind12"])
    df = ff5.join(mom, on="yyyymm", how="left").join(ind, on="yyyymm", how="left")
    df.write_parquet(RAW / "french_monthly.parquet")
    print(f"french: {df.height} months {df['yyyymm'].min()}..{df['yyyymm'].max()} cols {df.columns}")


def _out_arg(a: list[str]) -> Path | None:
    if "--out" in a:
        i = a.index("--out")
        if i + 1 >= len(a):
            raise SystemExit("--out needs a directory")
        return Path(a[i + 1]).resolve()
    return None


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["extract"]
    if a[0] == "extract":
        extract(_out_arg(a))
    elif a[0] == "macro":
        extract_macro(_out_arg(a))
    elif a[0] == "french":
        french()
    elif a[0] in ("snapshot", "status", "auto"):
        from ai_trader.research import fundx_feed
        return fundx_feed.main(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
