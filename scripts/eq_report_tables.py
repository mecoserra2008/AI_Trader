"""EQ: markdown tables for research/reports/eq_2026-11-30.md from the stage-1 CSVs (no network).

    .venv/Scripts/python.exe scripts/eq_report_tables.py > <scratch>/eq_tables.md
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EQ = ROOT / "data" / "research" / "eq"


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join("" if (isinstance(v, float) and not np.isfinite(v)) else str(v) for v in row) + " |")
    return "\n".join(out)


def f(x, d=1, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    if pct:
        return f"{100 * x:+.0f}%"
    return f"{x:.{d}f}"


def money(x):
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x / 1e6:.1f}M" if x >= 1e6 else f"{x / 1e3:.0f}k"


def main() -> None:
    liq = pd.read_csv(EQ / "liquidity.csv")
    m = pd.read_csv(EQ / "big360_map.csv", dtype=str)
    liq = liq.merge(m[["symbol", "security_id"]], on="symbol", how="left")
    liq["covered"] = liq["security_id"].notna()
    print("### Bucket counts\n")
    t = pd.crosstab([liq["symbolType"], liq["region"]], liq["bucket"]).reset_index()
    print(md(t))
    print("\nBiG360 coverage by bucket:\n")
    print(md(pd.crosstab(liq["bucket"], liq["covered"]).rename(columns={True: "BiG360 covers", False: "not covered"}).reset_index()))
    print("\n### Tradeable and marginal perps (US-hours medians; 'off' = worst of overnight / weekend / post-close medians)\n")
    cols = ["symbol", "bucket", "turnover24h_usd", "oi_usd", "us_spread_bp", "us_slip1k_bp", "us_slip5k_bp", "us_slip20k_bp",
            "off_spread_bp", "arch_closed_spread_bp", "rest_us_prem_bp", "max_lev", "tick_bp", "funding_rate_last"]
    x = liq[liq["bucket"].isin(["tradeable", "marginal"])].sort_values(["bucket", "turnover24h_usd"], ascending=[False, False])
    rows = []
    for r in x.itertuples():
        rows.append([r.symbol.replace("USDT", ""), r.bucket, money(r.turnover24h_usd), money(r.oi_usd), f(r.us_spread_bp), f(r.us_slip1k_bp),
                     f(r.us_slip5k_bp), f(r.us_slip20k_bp), f(r.off_spread_bp), f(getattr(r, "arch_closed_spread_bp", np.nan)),
                     f(r.rest_us_prem_bp), f(r.max_lev, 0), f(r.tick_bp, 2), f(1e4 * r.funding_rate_last, 2)])
    print(md(pd.DataFrame(rows, columns=["perp", "bucket", "24h turnover", "OI", "spread bp", "$1k bp", "$5k bp", "$20k bp", "off-hours spread",
                                      "weekend spread", "mid-index bp", "max lev", "tick bp", "funding bp/8h"])))
    sh = EQ / "shortlist.csv"
    if sh.exists():
        s = pd.read_csv(sh)
        print("\n### Shortlist evidence\n")
        rows = []
        for r in s.itertuples():
            rows.append([r.symbol.replace("USDT", ""), r.cluster, r.side_idea, f(r.signal, 2), r.signal_src,
                         f"{f(getattr(r, 'composite', np.nan), 0)} {r.grade if isinstance(r.grade, str) else ''}".strip(),
                         f(getattr(r, "f_momentum", np.nan), 0), f(getattr(r, "ml_rank_pct", np.nan), 2), f(getattr(r, "ml1m_rank_pct", np.nan), 2),
                         f(getattr(r, "sent_ewm7", np.nan), 2), r.trend_align if isinstance(r.trend_align, str) else "-",
                         r.setup_bias if isinstance(r.setup_bias, str) else "-", f(getattr(r, "move_since_big360_pct", np.nan), 1),
                         r.earn_date if isinstance(r.earn_date, str) else "-", "yes" if r.earn_in_horizon else "",
                         r.exdiv_or_split_in_horizon if isinstance(r.exdiv_or_split_in_horizon, str) else "",
                         f(r.us_spread_bp), f(r.us_slip5k_bp), money(r.turnover24h_usd), f(r.corr_btc, 2)])
        print(md(pd.DataFrame(rows, columns=["perp", "cluster", "side idea", "signal", "source", "composite", "momentum", "ML 3M", "ML 1M",
                                          "sent 7d", "trend", "BiG360 setup", "move since 11-27 %", "next earnings", "in horizon",
                                          "ex-div / split in horizon", "spread bp", "$5k bp", "24h turnover", "corr BTC"])))
    for name, fn in (("open jumps", "mechanics_open_jumps_by_symbol.csv"), ("funding", "mechanics_funding.csv"),
                     ("weekend index", "mechanics_weekend_index.csv")):
        p = EQ / fn
        if p.exists():
            d = pd.read_csv(p)
            print(f"\n### {name}\n")
            print(md(d.round(2).head(40)))
    p = EQ / "tests" / "summary.json"
    if p.exists():
        print("\n### Registered tests\n\n```json")
        print(json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=1)[:6000])
        print("```")


if __name__ == "__main__":
    main()
