"""EQ: correlation clusters, BiG360 evidence signal and the stage-1 shortlist (no network; deterministic).

    .venv/Scripts/python.exe scripts/eq_shortlist.py

Inputs: data/research/eq/universe.csv (eq_tables.py), klines/1h/*.parquet (eq_klines.py, incl. BTCUSDT),
big360/earnings_calendar_*.json. Outputs: data/research/eq/clusters.csv, corr_1h.csv, shortlist.csv and
research/reports/eq_2026-11-30_shortlist.csv (no account data).

Clusters: 1 h log returns of the perps' last price over US regular-hours bars (hour bars that start 14:00..20:00 UTC; EST
since 11-02) from 2026-11-02 to now; pairwise Pearson on overlapping bars (>= 60); average-linkage on 1 - corr, cut at
0.2 for the sub-clusters (members correlate ~>= 0.8) and at 0.5 for the macro clusters (~>= 0.5). corr to BTCUSDT on the same bars is reported (the desk's crypto book shares the limits).

BiG360 signal (company names only): mean of the available z-scores, within the tradeable company set, of composite score,
momentum factor, ML 3M rank pct, ML 1M rank pct and the 7-day news-sentiment EWMA. Sign = side idea, |signal| = rank key.
ETFs without BiG360 scores get their cluster's mean company signal, labelled 'cluster proxy'. Technical agreement
(BiG360 trend alignment and setup bias) is reported next to it, not mixed in.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parents[1]
EQ = ROOT / "data" / "research" / "eq"
REP = ROOT / "research" / "reports"
CONFLICT = {"ANTUSDT": "Claude is built by Anthropic: no thesis from us on ANT (conflict of interest)"}
HORIZON_END = "2026-12-16"  # flags: earnings / ex-dates up to here are inside a 1-2 week holding horizon from 12-02


def returns_1h(symbols: list[str]) -> pd.DataFrame:
    cols = {}
    for s in symbols:
        f = EQ / "klines" / "1h" / f"{s}.parquet"
        if not f.exists():
            continue
        k = pd.read_parquet(f)
        k["ts"] = pd.to_datetime(k["t"], unit="ms", utc=True)
        k = k[(k["ts"] >= "2026-11-02") & (k["ts"].dt.day_of_week < 5) & k["ts"].dt.hour.between(14, 20)]
        r = np.log(k.set_index("ts")["c"]).diff()
        r = r[(k.set_index("ts")["v"] > 0)]
        cols[s] = r
    return pd.DataFrame(cols)


def main() -> int:
    u = pd.read_csv(EQ / "universe.csv")
    trad = u[u["bucket"] == "tradeable"].copy()
    syms = trad["symbol"].tolist()
    R = returns_1h(syms + ["BTCUSDT"])
    C = R.corr(min_periods=60)
    C.round(3).to_csv(EQ / "corr_1h.csv", lineterminator="\n")
    have = [s for s in syms if s in C.columns]
    cs = [s for s in have if C.loc[s, have].notna().sum() > 1]
    Dm = (1 - C.loc[cs, cs].fillna(0)).clip(lower=0).to_numpy(copy=True)
    np.fill_diagonal(Dm, 0)
    Dm = 0.5 * (Dm + Dm.T)
    Z = linkage(squareform(Dm, checks=False), method="average")
    lab = fcluster(Z, t=0.2, criterion="distance")  # sub-clusters: members correlate ~>= 0.8
    macro = fcluster(Z, t=0.5, criterion="distance")  # macro clusters: ~>= 0.5
    cl = pd.DataFrame({"symbol": cs, "cluster_id": lab, "macro_id": macro})
    cl = cl.merge(trad[["symbol", "turnover24h_usd", "subsector", "sector"]], on="symbol")
    names = {}
    for cid, g in cl.groupby("cluster_id"):
        lead = g.sort_values("turnover24h_usd", ascending=False)["symbol"].str.replace("USDT", "").tolist()
        names[cid] = "+".join(lead[:3]) + ("..." if len(lead) > 3 else "")
    cl["cluster"] = cl["cluster_id"].map(names)
    mnames = {}
    for mid, g in cl.groupby("macro_id"):
        lead = g.sort_values("turnover24h_usd", ascending=False)["symbol"].str.replace("USDT", "").tolist()
        mnames[mid] = f"M{mid}:" + "+".join(lead[:2]) + (f"+{len(lead) - 2}" if len(lead) > 2 else "")
    cl["macro_cluster"] = cl["macro_id"].map(mnames)
    cl["corr_btc"] = [C.loc[s, "BTCUSDT"] if "BTCUSDT" in C else np.nan for s in cl["symbol"]]
    cl["mean_corr_in_cluster"] = [C.loc[s, cl.loc[cl["cluster_id"] == c, "symbol"]].drop(s).mean() if (cl["cluster_id"] == c).sum() > 1 else np.nan
                                  for s, c in zip(cl["symbol"], cl["cluster_id"])]
    cl.to_csv(EQ / "clusters.csv", index=False, lineterminator="\n")
    trad = trad.merge(cl[["symbol", "cluster_id", "cluster", "macro_cluster", "corr_btc", "mean_corr_in_cluster"]], on="symbol", how="left")

    comp = trad["composite"].notna()
    feats = {"composite": "composite", "f_momentum": "momentum", "ml_rank_pct": "ml3m", "ml1m_rank_pct": "ml1m", "sent_ewm7": "sent7"}
    Zs = pd.DataFrame(index=trad.index)
    for c, nm in feats.items():
        if c in trad:
            x = trad.loc[comp, c].astype(float)
            Zs[nm] = (trad[c].astype(float) - x.mean()) / x.std() if x.std() > 0 else np.nan
    Zs.loc[~comp] = np.nan
    trad = pd.concat([trad, Zs.add_prefix("z_")], axis=1)
    trad["n_signals"] = Zs.notna().sum(axis=1)
    trad["signal"] = Zs.mean(axis=1, skipna=True)
    trad["signal_src"] = np.where(comp, "BiG360 company", "")
    for cid, g in trad.groupby("cluster_id"):
        m = g.loc[g["signal_src"] == "BiG360 company", "signal"].mean()
        idx = g.index[(g["signal_src"] == "")]
        trad.loc[idx, "signal"] = m
        trad.loc[idx, "signal_src"] = "cluster proxy" if np.isfinite(m) else "none"
    trad["side_idea"] = np.where(trad["signal"] > 0.25, "long", np.where(trad["signal"] < -0.25, "short", "no edge"))
    inverse = trad["symbol"].isin(["SOXSUSDT", "SQQQUSDT", "SKDDUSDT", "TZAUSDT", "SNDQUSDT", "NVDUSDT", "SPCHUSDT"])
    trad.loc[inverse, "side_idea"] = trad.loc[inverse, "side_idea"].map({"long": "short (inverse ETF)", "short": "long (inverse ETF)", "no edge": "no edge"})
    tech = trad["trend_align"].fillna("") + "/" + trad["setup_bias"].fillna("")
    trad["tech"] = tech
    trad["tech_agrees"] = np.where(
        (trad["side_idea"] == "long") & trad["trend_align"].eq("aligned_up"), "yes",
        np.where((trad["side_idea"] == "short") & trad["trend_align"].eq("aligned_down"), "yes",
                 np.where(trad["trend_align"].isin(["aligned_up", "aligned_down"]), "no", "mixed")))
    # event risk inside the horizon
    trad["earn_date"] = trad["earn_next_e"].fillna(trad.get("earn_next"))
    trad["earn_in_horizon"] = trad["earn_date"].fillna("9999") <= HORIZON_END
    trad["exdiv_or_split_in_horizon"] = trad["corp_upcoming"].fillna("").apply(
        lambda s: "; ".join(dict.fromkeys(x.strip() for x in s.split("|") if x.strip() and x.strip()[:10] <= HORIZON_END)))
    trad["conflict"] = trad["symbol"].map(CONFLICT).fillna("")
    trad["rank_key"] = trad["signal"].abs().where(trad["conflict"] == "", -1)
    trad = trad.sort_values(["rank_key", "turnover24h_usd"], ascending=[False, False])
    # Shortlist: the 20 tradeable company names with the largest |signal| (conflicts excluded) + the two most traded
    # 1x / 3x long ETF vehicles (cluster proxies); rank = order of |signal|, vehicles last.
    comp = trad[(trad["signal_src"] == "BiG360 company") & (trad["conflict"] == "")].head(20)["symbol"].tolist()
    etf = trad[(trad["symbolType"] == "ETF") & ~trad["symbol"].isin(["SOXSUSDT", "SQQQUSDT", "SNXXUSDT", "TQQQUSDT"])]
    etf = etf.sort_values("turnover24h_usd", ascending=False).head(2)["symbol"].tolist()
    order = comp + etf
    trad["shortlisted"] = trad["symbol"].isin(order)
    trad["rank"] = trad["symbol"].map({s: i + 1 for i, s in enumerate(order)})
    trad.to_csv(EQ / "shortlist_all_tradeable.csv", index=False, lineterminator="\n")
    keep = ["symbol", "symbolType", "region", "big_ticker", "big_name", "sector", "subsector", "cluster", "macro_cluster", "corr_btc", "bucket",
            "turnover24h_usd", "oi_usd", "us_spread_bp", "us_slip1k_bp", "us_slip5k_bp", "us_slip20k_bp", "off_spread_bp",
            "max_lev", "tick_bp", "min_order_usd", "upper_funding", "funding_rate_last",
            "signal", "signal_src", "n_signals", "side_idea", "z_composite", "z_momentum", "z_ml3m", "z_ml1m", "z_sent7",
            "composite", "grade", "f_momentum", "f_value", "f_quality", "f_growth", "ml_rank_pct", "ml1m_rank_pct", "ml1m_exp_excess",
            "fv_upside", "pe_ntm", "chg_1m", "chg_ytd", "move_since_big360_pct", "trend_align", "adx", "rvol20", "setup_bias", "tech_score", "tech_agrees",
            "sent_ewm7", "attention_z", "earn_date", "earn_next_session", "earn_next_src", "earn_in_horizon",
            "exdiv_or_split_in_horizon", "earn_typ_move", "conflict", "headlines"]
    out = trad.loc[trad["shortlisted"], [c for c in ["rank"] + keep if c in trad]].sort_values("rank")
    out.to_csv(EQ / "shortlist.csv", index=False, lineterminator="\n")
    out.drop(columns=["headlines"], errors="ignore").to_csv(REP / "eq_2026-11-30_shortlist.csv", index=False, lineterminator="\n")
    pd.set_option("display.width", 250)
    print(trad[["symbol", "cluster", "macro_cluster", "side_idea", "signal", "signal_src", "n_signals", "tech", "tech_agrees", "earn_date",
                "us_spread_bp", "us_slip5k_bp", "turnover24h_usd", "corr_btc"]].round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
