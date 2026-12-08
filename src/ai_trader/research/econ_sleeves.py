"""ECON gate sanity run on the existing positive sleeves (spec A = zoo_ensemble, spec B = spec_b_tsmom30, trend_4h).

Not a registered test: a calibration of the gate on streams whose story we already know (PORT, 2026-12-07). Inputs are the
PORT daily mark-to-market streams (data/research/port/build, as_of 2026-12-07), vol-standardised exactly as PORT does
(trailing 90-day sd, causal). Positions for the placebos: +1 / -1 on day D when a trade of the sleeve is open at 00:00 UTC
of D; returns: the symbol's 00:00 -> 00:00 log return over D divided by the trailing 30-day sd known at the start of D.
PBO uses PORT's candidate set C (19 streams, rows where all have data); V[SR] = the variance of C's in-sample daily Sharpe
ratios and the DSR trial count is PORT's N = 1000, as in PORT.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.econ_sleeves
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research import econ_gate as G
from ai_trader.research import port_study as P

SLEEVES = {"spec_A": "zoo_ensemble", "spec_B": "spec_b_tsmom30", "trend_4h": "trend_4h"}
# PORT's candidate set C (deterministic streams with >= 2 years of in-sample history): the selection universe for PBO and
# the cross-section of trial Sharpe ratios for V[SR], exactly as PORT computed its DSR.
C_SET = ["cme_gap_fill", "compression_breakout", "donchian_breakout", "ema_stack", "funding_contrarian", "geo_flag_bo", "geo_pivot_bo",
         "geo_struct", "oi_price_divergence", "rsi_reversion", "setup_c_proxy", "spec_b_tsmom30", "trend_4h", "tsmom",
         "weekend_drift_fade", "weekend_shock_follow", "zoo_ensemble", "zscore_reversion", "xs_mom"]
MECH = ("Trend premium: slow-moving capital and leveraged traders who de-risk late (forced liquidations, momentum-chasing "
        "inflows, under-reaction to persistent flows) pay the trend follower, who in turn earns it as a long-straddle-like "
        "payoff in large moves (H-TR-13).")
OUT = P.ROOT / "data" / "research" / "econ" / "sleeves"


def daily_returns(symbols: list[str]) -> dict[str, pl.DataFrame]:
    from ai_trader.storage.lake import Lake

    P._cap_duckdb()
    lake = Lake()
    out = {}
    for s in symbols:
        b = lake.bars(s, "1h", P.AS_OF).select("event_ts", "close").sort("event_ts")
        b = b.with_columns((pl.col("event_ts") + timedelta(hours=1)).alias("close_ts")).filter(
            (pl.col("close_ts").dt.hour() == 0) & (pl.col("close_ts").dt.minute() == 0))
        b = b.with_columns(pl.col("close").log().alias("lc")).with_columns(
            (pl.col("lc").shift(-1) - pl.col("lc")).alias("r"),  # return over day D = close(D+1 00:00) / close(D 00:00)
            pl.col("close_ts").dt.date().alias("date"))
        b = b.with_columns(pl.col("lc").diff().rolling_std(30, min_samples=20).alias("sd"))  # known at the start of D
        out[s] = b.select("date", (pl.col("r") / pl.col("sd")).alias("z"))
    return out


def positions(trades: pl.DataFrame, unit: str, dates: list[date], symbols: list[str]) -> np.ndarray:
    T = len(dates)
    idx = {d: i for i, d in enumerate(dates)}
    Pm = np.zeros((T, len(symbols)))
    t = trades.filter(pl.col("unit") == unit)
    for k, s in enumerate(symbols):
        for side, e, x in t.filter(pl.col("symbol") == s).select("side", "entry_ts", "exit_ts").iter_rows():
            d0 = (e + timedelta(microseconds=-1)).date() + timedelta(days=1)  # first 00:00 at or after entry
            d = d0
            while x is not None and datetime(d.year, d.month, d.day, tzinfo=UTC) < x:
                if d in idx:
                    Pm[idx[d], k] = side
                d += timedelta(days=1)
    return Pm


def run(write: bool = True) -> dict:
    wide, trades, _ = P.load_streams()
    z = P.vol_std(wide, [c for c in wide.columns if c != "date"])
    dates_all = z["date"].to_list()
    symbols = sorted(trades["symbol"].unique().to_list())
    rets = daily_returns(symbols)
    R = np.full((len(dates_all), len(symbols)), np.nan)
    di = {d: i for i, d in enumerate(dates_all)}
    for k, s in enumerate(symbols):
        for d, v in rets[s].iter_rows():
            if d in di and v is not None:
                R[di[d], k] = v
    cards = {}
    is_m = np.array([d < P.CUTOFF for d in dates_all])
    srs = [np.nanmean(z[c].to_numpy()[is_m]) / np.nanstd(z[c].to_numpy()[is_m], ddof=1) for c in C_SET]
    var_sr = float(np.var(srs, ddof=1))
    for seg, (lo, hi) in {"llm_in_sample": (P.GRID_START, P.CUTOFF - timedelta(days=1)), "full": (P.GRID_START, dates_all[-1])}.items():
        m = np.array([(lo <= d <= hi) for d in dates_all])
        S = np.column_stack([z[c].to_numpy() for c in C_SET])[m]
        for name, unit in SLEEVES.items():
            x = z[unit].to_numpy()[m]
            ds = [d for d, k in zip(dates_all, m, strict=True) if k]
            Pm = positions(trades, unit, dates_all, symbols)[m]
            spec = G.GateSpec(name=f"{name}:{seg}", horizon=1, step=1, expected_sign=1, mechanism=MECH, family="SLEEVES",
                              n_trials=P.N_TRIALS, n_boot=999, n_placebo=499)
            ok = np.isfinite(x)
            Sv = S[ok]
            card = G.strategy_gate(x, spec, dates=ds, positions=Pm, returns=np.nan_to_num(R[m]), variants=Sv, var_sr=var_sr)
            card["segment"] = seg
            cards[f"{name}:{seg}"] = card
            if write:
                G.write_card(card, OUT / f"{name}_{seg}.json")
    return cards


def main() -> None:
    cards = run()
    for k, c in cards.items():
        print(G.summary_line(c))
        b = c["breaks"]["bai_perron"]
        print("   breaks:", {m: (v["supF"], v.get("break_dates"), v["significant"]) for m, v in b.get("m", {}).items()},
              "cusum", c["breaks"]["cusum"].get("cusum_break"), "cusumsq", c["breaks"]["cusum"].get("cusumsq_break"))
        print("   stab:", c["stability"].get("share_right_sign"), c["stability"].get("n_quarters"), "edge_hl", c["stability"].get("edge_half_life"),
              "| placebo", c["placebo"], "| dsr", c["multiple_testing"]["dsr"].get("dsr"), "pbo", c["multiple_testing"].get("pbo", {}).get("pbo"))
    print(json.dumps({k: c["verdict"] for k, c in cards.items()}))


if __name__ == "__main__":
    main()
