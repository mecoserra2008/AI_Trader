"""PAYSCAN D-PAY-8 MAKER: perp maker spread capture vs adverse selection from flow_3s (class E, HOLDOUT ONLY).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name payscan_maker -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.payscan.maker       # -> data/research/payscan/maker_daily.parquet

Per 3 s candle t (Bybit linear, flow_3s, read only): V_t = buy + sell taker notional, D_t = buy - sell, s_t = time-weighted
spread (bp), reference mid = the previous candle's closing mid. A maker that took the other side of every print at the touch
earns V_t s_t / 2 - D_t r_t,h with r_t,h = mid_t+n / mid_t-1 - 1, n = h / 3 s (h = 10 s, 1 min, 5 min, 30 min).
Per symbol-day: payment per unit maker volume (bp) = 1e4 x sum / sum V. Cost = maker fee 2.0 bp (VIP0). An upper bound on
capture: no queue position, no fill selection beyond the candle's flow.
"""

from __future__ import annotations

import glob
import os

import numpy as np
import polars as pl

from ai_trader.research.payscan import common as C

LAKE = C.ROOT / "data" / "lake" / "flow_3s" / "venue=bybit" / "category=linear"
HS = {"10s": 3, "1m": 20, "5m": 100, "30m": 600}
FEE = 2.0
OUTP = C.OUT / "maker_daily.parquet"


def symbols() -> list[str]:
    from ai_trader.research.carryx import xs as X

    return list(X.UNIVERSE)


def day_stats(date_dir: str, syms: list[str]) -> pl.DataFrame:
    import duckdb

    con = duckdb.connect()
    con.execute("SET memory_limit='700MB'; SET threads=1")
    files = glob.glob(os.path.join(date_dir, "*.parquet"))
    if not files:
        return pl.DataFrame()
    fl = "[" + ",".join("'" + f.replace("\\", "/") + "'" for f in files) + "]"
    sl = ",".join(f"'{s}'" for s in syms)
    leads = ", ".join(f"lead(mid, {n}) over w as m_{k}" for k, n in HS.items())
    q = f"""
    with x as (
      select symbol, event_ts, coalesce(buy_notional, 0) + coalesce(sell_notional, 0) as v,
             coalesce(buy_notional, 0) - coalesce(sell_notional, 0) as dlt, spread_bps as s, mid,
             lag(mid) over w as m0, {leads}
      from (select distinct on (symbol, event_ts) * from read_parquet({fl}) where symbol in ({sl})) t
      window w as (partition by symbol order by event_ts)
    )
    select symbol, count(*) as n, sum(v) as V,
           sum(case when s is not null and m0 is not null then v * s / 2e4 else 0 end) as half,
           sum(case when s is not null and m0 is not null then v else 0 end) as V_ok,
           avg(s) as spread_mean,
           {", ".join(f"sum(case when s is not null and m0 is not null and m_{k} is not null then dlt * (m_{k} / m0 - 1) else 0 end) as as_{k}, sum(case when s is not null and m0 is not null and m_{k} is not null then v else 0 end) as V_{k}" for k in HS)}
    from x where v > 0 group by symbol
    """
    cur = con.execute(q)
    cols = [c[0] for c in cur.description]
    d = pl.DataFrame(cur.fetchall(), schema=cols, orient="row")
    con.close()
    return d.with_columns(pl.lit(os.path.basename(date_dir.rstrip("/\\")).split("=")[1]).alias("date"))


def build() -> pl.DataFrame:
    syms = symbols()
    dirs = sorted(glob.glob(str(LAKE / "date=*")))
    parts = []
    for dd in dirs:
        dt = os.path.basename(dd).split("=")[1]
        if dt < "2026-11-07" or dt > "2026-12-26":
            continue
        p = day_stats(dd, syms)
        if p.height:
            parts.append(p)
            print(dt, p.height, flush=True)
    d = pl.concat(parts, how="diagonal_relaxed")
    C.out("x")
    d.write_parquet(OUTP)
    return d


def rows() -> list[C.Row]:
    d = pl.read_parquet(OUTP) if OUTP.exists() else build()
    reg = C.load_regimes()
    d = d.filter(pl.col("V_1m") > 0)
    cap = d["half"] / d["V_ok"]                                      # spread capture per unit volume
    out = []
    per = {}
    for k in HS:
        asel = d[f"as_{k}"] / d[f"V_{k}"]
        per[k] = float(((cap - asel) * 1e4).mean())
    di = np.array([C.day_of(__import__("datetime").date.fromisoformat(x)) for x in d["date"].to_list()])
    vol, fund, v0 = C.regime_at(reg, di.astype(np.int64) * C.DAY + 12 * C.H)
    g = (cap - d["as_1m"] / d["V_1m"]) * 1e4
    o = pl.DataFrame({"day": di, "vol": vol, "fund": fund, "v0": v0, "gross": g, "cost": np.full(d.height, FEE),
                      "margin": g - FEE, "cash": np.zeros(d.height), "sym": d["symbol"], "spread": d["spread_mean"],
                      "cap_bp": cap * 1e4})
    by_sym = o.group_by("sym").agg(pl.col("gross").mean().alias("gross_bp"), pl.col("cap_bp").mean().alias("half_spread_bp"),
                                    pl.col("spread").mean().alias("spread_bp"), pl.len().alias("days")).sort("gross_bp", descending=True)
    daily = o.group_by("day").agg(pl.col("gross").mean()).sort("day")
    extra = {"gross_bp_by_horizon": per, "by_symbol": by_sym.to_dicts(), "breakeven_fee_bp": float(o["gross"].mean()),
             "symbols": int(o["sym"].n_unique()), "days": int(o["day"].n_unique()),
             "share_symbol_days_gross_gt_fee": float((o["gross"] > FEE).mean())}
    out.append(C.Row("MAKER-PERP-1M", "Bybit perp maker capture minus 1-minute markout, L23 symbols (flow_3s)", "E",
                     "per symbol-day, bp per unit maker volume", "day", 365, None, 1.0, 7, o, daily["gross"].to_numpy(), "day",
                     screened=True, extra=extra))
    return out


if __name__ == "__main__":
    build()
