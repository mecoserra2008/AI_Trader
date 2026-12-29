"""COSTAUD premise step (charter v3 PS-1; committed before the registration): comparators from live code, the tier proxy,
counts and mechanics only. No slip, fill-cost or fill-rate statistic on the test window is computed here; the one pilot SE
uses the partial 2026-12-29 day, outside the test window (event_ts >= END).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.costaud.premise comparators|proxy|counts|pilot
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import yaml

from ai_trader.research.costaud import common as C
from ai_trader.research.costaud import measure as M

NY = ZoneInfo("America/New_York")
HOLIDAYS = {"2026-11-26", "2026-12-25"}                 # NYSE full closures in the window
EARLY = {"2026-11-27", "2026-12-24"}                    # NYSE 13:00 ET closes


# ====================================================================== (a) comparators from live code
def comparators() -> dict:
    fees = yaml.safe_load((C.ROOT / "config" / "fees.yaml").read_text(encoding="utf-8"))
    risk = yaml.safe_load((C.ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))
    ls = risk["live_small"]
    got = {
        "crypto": fees["classes"]["crypto"], "tradfi": fees["classes"]["tradfi"], "symbols_override": fees.get("symbols"),
        "risk_costs": risk["costs"], "paper_entry": risk["paper_entry"], "live_entry": ls["entry"], "tiers": ls["tiers"],
        "stop_trigger_by": ls["stop_trigger_by"], "excluded_symbol_types": ls["excluded_symbol_types"],
        "max_loss_per_trade_usd": ls["max_loss_per_trade_usd"], "risk_to_stop_usd": ls["risk_to_stop_usd"], "depth": ls["depth"],
    }
    checks = {
        "crypto_slip_2bp": fees["classes"]["crypto"]["slippage_bps"] == C.SLIP_BPS,
        "tradfi_slip_2bp": fees["classes"]["tradfi"]["slippage_bps"] == C.SLIP_BPS,
        "no_symbol_overrides": not fees.get("symbols"),
        "risk_costs_slip_2bp": risk["costs"]["slippage_bps"] == C.SLIP_BPS,
        "taker_maker": (fees["classes"]["crypto"]["taker_bps"], fees["classes"]["crypto"]["maker_bps"],
                        fees["classes"]["tradfi"]["taker_bps"], fees["classes"]["tradfi"]["maker_bps"]) == (5.5, 2.0, 2.75, 0.0),
        "peg_slip_1.3_window_15": (ls["entry"]["slip_bps"], ls["entry"]["window_min"], risk["paper_entry"]["slip_bps"]) == (1.3, 15, 1.3),
        "tiers_equal_constants": [(t["name"], t.get("max_rank"), t["min_turnover_usd"], t["max_spread_bps"], t["notional_cap_usd"], t["stop_slip_bps"]) for t in ls["tiers"]]
        == [(t["name"], t["max_rank"], t["min_turnover"], t["max_spread"], t["cap"], t["stop_slip"]) for t in C.TIERS],
    }
    # the Rust unit tests that pin the same numbers (fees file loads; tier_for cases); cargo through a light slot
    rust = {}
    for name in ("project_fee_file_loads_with_the_agreed_schedule", "tiers_from_rank_and_turnover"):
        r = subprocess.run(["cargo", "test", "-q", "-p", "at-risk", "--lib", name], cwd=C.ROOT, capture_output=True, text=True)
        rust[name] = {"rc": r.returncode, "tail": (r.stdout + r.stderr).strip().splitlines()[-3:]}
    # the live account's own trade records (data/live/state.json): tier and stop_slip_bps per trade; realised stop exits
    st = json.loads((C.ROOT / "data" / "live" / "state.json").read_text(encoding="utf-8"))
    slip_of = {t["name"]: t["stop_slip"] for t in C.TIERS}
    trades = []
    for t in st.get("trades", []):
        rec = {"symbol": t.get("symbol"), "tier": t.get("tier"), "stop_slip_bps": t.get("stop_slip_bps"), "exit_kind": t.get("exit_kind"),
               "tier_budget_matches": slip_of.get(t.get("tier")) == t.get("stop_slip_bps")}
        if t.get("exit_kind") == "StopLoss" and t.get("exit_avg") and t.get("stop"):
            side = 1 if t["stop"] < t.get("avg_entry", t["stop"]) else -1
            rec["realised_stop_slip_bp"] = float(side * 1e4 * np.log(t["stop"] / t["exit_avg"]))
            rec["closed_utc"] = datetime.fromtimestamp(t["closed_ms"] / 1000, UTC).isoformat()
        trades.append(rec)
    out = {"config": got, "checks": checks, "rust_tests": rust, "live_trades": trades,
           "python_port_cases": {f"{c}": int(C.tier_for(*c)) for c in [(1, 5e9, 0.1), (11, 5e8, 1.0), (3, 5e9, 8.0), (200, 4e6, 20.0), (200, 4e6, 80.0)]}}
    C.save("premise_comparators.json", out)
    return out


# ====================================================================== (b) the tier proxy: collected rank vs the venue rank
def proxy() -> dict:
    """Rank of daily turnover among collected linear perps (the proxy) against the rank among every Bybit crypto USDT perp
    in the altwk 15-minute klines (502 perps through 2026-12-18) plus the collected TradFi perps. Mechanics only."""
    turn = pl.read_parquet(M.TURN)
    inst = M.instruments()
    types = dict(inst.group_by("symbol").agg(pl.col("symbol_type").last()).iter_rows())
    k15 = C.ROOT / "data" / "research" / "altwk" / "raw" / "k15"
    rows = []
    d0, d1 = C.ms(C.DAY0), C.ms(datetime(2026, 12, 18, tzinfo=UTC))
    for f in sorted(k15.glob("*.parquet")):
        d = pl.read_parquet(f, columns=["ts", "turnover"]).filter((pl.col("ts") >= d0) & (pl.col("ts") < d1))
        if d.height:
            rows.append(d.with_columns(pl.lit(f.stem).alias("symbol"), (pl.col("ts") // C.MS_D).alias("dn"))
                        .group_by("symbol", "dn").agg(pl.col("turnover").sum(), pl.len().alias("n15")))
    v = pl.concat(rows).filter(pl.col("n15") >= 96)
    v = v.with_columns(pl.col("dn").map_elements(lambda x: datetime.fromtimestamp(x * 86400, UTC).date().isoformat(), return_dtype=pl.Utf8).alias("day"))
    tf = turn.filter(pl.col("symbol").map_elements(lambda s: types.get(s) not in ("", "innovation", None), return_dtype=pl.Boolean)
                     & pl.col("turnover_ok").is_not_null()).select("symbol", "day", pl.col("turnover_ok").alias("turnover"))
    venue = pl.concat([v.select("symbol", "day", "turnover"), tf.filter(pl.col("day") < "2026-12-18")])
    venue = venue.with_columns(pl.col("turnover").rank("ordinal", descending=True).over("day").alias("vrank"))
    j = turn.filter(pl.col("turnover_ok").is_not_null() & (pl.col("day") < "2026-12-18")).join(
        venue.select("symbol", "day", "vrank", pl.col("turnover").alias("vturn")), on=["symbol", "day"], how="left")
    jc = j.filter(pl.col("symbol").map_elements(lambda s: types.get(s) == "", return_dtype=pl.Boolean))
    out = {"days": int(jc["day"].n_unique()), "symbol_days_crypto": int(jc.height), "missing_venue": int(jc["vrank"].null_count())}
    k = jc.drop_nulls("vrank")
    for lim in (10, 50):
        a = (k["rank"] <= lim).to_numpy()
        b = (k["vrank"] <= lim).to_numpy()
        out[f"rank_le_{lim}"] = {"proxy": int(a.sum()), "venue": int(b.sum()), "agree": float((a == b).mean()),
                                 "proxy_only": int((a & ~b).sum()), "venue_only": int((~a & b).sum())}
    lr = np.log(k["turnover_ok"].to_numpy() / k["vturn"].to_numpy())
    out["ln_turnover_flow_over_kline"] = {"median": float(np.nanmedian(lr)), "p10": float(np.nanquantile(lr, 0.1)), "p90": float(np.nanquantile(lr, 0.9))}
    # the tier rule's turnover / rank parts with the spread condition left out (rank + turnover only)
    tp = C.tier_for(k["rank"].to_numpy(), k["turnover_ok"].to_numpy(), np.zeros(k.height))
    tv = C.tier_for(k["vrank"].to_numpy(), k["vturn"].to_numpy(), np.zeros(k.height))
    cm = pl.DataFrame({"proxy": tp, "venue": tv}).group_by("proxy", "venue").len().sort("proxy", "venue")
    out["rank_turnover_tier_crosstab"] = cm.to_dicts()
    out["rank_turnover_tier_agree"] = float((tp == tv).mean())
    out["collected_linear_per_day"] = turn.group_by("day").len().sort("day").to_dicts()
    C.save("premise_proxy.json", out)
    return out


# ====================================================================== sessions (TradFi)
def session_of(t_ms: np.ndarray) -> np.ndarray:
    """US-equity session of each decision time: weekend (research.calendar tradfi_weekend: Fri 17:00 ET -> Sun 18:00 ET)
    takes precedence; else on NYSE trading days us_cash 09:30-16:00 ET (13:00 on early closes), extended 04:00-09:30 and
    close-20:00 ET; everything else (incl. holidays) closed_weekday."""
    out = []
    for t in np.asarray(t_ms, np.int64):
        d = datetime.fromtimestamp(int(t) / 1000, UTC).astimezone(NY)
        wd, mins = d.isoweekday(), d.hour * 60 + d.minute
        if (wd == 5 and mins >= 17 * 60) or wd == 6 or (wd == 7 and mins < 18 * 60):
            out.append("weekend")
            continue
        day = d.date().isoformat()
        if wd >= 6 or day in HOLIDAYS:
            out.append("closed_weekday")
            continue
        close = 13 * 60 if day in EARLY else 16 * 60
        if 9 * 60 + 30 <= mins < close:
            out.append("us_cash")
        elif 4 * 60 <= mins < 9 * 60 + 30 or close <= mins < 20 * 60:
            out.append("extended")
        else:
            out.append("closed_weekday")
    return np.array(out)


# ====================================================================== (c) / (d) counts and mechanics
def counts() -> dict:
    """From meas/counts (no slip columns exist there): decisions per tier and part, symbols per tier, stop triggers per tier
    and part, TradFi decisions per session and part, TRT-PEG pegs per coin and part; metric sanity on the c3 cache."""
    base = C.MEAS / "counts"
    T = pl.concat([pl.read_parquet(f) for f in sorted((base / "taker").glob("*.parquet"))], how="diagonal_relaxed")
    T = T.with_columns(pl.Series("part", C.part_of(T["t"].to_numpy())))
    out = {"symbols": int(T["symbol"].n_unique()), "by_cls": T.group_by("cls").agg(pl.col("symbol").n_unique()).to_dicts()}
    cr = T.filter(pl.col("cls") == "crypto")
    out["crypto_decisions_by_tier_part"] = cr.group_by("tier", "part").agg(pl.len().alias("n"), pl.col("ok_fill").sum().alias("ok_fill"),
                                                                          pl.col("symbol").n_unique().alias("symbols"),
                                                                          (pl.col("t") // C.MS_D).n_unique().alias("days")).sort("tier", "part").to_dicts()
    out["no_tier_reason"] = {
        "no_prev_day_turnover": int(cr.filter(pl.col("turnover").is_null()).height),
        "turnover_below_3M": int(cr.filter(pl.col("turnover") < 3e6).height),
        "spread_above_30": int(cr.filter(pl.col("spread_dec") > 30).height)}
    tf = T.filter(pl.col("cls") == "tradfi")
    tf = tf.with_columns(pl.Series("session", session_of(tf["t"].to_numpy())))
    out["tradfi_decisions_by_session_part"] = tf.group_by("session", "part").agg(
        pl.len().alias("n"), pl.col("ok_fill").sum().alias("ok_fill"), pl.col("symbol").n_unique().alias("symbols"),
        (pl.col("t") // C.MS_D).n_unique().alias("days")).sort("session", "part").to_dicts()
    out["tradfi_symbols"] = sorted(tf["symbol"].unique().to_list())
    agg, aggk = [], []
    Ti = T.select("symbol", "i", "tier", "cls")
    for f in sorted((base / "stop").glob("*.parquet")):
        S = pl.read_parquet(f, columns=["symbol", "i", "k", "j"]).join(Ti, on=["symbol", "i"], how="left")
        tms = C.ms(C.DAY0) + S["j"].to_numpy().astype(np.int64) * C.S3
        S = S.with_columns(pl.Series("part", np.where(S["j"].to_numpy() >= 0, C.part_of(tms), "-")))
        agg.append(S.group_by("cls", "tier", "part").agg(pl.len().alias("sims"), (pl.col("j") >= 0).sum().alias("triggers")))
        aggk.append(S.group_by("k").agg(pl.len().alias("sims"), (pl.col("j") >= 0).sum().alias("triggers")))
        del S
    out["stop_triggers_by_tier_part"] = pl.concat(agg).group_by("cls", "tier", "part").sum().sort("cls", "tier", "part").to_dicts()
    out["stop_triggers_by_k"] = pl.concat(aggk).group_by("k").sum().sort("k").to_dicts()
    P4 = pl.concat([pl.read_parquet(f) for f in sorted((base / "peg4h").glob("*.parquet"))], how="diagonal_relaxed")
    P4 = P4.with_columns(pl.Series("part", C.part_of(P4["t"].to_numpy())))
    pc = P4.group_by("symbol", "part").len().pivot(on="part", index="symbol", values="len").fill_null(0)
    out["trtpeg_coins_ge60_both_parts"] = int(pc.filter((pl.col("A") >= 60) & (pl.col("B") >= 60)).height) if {"A", "B"} <= set(pc.columns) else 0
    out["trtpeg_pegs_per_part"] = P4.group_by("part").len().to_dicts()
    # (d) metric sanity on the cache (all linear candles with a usable book)
    import pyarrow.parquet as pq

    san = []
    cols = ["book_cov", "spread_bps", "db25", "da25", "span", "low"]
    for f in sorted(C.C3.glob("2026-*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            x = pl.from_arrow(pf.read_row_group(rg, columns=cols)).filter(pl.col("book_cov") >= 0.5)
            san.append(x.select(
                pl.len().alias("n"), (pl.col("spread_bps") <= 0).sum().alias("zero_spread"), pl.col("spread_bps").is_null().sum().alias("null_spread"),
                ((pl.col("db25").is_null()) | (pl.col("db25") <= 0) | pl.col("da25").is_null() | (pl.col("da25") <= 0)).sum().alias("no_depth25"),
                (pl.col("span") < 25).sum().alias("span_lt25"), pl.col("low").is_null().sum().alias("no_trades")))
        del pf
    s = pl.concat(san).sum()
    out["sanity_usable_candles"] = s.to_dicts()[0]
    C.save("premise_counts.json", out)
    return out


# ====================================================================== (e) pilot SE (outside the test window)
def pilot() -> dict:
    """Taker slip on the partial 2026-12-29 day (00:00-06:00 UTC; outside the test window), crypto perps classed by the
    tier rule with 12-28 turnover / rank: SD of symbol means -> the symbol-cluster SE for a part; the day component is
    taken as equal (SE x sqrt 2) for the MDE."""
    f = C.C3 / "pilot_2026-12-29.parquet"
    turn = pl.read_parquet(M.TURN)
    inst = M.instruments()
    types = dict(inst.group_by("symbol").agg(pl.col("symbol_type").last()).iter_rows())
    prev = turn.filter(pl.col("day") == "2026-12-28").select("symbol", "rank", "turnover_ok")
    d = pl.read_parquet(f)
    res = {}
    rows = []
    for sym, g in d.group_by("symbol"):
        sym = sym[0]
        if types.get(sym) != "":
            continue
        g = g.sort("ms")
        p = prev.filter(pl.col("symbol") == sym)
        if p.height == 0 or p["turnover_ok"][0] is None:
            continue
        ms_ = g["ms"].to_numpy()
        mid = g["mid"].to_numpy()
        sp = g["spread_bps"].cast(pl.Float64).to_numpy()
        da, db = g["da25"].cast(pl.Float64).to_numpy(), g["db25"].cast(pl.Float64).to_numpy()
        dec = np.flatnonzero(((ms_ + C.S3) % (C.GRID_C * C.S3) == 0)[:-1] & (np.diff(ms_) == C.S3))
        if len(dec) == 0:
            continue
        tier = C.tier_for(p["rank"][0], p["turnover_ok"][0], sp[dec])
        caps = np.array([t["cap"] for t in C.TIERS] + [50.0])
        q = caps[tier]
        sb = C.taker_slip(mid[dec], mid[dec + 1], sp[dec + 1], C.walk_bp(1.0, da[dec + 1]) * q, 1)
        ss = C.taker_slip(mid[dec], mid[dec + 1], sp[dec + 1], C.walk_bp(1.0, db[dec + 1]) * q, -1)
        for k in range(len(dec)):
            rows.append((sym, int(tier[k]), 0.5 * (sb[k] + ss[k])))
    P = pl.DataFrame(rows, schema=["symbol", "tier", "slip"], orient="row").drop_nans()
    for tcode, name in enumerate(C.TIER_NAMES):
        g = P.filter(pl.col("tier") == tcode).group_by("symbol").agg(pl.col("slip").mean())
        if g.height < 3:
            res[name] = {"symbols": g.height}
            continue
        sd = float(g["slip"].std())
        se_sym = sd / np.sqrt(g.height)
        res[name] = {"symbols": g.height, "sd_symbol_means": sd, "se_part_symbol": se_sym, "se_part_assumed": se_sym * np.sqrt(2),
                     "mde_one_sided_5pct_80pct": 2.49 * se_sym * np.sqrt(2)}
    C.save("premise_pilot.json", res)
    return res


if __name__ == "__main__":
    fn = {"comparators": comparators, "proxy": proxy, "counts": counts, "pilot": pilot}[sys.argv[1]]
    print(json.dumps(C.jsonable(fn()), indent=1)[:6000])
