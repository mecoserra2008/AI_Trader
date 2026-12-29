"""AUD-ER-MEAS: the WS16 spec A (zoo_ew) and spec B (tsmom_30d) unconstrained stream on universe L over the whole lake
history, each closed trade priced twice: with the engine's cost inputs (trend_sleeves.net_r, the live function) and with
the measured costs (common.r_measured). Delta = measured - engine, per trade.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name pktaud_er --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.pktaud.ermeas trades [pilot]
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.pktaud.ermeas test

`trades` writes data/research/pktaud/er_trades.parquet (or er_pilot.parquet for the three pilot symbols outside L): trade
fields, tier, override and both R values. Counting trades is a mechanics count; `test` computes the registered statistic
and refuses to run before the premise passed (RB-1) or on the pilot file.
"""

from __future__ import annotations

import gc
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.pktaud import common as C


def daily_tiers() -> pl.DataFrame:
    """Per (symbol, UTC day d): the tier from day d - 1's 1d turnover ranked among the lake's Bybit symbols with a 1d bar
    that day (point in time: known_ts <= AS_OF; the bar of d - 1 closes at the start of d)."""
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", C.AS_OF, filters={"venue": "bybit", "price_type": "last", "freq": "1d"}).select("symbol", "event_ts", "turnover")
    b = b.with_columns((pl.col("event_ts").dt.epoch("ms") // C.DAY).alias("d0")).unique(["symbol", "d0"], keep="last")
    b = b.with_columns(pl.col("turnover").rank("ordinal", descending=True).over("d0").alias("rank"), (pl.col("d0") + 1).alias("day"))
    return b.select("symbol", "day", "rank", "turnover")


def overrides() -> dict:
    """Per symbol and month 'YYYY-MM': COSTAUD's mean two-sided taker slip (meas/full/taker 'slip'), kept where > 5 bp. A
    trade exiting in month m uses month m - 1's value (the trailing month)."""
    import glob
    from pathlib import Path

    out = {}
    for f in glob.glob(str(C.ROOT / "data" / "research" / "costaud" / "meas" / "full" / "taker" / "*.parquet")):
        sym = Path(f).stem
        d = pl.read_parquet(f, columns=["t", "tier", "slip"]).filter((pl.col("tier") >= 0) & pl.col("slip").is_not_nan() & pl.col("slip").is_not_null())
        if d.height == 0:
            continue
        d = d.with_columns(pl.from_epoch("t", time_unit="ms").dt.strftime("%Y-%m").alias("m")).group_by("m").agg(pl.col("slip").mean().alias("s"))
        for m, s in d.iter_rows():
            if s is not None and np.isfinite(s) and s > C.OVERRIDE_MIN_BP:
                out.setdefault(sym, {})[m] = float(s)
    return out


def _prev_month(t_ms: int) -> str:
    t = datetime.fromtimestamp(t_ms / 1000, UTC)
    y, m = (t.year, t.month - 1) if t.month > 1 else (t.year - 1, 12)
    return f"{y:04d}-{m:02d}"


def symbol_trades(sym: str) -> list[dict]:
    """Closed trades of both specs on one symbol over the whole lake history (walk from the first warm close)."""
    from ai_trader.agent import trend_sleeves as TS

    sg = TS.symbol_signals(sym, C.AS_OF)
    if not sg.warm:
        return []
    p = TS._path_from_bars(TS._lake().bars(sym, "1h", C.AS_OF))
    out = []
    for name, spec in TS.SLEEVES.items():
        w = TS.walk(sg.close_ms, sg.close, sg.s[spec.signal], sg.sigma4, p, start_ms=None, peg=None)
        for tr in w["trades"]:
            out.append({"symbol": sym, "sleeve": name, "spec": spec.spec, "side": int(tr["side"]), "entry_ms": int(tr["entry_ms"]), "exit_ms": int(tr["exit_ms"]),
                        "entry": float(tr["entry"]), "stop": float(tr["stop"]), "exit": float(tr["exit"]), "why": tr["why"], "gap": bool(tr["gap"])})
    TS._SIG.clear()
    TS._PATH.clear()
    return out


def trades(symbols, name: str) -> pl.DataFrame:
    tiers = daily_tiers()
    ov = overrides()
    rows = []
    for sym in symbols:
        try:
            rows += symbol_trades(sym)
        except Exception as e:  # reported, never silently dropped
            C.log(sym, "failed", type(e).__name__, str(e)[:200])
            rows.append({"symbol": sym, "sleeve": "ERROR", "spec": "", "side": 0, "entry_ms": 0, "exit_ms": 0, "entry": float("nan"), "stop": float("nan"),
                         "exit": float("nan"), "why": str(e)[:200], "gap": False})
        gc.collect()
        C.log(sym, len(rows))
    d = pl.DataFrame(rows).filter(pl.col("sleeve") != "ERROR")
    d = d.with_columns((pl.col("entry_ms") // C.DAY).alias("day"))
    d = d.join(tiers, on=["symbol", "day"], how="left")
    tier = [C.tier_from(r, t) for r, t in zip(d["rank"].to_list(), d["turnover"].to_list(), strict=True)]
    d = d.with_columns(pl.Series("tier_raw", tier, dtype=pl.String))
    d = d.with_columns(pl.col("tier_raw").fill_null("illiquid").alias("tier"))
    o = [ov.get(s, {}).get(_prev_month(x)) for s, x in zip(d["symbol"].to_list(), d["exit_ms"].to_list(), strict=True)]
    d = d.with_columns(pl.Series("override", o, dtype=pl.Float64))
    d = d.with_columns(pl.when(pl.col("entry_ms") < C.ms(C.CUT)).then(pl.lit("IS")).otherwise(pl.lit("HO")).alias("seg"),
                       (pl.col("entry_ms") // C.WEEK).alias("week"))
    d.write_parquet(C.guard(C.OUT / name))      # trade fields, tier and override only: no R value is computed here
    return d


def price(d: pl.DataFrame) -> pl.DataFrame:
    """Both R values per trade and Delta = measured - engine. R_live = the live trend_sleeves.net_r (checked equal to
    R_engine on every trade)."""
    from ai_trader.agent import trend_sleeves as TS

    live = [float(TS.net_r(s, e, st, x, "peg")) for s, e, st, x in zip(d["side"], d["entry"], d["stop"], d["exit"], strict=True)]
    reng = [C.r_engine(s, e, st, x) for s, e, st, x in zip(d["side"], d["entry"], d["stop"], d["exit"], strict=True)]
    rmea = [C.r_measured(s, e, st, x, w, t, ovr) for s, e, st, x, w, t, ovr in
            zip(d["side"], d["entry"], d["stop"], d["exit"], d["why"], d["tier"], d["override"], strict=True)]
    d = d.with_columns(pl.Series("R_live", live), pl.Series("R_engine", reng), pl.Series("R_meas", rmea))
    return d.with_columns((pl.col("R_meas") - pl.col("R_engine")).alias("delta"))


def test() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("RB-1: premise.json all_pass is not true; AUD-ER-MEAS refuses to run")
    d = pl.read_parquet(C.OUT / "er_trades.parquet")
    d = price(d)
    if float((d["R_live"] - d["R_engine"]).abs().max()) > 1e-12:
        raise SystemExit("R_engine differs from the live trend_sleeves.net_r")
    if set(d["symbol"].unique().to_list()) & set(C.PILOT_SYMBOLS):
        raise SystemExit("pilot symbols in the test file")
    exp = pr["counts"]["er"]["by_spec_seg"]
    got = {f"{s}|{g}": int(d.filter((pl.col("spec") == s) & (pl.col("seg") == g)).height) for s in ("A", "B") for g in ("IS", "HO")}
    if got != exp:
        raise SystemExit(f"RB-1: trade counts {got} differ from the premise's {exp}")
    res: dict = {"cells": {}, "margin": C.ER_MARGIN}
    for s in ("A", "B"):
        for g in ("IS", "HO"):
            x = d.filter((pl.col("spec") == s) & (pl.col("seg") == g))
            t = C.tost(x["delta"].to_numpy(), x["week"].to_numpy(), C.ER_MARGIN, seed=C.SEED + (0 if s == "A" else 10) + (0 if g == "IS" else 1))
            t["mean_R_engine"] = float(x["R_engine"].mean())
            t["mean_R_meas"] = float(x["R_meas"].mean())
            t["by_tier"] = {k: {"n": int(v.height), "mean_delta": float(v["delta"].mean())} for (k,), v in x.group_by("tier")}
            t["by_exit"] = {k: {"n": int(v.height), "mean_delta": float(v["delta"].mean())} for (k,), v in x.group_by("why")}
            t["n_override"] = int(x["override"].is_not_null().sum())
            t["max_abs_delta"] = float(x["delta"].abs().max())
            res["cells"][f"{s}|{g}"] = t
    ps = [res["cells"][k]["p"] for k in res["cells"]]
    pa = [res["cells"][k]["p_analytic"] for k in res["cells"]]
    passed = all(res["cells"][k]["pass"] for k in res["cells"])
    failed = any(res["cells"][k]["fail"] for k in res["cells"])
    res["decisive_p"], res["decisive_p_analytic"] = max(ps), max(pa)
    seg = {}
    for g in ("IS", "HO"):
        ok = all(res["cells"][f"{s}|{g}"]["pass"] for s in ("A", "B"))
        bad = any(res["cells"][f"{s}|{g}"]["fail"] for s in ("A", "B"))
        seg[g] = "supports" if ok else "contradicts" if bad else "inconclusive"
    res["segments"] = seg
    res["verdict"] = "supports" if passed else "contradicts" if failed else "inconclusive"
    res["pass"], res["fail"] = passed, failed
    # reported: what the measured costs do to the documented expectation (PRIOR_NET_R 0.10, the live minimum 0.10)
    res["prior_net_r_shift"] = {s: float(d.filter(pl.col("spec") == s)["delta"].mean()) for s in ("A", "B")}
    res["stop_share"] = {s: float((d.filter(pl.col("spec") == s)["why"] == "stop").mean()) for s in ("A", "B")}
    C.save("res_er.json", res)
    return res


def main(argv: list[str]) -> None:
    from ai_trader.agent import trend_sleeves as TS

    if argv[0] == "trades":
        if len(argv) > 1 and argv[1] == "pilot":
            trades(C.PILOT_SYMBOLS, "er_pilot.parquet")
        else:
            trades(TS.UNIVERSE_L, "er_trades.parquet")
    elif argv[0] == "test":
        import json

        print(json.dumps(C.jsonable(test()), indent=1)[:4000])


if __name__ == "__main__":
    main(sys.argv[1:])
