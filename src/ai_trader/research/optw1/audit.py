"""OPTW1 step 0: options data audit (coverage counts only, no strategy statistic).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw1.audit   -> data/research/optw1/audit.json

What it counts:
  A. BTC option prints (data/research/options/btc_YYYY-MM.parquet, hourly per-instrument aggregates of every Deribit print,
     block / combo excluded) and the OPX every-print files (data/research/opx/raw/opt) per year: rows, trades, instruments,
     expiries, strikes.
  B. Per day: is there a printable ATM straddle (both legs at one strike within 3 % of the index, 08:00 or 09:00 hour) for
     the next-day expiry (1d), the next Friday weekly (7d, Fridays only) and the expiry nearest 30 days?
  C. Far-OTM sparsity: on Fridays, the 7d expiry's printed strikes by |delta| bucket (Black-76 at the print IV), share of
     Fridays with >= 1 printed strike in the bucket in the 08:00-09:59 window and over the whole UTC day.
  D. Term structure from prints: distinct expiries with an ATM print (|ln K/S| < 3 %) per day.
  E. SVI fits (alt_series deribit_svi): days per coin-year, missing days, one-day reversals of log ATM / RR25 / BF25
     (fit-noise flags), and the level gaps SVI 7d ATM vs the printed 7d ATM IV (BTC) and SVI 30d ATM vs DVOL.
  F. DVOL (alt_series deribit dvol_close): hourly coverage per coin-year.
  G. Execution inputs for the hedge: Bybit 5m bars, Binance USD-M 1m klines, Bybit flow_3s (L2-derived) coverage.
Research only; no network; never SPY.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[4]
OPT = ROOT / "data" / "research" / "options"
OPX = ROOT / "data" / "research" / "opx" / "raw" / "opt"
OUT = ROOT / "data" / "research" / "optw1"
LAKE = ROOT / "data" / "lake"
DBUCK = ((0.40, 0.60, "atm"), (0.20, 0.40, "d20_40"), (0.10, 0.20, "d10_20"), (0.05, 0.10, "d05_10"), (0.0, 0.05, "d00_05"))


def ncdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def call_delta(S: float, K: float, iv: float, T: float) -> float:
    if iv <= 0 or T <= 0:
        return float("nan")
    v = iv * math.sqrt(T)
    return ncdf((math.log(S / K) + 0.5 * v * v) / v)


def month_files() -> list[Path]:
    return sorted(OPT.glob("btc_*.parquet"))


def prints_by_year() -> dict:
    man = json.loads((OPT / "manifest.json").read_text())["months"]
    out: dict = {}
    for f in month_files():
        ym = f.stem.split("_")[1]
        y = ym[:4]
        d = pl.read_parquet(f, columns=["instrument", "expiry", "strike", "n", "volume"])
        o = out.setdefault(y, {"months": 0, "rows": 0, "trades": 0, "instruments": set(), "expiries": set(), "volume_btc": 0.0})
        o["months"] += 1
        o["rows"] += d.height
        o["trades"] += int(man.get(ym, {}).get("trades", int(d["n"].sum())))
        o["instruments"] |= set(d["instrument"].unique().to_list())
        o["expiries"] |= set(d["expiry"].unique().to_list())
        o["volume_btc"] += float(d["volume"].sum())
    for o in out.values():
        o["instruments"] = len(o["instruments"])
        o["expiries"] = len(o["expiries"])
    return out


def day_coverage() -> dict:
    """B, C, D per day from the monthly files."""
    rows_b, rows_c, rows_d = [], [], []
    for f in month_files():
        d = pl.read_parquet(f, columns=["expiry", "strike", "cp", "n", "last_iv", "last_index", "hour"])
        d = d.with_columns(pl.col("hour").dt.date().alias("day"), pl.col("hour").dt.hour().alias("hh"))
        for day, g in d.group_by("day"):
            day = day[0]
            S = float(g.filter(pl.col("hh") <= 9)["last_index"].median() or g["last_index"].median())
            exps = sorted(e for e in g["expiry"].unique().to_list() if e > day)
            # D: expiries with an ATM print in the day
            atm = g.filter((pl.col("strike") / S).log().abs() < 0.03)
            rows_d.append({"day": day, "n_exp_atm": atm["expiry"].n_unique(), "n_exp_any": len(exps)})
            win = g.filter(pl.col("hh").is_in([8, 9]))

            def straddle_ok(e: date) -> bool:
                for hh in (8, 9):
                    w = win.filter((pl.col("expiry") == e) & (pl.col("hh") == hh))
                    k = w.group_by("strike").agg(pl.col("cp").n_unique().alias("k")).filter(pl.col("k") == 2)["strike"].to_numpy()
                    if len(k) and np.min(np.abs(np.log(k / S))) <= 0.03:
                        return True
                return False

            e1 = day + timedelta(days=1)
            r = {"day": day, "d1_listed": e1 in exps, "d1_ok": (e1 in exps) and straddle_ok(e1)}
            e30 = min(exps, key=lambda e: abs((e - day).days - 30)) if exps else None
            r["d30_ok"] = bool(e30 is not None and abs((e30 - day).days - 30) <= 7 and straddle_ok(e30))
            if day.weekday() == 4:
                e7 = day + timedelta(days=7)
                r["d7_listed"] = e7 in exps
                r["d7_ok"] = (e7 in exps) and straddle_ok(e7)
                g7 = g.filter((pl.col("expiry") == e7) & (pl.col("last_iv") > 0))
                cc = {}
                for lab_win, gg in (("win", g7.filter(pl.col("hh").is_in([8, 9]))), ("day", g7)):
                    ks = gg.select("strike", "cp", "last_iv").to_dicts()
                    dl = [abs(call_delta(S, x["strike"], x["last_iv"] / 100, 7 / 365) - (0.0 if x["cp"] == "C" else 1.0)) for x in ks]
                    for lo, hi, nm in DBUCK:
                        cc[f"{lab_win}_{nm}"] = int(sum(1 for v in dl if lo <= v < hi or (nm == "atm" and hi == 0.60 and v == 0.60)))
                rows_c.append({"day": day, **cc})
            rows_b.append(r)
    b = pl.DataFrame(rows_b).sort("day")
    c = pl.DataFrame(rows_c).sort("day")
    dd = pl.DataFrame(rows_d).sort("day")
    out = {"B": {}, "C": {}, "D": {}}
    b = b.with_columns(pl.col("day").dt.year().alias("y"))
    for y, g in b.group_by("y", maintain_order=True):
        y = int(y[0])
        fr = g.filter(pl.col("day").dt.weekday() == 5)
        out["B"][y] = {"days": g.height, "d1_listed": int(g["d1_listed"].sum()), "d1_ok": int(g["d1_ok"].sum()),
                       "d30_ok": int(g["d30_ok"].sum()), "fridays": fr.height,
                       "d7_ok": int(fr["d7_ok"].fill_null(False).sum())}
    c = c.with_columns(pl.col("day").dt.year().alias("y"))
    for y, g in c.group_by("y", maintain_order=True):
        y = int(y[0])
        out["C"][y] = {"fridays": g.height}
        for _, _, nm in DBUCK:
            for w in ("win", "day"):
                out["C"][y][f"share_{w}_{nm}"] = float((g[f"{w}_{nm}"] > 0).mean())
                out["C"][y][f"mean_{w}_{nm}"] = float(g[f"{w}_{nm}"].mean())
    dd = dd.with_columns(pl.col("day").dt.year().alias("y"))
    for y, g in dd.group_by("y", maintain_order=True):
        out["D"][int(y[0])] = {"median_exp_atm": float(g["n_exp_atm"].median()), "p10_exp_atm": float(g["n_exp_atm"].quantile(0.1)),
                               "median_exp_listed_traded": float(g["n_exp_any"].median())}
    out["last_day"] = str(b["day"].max())
    return out


def opx_summary() -> dict:
    fs = sorted(OPX.glob("*.parquet"))
    if not fs:
        return {}
    n, cur = 0, set()
    for f in fs:
        d = pl.read_parquet(f, columns=["instrument"])
        n += d.height
        cur |= set(d["instrument"].str.slice(0, 3).unique().to_list())
    return {"files": len(fs), "first": fs[0].stem, "last": fs[-1].stem, "prints": n, "currencies": sorted(cur)}


def svi_audit() -> dict:
    c = duckdb.connect()
    c.sql("SET memory_limit='500MB'")
    q = (f"select entity, series_id, event_ts::date d, value from read_parquet('{LAKE.as_posix()}/alt_series/source=deribit_svi/**/*.parquet', "
         "hive_partitioning=true)")
    a = pl.from_arrow(c.sql(q).arrow())
    w = a.pivot(on="series_id", index=["entity", "d"], values="value", aggregate_function="last").sort("entity", "d")
    out = {}
    for coin in ("BTC", "ETH"):
        g = w.filter(pl.col("entity") == coin).sort("d")
        days = g["d"].to_list()
        full = pl.date_range(days[0], days[-1], "1d", eager=True)
        miss = sorted(set(full.to_list()) - set(days))
        o = {"first": str(days[0]), "last": str(days[-1]), "days": len(days), "missing_days": len(miss),
             "missing_examples": [str(x) for x in miss[:10]], "per_year": {}}
        for col in ("iv_atm_7", "iv_atm_30", "iv_rr25_7", "iv_rr25_30", "iv_bf25_7", "iv_bf25_30", "iv_atm_90", "iv_rr25_90"):
            x = g[col].to_numpy().astype(float)
            if col.startswith("iv_atm"):
                lx = np.log(np.maximum(x, 1e-6))
                dd = np.diff(lx)
                thr = 0.20
            else:
                dd = np.diff(x)
                thr = 0.05
            rev = (np.abs(dd[:-1]) > thr) & (np.abs(dd[1:]) > thr) & (np.sign(dd[:-1]) != np.sign(dd[1:]))
            o[f"reversals_{col}"] = int(rev.sum())
            o[f"reversal_days_{col}"] = [str(days[i + 1]) for i in np.flatnonzero(rev)[:8]]
            o[f"null_{col}"] = int(np.sum(~np.isfinite(x)))
        g = g.with_columns(pl.col("d").dt.year().alias("y"))
        for y, gg in g.group_by("y", maintain_order=True):
            o["per_year"][int(y[0])] = {"days": gg.height, "atm7_mean": float(gg["iv_atm_7"].mean()), "atm30_mean": float(gg["iv_atm_30"].mean()),
                                        "rr25_30_mean": float(gg["iv_rr25_30"].mean()), "rr25_30_sd": float(gg["iv_rr25_30"].std()),
                                        "ts_30_7_mean": float(gg["iv_ts_slope_30_7"].mean())}
        out[coin] = o
    # ETH - BTC 30d log ratio availability and DVOL
    q = (f"select entity, event_ts, value from read_parquet('{LAKE.as_posix()}/alt_series/source=deribit/**/*.parquet', hive_partitioning=true) "
         "where series_id = 'dvol_close'")
    dv = pl.from_arrow(c.sql(q).arrow())
    dvo = {}
    for coin in ("BTC", "ETH"):
        g = dv.filter(pl.col("entity") == coin).sort("event_ts")
        ts = g["event_ts"].dt.epoch("ms").to_numpy()
        gaps = np.diff(ts) / 3_600_000
        g = g.with_columns(pl.col("event_ts").dt.year().alias("y"))
        per = {int(y[0]): {"hours": gg.height, "mean": float(gg["value"].mean())} for y, gg in g.group_by("y", maintain_order=True)}
        dvo[coin] = {"first": str(g["event_ts"].min()), "last": str(g["event_ts"].max()), "rows": g.height,
                     "gaps_over_2h": int((gaps > 2).sum()), "max_gap_h": float(gaps.max()), "per_year": per}
        # SVI 30d vs DVOL at 08:00
        d8 = g.filter(pl.col("event_ts").dt.hour() == 8).select(pl.col("event_ts").dt.date().alias("d"), (pl.col("value") / 100).alias("dvol"))
        sv = w.filter(pl.col("entity") == coin).select("d", "iv_atm_30")
        j = d8.join(sv, on="d").with_columns((pl.col("iv_atm_30").log() - pl.col("dvol").log()).alias("lr"), pl.col("d").dt.year().alias("y"))
        dvo[coin]["svi30_minus_dvol_vol_pts"] = {int(y[0]): float(((gg["iv_atm_30"] - gg["dvol"]) * 100).mean())
                                                 for y, gg in j.group_by("y", maintain_order=True)}
        dvo[coin]["log_svi30_over_dvol_sd"] = float(j["lr"].std())
    out["DVOL"] = dvo
    return out


def svi_vs_prints() -> dict:
    """BTC: SVI iv_atm_7 at the Friday 08:00 fit vs the printed 7d ATM straddle IV (OPTX short_trades, src=prints)."""
    f = ROOT / "data" / "research" / "optx" / "short_trades.parquet"
    if not f.exists():
        return {}
    t = (pl.read_parquet(f).filter((pl.col("coin") == "BTC") & (pl.col("kind") == "straddle") & (pl.col("cost") == "base")
                                   & (pl.col("src") == "prints"))
         .select("entry", ((pl.col("iv_C") + pl.col("iv_P")) / 2).alias("iv_print")))
    c = duckdb.connect()
    q = (f"select event_ts::date entry, value from read_parquet('{LAKE.as_posix()}/alt_series/source=deribit_svi/**/*.parquet', hive_partitioning=true) "
         "where entity = 'BTC' and series_id = 'iv_atm_7'")
    s = pl.from_arrow(c.sql(q).arrow()).rename({"value": "iv_svi"})
    j = t.join(s, on="entry").with_columns(pl.col("entry").dt.year().alias("y"), ((pl.col("iv_svi") - pl.col("iv_print")) * 100).alias("gap"))
    return {"n": j.height, "gap_mean_vol_pts": float(j["gap"].mean()), "gap_sd": float(j["gap"].std()),
            "per_year": {int(y[0]): float(g["gap"].mean()) for y, g in j.group_by("y", maintain_order=True)},
            "corr_log": float(np.corrcoef(np.log(j["iv_svi"].to_numpy()), np.log(j["iv_print"].to_numpy()))[0, 1])}


def exec_inputs() -> dict:
    c = duckdb.connect()
    c.sql("SET memory_limit='500MB'")
    out = {}
    q = (f"select symbol, min(event_ts), max(event_ts), count(*) from read_parquet('{LAKE.as_posix()}/bars/venue=bybit/price_type=last/freq=5m/**/*.parquet', "
         "hive_partitioning=true) where symbol in ('BTCUSDT', 'ETHUSDT') group by 1")
    out["bybit_5m"] = {r[0]: [str(r[1]), str(r[2]), int(r[3])] for r in c.sql(q).fetchall()}
    q = (f"select symbol, min(event_ts), max(event_ts), count(*), avg(spread_bps), median(spread_bps) from read_parquet('{LAKE.as_posix()}/flow_3s/**/*.parquet', "
         "hive_partitioning=true) where symbol in ('BTCUSDT', 'ETHUSDT') group by 1")
    out["bybit_flow_3s"] = {r[0]: [str(r[1]), str(r[2]), int(r[3]), float(r[4]), float(r[5])] for r in c.sql(q).fetchall()}
    kl = ROOT / "data" / "research" / "relx" / "binance_klines_1m"
    out["binance_1m"] = {s: sorted(p.stem for p in (kl / s).glob("*.parquet")) for s in ("BTCUSDT", "ETHUSDT")}
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"generated": datetime.now(UTC).isoformat(timespec="seconds")}
    res["A_prints_by_year"] = prints_by_year()
    print("A done", flush=True)
    res["BCD"] = day_coverage()
    print("BCD done", flush=True)
    res["opx_every_print"] = opx_summary()
    res["E_svi"] = svi_audit()
    print("E done", flush=True)
    res["E_svi_vs_prints"] = svi_vs_prints()
    res["G_exec"] = exec_inputs()
    (OUT / "audit.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
