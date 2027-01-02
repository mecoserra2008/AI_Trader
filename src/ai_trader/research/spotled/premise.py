"""D-SPOTLED-P (IDEATION-27 2027-01-02f section 7 row 9): do the collectors DIR-SPOTLED-F needs exist and accrue, in which
date units, with what coverage on Part A / B (2026-11-08 .. 2026-12-31)? Levels and counts only: no next-day return, no
continuation c and no spot-led / perp-led contrast is computed (the registered statistic's outcome is never touched).

Inputs: lake flow_1m venue=bybit category=spot / linear (the collector's exact 1-minute rollup of flow_3s), flow_3s (recency
only), bars venue=bybit price_type=mark / index freq=1h (the spec's perp premium leg log(mark / index)). Realistic power of
the forward read (2027-01-04 .. 06-30, or 2027-02-01 .. 07-31) from planted worlds on the observed coin / day design with
Student-t(5) returns and a common factor, lines = widest of the within-coin-x-week label swap and the day-block bootstrap,
then DCHK22's 0.5 haircut. Outputs: data/research/tiershr/spotled/premise.json only.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.spotled.premise
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "tiershr" / "spotled"
LAKE = ROOT / "data" / "lake"
SEED = 20270102
HAIRCUT = 0.5
A0, A1 = pd.Timestamp("2026-11-08"), pd.Timestamp("2026-12-05")     # Part A
B0, B1 = pd.Timestamp("2026-12-06"), pd.Timestamp("2027-01-01")     # Part B (spec; the rollup ends 2026-12-31 07:40 UTC)
COV = 0.9


def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/lake" in s or "/data/raw" in s or "/data/research/tiershr/" not in s + "/":
        raise PermissionError(f"refusing to write {p}")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute("SET threads=1; SET memory_limit='450MB'; SET TimeZone='UTC'")
    return c


def daily(c, cat: str) -> pd.DataFrame:
    """Per symbol x UTC day: net taker notional, gross notional, mean book_cov, minutes, share of minutes with book_cov >= 0.9,
    the last close and mid (levels)."""
    g = (LAKE / "flow_1m" / "venue=bybit" / f"category={cat}" / "*" / "*.parquet").as_posix()
    q = f"""SELECT symbol, CAST(date_trunc('day', event_ts) AS DATE) AS day, count(*) AS minutes,
              sum(buy_notional - sell_notional) AS net, sum(buy_notional + sell_notional) AS gross,
              avg(book_cov) AS cov_mean, avg(CASE WHEN book_cov >= {COV} THEN 1.0 ELSE 0.0 END) AS cov_share,
              arg_max(close, event_ts) AS close, arg_max(mid, event_ts) AS mid, min(event_ts) AS t0, max(event_ts) AS t1
            FROM read_parquet('{g}') GROUP BY 1, 2 ORDER BY 1, 2"""
    d = c.execute(q).df()
    d["day"] = pd.to_datetime(d["day"])
    return d


def units(c) -> dict:
    """Storage type of event_ts in the parquet files (raw, no session conversion) and a spot-check against the partition date."""
    g = (LAKE / "flow_1m" / "venue=bybit" / "category=spot" / "date=2026-12-30" / "*.parquet").as_posix()
    r = c.execute(f"SELECT min(epoch_ms(event_ts)), max(epoch_ms(event_ts)), any_value(typeof(event_ts)) FROM read_parquet('{g}')").fetchone()
    import pyarrow.parquet as pq
    f = sorted(Path(g.rsplit("/", 1)[0]).glob("*.parquet"))[0]
    t = pq.read_schema(f).field("event_ts").type
    lo, hi = pd.Timestamp(r[0], unit="ms", tz="UTC"), pd.Timestamp(r[1], unit="ms", tz="UTC")
    return {"arrow_type": str(t), "duckdb_type": r[2], "min_utc": str(lo), "max_utc": str(hi),
            "matches_partition": bool(lo.date() == hi.date() == pd.Timestamp("2026-12-30").date())}


def recency(c) -> dict:
    out = {}
    for cat in ("spot", "linear"):
        g = (LAKE / "flow_3s" / "venue=bybit" / f"category={cat}" / "date=202*" / "*.parquet").as_posix()
        r = c.execute(f"""SELECT CAST(date AS VARCHAR), count(DISTINCT symbol), min(event_ts), max(event_ts)
                          FROM read_parquet('{g}', hive_partitioning=1) WHERE date >= DATE '2026-12-29' GROUP BY 1 ORDER BY 1""").fetchall()
        out[f"flow_3s_{cat}"] = [[a, n, str(b), str(e)] for a, n, b, e in r]
    return out


def premium_legs(c, coins: list[str]) -> dict:
    out = {}
    for pt in ("mark", "index"):
        for y in (2026, 2027):
            g = (LAKE / "bars" / "venue=bybit" / f"price_type={pt}" / "freq=1h" / f"year={y}" / "*.parquet").as_posix()
            r = c.execute(f"SELECT symbol, min(event_ts), max(event_ts), count(*) FROM read_parquet('{g}') GROUP BY 1").fetchall()
            out[f"{pt}_{y}"] = {s: [str(a), str(b), n] for s, a, b, n in r if s in coins}
            out[f"{pt}_{y}_n_symbols"] = len(r)
    out["coins_with_mark_and_index_2027"] = sorted(set(out["mark_2027"]) & set(out["index_2027"]))
    out["coins_with_mark_2027"] = sorted(out["mark_2027"])
    return out


def power(n_coins: int, n_days: int, f_spot: float, f_perp: float, rho: float, rng, effects=(0.0, 0.10, 0.20, 0.30),
          worlds: int = 400, reps: int = 300, block: int = 7) -> dict:
    """Planted worlds: vol-standardised next-day returns = sqrt(rho) f_t + sqrt(1 - rho) e_it, Student-t(5) scaled to unit
    variance; a coin-day is spot-led with prob f_spot, perp-led with prob f_perp; c = u + effect / 2 on spot-led days and
    u - effect / 2 on perp-led days (u the signed next-day return, independent of the label). Lines: (i) labels swapped at
    random within coin x week (7-day blocks), (ii) day-block bootstrap (blocks of `block` days over all coins, centred);
    supports iff D > the widest q95."""
    def t5(shape):
        return rng.standard_t(5, shape) / math.sqrt(5 / 3)
    out = {}
    wk = np.arange(n_days) // 7
    for eff in effects:
        sup = 0
        for _ in range(worlds):
            u = math.sqrt(rho) * t5((n_days, 1)) + math.sqrt(1 - rho) * t5((n_days, n_coins))
            lab = rng.choice(3, size=(n_days, n_coins), p=[f_spot, f_perp, 1 - f_spot - f_perp])
            cc = u + np.where(lab == 0, eff / 2, np.where(lab == 1, -eff / 2, 0.0))
            sp, pp = lab == 0, lab == 1
            D = cc[sp].mean() - cc[pp].mean()
            # (i) swaps within coin x week
            nul1 = np.empty(reps)
            for r in range(reps):
                key = rng.random((n_days, n_coins)) + wk[:, None] * 10.0      # sorts stay inside each coin x week block
                L2 = np.take_along_axis(lab, np.argsort(key, axis=0), axis=0)
                nul1[r] = cc[L2 == 0].mean() - cc[L2 == 1].mean()
            # (ii) day-block bootstrap, centred
            nb = int(math.ceil(n_days / block))
            nul2 = np.empty(reps)
            for r in range(reps):
                st = rng.integers(0, n_days - block + 1, nb)
                ix = (st[:, None] + np.arange(block)[None, :]).ravel()[:n_days]
                cs, ls = cc[ix], lab[ix]
                nul2[r] = cs[ls == 0].mean() - cs[ls == 1].mean() - D
            hi = max(np.quantile(nul1, 0.95), np.quantile(nul2, 0.95))
            sup += D > hi
        out[f"{eff:.2f}"] = {"raw": sup / worlds, "x05": HAIRCUT * sup / worlds}
    return out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    c = con()
    res = {"programme": "SPOTLED", "id": "D-SPOTLED-P", "seed": SEED, "outcome_computed": False}
    res["units"] = units(c)
    log("units", res["units"])
    S, L = daily(c, "spot"), daily(c, "linear")
    coins = sorted(S["symbol"].unique())
    res["spot_symbols"] = coins
    res["linear_symbols_n"] = int(L["symbol"].nunique())
    both = sorted(set(coins) & set(L["symbol"].unique()))
    res["coins_both_legs"] = both
    res["coins_spot_only"] = sorted(set(coins) - set(both))
    res["flow_1m_span"] = {"spot": [str(S["t0"].min()), str(S["t1"].max())], "linear": [str(L["t0"].min()), str(L["t1"].max())]}
    res["recency"] = recency(c)
    res["premium"] = premium_legs(c, coins)
    log("premium legs", res["premium"]["coins_with_mark_and_index_2027"])
    M = S.merge(L, on=["symbol", "day"], suffixes=("_s", "_p"))
    M["full"] = (M["minutes_s"] >= 1380) & (M["minutes_p"] >= 1380)
    M["ok"] = M["full"] & (M["cov_mean_s"] >= COV) & (M["cov_mean_p"] >= COV)
    M["share"] = M["net_s"].abs() / (M["net_s"].abs() + M["net_p"].abs())
    M["gross_share"] = M["gross_s"] / (M["gross_s"] + M["gross_p"])
    M["part"] = np.where((M["day"] >= A0) & (M["day"] <= A1), "A", np.where((M["day"] >= B0) & (M["day"] <= B1), "B", "-"))
    per = {}
    for s, g in M.groupby("symbol"):
        per[s] = {"days_both": int(len(g)), "days_full": int(g["full"].sum()), "days_ok_cov09": int(g["ok"].sum()),
                  "days_ok_A": int((g["ok"] & (g["part"] == "A")).sum()), "days_ok_B": int((g["ok"] & (g["part"] == "B")).sum()),
                  "spot_share_net_median": float(g.loc[g["ok"], "share"].median()) if g["ok"].any() else None,
                  "spot_gross_share_median": float(g.loc[g["ok"], "gross_share"].median()) if g["ok"].any() else None,
                  "spot_cov_mean": float(g["cov_mean_s"].mean()), "perp_cov_mean": float(g["cov_mean_p"].mean()),
                  "mark_2027": s in res["premium"]["mark_2027"], "index_2027": s in res["premium"]["index_2027"]}
    res["per_coin"] = per
    ok = M[M["ok"]]
    res["totals"] = {"coin_days_both": int(len(M)), "coin_days_ok": int(len(ok)), "coins_ge_40_ok_days": int(sum(v["days_ok_cov09"] >= 40 for v in per.values())),
                     "days_per_coin_median": float(np.median([v["days_ok_cov09"] for v in per.values()]))}
    # label frequencies for the power step: the spec's label needs only same-day signs and levels (sign(NS) = sign(r), share
    # vs its trailing 30-day median); the premium clause is set to 'did not rise' / 'rose' with probability 1/2 (no premium
    # leg exists for 17 of the 20 coins, see premium)
    fr = []
    for s, g in ok.sort_values("day").groupby("symbol"):
        g = g.copy()
        g["r"] = np.log(g["close_p"]).diff()
        g["med"] = g["share"].rolling(30, min_periods=10).median().shift(1)
        g = g.dropna(subset=["r", "med"])
        if len(g) < 10:
            continue
        spot = (np.sign(g["net_s"]) == np.sign(g["r"])) & (g["share"] > g["med"])
        perp = (np.sign(g["net_p"]) == np.sign(g["r"])) & (g["share"] < g["med"])
        fr.append({"symbol": s, "n": len(g), "spot_pre": float(spot.mean()), "perp_pre": float(perp.mean())})
    F = pd.DataFrame(fr)
    f_spot, f_perp = float(F["spot_pre"].mean() / 2), float(F["perp_pre"].mean() / 2)
    res["label_freq"] = {"n_coins": len(F), "spot_before_premium_clause": float(F["spot_pre"].mean()),
                         "perp_before_premium_clause": float(F["perp_pre"].mean()), "f_spot_used": f_spot, "f_perp_used": f_perp,
                         "note": "same-day signs and share levels only; the premium clause halves each (assumption)"}
    # cross-coin correlation of same-day perp log returns (vol-standardised per coin), the factor loading of the power worlds
    R = ok.assign(r=ok.sort_values("day").groupby("symbol")["close_p"].transform(lambda x: np.log(x).diff())).pivot(index="day", columns="symbol", values="r")
    Z = (R - R.mean()) / R.std()
    Cm = Z.corr(min_periods=20).to_numpy()
    rho = float(np.nanmean(Cm[np.triu_indices_from(Cm, 1)]))
    res["rho_same_day"] = rho
    log("power", len(both), f_spot, f_perp, rho)
    res["power"] = {}
    up = float(np.median([v["days_full"] / max(v["days_both"], 1) for v in per.values()]))
    res["uptime_full_days"] = up
    nd_up = int(round(178 * up))
    for name, nc, nd in (("coins_18_both_legs", len(both), 178), ("coins_18_at_observed_uptime", len(both), nd_up),
                         ("coins_3_with_index", 3, nd_up), ("coins_14_with_mark", 14, nd_up)):
        nc = max(nc, 1)
        res["power"][name] = {"n_coins": nc, "n_days": nd, "by_effect_sd": power(nc, nd, f_spot, f_perp, rho, rng, effects=(0.0, 0.05, 0.10, 0.20),
                                                                                 worlds=200, reps=200)}
        log(name, res["power"][name])
    res["checks"] = {
        "spot_collector_20": len(coins) == 20,
        "both_legs_ge_18": len(both) >= 18,
        "flow_3s_accruing_2027": any(r[0] == "2027-01-02" for r in res["recency"]["flow_3s_spot"]),
        "units_ms_utc": res["units"]["matches_partition"],
        "premium_leg_all_coins": len(res["premium"]["coins_with_mark_and_index_2027"]) >= len(both),
    }
    res["all_pass"] = all(res["checks"].values())
    res["secs"] = round(time.time() - t0)
    p = guard(OUT / "premise.json")
    p.write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
    log("done", res["checks"], res["secs"])


if __name__ == "__main__":
    main()
