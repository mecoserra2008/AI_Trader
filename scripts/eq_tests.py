"""EQ: registered tests H-EQ-1 (US-hours perp vs index), H-EQ-2 / H-EQ-3 (weekend perp move vs Monday gap).

    .venv/Scripts/python.exe scripts/eq_tests.py fetch-yahoo      # Yahoo 1 m (11-25 .. 12-01) + 1 d bars, tradeable / marginal US names
    .venv/Scripts/python.exe scripts/eq_tests.py fetch-big360     # BiG360 daily bars (GET /companies/{id}/prices, /instruments/{id}/prices)
    .venv/Scripts/python.exe scripts/eq_tests.py run [--record]   # compute; --record appends verdict rows to hypotheses_results.jsonl

Buckets come from data/research/eq/liquidity.csv (eq_tables.py), fixed before this runs. Results ->
data/research/eq/tests/*.csv and tests/summary.json. Every result is recorded, failures included.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.request
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from eq_tables import us_session  # noqa: E402

EQ = ROOT / "data" / "research" / "eq"
T = EQ / "tests"
NY = ZoneInfo("America/New_York")
CUT = date(2026, 7, 1)
IN_DAYS = ["2026-06-10", "2026-06-17", "2026-06-24"]
CLEAN_DAYS = ["2026-11-25", "2026-11-30", "2026-12-01"]
HALF = {date(2026, 11, 27): 13, date(2026, 7, 3): 13}
API = "http://127.0.0.1:8010"


def buckets() -> pd.DataFrame:
    liq = pd.read_csv(EQ / "liquidity.csv")
    return liq[(liq["region"] == "US")]


# ------------------------------------------------------------------------------------------------ fetchers
def _get_json(url: str, headers: dict | None = None, timeout: float = 30):
    req = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def fetch_yahoo() -> None:
    liq = buckets()
    names = liq[liq["bucket"].isin(["tradeable", "marginal"])]
    out1, outd = EQ / "yahoo" / "1m", EQ / "yahoo" / "1d"
    out1.mkdir(parents=True, exist_ok=True)
    outd.mkdir(parents=True, exist_ok=True)
    p1 = int(datetime(2026, 11, 25, 14, 0, tzinfo=UTC).timestamp())
    p2 = int(datetime(2026, 12, 1, 21, 30, tzinfo=UTC).timestamp())
    q1 = int(datetime(2026, 4, 1, tzinfo=UTC).timestamp())
    for r in names.itertuples():
        tk = str(r.underlying).replace(".", "-")
        for kind, dest, url in (
            ("1m", out1 / f"{r.symbol}.parquet", f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}?interval=1m&period1={p1}&period2={p2}"),
            ("1d", outd / f"{r.symbol}.parquet", f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}?interval=1d&period1={q1}&period2={p2}"),
        ):
            if dest.exists():
                continue
            try:
                d = _get_json(url)["chart"]["result"][0]
                q = d["indicators"]["quote"][0]
                df = pd.DataFrame({"t": np.array(d["timestamp"], dtype="int64") * 1000, "o": q["open"], "h": q["high"],
                                   "l": q["low"], "c": q["close"], "v": q["volume"]})
                tmp = dest.with_suffix(".parquet.part")
                df.to_parquet(tmp, index=False)
                tmp.replace(dest)
            except Exception as e:  # noqa: BLE001
                print(f"{r.symbol} {kind}: {type(e).__name__} {e}", flush=True)
            time.sleep(0.4)
        print(f"yahoo {r.symbol}", flush=True)


def fetch_big360() -> None:
    liq = buckets()
    names = liq[liq["bucket"].isin(["tradeable", "marginal"])]
    m = pd.read_csv(EQ / "big360_map.csv", dtype=str).set_index("symbol")
    out = EQ / "big360" / "prices"
    out.mkdir(parents=True, exist_ok=True)
    for s in names["symbol"]:
        sid = m["security_id"].get(s)
        dest = out / f"{s}.json"
        if not isinstance(sid, str) or not sid or dest.exists():
            continue
        path = f"/api/v1/instruments/{sid}/prices?from=2026-04-01" if sid.startswith(("ETF:", "IDX:")) else f"/api/v1/companies/{sid}/prices?from=2026-04-01"
        try:
            obj = _get_json(API + path, headers={"Accept": "application/json"}, timeout=60)
            tmp = dest.with_suffix(".json.part")
            tmp.write_text(json.dumps(obj), encoding="utf-8")
            tmp.replace(dest)
        except Exception as e:  # noqa: BLE001
            print(f"{s}: {type(e).__name__} {e}", flush=True)
        time.sleep(0.6)
        print(f"big360 prices {s}", flush=True)


# ------------------------------------------------------------------------------------------------ H-EQ-1
def binom_greater(k: int, n: int) -> float:
    from scipy.stats import binomtest
    return float(binomtest(k, n, 0.5, alternative="greater").pvalue) if n else 1.0


def h1(tradeable: list[str]) -> dict:
    rows = []
    for seg, days in (("llm_in_sample", IN_DAYS), ("clean_holdout", CLEAN_DAYS)):
        for d in days:
            for s in tradeable:
                f = EQ / "klines" / "1m" / d / f"{s}.parquet"
                if not f.exists():
                    continue
                k = pd.read_parquet(f)
                if not len(k) or "ic" not in k:
                    continue
                k = k[(k["v"] > 0) & k["ic"].notna() & k["c"].notna()]
                k = k[us_session(k["t"]) == "regular"]
                if len(k) < 60:
                    continue
                pi = 1e4 * np.log(k["c"] / k["ic"])
                rows.append({"segment": seg, "day": d, "symbol": s, "n_min": len(k), "med_abs_bp": float(pi.abs().median()),
                             "med_bp": float(pi.median()), "p90_abs_bp": float(pi.abs().quantile(0.9)), "sd_bp": float(pi.std())})
    df = pd.DataFrame(rows)
    # Data validity (not a test choice): Bybit's index-price-kline history is rescaled retroactively after a split while
    # the last-price kline is not (SNDK 8-for-1 on 11-20 shows a constant -20,800 bp "premium" before it). A median
    # |premium| above 2,000 bp (a 22% price ratio) is a contract-size mismatch, not a premium: such symbol-sessions are
    # dropped and listed.
    df["split_artifact"] = df["med_bp"].abs() > 2000 if len(df) else []
    df.to_csv(T / "h_eq_1_symbol_sessions.csv", index=False, lineterminator="\n")
    dropped = df.loc[df["split_artifact"], ["symbol", "day"]].astype(str).agg(" ".join, axis=1).tolist() if len(df) else []
    df = df[~df["split_artifact"]] if len(df) else df
    res = {"dropped_split_artifacts": dropped}
    rng = np.random.default_rng(7)
    for seg in ("llm_in_sample", "clean_holdout"):
        x = df[df["segment"] == seg] if len(df) else df
        n = len(x)
        k = int((x["med_abs_bp"] <= 10).sum()) if n else 0
        share = k / n if n else float("nan")
        p = binom_greater(k, n)
        lo = float("nan")
        if n:
            days = x["day"].unique()
            boots = []
            for _ in range(2000):
                pick = rng.choice(days, size=len(days), replace=True)
                xb = pd.concat([x[x["day"] == d_] for d_ in pick])
                boots.append((xb["med_abs_bp"] <= 10).mean())
            lo = float(np.quantile(boots, 0.05))
            hi = float(np.quantile(boots, 0.975))
        else:
            hi = float("nan")
        res[seg] = {"n_symbol_sessions": n, "n_pass": k, "share": share, "p_binom_one_sided": p, "boot_lo95_one_sided": lo,
                    "boot_hi975": hi, "median_of_med_abs_bp": float(x["med_abs_bp"].median()) if n else None,
                    "median_of_med_signed_bp": float(x["med_bp"].median()) if n else None, "n_days": int(x["day"].nunique()) if n else 0}
    c, i = res["clean_holdout"], res["llm_in_sample"]
    if c["n_symbol_sessions"] >= 10 and c["share"] > 0.5 and c["p_binom_one_sided"] < 0.05 and c["boot_lo95_one_sided"] > 0.5 \
            and i["n_symbol_sessions"] >= 10 and i["share"] > 0.5:
        verdict = "supports"
    elif c["n_symbol_sessions"] >= 10 and c["boot_hi975"] < 0.5:
        verdict = "contradicts"
    else:
        verdict = "inconclusive"
    res["verdict"] = verdict
    return res


def index_fidelity(tradeable: list[str]) -> pd.DataFrame:
    rows = []
    for s in tradeable:
        fy = EQ / "yahoo" / "1m" / f"{s}.parquet"
        if not fy.exists():
            continue
        y = pd.read_parquet(fy).dropna(subset=["c"])
        for d in CLEAN_DAYS:
            f = EQ / "klines" / "1m" / d / f"{s}.parquet"
            if not f.exists():
                continue
            k = pd.read_parquet(f)
            if not len(k) or "ic" not in k:
                continue
            j = k.merge(y[["t", "c"]].rename(columns={"c": "yc"}), on="t")
            j = j[(us_session(j["t"]) == "regular") & j["ic"].notna()]
            if len(j) < 60:
                continue
            e = 1e4 * np.log(j["ic"] / j["yc"])
            pv = 1e4 * np.log(j["c"] / j["yc"]) if "c" in j else e * np.nan
            rows.append({"day": d, "symbol": s, "n_min": len(j), "index_vs_yahoo_med_bp": float(e.median()),
                         "index_vs_yahoo_med_abs_bp": float(e.abs().median()), "perp_vs_yahoo_med_bp": float(pv.median()),
                         "perp_vs_yahoo_med_abs_bp": float(pv.abs().median())})
    df = pd.DataFrame(rows)
    df.to_csv(T / "index_fidelity.csv", index=False, lineterminator="\n")
    return df


# ------------------------------------------------------------------------------------------------ H-EQ-2 / 3
def daily_bars(sym: str) -> tuple[pd.DataFrame, str]:
    f = EQ / "big360" / "prices" / f"{sym}.json"
    src = ""
    b = pd.DataFrame()
    if f.exists():
        obj = json.loads(f.read_text(encoding="utf-8"))
        bars = obj.get("bars") or []
        if bars:
            b = pd.DataFrame(bars)[["t", "o", "c"]]
            b["date"] = pd.to_datetime(b["t"]).dt.date
            src = "big360"
    fy = EQ / "yahoo" / "1d" / f"{sym}.parquet"
    if fy.exists():
        y = pd.read_parquet(fy).dropna(subset=["o", "c"])
        y["date"] = pd.to_datetime(y["t"], unit="ms", utc=True).dt.tz_convert(NY).dt.date
        if len(b):  # BiG360 first; Yahoo only for dates BiG360 does not have yet (11-30)
            y = y[y["date"] > b["date"].max()]
            b = pd.concat([b[["date", "o", "c"]], y[["date", "o", "c"]]], ignore_index=True)
            src = "big360+yahoo_after_" + str(b["date"].iloc[len(b) - len(y) - 1]) if len(y) else src
        else:
            b, src = y[["date", "o", "c"]], "yahoo"
    return (b.sort_values("date").reset_index(drop=True) if len(b) else b), src


def h23(names: list[str]) -> tuple[dict, pd.DataFrame]:
    import statsmodels.api as sm
    rows = []
    for s in names:
        fk = EQ / "klines" / "1h" / f"{s}.parquet"
        if not fk.exists():
            continue
        k = pd.read_parquet(fk).set_index("t")["c"]
        b, src = daily_bars(s)
        if len(b) < 10:
            continue
        dates = list(b["date"])
        for i in range(1, len(dates)):
            fri, mon = dates[i - 1], dates[i]
            if fri.weekday() != 4 or mon.weekday() != 0 or (mon - fri).days != 3:
                continue
            close_h = HALF.get(fri, 16)
            fclose = datetime(fri.year, fri.month, fri.day, close_h, 0, tzinfo=NY).astimezone(UTC)
            sun23 = datetime(mon.year, mon.month, mon.day, tzinfo=UTC) - timedelta(hours=1)
            mopen = datetime(mon.year, mon.month, mon.day, 9, 30, tzinfo=NY).astimezone(UTC)
            pre = mopen.replace(minute=0)  # last whole hour before the open (13:00 / 14:00 UTC)
            def at(ts: datetime) -> float:  # close of the 1 h bar that ends at ts
                return float(k.get(int((ts - timedelta(hours=1)).timestamp() * 1000), np.nan))
            pf, ps, pp = at(fclose), at(sun23), at(pre)
            fc, mo = float(b["c"].iloc[i - 1]), float(b["o"].iloc[i])
            if not all(np.isfinite([pf, ps, fc, mo])) or min(pf, ps, fc, mo) <= 0:
                continue
            rows.append({"symbol": s, "monday": mon.isoformat(), "segment": "llm_in_sample" if mon < CUT else "clean_holdout",
                         "w_bp": 1e4 * np.log(ps / pf), "g_bp": 1e4 * np.log(mo / fc),
                         "on_bp": 1e4 * np.log(pp / ps) if np.isfinite(pp) and pp > 0 else np.nan,
                         "basis_fri_bp": 1e4 * np.log(pf / fc), "src": src})
    df = pd.DataFrame(rows)
    if len(df):
        cnt = df.groupby("symbol").size()
        df = df[df["symbol"].isin(cnt[cnt >= 4].index)]
    df.to_csv(T / "h_eq_2_weekends.csv", index=False, lineterminator="\n")
    res = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        x = df[df["segment"] == seg] if len(df) else df
        nw = int(x["monday"].nunique()) if len(x) else 0
        if len(x) < 5 or nw < 2:
            res[seg] = {"n": len(x), "n_weekends": nw, "n_symbols": int(x["symbol"].nunique()) if len(x) else 0}
            continue
        X = sm.add_constant(x["w_bp"].to_numpy())
        m = sm.OLS(x["g_bp"].to_numpy(), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(x["monday"])[0]})
        b_, se = float(m.params[1]), float(m.bse[1])
        from scipy.stats import t as tdist
        dfree = max(nw - 1, 1)
        res[seg] = {"n": len(x), "n_weekends": nw, "n_symbols": int(x["symbol"].nunique()), "beta": b_, "se_cluster": se,
                    "alpha_bp": float(m.params[0]), "r2": float(m.rsquared),
                    "p_beta_gt_0.5": float(1 - tdist.cdf((b_ - 0.5) / se, dfree)),
                    "p_beta_lt_1": float(tdist.cdf((b_ - 1.0) / se, dfree)),
                    "ci95": [b_ - tdist.ppf(0.975, dfree) * se, b_ + tdist.ppf(0.975, dfree) * se],
                    "sd_w_bp": float(x["w_bp"].std()), "sd_g_bp": float(x["g_bp"].std()),
                    "mean_abs_resid_bp": float(np.abs(m.resid).mean())}
        xo = x.dropna(subset=["on_bp"])
        if len(xo) >= 5:
            mo = sm.OLS((xo["g_bp"] - xo["w_bp"]).to_numpy(), sm.add_constant(xo["on_bp"].to_numpy())).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(xo["monday"])[0]})
            res[seg]["overnight_leg"] = {"beta_resid_gap_on_overnight": float(mo.params[1]), "se": float(mo.bse[1]), "r2": float(mo.rsquared), "n": len(xo)}
            m2 = sm.OLS(xo["g_bp"].to_numpy(), sm.add_constant((xo["w_bp"] + xo["on_bp"]).to_numpy())).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(xo["monday"])[0]})
            res[seg]["full_closed_window"] = {"beta": float(m2.params[1]), "se": float(m2.bse[1]), "r2": float(m2.rsquared)}
    c, i = res.get("clean_holdout", {}), res.get("llm_in_sample", {})
    enough = c.get("n_weekends", 0) >= 8 and i.get("n_weekends", 0) >= 8
    v2 = "inconclusive"
    if "beta" in c and enough and c["p_beta_gt_0.5"] < 0.05 and c["r2"] >= 0.3 and i.get("beta", -9) > 0.5:
        v2 = "supports"
    elif "beta" in c and c.get("n_weekends", 0) >= 8 and c["ci95"][1] < 0.5:
        v2 = "contradicts"
    v3 = "inconclusive"
    if "beta" in c and enough and c["p_beta_lt_1"] < 0.05 and i.get("beta", 9) < 1:
        v3 = "supports"
    elif "beta" in c and c.get("n_weekends", 0) >= 8 and c["ci95"][0] > 1:
        v3 = "contradicts"
    res["verdict_H-EQ-2"], res["verdict_H-EQ-3"] = v2, v3
    return res, df


def run(record: bool) -> None:
    T.mkdir(parents=True, exist_ok=True)
    liq = buckets()
    trad = liq.loc[liq["bucket"] == "tradeable", "symbol"].tolist()
    tm = liq.loc[liq["bucket"].isin(["tradeable", "marginal"]), "symbol"].tolist()
    r1 = h1(trad)
    fid = index_fidelity(trad)
    r23, wk = h23(tm)
    summary = {"built": datetime.now(UTC).isoformat(timespec="seconds"), "tradeable_us": trad, "H-EQ-1": r1,
               "index_fidelity": {"n": len(fid), "median_index_vs_yahoo_bp": float(fid["index_vs_yahoo_med_bp"].median()) if len(fid) else None,
                                  "median_abs_index_vs_yahoo_bp": float(fid["index_vs_yahoo_med_abs_bp"].median()) if len(fid) else None,
                                  "median_perp_vs_yahoo_bp": float(fid["perp_vs_yahoo_med_bp"].median()) if len(fid) else None},
               "H-EQ-2_3": r23}
    (T / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=float))
    if record:
        from ai_trader.research.hypotheses import record as rec
        data = "Bybit public 1 m kline + index-price kline (US regular hours), 1 h klines, BiG360 GET daily bars, Yahoo 1 m / 1 d (public)"
        for seg in ("clean_holdout", "llm_in_sample"):
            v = r1["verdict"] if seg == "clean_holdout" else ("inconclusive" if r1[seg]["n_symbol_sessions"] < 10 else
                                                              ("supports" if r1[seg]["share"] > 0.5 else "contradicts"))
            rec("H-EQ-1", seg, v, {"family": "eq_track", **r1[seg], "dropped_split_artifacts": r1["dropped_split_artifacts"]},
                note="segment verdict; overall = clean_holdout row", data=data)
        for hid, key in (("H-EQ-2", "verdict_H-EQ-2"), ("H-EQ-3", "verdict_H-EQ-3")):
            for seg in ("clean_holdout", "llm_in_sample"):
                m = dict(r23.get(seg, {}))
                if seg == "clean_holdout":
                    v = r23[key]
                elif "beta" not in m or m.get("n_weekends", 0) < 8:
                    v = "inconclusive"
                else:
                    v = ("supports" if m["beta"] > 0.5 else "contradicts") if hid == "H-EQ-2" else ("supports" if m["beta"] < 1 else "contradicts")
                rec(hid, seg, v, {"family": "eq_weekend", **m}, note="segment verdict; overall = clean_holdout row", data=data)
        print("recorded")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "fetch-yahoo":
        fetch_yahoo()
    elif c == "fetch-big360":
        fetch_big360()
    elif c == "run":
        run("--record" in sys.argv)
