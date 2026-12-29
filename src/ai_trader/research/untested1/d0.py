"""D-UNT1-0: point-in-time spot checks of every source UNTESTED-1 batch 1 reads, and reproductions before reuse.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested1.d0 [pit|repro|all]
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import duckdb
import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.untested1.common import AS_OF, ROOT, SEED, load_json, save_json
from ai_trader.storage.lake import Lake

LAKE = ROOT / "data" / "lake"


def _raw_rows(table: str, where: str, params: list) -> pl.DataFrame:
    con = duckdb.connect()
    q = (f"SELECT * FROM read_parquet('{(LAKE / table).as_posix()}/**/*.parquet', hive_partitioning = true, union_by_name = true) "
         f"WHERE {where} AND known_ts <= ? ORDER BY known_ts DESC")
    return pl.from_pandas(con.execute(q, [*params, AS_OF]).df())


def _check(table: str, df: pl.DataFrame, keys: list[str], cols: list[str], n: int, rng: np.random.Generator) -> dict:
    out = {"table": table, "rows_read": df.height, "max_known_ts_le_asof": bool(df["known_ts"].max() <= AS_OF), "checks": []}
    idx = rng.choice(df.height, size=min(n, df.height), replace=False)
    for i in idx:
        r = df.row(int(i), named=True)
        where = " AND ".join(f"CAST({k} AS VARCHAR) = ?" if k != "event_ts" else "event_ts = ?" for k in keys)
        params = [r[k] if k == "event_ts" else str(r[k]) for k in keys]
        raw = _raw_rows(table, where, params)
        if raw.height == 0:
            out["checks"].append({"key": {k: str(r[k]) for k in keys}, "ok": False, "why": "no raw row"})
            continue
        top_kt = raw["known_ts"].max()
        cand = raw.filter(pl.col("known_ts") == top_kt)
        ok = any(all((r[c] is None and x[c] is None) or (r[c] is not None and x[c] is not None and abs(float(r[c]) - float(x[c])) <= 1e-9 * max(1.0, abs(float(x[c]))))
                     for c in cols) for x in cand.iter_rows(named=True))
        out["checks"].append({"key": {k: str(r[k]) for k in keys}, "vals": {c: r[c] for c in cols}, "raw_revisions": raw.height,
                              "ties_at_top": cand.height, "ok": bool(ok)})
    out["n_ok"] = sum(c["ok"] for c in out["checks"])
    out["n"] = len(out["checks"])
    return out


def pit() -> dict:
    rng = np.random.default_rng(SEED)
    lake = Lake()
    res = []
    f = lake.read_asof("flow_1m", AS_OF, start=datetime(2026, 11, 7, tzinfo=UTC), end=datetime(2026, 12, 28, tzinfo=UTC),
                       filters={"category": "spot"}, columns=["venue", "category", "symbol", "event_ts", "buy_notional", "sell_notional", "mid", "known_ts"])
    res.append(_check("flow_1m", f, ["venue", "category", "symbol", "event_ts"], ["buy_notional", "sell_notional", "mid"], 10, rng))
    f = lake.read_asof("flow_1m", AS_OF, symbols=["BTCUSDT", "SOLUSDT", "1000PEPEUSDT", "XAUTUSDT"], start=datetime(2026, 11, 7, tzinfo=UTC),
                       end=datetime(2026, 12, 28, tzinfo=UTC), filters={"category": "linear"},
                       columns=["venue", "category", "symbol", "event_ts", "ofi", "mid", "depth_bid_25", "buy_notional", "known_ts"])
    res.append(_check("flow_1m", f, ["venue", "category", "symbol", "event_ts"], ["ofi", "mid", "depth_bid_25", "buy_notional"], 10, rng))
    f = lake.read_asof("bars", AS_OF, symbols=["BTCUSDT", "ETHUSDT", "DOGEUSDT", "HYPEUSDT"], start=datetime(2021, 1, 1, tzinfo=UTC),
                       filters={"venue": "bybit", "price_type": "last", "freq": "1h"},
                       columns=["venue", "price_type", "freq", "symbol", "event_ts", "close", "high", "turnover", "known_ts"])
    res.append(_check("bars", f, ["venue", "price_type", "freq", "symbol", "event_ts"], ["close", "high", "turnover"], 12, rng))
    a = lake.read_asof("alt_series", AS_OF, start=datetime(2021, 3, 1, tzinfo=UTC))
    a = a.filter(pl.col("series_id").is_in(["dvol_close", "fear_greed", "stablecoins_total_usd"]))
    res.append(_check("alt_series", a, ["source", "series_id", "entity", "event_ts"], ["value"], 12, rng))
    fu = lake.read_asof("funding", AS_OF, symbols=["BTCUSDT"], start=datetime(2020, 9, 1, tzinfo=UTC))
    res.append(_check("funding", fu, ["venue", "symbol", "event_ts"], ["rate"], 10, rng))
    # FRED cache (not a lake table): use date rule obs_date + 1 day; nothing first seen after its use is used later.
    fred = {}
    for s in ("SP500", "VIXCLS", "BAMLH0A0HYM2", "DCOILWTICO", "DTWEXBGS"):
        d = pl.read_parquet(ROOT / "data" / "research" / "macro" / f"{s}.parquet")
        fred[s] = {"rows": d.height, "first": str(d["obs_date"].min()), "last": str(d["obs_date"].max()),
                   "rule_ok": bool(d.select((pl.col("rule_ts").dt.date() == pl.col("obs_date") + pl.duration(days=1)).all()).item()) if d.height else None,
                   "revisions": int(d["revision"].max()), "downloaded": str(d["first_seen_ts"].max())}
    out = {"as_of": AS_OF, "lake": res, "fred": fred,
           "pass": all(r["n_ok"] == r["n"] and r["max_known_ts_le_asof"] for r in res)}
    save_json("d0_pit.json", out)
    return out


def repro() -> dict:
    out = {}
    # ECMDTW
    s = load_json_abs(ROOT / "data" / "research" / "ecmdtw" / "summary.json")
    v1 = np.array([s["H-ED-1"]["per_pair"][k] for k in s["repl"]], dtype=float)
    p1 = stats.wilcoxon(v1, alternative="greater").pvalue
    v3 = np.array([s["H-ED-3"]["per_pair"][k] for k in s["repl"]], dtype=float)
    v3 = v3[np.isfinite(v3)]
    p3 = stats.wilcoxon(v3, alternative="greater").pvalue
    p4 = stats.binomtest(s["H-ED-4"]["k"], s["H-ED-4"]["n"], 0.5, alternative="greater").pvalue
    sec = np.array([s["H-ED-1"]["per_pair"][k] for k in s["H-ED-1"]["secondary"]["pairs"]], dtype=float)
    p1s = stats.wilcoxon(sec, alternative="greater").pvalue
    out["ecmdtw"] = {"p1": p1, "p1_pub": s["H-ED-1"]["p"], "p1_secondary": p1s, "p1s_pub": s["H-ED-1"]["secondary"]["p"],
                     "p3": p3, "p3_pub": s["H-ED-3"]["p"], "p4": p4, "p4_pub": s["H-ED-4"]["p"],
                     "median1": float(np.median(v1)), "median1_pub": s["H-ED-1"]["median"], "median3": float(np.median(v3)),
                     "ok": bool(abs(p1 - s["H-ED-1"]["p"]) < 1e-12 and abs(p3 - s["H-ED-3"]["p"]) < 1e-12 and abs(p4 - s["H-ED-4"]["p"]) < 1e-12
                                and abs(p1s - s["H-ED-1"]["secondary"]["p"]) < 1e-12)}
    # vector_study at the H-VC1 record's as_of
    from ai_trader.research import vector_study as vs
    t_vc = datetime(2026, 11, 7, 22, 9, 52, tzinfo=UTC)
    panel = vs.event_panel(as_of=t_vc)
    isp = panel.filter(pl.col("segment") == "llm_in_sample")
    r = vs.vc1(isp)
    h24 = r["h24"]
    out["vector_study"] = {"as_of": t_vc, "n_events": h24["n_events"], "mean_sz24": h24["mean"], "t24": h24["t"],
                           "pub_n": 15333, "pub_mean": -0.005435521314724978, "pub_t": -0.26839242149911813,
                           "ok": bool(h24["n_events"] == 15333 and abs(h24["mean"] - (-0.005435521314724978)) < 1e-6)}
    del panel, isp
    # shock pipeline at the H-S1 record's as_of
    from ai_trader.research import evaluate as ev
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label
    t_s = datetime(2026, 11, 7, 17, 16, 56, tzinfo=UTC)
    xs = []
    for sym in vs.UNIVERSE:
        f = market_frame(sym, "1h", t_s, flow=True, burn_in=False)  # H-S1 predates the listing burn-in (added later on 11-07)
        if f.height < 500:
            continue
        f = label(f, 1.0)
        evs = ev.shock_events(f, 4.0, 24)
        if evs.height == 0:
            continue
        fp = ev.forward_paths(f, [24]).with_columns(f["cell"].alias("cell"))
        sub = fp[evs["i"].to_list()].with_columns(evs["shock_sign"].alias("sign"))
        xs.append(sub.filter((pl.col("cell") == "R4") & (pl.col("event_ts") < datetime(2026, 7, 1, tzinfo=UTC))))
    sub = pl.concat(xs)
    x = (sub["fwd_z_24"] * sub["sign"]).drop_nulls().drop_nans().to_numpy()
    out["shock"] = {"as_of": t_s, "n": len(x), "mean": float(x.mean()), "pub_n": 1819, "pub_mean": 0.0829508225725086,
                    "ok": bool(len(x) == 1819 and abs(x.mean() - 0.0829508225725086) < 1e-6)}
    # regime_context crypto state vector at the report's as_of
    from ai_trader.research.untested1.analogs import state_vectors_crypto
    t_rc = datetime.fromisoformat("2026-11-08T11:36:38.763261+00:00")
    sv = state_vectors_crypto(Lake(), t_rc)
    rep = load_json_abs(ROOT / "research" / "reports" / "regime_context_2026-11-08.json")["analogs"]["crypto"]
    from ai_trader.research.untested1.analogs import CRYPTO_FEATS
    d = sv.drop_nulls(CRYPTO_FEATS).tail(1)
    mine = {f: round(float(d[f][0]), 3) for f in CRYPTO_FEATS}
    diffs = {f: mine[f] - rep["current"][f] for f in CRYPTO_FEATS}
    out["regime_context"] = {"as_of": t_rc, "date": str(d["d"][0]), "pub_date": rep["current_date"], "mine": mine, "pub": rep["current"],
                             "max_abs_diff": max(abs(v) for v in diffs.values()),
                             "diffs": {k: v for k, v in diffs.items() if abs(v) > 1e-9},
                             "explained": "stable30 only: the lake's defillama stablecoin row for 2026-11-07 carries a rule-based known_ts "
                                          "(2026-11-08 00:00) but was ingested after the 11:36 report run, which forward-filled 11-06 "
                                          "(ln(2.937256e11 / 3.073317e11) = -0.0453 = the published -0.045); the code reproduces the other 11 features exactly",
                             "ok": bool(str(d["d"][0]) == rep["current_date"] and all(abs(v) <= 1e-9 for k, v in diffs.items() if k != "stable30"))}
    out["pass"] = all(v["ok"] for v in out.values() if isinstance(v, dict) and "ok" in v)
    save_json("d0_repro.json", out)
    return out


def load_json_abs(p):
    import json
    return json.loads(p.read_text(encoding="utf-8"))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("pit", "all"):
        r = pit()
        print("PIT pass", r["pass"], [(x["table"], x["n_ok"], x["n"], x["max_known_ts_le_asof"]) for x in r["lake"]])
        print(r["fred"])
    if what in ("repro", "all"):
        r = repro()
        for k, v in r.items():
            print(k, v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ("mine", "pub")})
