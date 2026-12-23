"""MODX stage 3b decision tests (H-MODX-85..87; registered b64359c).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3b_use prep <SYM>    # spec A frame + 1h path (lake)
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3b_use run [--record]

Sigma sources at each 4h close (sd of r_{t+1}): S0 robust_bc sigma_risk_next (deployed spec A frame), S1 EWMA 0.94,
S2 RVX M0 4h (shadow risk inputs v1 primary), S3 ACFR V2_g2 4h, S4 NLinear-t (NLINEAR-96-gz-tnll, stage-3 settings).
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research import rvx_core as RC
from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import stage3b as B
from ai_trader.research.modx import stage3b_cmp as CMP

OUT = D.OUT / "stage3b" / "use"
START = datetime(2025, 1, 1, tzinfo=UTC)
START_MS = int(START.timestamp() * 1000)
DAY = 86_400_000
NL = "NLINEAR-96-gz-tnll-h1-e15"
K_M0 = 1.5466609156167677            # risk.shadow_inputs.K_M0 (shadow v1 stop d = K_M0 sigma_M0)
SOURCES = ("S0", "S1", "S2", "S3", "S4")


def prep(sym: str) -> None:
    from ai_trader.agent import trend_sleeves as T
    from ai_trader.research.frame import market_frame

    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / f"{sym}_frame.parquet").exists():
        return
    as_of = datetime(2026, 12, 22, tzinfo=UTC)
    lk = D._narrow_lake()
    lk.con.execute("SET memory_limit = '200MB'")
    lk.con.execute("SET threads = 1")
    f4 = market_frame(sym, "4h", as_of, funding=False, oi=False, lake=lk)
    sg = T.signals_from_frame(sym, f4, as_of)
    pl.DataFrame({"close_ms": sg.close_ms.astype(np.int64), "close": sg.close, "s": sg.s["zoo_ew"], "sigma4": sg.sigma4}).write_parquet(OUT / f"{sym}_frame.parquet")
    p = T._path_from_bars(lk.bars(sym, "1h", as_of))
    pl.DataFrame({k: np.asarray(v) for k, v in p.items()}).write_parquet(OUT / f"{sym}_path.parquet")
    print(sym, "prepped", flush=True)


def sources() -> pl.DataFrame:
    """Long frame per (sym, close_ms): sigma of every source, the NLinear mixture parameters and r_{t+1}."""
    V = CMP.variance_forecasts(1)
    nl = pl.concat([pl.read_parquet(B.OUT / f / f"{NL}.parquet") for f in ("F1", "HO")])
    out = []
    for s in D.CRYPTO:
        d = D.load(s, "4h")
        fr = pl.read_parquet(OUT / f"{s}_frame.parquet")
        base = pl.DataFrame({"close_ms": d["close_ms"].to_numpy(), "row": np.arange(d.height, dtype=np.int64), "sn": d["sigma_next"].to_numpy(),
                             "r1": d["fwd_ret"].to_numpy()})
        x = (base.join(fr.select("close_ms", "sigma4"), on="close_ms", how="left")
             .join(V.filter(pl.col("sym") == s).drop("sym"), on="close_ms", how="left")
             .join(nl.filter(pl.col("sym") == s).select("row", "sd", "segment", "m1", "s1", "nu1", "m2", "s2", "nu2", "m3", "s3", "nu3"), on="row", how="left"))
        x = x.with_columns(pl.lit(s).alias("sym"), pl.col("sigma4").alias("S0"), pl.col("sn").alias("S1"), pl.col("F_RVX-M0").sqrt().alias("S2"),
                           pl.col("F_ACFR-V2g2").sqrt().alias("S3"), (pl.col("sn") * pl.col("sd")).alias("S4"))
        out.append(x.filter(pl.col("close_ms") >= START_MS - 4 * 3_600_000))
    return pl.concat(out, how="vertical_relaxed")


def daily_book(trades: list[dict], cms: np.ndarray, cl: np.ndarray, costs: dict, open_tr: dict | None) -> dict[int, float]:
    """Daily marked R as xta.run_crypto (entry / exit costs on their days, 4h close marks)."""
    from ai_trader.agent import trend_sleeves as T

    c_in, c_out = (costs["maker"] + costs["peg_slip"]) / 1e4, (costs["taker"] + costs["slip"]) / 1e4
    bday = ((cms - 1) // DAY).astype(np.int64)
    daily: dict[int, float] = {}
    items = [(t, True) for t in trades] + ([(dict(open_tr, exit_ms=int(cms[-1]), exit=float(cl[-1])), False)] if open_tr else [])
    for tr, closed in items:
        den = abs(tr["entry"] - tr["stop"]) + tr["entry"] * (c_in + c_out)
        side, e, x = tr["side"], tr["entry"], tr["exit"]
        i0 = int(np.searchsorted(cms, tr["entry_ms"]))
        i1 = int(np.searchsorted(cms, tr["exit_ms"], side="left"))
        prev = e
        daily[int(bday[i0])] = daily.get(int(bday[i0]), 0.0) - c_in * e / den
        for b in range(i0 + 1, min(i1, len(cms) - 1) + 1):
            px = x if (b == i1 and closed) else cl[b]
            daily[int(bday[b])] = daily.get(int(bday[b]), 0.0) + side * (px - prev) / den
            prev = px
        if closed:
            xd = int((tr["exit_ms"] - 1) // DAY)
            daily[xd] = daily.get(xd, 0.0) - c_out * x / den
    return daily


def walk_all(src: pl.DataFrame, dcol: str) -> tuple[list[dict], dict[int, float]]:
    """Spec A re-walk from START with stop distance column dcol (log distance) on every symbol."""
    from ai_trader.agent import trend_sleeves as T

    costs = T._costs()
    trades, book = [], {}
    for s in D.CRYPTO:
        fr = pl.read_parquet(OUT / f"{s}_frame.parquet").filter(pl.col("close_ms") >= START_MS)
        p = pl.read_parquet(OUT / f"{s}_path.parquet")
        path = {k: p[k].to_numpy() for k in p.columns}
        x = fr.join(src.filter(pl.col("sym") == s).select("close_ms", dcol), on="close_ms", how="left")
        cms, cl, sig = x["close_ms"].to_numpy(), x["close"].to_numpy(), x["s"].to_numpy()
        d = x[dcol].to_numpy().astype(float)
        w = T.walk(cms, cl, sig, d / T.STOP_K, path)
        for t in w["trades"]:
            t["R"] = float(T.net_r(t["side"], t["entry"], t["stop"], t["exit"], "peg", costs))
            t["sym"] = s
            trades.append(t)
        for k, v in daily_book(w["trades"], cms, cl, costs, w["open"]).items():
            book[k] = book.get(k, 0.0) + v
    return trades, book


def book_stats(book: dict[int, float], lo: int, hi: int) -> dict:
    days = np.arange(lo, hi)
    x = np.array([book.get(int(d), 0.0) for d in days])
    if len(x) < 20:
        return {"days": int(len(x))}
    cum = np.cumsum(x)
    dd = float(np.max(np.maximum.accumulate(cum) - cum))
    sd = x.std(ddof=1)
    return {"days": int(len(x)), "mean_R_day": float(x.mean()), "sharpe_ann": float(x.mean() / sd * math.sqrt(365)) if sd > 0 else None,
            "max_dd_R": dd, "total_R": float(x.sum()), "_x": x}


def sharpe_diff_boot(a: np.ndarray, b: np.ndarray, block: float = 20, reps: int = 2000, seed: int = 20261222) -> dict:
    """Paired stationary block bootstrap of Sharpe(a) - Sharpe(b); p = share of resampled differences <= 0."""
    rng = np.random.default_rng(seed)
    n = len(a)
    sh = lambda x: x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0 else 0.0
    obs = (sh(a) - sh(b)) * math.sqrt(365)
    q = 1 / block
    ds = np.empty(reps)
    for r in range(reps):
        idx = np.empty(n, dtype=np.int64)
        i = 0
        while i < n:
            L = rng.geometric(q)
            st = rng.integers(n)
            seg = (st + np.arange(L)) % n
            k = min(L, n - i)
            idx[i:i + k] = seg[:k]
            i += k
        ds[r] = (sh(a[idx]) - sh(b[idx])) * math.sqrt(365)
    return {"diff": float(obs), "p_le0": float(np.mean(ds <= 0)), "ci90": [float(np.quantile(ds, 0.05)), float(np.quantile(ds, 0.95))]}


def mixture_quantile(x: pl.DataFrame, q: float) -> np.ndarray:
    M = H.Mixture(np.full((x.height, 3), 1 / 3), x.select("m1", "m2", "m3").to_numpy(), x.select("s1", "s2", "s3").to_numpy(),
                  x.select("nu1", "nu2", "nu3").to_numpy())
    lo, hi = np.full(x.height, -50.0), np.full(x.height, 50.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        c = M.cdf(mid)
        lo, hi = np.where(c < q, mid, lo), np.where(c < q, hi, mid)
    return (lo + hi) / 2


def run(record: bool = False) -> dict:
    src = sources()
    ok = src.select([pl.col(c).is_finite() & (pl.col(c) > 0) for c in SOURCES] + [pl.col("m1").is_not_null()]).to_numpy().all(1)
    src = src.with_columns(pl.Series("ok", ok))
    is_ = src.filter(pl.col("ok") & (pl.col("close_ms") < H.CUTOFF_MS))
    res = {"n_rows": {"is": int(is_.height), "ho": int(src.filter(pl.col("ok") & (pl.col("close_ms") >= H.CUTOFF_MS)).height)}}
    # (a) stop distance per source, median-matched to 4 x S0 on the IS closes; NaN where any source is missing
    med0 = float(np.median(4 * is_["S0"].to_numpy()))
    ks = {c: med0 / float(np.median(is_[c].to_numpy())) for c in SOURCES}
    res["k_median_matched"] = ks
    src = src.with_columns([pl.when(pl.col("ok")).then(pl.col(c) * ks[c]).otherwise(None).alias(f"d_{c}") for c in SOURCES]
                           + [pl.when(pl.col("ok")).then(pl.col("S2") * K_M0).otherwise(None).alias("d_S2shadow")])
    lo_is, hi_is = START_MS // DAY, H.CUTOFF_MS // DAY
    hi_ho = int(src["close_ms"].max()) // DAY + 1
    books, tstats = {}, {}
    for c in list(SOURCES) + ["S2shadow"]:
        trades, book = walk_all(src, f"d_{c}")
        books[c] = book
        tr = pl.DataFrame([{k: t[k] for k in ("sym", "entry_ms", "R", "why")} for t in trades])
        tstats[c] = {seg: {"n": int(x.height), "mean_R": float(x["R"].mean()) if x.height else None, "stop_share": float((x["why"] == "stop").mean()) if x.height else None}
                     for seg, x in (("llm_in_sample", tr.filter(pl.col("entry_ms") < H.CUTOFF_MS)), ("clean_holdout", tr.filter(pl.col("entry_ms") >= H.CUTOFF_MS)))}
    res["trades"] = tstats
    res["book"] = {}
    for seg, (lo, hi) in (("llm_in_sample", (lo_is, hi_is)), ("clean_holdout", (hi_is, hi_ho))):
        bs = {c: book_stats(books[c], lo, hi) for c in books}
        o = {c: {k: v for k, v in b.items() if not k.startswith("_")} for c, b in bs.items()}
        o["S4_vs_S0"] = sharpe_diff_boot(bs["S4"]["_x"], bs["S0"]["_x"])
        o["S4_vs_S2"] = sharpe_diff_boot(bs["S4"]["_x"], bs["S2"]["_x"])
        o["S4_vs_S2shadow"] = sharpe_diff_boot(bs["S4"]["_x"], bs["S2shadow"]["_x"])
        res["book"][seg] = o
    # (b) coverage of the next 4h move
    cov = {}
    okr = src.filter(pl.col("ok") & pl.col("r1").is_finite())
    day = (okr["close_ms"].to_numpy() + 4 * 3_600_000) // DAY
    segm = okr["close_ms"].to_numpy() < H.CUTOFF_MS
    r = okr["r1"].to_numpy()
    for p in (0.10, 0.01):
        qlo, qhi = mixture_quantile(okr, p / 2), mixture_quantile(okr, 1 - p / 2)
        sn = okr["S1"].to_numpy()
        miss = {"S4q": (r < qlo * sn) | (r > qhi * sn)}
        kk = {}
        for c in SOURCES:
            u = np.abs(r) / okr[c].to_numpy()
            kk[c] = float(np.quantile(u[segm], 1 - p))
            miss[c] = u > kk[c]
        o = {"k_fitted_is": kk}
        for seg, msk in (("llm_in_sample", segm), ("clean_holdout", ~segm)):
            o[seg] = {c: RC.kupiec(m[msk].astype(float), p) for c, m in miss.items()}
            if seg == "clean_holdout":
                o[seg]["S4q_vs_S0"] = RC.coverage_error_test(miss["S0"][msk].astype(float), miss["S4q"][msk].astype(float), day[msk], p)
                o[seg]["S4q_vs_S2"] = RC.coverage_error_test(miss["S2"][msk].astype(float), miss["S4q"][msk].astype(float), day[msk], p)
        cov[str(p)] = o
    four = {c: {seg: float(np.mean(np.abs(r[msk]) > okr[f"d_{c}"].to_numpy()[msk])) for seg, msk in (("llm_in_sample", segm), ("clean_holdout", ~segm))}
            for c in list(SOURCES) + ["S2shadow"]}
    cov["exceed_stop_width"] = four
    res["coverage"] = cov
    res["verdicts"] = verdicts(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec

        data = "data/research/modx/stage3b/use (spec A re-walks, coverage); NLinear-t predictions data/research/modx/stage3b/{F1,HO}"
        for hid in ("H-MODX-85", "H-MODX-86", "H-MODX-87"):
            v = res["verdicts"][hid]
            for seg in ("llm_in_sample", "clean_holdout"):
                rec(hid, seg, v["segments"][seg], {"hypothesis_verdict": v["verdict"], "book": res["book"][seg], "trades": {c: t[seg] for c, t in tstats.items()},
                                                   "coverage": {p: cov[p][seg] for p in ("0.1", "0.01")}, "k_median_matched": ks, "n_rows": res["n_rows"]},
                    data=data, note="decision test; S0 robust_bc, S1 EWMA, S2 RVX M0 (shadow v1), S3 ACFR V2_g2, S4 NLinear-t")
    return res


def verdicts(res: dict) -> dict:
    b, cov = res["book"], res["coverage"]
    out = {}
    # H-MODX-85
    def sharpe_rule(alt, ref, key):
        i, h = b["llm_in_sample"], b["clean_holdout"]
        sup = (i[key]["diff"] > 0 and i[key]["p_le0"] < 0.05 and h[key]["diff"] > 0
               and i[alt]["max_dd_R"] <= i[ref]["max_dd_R"] and h[alt]["max_dd_R"] <= h[ref]["max_dd_R"])
        con = i[key]["diff"] < 0 and (1 - i[key]["p_le0"]) < 0.05
        return "supports" if sup else ("contradicts" if con else "inconclusive")
    v85 = sharpe_rule("S4", "S0", "S4_vs_S0")
    out["H-MODX-85"] = {"verdict": v85, "segments": {"llm_in_sample": v85 if v85 != "supports" else "supports", "clean_holdout": v85}}
    # H-MODX-86
    kup_ok = all(cov[p][seg]["S4q"]["p"] > 0.05 for p in ("0.1", "0.01") for seg in ("llm_in_sample", "clean_holdout"))
    err_ok = any(cov[p]["clean_holdout"]["S4q_vs_S0"]["p"] < 0.05 for p in ("0.1", "0.01"))
    kup_bad = all(cov[p][seg]["S4q"]["p"] < 0.01 for p in ("0.1", "0.01") for seg in ("llm_in_sample", "clean_holdout"))
    v86 = "supports" if (kup_ok and err_ok) else ("contradicts" if kup_bad else "inconclusive")
    out["H-MODX-86"] = {"verdict": v86, "segments": {"llm_in_sample": "supports" if kup_ok else ("contradicts" if kup_bad else "inconclusive"), "clean_holdout": v86},
                        "kupiec_ok": kup_ok, "coverage_error_ok": err_ok}
    # H-MODX-87
    s87 = sharpe_rule("S4", "S2", "S4_vs_S2")
    e87 = any(cov[p]["clean_holdout"]["S4q_vs_S2"]["p"] < 0.05 for p in ("0.1", "0.01"))
    c87 = s87 == "contradicts" and all(cov[p]["clean_holdout"]["S4q_vs_S2"]["p_opp"] < 0.05 for p in ("0.1", "0.01"))
    v87 = "supports" if (s87 == "supports" or e87) else ("contradicts" if c87 else "inconclusive")
    out["H-MODX-87"] = {"verdict": v87, "segments": {"llm_in_sample": s87, "clean_holdout": v87}}
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "prep":
        prep(a[1])
    else:
        r = run(record="--record" in a)
        print(json.dumps({"k": r["k_median_matched"], "verdicts": r["verdicts"], "book": r["book"], "trades": r["trades"]}, indent=1, default=float)[:6000])
