"""MODX stage 3c (registered dc29175, research/hypotheses_pending/MODX_S3C.yaml): spec A stops / risk units sized with
RVX M0 or ACFR V2_g2 sigma at matched median width vs robust_bc, universe L (20 symbols with forecasts), section-3a tier.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3b_use prep <SYM>   # frames (shared)
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.modx.stage3c run [--record]
"""

from __future__ import annotations

import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research import rvx_core as RC
from ai_trader.research.modx import data as D
from ai_trader.research.modx import harness as H
from ai_trader.research.modx import stage3b_use as U

OUT = D.OUT / "stage3c"
L20 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT",
       "BNBUSDT", "NEARUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT", "HYPEUSDT"]
OOS12 = [s for s in L20 if s not in D.CRYPTO]
START_MS = int(datetime(2023, 1, 1, tzinfo=UTC).timestamp() * 1000)
DAY = 86_400_000
SRC = ("S0", "S2", "S3")
SEED, REPS, BLOCK = 20261223, 4000, 20


def forecasts(syms: list[str]) -> pl.DataFrame:
    r = (pl.scan_parquet(D.ROOT / "data" / "research" / "rvx" / "pred_4.parquet").filter(pl.col("sym").is_in(syms))
         .select("sym", pl.col("origin").alias("close_ms"),
                 ((pl.col("m_M0").cast(pl.Float64) + pl.col("s2_M0").cast(pl.Float64) / 2).exp().sqrt()).alias("S2")).collect())
    parts = []
    for s in syms:
        z = np.load(D.ROOT / "data" / "research" / "acfr" / "p3" / f"{s}.npz", allow_pickle=False)
        parts.append(pl.DataFrame({"sym": s, "close_ms": z["origin"].astype(np.int64), "S3": np.sqrt(np.exp(z["h4_V2_g2"].astype(float)))}))
        z.close()
    return r.join(pl.concat(parts), on=["sym", "close_ms"], how="full", coalesce=True)


def table() -> pl.DataFrame:
    F = forecasts(L20)
    out = []
    for s in L20:
        fr = pl.read_parquet(U.OUT / f"{s}_frame.parquet")
        cl = fr["close"].to_numpy()
        r1 = np.r_[np.log(cl[1:] / cl[:-1]), np.nan]
        x = (fr.with_columns(pl.Series("r1", r1), pl.lit(s).alias("sym"), pl.col("sigma4").alias("S0"))
             .join(F.filter(pl.col("sym") == s).drop("sym"), on="close_ms", how="left").filter(pl.col("close_ms") >= START_MS))
        out.append(x)
    t = pl.concat(out, how="vertical_relaxed")
    ok = t.select([pl.col(c).is_not_null() & pl.col(c).is_finite() & (pl.col(c) > 0) for c in SRC]).to_numpy().all(1)
    return t.with_columns(pl.Series("ok", ok))


def walk(t: pl.DataFrame, syms: list[str], dcol: str) -> tuple[list[dict], dict[int, float]]:
    from ai_trader.agent import trend_sleeves as T

    costs = T._costs()
    trades, book = [], {}
    for s in syms:
        x = t.filter(pl.col("sym") == s)
        p = pl.read_parquet(U.OUT / f"{s}_path.parquet")
        path = {k: p[k].to_numpy() for k in p.columns}
        cms, cl, sg = x["close_ms"].to_numpy(), x["close"].to_numpy(), x["s"].to_numpy()
        d = x[dcol].to_numpy().astype(float)
        w = T.walk(cms, cl, sg, d / T.STOP_K, path)
        for tr in w["trades"]:
            tr["R"] = float(T.net_r(tr["side"], tr["entry"], tr["stop"], tr["exit"], "peg", costs))
            tr["sym"] = s
            trades.append(tr)
        for k, v in U.daily_book(w["trades"], cms, cl, costs, w["open"]).items():
            book[k] = book.get(k, 0.0) + v
    return trades, book


def _sh(x):
    sd = x.std(ddof=1)
    return x.mean() / sd * math.sqrt(365) if sd > 0 else 0.0


def _dd(x):
    c = np.cumsum(x)
    return float(np.max(np.maximum.accumulate(c) - c))


def paired_boot(a: np.ndarray, b: np.ndarray) -> dict:
    """a = alternative, b = S0 daily books. Sharpe(a) - Sharpe(b) and DD(b) - DD(a); one-sided p = share <= 0."""
    rng = np.random.default_rng(SEED)
    n = len(a)
    q = 1 / BLOCK
    ds, dd = np.empty(REPS), np.empty(REPS)
    for r in range(REPS):
        idx = np.empty(n, dtype=np.int64)
        i = 0
        while i < n:
            L = rng.geometric(q)
            st = rng.integers(n)
            seg = (st + np.arange(L)) % n
            k = min(L, n - i)
            idx[i:i + k] = seg[:k]
            i += k
        ds[r] = _sh(a[idx]) - _sh(b[idx])
        dd[r] = _dd(b[idx]) - _dd(a[idx])
    return {"sharpe_diff": float(_sh(a) - _sh(b)), "p_sharpe_le0": float(np.mean(ds <= 0)), "p_sharpe_ge0": float(np.mean(ds >= 0)),
            "sharpe_ci90": [float(np.quantile(ds, 0.05)), float(np.quantile(ds, 0.95))],
            "dd_diff": float(_dd(b) - _dd(a)), "p_dd_le0": float(np.mean(dd <= 0)), "p_dd_ge0": float(np.mean(dd >= 0))}


def book_vec(book: dict[int, float], lo: int, hi: int) -> np.ndarray:
    return np.array([book.get(int(d), 0.0) for d in range(lo, hi)])


def run(record: bool = False) -> dict:
    t = table()
    is_ = t.filter(pl.col("ok") & (pl.col("close_ms") < H.CUTOFF_MS))
    med0 = float(np.median(4 * is_["S0"].to_numpy()))
    ks = {c: med0 / float(np.median(is_[c].to_numpy())) for c in SRC}
    t = t.with_columns([pl.when(pl.col("ok")).then(pl.col(c) * ks[c]).otherwise(None).alias(f"d_{c}") for c in SRC])
    lo, cut = START_MS // DAY, H.CUTOFF_MS // DAY
    hi = int(t["close_ms"].max()) // DAY + 1
    res = {"k_median_matched": ks, "symbols": L20, "oos12": OOS12, "excluded": ["TRXUSDT", "ATOMUSDT", "ETCUSDT"], "books": {}, "trades": {}}
    books = {}
    for c in SRC:
        for name, syms in (("L20", L20), ("OOS12", OOS12), ("MAJ8", [s for s in L20 if s in D.CRYPTO])):
            tr, bk = walk(t, syms, f"d_{c}")
            books[(name, c)] = bk
            trd = pl.DataFrame([{k: x[k] for k in ("sym", "entry_ms", "R", "why")} for x in tr])
            res["trades"][f"{name}:{c}"] = {seg: {"n": int(x.height), "mean_R": float(x["R"].mean()) if x.height else None,
                                                  "stop_share": float((x["why"] == "stop").mean()) if x.height else None}
                                            for seg, x in (("llm_in_sample", trd.filter(pl.col("entry_ms") < H.CUTOFF_MS)),
                                                           ("clean_holdout", trd.filter(pl.col("entry_ms") >= H.CUTOFF_MS)))}
    for name in ("L20", "OOS12", "MAJ8"):
        o = {}
        for seg, (a, b) in (("llm_in_sample", (lo, cut)), ("clean_holdout", (cut, hi))):
            v = {c: book_vec(books[(name, c)], a, b) for c in SRC}
            o[seg] = {c: {"sharpe": _sh(v[c]), "max_dd_R": _dd(v[c]), "total_R": float(v[c].sum()), "days": int(len(v[c]))} for c in SRC}
            for c in ("S2", "S3"):
                o[seg][f"{c}_vs_S0"] = paired_boot(v[c], v["S0"])
        res["books"][name] = o
    # coverage (L20)
    okr = t.filter(pl.col("ok") & pl.col("r1").is_finite())
    segm = okr["close_ms"].to_numpy() < H.CUTOFF_MS
    day = (okr["close_ms"].to_numpy() + 4 * 3_600_000) // DAY
    r = np.abs(okr["r1"].to_numpy())
    cov = {}
    for p in (0.10, 0.01):
        miss, kk = {}, {}
        for c in SRC:
            u = r / okr[c].to_numpy()
            kk[c] = float(np.quantile(u[segm], 1 - p))
            miss[c] = (u > kk[c]).astype(float)
        o = {"k": kk}
        for seg, m_ in (("llm_in_sample", segm), ("clean_holdout", ~segm)):
            o[seg] = {c: RC.kupiec(miss[c][m_], p) for c in SRC}
        for c in ("S2", "S3"):
            o["clean_holdout"][f"{c}_vs_S0"] = RC.coverage_error_test(miss["S0"][~segm], miss[c][~segm], day[~segm], p)
        cov[str(p)] = o
    res["coverage"] = cov
    res["verdicts"] = verdicts(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    if record:
        from ai_trader.research.hypotheses import record as rec

        data = "data/research/modx/stage3c/results.json; frames data/research/modx/stage3b/use; RVX pred_4, ACFR p3"
        for hid, v in res["verdicts"].items():
            for seg in ("llm_in_sample", "clean_holdout"):
                if hid == "H-MODX-94" and seg == "llm_in_sample":
                    continue
                rec(hid, seg, v["segments"][seg], {"hypothesis_verdict": v["verdict"], "detail": v.get("detail"),
                                                   "books": {n: res["books"][n][seg] for n in res["books"]}, "k_median_matched": ks,
                                                   "trades": {k: x[seg] for k, x in res["trades"].items()},
                                                   "coverage": {p: res["coverage"][p][seg] for p in ("0.1", "0.01")}, "excluded": res["excluded"]},
                    data=data, note="section-3a tier (p < 0.15); post-hoc lead from stage 3b disclosed")
    return res


def verdicts(res: dict) -> dict:
    out = {}
    L, O = res["books"]["L20"], res["books"]["OOS12"]
    p_is = {c: L["llm_in_sample"][f"{c}_vs_S0"]["p_sharpe_le0"] for c in ("S2", "S3")}
    hp = H.holm(p_is)
    for hid, c in (("H-MODX-91", "S2"), ("H-MODX-92", "S3")):
        i, h, oi = L["llm_in_sample"][f"{c}_vs_S0"], L["clean_holdout"][f"{c}_vs_S0"], O["llm_in_sample"][f"{c}_vs_S0"]
        sup = hp[c] < 0.15 and i["sharpe_diff"] > 0 and h["sharpe_diff"] > 0 and oi["sharpe_diff"] > 0
        con = i["sharpe_diff"] < 0 and i["p_sharpe_ge0"] < 0.15 and h["sharpe_diff"] < 0
        v = "supports" if sup else ("contradicts" if con else "inconclusive")
        out[hid] = {"verdict": v, "segments": {"llm_in_sample": "supports" if (hp[c] < 0.15 and i["sharpe_diff"] > 0) else ("contradicts" if con else "inconclusive"),
                                               "clean_holdout": v},
                    "detail": {"holm_is": hp[c], "is": i, "ho": h, "oos12_is": oi, "oos12_ho": O["clean_holdout"][f"{c}_vs_S0"]}}
    pd_ = H.holm({c: L["llm_in_sample"][f"{c}_vs_S0"]["p_dd_le0"] for c in ("S2", "S3")})
    sup = [c for c in ("S2", "S3") if pd_[c] < 0.15 and L["llm_in_sample"][f"{c}_vs_S0"]["dd_diff"] > 0 and L["clean_holdout"][f"{c}_vs_S0"]["dd_diff"] > 0]
    con = all(L["llm_in_sample"][f"{c}_vs_S0"]["dd_diff"] < 0 and L["llm_in_sample"][f"{c}_vs_S0"]["p_dd_ge0"] < 0.15 for c in ("S2", "S3"))
    v = "supports" if sup else ("contradicts" if con else "inconclusive")
    out["H-MODX-93"] = {"verdict": v, "segments": {"llm_in_sample": "supports" if any(pd_[c] < 0.15 and L["llm_in_sample"][f"{c}_vs_S0"]["dd_diff"] > 0 for c in ("S2", "S3")) else ("contradicts" if con else "inconclusive"),
                                                   "clean_holdout": v}, "detail": {"holm_is": pd_, "supporting": sup}}
    cov = res["coverage"]
    pc = {f"{c}@{p}": cov[p]["clean_holdout"][f"{c}_vs_S0"]["p"] for c in ("S2", "S3") for p in ("0.1", "0.01")}
    po = {f"{c}@{p}": cov[p]["clean_holdout"][f"{c}_vs_S0"]["p_opp"] for c in ("S2", "S3") for p in ("0.1", "0.01")}
    hc, ho = H.holm(pc), H.holm(po)
    fav = [k for k in hc if hc[k] < 0.15 and cov[k.split("@")[1]]["clean_holdout"][k.split("@")[0]]["p"] > 0.05]
    opp = [k for k in ho if ho[k] < 0.15]
    v94 = "supports" if fav else ("contradicts" if opp else "inconclusive")
    out["H-MODX-94"] = {"verdict": v94, "segments": {"clean_holdout": v94}, "detail": {"holm_favour": hc, "holm_against": ho, "favour": fav, "against": opp}}
    return out


if __name__ == "__main__":
    r = run(record="--record" in sys.argv)
    print(json.dumps({"k": r["k_median_matched"], "verdicts": {k: (v["verdict"], v["segments"]) for k, v in r["verdicts"].items()},
                      "L20": r["books"]["L20"], "OOS12": r["books"]["OOS12"]}, indent=1, default=float)[:7000])
