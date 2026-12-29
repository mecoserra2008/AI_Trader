"""H-AN1 / H-AN2: weekly walk-forward of the regime_context analogs (registered 2026-11-08; operationalised in UNTESTED1).

H-AN1: median next-7-day RV of the 12 nearest analog dates (crypto feature set) vs HAR-RV; QLIKE, DM NW t (lag 1).
H-AN2: sign of the mean next-7-day BTC return of the 12 analogs vs the expanding base-rate rule; two arms (crypto,
crypto + macro), Holm over the arms.

The crypto state vector is scripts/regime_context.py's state_vectors code without its FRED block (not needed for the
crypto set); macro features come from the cached FRED series in data/research/macro (usable the next UTC day).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.untested1.analogs
"""

from __future__ import annotations

import importlib.util
import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
from scipy import stats

from ai_trader.research.untested1.common import AS_OF, ROOT, nw_t, save_json
from ai_trader.storage.lake import Lake

_spec = importlib.util.spec_from_file_location("regime_context", ROOT / "scripts" / "regime_context.py")
RC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RC)
CRYPTO_FEATS = list(RC.CRYPTO_FEATS)
MACRO_FEATS = list(RC.MACRO_FEATS)
FRED_FILES = {"SP500": "spx", "VIXCLS": "vix", "DCOILWTICO": "wti", "DTWEXBGS": "dxy", "BAMLH0A0HYM2": "hy"}
FIRST_ORIGIN = date(2022, 6, 5)  # a Sunday
CUT_D = date(2026, 7, 1)
LAST_DAY = date(2026, 12, 28)  # last complete UTC day of 1h bars used for targets


def state_vectors_crypto(lake: Lake, t: datetime) -> pl.DataFrame:
    """regime_context.state_vectors up to fund7 (identical code), without the FRED block and the forward columns."""
    start = datetime(2020, 9, 1, tzinfo=UTC)
    btc = RC.daily_closes(lake, "BTCUSDT", t, start).filter(pl.col("n") >= 20)
    df = btc.select("d", pl.col("close").alias("btc"))
    lc = pl.col("btc").log()
    r1 = lc.diff()
    df = df.with_columns(
        (lc - lc.shift(7)).alias("r7"), (lc - lc.shift(30)).alias("r30"),
        (lc - pl.col("btc").rolling_max(90).log()).alias("dd90"),
        (r1.rolling_std(30) * math.sqrt(365)).alias("rv30"), (r1.rolling_std(7) * math.sqrt(365)).alias("rv7"),
    ).with_columns(pl.col("rv30").log().alias("lrv30"), (pl.col("rv7") / pl.col("rv30")).log().alias("rv_ratio"))
    acl = []
    for s in RC.ALTS_OLD:
        acl.append(RC.daily_closes(lake, s, t, start).filter(pl.col("n") >= 20).select("d", pl.col("close").alias(s)))
    a = acl[0]
    for x in acl[1:]:
        a = a.join(x, on="d", how="full", coalesce=True)
    a = a.sort("d")
    below = [(pl.col(s) < pl.col(s).rolling_mean(30)).cast(pl.Float64) for s in RC.ALTS_OLD]
    r30s = [(pl.col(s).log() - pl.col(s).log().shift(30)) for s in RC.ALTS_OLD]
    a = a.with_columns(pl.mean_horizontal(below).alias("breadth_below_ma30"), pl.mean_horizontal(r30s).alias("alt_r30"),
                       pl.mean_horizontal([(pl.col(s).log() - pl.col(s).log().shift(7)) for s in RC.ALTS_OLD]).alias("alt_r7")).select("d", "breadth_below_ma30", "alt_r30", "alt_r7")
    df = df.join(a, on="d", how="left").with_columns((pl.col("alt_r30") - pl.col("r30")).alias("alt_rel30"))
    alt = lake.read_asof("alt_series", t, start=start)

    def daily_alt(sid, ent=None):
        x = alt.filter(pl.col("series_id") == sid)
        if ent:
            x = x.filter(pl.col("entity") == ent)
        return x.with_columns(pl.col("event_ts").dt.date().alias("d")).group_by("d").agg(pl.col("value").last().alias(sid)).sort("d")

    df = df.join(daily_alt("dvol_close", "BTC"), on="d", how="left").join(daily_alt("fear_greed"), on="d", how="left") \
           .join(daily_alt("stablecoins_total_usd"), on="d", how="left").sort("d")
    df = df.with_columns(pl.col("stablecoins_total_usd").forward_fill(), pl.col("fear_greed").forward_fill())
    df = df.with_columns((pl.col("dvol_close") / 100).log().alias("ldvol"),
                         ((pl.col("dvol_close") / 100) / pl.col("rv30")).log().alias("vrp"),
                         (pl.col("stablecoins_total_usd").log() - pl.col("stablecoins_total_usd").log().shift(30)).alias("stable30"),
                         pl.col("fear_greed").alias("fng"))
    fu = lake.read_asof("funding", t, symbols=["BTCUSDT"], start=start).with_columns(pl.col("event_ts").dt.date().alias("d")) \
        .group_by("d").agg(pl.col("rate").mean().alias("fr")).sort("d")
    return df.join(fu, on="d", how="left").with_columns((pl.col("fr").rolling_mean(7, min_samples=3) * 3 * 365).alias("fund7"))


def add_macro(df: pl.DataFrame) -> pl.DataFrame:
    for sid, name in FRED_FILES.items():
        x = pl.read_parquet(ROOT / "data" / "research" / "macro" / f"{sid}.parquet").select(
            (pl.col("obs_date") + timedelta(days=1)).alias("d"), pl.col("value").alias(name)).drop_nulls()
        df = df.join(x, on="d", how="left")
    df = df.sort("d").with_columns([pl.col(n).forward_fill(limit=10) for n in FRED_FILES.values()])
    return df.with_columns((pl.col("spx").log() - pl.col("spx").log().shift(30)).alias("spx_r30"),
                           (pl.col("spx").log() - pl.col("spx").log().shift(7)).alias("spx_r7"),
                           pl.col("vix").log().alias("lvix"),
                           (pl.col("hy") - pl.col("hy").shift(30)).alias("hy_chg30"),
                           (pl.col("wti").log() - pl.col("wti").log().shift(30)).alias("wti_r30"),
                           (pl.col("dxy").log() - pl.col("dxy").log().shift(30)).alias("dxy_r30"))


def daily_rv(lake: Lake) -> pl.DataFrame:
    b = lake.bars("BTCUSDT", "1h", AS_OF, start=datetime(2020, 3, 1, tzinfo=UTC)).select("event_ts", "close").sort("event_ts")
    b = b.filter(pl.col("event_ts") + timedelta(hours=1) <= AS_OF)
    b = b.with_columns(pl.col("close").log().diff().alias("r")).drop_nulls("r")
    return b.with_columns(pl.col("event_ts").dt.date().alias("d")).group_by("d").agg(
        (pl.col("r") ** 2).sum().alias("rv"), pl.len().alias("nh")).sort("d")


def build() -> pl.DataFrame:
    lake = Lake()
    sv = add_macro(state_vectors_crypto(lake, AS_OF))
    rv = daily_rv(lake)
    sv = sv.join(rv, on="d", how="left").sort("d")
    # full calendar grid (no gaps expected); RV7 forward sum and HAR regressors
    r = sv["rv"].to_numpy().astype(float)
    n = len(r)
    rv7 = np.full(n, np.nan)
    for i in range(n - 7):
        seg = r[i + 1:i + 8]
        if np.isfinite(seg).all():
            rv7[i] = seg.sum()
    rvw = pl.Series(r).rolling_mean(7, min_samples=7).to_numpy()
    rvm = pl.Series(r).rolling_mean(30, min_samples=30).to_numpy()
    lc = np.log(sv["btc"].to_numpy().astype(float))
    fr7 = np.full(n, np.nan)
    fr7[: n - 7] = lc[7:] - lc[: n - 7]
    d = sv["d"].to_list()
    assert all((d[i + 1] - d[i]).days == 1 for i in range(n - 1)), "state rows are not a daily grid"
    return sv.with_columns(pl.Series("rv7h", rv7), pl.Series("rvw", rvw), pl.Series("rvm", rvm), pl.Series("fwd_r7", fr7),
                           pl.Series("fwd_rv7", rv7))  # fwd_rv7 only marks 'outcome known' for RC.analogs' pool filter


def pick(sv_upto: pl.DataFrame, feats: list[str], k: int = 12, sep_days: int = 21, exclude_days: int = 45) -> pl.DataFrame | None:
    """The selection logic of regime_context.analogs, verbatim (its summary block is not needed here)."""
    d = sv_upto.drop_nulls(feats)
    if d.height == 0 or d["d"][-1] != sv_upto["d"][-1]:
        return None  # current row incomplete
    cur = d.tail(1)
    hist = d.filter(pl.col("d") <= cur["d"][0] - timedelta(days=exclude_days)).drop_nulls(["fwd_r7", "fwd_rv7"])
    mu = {f: d[f].mean() for f in feats}
    sd = {f: d[f].std() for f in feats}

    def z(df):
        return np.column_stack([((df[f] - mu[f]) / sd[f]).to_numpy() for f in feats])

    dist = np.sqrt(((z(hist) - z(cur)) ** 2).mean(axis=1))
    hist = hist.with_columns(pl.Series("dist", dist)).sort("dist")
    picked, days = [], []
    for r in hist.iter_rows(named=True):
        if all(abs((r["d"] - x).days) >= sep_days for x in days):
            picked.append(r)
            days.append(r["d"])
        if len(picked) == k:
            break
    return pl.DataFrame(picked) if len(picked) == k else None


def har_forecast(sv: pl.DataFrame, i: int) -> float:
    r = sv["rv"].to_numpy().astype(float)
    y = np.full(len(r), np.nan)
    for t in range(len(r) - 7):
        y[t] = np.mean(r[t + 1:t + 8])
    X = np.column_stack([np.ones(len(r)), r, sv["rvw"].to_numpy(), sv["rvm"].to_numpy()])
    tr = np.arange(len(r)) <= i - 7
    ok = tr & np.isfinite(y) & np.isfinite(X).all(axis=1)
    b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    f = 7 * float(X[i] @ b)
    floor = 0.1 * 7 * float(sv["rvm"][i])
    return max(f, floor)


def qlike(v, f):
    x = v / f
    return x - np.log(x) - 1


def walk(sv: pl.DataFrame) -> pl.DataFrame:
    dl = sv["d"].to_list()
    pos = {x: i for i, x in enumerate(dl)}
    rows = []
    o = FIRST_ORIGIN
    while o + timedelta(days=7) <= LAST_DAY:
        i = pos.get(o)
        if i is None:
            o += timedelta(days=7)
            continue
        upto = sv[: i + 1]
        seg = "llm_in_sample" if o + timedelta(days=7) <= date(2026, 6, 30) else ("clean_holdout" if o + timedelta(days=1) >= CUT_D else "straddle")
        rec = {"origin": o, "segment": seg, "rv7": float(sv["rv7h"][i]), "fwd_r7": float(sv["fwd_r7"][i])}
        rec["har"] = har_forecast(sv, i)
        # base rule for the sign: expanding up-rate of 7-day returns over days <= origin - 7
        past = sv["fwd_r7"][: max(0, i - 7 + 1)].drop_nulls().drop_nans().to_numpy()
        rec["p_up"] = float((past > 0).mean()) if len(past) else float("nan")
        for arm, feats in (("crypto", CRYPTO_FEATS), ("macro", CRYPTO_FEATS + MACRO_FEATS)):
            an = pick(upto, feats)
            if an is None:
                rec[f"{arm}_ok"] = False
                continue
            rec[f"{arm}_ok"] = True
            rec[f"{arm}_rv7_med"] = float(np.median(an["rv7h"].to_numpy()))
            rec[f"{arm}_r7_mean"] = float(np.mean(an["fwd_r7"].to_numpy()))
            rec[f"{arm}_dates"] = [str(x) for x in an["d"].to_list()]
        rows.append(rec)
        o += timedelta(days=7)
    return pl.DataFrame(rows, infer_schema_length=None)


def stats_an1(w: pl.DataFrame) -> dict:
    out = {}
    for seg in ("llm_in_sample", "clean_holdout"):
        g = w.filter((pl.col("segment") == seg) & pl.col("crypto_ok"))
        v, fa, fh = g["rv7"].to_numpy(), g["crypto_rv7_med"].to_numpy(), g["har"].to_numpy()
        dq = qlike(v, fa) - qlike(v, fh)
        t = nw_t(dq, 1)
        out[seg] = {"n": t["n"], "qlike_analog": float(np.mean(qlike(v, fa))), "qlike_har": float(np.mean(qlike(v, fh))),
                    "mean_d": t["mean"], "t": t["t"], "p_lt": t["p_lt"], "p_gt": t["p_gt"],
                    "share_analog_better": float((dq < 0).mean()),
                    "mz_corr_log_analog": float(np.corrcoef(np.log(v), np.log(fa))[0, 1]),
                    "mz_corr_log_har": float(np.corrcoef(np.log(v), np.log(fh))[0, 1]),
                    "first": str(g["origin"].min()), "last": str(g["origin"].max())}
    i, h = out["llm_in_sample"], out["clean_holdout"]
    if i["mean_d"] < 0 and i["t"] < -2:
        v_is = "supports"
    elif i["mean_d"] > 0 and i["t"] > 2:
        v_is = "contradicts"
    else:
        v_is = "inconclusive"
    if v_is == "supports" and h["mean_d"] < 0 and h["p_lt"] < 0.05:
        v_ho = "supports"
    elif v_is == "contradicts":
        v_ho = "contradicts" if h["mean_d"] > 0 else "inconclusive"
    else:
        v_ho = "inconclusive"
    overall = "supports" if v_ho == "supports" else ("contradicts" if v_is == "contradicts" else "inconclusive")
    out["verdict"] = {"llm_in_sample": v_is, "clean_holdout": v_ho, "overall": overall}
    return out


def stats_an2(w: pl.DataFrame) -> dict:
    out = {"arms": {}}
    for arm in ("crypto", "macro"):
        a = {}
        for seg in ("llm_in_sample", "clean_holdout"):
            g = w.filter((pl.col("segment") == seg) & pl.col(f"{arm}_ok"))
            real = np.sign(g["fwd_r7"].to_numpy())
            pa = np.sign(g[f"{arm}_r7_mean"].to_numpy())
            pb = np.where(g["p_up"].to_numpy() >= 0.5, 1.0, -1.0)
            keep = real != 0
            ha = (pa == real)[keep].astype(float)
            hb = (pb == real)[keep].astype(float)
            t = nw_t(ha - hb, 1)
            ic = stats.spearmanr(g[f"{arm}_r7_mean"].to_numpy(), g["fwd_r7"].to_numpy())
            a[seg] = {"n": int(keep.sum()), "hit_analog": float(ha.mean()), "hit_base": float(hb.mean()), "mean_x": t["mean"], "t": t["t"],
                      "p_gt": t["p_gt"], "p_lt": t["p_lt"], "rank_ic": float(ic.statistic), "rank_ic_p": float(ic.pvalue),
                      "first": str(g["origin"].min()) if g.height else None}
        out["arms"][arm] = a
    p_is = {arm: out["arms"][arm]["llm_in_sample"]["p_gt"] for arm in out["arms"]}
    p_ho = {arm: out["arms"][arm]["clean_holdout"]["p_gt"] for arm in out["arms"]}
    from ai_trader.research.untested1.common import holm
    h_is, h_ho = holm(p_is), holm(p_ho)
    out["holm_is"], out["holm_ho"] = h_is, h_ho
    sup_is = [arm for arm in out["arms"] if out["arms"][arm]["llm_in_sample"]["mean_x"] > 0 and out["arms"][arm]["llm_in_sample"]["t"] > 2 and h_is[arm] < 0.05]
    con_is = all(out["arms"][arm]["llm_in_sample"]["mean_x"] < 0 and out["arms"][arm]["llm_in_sample"]["t"] < -2 for arm in out["arms"])
    v_is = "supports" if sup_is else ("contradicts" if con_is else "inconclusive")
    sup_ho = [arm for arm in sup_is if out["arms"][arm]["clean_holdout"]["mean_x"] > 0 and h_ho[arm] < 0.05]
    v_ho = "supports" if sup_ho else ("contradicts" if con_is else "inconclusive")
    out["verdict"] = {"llm_in_sample": v_is, "clean_holdout": v_ho,
                      "overall": "supports" if sup_ho else ("contradicts" if con_is else "inconclusive")}
    return out


def run() -> dict:
    sv = build()
    w = walk(sv)
    w.write_parquet(ROOT / "data" / "research" / "untested1" / "an_walk.parquet")
    res = {"as_of": AS_OF, "origins": w.height, "segments": w["segment"].value_counts().to_dicts(),
           "macro_first_ok": str(w.filter(pl.col("macro_ok"))["origin"].min()) if w["macro_ok"].any() else None,
           "H-AN1": stats_an1(w), "H-AN2": stats_an2(w)}
    save_json("an_results.json", res)
    return res


if __name__ == "__main__":
    import json
    r = run()
    print(json.dumps(r, indent=1, default=str)[:6000])
