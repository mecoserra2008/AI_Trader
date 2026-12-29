"""MICRO statistics (registered 82a5790). Every function reads the derived caches only (LIQPIT minute cache, MICRO 3 s
cache, MICRO event files); no lake 3 s reads. Outputs go to scratchpad/micro/out/<id>.json.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.micro.stats min1|min4|min2|mkh|ofix|d0
"""

from __future__ import annotations

import math
import sys
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.micro import common as C

LN110 = math.log(1.10)


# ====================================================================== helpers
def instruments() -> pl.DataFrame:
    return pl.read_parquet(C.DATA / "instruments.parquet").sort("symbol", "known_ts")


def asof_table(day_starts: list[datetime]) -> pl.DataFrame:
    """Per (symbol, day): the latest linear snapshot known at the start of the day (symbol_type, tick, interval)."""
    ins = instruments().select("symbol", "symbol_type", "tick_size", "funding_interval_min", "known_ts")
    g = pl.DataFrame({"day": day_starts}).with_columns(pl.col("day").dt.cast_time_unit("us").dt.replace_time_zone("UTC"))
    ins = ins.with_columns(pl.col("known_ts").dt.cast_time_unit("us").dt.convert_time_zone("UTC")).sort("known_ts")
    syms = ins.select("symbol").unique()
    grid = g.join(syms, how="cross").sort("day")
    return grid.join_asof(ins, left_on="day", right_on="known_ts", by="symbol", strategy="backward")


def days() -> list[datetime]:
    out, d = [], C.DAY0
    while d < C.END:
        out.append(d)
        d += timedelta(days=1)
    return out


def part_test(daily: pl.DataFrame, col: str, mu0: float, lag: int, tdist: bool, direction: str) -> dict:
    out = {}
    for part in ("A", "B"):
        x = daily.filter(pl.col("part") == part).sort("key")[col].to_numpy()
        r = C.nw_test(x, lag, mu0, tdist)
        r["p_dir"] = r["p_gt"] if direction == "gt" else r["p_lt"]
        r["p_opp"] = r["p_lt"] if direction == "gt" else r["p_gt"]
        out[part] = r
    return out


# ====================================================================== H-MIN-1, -1a, -1s
def min1() -> dict:
    from ai_trader.research.liqpit import common as LC

    at = asof_table(days())
    sym_days, prof = [], []
    for f in sorted(LC.MIN_DIR.glob("*.parquet")):
        day = datetime.fromisoformat(f.stem).replace(tzinfo=C.UTC)
        info = at.filter(pl.col("day") == day).select("symbol", "symbol_type", "funding_interval_min")
        crypto = info.filter(pl.col("symbol_type").is_in(list(C.CRYPTO_TYPES)))
        m = (pl.read_parquet(f, columns=["symbol", "ts", "sp_w", "sp_c", "d25_w", "d25_c"])
             .join(crypto, on="symbol", how="inner")
             .filter(pl.col("sp_c") >= 10)
             .with_columns(pl.col("ts").dt.minute().alias("k"), pl.col("ts").dt.hour().cast(pl.Int32).alias("h"),
                           pl.col("funding_interval_min").fill_null(480))
             .with_columns(pl.when(pl.col("funding_interval_min") <= 0).then(480).otherwise(pl.col("funding_interval_min")).alias("I"))
             .with_columns(((pl.col("h") * 60) % pl.col("I") == 0).alias("fh"),
                           (pl.col("sp_w") / pl.col("sp_c")).alias("S"),
                           pl.when(pl.col("d25_c") >= 10).then(pl.col("d25_w") / pl.col("d25_c")).otherwise(None).alias("D25")))
        m = m.with_columns(pl.when(pl.col("D25") > 0).then(pl.col("S") / 2 + 25 * 10_000 / pl.col("D25")).otherwise(None).alias("SF"))
        # spread profile per (symbol, k)
        pk = m.group_by("symbol", "k").agg((pl.col("sp_w").sum() / pl.col("sp_c").sum()).alias("Sk"), pl.len().alias("nk"))
        ok = (pk.group_by("symbol").agg(pl.col("nk").sum().alias("n"), pl.col("nk").min().alias("nmin"), pl.len().alias("nk60"),
                                        pl.col("Sk").median().alias("Smed"))
              .filter((pl.col("n") >= 1152) & (pl.col("nmin") >= 12) & (pl.col("nk60") == 60)))
        s01 = m.filter(pl.col("k") <= 1).group_by("symbol").agg((pl.col("sp_w").sum() / pl.col("sp_c").sum()).alias("S01"))
        s01f = (m.filter((pl.col("k") <= 1) & pl.col("fh")).group_by("symbol")
                .agg((pl.col("sp_w").sum() / pl.col("sp_c").sum()).alias("S01f"), pl.len().alias("nf")))
        # shortfall profile
        ms_ = m.filter(pl.col("SF").is_not_null())
        sk = ms_.group_by("symbol", "k").agg(pl.col("SF").mean().alias("SFk"), pl.len().alias("nk"))
        oks = (sk.group_by("symbol").agg(pl.col("nk").sum().alias("n_s"), pl.col("nk").min().alias("nmin_s"),
                                         pl.len().alias("nk60_s"), pl.col("SFk").median().alias("SFmed"))
               .filter((pl.col("n_s") >= 1152) & (pl.col("nmin_s") >= 12) & (pl.col("nk60_s") == 60)))
        sf01 = ms_.filter(pl.col("k") <= 1).group_by("symbol").agg(pl.col("SF").mean().alias("SF01"))
        r = (ok.join(s01, on="symbol", how="left").join(s01f, on="symbol", how="left")
             .join(crypto.select("symbol", "funding_interval_min"), on="symbol", how="left")
             .join(oks.join(sf01, on="symbol", how="left"), on="symbol", how="left")
             .with_columns((pl.col("S01") / pl.col("Smed")).log().alias("R"),
                           pl.when(pl.col("nf") >= 3).then((pl.col("S01f") / pl.col("Smed")).log()).otherwise(None).alias("Rf"),
                           (pl.col("SF01") / pl.col("SFmed")).log().alias("Rs"),
                           pl.lit(day).alias("day")))
        sym_days.append(r.select("day", "symbol", "funding_interval_min", "R", "Rf", "Rs"))
        prof.append(pk.join(ok.select("symbol", "Smed"), on="symbol", how="inner")
                    .with_columns((pl.col("Sk") / pl.col("Smed")).log().alias("lr"), pl.lit(day).alias("day"))
                    .select("day", "symbol", "k", "lr"))
        del m
    SD = pl.concat(sym_days)
    PR = pl.concat(prof)
    SD.write_parquet(C.guard(C.DATA / "min1_symdays.parquet"))
    PR.write_parquet(C.guard(C.DATA / "min1_profile.parquet"))
    out = {}

    def daily(col: str, sub: pl.DataFrame) -> pl.DataFrame:
        return (sub.filter(pl.col(col).is_not_null() & pl.col(col).is_finite()).group_by("day")
                .agg(pl.col(col).mean().alias("D"), pl.len().alias("n_sym")).filter(pl.col("n_sym") >= 20).sort("day"))

    for hid, col in (("H-MIN-1", "R"), ("H-MIN-1a", "Rf"), ("H-MIN-1s", "Rs")):
        res = {}
        for label, sub in (("primary", SD),
                           ("no_dup", SD.filter((pl.col("day") < C.DUP0) | (pl.col("day") >= C.DUP1)))):
            dd = daily(col, sub)
            dd = dd.with_columns(pl.Series("part", C.part_of(dd["day"].dt.epoch("ms").to_numpy())),
                                 pl.col("day").alias("key"))
            res[label] = part_test(dd, "D", LN110, 5, True, "gt")
            res[label]["n_symdays"] = {p: int(sub.filter(pl.col(col).is_not_null() & (pl.Series(C.part_of(sub["day"].dt.epoch("ms").to_numpy())) == p))
                                                .height) for p in ("A", "B")}
            res[label]["days"] = {p: dd.filter(pl.col("part") == p)["day"].dt.strftime("%m-%d").to_list() for p in ("A", "B")}
            res[label]["mean_ratio_pct"] = {p: (math.exp(res[label][p]["mean"]) - 1) * 100 if res[label][p]["mean"] is not None else None
                                            for p in ("A", "B")}
        out[hid] = res
    # descriptive profile
    PRp = PR.with_columns(pl.Series("part", C.part_of(PR["day"].dt.epoch("ms").to_numpy())))
    prof_d = (PRp.group_by("part", "day", "k").agg(pl.col("lr").mean()).group_by("part", "k").agg(pl.col("lr").mean().alias("mean_lr"))
              .sort("part", "k"))
    desc = {}
    for p in ("A", "B", "all"):
        q = (prof_d.filter(pl.col("part") == p) if p != "all" else
             PRp.group_by("day", "k").agg(pl.col("lr").mean()).group_by("k").agg(pl.col("lr").mean().alias("mean_lr"))).sort("k")
        v = dict(zip(q["k"].to_list(), q["mean_lr"].to_list()))
        cheap = sorted(v, key=lambda k: v[k])[:6]
        desc[p] = {"profile_pct": {k: (math.exp(x) - 1) * 100 for k, x in v.items()},
                   "cheapest_decile": cheap, "cheapest_mean_pct": (math.exp(np.mean([v[k] for k in cheap])) - 1) * 100,
                   "k09_pct": (math.exp(v.get(9, float("nan"))) - 1) * 100, "k39_pct": (math.exp(v.get(39, float("nan"))) - 1) * 100,
                   "top5": sorted(v, key=lambda k: -v[k])[:5]}
    # by funding interval
    byI = {}
    for I in (60, 240, 480):
        syms = SD.filter(pl.col("funding_interval_min") == I).select("day", "symbol")
        q = PRp.join(syms, on=["day", "symbol"], how="inner").group_by("day", "k").agg(pl.col("lr").mean()).group_by("k") \
            .agg(pl.col("lr").mean().alias("m")).sort("k")
        if q.height:
            byI[I] = {"n_symdays": syms.height, "k0_pct": (math.exp(q.filter(pl.col("k") == 0)["m"][0]) - 1) * 100,
                      "k1_pct": (math.exp(q.filter(pl.col("k") == 1)["m"][0]) - 1) * 100}
    out["descriptive"] = {"profile": desc, "by_interval": byI,
                          "symbols": {p: int(SD.filter(pl.Series(C.part_of(SD["day"].dt.epoch("ms").to_numpy())) == p)
                                             .filter(pl.col("R").is_not_null())["symbol"].n_unique()) for p in ("A", "B")}}
    C.save("min1.json", out)
    return out


# ====================================================================== H-MIN-4
def min4() -> dict:
    from ai_trader.research.micro import events as E

    fund = pl.read_parquet(C.DATA / "funding.parquet").sort("symbol", "T")
    rows = []
    for pair in C.MIN4_PAIRS:
        spot_sym = next(s for s, p in C.PERP_OF.items() if p == pair)
        a, b = E.load_book("linear", pair), E.load_book("spot", spot_sym)
        if a.height == 0 or b.height == 0:
            continue
        bs = np.log(E.usable_mid(a)) - np.log(E.usable_mid(b))
        n = len(bs)
        ok = np.isfinite(bs)
        cs = np.r_[0.0, np.cumsum(np.where(ok, bs, 0.0))]
        cn = np.r_[0, np.cumsum(ok)]

        def B(x_ms: int) -> float:
            j = (x_ms - C.ms(C.DAY0)) // C.S3            # candles [j - 20, j) = [x - 60 s, x)
            if j - 20 < 0 or j > n:
                return float("nan")
            k = cn[j] - cn[j - 20]
            return float((cs[j] - cs[j - 20]) / k) if k >= 10 else float("nan")

        f = fund.filter(pl.col("symbol") == pair).with_columns(pl.col("rate").shift(1).alias("prev_rate"),
                                                               pl.col("known_ts").shift(1).alias("prev_known"))
        for T, pr, pk in zip(f["T"].to_list(), f["prev_rate"].to_list(), f["prev_known"].to_list()):
            if T < C.DAY0 or T >= C.END or pr is None or pr == 0 or pk is None or pk > T:
                continue
            s = 1.0 if pr > 0 else -1.0
            t = C.ms(T)
            b0, b1, b2 = B(t - 30 * 60_000), B(t), B(t + 30 * 60_000)
            rows.append({"pair": pair, "T": t, "s": s, "pre": 1e4 * s * (b1 - b0), "post": 1e4 * s * (b2 - b1)})
        del a, b
    R = pl.DataFrame(rows)
    R.write_parquet(C.guard(C.DATA / "min4_events.parquet"))
    out = {"n_pair_settlements": R.height, "share_longs_pay": float((R["s"] > 0).mean())}
    for label, sub in (("primary", R), ("no_dup", R.filter(pl.Series(~C.in_dup(R["T"].to_numpy()))))):
        res = {}
        for leg, direction in (("pre", "lt"), ("post", "gt")):
            cl = (sub.filter(pl.col(leg).is_not_null() & pl.col(leg).is_finite()).group_by("T")
                  .agg(pl.col(leg).mean().alias("x"), pl.len().alias("n")).sort("T"))
            cl = cl.with_columns(pl.Series("part", C.part_of(cl["T"].to_numpy())), pl.col("T").alias("key"))
            res[leg] = part_test(cl, "x", 0.0, 3, False, direction)
            res[leg]["n_pairs"] = {p: int(sub.filter((pl.Series(C.part_of(sub["T"].to_numpy())) == p) & pl.col(leg).is_finite()).height)
                                   for p in ("A", "B")}
        out[label] = res
    pr = out["primary"]
    out["decisive_p"] = max(pr[leg][p]["p_dir"] for leg in ("pre", "post") for p in ("A", "B"))
    out["per_pair_mean"] = {p: {"pre": float(g["pre"].mean()), "post": float(g["post"].mean()), "n": g.height}
                            for (p,), g in R.filter(pl.col("pre").is_finite() & pl.col("post").is_finite()).group_by("pair")}
    C.save("min4.json", out)
    return out


# ====================================================================== event-file helpers
def read_ev(cat: str, sym: str, cols: list[str]) -> pl.DataFrame:
    """An event file with NaN markouts turned into nulls (registered: a markout is MISSING when mid(t+k) is not usable, so
    the event drops out of that horizon only; NaN would poison polars means and drop whole book-hours)."""
    e = pl.read_parquet(C.EV / cat / f"{sym}.parquet", columns=cols)
    return e.with_columns([pl.col(c).fill_nan(None) for c in e.columns if e.schema[c] in (pl.Float32, pl.Float64)])


def ev_books(cat: str) -> list[str]:
    return sorted(p.stem for p in (C.EV / cat).glob("*.parquet"))


def crypto_set() -> set[str]:
    ins = instruments().group_by("symbol").agg(pl.col("symbol_type").last())
    return set(ins.filter(pl.col("symbol_type").is_in(list(C.CRYPTO_TYPES)))["symbol"].to_list())


def hourly_pool(H: pl.DataFrame, col: str) -> pl.DataFrame:
    """H: per (book, hour) means -> equal-weight mean over books per hour, with part."""
    p = H.filter(pl.col(col).is_not_null() & pl.col(col).is_finite()).group_by("hour").agg(pl.col(col).mean().alias("x")).sort("hour")
    return p.with_columns(pl.Series("part", C.part_of((p["hour"] * C.MS_H).to_numpy())), pl.col("hour").alias("key"))


# ====================================================================== H-L2-OFIX
def ofix() -> dict:
    cryp = crypto_set()
    hs = [f"m{h}" for h in C.HORIZONS]
    rows, med = [], {}
    books = [("linear", s) for s in ev_books("linear") if s not in C.TIER_A] + [("spot", s) for s in ev_books("spot")]
    for cat, s in books:
        e = read_ev(cat, s, ["ms", "late", *hs])
        e = e.with_columns((pl.col("m3600") - pl.col("m300")).alias("inc"), (pl.col("ms") // C.MS_H).alias("hour"))
        for variant, sub in (("primary", e), ("no_late", e.filter(~pl.col("late")))):
            rows.append(sub.group_by("hour").agg([pl.col(c).mean() for c in [*hs, "inc"]] + [pl.col("inc").is_not_null().sum().alias("n")])
                        .with_columns(pl.lit(f"{cat}:{s}").alias("book"), pl.lit(cat).alias("cat"),
                                      pl.lit((cat == "spot") or (s in cryp)).alias("crypto"), pl.lit(variant).alias("variant")))
        med[f"{cat}:{s}"] = {p: float(e.filter(pl.Series(C.part_of(e["ms"].to_numpy())) == p)["inc"].drop_nulls().median() or float("nan"))
                             for p in ("A", "B")}
    H = pl.concat(rows)
    H.write_parquet(C.guard(C.DATA / "ofix_hourly.parquet"))
    out = {"n_books": {"linear": sum(1 for c, _ in books if c == "linear"), "spot": sum(1 for c, _ in books if c == "spot")}}
    P = H.filter(pl.col("variant") == "primary")
    out["n_events_inc"] = {p: int(P.filter(pl.Series(C.part_of((P["hour"] * C.MS_H).to_numpy())) == p)["n"].sum()) for p in ("A", "B")}
    subsets = {"primary": P, "no_late": H.filter(pl.col("variant") == "no_late"),
               "no_dup": P.filter(pl.Series(~C.in_dup((P["hour"] * C.MS_H).to_numpy()))),
               "linear_only": P.filter(pl.col("cat") == "linear"), "spot_only": P.filter(pl.col("cat") == "spot"),
               "crypto_only": P.filter(pl.col("crypto"))}
    for k, sub in subsets.items():
        out[k] = part_test(hourly_pool(sub, "inc"), "x", 0.0, 6, False, "lt")
    curve = {}
    for p in ("A", "B"):
        c = {}
        for h in C.HORIZONS:
            q = hourly_pool(P, f"m{h}").filter(pl.col("part") == p)
            c[h] = float(q["x"].mean())
        curve[p] = {"bp": c, "argmax_s": max(c, key=lambda h: c[h])}
    out["curve"] = curve
    for cat in ("linear", "spot"):
        out[f"curve_{cat}"] = {p: {h: float(hourly_pool(P.filter(pl.col("cat") == cat), f"m{h}").filter(pl.col("part") == p)["x"].mean())
                                   for h in C.HORIZONS} for p in ("A", "B")}
    v = np.array([x["B"] for x in med.values() if np.isfinite(x["B"])])
    out["per_book_median_inc"] = {"B_median_of_medians": float(np.median(v)) if len(v) else None,
                                  "B_share_negative": float((v < 0).mean()) if len(v) else None, "n": int(len(v))}
    out["decisive_p"] = max(out["primary"]["A"]["p_dir"], out["primary"]["B"]["p_dir"])
    C.save("ofix.json", out)
    return out


# ====================================================================== H-MIN-2
def min2() -> dict:
    cols = ["ms", "sign", "absz", "m30", "m60", "m300", "liq_same", "liq_any3", "taker_same"]
    pairs = []
    stats = {"liq_events": 0, "liq_events_paired": 0, "fallback": 0}
    for s in ev_books("linear"):
        e = read_ev("linear", s, cols)
        if e.height == 0 or e["liq_same"].sum() == 0:
            continue
        e = e.with_columns(pl.Series("part", C.part_of(e["ms"].to_numpy())), (pl.col("ms") // C.MS_H).alias("hour"),
                           (pl.col("ms") // 86_400_000).alias("dayn"))
        e = e.with_columns(((pl.col("absz").rank("ordinal").over("part") - 1) * 10 // pl.len().over("part")).alias("dec"))
        e = e.with_columns(pl.when(pl.col("taker_same") > 0).then(pl.col("liq_same") / pl.col("taker_same")).otherwise(None).alias("L"))
        liq = e.filter(pl.col("L") >= 0.5)
        ctl = e.filter(~pl.col("liq_any3"))
        stats["liq_events"] += liq.height
        if liq.height == 0:
            continue
        res = {}
        for m in ("m30", "m60", "m300"):
            ch = ctl.filter(pl.col(m).is_not_null()).group_by("hour", "sign", "dec").agg(pl.col(m).mean().alias("c_h"))
            cd = ctl.filter(pl.col(m).is_not_null()).group_by("dayn", "sign", "dec").agg(pl.col(m).mean().alias("c_d"))
            q = (liq.filter(pl.col(m).is_not_null()).join(ch, on=["hour", "sign", "dec"], how="left")
                 .join(cd, on=["dayn", "sign", "dec"], how="left")
                 .with_columns(pl.coalesce("c_h", "c_d").alias("c"), pl.col("c_h").is_null().alias("fb"))
                 .filter(pl.col("c").is_not_null())
                 .with_columns((pl.col(m) - pl.col("c")).alias("d")))
            res[m] = q.select("hour", "part", "ms", "d", "fb")
        q = res["m60"]
        stats["liq_events_paired"] += q.height
        stats["fallback"] += int(q["fb"].sum())
        for m, q in res.items():
            pairs.append(q.with_columns(pl.lit(m).alias("h"), pl.lit(s).alias("symbol")))
    P = pl.concat(pairs)
    P.write_parquet(C.guard(C.DATA / "min2_pairs.parquet"))
    out = {"counts": stats}
    for m in ("m60", "m30", "m300"):
        sub = P.filter(pl.col("h") == m)
        for label, ss in (("primary", sub), ("no_dup", sub.filter(pl.Series(~C.in_dup(sub["ms"].to_numpy()))))):
            cl = ss.group_by("hour").agg(pl.col("d").mean().alias("x"), pl.len().alias("n")).sort("hour")
            cl = cl.with_columns(pl.Series("part", C.part_of((cl["hour"] * C.MS_H).to_numpy())), pl.col("hour").alias("key"))
            r = part_test(cl, "x", 0.0, 2, False, "lt")
            r["n_pairs"] = {p: int(ss.filter(pl.col("part") == p).height) for p in ("A", "B")}
            r["n_symbols"] = int(ss["symbol"].n_unique())
            out[f"{m}_{label}"] = r
    pr = out["m60_primary"]
    out["decisive_p"] = max(pr["A"]["p_dir"], pr["B"]["p_dir"])
    out["floor_met"] = bool(all(pr[p]["mean"] is not None and pr[p]["mean"] <= -0.3 for p in ("A", "B")))
    C.save("min2.json", out)
    return out


# ====================================================================== H-L2-MKH
def mkh() -> dict:
    import json

    from scipy import stats as st

    from ai_trader.research.liqpit import common as LC

    traits = {}
    for line in (C.OUT / "events_log.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["book"].startswith("linear:"):
            traits[r["book"][7:]] = r.get("traits_A") or {}
    ys = {}
    for s in ev_books("linear"):
        if s in C.TIER_A:
            continue
        e = read_ev("linear", s, ["ms", "m30", "m60"]).filter(pl.col("m30").is_not_null())
        e = e.with_columns(pl.Series("part", C.part_of(e["ms"].to_numpy())))
        a, b = e.filter(pl.col("part") == "A"), e.filter(pl.col("part") == "B")
        if a.height >= 200 and b.height >= 200:
            ys[s] = {"yA": float(a["m30"].mean()), "yB": float(b["m30"].mean()), "nA": a.height, "nB": b.height,
                     "yA60": float(a["m60"].mean()), "yB60": float(b["m60"].mean())}
    coins = sorted(ys)
    # Part A spread in ticks and depth25 from the LIQPIT minute cache (minutes before SPLIT)
    at = asof_table(days()).select("day", "symbol", "tick_size")
    tk, dp = {s: [] for s in coins}, {s: [] for s in coins}
    for f in sorted(LC.MIN_DIR.glob("*.parquet")):
        day = datetime.fromisoformat(f.stem).replace(tzinfo=C.UTC)
        if day >= C.SPLIT:
            continue
        m = (pl.read_parquet(f, columns=["symbol", "ts", "sp_w", "sp_c", "d25_w", "d25_c", "mid"])
             .filter(pl.col("symbol").is_in(coins))
             .join(at.filter(pl.col("day") == day).select("symbol", "tick_size"), on="symbol", how="left"))
        a = m.filter((pl.col("sp_c") >= 10) & pl.col("tick_size").is_not_null() & (pl.col("tick_size") > 0) & pl.col("mid").is_not_null())
        a = a.with_columns((pl.col("sp_w") / pl.col("sp_c") * pl.col("mid") / 1e4 / pl.col("tick_size")).alias("ticks"))
        for (s,), g in a.group_by("symbol"):
            tk[s].append(g["ticks"].to_numpy())
        d = m.filter(pl.col("d25_c") >= 10).with_columns((pl.col("d25_w") / pl.col("d25_c")).alias("D25"))
        for (s,), g in d.group_by("symbol"):
            dp[s].append(g["D25"].to_numpy())
    rows = []
    for s in coins:
        t = traits.get(s, {})
        ticks = np.concatenate(tk[s]) if tk[s] else np.array([])
        dep = np.concatenate(dp[s]) if dp[s] else np.array([])
        rows.append({"symbol": s, **ys[s], "bu_t": t.get("bu_sum", 0) / t["nt_sum"] if t.get("nt_sum") else np.nan,
                     "ticks": float(np.median(ticks)) if len(ticks) else np.nan,
                     "med_trade": t.get("med_trade") or np.nan, "n_dep": int(len(dep)),
                     "D25": float(np.median(dep)) if len(dep) >= 100 else np.nan})
    T = pl.DataFrame(rows)
    T = T.with_columns((pl.col("med_trade") / pl.col("D25")).alias("tr_dep"))
    med_trdep = float(T["tr_dep"].drop_nulls().drop_nans().median())
    n_imp = int(T["tr_dep"].is_null().sum() + T["tr_dep"].is_nan().sum())
    T = T.with_columns(pl.when(pl.col("tr_dep").is_nan() | pl.col("tr_dep").is_null()).then(med_trdep).otherwise(pl.col("tr_dep")).alias("tr_dep"))
    T.write_parquet(C.guard(C.DATA / "mkh_coins.parquet"))
    yA, yB = T["yA"].to_numpy(), T["yB"].to_numpy()
    n = len(yA)
    rho = float(st.spearmanr(yA, yB).statistic)
    rng = np.random.default_rng(C.SEED)
    boots = np.empty(10_000)
    for i in range(10_000):
        idx = rng.integers(0, n, n)
        boots[i] = st.spearmanr(yA[idx], yB[idx]).statistic
    boots = np.nan_to_num(boots, nan=0.0)
    p_i = (1 + (boots <= 0.3).sum()) / 10_001
    p_i_contra = (1 + (boots >= 0.3).sum()) / 10_001
    lo5 = float(np.quantile(boots, 0.05))
    comp_i = bool(rho >= 0.5 and lo5 > 0.3)
    # (ii) OLS with HC3
    ok = np.isfinite(T["bu_t"].to_numpy()) & (T["bu_t"].to_numpy() > 0) & np.isfinite(T["ticks"].to_numpy()) & (T["ticks"].to_numpy() > 0)
    X = np.column_stack([np.ones(ok.sum()), np.log(T["bu_t"].to_numpy()[ok]), np.log(T["ticks"].to_numpy()[ok]),
                         np.log(T["tr_dep"].to_numpy()[ok])])
    y = yB[ok]
    beta, se = ols_hc3(X, y)
    df = len(y) - X.shape[1]
    tb = beta[1] / se[1]
    p_ii = float(st.t.cdf(tb, df))
    p_ii_contra = float(1 - st.t.cdf(tb, df))
    bu_uni, se_uni = ols_hc3(X[:, :2], y)
    rho60 = float(st.spearmanr(T["yA60"].to_numpy(), T["yB60"].to_numpy()).statistic)
    worst = T.sort("yA").head(8).select("symbol", "yA", "yB", "nA", "nB").rows()
    cry = np.array([s in crypto_set() for s in T["symbol"].to_list()])
    okc = ok & cry
    bc, sc = ols_hc3(X[cry[ok]], y[cry[ok]]) if okc.sum() > 8 else (np.full(4, np.nan), np.full(4, np.nan))
    crypto_only = {"n": int(cry.sum()), "rho": float(st.spearmanr(yA[cry], yB[cry]).statistic),
                   "beta_bu": float(bc[1]), "t_bu": float(bc[1] / sc[1]), "beta_ticks": float(bc[2]), "t_ticks": float(bc[2] / sc[2])}
    out = {"n_coins": n, "n_reg": int(ok.sum()), "n_trdep_imputed": n_imp, "rho": rho, "boot_lo5": lo5,
           "boot_hi95": float(np.quantile(boots, 0.95)), "p_i": float(p_i), "p_i_contra": float(p_i_contra), "comp_i_pass": comp_i,
           "beta": beta.tolist(), "se_hc3": se.tolist(), "t_bu": float(tb), "p_ii": p_ii, "p_ii_contra": p_ii_contra,
           "decisive_p": max(float(p_i), p_ii), "univariate_bu": {"beta": float(bu_uni[1]), "se": float(se_uni[1])},
           "rho_60s": rho60, "most_negative_A": worst, "crypto_only": crypto_only,
           "pooled_mean_yA": float(yA.mean()), "pooled_mean_yB": float(yB.mean()), "sd_yA": float(yA.std()), "sd_yB": float(yB.std())}
    C.save("mkh.json", out)
    return out


def ols_hc3(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    h = np.einsum("ij,jk,ik->i", X, XtX, X)
    w = (e / (1 - h)) ** 2
    V = XtX @ (X.T * w) @ X @ XtX
    return b, np.sqrt(np.diag(V))


# ====================================================================== D-MIC-0a / 0b and coverage
def d0() -> dict:
    from scipy import stats as st

    H = pl.concat([pl.read_parquet(f) for cat in ("linear", "spot") for f in sorted((C.DATA / "hours" / cat).glob("*.parquet"))])
    H = H.with_columns((pl.col("n_good") / 1200).alias("compl"),
                       pl.when(pl.col("n_present") > 0).then(pl.col("trades") / pl.col("n_present")).otherwise(None).alias("tpc"),
                       (pl.col("lm1") - pl.col("lm0")).abs().alias("absr"))
    H = H.with_columns((pl.col("tpc") / pl.col("tpc").median().over("symbol", "cat")).alias("rel_act"))
    pres = H.filter(pl.col("n_present") > 0)
    pa = pres.filter(pl.col("rel_act").is_not_null() & pl.col("rel_act").is_finite())
    rho_act = st.spearmanr(pa["compl"].to_numpy(), pa["rel_act"].to_numpy()).statistic
    ok = pres.filter(pl.col("absr").is_not_null() & pl.col("absr").is_finite())
    rho_r = st.spearmanr(ok["compl"].to_numpy(), ok["absr"].to_numpy()).statistic
    dec = (pa.with_columns(pl.col("rel_act").qcut(10, labels=[str(i) for i in range(10)]).alias("d"))
           .group_by("d").agg(pl.col("compl").mean(), pl.len()).sort("d"))
    mk = (H.group_by("hour").agg(pl.col("compl").mean().alias("c"), pl.col("rel_act").median().alias("a")).filter(pl.col("a").is_not_null()))
    rho_mkt = st.spearmanr(mk["c"].to_numpy(), mk["a"].to_numpy()).statistic
    a = {"symbol_hours_present": pres.height, "mean_completeness_present": float(pres["compl"].mean()),
         "share_hours_complete_ge_0.95": float((pres["compl"] >= 0.95).mean()),
         "spearman_compl_vs_rel_activity": float(rho_act), "spearman_compl_vs_abs_hour_return": float(rho_r),
         "completeness_by_activity_decile": dec.rows(), "spearman_hour_mean_compl_vs_market_activity": float(rho_mkt)}
    R = pl.concat([pl.read_parquet(f) for f in sorted((C.DATA / "liqratio").glob("*.parquet"))])
    rb = R.filter(pl.col("liq_buy") > 0)["r_buy"].to_numpy()
    rs = R.filter(pl.col("liq_sell") > 0)["r_sell"].to_numpy()
    r = np.r_[rb, rs]
    fin = r[np.isfinite(r)]
    b = {"liq_candles": R.height, "side_obs": int(len(r)), "share_ratio_gt1": float((r > 1).mean()),
         "share_no_same_side_taker": float(np.isinf(r).mean()), "share_candle_absent_from_flow": float((~R["present"]).mean()),
         "ratio_quantiles": {q: float(np.quantile(fin, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)}}
    cov = {}
    for cat in ("linear", "spot"):
        for p in ("A", "B"):
            q = H.filter((pl.col("cat") == cat) & (pl.Series(C.part_of((H["hour"] * C.MS_H).to_numpy())) == p) & (pl.col("n_present") > 0))
            cov[f"{cat}_{p}"] = {"books": int(q["symbol"].n_unique()), "book_hours": q.height}
    out = {"D-MIC-0a": a, "D-MIC-0b": b, "coverage": cov}
    C.save("d0.json", out)
    return out


if __name__ == "__main__":
    import json

    r = globals()[sys.argv[1]]()
    print(json.dumps(C.jsonable(r), indent=1)[:6000])
