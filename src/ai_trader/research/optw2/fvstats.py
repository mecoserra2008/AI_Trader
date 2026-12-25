"""OPTW2 section B statistics (H-OPTW2-B1 .. B7) from the fv calibration outputs and the surface rows.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optw2.fvstats -> data/research/optw2/fv_results.json
"""

from __future__ import annotations

import json
import math
from datetime import date

import numpy as np
import polars as pl

from ai_trader.research import opx_surface as X
from ai_trader.research.optw2 import books as BK
from ai_trader.research.optw2 import cost as CO
from ai_trader.research.optw2 import stats as ST
from ai_trader.research.optw2 import surface as SF

FV = SF.OUT / "fv"
MODELS = {"svi": "iv_svi", "heston": "iv_hes", "bates": "iv_bat"}


def load(kind: str, coin: str) -> pl.DataFrame:
    fs = sorted(FV.glob(f"{coin}_*_{kind}.parquet"))
    if not fs:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in fs], how="diagonal_relaxed").unique(maintain_order=True)


def daily_rmse(oos: pl.DataFrame, target: str) -> pl.DataFrame:
    """Per (cal_day, horizon): RMSE (vol pts) per model on the common set; persistence on its own common set."""
    o = oos.filter(pl.col(target).is_not_null() & pl.col(target).is_finite())
    com = o.filter(pl.col("iv_svi").is_finite() & pl.col("iv_hes").is_finite() & pl.col("iv_bat").is_finite())
    agg = [((pl.col(c) - pl.col(target)) ** 2).mean().sqrt().mul(100).alias(f"rmse_{m}") for m, c in MODELS.items()]
    a = com.group_by("cal_day", "horizon").agg(*agg, pl.len().alias("n_common"))
    pc = o.filter(pl.col("iv_prev").is_finite() & pl.col("iv_svi").is_finite() & pl.col("iv_hes").is_finite() & pl.col("iv_bat").is_finite())
    b = pc.group_by("cal_day", "horizon").agg(((pl.col("iv_prev") - pl.col(target)) ** 2).mean().sqrt().mul(100).alias("rmse_prev"),
                                               *[((pl.col(c) - pl.col(target)) ** 2).mean().sqrt().mul(100).alias(f"rmse_{m}_p") for m, c in MODELS.items()],
                                               pl.len().alias("n_prev"))
    cov = o.group_by("cal_day", "horizon").agg(*[pl.col(c).is_finite().mean().alias(f"cov_{m}") for m, c in MODELS.items()], pl.len().alias("n_all"))
    return a.join(b, on=["cal_day", "horizon"], how="left").join(cov, on=["cal_day", "horizon"], how="left")


def pooled_by_day(per_coin: dict[str, pl.DataFrame], col: str) -> tuple[np.ndarray, list[date]]:
    parts = [d.select("cal_day", pl.col(col).alias(c)) for c, d in per_coin.items() if col in d.columns]
    if not parts:
        return np.array([]), []
    j = parts[0]
    for p in parts[1:]:
        j = j.join(p, on="cal_day", how="full", coalesce=True)
    j = j.sort("cal_day")
    M = j.select([c for c in j.columns if c != "cal_day"]).to_numpy().astype(float)
    with np.errstate(all="ignore"):
        return np.nanmean(M, axis=1), j["cal_day"].to_list()


def comp_stats(x: np.ndarray, days: list[date]) -> dict:
    st = ST.seg_stats(-x, days, 5, 365.0)        # registered direction: X - Y < 0  ->  test -(X - Y) > 0
    for s in st.values():
        if np.isfinite(s.get("mean", np.nan)):
            s["mean_diff"] = -s["mean"]
    i, h = st["IS"], st["HO"]
    sup = i["mean"] > 0 and i["p"] < 0.05 and h["mean"] > 0 and h["p"] < 0.05
    con = i["mean"] < 0 and i["p_neg"] < 0.05 and h["mean"] <= 0
    st["verdict"] = "supports" if sup else ("contradicts" if con else "inconclusive")
    return st


def b123(oos: dict[str, pl.DataFrame]) -> dict:
    out = {}
    for target in ("iv_mark", "iv_vwap"):
        dr = {c: daily_rmse(o, target) for c, o in oos.items() if o.height}
        for hz in ("h1", "d1"):
            per = {c: d.filter(pl.col("horizon") == hz).with_columns((pl.col("rmse_bates") - pl.col("rmse_svi")).alias("bat_svi"),
                                                                    (pl.col("rmse_heston") - pl.col("rmse_svi")).alias("hes_svi"),
                                                                    (pl.col("rmse_bates") - pl.col("rmse_heston")).alias("bat_hes"),
                                                                    (pl.col("rmse_svi_p") - pl.col("rmse_prev")).alias("svi_prev"),
                                                                    (pl.col("rmse_bates_p") - pl.col("rmse_prev")).alias("bat_prev")) for c, d in dr.items()}
            res = {}
            for col in ("bat_svi", "hes_svi", "bat_hes", "svi_prev", "bat_prev"):
                x, days = pooled_by_day(per, col)
                res[col] = comp_stats(x, days)
            lev = {}
            for c, d in per.items():
                for s, m in (("IS", pl.col("cal_day") < ST.CUT), ("HO", pl.col("cal_day") >= ST.CUT)):
                    dd = d.filter(m)
                    lev[f"{c}_{s}"] = {k: float(dd[k].mean()) for k in ("rmse_svi", "rmse_heston", "rmse_bates", "rmse_prev", "cov_svi", "cov_heston", "cov_bates", "n_common")
                                       if k in dd.columns and dd.height}
            res["levels"] = lev
            out[f"{target}|{hz}"] = res
    return out


def b4(params: dict[str, pl.DataFrame], b13: dict) -> dict:
    out = {}
    for c, p in params.items():
        for m in ("svi", "heston", "bates"):
            q = p.filter(pl.col("model") == m).sort("day")
            if q.height == 0:
                continue
            r = {}
            for s, msk in (("IS", pl.col("day") < ST.CUT), ("HO", pl.col("day") >= ST.CUT)):
                qq = q.filter(msk)
                if qq.height == 0:
                    continue
                r[s] = {"days": qq.height, "fail_rate": float(qq["fail"].mean()), "at_bound": float(qq["at_bound"].mean()),
                        "rmse_is_median_volpts": float(qq["rmse_is"].median() * 100)}
                if m != "svi":
                    chg = {}
                    for nm in ("v0", "kappa", "theta", "xi", "rho", "lam", "muJ", "dJ"):
                        if nm in qq.columns and qq[nm].is_not_null().any():
                            v = qq[nm].to_numpy().astype(float)
                            dv = np.abs(np.diff(v)) if nm in ("rho", "muJ") else np.abs(np.diff(np.log(np.maximum(v, 1e-6))))
                            chg[nm] = {"median": float(np.nanmedian(v)), "med_abs_daily_change": float(np.nanmedian(dv)), "p90_abs_change": float(np.nanpercentile(dv, 90))}
                    r[s]["params"] = chg
            out[f"{c}|{m}"] = r
    # fit for quoting: failure <= 5 % and next-hour mark RMSE <= SVI + 0.25 vol pts, IS and HO
    lev = b13.get("iv_mark|h1", {}).get("levels", {})
    fq = {}
    for m in ("heston", "bates", "svi"):
        ok = True
        for c in params:
            for s in ("IS", "HO"):
                f = out.get(f"{c}|{m}", {}).get(s, {}).get("fail_rate", 1.0)
                L = lev.get(f"{c}_{s}", {})
                gap = L.get(f"rmse_{m}", np.nan) - L.get("rmse_svi", np.nan)
                if not (f <= 0.05 and np.isfinite(gap) and gap <= 0.25):
                    ok = False
        fq[m] = ok
    out["fit_for_quoting"] = fq
    return out


def b56(isr: dict[str, pl.DataFrame]) -> dict:
    from scipy.special import ndtr

    out = {}
    daily_rows = []
    for m, col in MODELS.items():
        slopes, nets_tk, nets_mk = {}, {}, {}
        for c, d in isr.items():
            if d.height == 0:
                continue
            d = d.filter(pl.col(col).is_finite() & pl.col("iv_mark").is_finite()).with_columns((pl.col("iv_mark") - pl.col(col)).alias("r"))
            nx = d.select("instrument", (pl.col("day") - pl.duration(days=1)).alias("day"), pl.col("r").alias("r1"), pl.col("last_mark").alias("mk1"),
                          pl.col("F").alias("F1"), pl.col("last_index").alias("S1"), pl.col("tau").alias("tau1"), pl.col("iv_mark").alias("iv1"), pl.col("strike").alias("K1"))
            j = d.join(nx, on=["instrument", "day"], how="inner")
            # daily cross-sectional slope
            sl = []
            for (dd,), g in j.group_by(["day"]):
                if g.height >= 10:
                    x, y = g["r"].to_numpy(), (g["r1"] - g["r"]).to_numpy()
                    vx = np.var(x)
                    if vx > 0:
                        sl.append((dd, float(np.cov(x, y, ddof=0)[0, 1] / vx)))
            slopes[c] = pl.DataFrame(sl, schema=["cal_day", "slope"], orient="row")
            # costs
            K = j["strike"].to_numpy().astype(float)
            F = j["F"].to_numpy().astype(float)
            S = j["last_index"].to_numpy().astype(float)
            tau = j["tau"].to_numpy().astype(float)
            iv = j["iv_mark"].to_numpy().astype(float)
            mid0 = j["last_mark"].to_numpy() * F
            mid1 = j["mk1"].to_numpy() * j["F1"].to_numpy()
            days = j["day"].to_list()
            h0 = np.empty(len(K))
            h1 = np.empty(len(K))
            for dd in set(days):
                msk = np.array([x == dd for x in days])
                h0[msk] = CO.half_vec(c, dd, mid0[msk], float(np.median(S[msk])), K[msk], F[msk], tau[msk] * 365, iv[msk], 8)
                h1[msk] = CO.half_vec(c, dd, mid1[msk], float(np.median(S[msk])), j["K1"].to_numpy()[msk].astype(float), j["F1"].to_numpy()[msk],
                                      np.maximum(j["tau1"].to_numpy()[msk] * 365, 0.25), j["iv1"].to_numpy()[msk], 8)
            vg = j["vega"].to_numpy().astype(float)
            r0, r1 = j["r"].to_numpy(), j["r1"].to_numpy()
            qual = np.abs(r0) >= (h0 + h1) / np.maximum(vg, 1e-9)
            with np.errstate(all="ignore"):
                v = iv * np.sqrt(tau)
                d1 = (np.log(F / K) + 0.5 * v * v) / v
                ad = np.abs(np.where(j["cp"].to_numpy() == "C", ndtr(d1), ndtr(d1) - 1.0))
            pf = np.array([BK.fill_p(t * 365, a, "buy" if rr < 0 else "sell") for t, a, rr in zip(tau, ad, r0, strict=True)])
            gross = -np.sign(r0) * (r1 - r0) * vg
            ntk = (gross - h0 - h1) / S * 1e4
            nmk = (gross - (1 - 2 * pf) * h0 - h1) / S * 1e4
            q = pl.DataFrame({"cal_day": days, "tk": ntk, "mk": nmk, "q": qual})
            q = q.filter(pl.col("q") & pl.col("tk").is_finite())
            nets_tk[c] = q.group_by("cal_day").agg(pl.col("tk").mean(), pl.len().alias("n"))
            daily_rows.append(q.group_by("cal_day").agg(pl.col("tk").sum().alias("tk_sum"), pl.col("mk").sum().alias("mk_sum"), pl.len().alias("n"))
                              .with_columns(pl.lit(m).alias("model"), pl.lit(c).alias("coin")))
            nets_mk[c] = q.group_by("cal_day").agg(pl.col("mk").mean())
        x, days = pooled_by_day(slopes, "slope")
        st5 = ST.seg_stats(-x, days, 5, 365.0)
        i, h = st5["IS"], st5["HO"]
        v5 = "supports" if (i["mean"] > 0 and i["p"] < 0.05 and h["mean"] > 0 and h["p"] < 0.05) else (
            "contradicts" if (i["mean"] < 0 and i["p_neg"] < 0.05) else "inconclusive")
        xt, dt = pooled_by_day(nets_tk, "tk")
        xm, dm = pooled_by_day(nets_mk, "mk")
        s6t = ST.seg_stats(xt, dt, 5, 365.0)
        s6m = ST.seg_stats(xm, dm, 5, 365.0)
        out[m] = {"B5": {"stats_neg_slope": st5, "mean_slope_IS": -i["mean"] if np.isfinite(i["mean"]) else None, "verdict": v5},
                  "B6_taker": {"stats_bp": s6t, **ST.verdict(s6t)}, "B6_maker": {"stats_bp": s6m, **ST.verdict(s6m)},
                  "B6_rows_per_day": {c: float(d["n"].mean()) for c, d in nets_tk.items() if d.height}}
    if daily_rows:
        pl.concat(daily_rows).write_parquet(SF.OUT / "b6_daily.parquet")
    return out


def b7() -> dict:
    """Parity forward vs trade-IV-implied forward (all usable 07 rows) and vs the lake SVI 30d basis; ATM IV difference."""
    from ai_trader.research.tcal.analyse import svi_daily

    out = {}
    for c in ("BTC", "ETH"):
        r = SF.load_rows(c, hours=(7,), usable_only=True, columns=["day", "expiry", "tau", "strike", "cp", "F", "F_trade", "last_index", "last_mark", "iv_mark"])
        r = r.with_columns((pl.col("F_trade") / pl.col("F")).log().mul(1e4).alias("d_bp"), (pl.col("tau") * 365).alias("dte"))
        r = r.with_columns(pl.when(pl.col("dte") <= 2).then(pl.lit("<=2d")).when(pl.col("dte") <= 10).then(pl.lit("3-10d"))
                           .when(pl.col("dte") <= 45).then(pl.lit("11-45d")).otherwise(pl.lit(">45d")).alias("tb"))
        snap = r.filter(pl.col("d_bp").is_finite()).group_by("day", "expiry", "tb").agg(pl.col("d_bp").median())
        res = {}
        for (tb,), g in snap.group_by(["tb"]):
            x = g["d_bp"].to_numpy()
            res[tb] = {"n_snap": len(x), "median_bp": float(np.median(x)), "iqr_bp": float(np.percentile(x, 75) - np.percentile(x, 25)),
                       "share_within_5bp": float(np.mean(np.abs(x) <= 5))}
        sv = svi_daily(c).select(pl.col("d").alias("day"), pl.col("iv_basis_ann_30").alias("b30"))
        a = r.join(sv, on="day", how="inner").filter((pl.col("strike") / pl.col("F")).log().abs() < 0.05)
        a = a.with_columns((pl.col("last_index") * (pl.col("b30") * pl.col("tau")).exp()).alias("F_perp"))
        a = a.with_columns((pl.col("F_perp") / pl.col("F")).log().mul(1e4).alias("perp_bp"))
        ivp = X.implied_vol(a["last_mark"].to_numpy() * a["F_perp"].to_numpy(), a["F_perp"].to_numpy(), a["strike"].to_numpy(), a["tau"].to_numpy(),
                            np.where(a["cp"].to_numpy() == "C", 1.0, -1.0))
        a = a.with_columns(pl.Series("d_iv", (ivp - a["iv_mark"].to_numpy()) * 100))
        perp = {}
        for lo, hi, nm in ((5, 9, "7d"), (25, 35, "30d")):
            g = a.filter((pl.col("dte") >= lo) & (pl.col("dte") <= hi) & pl.col("d_iv").is_finite())
            if g.height:
                perp[nm] = {"n": g.height, "median_perp_minus_parity_bp": float(g["perp_bp"].median()),
                            "median_abs_ivdiff_volpts": float(g["d_iv"].abs().median()), "p90_abs_ivdiff_volpts": float(g["d_iv"].abs().quantile(0.9))}
        out[c] = {"trade_iv_vs_parity": res, "perp_basis_vs_parity": perp}
    return out


def main() -> int:
    oos = {c: load("oos", c) for c in ("BTC", "ETH")}
    isr = {c: load("is", c) for c in ("BTC", "ETH")}
    prm = {c: load("params", c) for c in ("BTC", "ETH")}
    oos = {c: v for c, v in oos.items() if v.height}
    isr = {c: v for c, v in isr.items() if v.height}
    prm = {c: v for c, v in prm.items() if v.height}
    R = {"coverage": {c: {"days": int(p.filter(pl.col("model") == "svi").height), "first": str(p["day"].min()), "last": str(p["day"].max())} for c, p in prm.items()}}
    R["B123"] = b123(oos)
    R["B4"] = b4(prm, R["B123"])
    R["B56"] = b56(isr)
    R["B7"] = b7()
    (SF.OUT / "fv_results.json").write_text(json.dumps(R, indent=1, default=lambda o: str(o) if isinstance(o, date) else float(o)), encoding="utf-8")
    print(json.dumps({k: R["B123"][k]["bat_svi"]["verdict"] for k in R["B123"]}, indent=1))
    _ = math
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
