"""INTAKE3 GEX / NBP analysis (H-IN3-01..06, D-IN3-2, D-IN3-4) from the built tables (gex, perp, optday).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.intake3.analyse
      -> data/research/intake3/opt.json, opt_streams.parquet, opt_panel.parquet
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research.intake3 import common as C
from ai_trader.research.optw3 import common as CM

GVARS = {"G": "GEXn", "G_cov": "GEXn_cov", "G_nb": "GEXn_nb", "G_near": "GEXn_near"}


def coin_panel(coin: str) -> pd.DataFrame:
    f = pd.read_parquet(C.OUT / f"flow_{coin}.parquet").set_index("day")
    p = pd.read_parquet(C.OUT / f"perp_{coin}.parquet").set_index("day")
    o = pd.read_parquet(C.OUT / f"optdays_{coin}.parquet")
    o["day"] = pd.to_datetime(o["day"])
    o = o.set_index("day")
    s = pd.read_parquet(C.OUT / f"straddle_{coin}.parquet")
    s["day"] = pd.to_datetime(s["day"])
    s = s.set_index("day")
    d = f.join(p, how="left").join(o[["rv1", "sig1", "w1", "tau1", "ok"]], how="left")
    d["strad"] = (s["net_hier"] / CM.CAP).reindex(d.index)
    d["strad_gross"] = (s["gross_mid"] / CM.CAP).reindex(d.index)
    for g, n in GVARS.items():
        d[n] = d[g] / d["adv7"]
    d["regime"] = C.trailing_quantile_regime(d["GEXn"].to_numpy(), 90, 60)
    d["nbpz"] = d["nbp"] / d["nbp"].abs().shift(1).rolling(30, min_periods=25).mean()
    d["nbpz_all"] = d["nbp_all"] / d["nbp_all"].abs().shift(1).rolling(30, min_periods=25).mean()
    d["nbp_reg"] = C.trailing_quantile_regime(d["nbpz"].to_numpy(), 90, 60)
    d["y_rv"] = np.log(d["rv1"])
    d["logiv"] = np.log(d["sig1"] ** 2)
    d["y_vr"] = np.log(d["vr"])
    d["vr_lag"] = d["y_vr"].shift(1)
    ld = np.log(d["dvol"])
    d["dlv_next"] = ld.shift(-1) - ld
    d["dlv"] = ld - ld.shift(1)
    d["dlv_lag"] = d["dlv"].shift(1)
    d["logdvol"] = ld
    d["logdvol_lag"] = ld.shift(1)
    d["absr"] = d["r_prev"].abs()
    d["r_prev_lag"] = d["r_prev"].shift(1)
    d["absr_lag"] = d["absr"].shift(1)
    d["coin"] = coin
    d = d[d.index >= pd.Timestamp(C.SAMPLE0)]
    d["seg"] = np.where(d.index < pd.Timestamp(C.CUT), "IS", "HO")
    # winsorise the regressors at each coin's IS 1 / 99 % points (applied to both segments)
    for n in list(GVARS.values()) + ["nbpz", "nbpz_all"]:
        is_ = d.loc[d.seg == "IS", n].dropna()
        lo, hi = is_.quantile(0.01), is_.quantile(0.99)
        d[n + "_w"] = d[n].clip(lo, hi)
    return d


def stacked(P: pd.DataFrame, y: str, x: str, ctrls: list[str], seg: str, shift: int = 0) -> dict:
    """Common slope on x, coin-specific intercepts and controls; DK (lag 5) by day. Per-coin NW slopes too."""
    rows = []
    for coin, d in P.groupby("coin"):
        d = d[d.seg == seg].copy()
        if shift:
            d[x] = np.roll(d[x].to_numpy(), shift)
        rows.append(d)
    D = pd.concat(rows)
    D = D[[y, x, *ctrls, "coin"]].replace([np.inf, -np.inf], np.nan).dropna()
    coins = sorted(D.coin.unique())
    cols = [D[x].to_numpy()]
    for c in coins:
        m = (D.coin == c).to_numpy(float)
        cols.append(m)
        cols += [m * D[k].to_numpy() for k in ctrls]
    X = np.column_stack(cols)
    gid = np.asarray((D.index - pd.Timestamp("2000-01-01")).days, dtype=np.int64)
    o = C.ols_hac(D[y].to_numpy(), X, gid, 5)
    res = {"b": float(o["b"][0]), "se": float(o["se"][0]), "t": float(o["t"][0]), "n": o["n"], "T": o["T"]}
    if shift:
        return res
    res["per_coin"] = {}
    for c in coins:
        dc = D[D.coin == c]
        Xc = np.column_stack([dc[x].to_numpy(), np.ones(len(dc)), *[dc[k].to_numpy() for k in ctrls]])
        oc = C.ols_hac(dc[y].to_numpy(), Xc, None, 5)
        res["per_coin"][c] = {"b": float(oc["b"][0]), "t": float(oc["t"][0]), "n": oc["n"]}
    return res


def judged(res: dict, sign: int) -> dict:
    pr, pw = C.p_one(res["t"], sign)
    same = all(np.sign(v["b"]) == sign for v in res.get("per_coin", {}).values())
    v = C.verdict(res["b"], pr, pw)
    if v == "supports" and not same:
        v = "inconclusive"
    return {**res, "p_right": pr, "p_wrong": pw, "all_coins_same_sign": bool(same), "verdict": v}


def shift_placebo(P, y, x, ctrls, obs: float, sign: int) -> dict:
    bs = [stacked(P, y, x, ctrls, "IS", shift=30 * k)["b"] for k in range(1, 12)]
    bs = np.array(bs)
    rank = float((sign * bs >= sign * obs).mean())
    return {"b_shift": bs.tolist(), "median": float(np.median(bs)), "rank_p": rank}


def mgexp(P: pd.DataFrame, rng) -> tuple[pd.Series, dict, pd.DataFrame]:
    trades = []
    for coin, d in P.groupby("coin"):
        b4 = pd.read_parquet(C.OUT / f"bars4h_{coin}.parquet").set_index("t")
        for day, row in d.iterrows():
            R = row["regime"]
            if not np.isfinite(R) or R == 0:
                continue
            t8 = C.ms_of(day.date(), 8)
            for k in range(2, 7):
                tp, tk = t8 + 4 * C.H_MS * (k - 2), t8 + 4 * C.H_MS * (k - 1)
                if tp not in b4.index or tk not in b4.index:
                    continue
                prev, cur, sg = b4.at[tp, "r"], b4.at[tk, "r"], b4.at[tk, "sig30"]
                if not (np.isfinite(prev) and np.isfinite(cur) and np.isfinite(sg)) or abs(prev) <= sg:
                    continue
                pos = -np.sign(prev) if R > 0 else np.sign(prev)
                trades.append({"day": day, "coin": coin, "regime": R, "pos": pos, "r": cur, "gross": pos * cur, "net": pos * cur - C.TAKER_RT,
                               "seg": row["seg"]})
    T = pd.DataFrame(trades)
    daily = T.groupby("day").net.sum()
    res = {}
    for s in ("IS", "HO"):
        t = T[T.seg == s]
        dd = t.groupby("day").net.sum()
        allday = daily.loc[daily.index.isin(P[P.seg == s].index)]
        res[s] = {"trades": int(len(t)), "net_per_trade_bp": float(t.net.mean() * 1e4) if len(t) else None,
                  "gross_per_trade_bp": float(t.gross.mean() * 1e4) if len(t) else None,
                  "daily_net": C.nw_mean(dd.to_numpy(), 5), "per_coin_net_bp": {c: float(g.net.mean() * 1e4) for c, g in t.groupby("coin")},
                  "per_regime_gross_bp": {str(int(k)): float(g.gross.mean() * 1e4) for k, g in t.groupby("regime")},
                  "days_with_trades": int(len(dd)), "n_days_all": int(len(allday))}
        if s == "IS" and len(t):
            r = t.r.to_numpy()
            null = np.array([np.mean(rng.choice([-1.0, 1.0], len(r)) * r) for _ in range(500)])
            res[s]["side_null_p_gross"] = float((null >= t.gross.mean()).mean())
    idx = pd.date_range(P.index.min(), P.index.max(), freq="D")
    return daily.reindex(idx).fillna(0.0), res, T


def strad_stream(P: pd.DataFrame, mask_col: str | None) -> tuple[pd.Series, dict]:
    d = P[["strad", "strad_gross", "seg", "regime", "nbp_reg", "coin"]].copy()
    if mask_col is not None:
        d = d[d[mask_col] == 1]
    d = d.dropna(subset=["strad"])
    day = d.groupby(level=0).agg(strad=("strad", "mean"), gross=("strad_gross", "mean"), seg=("seg", "first"))
    res = {}
    for s in ("IS", "HO"):
        x = day[day.seg == s]
        res[s] = {"days": int(len(x)), "net": C.nw_mean(x.strad.to_numpy(), 5), "gross_mid": C.nw_mean(x.gross.to_numpy(), 5),
                  "per_coin_net": {c: float(g.strad.mean()) for c, g in d[d.seg == s].groupby("coin")}}
    idx = pd.date_range(P.index.min(), P.index.max(), freq="D")
    return day.strad.reindex(idx).fillna(0.0), res


def run() -> dict:
    rng = np.random.default_rng(C.SEED)
    P = pd.concat([coin_panel(c) for c in C.COINS])
    P.to_parquet(C.out("opt_panel.parquet"))
    out = {"sample": {c: {"days": int((P.coin == c).sum()), "IS": int(((P.coin == c) & (P.seg == "IS")).sum())} for c in C.COINS}}
    rv_c = ["har_d", "har_w", "har_m", "logiv"]
    vr_c = ["vr_lag", "logiv", "har_d"]
    nb_c = ["dlv", "logdvol", "r_prev", "absr"]
    nb_c0 = ["dlv_lag", "logdvol_lag", "r_prev_lag", "absr_lag"]
    for hid, y, ctrls in (("H-IN3-01", "y_rv", rv_c), ("H-IN3-02", "y_vr", vr_c)):
        r = {}
        for s in ("IS", "HO"):
            r[s] = judged(stacked(P, y, "GEXn_w", ctrls, s), -1)
        r["placebo"] = shift_placebo(P, y, "GEXn_w", ctrls, r["IS"]["b"], -1)
        r["variants"] = {n: {s: judged(stacked(P, y, n + "_w", ctrls, s), -1) for s in ("IS", "HO")} for n in GVARS.values() if n != "GEXn"}
        out[hid] = r
    # D-IN3-2 diagnostics
    diag = {}
    for c, d in P.groupby("coin"):
        di = d[d.seg == "IS"]
        diag[c] = {"share_G_pos_IS": float((di.G > 0).mean()), "share_G_pos_HO": float((d[d.seg == "HO"].G > 0).mean()),
                   "share_pre_mean_IS": float(di.share_pre.mean()), "share_pre_2025Q1": float(di.loc[:"2025-03-31", "share_pre"].mean()),
                   "corr_variants_IS": {n: float(di[["GEXn", n]].corr().iloc[0, 1]) for n in GVARS.values() if n != "GEXn"},
                   "rv_over_iv_by_regime_IS": {str(int(k)): float((np.exp(g.y_rv) / (g.sig1 ** 2 / 365)).median()) for k, g in di.groupby("regime") if np.isfinite(k)}}
    out["D-IN3-2"] = diag
    # monetisations
    s3, out["H-IN3-03"], T = mgexp(P, rng)
    s4, out["H-IN3-04"] = strad_stream(P, "regime")
    sall, out["straddle_all_days"] = strad_stream(P, None)
    s6, out["H-IN3-06"] = strad_stream(P, "nbp_reg")
    # NBP
    r5 = {s: judged(stacked(P, "dlv_next", "nbpz_w", nb_c, s), -1) for s in ("IS", "HO")}
    r5["blocks_included"] = {s: judged(stacked(P, "dlv_next", "nbpz_all_w", nb_c, s), -1) for s in ("IS", "HO")}
    out["H-IN3-05"] = r5
    out["D-IN3-4"] = {"excl_blocks": {s: stacked(P, "dlv", "nbpz_w", nb_c0, s) for s in ("IS", "HO")},
                      "incl_blocks": {s: stacked(P, "dlv", "nbpz_all_w", nb_c0, s) for s in ("IS", "HO")}}
    T.to_parquet(C.out("mgexp_trades.parquet"))
    pd.DataFrame({"M-GEXP": s3, "M-GEXV": s4, "M-NBP": s6, "STRAD-ALL": sall}).to_parquet(C.out("opt_streams.parquet"))
    C.out("opt.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    run()
    print("done", flush=True)
