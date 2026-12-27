"""INTAKE3 VCF (H-IN3-10..13): volatility-control fund rebalancing flow from the public S&P DJI risk-control 10 % rule.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -W ignore -m ai_trader.research.intake3.vcf
      -> data/research/intake3/vcf.json, vcf_streams.parquet

E_t = min(1.5, 0.10 / sigma_{t-2}), sigma = sqrt(252 max(EWMA_0.94, EWMA_0.97) of r^2); f_t = E_t - E_{t-1} is known at the
close of t-1. Target: z_t = r_t / sigma_daily_{t-1}.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ai_trader.research.intake3 import common as C

IS_A, IS_B = "2010-01-01", "2026-06-30"
ERA_A, ERA_B = "1990-01-01", "2007-12-31"
HO_A = "2026-07-01"


def load_close(kind: str) -> pd.Series:
    if kind == "SPX":
        d = pd.read_parquet(C.ROOT / "data" / "raw" / "ext" / "intake1" / "IDX_GSPC_1d.parquet")
        s = pd.Series(d.close.to_numpy(float), index=pd.to_datetime(d.ts).dt.tz_localize(None).dt.normalize())
    else:
        d = pd.read_parquet(C.ROOT / "data" / "research" / "trendsr" / "raw" / "IX_STOXX50E.parquet")
        s = pd.Series(d.close.to_numpy(float), index=pd.to_datetime(d.date))
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[s > 0].dropna()


def flow_frame(close: pd.Series) -> pd.DataFrame:
    r = np.log(close).diff().dropna()
    x = r.to_numpy()
    vs, vl = np.empty(len(x)), np.empty(len(x))
    seed = float(np.mean(x[:20] ** 2))
    a, b = seed, seed
    for i, v in enumerate(x):
        a = 0.94 * a + 0.06 * v * v
        b = 0.97 * b + 0.03 * v * v
        vs[i], vl[i] = a, b
    sd_d = np.sqrt(np.maximum(vs, vl))
    sig = sd_d * math.sqrt(252)
    df = pd.DataFrame({"r": x, "sd_d": sd_d, "sig": sig}, index=r.index)
    df["E"] = np.minimum(1.5, 0.10 / df["sig"].shift(2))
    df["f"] = df["E"].diff()
    df["fz"] = df["f"] / df["f"].shift(1).rolling(252, min_periods=200).std()
    df["z"] = df["r"] / df["sd_d"].shift(1)
    df["z_lag"] = df["z"].shift(1)
    df["z_next"] = df["z"].shift(-1)
    return df.iloc[40:]


def reg(df: pd.DataFrame, lo, hi, y: str = "z") -> dict:
    d = df.loc[lo:hi, [y, "fz", "z_lag"]].dropna()
    if len(d) < 50:
        return {"n": int(len(d))}
    X = np.column_stack([np.ones(len(d)), d.fz, d.z_lag])
    o = C.ols_hac(d[y].to_numpy(), X, None, 5)
    return {"n": o["n"], "b": float(o["b"][1]), "se": float(o["se"][1]), "t": float(o["t"][1]), "r2": o["r2"],
            "p_pos": C.p_one(float(o["t"][1]), +1)[0], "p_neg": C.p_one(float(o["t"][1]), +1)[1]}


def placebo(df: pd.DataFrame, lo, hi, obs: float, n: int = 20) -> dict:
    d = df.loc[lo:hi, ["z", "fz", "z_lag"]].dropna()
    bs = []
    for j in range(1, n + 1):
        fz = np.roll(d.fz.to_numpy(), 252 * j % len(d))
        X = np.column_stack([np.ones(len(d)), fz, d.z_lag])
        bs.append(float(C.ols_hac(d.z.to_numpy(), X, None, 5)["b"][1]))
    bs = np.array(bs)
    return {"b_placebo_median": float(np.median(bs)), "rank_p": float((bs >= obs).mean()), "n": n}


def mvcf(df: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    from ai_trader.research.trendsr import data as D

    es = D.roll_frame("ES", mode="cal")
    tk, cls, tier, ccy, mult, tick, months, anchor = D.UNIVERSE["ES"]
    r_es = np.log1p(es["r_cc"].astype(float))
    kside = ((tick * mult + D.COMMISSION_SIDE) / (es["close"].astype(float) * mult)).shift(1)
    a = df["fz"].abs()
    thr = a.shift(1).rolling(252, min_periods=200).quantile(0.8)
    sel = (a > thr) & df["f"].ne(0)
    pos = np.sign(df["f"]).where(sel, 0.0)
    j = pd.DataFrame({"pos": pos, "r": r_es.reindex(df.index), "k": kside.reindex(df.index)}).dropna()
    j["gross"] = j.pos * j.r
    j["net"] = j.gross - 2 * j.k * (j.pos != 0)
    tr = j[j.pos != 0]
    out = {}
    for nm, (lo, hi) in (("IS", (IS_A, IS_B)), ("HO", (HO_A, "2026-12-31"))):
        t = tr.loc[lo:hi]
        o = {"trades": int(len(t)), "net": C.nw_mean(t.net.to_numpy(), 5), "gross": C.nw_mean(t.gross.to_numpy(), 5),
             "cost_bp_mean": float(2 * t.k.mean() * 1e4) if len(t) else None}
        if nm == "IS" and len(t):
            g = t.gross.to_numpy()
            rr = t.r.to_numpy()
            null = np.array([np.mean(rng.choice([-1.0, 1.0], len(rr)) * rr) for _ in range(500)])
            o["null_p"] = float((null >= g.mean()).mean())
        out[nm] = o
    return j, out


def run() -> dict:
    res, streams = {}, {}
    rng = np.random.default_rng(C.SEED)
    for kind in ("SPX", "STOXX"):
        df = flow_frame(load_close(kind))
        r = {"IS": reg(df, IS_A, IS_B), "HO": reg(df, HO_A, "2026-12-31"), "ERA": reg(df, ERA_A, ERA_B),
             "reversal_next_IS": reg(df, IS_A, IS_B, "z_next"), "first": str(df.index[0].date())}
        if kind == "SPX":
            r["placebo"] = placebo(df, IS_A, IS_B, r["IS"]["b"])
            e1, e0 = r["IS"], r["ERA"]
            dz = (e1["b"] - e0["b"]) / math.sqrt(e1["se"] ** 2 + e0["se"] ** 2)
            r["era_diff"] = {"diff": e1["b"] - e0["b"], "z": dz, "p_pos": C.p_one(dz, 1)[0], "p_neg": C.p_one(dz, 1)[1]}
            r["sub"] = {k: reg(df, a, b) for k, (a, b) in {"2010-2014": ("2010-01-01", "2014-12-31"), "2015-2019": ("2015-01-01", "2019-12-31"),
                                                            "2020-2026H1": ("2020-01-01", IS_B)}.items()}
            j, m = mvcf(df, rng)
            r["M-VCF"] = m
            streams["M-VCF"] = j["net"]
            streams["M-VCF|gross"] = j["gross"]
            r["flow_desc"] = {"sd_f_IS": float(df.loc[IS_A:IS_B, "f"].std()), "share_cap_IS": float((df.loc[IS_A:IS_B, "E"] >= 1.5).mean())}
        res[kind] = r
    pd.DataFrame(streams).to_parquet(C.out("vcf_streams.parquet"))
    C.out("vcf.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    print("done", list(run()), flush=True)
