"""TRT-TRENDFUND: is a coin's funding drag on trend-side positions a trait (persistent half to half beyond its mean
|funding|)?

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name v1ccost --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v1ccost.trendfund test

Panel: the allperp broad panel (data/research/allperp, Bybit USDT perps listed since 2024-12 incl. delisted ones), crypto
types only (universe type '' or 'innovation'). Per coin and UTC day t: s_t = sign(ln C_{t-1} / C_{t-31}) from 1d closes known
at the day's open, funding_t = sum of settled rates in (D_t, D_t + 1 day], paid_t = s_t x funding_t (common.trend_side_daily).
Per half h of a segment: d_h = mean paid_t, m_h = mean |funding_t| over the coin's eligible days in h. A coin enters a
segment iff both halves have eligible days >= 50 % of the half's calendar days. Statistic: partial Spearman of d_1 and d_2
given the ranks of m_1 and m_2 (common.trait_test). `test` refuses before the premise passed (RB-1).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from ai_trader.research.v1ccost import common as C


def panel(counts_only: bool = False) -> dict:
    u = json.loads((C.ALLP / "universe.json").read_text(encoding="utf-8"))["symbols"]
    cands = sorted(s for s, v in u.items() if v.get("type", "") in C.CRYPTO_TYPES)
    series, dupf, dupk = {}, 0, 0
    for s in cands:
        pf, pk = C.ALLP / "funding" / f"{s}.parquet", C.ALLP / "kline_1d" / f"{s}.parquet"
        if not (pf.exists() and pk.exists()):
            continue
        f = pl.read_parquet(pf, columns=["ts", "rate"])
        k = pl.read_parquet(pk, columns=["ts", "close"])
        dupf += f.height - f["ts"].n_unique()
        dupk += k.height - k["ts"].n_unique()
        f = f.unique("ts", keep="last").sort("ts")
        k = k.unique("ts", keep="last").sort("ts")
        if f.height == 0 or k.height < C.TREND_DAYS + 2:
            continue
        series[s] = C.trend_side_daily(k["ts"].to_numpy(), k["close"].to_numpy(), f["ts"].to_numpy(), f["rate"].to_numpy())

    def days_median(coins, g):
        v = []
        for s in coins:
            for a, b in C.HALVES[g]:
                d = series[s]["day"]
                v.append(int(((d >= C.ms(a)) & (d < C.ms(b))).sum()))
        return float(np.median(v)) if v else None

    return {"n_candidates": len(cands), "n_with_data": len(series), "dup_funding": int(dupf), "dup_kline": int(dupk), "series": series,
            "days_median": days_median}


def half_mask(day: np.ndarray, a, b) -> np.ndarray:
    return (day >= C.ms(a)) & (day < C.ms(b))


def eligible(pan: dict, g: str) -> list[str]:
    out = []
    for s, x in pan["series"].items():
        ok = True
        for a, b in C.HALVES[g]:
            need = C.MIN_DAY_SHARE * (b - a).days
            if half_mask(x["day"], a, b).sum() < max(need, 1):
                ok = False
                break
        if ok:
            out.append(s)
    return sorted(out)


def coin_stats(x: dict, g: str) -> dict:
    out = {}
    for h, (a, b) in enumerate(C.HALVES[g], 1):
        m = half_mask(x["day"], a, b)
        out[f"d{h}"] = float(np.mean(x["paid"][m]))
        out[f"m{h}"] = float(np.mean(np.abs(x["funding"][m])))
        out[f"n{h}"] = int(m.sum())
        out[f"long_share{h}"] = float(np.mean(x["sign"][m] > 0))
    return out


def test() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("RB-1: premise.json all_pass is not true; TRT-TRENDFUND refuses to run")
    pan = panel()
    res: dict = {"segments": {}, "rho_min": C.RHO_MIN}
    for g in ("IS", "HO"):
        coins = eligible(pan, g)
        if len(coins) != pr["counts"]["panel"][g]:
            raise SystemExit(f"RB-1: eligible coins {len(coins)} differ from the premise's {pr['counts']['panel'][g]} ({g})")
        st = pl.DataFrame([{"symbol": s} | coin_stats(pan["series"][s], g) for s in coins])
        t = C.trait_test(st["d1"].to_numpy(), st["d2"].to_numpy(), st["m1"].to_numpy(), st["m2"].to_numpy(), seed=C.SEED + (20 if g == "IS" else 21))
        t["mean_d"] = {"h1": float(st["d1"].mean()), "h2": float(st["d2"].mean())}
        t["share_d_pos"] = {"h1": float((st["d1"] > 0).mean()), "h2": float((st["d2"] > 0).mean())}
        t["median_m"] = {"h1": float(st["m1"].median()), "h2": float(st["m2"].median())}
        t["median_days"] = {"h1": float(st["n1"].median()), "h2": float(st["n2"].median())}
        L = st.filter(pl.col("symbol").is_in(list(__import__("ai_trader.agent.trend_sleeves", fromlist=["UNIVERSE_L"]).UNIVERSE_L)))
        t["universe_L"] = {"n": L.height, "mean_d1": float(L["d1"].mean()) if L.height else None, "mean_d2": float(L["d2"].mean()) if L.height else None}
        t["segment_verdict"] = "supports" if t["pass"] else "contradicts" if t["contra"] else "inconclusive"
        res["segments"][g] = t
        st.write_parquet(C.guard(C.OUT / f"trendfund_{g}.parquet"))
    seg = {g: res["segments"][g]["segment_verdict"] for g in ("IS", "HO")}
    res["segment_verdicts"] = seg
    res["pass"] = all(res["segments"][g]["pass"] for g in ("IS", "HO"))
    res["contra"] = any(res["segments"][g]["contra"] for g in ("IS", "HO"))
    res["verdict"] = "supports" if res["pass"] else "contradicts" if res["contra"] else "inconclusive"
    res["decisive_p"] = max(res["segments"][g]["p_perm"] for g in ("IS", "HO"))
    res["decisive_p_analytic"] = max(res["segments"][g]["p_fisher"] for g in ("IS", "HO"))
    C.save("res_tf.json", res)
    return res


def main(argv: list[str]) -> None:
    if argv and argv[0] == "test":
        r = test()
        print(json.dumps(C.jsonable({k: v for k, v in r.items()}), indent=1)[:4000])


if __name__ == "__main__":
    main(sys.argv[1:])
