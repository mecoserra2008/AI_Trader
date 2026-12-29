"""XSPIT Stage B measurement (block XSPIT, commit 392e71f): Step 0 (IX reproduction), daily Fama-MacBeth slopes and rank ICs
of the five characteristics with controls S_IX, LOWVOL, MOM7 on panels A and B, double sorts, the survivorship check and the
H-PAN3 pass.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name xspit -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.xspit.measure      -> data/research/xspit/measure.json
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from ai_trader.research.xspit import common as C
from ai_trader.research.xspit.panel import CHARS, SIGN

CTRL = ["S", "LOWVOL", "MOM7"]
LAG = 14
MIN_N = 20


def step0(pa: pd.DataFrame) -> dict:
    """META2 rule 5: reproduce IX's published H-IX-2 IS IC from IX's saved panel; compare S_IX on panel A with IX's S."""
    from ai_trader.research.ix import quality as Q

    P = pd.read_parquet(C.ROOT / "data" / "research" / "ix" / "panel_daily.parquet")
    P = P[P.date >= Q.D0]
    ic7 = Q._ic_series(P, "S", "fwd7_rel")
    seg = Q._seg(ic7, 10)
    rep = float(seg["ins"]["mean"])
    P["d"] = (P["date"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.days.astype(int)
    m = P[["d", "sym", "S"]].merge(pa[["d", "sym", "S"]], on=["d", "sym"], suffixes=("_ix", "_a"))
    rs = m.groupby("d").apply(lambda x: C.spearman(x.S_ix.to_numpy(), x.S_a.to_numpy()) if len(x) >= 10 else np.nan, include_groups=False)
    return {"ix_h2_is_ic_reproduced": rep, "ix_h2_is_ic_published": -0.060, "abs_diff": abs(rep - (-0.060)),
            "reproduced_ok": abs(rep - (-0.060)) <= 0.005, "s_agreement_mean_daily_spearman": float(rs.mean()),
            "s_agreement_days": int(rs.notna().sum()), "s_agreement_ok": float(rs.mean()) >= 0.90, "ix_seg": seg}


def winsor(y: np.ndarray) -> np.ndarray:
    lo, hi = np.nanpercentile(y, [1, 99])
    return np.clip(y, lo, hi)


def daily_series(df: pd.DataFrame, x: str, ctrl: list[str] = CTRL) -> pd.DataFrame:
    """Per decision day: FM slope b on rank_z(x) with rank_z controls (y winsorised), raw rank IC, n."""
    rows = []
    need = [x, "y", *ctrl]
    for d, g in df.groupby("d", sort=True):
        g = g[need].dropna()
        g = g[np.isfinite(g).all(axis=1)]
        n = len(g)
        if n < MIN_N:
            continue
        y = winsor(g["y"].to_numpy())
        X = np.column_stack([np.ones(n), C.rank_z(g[x].to_numpy()), *[C.rank_z(g[c].to_numpy()) for c in ctrl]])
        try:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        rows.append({"d": d, "b": float(beta[1]), "ic": C.spearman(g[x].to_numpy(), g["y"].to_numpy()), "n": n})
    return pd.DataFrame(rows)


def seg_stats(s: pd.DataFrame, lo: int, hi: int, col: str) -> dict:
    x = s[(s.d >= lo) & (s.d <= hi)]
    r = C.nw(x[col].to_numpy(), LAG)
    w = x[(x.d - lo) % 7 == 0]
    rw = C.nw(w[col].to_numpy(), 2)
    r["weekly_subsample"] = {"mean": rw["mean"], "t": rw["t"], "n": rw["n"]}
    r["median_n"] = float(x["n"].median()) if len(x) else None
    return r


def one(df: pd.DataFrame, x: str, is0: int, ho_end: int) -> dict:
    s = daily_series(df, x)
    if s.empty:
        return {"n_days": 0}
    sg = SIGN[x]
    res = {}
    for seg, lo, hi in (("IS", is0, C.IS_END), ("HO", C.CUT, ho_end)):
        b = seg_stats(s, lo, hi, "b")
        ic = seg_stats(s, lo, hi, "ic")
        b["p_reg"] = b["p_lt"] if sg < 0 else b["p_gt"]
        b["p_opp"] = b["p_gt"] if sg < 0 else b["p_lt"]
        res[seg] = {"fm": b, "ic": ic}
    s.to_parquet(C.out(f"series_{x}_{'A' if is0 == C.IS0_A else 'B'}.parquet"), index=False)
    return res


def double_sort(df: pd.DataFrame, x: str, ctrl: str) -> pd.DataFrame:
    rows = []
    for d, g in df.groupby("d", sort=True):
        g = g[[x, ctrl, "y"]].dropna()
        if len(g) < 45:
            continue
        t = pd.qcut(g[ctrl].rank(method="first"), 3, labels=False)
        sp = []
        for k in range(3):
            h = g[t == k]
            q = pd.qcut(h[x].rank(method="first"), 5, labels=False)
            sp.append(h.y[q == 4].mean() - h.y[q == 0].mean())
        rows.append({"d": d, "ds": float(np.mean(sp))})
    return pd.DataFrame(rows)


def pan3(pa: pd.DataFrame) -> dict:
    """H-PAN3 as operationalised in block XSPIT."""
    import yaml

    y = yaml.safe_load((C.ROOT / "config" / "sectors.yaml").read_text(encoding="utf-8"))
    base, ov = y.get("sectors", {}), y.get("overrides", {})
    df = pa.copy()
    df["sector"] = [ov.get(s, base.get(s, "other")) for s in df["sym"]]
    df = df[(df["sector"] != "other") & df["fund7"].notna() & df["y"].notna()]
    mon = df[(df.d + 3) % 7 == 0]                # day 0 (1970-01-01) was a Thursday; (d + 3) % 7 == 0 is Monday
    rows = []
    for d, g in mon.groupby("d"):
        cnt = g.groupby("sector")["sym"].transform("size")
        g = g[cnt >= 3]
        if len(g) < MIN_N:
            continue
        rel = g["fund7"] - g.groupby("sector")["fund7"].transform("mean")
        rows.append({"d": d, "ic": C.spearman(rel.to_numpy(), g["y"].to_numpy()), "n": len(g)})
    s = pd.DataFrame(rows)
    out = {"n_mapped_syms": int(df["sym"].nunique())}
    for seg, lo, hi in (("IS", C.IS0_A, C.IS_END), ("HO", C.CUT, C.HO_END_A)):
        x = s[(s.d >= lo) & (s.d <= hi)]
        out[seg] = {**C.nw(x["ic"].to_numpy(), 4), "median_n": float(x["n"].median()) if len(x) else None}
    return out


def main() -> dict:
    pa = pd.read_parquet(C.out("panel_A.parquet"))
    pb = pd.read_parquet(C.out("panel_B.parquet"))
    res: dict = {"step0": step0(pa)}
    print("step0", {k: v for k, v in res["step0"].items() if k != "ix_seg"}, flush=True)
    res["A"] = {x: one(pa, x, C.IS0_A, C.HO_END_A) for x in CHARS}
    res["B"] = {x: one(pb, x, C.IS0_B, C.HO_END_B) for x in CHARS}
    # Holm over the five panel-A IS registered-direction p values (and the opposite direction)
    pr = {x: res["A"][x].get("IS", {}).get("fm", {}).get("p_reg", 1.0) for x in CHARS}
    po = {x: res["A"][x].get("IS", {}).get("fm", {}).get("p_opp", 1.0) for x in CHARS}
    res["holm_reg"], res["holm_opp"] = C.holm(pr), C.holm(po)
    # double sorts
    ds = {}
    for pn, df, is0, ho in (("A", pa, C.IS0_A, C.HO_END_A), ("B", pb, C.IS0_B, C.HO_END_B)):
        for x in CHARS:
            for ctrl in ("S", "LOWVOL"):
                s = double_sort(df, x, ctrl)
                if s.empty:
                    continue
                s["n"] = 1
                ds[f"{pn}|{x}|{ctrl}"] = {seg: seg_stats(s, lo, hi, "ds") for seg, lo, hi in (("IS", is0, C.IS_END), ("HO", C.CUT, ho))}
    res["double_sort"] = ds
    # survivorship check: panel A Binance-list subset vs full
    sub = pa[pa["inbn"] == 1]
    sv = {}
    for x in ("ILLIQ", "MAX", "SKEW"):
        r = one(sub, x, C.IS0_A, C.HO_END_A)
        sv[x] = {"subset_IS": r.get("IS", {}).get("fm"), "full_IS_mean": res["A"][x]["IS"]["fm"]["mean"],
                 "diff_subset_minus_full": (r["IS"]["fm"]["mean"] - res["A"][x]["IS"]["fm"]["mean"]) if "IS" in r else None}
    res["survivorship"] = sv
    res["pan3"] = pan3(pa)
    res["n_obs"] = {"A_rows": len(pa), "B_rows": len(pb), "A_days": int(pa.d.nunique()), "B_days": int(pb.d.nunique())}
    C.save("measure.json", res)
    return res


if __name__ == "__main__":
    r = main()
    for pn in ("A", "B"):
        for x in CHARS:
            if "IS" in r[pn][x]:
                i, h = r[pn][x]["IS"]["fm"], r[pn][x]["HO"]["fm"]
                print(pn, x, f"IS b {i['mean']:+.4f} t {i['t']:+.2f} | HO b {h['mean']:+.4f} t {h['t']:+.2f} | IC IS {r[pn][x]['IS']['ic']['mean']:+.4f}")
    print("holm", r["holm_reg"])
    print("pan3", r["pan3"])
    sys.exit(0)
