"""D-COTCROWD-WIN (DESC25, registered db640d4): is 'crowded with the trend' the normal state of V11's winning trend legs?

RB-1 first: V11U's official stream fastv11.simulate(pre, M, SIGNAL=signals) on v11hrp.common.setup must give IS Sharpe
0.5663 (+- 0.0005) and sha16 1392e4c88ee00ff1, else stop. The keep_inst run must equal it.

Leg: a maximal run of sessions in which a market's position N is non-zero with one sign (entry a = first such session,
last held b). Leg P&L = sum of the market's net instrument return (inst: P&L net of the cost fills, over prior NAV) over
sessions a+1 .. b+1 (the entry cost fills inside the leg; an exit / flip trade's cost fills after b+1 and lands in the next
run, disclosed). Winning leg: P&L > 0. Crowded: COTR-5's usable z (cotrisk.v11.usable_z: spliced z156, latest report
released strictly before the session, stale > 112 days = missing) with |z| >= thr and sign(z) = sign(N) on some held session
a .. b. Legs open at the panel end, legs in markets without a COT code and legs with no usable z on any held session are
excluded from the shares (counted).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.desc25.cotcrowd
"""

from __future__ import annotations

import hashlib
import math
import time

import numpy as np
import pandas as pd

from . import common as C

RB1_SHARPE, RB1_SHA16 = 0.5663, "1392e4c88ee00ff1"
THRS = (1.0, 1.5, 2.0)
PRIMARY = 1.5
IS0, CUT = pd.Timestamp("2005-01-04"), pd.Timestamp("2026-07-01")
PERIODS = {"PRE05": (pd.Timestamp("1900-01-01"), pd.Timestamp("2005-01-03")),
           "P0_2005_2009": (pd.Timestamp("2005-01-04"), pd.Timestamp("2009-12-31")),
           "P1_2010_2018": (pd.Timestamp("2010-01-01"), pd.Timestamp("2018-12-31")),
           "P2_2019_2022": (pd.Timestamp("2019-01-01"), pd.Timestamp("2022-12-31")),
           "P3_2023_2026H1": (pd.Timestamp("2023-01-01"), pd.Timestamp("2026-06-30")),
           "HO": (CUT, pd.Timestamp("2100-01-01"))}


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def legs(N: np.ndarray, inst: np.ndarray, Z: np.ndarray, dates: pd.DatetimeIndex, names: list, cls: np.ndarray,
         cot: np.ndarray) -> pd.DataFrame:
    T, K = N.shape
    rows = []
    d = dates.to_numpy()
    for k in range(K):
        s = np.sign(N[:, k])
        if not (s != 0).any():
            continue
        chg = np.flatnonzero(np.diff(np.r_[0.0, s, 0.0]) != 0)
        # runs of constant sign: boundaries where s changes
        starts = chg[:-1]
        ends = chg[1:] - 1
        for a, b in zip(starts, ends):
            if a > T - 1 or s[a] == 0:
                continue
            sg = s[a]
            open_end = b >= T - 1
            hi = min(b + 1, T - 1)
            pnl = float(inst[a + 1:hi + 1, k].sum()) if hi > a else 0.0
            z = Z[a:b + 1, k]
            fin = np.isfinite(z)
            rec = {"market": names[k], "cls": str(cls[k]), "side": int(sg), "entry": pd.Timestamp(d[a]), "last": pd.Timestamp(d[b]),
                   "sessions": int(b - a + 1), "days": int((d[b] - d[a]) / np.timedelta64(1, "D")), "pnl": pnl,
                   "open_end": bool(open_end), "cot": bool(cot[k]), "z_cover": float(fin.mean()) if len(z) else 0.0,
                   "z_any": bool(fin.any())}
            for thr in THRS:
                fl = fin & (np.abs(np.where(fin, z, 0.0)) >= thr) & (np.sign(np.where(fin, z, 0.0)) == sg)
                j = np.flatnonzero(fl)
                key = f"{thr:.1f}"
                rec[f"crowd_{key}"] = bool(len(j))
                rec[f"days_first_{key}"] = int((d[a + j[0]] - d[a]) / np.timedelta64(1, "D")) if len(j) else None
                rec[f"at_entry_{key}"] = bool(fl[0]) if len(fl) else False
                rec[f"share_sessions_{key}"] = float(fl.mean()) if len(fl) else 0.0
            rows.append(rec)
    df = pd.DataFrame(rows)
    df["period"] = ""
    for p, (lo, hi) in PERIODS.items():
        df.loc[(df["entry"] >= lo) & (df["entry"] <= hi), "period"] = p
    df["seg"] = np.where(df["entry"] >= CUT, "HO", np.where(df["entry"] >= IS0, "IS", "PRE05"))
    return df


def summarise(df: pd.DataFrame, thr: float = PRIMARY) -> dict:
    key = f"{thr:.1f}"
    out = {}
    for lab, m in (("win", df["pnl"] > 0), ("loss", df["pnl"] <= 0), ("all", df["pnl"] == df["pnl"])):
        x = df[m]
        n = len(x)
        if n == 0:
            out[lab] = {"n": 0}
            continue
        c = x[x[f"crowd_{key}"]]
        dd = c[f"days_first_{key}"].astype(float)
        out[lab] = {"n": n, "crowded": int(len(c)), "share_crowded": float(len(c) / n),
                    "median_days_first": float(dd.median()) if len(dd) else None,
                    "q25_days_first": float(dd.quantile(0.25)) if len(dd) else None,
                    "q75_days_first": float(dd.quantile(0.75)) if len(dd) else None,
                    "share_at_entry": float(x[f"at_entry_{key}"].mean()),
                    "median_days_first_excl_entry": float(dd[dd > 0].median()) if (dd > 0).any() else None,
                    "median_leg_days": float(x["days"].median()), "median_leg_days_crowded": float(c["days"].median()) if len(c) else None,
                    "mean_share_sessions_crowded": float(x[f"share_sessions_{key}"].mean())}
    return out


def run() -> dict:
    t0 = time.time()
    from ai_trader.research.cotrisk import v11 as CV
    from ai_trader.research.cotrisk import common as CC
    from ai_trader.research.v11hrp import common as H
    from ai_trader.research.v11u import common as VC
    from ai_trader.research.v11u import fastv11 as F

    pre, M = H.setup()
    SIG = F.signals(pre, M)
    off = F.simulate(pre, M, SIGNAL=SIG)["net"]
    st = VC.stats(off)
    rb1 = {"is_sharpe": st["IS"]["sharpe"], "sha16": sha16(off), "panel_start": str(pre.dates[0].date()), "panel_end": str(pre.dates[-1].date())}
    rb1["pass_sharpe"] = abs(rb1["is_sharpe"] - RB1_SHARPE) < 0.0005
    rb1["pass_sha16"] = rb1["sha16"] == RB1_SHA16
    C.log("[rb1]", rb1)
    if not (rb1["pass_sharpe"] and rb1["pass_sha16"]):
        C.save("cotcrowd_rb1_fail.json", rb1)
        raise SystemExit("RB-1 failed: V11U's official stream does not reproduce")
    sim = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    rb1["keep_inst_equal"] = bool(np.array_equal(sim["net"].to_numpy(), off.to_numpy()))
    N = sim["N"]
    T, K = N.shape
    inst = np.zeros((T, K))
    inst[sim["t0"]:] = sim["inst"].to_numpy()
    inst = np.where(np.isfinite(inst), inst, 0.0)
    Z = CV.usable_z(CV.cot_z_table(), pre.names, pre.dates)
    cot = np.array([n in CC.V11_COT for n in pre.names])
    off_names = set(VC.official_names(pre.names))
    held_outside = [n for k, n in enumerate(pre.names) if n not in off_names and (N[:, k] != 0).any()]
    df = legs(N, inst, Z, pre.dates, list(pre.names), pre.cls, cot)
    rb1["held_outside_official"] = held_outside
    base_ex = {"legs_total": int(len(df)), "open_at_end": int(df["open_end"].sum()),
               "no_cot_code": int((~df["cot"] & ~df["open_end"]).sum()),
               "cot_but_no_usable_z": int((df["cot"] & ~df["z_any"] & ~df["open_end"]).sum())}
    use = df[~df["open_end"] & df["cot"] & df["z_any"]].copy()
    res = {"version": C.VERSION, "rb1": rb1, "exclusions": base_ex, "n_used": int(len(use)),
           "cot_markets": sorted(n for n in pre.names if n in CC.V11_COT and n in off_names),
           "non_cot_markets": sorted(n for n in off_names if n not in CC.V11_COT), "thr_primary": PRIMARY}
    cells = {}
    for seg in ("IS", "HO", "PRE05"):
        x = use[use["seg"] == seg]
        cells[seg] = {f"{t:.1f}": summarise(x, t) for t in THRS}
    cells["ALL_2005_on"] = {f"{t:.1f}": summarise(use[use["seg"] != "PRE05"], t) for t in THRS}
    res["cells"] = cells
    res["periods"] = {p: summarise(use[use["period"] == p], PRIMARY) for p in PERIODS}
    res["classes_IS"] = {c: summarise(use[(use["seg"] == "IS") & (use["cls"] == c)], PRIMARY) for c in sorted(use["cls"].unique())}
    # sensitivity: legs of at least 20 sessions (a 'mature' trend) in IS
    res["IS_legs_ge20_sessions"] = summarise(use[(use["seg"] == "IS") & (use["sessions"] >= 20)], PRIMARY)
    # base rate: share of held IS sessions (COT markets, usable z) with the flag on, all legs
    x = use[use["seg"] == "IS"]
    res["IS_base_rate_share_sessions_crowded"] = float((x["share_sessions_1.5"] * x["sessions"]).sum() / max(x["sessions"].sum(), 1))
    out = use.copy()
    out["entry"] = out["entry"].dt.strftime("%Y-%m-%d")
    out["last"] = out["last"].dt.strftime("%Y-%m-%d")
    out["win"] = (use["pnl"] > 0).astype(int)
    C.save_csv("cotcrowd_legs.csv", out[["market", "cls", "side", "entry", "last", "sessions", "seg", "win", "crowd_1.5",
                                         "days_first_1.5", "at_entry_1.5"]])
    res["elapsed_s"] = round(time.time() - t0, 1)
    C.save("cotcrowd.json", res)
    w = cells["IS"]["1.5"]["win"]
    C.log("[cotcrowd] IS win legs", w.get("n"), "share crowded", round(w.get("share_crowded", math.nan), 4),
          "median days", w.get("median_days_first"), "HO", cells["HO"]["1.5"]["win"])
    return res


if __name__ == "__main__":
    run()
