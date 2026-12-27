"""STRANGE1 analysis: the 23 registered cells, BH + Romano-Wolf, discovery rule, verdicts, monetisation (section 3a, Book v1c
walk-forward, DSR).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name strange1_an -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.strange1.analyse        -> data/research/strange1/results.json
"""

from __future__ import annotations

import json
import math
from datetime import date

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.strange1 import common as K
from ai_trader.research.strange1.common import CUT_MS, DAY, G1, MAKER_RT, OUT, TAKER_RT

FS = OUT / "fs"
EX = OUT / "ex"
IS_D0, IS_D1 = date(2021, 1, 1), date(2026, 6, 30)
DIR = {**{f"C{i:02d}": 1.0 for i in range(1, 18)}, "C11": -1.0, "C12": -1.0, "C15": -1.0, **{f"M{i}": 1.0 for i in range(1, 7)}}
FS_CELLS = {"C01": ("pre", 15), "C02": ("pre", 60), "C03": ("pre", 240), "C04": ("post", 15), "C05": ("post", 60), "C06": ("post", 240)}
N_DSR, N_DSR_CONS = 65, 105


# ====================================================================== loading and per-event statistics
def load_fs(venue: str) -> pd.DataFrame:
    d = pl.read_parquet(str(FS / f"{venue}_*.parquet")).to_pandas()
    for W in (15, 60, 240):
        if f"pre{W}" not in d:
            continue
        sw = d["sig"] * math.sqrt(W / 60)
        d[f"s_pre{W}"] = -d["d_prev"] * d[f"pre{W}"] / sw
        d[f"s_pre{W}_p"] = -d["d_prev"] * d[f"pre{W}_p"] / sw
        d[f"s_post{W}"] = d["d_T"] * d[f"post{W}"] / sw
        d[f"s_post{W}_p"] = d["d_T"] * d[f"post{W}_p"] / sw
        d[f"bp_pre{W}"] = -d["d_prev"] * d[f"pre{W}"] * 1e4
        d[f"bp_post{W}"] = d["d_T"] * d[f"post{W}"] * 1e4
    d["m_pre"] = (d["hi_prev"]) & (d["d_prev"] != 0) & d["d_prev"].notna()
    d["m_post"] = (d["hi_T"]) & (d["d_T"] != 0) & d["d_T"].notna()
    if "I_pre" in d:
        d["o_pre"] = -d["d_prev"] * (d["I_pre"] - d["I_pre_p"])
        d["o_post"] = d["d_T"] * (d["I_post"] - d["I_post_p"])
        d["dd"] = d["D"] - d["D_p"]
    d["M1"] = -d["d_prev"] * d["pre60"] - TAKER_RT
    d["M2"] = d["d_T"] * d["post60"] - TAKER_RT
    d["M3"] = -d["d_prev"] * (d["pre60"] + d["post60"]) + d["d_prev"] * d["rate_T"] - TAKER_RT
    d["M1_mk"], d["M2_mk"] = d["M1"] + TAKER_RT - MAKER_RT, d["M2"] + TAKER_RT - MAKER_RT
    d["M3_mk"] = d["M3"] + TAKER_RT - MAKER_RT
    d["M3_gross"] = d["M3"] + TAKER_RT
    d["M3_fund"] = d["d_prev"] * d["rate_T"]
    d["g1"] = d["sym"].isin(G1)
    return d


def per_time(d: pd.DataFrame, col: str, mask: pd.Series) -> pd.Series:
    x = d.loc[mask & np.isfinite(d[col]), ["T", col]]
    return x.groupby("T")[col].mean().sort_index()


def seg(s: pd.Series, which: str) -> pd.Series:
    return s[s.index < CUT_MS] if which == "IS" else s[s.index >= CUT_MS]


def nwp(x: pd.Series | np.ndarray, lag: int, dr: float) -> dict:
    r = K.nw_mean(np.asarray(x, float), lag)
    r["p"] = K.p_up(dr * r["t"]) if np.isfinite(r["t"]) else float("nan")
    return r


def periods_pt(s: pd.Series, lag: int) -> dict:
    lab = K.period_ms(s.index.to_numpy())
    return {p: float(s[lab == p].mean()) for p in ("2021", "2022", "2023", "2024", "2025", "2026H1") if (lab == p).sum() >= 5}


def grid_arrays(s: pd.Series) -> dict:
    s = s[(s.index >= K.IS0_MS) & (s.index < CUT_MS)]
    A, Bd = K.day_grid(s.index.to_numpy(), s.to_numpy(), IS_D0, IS_D1)
    return {"A": A, "Bd": Bd, "Cn": None, "Dd": None}


def grid_welch(te, xe, tp, xp) -> dict:
    mi = np.asarray(te) < CUT_MS
    mp = np.asarray(tp) < CUT_MS
    A, Bd = K.day_grid(np.asarray(te)[mi], np.asarray(xe, float)[mi], IS_D0, IS_D1)
    C, D = K.day_grid(np.asarray(tp)[mp], np.asarray(xp, float)[mp], IS_D0, IS_D1)
    return {"A": A, "Bd": Bd, "Cn": C, "Dd": D}


# ====================================================================== cell builders
def cell_pt(name: str, B: pd.DataFrame, Y: pd.DataFrame, col: str, mask: str, plc: str | None, lag: int = 3,
            second: str = "bybit", bp: str | None = None) -> tuple[dict, dict]:
    dr = DIR[name]
    s = per_time(B, col, B[mask])
    res = {"cell": name, "dir": dr}
    for g in ("IS", "HO"):
        res[g] = nwp(seg(s, g), lag, dr)
        if bp:
            res[g]["bp"] = float(seg(per_time(B, bp, B[mask]), g).mean())
    res["periods"] = periods_pt(seg(s, "IS"), lag)
    if plc:
        dd = B.assign(_c=B[col] - B[plc])
        sp = per_time(dd, "_c", B[mask] & np.isfinite(B[plc]))
        res["placebo"] = {g: nwp(seg(sp, g), lag, dr) for g in ("IS", "HO")}
        res["placebo"]["mean_placebo_IS"] = float(seg(per_time(B, plc, B[mask]), "IS").mean())
    if second == "bybit" and Y is not None and col in Y:
        sy = per_time(Y, col, Y[mask])
        res["second"] = {"what": "bybit", **{g: nwp(seg(sy, g), lag, dr) for g in ("IS", "HO")}}
    elif second == "groups":
        res["second"] = {"what": "G1 BTC+ETH / G2 others"}
        for lab, gm in (("G1", B["g1"]), ("G2", ~B["g1"])):
            res["second"][lab] = {g: nwp(seg(per_time(B, col, B[mask] & gm), g), lag, dr) for g in ("IS", "HO")}
    return res, grid_arrays(s)


def cell_slope(name: str, B: pd.DataFrame, Y: pd.DataFrame, side: str) -> tuple[dict, dict]:
    col, q, dcol = (f"s_{side}60", "q_prev" if side == "pre" else "q_T", "d_prev" if side == "pre" else "d_T")
    res = {"cell": name, "dir": 1.0}
    arrays = None
    for lab, D in (("primary", B), ("bybit", Y)):
        m = (D[dcol] != 0) & np.isfinite(D[col]) & np.isfinite(D[q])
        out = {}
        for g in ("IS", "HO"):
            mm = m & ((D["T"] < CUT_MS) if g == "IS" else (D["T"] >= CUT_MS))
            r = K.dk_slope(D.loc[mm, "T"].to_numpy(), D.loc[mm, q].to_numpy(), D.loc[mm, col].to_numpy(), 3)
            r["p"] = K.p_up(r["t"])
            out[g] = r
        if lab == "primary":
            res.update(out)
            mm = m & (D["T"] < CUT_MS) & (D["T"] >= K.IS0_MS)
            x, y, t = D.loc[mm, q].to_numpy(), D.loc[mm, col].to_numpy(), D.loc[mm, "T"].to_numpy()
            xd, yd = x - x.mean(), y - y.mean()
            A, _ = K.day_grid(t, xd * yd, IS_D0, IS_D1)
            Bd, _ = K.day_grid(t, xd * xd, IS_D0, IS_D1)
            arrays = {"A": A, "Bd": Bd, "Cn": None, "Dd": None}
            lab_p = K.period_ms(t)
            res["periods"] = {p: K.dk_slope(t[lab_p == p], x[lab_p == p], y[lab_p == p], 3)["beta"]
                              for p in ("2021", "2022", "2023", "2024", "2025", "2026H1") if (lab_p == p).sum() > 100}
        else:
            res["second"] = {"what": "bybit", **out}
    return res, arrays


def cell_oisize(B: pd.DataFrame, Y: pd.DataFrame) -> tuple[dict, dict]:
    def diff_series(D, col):
        ok = np.isfinite(D[col]) & D["d_prev"].notna()
        h = per_time(D, col, ok & D["hi_prev"])
        n = per_time(D, col, ok & ~D["hi_prev"])
        j = h.index.intersection(n.index)
        return h[j] - n[j]

    s = diff_series(B, "D")
    res = {"cell": "C12", "dir": -1.0, **{g: nwp(seg(s, g), 3, -1.0) for g in ("IS", "HO")}, "periods": periods_pt(seg(s, "IS"), 3)}
    sy = diff_series(Y, "D4")
    res["second"] = {"what": "bybit D4", **{g: nwp(seg(sy, g), 3, -1.0) for g in ("IS", "HO")}}
    return res, grid_arrays(s)


def welch_cell(name: str, te, xe, tp, xp, lag_e: int, lag_p: int, second: tuple | None, years_e=None) -> tuple[dict, dict]:
    dr = DIR[name]
    te, xe, tp, xp = map(np.asarray, (te, xe, tp, xp))
    res = {"cell": name, "dir": dr}
    for g in ("IS", "HO"):
        me = (te < CUT_MS) if g == "IS" else (te >= CUT_MS)
        mp = (tp < CUT_MS) if g == "IS" else (tp >= CUT_MS)
        w = K.welch(xe[me], xp[mp], lag_e, lag_p)
        w["p"] = K.p_up(dr * w["t"]) if np.isfinite(w.get("t", np.nan)) else float("nan")
        res[g] = w
    ye, yp = K.period_ms(te), K.period_ms(tp)
    res["periods"] = {p: float(np.nanmean(xe[ye == p]) - np.nanmean(xp[yp == p])) for p in ("2021", "2022", "2023", "2024", "2025", "2026H1")
                      if np.isfinite(xe[ye == p]).sum() >= 5 or (p == "2026H1" and np.isfinite(xe[ye == p]).sum() >= 5)}
    if second is not None:
        te2, xe2, tp2, xp2 = map(np.asarray, second)
        res["second"] = {"what": "ETH"}
        for g in ("IS", "HO"):
            me = (te2 < CUT_MS) if g == "IS" else (te2 >= CUT_MS)
            mp = (tp2 < CUT_MS) if g == "IS" else (tp2 >= CUT_MS)
            w = K.welch(xe2[me], xp2[mp], lag_e, lag_p)
            w["p"] = K.p_up(dr * w["t"]) if np.isfinite(w.get("t", np.nan)) else float("nan")
            res["second"][g] = w
    return res, grid_welch(te, xe, tp, xp)


def event_cell(name: str, t, x, lag: int, second: tuple | None) -> tuple[dict, dict]:
    dr = DIR[name]
    s = pd.Series(np.asarray(x, float), index=np.asarray(t, np.int64)).dropna().sort_index()
    res = {"cell": name, "dir": dr, **{g: nwp(seg(s, g), lag, dr) for g in ("IS", "HO")}}
    lab = K.period_ms(s.index.to_numpy())
    res["periods"] = {p: float(s[lab == p].mean()) for p in ("2021", "2022", "2023", "2024", "2025", "2026H1") if (lab == p).sum() >= 5}
    if second is not None:
        s2 = pd.Series(np.asarray(second[1], float), index=np.asarray(second[0], np.int64)).dropna().sort_index()
        res["second"] = {"what": "ETH", **{g: nwp(seg(s2, g), lag, dr) for g in ("IS", "HO")}}
    return res, grid_arrays(s)


def ols_dummy(y: np.ndarray, x: np.ndarray, lag: int) -> dict:
    ok = np.isfinite(y)
    y, x = y[ok], x[ok].astype(float)
    if len(y) < 20 or x.sum() < 3:
        return {"beta": float("nan"), "t": float("nan"), "n": int(len(y))}
    X = np.c_[np.ones(len(y)), x]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    Sxx_inv = np.linalg.inv(X.T @ X)
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, lag + 1):
        G = u[k:].T @ u[:-k]
        S += (1 - k / (lag + 1)) * (G + G.T)
    V = Sxx_inv @ S @ Sxx_inv
    se = math.sqrt(V[1, 1])
    return {"beta": float(b[1]), "se": se, "t": float(b[1] / se), "n": int(len(y)), "n_monthly": int(x.sum()),
            "mean_monthly": float(y[x == 1].mean()), "mean_other": float(y[x == 0].mean())}


# ====================================================================== monetisation: section 3a, v1c, DSR
def daily_stream(t_ms: np.ndarray, r: np.ndarray) -> dict:
    s = pd.Series(r, index=pd.to_datetime(t_ms, unit="ms").normalize()).dropna()
    s = s.groupby(level=0).sum()
    return {d.date(): float(v) for d, v in s.items()}


def money(name: str, t_ms: np.ndarray, net: np.ndarray, gross: np.ndarray, maker: np.ndarray | None, lag: int) -> dict:
    from ai_trader.research.intake1.common import dsr
    from ai_trader.research.optw3 import common as CM

    s = pd.Series(net, index=t_ms).dropna().sort_index()
    sg = pd.Series(gross, index=t_ms).dropna().sort_index()
    out = {"cell": name}
    for g in ("IS", "HO"):
        r = nwp(seg(s, g), lag, 1.0)
        r["gross_bp"] = float(seg(sg, g).mean() * 1e4)
        r["net_bp"] = float(seg(s, g).mean() * 1e4)
        r["breakeven_bp_rt"] = r["gross_bp"]
        if maker is not None:
            sm = pd.Series(maker, index=t_ms).dropna().sort_index()
            r["maker_net_bp"] = float(seg(sm, g).mean() * 1e4)
        out[g] = r
    out["tier3a"] = bool(np.isfinite(out["IS"]["p"]) and out["IS"]["p"] < 0.15 and out["IS"]["mean"] > 0 and out["HO"]["n"] > 0
                         and out["HO"]["mean"] > 0)
    st = daily_stream(s.index.to_numpy(), s.to_numpy())
    try:
        out["v1c"] = CM.book_test(st, date(2021, 1, 1), volscale=True, wf=True)
    except Exception as e:  # noqa: BLE001
        out["v1c"] = {"error": str(e)[:200]}
    days = pd.Series(st)
    days.index = pd.to_datetime(days.index)
    full = days.reindex(pd.date_range("2021-01-01", days.index.max(), freq="D")).fillna(0.0)
    out["dsr"] = {"N65": dsr(full[full.index < "2026-07-01"], N_DSR, 365), "N105": dsr(full[full.index < "2026-07-01"], N_DSR_CONS, 365)}
    return out


# ====================================================================== main
def run() -> dict:
    B = load_fs("binance")
    Y = load_fs("bybit")
    res, arrays = {}, {}
    # FS price cells
    for c, (side, W) in FS_CELLS.items():
        col, m = f"s_{side}{W}", f"m_{side}"
        res[c], arrays[c] = cell_pt(c, B, Y, col, m, f"{col}_p", bp=f"bp_{side}{W}")
    res["C07"], arrays["C07"] = cell_slope("C07", B, Y, "pre")
    res["C08"], arrays["C08"] = cell_slope("C08", B, Y, "post")
    res["C09"], arrays["C09"] = cell_pt("C09", B, None, "o_pre", "m_pre", None, second="groups")
    res["C10"], arrays["C10"] = cell_pt("C10", B, None, "o_post", "m_post", None, second="groups")
    res["C11"], arrays["C11"] = cell_pt("C11", B, None, "dd", "m_pre", None, second="none")
    # Bybit second venue for C11: D4 HIGH minus non-HIGH (sign only)
    okY = np.isfinite(Y["D4"]) & Y["d_prev"].notna()
    hY, nY = per_time(Y, "D4", okY & Y["hi_prev"]), per_time(Y, "D4", okY & ~Y["hi_prev"])
    jj = hY.index.intersection(nY.index)
    res["C11"]["second"] = {"what": "bybit D4 HIGH - nonHIGH", **{g: nwp(seg(hY[jj] - nY[jj], g), 3, -1.0) for g in ("IS", "HO")}}
    res["C11"]["raw_D_high_IS"] = nwp(seg(per_time(B, "D", B["m_pre"]), "IS"), 3, -1.0)
    res["C11"]["raw_D_placebo_IS"] = nwp(seg(per_time(B, "D_p", B["m_pre"]), "IS"), 3, -1.0)
    res["C12"], arrays["C12"] = cell_oisize(B, Y)
    # monetisation FS (per-time mean over HIGH coins)
    for c, mcol, msk in (("M1", "M1", "m_pre"), ("M2", "M2", "m_post"), ("M3", "M3", "m_pre")):
        s = per_time(B, mcol, B[msk])
        gross = per_time(B.assign(_g=B[mcol] + TAKER_RT), "_g", B[msk])
        mk = per_time(B, f"{mcol}_mk", B[msk])
        res[c] = money(c, s.index.to_numpy(), s.to_numpy(), gross.reindex(s.index).to_numpy(), mk.reindex(s.index).to_numpy(), 3)
        res[c]["dir"] = 1.0
        res[c]["periods"] = periods_pt(seg(s, "IS"), 3)
        sy = per_time(Y, mcol, Y[msk])
        res[c]["second"] = {"what": "bybit", **{g: nwp(seg(sy, g), 3, 1.0) for g in ("IS", "HO")}}
        arrays[c] = grid_arrays(s)
    m3f = per_time(B, "M3_fund", B["m_pre"])
    res["M3"]["funding_bp"] = {g: float(seg(m3f, g).mean() * 1e4) for g in ("IS", "HO")}
    # EX / RB
    d1 = {c: pl.read_parquet(EX / f"d1_{c}.parquet").to_pandas() for c in ("BTC", "ETH")}
    d2 = {c: pl.read_parquet(EX / f"d2_{c}.parquet").to_pandas() for c in ("BTC", "ETH")}
    cc = {c: pl.read_parquet(EX / f"c_{c}.parquet").to_pandas() for c in ("BTC", "ETH")}
    rb = {c: pl.read_parquet(EX / f"rb_{c}.parquet").to_pandas() for c in ("BTC", "ETH")}
    for c in ("BTC", "ETH"):
        d1[c]["xd"] = d1[c]["x"] - d1[c]["x_p"]
    res["C13"], arrays["C13"] = event_cell("C13", d1["BTC"]["T"], d1["BTC"]["xd"], 1, (d1["ETH"]["T"], d1["ETH"]["xd"]))
    res["C13"]["raw_x_IS"] = nwp(seg(pd.Series(d1["BTC"]["x"].to_numpy(), index=d1["BTC"]["T"].to_numpy()).dropna(), "IS"), 1, 1.0)
    # C14: OLS on the monthly dummy (HAC lag 4)
    res["C14"] = {"cell": "C14", "dir": 1.0}
    for g in ("IS", "HO"):
        x = d2["BTC"]
        mm = (x["T"] < CUT_MS) if g == "IS" else (x["T"] >= CUT_MS)
        r = ols_dummy(x.loc[mm, "v"].to_numpy(), x.loc[mm, "monthly"].to_numpy(), 4)
        r["p"] = K.p_up(r["t"])
        res["C14"][g] = r
    res["C14"]["second"] = {"what": "ETH"}
    for g in ("IS", "HO"):
        x = d2["ETH"]
        mm = (x["T"] < CUT_MS) if g == "IS" else (x["T"] >= CUT_MS)
        r = ols_dummy(x.loc[mm, "v"].to_numpy(), x.loc[mm, "monthly"].to_numpy(), 4)
        r["p"] = K.p_up(r["t"])
        res["C14"]["second"][g] = r
    xb = d2["BTC"]
    lab = K.period_ms(xb["T"].to_numpy())
    res["C14"]["periods"] = {p: float(xb.loc[(lab == p) & xb["monthly"], "v"].mean() - xb.loc[(lab == p) & ~xb["monthly"], "v"].mean())
                             for p in ("2021", "2022", "2023", "2024", "2025", "2026H1") if ((lab == p) & xb["monthly"]).sum() >= 5}
    mon = xb[xb["monthly"] & np.isfinite(xb["share30"]) & np.isfinite(xb["v"]) & (xb["T"] < CUT_MS)]
    if len(mon) > 10:
        res["C14"]["info_share_slope_IS"] = float(np.polyfit(mon["share30"], mon["v"], 1)[0])
        res["C14"]["info_share_corr_IS"] = float(np.corrcoef(mon["share30"], mon["v"])[0, 1])
    ev, pl_ = xb[xb["monthly"]], xb[~xb["monthly"]]
    arrays["C14"] = grid_welch(ev["T"], ev["v"], pl_["T"], pl_["v"])

    def cme(c):
        x = cc[c]
        e = x[x["expiry"] & (x["lm_high"] == True)]  # noqa: E712
        p = x[(~x["expiry"]) & x["friday"]]
        return e, p, x
    eB, pB, xB = cme("BTC")
    eE, pE, _ = cme("ETH")
    res["C15"], arrays["C15"] = welch_cell("C15", eB["T"], eB["w"], pB["T"], pB["w"], 1, 4, (eE["T"], eE["w"], pE["T"], pE["w"]))
    res["C15"]["n_expiry_all"] = int(xB["expiry"].sum())
    res["C15"]["n_lm_high"] = int((xB["expiry"] & (xB["lm_high"] == True)).sum())  # noqa: E712
    allE = xB[xB["expiry"]]
    res["C15"]["info_all_expiries_IS"] = K.welch(allE.loc[allE["T"] < CUT_MS, "w"].to_numpy(), pB.loc[pB["T"] < CUT_MS, "w"].to_numpy(), 1, 4)
    eB2 = xB[xB["expiry"]]
    eE2 = cc["ETH"][cc["ETH"]["expiry"]]
    res["C16"], arrays["C16"] = welch_cell("C16", eB2["T"], eB2["lrv"], pB["T"], pB["lrv"], 1, 4, (eE2["T"], eE2["lrv"], pE["T"], pE["lrv"]))

    def rbs(c):
        x = rb[c]
        return x[x["month_end"]], x[~x["month_end"]]
    rB, rpB = rbs("BTC")
    rE, rpE = rbs("ETH")
    res["C17"], arrays["C17"] = welch_cell("C17", rB["T"], rB["s"], rpB["T"], rpB["s"], 1, 5, (rE["T"], rE["s"], rpE["T"], rpE["s"]))
    # monetisation EX / RB
    res["M4"] = money("M4", eB["T"].to_numpy(), eB["m4_net"].to_numpy(), (eB["m4_net"] + TAKER_RT).to_numpy(),
                      (eB["m4_net"] + TAKER_RT - MAKER_RT).to_numpy(), 1)
    res["M4"]["second"] = {"what": "ETH", **{g: nwp(seg(pd.Series(eE["m4_net"].to_numpy(), index=eE["T"].to_numpy()).dropna().sort_index(), g), 1, 1.0)
                                             for g in ("IS", "HO")}}
    arrays["M4"] = grid_arrays(pd.Series(eB["m4_net"].to_numpy(), index=eB["T"].to_numpy()).dropna().sort_index())
    b5 = d1["BTC"][np.isfinite(d1["BTC"]["m5_net"])]
    e5 = d1["ETH"][np.isfinite(d1["ETH"]["m5_net"])]
    res["M5"] = money("M5", b5["T"].to_numpy(), b5["m5_net"].to_numpy(), (b5["m5_net"] + TAKER_RT).to_numpy(),
                      (b5["m5_net"] + TAKER_RT - MAKER_RT).to_numpy(), 1)
    res["M5"]["second"] = {"what": "ETH", **{g: nwp(seg(pd.Series(e5["m5_net"].to_numpy(), index=e5["T"].to_numpy()).sort_index(), g), 1, 1.0)
                                             for g in ("IS", "HO")}}
    arrays["M5"] = grid_arrays(pd.Series(b5["m5_net"].to_numpy(), index=b5["T"].to_numpy()).sort_index())
    res["M6"] = money("M6", rB["T"].to_numpy(), rB["m6_net"].to_numpy(), (rB["m6_net"] + TAKER_RT).to_numpy(),
                      (rB["m6_net"] + TAKER_RT - MAKER_RT).to_numpy(), 1)
    res["M6"]["second"] = {"what": "ETH", **{g: nwp(seg(pd.Series(rE["m6_net"].to_numpy(), index=rE["T"].to_numpy()).dropna().sort_index(), g), 1, 1.0)
                                             for g in ("IS", "HO")}}
    arrays["M6"] = grid_arrays(pd.Series(rB["m6_net"].to_numpy(), index=rB["T"].to_numpy()).dropna().sort_index())
    for c in ("M4", "M5", "M6"):
        res[c]["dir"] = 1.0
        s = {"M4": (eB["T"], eB["m4_net"]), "M5": (b5["T"], b5["m5_net"]), "M6": (rB["T"], rB["m6_net"])}[c]
        ss = pd.Series(np.asarray(s[1], float), index=np.asarray(s[0], np.int64)).dropna()
        lab = K.period_ms(ss.index.to_numpy())
        res[c]["periods"] = {p: float(ss[lab == p].mean()) for p in ("2021", "2022", "2023", "2024", "2025", "2026H1") if (lab == p).sum() >= 5}
    # ---------------------------------------------------------------- family: BH, Romano-Wolf, discovery, verdicts
    names = [f"C{i:02d}" for i in range(1, 18)] + [f"M{i}" for i in range(1, 7)]
    pis = np.array([res[c]["IS"].get("p", np.nan) for c in names])
    q = K.bh(pis)
    rw = K.romano_wolf({c: arrays[c] for c in names}, {c: DIR[c] for c in names}, B=2000, block=10.0)
    fam = {}
    for i, c in enumerate(names):
        r = res[c]
        dr = DIR[c]
        est = r["IS"].get("mean", r["IS"].get("beta", r["IS"].get("diff", np.nan)))
        est_ho = r["HO"].get("mean", r["HO"].get("beta", r["HO"].get("diff", np.nan)))
        sec = r.get("second", {})
        sec_is = sec.get("IS", {}) if "IS" in sec else None
        if c in ("C09", "C10"):
            sec_ok = all(np.sign(sec[g]["IS"].get("mean", np.nan)) == dr for g in ("G1", "G2"))
        elif sec_is is not None:
            v = sec_is.get("mean", sec_is.get("beta", sec_is.get("diff", np.nan)))
            sec_ok = bool(np.isfinite(v) and np.sign(v) == dr)
        else:
            sec_ok = False
        per = r.get("periods", {})
        n_right = sum(1 for v in per.values() if np.isfinite(v) and np.sign(v) == dr)
        wf_ok = (n_right >= 4) if (c in FS_CELLS or c in ("C07", "C08", "C09", "C10", "C11", "C12", "M1", "M2", "M3")) else (
            len(per) > 0 and n_right / len(per) >= 0.6)
        if c in FS_CELLS:
            plc_ok = bool(r["placebo"]["IS"]["p"] < 0.10)
        elif c in ("C11", "C13", "C14", "C15", "C16", "C17"):
            plc_ok = bool(r["IS"].get("p", 1) < 0.10)          # the registered statistic is itself the event - placebo contrast
        else:
            plc_ok = True                                       # no placebo declared
        disc = bool(q[i] < 0.10 and rw[c]["p_rw"] < 0.10 and sec_ok and wf_ok and plc_ok)
        p_is = r["IS"].get("p", np.nan)
        p_opp = 1 - p_is if np.isfinite(p_is) else np.nan
        v_is = "supports" if disc else ("contradicts" if np.isfinite(est) and np.sign(est) == -dr and p_opp < 0.05 else "inconclusive")
        p_ho = r["HO"].get("p", np.nan)
        if np.isfinite(est_ho) and np.sign(est_ho) == dr and np.isfinite(p_ho) and p_ho < 0.05:
            v_ho = "supports"
        elif np.isfinite(est_ho) and np.sign(est_ho) == -dr and np.isfinite(p_ho) and (1 - p_ho) < 0.10:
            v_ho = "contradicts"
        else:
            v_ho = "inconclusive"
        fam[c] = {"p_is": float(p_is), "q_bh": float(q[i]), **rw[c], "second_same_sign": sec_ok, "wf_ok": wf_ok, "wf_right": n_right,
                  "wf_n": len(per), "placebo_ok": plc_ok, "discovery": disc, "verdict_IS": v_is, "verdict_HO": v_ho,
                  "est_IS": float(est), "est_HO": float(est_ho)}
    res["family"] = fam
    discs = [c for c in names if fam[c]["discovery"]]
    keep = [c for c in discs if fam[c]["verdict_HO"] != "contradicts" and np.sign(fam[c]["est_HO"]) == DIR[c]]
    res["H1"] = {"discoveries": discs, "keep_sign_HO": keep,
                 "verdict": "supports" if keep else ("contradicts" if not discs else "inconclusive")}
    m_pass = []
    for c in ("M1", "M2", "M3", "M4", "M5", "M6"):
        v = res[c].get("v1c", {})
        wf_is = v.get("IS", {}).get("wf", {})
        wf_ho = v.get("HO", {}).get("wf", {})
        ok = bool(res[c]["tier3a"] and wf_is.get("delta", -1) > 0 and wf_is.get("p_le0", 1) < 0.15 and wf_ho.get("delta", -1) > 0)
        res[c]["h2_pass"] = ok
        if ok:
            m_pass.append(c)
    any_pos = any(res[c]["IS"]["mean"] > 0 for c in ("M1", "M2", "M3", "M4", "M5", "M6"))
    res["H2"] = {"pass": m_pass, "any_IS_net_positive": any_pos,
                 "verdict": "supports" if m_pass else ("contradicts" if not any_pos else "inconclusive")}
    # descriptive counts
    res["counts"] = {"binance_events": int(len(B)), "binance_high_prev_IS": int((B["m_pre"] & (B["T"] < CUT_MS)).sum()),
                     "binance_high_prev_HO": int((B["m_pre"] & (B["T"] >= CUT_MS)).sum()),
                     "binance_high_T_IS": int((B["m_post"] & (B["T"] < CUT_MS)).sum()), "bybit_events": int(len(Y)),
                     "settlement_times_high_prev_IS": int(B.loc[B["m_pre"] & (B["T"] < CUT_MS), "T"].nunique()),
                     "settlement_times_high_prev_HO": int(B.loc[B["m_pre"] & (B["T"] >= CUT_MS), "T"].nunique()),
                     "median_sigma1h_bp": float(np.nanmedian(B["sig"]) * 1e4),
                     "median_abs_f_high_bp": float(np.nanmedian(np.abs(B.loc[B["m_pre"], "f_prev"])) * 1e4)}
    return res


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, date):
        return str(o)
    return o


if __name__ == "__main__":
    r = run()
    (OUT / "results.json").write_text(json.dumps(_clean(r), indent=1), encoding="utf-8")
    print(json.dumps(_clean({"family": r["family"], "H1": r["H1"], "H2": r["H2"]}), indent=0)[:6000])
