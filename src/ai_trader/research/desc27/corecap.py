"""D-CORE-CAP: capacity curve of spec A's core (BETATR's BTCUSDT / ETHUSDT legs) under SCALE's square-root impact on flow_1m
depth within 25 bp; the notional where the mean round-trip cost is 0.1 x the core's mean net R per trade (costs only).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.desc27.corecap

RB-1 first: BETATR core IS Sharpe (betatr.premise.books on series.npz) and the BTC + ETH minus alt-book Sharpe difference; core
trade counts per era; SCALE's primary Y and D25 by-coin Y for BTCUSDT / ETHUSDT (scale.impact on the f3 bin cache). Then the
registered table (block DESC27). Output: data/research/desc27/corecap.json and corecap_legs.csv.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import common as C

R = C.ROOT / "data" / "research"
COINS = ("BTCUSDT", "ETHUSDT")
LADDER = (1e4, 1e5, 2.5e5, 5e5, 1e6, 3e6, 1e7, 3e7, 1e8)
FRACS = (0.05, 0.10, 0.25)
Y_PRIMARY = 4.381939000052073
X_MAX = {"BTCUSDT": 0.40870667671525845, "ETHUSDT": 0.2249301556408481}
MIN_DV25 = 60
RB1_BETATR = {"sr_core_IS": 1.0344873553500318, "ni_btc_eth_core_dsr_IS": 0.35533029464077504}
RB1_COUNTS = {"E1": (33, 33), "E2": (25, 31), "E3": (35, 37), "HO": (9, 5)}
RB1_SCALE = {"Y_primary": 4.381939000052073, "Y_D25": {"BTCUSDT": 2.0244777118208845, "ETHUSDT": 2.554701096660718}}
TOL = 1e-9


def rb1() -> dict:
    from ai_trader.research.betatr import common as BC
    from ai_trader.research.betatr import premise as BP
    from ai_trader.research.scale import impact as SI

    out = {}
    z = BP.load_series()
    B = BP.books(z)
    m = BC.cell_days("IS")
    sr = float(BC.sharpe_rows(B["core"][m])[0])
    dsr = float(BC.sharpe_rows((B["btc"] + B["eth"])[m])[0] - BC.sharpe_rows(B["alt"][m])[0])
    out["betatr"] = {"sr_core_IS": {"got": sr, "want": RB1_BETATR["sr_core_IS"], "ok": abs(sr - RB1_BETATR["sr_core_IS"]) < TOL},
                     "ni_btc_eth_core_dsr_IS": {"got": dsr, "want": RB1_BETATR["ni_btc_eth_core_dsr_IS"], "ok": abs(dsr - RB1_BETATR["ni_btc_eth_core_dsr_IS"]) < TOL}}
    cnt = {}
    for e in ("E1", "E2", "E3", "HO"):
        lo, hi = BC.ERAS[e]
        em = (z["entry_ms"] >= lo) & (z["entry_ms"] < hi)
        got = (int((em & (z["symbol"] == BC.BTC)).sum()), int((em & (z["symbol"] == BC.ETH)).sum()))
        cnt[e] = {"got": got, "want": RB1_COUNTS[e], "ok": got == RB1_COUNTS[e]}
    out["betatr_counts"] = cnt
    d = SI.load_bins()
    yp = SI.fit(SI.curve(SI.sel(d)))["Y"]
    g25 = SI.sel(d, band="25")
    yc = {s: SI.fit(SI.curve(g25[g25["symbol"] == s]))["Y"] for s in COINS}
    out["scale"] = {"Y_primary": {"got": yp, "want": RB1_SCALE["Y_primary"], "ok": abs(yp - RB1_SCALE["Y_primary"]) < TOL},
                    **{f"Y_D25_{s}": {"got": yc[s], "want": RB1_SCALE["Y_D25"][s], "ok": abs(yc[s] - RB1_SCALE["Y_D25"][s]) < TOL} for s in COINS}}
    out["all_ok"] = bool(all(v["ok"] for v in out["betatr"].values()) and all(v["ok"] for v in cnt.values()) and all(v["ok"] for v in out["scale"].values()))
    del d, g25
    return out, z, yc


def bars(sym: str) -> dict:
    t = pq.read_table(R / "casclong" / "bn1h" / f"{sym}.parquet", columns=["ts", "open", "close", "qv"]).to_pandas()
    t = t.sort_values("ts").drop_duplicates("ts", keep="last")
    g = np.arange(int(t["ts"].iloc[0]), int(t["ts"].iloc[-1]) + C.H1, C.H1, dtype=np.int64)
    t = t.set_index("ts").reindex(g)
    day = g // C.DAY
    df = pd.DataFrame({"day": day, "close": t["close"].to_numpy(float), "qv": t["qv"].to_numpy(float), "ok": t["close"].notna().to_numpy()})
    dly = df.groupby("day").agg(close=("close", "last"), qv=("qv", "sum"), nb=("ok", "sum"))
    full = np.arange(int(dly.index.min()), int(dly.index.max()) + 1)
    dly = dly.reindex(full)
    dly.loc[dly["nb"] < 24, "close"] = np.nan        # a day's close only from a complete day (last bar opens 23:00)
    r = np.log(dly["close"]).diff().to_numpy()
    sig = C.ewma_sigma(r)                              # value on day j uses returns through j
    dly["sigma_d_next"] = sig                          # -> the sigma known at day j + 1 00:00
    dly["adv30_next"] = dly["qv"].where(dly["nb"] == 24).rolling(30, min_periods=20).median()
    hq = pd.Series(t["qv"].to_numpy(float), index=g)
    med720 = hq.rolling(720, min_periods=480).median().shift(1)      # 30 days of hours strictly before the leg's hour
    return {"g": g, "open": t["open"].to_numpy(float), "qv": t["qv"].to_numpy(float), "daily": dly, "med720": med720.to_numpy()}


def kappa(sym: str, b: dict) -> dict:
    dp = pq.read_table(R / "scale" / "day_panel.parquet", columns=["symbol", "day", "y25_d", "n_dv25"]).to_pandas()
    dp = dp[(dp["symbol"] == sym) & (dp["n_dv25"] >= MIN_DV25) & np.isfinite(dp["y25_d"])].copy()
    dp["dnum"] = (pd.to_datetime(dp["day"]).astype("datetime64[ns]").astype("int64") // 10 ** 6) // C.DAY
    dly = b["daily"]
    rows = []
    for _, r in dp.iterrows():
        k = int(r["dnum"])
        if k in dly.index and dly.loc[k, "nb"] == 24 and dly.loc[k, "qv"] > 0:
            rows.append(math.exp(r["y25_d"]) / (dly.loc[k, "qv"] / 24.0))
    rows = np.asarray(rows)
    return {"kappa": float(np.median(rows)) if len(rows) else float("nan"), "days": int(len(rows)),
            "q25": float(np.quantile(rows, 0.25)) if len(rows) else float("nan"), "q75": float(np.quantile(rows, 0.75)) if len(rows) else float("nan"),
            "median_D25_usd": float(np.median(np.exp(dp["y25_d"]))) if len(dp) else float("nan")}


def legs(z: dict, S: dict, bb: dict, kap: dict) -> pd.DataFrame:
    from ai_trader.research.betatr import common as BC

    closed = (z["exit_ms"] < BC.INF) & np.isin(z["symbol"], COINS) & (z["entry_ms"] >= BC.BOOK_START)
    idx = np.flatnonzero(closed)
    key = {(str(S["symbol"][i]), int(S["entry_ms"][i])): i for i in range(len(S["entry_ms"]))}
    out = []
    for i in idx:
        sym = str(z["symbol"][i])
        j = key[(sym, int(z["entry_ms"][i]))]
        b = bb[sym]
        g0 = int(b["g"][0])
        ie = (int(z["entry_ms"][i]) // C.H1 * C.H1 - g0) // C.H1
        ix = (int(z["exit_ms"][i]) // C.H1 * C.H1 - g0) // C.H1
        row = {"symbol": sym, "entry_ms": int(z["entry_ms"][i]), "exit_ms": int(z["exit_ms"][i]), "net_r": float(z["D"][i].astype(np.float64).sum()),
               "net_r_sideh": float(S["net_r"][j]), "entry": float(S["entry"][j]), "stop": float(S["stop"][j]), "side": int(S["side"][j])}
        row["s"] = abs(row["entry"] - row["stop"]) / row["entry"]
        ok = 0 <= ix < len(b["g"])
        row["px_exit"] = float(b["open"][ix]) if ok else np.nan
        dly = b["daily"]
        for leg, h, t in (("e", ie, row["entry_ms"]), ("x", ix, row["exit_ms"])):
            dprev = t // C.DAY - 1
            good = 0 <= h < len(b["g"])
            row[f"V_{leg}"] = float(b["qv"][h]) if good else np.nan
            row[f"V30_{leg}"] = float(b["med720"][h]) if good else np.nan
            row[f"sig_{leg}"] = float(dly.loc[dprev, "sigma_d_next"]) if dprev in dly.index else np.nan
            row[f"adv_{leg}"] = float(dly.loc[dprev, "adv30_next"]) if dprev in dly.index else np.nan
            row[f"D25_{leg}"] = kap[sym]["kappa"] * row[f"V_{leg}"]
        out.append(row)
    return pd.DataFrame(out)


def unit_costs(L: pd.DataFrame, Y: dict, depth: str = "V", kmul: float = 1.0, model: str = "M1", entry_only: bool = False,
               kap: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per trade cost at Q = 1 USD: (in R, as a fraction of entry notional); both scale with sqrt(Q)."""
    y = L["symbol"].map(Y).to_numpy(float)
    rx = (L["px_exit"] / L["entry"]).to_numpy(float)
    s = L["s"].to_numpy(float)
    if model == "M1":
        k = L["symbol"].map({c: kap[c]["kappa"] for c in COINS}).to_numpy(float) * kmul
        De = k * L[f"{depth}_e"].to_numpy(float)
        Dx = k * L[f"{depth}_x"].to_numpy(float)
        Ie = y * L["sig_e"].to_numpy(float) / math.sqrt(1440) / np.sqrt(De)
        Ix = y * L["sig_x"].to_numpy(float) / math.sqrt(1440) * np.sqrt(rx) / np.sqrt(Dx)
    elif model == "M4":
        Ie = 1.0 * L["sig_e"].to_numpy(float) / np.sqrt(L["adv_e"].to_numpy(float))
        Ix = 1.0 * L["sig_x"].to_numpy(float) * np.sqrt(rx) / np.sqrt(L["adv_x"].to_numpy(float))
    else:
        raise ValueError(model)
    if entry_only:
        Ix = np.zeros_like(Ix)
    cost_r = (Ie + Ix * rx) / s
    cost_frac = Ie + Ix * rx
    return cost_r, cost_frac


def cell_table(L: pd.DataFrame, mask: np.ndarray, cr: np.ndarray, cf: np.ndarray) -> dict:
    ok = mask & np.isfinite(cr)
    n = int(ok.sum())
    if n == 0:
        return {"n": 0}
    rbar = float(L.loc[ok, "net_r"].mean())
    a = float(cr[ok].mean())
    out = {"n": n, "n_dropped_missing_inputs": int((mask & ~np.isfinite(cr)).sum()), "Rbar": rbar, "median_s": float(L.loc[ok, "s"].median()),
           "cost_R_at_1usd": a, "curve": {f"{int(q)}": {"cost_R": a * math.sqrt(q), "cost_bp": float(cf[ok].mean() * math.sqrt(q) * 1e4)} for q in LADDER}}
    for f in FRACS:
        out[f"Qstar_{f}"] = float((f * rbar / a) ** 2) if rbar > 0 and a > 0 else 0.0
    out["Qstar"] = out["Qstar_0.1"]
    out["risk_usd_at_Qstar"] = out["Qstar"] * out["median_s"]
    return out


def run() -> dict:
    t0 = time.time()
    from ai_trader.research.betatr import common as BC

    res = {"version": C.VERSION, "id": "D-CORE-CAP"}
    res["rb1"], z, yc = rb1()
    C.log("[corecap] rb1", res["rb1"]["all_ok"], f"{time.time() - t0:.0f}s")
    S = dict(np.load(R / "sideh" / "trades.npz"))
    bb = {s: bars(s) for s in COINS}
    kap = {s: kappa(s, bb[s]) for s in COINS}
    res["kappa"] = kap
    L = legs(z, S, bb, kap)
    del z
    res["legs"] = {"n": int(len(L)), "max_abs_netR_vs_sideh": float(np.nanmax(np.abs(L["net_r"] - L["net_r_sideh"]))),
                   "missing_exit_bar": int(L["px_exit"].isna().sum()),
                   "median_V_e": {s: float(L.loc[L["symbol"] == s, "V_e"].median()) for s in COINS},
                   "median_D25_e": {s: float(L.loc[L["symbol"] == s, "D25_e"].median()) for s in COINS},
                   "median_sigma_d_e": {s: float(L.loc[L["symbol"] == s, "sig_e"].median()) for s in COINS}}
    cells = {"IS": (BC.ERAS["E1"][0], BC.ERAS["E3"][1]), **{e: BC.ERAS[e] for e in ("E1", "E2", "E3", "HO")}}
    groups = {"BTCUSDT": L["symbol"] == "BTCUSDT", "ETHUSDT": L["symbol"] == "ETHUSDT", "core": L["symbol"].isin(COINS)}
    specs = {"primary": dict(Y=yc, depth="V"), "arm_a_M4": dict(Y=yc, model="M4"), "arm_b_kappa_half": dict(Y=yc, depth="V", kmul=0.5),
             "arm_c_V30": dict(Y=yc, depth="V30"), "arm_d_Ypooled": dict(Y={c: Y_PRIMARY for c in COINS}, depth="V"),
             "arm_e_entry_only": dict(Y=yc, depth="V", entry_only=True)}
    tab = {}
    for nm, sp in specs.items():
        cr, cf = unit_costs(L, kap=kap, **sp)
        tab[nm] = {g: {c: cell_table(L, (gm & (L["entry_ms"] >= lo) & (L["entry_ms"] < hi)).to_numpy(), cr, cf) for c, (lo, hi) in cells.items()}
                   for g, gm in groups.items()}
        if nm == "primary":
            L["cost_R_1usd"] = cr
    res["tables"] = tab
    # share of legs beyond SCALE's largest calibrated D25 bin at the IS core Q*
    q = tab["primary"]["core"]["IS"]["Qstar"]
    xe = q / L["D25_e"]
    xx = q * (L["px_exit"] / L["entry"]) / L["D25_x"]
    xm = L["symbol"].map(X_MAX)
    res["beyond_bin_at_core_IS_Qstar"] = {"Qstar": q, "share_entry_legs": float((xe > xm).mean()), "share_exit_legs": float((xx > xm).mean())}
    C.save_csv("corecap_legs.csv", L)
    res["secs"] = time.time() - t0
    C.save("corecap.json", res)
    C.log("[corecap]", {g: (tab["primary"][g]["IS"]["n"], round(tab["primary"][g]["IS"]["Rbar"], 3), round(tab["primary"][g]["IS"]["Qstar"])) for g in groups},
          f"{res['secs']:.0f}s")
    return res


if __name__ == "__main__":
    run()
