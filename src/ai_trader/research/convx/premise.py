"""D-CONVX-P (CONVX premise; descriptive): RB-1 reproductions, the weekly series (built, never fitted here), counts, PS-1(d)
null simulations of the registered rule on the real design and IP-1 power, committed alone before registration and before any
CONVX statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.convx.premise build w1 nulls assemble

build     sha256 of the inputs; EDGE20's closed trades per era from SIDEH's cached stream (560 / 469 / 790 / 131); BETATR's core
          series rebuilt by its frozen common.trade_daily from SIDEH's trades, closes.npz, core_basket.npz and basket.npz (BTC and
          ETH rows of series.npz, float32 exact; the basket core sum exact); the trend legs re-marked on the 08:00 grid (closed
          trades' increments must sum to net_r); the weekly grid, moves, in-position shares; the straddles from the option month
          files read one month at a time (7-day primary; 14-day and ETH arms); counts and mark staleness (D-CONVX-P).
w1        RB-1: OPTREL's w1 (optrel/days_BTC.parquet) on 20 random days (seeded) rebuilt from the month files: the hour-07
          snapshot by optw2.surface.snapshot, the D+1 smile by optw2.surface.fit_expiry (warm start = the expiry's previous
          svi fit in the stored smiles), w1 by o6fomc.build.atm_w at D 08:00.
nulls     per cell the three families' centred lines (the real Delta is used inside the bootstrap pivot and the planted worlds
          and never leaves); the registered rule's false support / contradiction rates in planted equal-cost worlds (Delta = 0)
          and its power at planted Delta 0.3 / 0.5 (era-stratified worlds: pooled + 2-of-3 clause); naive rules' false rates.
assemble  checks, sha256 pins -> premise.json. Only counts, centred lines and rates leave this step (no fit, break-even or
          Delta of the real data).
"""

from __future__ import annotations

import sys
from datetime import date, timedelta

import numpy as np

from . import common as C

BETATR = C.ROOT / "data" / "research" / "betatr"
SIDEH = C.ROOT / "data" / "research" / "sideh"
OPT = {"BTC": C.ROOT / "data" / "research" / "options", "ETH": C.ROOT / "data" / "research" / "options_eth"}
DELIV = C.ROOT / "data" / "research" / "svix"
N_W1 = 20


def _costs() -> dict:
    from ai_trader.agent.trend_sleeves import _costs as tc

    return tc()


def _np(p):
    f = np.load(p, allow_pickle=False)
    return {k: f[k] for k in f.files}


def trades_full(z: dict, S: dict) -> dict:
    """series.npz rows with entry / stop / net_r from SIDEH's trades (matched on symbol, side, entry_ms, exit_ms)."""
    key = {(str(S["symbol"][i]), int(S["side"][i]), int(S["entry_ms"][i]), int(S["exit_ms"][i])): i for i in range(len(S["entry_ms"]))}
    idx = np.asarray([key[(str(z["symbol"][i]), int(z["side"][i]), int(z["entry_ms"][i]), int(z["exit_ms"][i]))] for i in range(len(z["entry_ms"]))])
    return {"symbol": z["symbol"].astype(str), "side": z["side"], "entry_ms": z["entry_ms"], "exit_ms": z["exit_ms"],
            "entry": S["entry"][idx], "stop": S["stop"][idx], "net_r": S["net_r"][idx]}


# ============================================================================ option month files (one at a time)
def month_list(coin: str) -> list[tuple[int, int]]:
    fs = sorted(OPT[coin].glob(f"{coin.lower()}_*.parquet"))
    out = [(int(f.stem[-7:-3]), int(f.stem[-2:])) for f in fs]
    if coin == "BTC" and (2026, 12) not in out:
        out.append((2026, 12))                       # optw2.surface.month_rows adds the OPX every-print days to 12-04
    return out


def scan_months(coin: str) -> dict:
    """Per Friday: the hour-07 entry picks for expiries F+7 and F+14, and the settlement proxy of F as an expiry."""
    import polars as pl

    from ai_trader.research.optw2 import surface as SF

    entries: dict = {}
    settle: dict = {}
    stats = {"months": 0, "rows": 0}
    for (y, m) in month_list(coin):
        raw = SF.month_rows(coin, y, m)
        if raw.height == 0:
            continue
        stats["months"] += 1
        stats["rows"] += raw.height
        raw = raw.with_columns(pl.col("hour").dt.date().alias("day"), pl.col("hour").dt.hour().alias("hh"))
        fr = raw.filter((pl.col("hour").dt.weekday() == 5) & (pl.col("hh") == 7))
        for (d,), g in fr.group_by(["day"]):
            t8 = C.ms_of(d, 8)
            ok = g.filter(pl.col("last_mark").is_not_null() & pl.col("last_index").is_not_null() & (pl.col("last_mark") > 0))
            if ok.height == 0:
                continue
            i_last = int(np.argmax(ok["last_ts"].to_numpy()))
            S0 = float(ok["last_index"][i_last])
            tail = ok.filter(pl.col("last_ts") >= t8 - 30 * 60_000)
            settle[d] = float(np.median(tail["last_index"].to_numpy())) if tail.height else float("nan")
            ent = {"S0": S0, "S0_ts": int(ok["last_ts"][i_last])}
            for hz in (7, 14):
                e = d + timedelta(days=hz)
                ge = ok.filter(pl.col("expiry") == e)
                if ge.height == 0:
                    ent[hz] = None
                    continue
                pk = C.pick_straddle(ge["strike"].to_numpy(), ge["cp"].to_numpy(), ge["last_mark"].to_numpy(), ge["last_index"].to_numpy(),
                                     ge["last_ts"].to_numpy(), S0)
                if pk is not None:
                    pk["n_strikes_both"] = int(len(set(ge.filter(pl.col("cp") == "C")["strike"].to_list()) & set(ge.filter(pl.col("cp") == "P")["strike"].to_list())))
                ent[hz] = pk
            entries[d] = ent
        del raw, fr
    return {"entries": entries, "settle": settle, "stats": stats}


def deliv(coin: str) -> dict:
    import polars as pl

    d = pl.read_parquet(DELIV / f"deliv_{coin}.parquet")
    return {k: float(v) for k, v in zip(d["day"].to_list(), d["deliv"].to_list(), strict=True) if v is not None and np.isfinite(v)}


def straddle_weeks(coin: str, Fs: list[date], hz: int, scan: dict, dl: dict, cl: np.ndarray, t0: int = C.BC.GRID_START) -> dict:
    n = len(Fs)
    out = {k: np.full(n, np.nan) for k in ("K", "S0", "ST", "prem_c", "prem_p", "stale_c_min", "stale_p_min", "P", "P_nofee", "P_spread", "atm_dev")}
    out["st_src"] = np.asarray([""] * n, dtype=object)
    out["usable"] = np.zeros(n, bool)
    out["has_expiry"] = np.zeros(n, bool)
    for i, F in enumerate(Fs):
        ent = scan["entries"].get(F)
        if ent is None:
            continue
        pk = ent.get(hz)
        if pk is None:
            continue
        out["has_expiry"][i] = True
        e = F + timedelta(days=hz)
        if e in dl:
            ST, src = dl[e], "deliv"
        elif np.isfinite(scan["settle"].get(e, np.nan)):
            ST, src = scan["settle"][e], "index_0730"
        else:
            ST, src = float(C.BC.close_at(cl, np.asarray([C.ms_of(e, 8)]), t0)[0]), "perp_close"
        S0 = ent["S0"]
        t8 = C.ms_of(F, 8)
        out["K"][i], out["S0"][i], out["ST"][i] = pk["K"], S0, ST
        out["prem_c"][i], out["prem_p"][i] = pk["prem_c"], pk["prem_p"]
        out["stale_c_min"][i], out["stale_p_min"][i] = (t8 - pk["ts_c"]) / 60_000, (t8 - pk["ts_p"]) / 60_000
        out["atm_dev"][i] = pk["K"] / S0 - 1
        out["st_src"][i] = src
        out["usable"][i] = bool(abs(pk["K"] / S0 - 1) <= C.ATM_TOL and np.isfinite(ST))
        out["P"][i] = C.straddle_pnl(pk["K"], pk["prem_c"], pk["prem_p"], S0, ST, fees=True)
        out["P_nofee"][i] = C.straddle_pnl(pk["K"], pk["prem_c"], pk["prem_p"], S0, ST, fees=False)
        out["P_spread"][i] = C.straddle_pnl(pk["K"], pk["prem_c"], pk["prem_p"], S0, ST, fees=True, half_spread=C.HALF_SPREAD[coin])
    return out


# ============================================================================ build
def build() -> dict:
    out: dict = {}
    z = _np(BETATR / "series.npz")
    S = _np(SIDEH / "trades.npz")
    cz = _np(BETATR / "closes.npz")
    bz = _np(BETATR / "basket.npz")
    cb = _np(BETATR / "core_basket.npz")
    costs = _costs()
    out["sha16"] = {"series": C.sha_file(BETATR / "series.npz")[:16], "core_basket": C.sha_file(BETATR / "core_basket.npz")[:16],
                    "sideh_trades": C.sha_file(SIDEH / "trades.npz")[:16]}
    # ---- RB-1 (a): EDGE20's closed trades per era
    closed = S["exit_ms"] < C.INF
    out["rb1_edge20"] = {e: int(((S["entry_ms"] >= C.ERAS[e][0]) & (S["entry_ms"] < C.ERAS[e][1]) & closed).sum()) for e in ("E1", "E2", "E3", "HO")}
    # ---- RB-1 (b): BETATR's core series from its frozen code
    T = trades_full(z, S)
    syms = [str(s) for s in cz["syms"]]
    cl = {s: cz["CL"][j] for j, s in enumerate(syms)}
    rb = {}
    for sym in (C.BC.BTC, C.BC.ETH):
        ii = np.where(T["symbol"] == sym)[0]
        M = np.vstack([C.BC.trade_daily(int(T["side"][i]), float(T["entry"][i]), float(T["stop"][i]), int(T["entry_ms"][i]), int(T["exit_ms"][i]),
                                        float(T["net_r"][i]), cl[sym], costs).astype(np.float32) for i in ii])
        rb[sym] = {"rows": int(len(ii)), "equal": bool(np.array_equal(M, z["D"][ii])), "max_abs": float(np.max(np.abs(M - z["D"][ii])))}
    Bt = {k.split("_", 1)[1]: v for k, v in cb.items() if k.startswith("primary_")}
    keep = Bt["entry_ms"] >= C.BC.BOOK_START
    Bt = {k: v[keep] for k, v in Bt.items()}
    core_b = np.vstack([C.BC.trade_daily(int(Bt["side"][i]), float(Bt["entry"][i]), float(Bt["stop"][i]), int(Bt["entry_ms"][i]), int(Bt["exit_ms"][i]),
                                         float(Bt["net_r"][i]), cz["basket"], costs, rebal=bz["turnover"]) for i in range(len(Bt["entry_ms"]))]).sum(0)
    rb["basket_core"] = {"trades": int(len(Bt["entry_ms"])), "equal": bool(np.array_equal(core_b, z["core_basket"])),
                         "max_abs": float(np.max(np.abs(core_b - z["core_basket"])))}
    out["rb1_betatr_core"] = rb
    # ---- the weekly grid and legs
    legs = {}
    for coin, sym in (("BTC", C.BC.BTC), ("ETH", C.BC.ETH)):
        ii = np.where(T["symbol"] == sym)[0]
        W = np.vstack([C.trade_weeks(int(T["side"][i]), float(T["entry"][i]), float(T["stop"][i]), int(T["entry_ms"][i]), int(T["exit_ms"][i]),
                                     float(T["net_r"][i]), cl[sym], costs) for i in ii])
        cm = T["exit_ms"][ii] < C.INF
        sum_err = float(np.max(np.abs(W[cm].sum(1) - T["net_r"][ii][cm]))) if cm.any() else 0.0
        daily08 = W.sum(0)
        d08_long, d08_short = W[T["side"][ii] == 1].sum(0), W[T["side"][ii] == -1].sum(0)
        daily00 = z["D"][ii].astype(np.float64).sum(0)
        sf = np.abs(T["entry"][ii] - T["stop"][ii]) / T["entry"][ii]
        cfrac = (costs["maker"] + costs["peg_slip"] + costs["taker"] + costs["slip"]) / 1e4
        legs[(coin, "trades")] = {"entry_ms": T["entry_ms"][ii], "exit_ms": T["exit_ms"][ii], "side": T["side"][ii], "sf": sf,
                                  "cost_r": cfrac / (sf + cfrac)}
        sig = C.house_sigma(cl[sym])
        for hz in (7, 14):
            Fs = C.fridays(C.FIRST_F[coin] if hz == 7 else C.FIRST_F[coin], C.HO_LAST_F if hz == 7 else C.HO_LAST_F - timedelta(days=7), 7 if hz == 7 else 14)
            mv = C.moves(cl[sym], sig, Fs, hz)
            # 00:00-grid arm: the 7 (14) UTC days Friday .. Thursday of BETATR's own series
            d00 = np.asarray([int((C.ms_of(F, 0) - C.BC.BOOK_START) // C.DAY) for F in Fs])
            p00 = np.asarray([daily00[d:d + hz].sum() if d + hz <= len(daily00) else np.nan for d in d00])
            legs[(coin, hz)] = {"F": np.asarray([F.isoformat() for F in Fs]), "cell": np.asarray([C.cell_of(F) or "" for F in Fs]),
                                "Pt": C.sum_weeks(daily08, Fs, hz), "Pt00": p00, "x": mv["x"], "lr": mv["lr"], "sig": mv["sig"],
                                "Pt_long": C.sum_weeks(d08_long, Fs, hz), "Pt_short": C.sum_weeks(d08_short, Fs, hz),
                                "inpos": C.in_position_share(T["entry_ms"][ii], T["exit_ms"][ii], Fs, hz)}
        legs[(coin, "sum_err")] = sum_err
        legs[(coin, "n_trades")] = int(len(ii))
    out["trend_sum_err"] = {c: legs[(c, "sum_err")] for c in ("BTC", "ETH")}
    # ---- straddles (one month file at a time)
    cens = {}
    for coin, sym in (("BTC", C.BC.BTC), ("ETH", C.BC.ETH)):
        sc = scan_months(coin)
        dl = deliv(coin)
        for hz in (7, 14):
            L = legs[(coin, hz)]
            Fs = [date.fromisoformat(f) for f in L["F"]]
            sw = straddle_weeks(coin, Fs, hz, sc, dl, cl[sym])
            L.update({f"s_{k}": v for k, v in sw.items()})
        cens[coin] = sc["stats"]
    # ---- save (no fit, no break-even)
    arrs = {}
    for (coin, hz), L in ((k, v) for k, v in legs.items() if isinstance(k[1], int)):
        for k, v in L.items():
            arrs[f"{coin}{hz}_{k}"] = np.asarray(v).astype(str) if v.dtype == object else v
    for coin in ("BTC", "ETH"):
        for k, v in legs[(coin, "trades")].items():
            arrs[f"TR{coin}_{k}"] = v
    C.save_npz("weeks.npz", **arrs)
    # ---- counts (D-CONVX-P)
    cnt = {}
    for (coin, hz), L in ((k, v) for k, v in legs.items() if isinstance(k[1], int)):
        row = {}
        for c in C.CELLS:
            m = C.in_cell(L["cell"], c)
            if not m.any():
                continue
            u = m & L["s_usable"] & np.isfinite(L["Pt"]) & np.isfinite(L["x"])
            st = np.maximum(L["s_stale_c_min"], L["s_stale_p_min"])[m & L["s_has_expiry"]]
            row[c] = {"fridays": int(m.sum()), "expiry_in_h07": int((m & L["s_has_expiry"]).sum()), "usable": int(u.sum()),
                      "atm_within_1pct": int((m & (np.abs(L["s_atm_dev"]) <= C.ATM_TOL)).sum()),
                      "stale_min_q50_q90_max": [float(np.nanquantile(st, 0.5)), float(np.nanquantile(st, 0.9)), float(np.nanmax(st))] if len(st) and np.isfinite(st).any() else None,
                      "st_src": {s: int((m & (L["s_st_src"] == s)).sum()) for s in ("deliv", "index_0730", "perp_close")},
                      "trend_inpos_mean": float(np.mean(L["inpos"][m])), "trend_flat_weeks": int((m & (L["inpos"] == 0)).sum()),
                      "trend_nonzero_weeks": int((m & (np.abs(L["Pt"]) > 1e-12)).sum())}
        cnt[f"{coin}{hz}"] = row
    out["counts"] = cnt
    out["option_scan"] = cens
    out["trend_trades"] = {c: legs[(c, "n_trades")] for c in ("BTC", "ETH")}
    C.save("premise_build.json", out)
    C.log("[build]", {k: out[k] for k in ("sha16", "rb1_edge20", "rb1_betatr_core", "trend_sum_err")})
    C.log("[counts]", cnt)
    return out


# ============================================================================ w1 (RB-1 from the month files)
def w1() -> dict:
    import polars as pl

    from ai_trader.research.o6fomc import build as OB
    from ai_trader.research.optw2 import surface as SF

    o = pl.read_parquet(C.ROOT / "data" / "research" / "optrel" / "days_BTC.parquet")
    cols = o.columns
    f = o.filter(pl.col("ok") & (pl.col("w1") > 0) & (pl.col("fit_hh") == 7) & (pl.col("fit_day") == pl.col("day"))
                 & (pl.col("day") <= SF.BTC_HOURLY_END))
    rng = np.random.default_rng(C.SEED + 1)
    pick = sorted(rng.choice(f.height, N_W1, replace=False).tolist())
    rows = []
    sm_all = pl.read_parquet(str(SF.OUT / "surface" / "BTC" / "smiles_*.parquet")).filter(pl.col("kind") == "svi")
    for i in pick:
        r = f.row(i, named=True)
        D = r["day"]
        e1 = D + timedelta(days=1)
        raw = SF.month_rows("BTC", D.year, D.month)
        raw = raw.with_columns(pl.col("hour").dt.date().alias("day"), pl.col("hour").dt.hour().alias("hh"))
        g = raw.filter((pl.col("day") == D) & (pl.col("hh") == 7))
        s = SF.snapshot(g.drop("day", "hh"))
        u = s.filter(pl.col("usable") & (pl.col("expiry") == e1))
        prev = sm_all.filter((pl.col("expiry") == e1) & ((pl.col("day") < D) | ((pl.col("day") == D) & (pl.col("hh") < 7)))).sort("day", "hh")
        warm = None
        if prev.height:
            p = prev.row(prev.height - 1, named=True)
            warm = (p["s_vmin"], p["s_b"], p["s_rho"], p["s_m"], p["s_s"])
        res = {}
        for lab, wm in (("warm", warm), ("cold", None)):
            fx = SF.fit_expiry(u, wm) if u.height else None
            if fx is None:
                res[lab] = None
                continue
            w, _, _ = OB.atm_w(fx, None, C.ms_of(D, 8), e1)
            res[lab] = float(w)
        best = min((abs(np.log(v) - np.log(r["w1"])) for v in res.values() if v and v > 0), default=float("inf"))
        rows.append({"day": D.isoformat(), "w1_file": float(r["w1"]), "w1_warm": res["warm"], "w1_cold": res["cold"], "abs_log_diff": float(best)})
        del raw, g, s
    out = {"days": rows, "max_abs_log_diff": max(x["abs_log_diff"] for x in rows), "n": len(rows), "optrel_cols": cols,
           "exact_20": all(x["abs_log_diff"] == 0.0 for x in rows)}
    C.save("premise_w1.json", out)
    C.log("[w1]", {k: out[k] for k in ("n", "max_abs_log_diff", "exact_20")})
    return out


# ============================================================================ nulls (only centred lines and rates leave)
def cell_arrays(L: dict, cell: str, key_P: str = "s_P", key_t: str = "Pt", drop_flat: bool = False):
    m = C.in_cell(L["cell"], cell) & L["s_usable"] & np.isfinite(L[key_t]) & np.isfinite(L["x"]) & np.isfinite(L[key_P])
    if drop_flat:
        m &= L["inpos"] > 0
    return L["x"][m], L[key_t][m], L[key_P][m], m


def load_legs() -> dict:
    a = C.load_npz("weeks.npz")
    out: dict = {}
    for k, v in a.items():
        pre, name = k.split("_", 1)
        out.setdefault(pre, {})[name] = v
    for pre, L in out.items():
        if pre.startswith("TR"):
            continue
        L["s_usable"] = L["s_usable"].astype(bool)
        L["s_has_expiry"] = L["s_has_expiry"].astype(bool)
    return out


def strat_world(parts: list, k: int, rng, shift: float) -> dict:
    """Era-stratified planted worlds: each era's weeks resampled in 8-week blocks with the era's own plant; returns Delta per era
    and pooled (k worlds)."""
    out = {"era": [], "pooled": None}
    Xs, Ts, Ss = [], [], []
    for (x, Pt, Ps) in parts:
        f = C.fit_pair(x[None], Pt[None], Ps[None])
        a, b, d = f["ct"][0]
        e = Pt - (a + b * x * x + d * x)
        be0 = float(f["be_s"][0]) - shift
        J = C.block_idx(len(x), k, rng)
        xs = x[J]
        bb = b if b > 0 else abs(b) + 1e-9
        pt = bb * (xs * xs - be0 * be0) + d * xs + e[J]
        ps = Ps[J]
        out["era"].append(C.fit_pair(xs, pt, ps)["delta"])
        Xs.append(xs)
        Ts.append(pt)
        Ss.append(ps)
    fp = C.fit_pair(np.hstack(Xs), np.hstack(Ts), np.hstack(Ss))
    out["pooled"], out["b_pooled"] = fp["delta"], fp["ct"][:, 1]
    return out


def nulls() -> dict:
    legs = load_legs()
    rng = np.random.default_rng(C.SEED)
    res: dict = {}
    for key in ("BTC7", "BTC14", "ETH7"):
        L = legs[key]
        cells = [c for c in C.CELLS if (C.in_cell(L["cell"], c) & L["s_usable"]).sum() >= 12]
        R = None
        if key in ("BTC7", "ETH7"):
            coin = key[:3]
            tr = legs["TR" + coin]
            cz = np.load(BETATR / "closes.npz", allow_pickle=False)
            j = [str(s) for s in cz["syms"]].index(coin + "USDT")
            Fs = [date.fromisoformat(str(f)) for f in L["F"]]
            R = C.random_entry_legs(cz["CL"][j], tr["entry_ms"], tr["exit_ms"], tr["sf"], tr["cost_r"], Fs, 1000, rng)
        res[key] = {c: C.family_lines(*cell_arrays(L, c)[:3], rng, R=None if R is None else R[:, cell_arrays(L, c)[3]]) for c in cells}
    # primary: rule rates in planted worlds (era-stratified IS; HO alone)
    L = legs["BTC7"]
    lines = res["BTC7"]
    parts = [cell_arrays(L, e)[:3] for e in C.IS_ERAS]
    rates = {}
    for shift in (0.0, 0.3, 0.5, -0.3):
        w = strat_world(parts, 2000, rng, shift)
        pooled = w["pooled"]
        n_era = sum((w["era"][j] > lines[e]["hi"]).astype(int) for j, e in enumerate(C.IS_ERAS))
        sup = (pooled > 0) & (pooled > lines["IS"]["hi"]) & (n_era >= 2)
        con = pooled < lines["IS"]["lo"]
        r = {"support": float(sup.mean()), "contradict": float(con.mean()), "pooled_clause": float(((pooled > 0) & (pooled > lines["IS"]["hi"])).mean()),
             "era_clause": float((n_era >= 2).mean()), "naive_delta_gt_0": float((pooled > 0).mean()),
             "boot_line_only": float((pooled > lines["IS"]["fam"]["boot"]["q95"]).mean()),
             "shift_line_only": float((pooled > lines["IS"]["fam"]["shift"]["q95"]).mean())}
        if "HO" in lines:
            xh, th, sh_, _ = cell_arrays(L, "HO")
            wh = strat_world([(xh, th, sh_)], 2000, rng, shift)["pooled"]
            r["ho_clause"] = float((wh > max(0.0, lines["HO"]["hi"])).mean())
            r["ho_contradict"] = float((wh < lines["HO"]["lo"]).mean())
        rates[f"{shift:+.1f}"] = r
    res["rates_BTC7"] = rates
    # IP-1 proxy for a calendar-2027 later read: 51-week windows resampled (8-week blocks) from E3's weeks with E3's plant;
    # line = the planted-zero q95 (plant family only, a lower bound on the widest line), power at planted 0.3 / 0.5
    x3, t3, s3, _ = cell_arrays(L, "E3")
    lp = {}
    for n_w in (25, 51):
        sel = []
        for shift in (0.0, 0.3, 0.5):
            f = C.fit_pair(x3[None], t3[None], s3[None])
            a, b, d = f["ct"][0]
            e = t3 - (a + b * x3 * x3 + d * x3)
            be0 = float(f["be_s"][0]) - shift
            J = C.block_idx(len(x3), 2000, rng)[:, :n_w]
            xs = x3[J]
            pt = max(b, 1e-9) * (xs * xs - be0 * be0) + d * xs + e[J]
            sel.append(C.fit_pair(xs, pt, s3[J])["delta"])
        hi = C.q(sel[0], 0.95)
        lp[str(n_w)] = {"hi_plant": hi, "power_0.3": float((sel[1] > max(0.0, hi)).mean()), "power_0.5": float((sel[2] > max(0.0, hi)).mean())}
    res["later_proxy"] = lp
    res["power"] = {"IS_at_0.3": rates["+0.3"]["support"], "IS_at_0.3_x05": C.HAIRCUT * rates["+0.3"]["support"],
                    "IS_at_0.5": rates["+0.5"]["support"], "IS_at_0.5_x05": C.HAIRCUT * rates["+0.5"]["support"],
                    "HO_at_0.3": rates["+0.3"].get("ho_clause"), "HO_at_0.3_x05": C.HAIRCUT * (rates["+0.3"].get("ho_clause") or 0.0),
                    "size_support": rates["+0.0"]["support"], "size_contradict": rates["+0.0"]["contradict"],
                    "contradict_at_-0.3": rates["-0.3"]["contradict"]}
    C.save("premise_nulls.json", res)
    C.log("[nulls]", {k: {c: (round(v["lo"], 3), round(v["hi"], 3)) for c, v in res[k].items()} for k in ("BTC7", "BTC14", "ETH7")})
    C.log("[rates]", rates)
    return res


# ============================================================================ premise fix (after the first null run)
def fix() -> dict:
    """The first null run (premise_nulls.json) showed the shifted-move and random-entry families destroy the trend leg's convexity
    (b_t <= 0 -> BE_t capped), so their centred Delta has a lower tail near -5.3 .. -5.9 in every cell and the contradiction clause
    could never fire, while neither family produces Delta = 0 worlds. Fix (before registration): Delta's lines = widest over the
    bootstrap pivot and the planted equal-cost family; the two timing-destroying families set a convexity precondition b_line on
    the trend leg's x^2 coefficient. This step recomputes b_line per cell and the fixed rule's rates in planted worlds."""
    legs = load_legs()
    n0 = C.load("premise_nulls.json")
    rng = np.random.default_rng(C.SEED + 3)
    cz = np.load(BETATR / "closes.npz", allow_pickle=False)
    syms = [str(s) for s in cz["syms"]]
    res: dict = {"lines": {}}
    for key in ("BTC7", "BTC14", "ETH7"):
        L = legs[key]
        R = None
        if key in ("BTC7", "ETH7"):
            tr = legs["TR" + key[:3]]
            Fs = [date.fromisoformat(str(f)) for f in L["F"]]
            R = C.random_entry_legs(cz["CL"][syms.index(key[:3] + "USDT")], tr["entry_ms"], tr["exit_ms"], tr["sf"], tr["cost_r"], Fs, 1000, rng)
        res["lines"][key] = {}
        for c, v in n0[key].items():
            x, Pt, Ps, m = cell_arrays(L, c)
            fl = C.fixed_lines(v["fam"])
            bn = C.b_null(x, Pt, rng, R=None if R is None else R[:, m])
            res["lines"][key][c] = {**fl, **bn, "fam": v["fam"]}
    L = legs["BTC7"]
    ln = res["lines"]["BTC7"]
    parts = [cell_arrays(L, e)[:3] for e in C.IS_ERAS]
    rates = {}
    for shift in (0.0, 0.3, 0.5, 0.8, 1.0, -0.3, -0.5, -1.0):
        w = strat_world(parts, 2000, rng, shift)
        pooled, bt = w["pooled"], w["b_pooled"]
        n_era = sum((w["era"][j] > ln[e]["hi"]).astype(int) for j, e in enumerate(C.IS_ERAS))
        conv = bt > ln["IS"]["b_line"]
        sup = (pooled > 0) & (pooled > ln["IS"]["hi"]) & (n_era >= 2) & conv
        con = pooled < ln["IS"]["lo"]
        xh, th, sh_, _ = cell_arrays(L, "HO")
        wh = strat_world([(xh, th, sh_)], 2000, rng, shift)["pooled"]
        rates[f"{shift:+.1f}"] = {"support": float(sup.mean()), "contradict": float(con.mean()),
                                  "pooled_clause": float(((pooled > 0) & (pooled > ln["IS"]["hi"])).mean()), "era_clause": float((n_era >= 2).mean()),
                                  "convexity_clause": float(conv.mean()), "ho_clause": float((wh > max(0.0, ln["HO"]["hi"])).mean()),
                                  "ho_contradict": float((wh < ln["HO"]["lo"]).mean())}
    res["rates_fixed"] = rates
    res["power_fixed"] = {"size_support": rates["+0.0"]["support"], "size_contradict": rates["+0.0"]["contradict"],
                          "IS_at_0.3": rates["+0.3"]["support"], "IS_at_0.3_x05": C.HAIRCUT * rates["+0.3"]["support"],
                          "IS_at_0.5_x05": C.HAIRCUT * rates["+0.5"]["support"], "IS_at_1.0_x05": C.HAIRCUT * rates["+1.0"]["support"],
                          "contradict_at_-0.5_x05": C.HAIRCUT * rates["-0.5"]["contradict"], "contradict_at_-1.0_x05": C.HAIRCUT * rates["-1.0"]["contradict"],
                          "HO_at_0.3_x05": C.HAIRCUT * rates["+0.3"]["ho_clause"], "HO_at_1.0_x05": C.HAIRCUT * rates["+1.0"]["ho_clause"],
                          "ho_size": rates["+0.0"]["ho_clause"], "ho_size_contradict": rates["+0.0"]["ho_contradict"]}
    C.save("premise_fix.json", res)
    C.log("[fix lines]", {k: {c: (round(v["lo"], 3), round(v["hi"], 3), round(v["b_line"], 4)) for c, v in res["lines"][k].items()} for k in res["lines"]})
    C.log("[fix rates]", rates)
    return res


# ============================================================================ assemble
def assemble() -> dict:
    b = C.load("premise_build.json")
    w = C.load("premise_w1.json")
    n = C.load("premise_nulls.json")
    fx = C.load("premise_fix.json")
    cnt = b["counts"]["BTC7"]
    checks = {
        "series_sha": b["sha16"]["series"] == C.SERIES_SHA16,
        "core_basket_sha": b["sha16"]["core_basket"] == C.CORE_BASKET_SHA16,
        "sideh_trades_sha": b["sha16"]["sideh_trades"] == C.SIDEH_TRADES_SHA16,
        "rb1_edge20_560_469_790_131": b["rb1_edge20"] == {k: v for k, v in C.RB1_EDGE20.items()},
        "rb1_betatr_core_exact": all(v["equal"] for v in b["rb1_betatr_core"].values()),
        "rb1_optrel_w1_20_exact": bool(w["exact_20"]) and w["n"] == N_W1,
        "trend_08_marks_sum_to_net_r": max(b["trend_sum_err"].values()) < 1e-9,
        "usable_weeks_IS_ge_200": cnt["IS"]["usable"] >= 200,
        "usable_weeks_each_era_ge_60": all(cnt[e]["usable"] >= 60 for e in C.IS_ERAS),
        "size_support_le_0.05": fx["power_fixed"]["size_support"] <= 0.05,
        "size_contradict_le_0.05": fx["power_fixed"]["size_contradict"] <= 0.05,
        "ho_size_le_0.05": fx["power_fixed"]["ho_size"] <= 0.05 and fx["power_fixed"]["ho_size_contradict"] <= 0.05,
        "contradiction_reachable": fx["rates_fixed"]["-1.0"]["contradict"] > 0.0,
    }
    rel = ["data/research/betatr/series.npz", "data/research/betatr/closes.npz", "data/research/betatr/core_basket.npz",
           "data/research/betatr/basket.npz", "data/research/sideh/trades.npz", "data/research/svix/deliv_BTC.parquet",
           "data/research/svix/deliv_ETH.parquet", "data/research/optrel/days_BTC.parquet", "data/research/convx/weeks.npz"]
    out = {"checks": checks, "all_pass": all(checks.values()), "sha256": {r: C.sha_file(C.ROOT / r) for r in rel},
           "rb1": {"edge20": b["rb1_edge20"], "betatr_core": b["rb1_betatr_core"], "w1_max_abs_log_diff": w["max_abs_log_diff"]},
           "counts": b["counts"], "power": fx["power_fixed"], "later_proxy": n.get("later_proxy"), "lines": fx["lines"], "rates": fx["rates_fixed"],
           "first_run": {"power": n["power"], "rates": n["rates_BTC7"], "lines": {k: {c: {"hi": v["hi"], "lo": v["lo"]} for c, v in n[k].items()} for k in ("BTC7", "BTC14", "ETH7")}}}
    C.save("premise.json", out)
    C.log("[assemble]", checks, "all_pass", out["all_pass"])
    return out


if __name__ == "__main__":
    steps = {"build": build, "w1": w1, "nulls": nulls, "fix": fix, "assemble": assemble}
    for a in sys.argv[1:]:
        steps[a]()
