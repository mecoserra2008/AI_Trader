"""D-SIDEH-P (SIDEH premise; descriptive): the cached EDGE20 stream, RB-1 reproductions, the point-in-time basket hedges, side
census, PS-1(d) real-design nulls and IP-1 power for MEC-SPECA-SIDEH-BN, DIR-SPECA-RESID-BN and OVL-SPECA-LONGONLY-BN, committed
alone before registration and before any SIDEH statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sideh.premise walk | features | rb1 | nulls | book | assemble

walk      STOPBN's stream walked by edge20.book.walk (frozen; k 4.0 from 2020-01-01); trades cached to trades.npz, the stream's
          screened 1h closes as hourly log returns to returns.npz; RB-1: EDGE20's closed counts and mean net R per era (printed in
          its report), the ideation pilot's side counts (all and non-BTC).
features  the hedges (common's HEDGE CONSTRUCTION): per closed trade the leave-one-out alt-basket move, BTC move, trailing 30-day
          beta, hR, hR_btc, hR_beta; the coin's trailing 30-day quote-volume tercile among the 20 coins (known before the entry day);
          the frozen bn1h cluster class at the entry (edge20.book.Classes 'lab'). Census: counts only (no group mean of R or hR).
rb1       SPECLIQ's SIDE cells as a code check: specliq.common.wdiff on BYSTREAM's stream and SPECLIQ's features.npz hR
          (printed in SPECLIQ's report: IS -0.545, se 0.124, 5,383 / 3,870; HO -0.971).
nulls     MEC and DIR: null t* per family and cell (IS pooled, E1, E2, E3, HO); lines (widest q95 / q05); each family's size under
          the lines; the bare CR1 t and single-family lines read on the other families; IP-1 power at the planted effects.
book      OVL: the two-sided and long-only 3-slot books (edge20.book.run_book, sector clause = the live rule); null t* per family:
          whole-block bootstrap of the centred daily difference (both skews), placebo long books from side labels permuted within
          30-day blocks and from day-shifted side labels (centred); lines; power; admitted counts (no R).
assemble  checks, registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C


# ============================================================================ walk
def walk() -> dict:
    from ai_trader.research.edge20 import book as EB

    st = EB.stream()
    closed, opened = EB.walk(st)
    C.log(f"[walk] {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    allt = closed + opened
    syms = list(st["symbols"])
    arr = {"symbol": np.asarray([t["symbol"] for t in allt]), "side": np.asarray([int(t["side"]) for t in allt], np.int64),
           "entry": np.asarray([float(t["entry"]) for t in allt]), "stop": np.asarray([float(t["stop"]) for t in allt]),
           "entry_ms": np.asarray([int(t["entry_ms"]) for t in allt], np.int64),
           "exit_ms": np.asarray([C.INF if t.get("exit_ms") is None else int(t["exit_ms"]) for t in allt], np.int64),
           "net_r": np.asarray([np.nan if t.get("net_r") is None else float(t["net_r"]) for t in allt])}
    C.guard(C.OUT / "trades.npz")
    np.savez_compressed(C.OUT / "trades.npz", **arr)
    nh = int((C.GRID_END - C.GRID_START) // C.H1)
    R = np.full((nh, len(syms)), np.nan, np.float64)
    first = []
    for j, s in enumerate(syms):
        p = st["data"][s]["path"]
        R[:, j] = C.coin_returns(p["ts"], p["c"], C.GRID_START, nh)
        first.append(int(p["ts"][0]) if len(p["ts"]) else C.INF)
    np.savez_compressed(C.guard(C.OUT / "returns.npz"), R=R.astype(np.float32), syms=np.asarray(syms), first_ms=np.asarray(first, np.int64))
    closed_m = arr["exit_ms"] < C.INF
    rb = {}
    for e in C.SEGS:
        m = C.cell_mask(arr["entry_ms"], e) & closed_m
        nb = m & (arr["symbol"] != C.BTC)
        rb[e] = {"closed": int(m.sum()), "closed_ref": C.RB1_EDGE20[e], "mean_R": float(np.mean(arr["net_r"][m])), "mean_R_ref": C.RB1_EDGE20_MEAN[e],
                 "long_short": [int((m & (arr["side"] == 1)).sum()), int((m & (arr["side"] == -1)).sum())], "long_short_pilot": list(C.PILOT_SIDES[e]),
                 "long_short_nonbtc": [int((nb & (arr["side"] == 1)).sum()), int((nb & (arr["side"] == -1)).sum())],
                 "long_short_nonbtc_pilot": list(C.PILOT_SIDES_NB[e]), "open": int((C.cell_mask(arr["entry_ms"], e) & ~closed_m).sum())}
    pre = arr["entry_ms"] < C.ERAS["E1"][0]
    out = {"symbols": syms, "n_closed": len(closed), "n_open": len(opened), "rb1_edge20": rb,
           "pre2021": {"closed": int((pre & closed_m).sum()), "long_short": [int((pre & closed_m & (arr["side"] == 1)).sum()), int((pre & closed_m & (arr["side"] == -1)).sum())]},
           "first_bar": {s: C.iso(f) for s, f in zip(syms, first, strict=True)}, "hours": nh}
    C.save("premise_walk.json", out)
    C.log("[walk]", {e: (rb[e]["closed"], round(rb[e]["mean_R"], 3), rb[e]["long_short"], rb[e]["long_short_nonbtc"]) for e in C.SEGS})
    return out


def trades() -> dict:
    return C.load_npz("trades.npz")


def returns() -> dict:
    f = C.load_npz("returns.npz")
    return {"R": f["R"].astype(np.float64), "syms": [str(s) for s in f["syms"]], "first_ms": {str(s): int(v) for s, v in zip(f["syms"], f["first_ms"], strict=True)}}


# ============================================================================ features
def hedge_moves(T: dict, RR: dict) -> dict:
    """Per trade (closed only; NaN otherwise): LOO alt-basket move, BTC move, trailing beta, constituent count, thin hours."""
    R, syms, first = RR["R"], RR["syms"], RR["first_ms"]
    col = {s: j for j, s in enumerate(syms)}
    n = len(T["entry_ms"])
    move, mbtc, beta, ncon, thin = (np.full(n, np.nan) for _ in range(5))
    for i in range(n):
        if T["exit_ms"][i] >= C.INF:
            continue
        s = str(T["symbol"][i])
        cols = C.constituents(syms, first, s, int(T["entry_ms"][i]))
        h0, h1 = C.window(int(T["entry_ms"][i]), int(T["exit_ms"][i]))
        h0c, h1c = max(h0, 0), min(max(h1, h0), R.shape[0])
        bm = C.basket_mean(R[h0c:h1c][:, cols]) if cols else np.zeros(h1c - h0c)
        move[i] = float(bm.sum())
        thin[i] = float(np.mean(np.isfinite(R[h0c:h1c][:, cols]).sum(1) < C.MIN_BASKET)) if (cols and h1c > h0c) else 1.0
        mbtc[i] = float(np.nansum(R[h0c:h1c, col[C.BTC]]))
        ncon[i] = len(cols)
        a = max(h0c - C.BETA_H, 0)
        rb = C.basket_mean(R[a:h0c][:, cols]) if cols else np.zeros(h0c - a)
        full_rb = np.full(h0c, np.nan)
        full_rb[a:h0c] = np.where(np.isfinite(R[a:h0c][:, cols]).sum(1) >= C.MIN_BASKET, rb, np.nan) if cols else np.nan
        beta[i] = C.beta_before(R[:h0c, col[s]], full_rb, h0c)
    return {"move": move, "move_btc": mbtc, "beta": beta, "n_const": ncon, "thin_share": thin}


def vol_terciles(syms: list[str], T: dict) -> np.ndarray:
    """The coin's tercile (0 low .. 2 top) of trailing 30-day quote volume among the 20 coins, known before the entry day."""
    from ai_trader.research.specliq import common as SQ
    from ai_trader.research.stopbn.data import bn_bars_1h

    d0 = C.GRID_START // C.DAY
    nd = int((C.GRID_END - C.GRID_START) // C.DAY) + 1
    Q = np.zeros((len(syms), nd))
    first = np.full(len(syms), 10**9, np.int64)
    last = np.full(len(syms), -1, np.int64)
    for k, s in enumerate(syms):
        b1, _ = bn_bars_1h(s)
        if b1.height == 0:
            continue
        b = {"ts": b1["ts"].to_numpy().astype(np.int64), "qv": b1["turnover"].to_numpy().astype(float)}
        Q[k], first[k], last[k] = SQ.qv_days(b, d0, nd)
    lab, _ = SQ.tercile_table(Q, first, last, C.LIQ_WIN_D)
    six = {s: i for i, s in enumerate(syms)}
    row = np.asarray([six[str(s)] for s in T["symbol"]], np.int64)
    dg = np.clip((T["entry_ms"] // C.DAY - d0).astype(np.int64), 0, nd - 1)
    return lab[row, dg]


def cluster_class(syms: list[str], T: dict) -> np.ndarray:
    """'btc_beta' / 'clus:<id>' / 'none' / 'pre' (before the first frozen origin) at the entry (edge20.book.Classes, 'lab')."""
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.redata import sect as RS

    K = EB.Classes(syms, RS.effective_labels())
    q = K.origin_index(T["entry_ms"])
    out = []
    for i, s in enumerate(T["symbol"]):
        s = str(s)
        if q[i] < 0:
            out.append("pre")
        elif s in K.bb[q[i]]:
            out.append("btc_beta")
        elif s in K.parts["lab"][q[i]]:
            out.append(f"clus:{K.parts['lab'][q[i]][s]}")
        else:
            out.append("none")
    return np.asarray(out)


def features() -> dict:
    T, RR = trades(), returns()
    H = hedge_moves(T, RR)
    side = T["side"].astype(float)
    hR = C.hedged_r(T["net_r"], side, T["entry"], T["stop"], H["move"])
    hRb = C.hedged_r(T["net_r"], side, T["entry"], T["stop"], H["move_btc"])
    hRbeta = C.hedged_r(T["net_r"], side, T["entry"], T["stop"], H["move"], H["beta"])
    vt = vol_terciles(RR["syms"], T)
    cl = cluster_class(RR["syms"], T)
    # the non-LOO basket (present non-BTC coins, no membership rule) for the placebo-hedge worlds
    R = RR["R"]
    nb = [j for j, s in enumerate(RR["syms"]) if s != C.BTC]
    m_all = C.basket_mean(R[:, nb])
    np.savez_compressed(C.guard(C.OUT / "features.npz"), hR=hR, hR_btc=hRb, hR_beta=hRbeta, move=H["move"], move_btc=H["move_btc"], beta=H["beta"],
                        n_const=H["n_const"], thin_share=H["thin_share"], vol_tercile=vt, cluster=cl, m_all=m_all)
    closed = T["exit_ms"] < C.INF
    nbm = T["symbol"] != C.BTC
    cen = {}
    for c in C.CELLS:
        m = C.cell_mask(T["entry_ms"], c) & closed
        u = m & nbm
        cen[c] = {"closed": int(m.sum()), "nonbtc_closed": int(u.sum()), "hR_finite_nonbtc": int((u & np.isfinite(hR)).sum()),
                  "short_long_nonbtc": [int((u & (T["side"] == -1)).sum()), int((u & (T["side"] == 1)).sum())],
                  "short_long_btc": [int((m & ~nbm & (T["side"] == -1)).sum()), int((m & ~nbm & (T["side"] == 1)).sum())],
                  "constituents_q": [float(np.nanpercentile(H["n_const"][u], q)) for q in (0, 50, 100)] if u.any() else None,
                  "thin_hour_share_mean": float(np.nanmean(H["thin_share"][u])) if u.any() else None,
                  "beta_median": float(np.nanmedian(H["beta"][u])) if u.any() else None,
                  "beta_q05_q95": [float(np.nanpercentile(H["beta"][u], 5)), float(np.nanpercentile(H["beta"][u], 95))] if u.any() else None,
                  "side_x_vol_tercile": {f"{'short' if sd < 0 else 'long'}_{t}": int((u & (T["side"] == sd) & (vt == t)).sum()) for sd in (-1, 1) for t in (-1, 0, 1, 2)},
                  "side_x_class": {f"{'short' if sd < 0 else 'long'}_{k}": int((u & (T["side"] == sd) & np.char.startswith(cl.astype(str), k)).sum())
                                   for sd in (-1, 1) for k in ("btc_beta", "clus:", "none", "pre")},
                  "blocks": int(len(np.unique(C.block_of(T["entry_ms"][u])))) if u.any() else 0}
    out = {"census": cen, "hedge": "common.HEDGE CONSTRUCTION (LOO equal-weight alt basket, point in time)", "min_basket": C.MIN_BASKET, "elig_d": C.ELIG_D}
    C.save("features.json", out)
    C.log("[features]", {c: (cen[c]["short_long_nonbtc"], cen[c]["hR_finite_nonbtc"], cen[c]["constituents_q"], cen[c]["beta_median"]) for c in C.CELLS})
    return out


# ============================================================================ rb1 (SPECLIQ code check)
def rb1() -> dict:
    from ai_trader.research.bystream import common as BS
    from ai_trader.research.specliq import common as SQ
    from ai_trader.research.specliq import premise as SP

    BS.gate()
    S = BS.read_stream()
    F = np.load(SQ.OUT / "features.npz", allow_pickle=False)
    F = {k: F[k] for k in F.files}
    out = {}
    for sg in SQ.SEG_LIST:
        dz = SP._design(S, F, sg)
        ix = np.flatnonzero(SP._side_used(S, F, dz))
        sd, h, blk = S["side"][ix], F["hR"][ix], dz["blk"][ix]
        B, _ = SQ.onehot(blk)
        D, se, t = SQ.wdiff(h, (sd == -1)[None, :], (sd == 1)[None, :], None, B)
        out[sg] = {"D": float(D[0]), "se": float(se[0]), "t": float(t[0]), "nF": int((sd == -1).sum()), "nA": int((sd == 1).sum()), "ref": C.RB1_SPECLIQ[sg]}
    ok = (abs(out["IS"]["D"] - C.RB1_SPECLIQ["IS"]["D"]) < 0.0005 and abs(out["IS"]["se"] - C.RB1_SPECLIQ["IS"]["se"]) < 0.0005
          and out["IS"]["nF"] == C.RB1_SPECLIQ["IS"]["nF"] and out["IS"]["nA"] == C.RB1_SPECLIQ["IS"]["nA"] and abs(out["HO"]["D"] - C.RB1_SPECLIQ["HO"]["D"]) < 0.0005)
    res = C.jsonable(__import__("json").loads((SQ.OUT / "res.json").read_text(encoding="utf-8")))["MEC-SPECA-SIDE-BY"]["cells"]
    exact = all(abs(out[sg]["D"] - res[sg]["D"]) < 1e-12 and abs(out[sg]["se"] - res[sg]["se"]) < 1e-12 for sg in SQ.SEG_LIST)
    o = {"cells": out, "printed_ok": bool(ok), "stored_exact": bool(exact)}
    C.save("premise_rb1.json", o)
    C.log("[rb1]", o)
    return o


# ============================================================================ nulls (MEC, DIR)
def _design(T: dict, F: dict, c: str) -> dict:
    closed = T["exit_ms"] < C.INF
    m = C.cell_mask(T["entry_ms"], c) & closed & (T["symbol"] != C.BTC) & np.isfinite(F["hR"])
    ix = np.flatnonzero(m)
    e = T["entry_ms"][ix]
    d_abs = e // C.DAY
    d0 = int(d_abs.min())
    coin = np.unique(T["symbol"][ix], return_inverse=True)[1]
    return {"ix": ix, "blk": C.block_of(e), "day": d_abs - d0, "nd": int(d_abs.max() - d0 + 1), "coin": coin,
            "h0": C.hour_index(e), "h1": C.hour_index(T["exit_ms"][ix]), "s": np.abs(T["entry"][ix] - T["stop"][ix]) / T["entry"][ix],
            "side": T["side"][ix].astype(np.int64), "R": T["net_r"][ix]}


def placebo_moves(m_all: np.ndarray, h0: np.ndarray, h1: np.ndarray, rng, k: int) -> np.ndarray:
    """(k, n) basket moves over each trade's window with the non-LOO basket circularly shifted by >= 90 days."""
    nh = len(m_all)
    lo = C.PLACEBO_MIN_D * 24
    out = np.empty((k, len(h0)))
    for w in range(k):
        sh = int(rng.integers(lo, nh - lo))
        cum = np.concatenate([[0.0], np.cumsum(np.roll(m_all, sh))])
        out[w] = cum[np.clip(h1, 0, nh)] - cum[np.clip(h0, 0, nh)]
    return out


def side_worlds(dz: dict, y: np.ndarray, m_all: np.ndarray, rng, n_world: int = C.N_WORLD) -> dict:
    from ai_trader.research.specliq import common as SQ

    lab = dz["side"]
    f, a = lab == -1, lab == 1
    T = {}
    for fam in C.SIDE_FAMS:
        if fam == "placebo":
            B = C.onehot(dz["blk"])
            Ds, ses = [], []
            for done in range(0, n_world, C.CHUNK):
                k = min(C.CHUNK, n_world - done)
                mv = placebo_moves(m_all, dz["h0"], dz["h1"], rng, k)
                Y = dz["R"][None, :] - lab[None, :] * mv / dz["s"][None, :]
                for yy in Y:
                    D, se, _ = SQ.wdiff(yy, f[None, :], a[None, :], None, B)
                    Ds.append(D[0])
                    ses.append(se[0])
            D, se = np.asarray(Ds), np.asarray(ses)
            Dc = D - np.nanmean(D)                                  # centred: the placebo hedge's extra noise, shape only
            T[fam] = {"D": Dc, "se": se, "t": Dc / se}
            continue
        r = SQ.t_worlds(fam, y, lab, -1, 1, dz["blk"], dz["blk"], dz["day"], dz["coin"], dz["nd"], rng, n_world)
        if fam == "dayshift":                                       # centred (the daily side composition's between-day part)
            Dc = r["D"] - np.nanmean(r["D"])
            r = {**r, "D": Dc, "t": np.where(r["se"] > 0, Dc / r["se"], np.nan)}
        T[fam] = r
    return T


def resid_worlds(dz: dict, y: np.ndarray, m_all: np.ndarray, rng, n_world: int = C.N_WORLD) -> dict:
    T = {}
    yc = y - y.mean()
    T["blockboot+"] = C.blockboot1(yc, dz["blk"], rng, n_world)
    T["blockboot-"] = C.blockboot1(-yc, dz["blk"], rng, n_world)
    Ds, ses = [], []
    for done in range(0, n_world, C.CHUNK):
        k = min(C.CHUNK, n_world - done)
        mv = placebo_moves(m_all, dz["h0"], dz["h1"], rng, k)
        for row in dz["R"][None, :] - dz["side"][None, :] * mv / dz["s"][None, :]:
            st = C.mean1(row, dz["blk"])
            Ds.append(st["D"])
            ses.append(st["se"])
    D, se = np.asarray(Ds), np.asarray(ses)
    Dc = D - np.nanmean(D)
    T["placebo"] = {"D": Dc, "se": se, "t": Dc / se}
    return T


def _size(T: dict, thr: dict) -> dict:
    return {f: {"false_hi": float(np.nanmean(v["t"] > thr["hi"])), "false_lo": float(np.nanmean(v["t"] < thr["lo"])),
                "bare_t_false_hi": float(np.nanmean(v["t"] > 1.645)), "bare_t_false_lo": float(np.nanmean(v["t"] < -1.645)),
                "t_q05": float(np.nanpercentile(v["t"], 5)), "t_q95": float(np.nanpercentile(v["t"], 95)),
                "D_sd": float(np.nanstd(v["D"], ddof=1)), "se_median": float(np.nanmedian(v["se"]))} for f, v in T.items()}


def _single(T: dict, ref: str) -> dict:
    """A rule with one family's lines read on the other families (the 'one null alone' check)."""
    q = {"hi": float(np.nanpercentile(T[ref]["t"], 95)), "lo": float(np.nanpercentile(T[ref]["t"], 5))}
    return {"lines": q, "false_hi": {f: float(np.nanmean(v["t"] > q["hi"])) for f, v in T.items() if f != ref},
            "false_lo": {f: float(np.nanmean(v["t"] < q["lo"])) for f, v in T.items() if f != ref}}


def nulls() -> dict:
    T, F = trades(), C.load_npz("features.npz")
    out, store, wsave = {"MEC": {}, "DIR": {}}, {"MEC": {}, "DIR": {}}, {"MEC": {}, "DIR": {}}
    for kk, c in enumerate(C.CELLS):
        rng = np.random.default_rng(C.SEED + 10 * kk)
        dz = _design(T, F, c)
        y = F["hR"][dz["ix"]]
        # ---------------- MEC (shorts - longs hR)
        W = side_worlds(dz, y, F["m_all"], rng)
        thr = C.lines({f: W[f]["t"] for f in C.SIDE_LINE_FAMS})
        pw = {}
        for e in C.SIDE_EFFECTS:
            pw[str(e)] = {f: float(np.mean(C.power_lo(v["D"], v["se"], thr["lo"], e))) for f, v in W.items()}
            pw[str(e)]["min"] = min(pw[str(e)][f] for f in C.SIDE_LINE_FAMS)
            pw[str(e)]["blockboot_pm"] = 0.5 * (pw[str(e)]["blockboot+"] + pw[str(e)]["blockboot-"])
        out["MEC"][c] = {"n": int(len(y)), "n_short": int((dz["side"] == -1).sum()), "n_long": int((dz["side"] == 1).sum()), "G": int(len(np.unique(dz["blk"]))),
                         "lines": thr, "size": _size(W, thr), "blockboot_alone": _single(W, "blockboot+"), "placebo_alone": _single(W, "placebo"), "power": pw}
        store["MEC"][c] = {f: W[f]["t"] for f in C.SIDE_LINE_FAMS}
        store["MEC_placebo_diag"] = store.get("MEC_placebo_diag", {})
        store["MEC_placebo_diag"][c] = W["placebo"]["t"]
        wsave["MEC"][c] = {f: {"D": v["D"], "se": v["se"]} for f, v in W.items() if f in ("blockboot+", "blockboot-")}
        # ---------------- DIR (mean hR)
        W2 = resid_worlds(dz, y, F["m_all"], rng)
        thr2 = C.lines({f: W2[f]["t"] for f in C.RESID_LINE_FAMS})
        pw2 = {}
        for e in C.RESID_EFFECTS:
            pw2[str(e)] = {f: float(np.mean(C.power_hi(v["D"], v["se"], thr2["hi"], e))) for f, v in W2.items()}
            pw2[str(e)]["min"] = min(pw2[str(e)][f] for f in C.RESID_LINE_FAMS)
        out["DIR"][c] = {"n": int(len(y)), "G": int(len(np.unique(dz["blk"]))), "lines": thr2, "size": _size(W2, thr2),
                         "blockboot_alone": _single(W2, "blockboot+"), "power": pw2}
        store["DIR"][c] = {f: W2[f]["t"] for f in C.RESID_LINE_FAMS}
        store["DIR_placebo_diag"] = store.get("DIR_placebo_diag", {})
        store["DIR_placebo_diag"][c] = W2["placebo"]["t"]
        wsave["DIR"][c] = {f: {"D": v["D"], "se": v["se"]} for f, v in W2.items() if f in ("blockboot+", "blockboot-")}
        C.log(f"[nulls] {c}: MEC n {len(y)} lines {thr} power {pw}; DIR lines {thr2} power {pw2}")
    # joint power with the era clause and DCHK22's haircut (MEC: pooled pass x every era not above hi, from independent block worlds)
    joint = {}
    for e in C.SIDE_EFFECTS:
        p_pool = out["MEC"]["IS"]["power"][str(e)]
        era = 1.0
        for sg in C.IS_ERAS:
            w = wsave["MEC"][sg]["blockboot+"]
            ok = np.isfinite(w["D"]) & (w["se"] > 0)
            era *= float(np.mean(((w["D"][ok] + e) / w["se"][ok]) <= out["MEC"][sg]["lines"]["hi"]))
        joint[str(e)] = {"pooled_min": p_pool["min"], "pooled_blockboot_pm": p_pool["blockboot_pm"], "era_clause": era,
                         "joint_min": p_pool["min"] * era, "joint_min_haircut": C.HAIRCUT * p_pool["min"] * era,
                         "joint_block_haircut": C.HAIRCUT * p_pool["blockboot_pm"] * era,
                         "HO_min": out["MEC"]["HO"]["power"][str(e)]["min"], "HO_blockboot_pm": out["MEC"]["HO"]["power"][str(e)]["blockboot_pm"]}
    jdir = {}
    for e in C.RESID_EFFECTS:
        era = 1.0
        for sg in C.IS_ERAS:
            w = wsave["DIR"][sg]["blockboot+"]
            ok = np.isfinite(w["D"]) & (w["se"] > 0)
            era *= float(np.mean(((w["D"][ok] + e) / w["se"][ok]) >= out["DIR"][sg]["lines"]["lo"]))
        p = out["DIR"]["IS"]["power"][str(e)]["min"]
        jdir[str(e)] = {"pooled_min": p, "era_clause": era, "joint_min": p * era, "joint_min_haircut": C.HAIRCUT * p * era, "HO_min": out["DIR"]["HO"]["power"][str(e)]["min"]}
    out["joint_power"] = {"MEC": joint, "DIR": jdir}
    C.save("premise_nulls.json", out)
    C.save("premise_nulls_t.json", store)
    C.log("[nulls] joint", out["joint_power"])
    return out


# ============================================================================ book (OVL)
def book_setup() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.redata import sect as RS

    T = trades()
    syms = [str(s) for s in C.load_npz("returns.npz")["syms"]]
    allt = [{"symbol": str(T["symbol"][i]), "side": int(T["side"][i]), "entry_ms": int(T["entry_ms"][i]),
             "exit_ms": None if T["exit_ms"][i] >= C.INF else int(T["exit_ms"][i]), "net_r": None if not np.isfinite(T["net_r"][i]) else float(T["net_r"][i])}
            for i in range(len(T["entry_ms"]))]
    K = EB.Classes(syms, RS.effective_labels())
    cd = EB.candidates([t for t in allt if t["exit_ms"] is not None], [t for t in allt if t["exit_ms"] is None], list(TS.UNIVERSE_L))
    cd["side"] = np.asarray([t["side"] for t in cd["trades"]], np.int64)
    oidx = K.origin_index(cd["entry_ms"])
    return {"cd": cd, "oidx": oidx, "table": K.table("sector"), "K": K}


def sub_book(bs: dict, keep: np.ndarray, slots: int = C.SLOTS) -> np.ndarray:
    """Admitted mask (full candidate index) of the 3-slot first-come book run on the kept candidates only."""
    from ai_trader.research.edge20 import book as EB

    cd = bs["cd"]
    ix = np.flatnonzero(keep)
    sc = {"sym": [cd["sym"][i] for i in ix], "entry_ms": cd["entry_ms"][ix], "exit_ms": cd["exit_ms"][ix], "R": cd["R"][ix]}
    a = EB.run_book(sc, bs["oidx"][ix], bs["table"], slots=slots)["admitted"]
    out = np.zeros(len(cd["sym"]), bool)
    out[ix[a]] = True
    return out


def book_vec(bs: dict, adm0: np.ndarray, adm1: np.ndarray, cell: str) -> dict:
    """Block vectors (every 30-day block of the era(s), empty ones included; w = calendar days): d = (arm 1 - arm 0) net R sums of
    admitted CLOSED trades by entry (edge20.book.era_block_vec); the IS cell concatenates E1, E2 and E3."""
    from ai_trader.research.edge20 import book as EB

    eras = C.IS_ERAS if cell == "IS" else (cell,)
    d, w, n1 = [], [], []
    for e in eras:
        v = EB.era_block_vec(bs["cd"], adm0, adm1, e)
        d.append(v["d_all"])
        w.append(v["w_all"])
        lo, hi = C.ERAS[e]
        m = EB.era_mask(bs["cd"], e) & np.isfinite(bs["cd"]["R"]) & adm1
        b = C.E20.block_ids(bs["cd"]["entry_ms"][m], lo)
        n1.append(np.bincount(b, minlength=len(v["d_all"]))[: len(v["d_all"])].astype(float))
    return {"d": np.concatenate(d), "w": np.concatenate(w), "n1": np.concatenate(n1)}


def book_t(v: dict) -> tuple[float, float, float]:
    D, t = C.E20.t_stat(v["d"], v["w"])
    D, t = float(D[0]), float(t[0])
    return D, t, abs(D / t) if (t and np.isfinite(t)) else float("nan")


def book_worlds(bs: dict, slots: int, fams, n_world: int, rng) -> dict:
    from ai_trader.research.specliq import common as SQ

    cd = bs["cd"]
    side = cd["side"]
    both = sub_book(bs, np.ones(len(side), bool), slots)
    blk = C.block_of(cd["entry_ms"])
    d_abs = cd["entry_ms"] // C.DAY
    day = d_abs - d_abs.min()
    nd = int(day.max() + 1)
    res = {f: {c: {"D": [], "se": [], "t": []} for c in C.CELLS} for f in fams}
    real_long = sub_book(bs, side == 1, slots)
    for f in fams:
        if f.startswith("blockboot"):
            sg = 1.0 if f.endswith("+") else -1.0
            for c in C.CELLS:
                v = book_vec(bs, both, real_long, c)                 # real difference, centred inside (never stored uncentred)
                D0 = v["d"].sum() / v["w"].sum()
                dc = sg * (v["d"] - D0 * v["w"])
                idx = rng.integers(0, len(dc), size=(n_world, len(dc)))
                Dw, tw = C.E20.t_stat(dc[idx], v["w"][idx])
                res[f][c] = {"D": Dw, "t": tw, "se": np.where(np.isfinite(tw) & (tw != 0), np.abs(Dw / tw), np.nan),
                             "d_c": dc, "w": v["w"], "n1": v["n1"]}
            continue
        for _ in range(n_world):
            if f == "perm30":
                L = SQ.perm_within(side, blk, rng)
            elif f == "dayshift":
                L = SQ.shift_labels(side, day, nd, int(rng.integers(C.SHIFT_MIN_D, nd - C.SHIFT_MIN_D)), rng)
            else:
                raise ValueError(f)
            a1 = sub_book(bs, L == 1, slots)
            for c in C.CELLS:
                D, t, se = book_t(book_vec(bs, both, a1, c))
                res[f][c]["D"].append(D)
                res[f][c]["t"].append(t)
                res[f][c]["se"].append(se)
        for c in C.CELLS:
            D = np.asarray(res[f][c]["D"], float)
            se = np.asarray(res[f][c]["se"], float)
            Dc = D - np.nanmean(D)                                   # centred: placebo long books' idle-slot drift removed (shape only)
            res[f][c] = {"D": Dc, "se": se, "t": Dc / se}
    return res


def book() -> dict:
    bs = book_setup()
    cd = bs["cd"]
    rng = np.random.default_rng(C.SEED + 500)
    res = book_worlds(bs, C.SLOTS, C.BOOK_FAMS, C.N_WORLD_BOOK, rng)
    both = sub_book(bs, np.ones(len(cd["sym"]), bool))
    lng = sub_book(bs, cd["side"] == 1)
    out, store = {"slots": C.SLOTS, "counts": {}}, {}
    for c in C.CELLS:
        tn = {f: res[f][c]["t"] for f in C.BOOK_FAMS}
        thr = C.lines(tn)
        size = {f: {"false_hi": float(np.nanmean(res[f][c]["t"] > thr["hi"])), "false_lo": float(np.nanmean(res[f][c]["t"] < thr["lo"])),
                    "bare_t_false_hi": float(np.nanmean(res[f][c]["t"] > 1.645)), "bare_t_false_lo": float(np.nanmean(res[f][c]["t"] < -1.645)),
                    "t_q05": float(np.nanpercentile(res[f][c]["t"], 5)), "t_q95": float(np.nanpercentile(res[f][c]["t"], 95))} for f in C.BOOK_FAMS}
        bb = res["blockboot+"][c]
        pw = {}
        for e in C.BOOK_EFFECTS:
            idx = rng.integers(0, len(bb["d_c"]), size=(C.N_WORLD_BOOK, len(bb["d_c"])))
            _, tp = C.E20.t_stat(bb["d_c"][idx] + e * bb["n1"][idx], bb["w"][idx])
            pw[str(e)] = {"blockboot+": float(np.mean(tp > thr["hi"]))}
            pw[str(e)]["haircut"] = C.HAIRCUT * pw[str(e)]["blockboot+"]
        m = C.cell_mask(cd["entry_ms"], c)
        out["counts"][c] = {"candidates": int(m.sum()), "long_candidates": int((m & (cd["side"] == 1)).sum()),
                            "both_admitted": int((m & both).sum()), "long_admitted": int((m & lng).sum()),
                            "both_admitted_long": int((m & both & (cd["side"] == 1)).sum()), "long_book_only": int((m & lng & ~both).sum()),
                            "blocks": int(len(bb["w"]))}
        out[c] = {"lines": thr, "size": size, "single_blockboot": _single({f: res[f][c] for f in C.BOOK_FAMS}, "blockboot+"), "power": pw}
        store[c] = tn
        C.log(f"[book] {c}: counts {out['counts'][c]} lines {thr} power {pw}")
    arms = {}
    for k in C.SLOT_ARMS:
        r2 = book_worlds(bs, k, ("blockboot+", "blockboot-", "perm30"), 200, rng)
        arms[str(k)] = {"lines": {c: C.lines({f: r2[f][c]["t"] for f in ("blockboot+", "blockboot-", "perm30")}) for c in C.CELLS}}
        C.log(f"[book] arm {k} slots: {arms[str(k)]}")
    out["arms"] = arms
    C.save("premise_book.json", out)
    C.save("premise_book_t.json", store)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    wk, ft, rb, nl, bk = C.load("premise_walk.json"), C.load("features.json"), C.load("premise_rb1.json"), C.load("premise_nulls.json"), C.load("premise_book.json")
    e20 = wk["rb1_edge20"]

    def cal(sz):
        return max(max(v["false_hi"], v["false_lo"]) for v in sz.values())

    checks = {
        "stream_20": len(wk["symbols"]) == 20,
        "rb1_edge20_closed_counts": all(e20[e]["closed"] == e20[e]["closed_ref"] for e in C.SEGS),
        "rb1_edge20_mean_R_3dp": all(abs(e20[e]["mean_R"] - e20[e]["mean_R_ref"]) < 0.0005 for e in C.SEGS),
        "rb1_pilot_side_counts": all(e20[e]["long_short"] == e20[e]["long_short_pilot"] and e20[e]["long_short_nonbtc"] == e20[e]["long_short_nonbtc_pilot"] for e in C.SEGS),
        "rb1_specliq_side_printed": rb["printed_ok"],
        "rb1_specliq_side_stored_exact": rb["stored_exact"],
        "every_closed_nonbtc_trade_hedged": all(ft["census"][c]["hR_finite_nonbtc"] == ft["census"][c]["nonbtc_closed"] for c in C.CELLS),
        "basket_ge_5_constituents_IS": ft["census"]["IS"]["constituents_q"][0] >= 5,
        "side_groups_ge_100_each_era": all(min(ft["census"][e]["short_long_nonbtc"]) >= 100 for e in C.IS_ERAS),
        # widest lines: each family at <= 5 % by construction; Monte Carlo slack 0.5 pp
        "mec_lines_calibrated": all(cal(nl["MEC"][c]["size"]) <= 0.055 for c in C.CELLS),
        "dir_lines_calibrated": all(cal(nl["DIR"][c]["size"]) <= 0.055 for c in C.CELLS),
        "book_lines_calibrated": all(cal(bk[c]["size"]) <= 0.055 for c in C.CELLS),
        "long_book_admits_ge_100_IS": bk["counts"]["IS"]["long_admitted"] >= 100,
    }
    rel = ["data/research/sideh/trades.npz", "data/research/sideh/returns.npz", "data/research/sideh/features.npz",
           "data/research/specliq/features.npz", "data/research/bystream/stream.parquet", "data/research/clusx/clusters_bn1h.json", "config/sectors.yaml"]
    out = {"id": "D-SIDEH-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"mec_lines": {c: nl["MEC"][c]["lines"] for c in C.CELLS}, "dir_lines": {c: nl["DIR"][c]["lines"] for c in C.CELLS},
                          "book_lines": {c: bk[c]["lines"] for c in C.CELLS}, "side_fams": C.SIDE_FAMS, "resid_fams": C.RESID_FAMS, "book_fams": C.BOOK_FAMS,
                          "block_d": C.BLOCK_D, "slots": C.SLOTS, "min_basket": C.MIN_BASKET, "elig_d": C.ELIG_D, "beta_h": C.BETA_H},
           "power": {"MEC": {c: nl["MEC"][c]["power"] for c in C.CELLS}, "DIR": {c: nl["DIR"][c]["power"] for c in C.CELLS},
                     "BOOK": {c: bk[c]["power"] for c in C.CELLS}, "joint": nl["joint_power"]},
           "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"MEC-SPECA-SIDEH-BN-L": nl["MEC"]["HO"]["power"]["-0.37"]["min"] < 0.5, "DIR-SPECA-RESID-BN-L": nl["DIR"]["HO"]["power"]["0.2"]["min"] < 0.5,
                  "OVL-SPECA-LONGONLY-BN-L": bk["HO"]["power"]["0.4"]["blockboot+"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["walk", "features", "rb1", "nulls", "book", "assemble"]:
        {"walk": walk, "features": features, "rb1": rb1, "nulls": nulls, "book": book, "assemble": assemble}[part]()
