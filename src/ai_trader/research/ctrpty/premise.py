"""D-ACTORS-P (CTRPTY premise; descriptive): RB-1 reproductions, the ls z and OI quadrant builds, counts, PS-1(d) real-design null
families, lines, false rates and IP-1 power for MEC-LSR-SPECA-SIDE and MEC-OIQUAD-CORE, and the 2027 producer check for
PH-VRP-TREND-F and the later reads; committed alone before registration and before any CTRPTY statistic.

    CTRPTY_SCRATCH=<scratch> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ctrpty.premise all

rb1      EDGE20's stream re-walked (edge20.book.stream / walk, frozen) equals SIDEH's trades.npz exactly; closed counts per era
         560 / 469 / 790 / 131; SIDEH's hR recomputed with the frozen sideh.premise.hedge_moves equals features.npz; VRPTR's DVOL view
         (dvol, rv30, vrp of states.parquet) rebuilt with the frozen vrptr.common.read_alt_w / build_states.
build    the ls z at every closed trade's entry (counts by era x side x group; coverage), the funding z arm (counts), the market OI
         quadrant series (coverage, quadrant frequencies, the notional-vs-constant-price check), the core open-state panel (states by
         era x side x group; R72 stored, never summarised by group).
nulls    t* per family and cell for both ids; lines; each family's and the naive rules' false rates; fresh out-of-design worlds; power.
feed     the lake's Bybit 1h bars per universe-L coin, the DVOL rows and the ls / OI rows after 2026-12-28 (counts and spans only).
assemble checks, registered choices, sha256 of the inputs -> premise.json.
No real statistic of either id (no group mean, D or t on the real labels) is computed or printed here.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C

INPUTS = ["data/research/sideh/trades.npz", "data/research/sideh/returns.npz", "data/research/sideh/features.npz",
          "data/research/betatr/core_basket.npz", "data/research/betatr/basket.npz", "data/research/betatr/closes.npz",
          "data/research/vrptr/states.parquet"]


# ============================================================================ rb1
def rb1(st: dict) -> dict:
    import polars as pl

    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.sideh import common as SH
    from ai_trader.research.sideh import premise as SP
    from ai_trader.research.vrptr import common as VC

    closed, opened = EB.walk(st)
    allt = closed + opened
    T = dict(np.load(C.ROOT / "data/research/sideh/trades.npz", allow_pickle=False))
    arr = {"symbol": np.asarray([t["symbol"] for t in allt]), "side": np.asarray([int(t["side"]) for t in allt], np.int64),
           "entry": np.asarray([float(t["entry"]) for t in allt]), "stop": np.asarray([float(t["stop"]) for t in allt]),
           "entry_ms": np.asarray([int(t["entry_ms"]) for t in allt], np.int64),
           "exit_ms": np.asarray([C.INF if t.get("exit_ms") is None else int(t["exit_ms"]) for t in allt], np.int64),
           "net_r": np.asarray([np.nan if t.get("net_r") is None else float(t["net_r"]) for t in allt])}
    same = all(np.array_equal(arr[k], T[k], equal_nan=(k == "net_r")) for k in T)
    closed_m = T["exit_ms"] < C.INF
    counts = {e: int((C.cell_mask(T["entry_ms"], e) & closed_m).sum()) for e in C.SEGS}
    # SIDEH's hedge recomputed
    RR = SP.returns()
    H = SP.hedge_moves(T, RR)
    hR = SH.hedged_r(T["net_r"], T["side"].astype(float), T["entry"], T["stop"], H["move"])
    F = dict(np.load(C.ROOT / "data/research/sideh/features.npz", allow_pickle=False))
    hr_same = bool(np.array_equal(hR, F["hR"], equal_nan=True))
    hr_maxdiff = float(np.nanmax(np.abs(hR - F["hR"])))
    # VRPTR's DVOL view
    dvol, dinfo = VC.read_alt_w("deribit", "dvol_close")
    S = VC.build_states(st, dvol=dvol, rr=None)
    sd = pl.read_parquet(C.ROOT / "data/research/vrptr/states.parquet")
    vr = {}
    for k in ("dvol", "rv30", "vrp"):
        a, b = np.asarray(S[k], float), sd[k].to_numpy().astype(float)
        n = min(len(a), len(b))
        # the stored table was built at VRPTR's run; rows after its last DVOL print are the only permitted difference
        m = np.isfinite(b[:n])
        vr[k] = {"n_stored_finite": int(m.sum()), "n_equal": int(np.sum(np.isclose(a[:n][m], b[:n][m], rtol=0, atol=1e-9))),
                 "max_abs_diff": float(np.nanmax(np.abs(a[:n][m] - b[:n][m]))) if m.any() else None, "len_new": len(a), "len_stored": len(b)}
    out = {"walk_equals_cache": bool(same), "closed": counts, "closed_ref": C.RB1_EDGE20, "n_closed": len(closed), "n_open": len(opened),
           "sideh_trades_sha16": C.sha_file(C.ROOT / "data/research/sideh/trades.npz")[:16], "sideh_trades_sha16_ref": C.SIDEH_TRADES_SHA,
           "hR_equal": hr_same, "hR_max_abs_diff": hr_maxdiff, "vrptr_view": vr, "dvol_info": dinfo}
    C.log("[rb1]", {k: out[k] for k in ("walk_equals_cache", "closed", "hR_equal", "sideh_trades_sha16")}, {k: (v["n_stored_finite"], v["n_equal"]) for k, v in vr.items()})
    return out


# ============================================================================ build: ls z
def ls_build(T: dict) -> dict:
    syms = sorted(set(T["symbol"].astype(str)))
    L = C.read_lake("ls_ratio", "venue=bybit/period=4h", "buy_ratio", syms)
    FU = C.read_lake("funding", "venue=bybit", "rate", syms)
    n = len(T["entry_ms"])
    z, zrow_ix, zf = np.full(n, np.nan), np.full(n, -1, np.int64), np.full(n, np.nan)
    series = {}
    for s in syms:
        m = np.flatnonzero(T["symbol"] == s)
        if s in L:
            d = L[s]
            kn = np.maximum(d["kn"], d["ev"] + C.H4)
            zr = C.zrows(d["ev"], d["buy_ratio"].astype(float))
            j = C.asof_rows(kn, d["ev"], T["entry_ms"][m])
            z[m] = np.where(j >= 0, zr[np.maximum(j, 0)], np.nan)
            zrow_ix[m] = j
            series[s] = {"zr": zr, "first": C.iso(int(d["ev"][0])), "last": C.iso(int(d["ev"][-1])), "rows": len(zr)}
        if s in FU:
            d = FU[s]
            kn = np.maximum(d["kn"], d["ev"])
            # funding settles every 8 h: the 90-day window holds 270 prints; >= 216 required; stale after 24 h
            zr = C.zrows(d["ev"], d["rate"].astype(float), win_rows=270, nmin=216)
            j = C.asof_rows(kn, d["ev"], T["entry_ms"][m], stale_ms=24 * C.H1)
            zf[m] = np.where(j >= 0, zr[np.maximum(j, 0)], np.nan)
    return {"z": z, "zrow_ix": zrow_ix, "zf": zf, "series": series}


# ============================================================================ build: OI quadrants and the core panel
def oi_build(st: dict) -> dict:
    Z = np.load(C.ROOT / "data/research/betatr/closes.npz", allow_pickle=False)
    CL, csyms, = Z["CL"], [str(s) for s in Z["syms"]]
    Bk = np.load(C.ROOT / "data/research/betatr/basket.npz", allow_pickle=False)
    lc = Bk["lc"]
    coins = [s for s in C.LS_MAJORS if s in csyms]
    O = C.read_lake("open_interest", "venue=bybit/interval=4h", "open_interest", coins)
    g = np.arange(C.BOOK_START, C.BN_END + C.H4, C.H4, dtype=np.int64)        # 4h closes
    ng = len(g)
    oi0, oi1, p0, p1 = (np.full((ng, len(coins)), np.nan) for _ in range(4))
    e1 = np.full(ng, -1, np.int64)
    for j, s in enumerate(coins):
        if s not in O:
            continue
        d = O[s]
        ev, kn, v = d["ev"], d["kn"], d["open_interest"].astype(float)
        start = ev[0] if ev[0] < C.OI_EARLY else ev[0] + C.OI_LATE_D * C.DAY
        jj = C.asof_rows(kn, ev, g, stale_ms=12 * C.H1)
        ok = jj >= 0
        e1j = np.where(ok, ev[np.maximum(jj, 0)], -1)
        pos = {int(x): i for i, x in enumerate(ev)}
        i0 = np.asarray([pos.get(int(x) - C.DAY, -1) if x > 0 else -1 for x in e1j])
        good = ok & (i0 >= 0) & (e1j >= start)
        oi1[good, j] = v[jj[good]]
        oi0[good, j] = v[i0[good]]
        e1 = np.where(good & (e1 < 0), e1j, e1)
        ci = csyms.index(s)
        h0 = (e1j - 86_400_000 - C.GRID_START) // C.H1 - 1
        h1 = (e1j - C.GRID_START) // C.H1 - 1
        okp = good & (h0 >= 0) & (h1 < CL.shape[1])
        p0[okp, j] = CL[ci, h0[okp]]
        p1[okp, j] = CL[ci, h1[okp]]
    # the common window: the modal e1 per close (coins whose e1 differs were already matched to their own e1; the basket uses e1)
    doi, ncoin = C.doi_const(oi0, oi1, p0)
    doi_n = C.doi_notional(oi0, oi1, p0, p1)
    he1 = (e1 - C.GRID_START) // C.H1 - 1
    he0 = (e1 - C.DAY - C.GRID_START) // C.H1 - 1
    okb = (e1 > 0) & (he0 >= 0) & (he1 < len(lc))
    ret = np.where(okb, lc[np.clip(he1, 0, len(lc) - 1)] - lc[np.clip(he0, 0, len(lc) - 1)], np.nan)
    q = C.quadrant(doi, ret)
    qn = C.quadrant(doi_n, ret)
    return {"g": g, "q": q, "qn": qn, "doi": doi, "doi_n": doi_n, "ret": ret, "ncoin": ncoin, "coins": coins, "e1": e1,
            "oi_first": {s: C.iso(int(O[s]["ev"][0])) for s in coins if s in O}}


def core_panel(st: dict, T: dict, Q: dict) -> dict:
    from ai_trader.research.betatr import common as BC

    Bk = np.load(C.ROOT / "data/research/betatr/basket.npz", allow_pickle=False)
    start_h = int(Bk["start_h"])
    bars = BC.index_bars(Bk["lc"], C.GRID_START, start_h=start_h)
    CB = np.load(C.ROOT / "data/research/betatr/core_basket.npz", allow_pickle=False)
    pos = []
    for i in range(len(T["entry_ms"])):
        s = str(T["symbol"][i])
        if s in (C.BTC, C.ETH) and T["entry_ms"][i] >= C.BOOK_START:
            pos.append((s, int(T["side"][i]), float(T["entry"][i]), float(T["stop"][i]), int(T["entry_ms"][i]), int(T["exit_ms"][i])))
    for i in range(len(CB["primary_entry_ms"])):
        if CB["primary_entry_ms"][i] >= C.BOOK_START:
            pos.append((C.BASKET, int(CB["primary_side"][i]), float(CB["primary_entry"][i]), float(CB["primary_stop"][i]),
                        int(CB["primary_entry_ms"][i]), int(CB["primary_exit_ms"][i])))
    paths = {C.BTC: st["data"][C.BTC]["path"], C.ETH: st["data"][C.ETH]["path"], C.BASKET: bars}
    cols = {k: [] for k in ("inst", "pos", "t", "side", "R72", "dist", "den", "gi")}
    g = Q["g"]
    for k, (s, side, e, sp, t0, t1) in enumerate(pos):
        own = min(t1, C.BN_END) if t1 < C.INF else C.BN_END
        a = ((t0 + C.MIN_AGE_H * C.H1 + C.H4 - 1) // C.H4) * C.H4
        t = np.arange(a, own, C.H4, dtype=np.int64)
        t = t[t < own]
        if len(t) == 0:
            continue
        p = paths[s]
        ts = np.asarray(p["ts"], np.int64)
        ib = np.searchsorted(ts + C.H1, t, side="left")
        okb = (ib < len(ts)) & (ts[np.minimum(ib, len(ts) - 1)] + C.H1 == t)
        px = np.where(okb, np.asarray(p["c"], float)[np.minimum(ib, len(ts) - 1)], np.nan)
        R = C.r72_path(side, e, sp, p, t, px)
        cols["inst"].append(np.full(len(t), [C.BTC, C.ETH, C.BASKET].index(s)))
        cols["pos"].append(np.full(len(t), k))
        cols["t"].append(t)
        cols["side"].append(np.full(len(t), side))
        cols["R72"].append(R)
        cols["dist"].append(side * (np.log(px) - np.log(sp)))
        cols["den"].append(np.full(len(t), abs(np.log(sp / e))))
        cols["gi"].append(((t - g[0]) // C.H4).astype(np.int64))
    P = {k: np.concatenate(v) for k, v in cols.items()}
    for k in ("inst", "pos", "t", "side", "gi"):
        P[k] = P[k].astype(np.int64)
    ok = np.isfinite(P["R72"]) & (P["gi"] >= 0) & (P["gi"] < len(g))
    P = {k: v[ok] for k, v in P.items()}
    P["q"] = Q["q"][P["gi"]]
    P["grp"] = C.oiq_group(P["q"], P["side"])
    P["n_pos"] = len(pos)
    P["paths"] = paths
    return P


def rw_prep_core(P: dict) -> dict:
    out = {}
    for k, s in enumerate((C.BTC, C.ETH, C.BASKET)):
        m = np.flatnonzero(P["inst"] == k)
        p = P["paths"][s]
        ts = np.asarray(p["ts"], np.int64)
        lo_, lh, ll, lcl = (np.log(np.asarray(p[x], float)) for x in ("o", "h", "l", "c"))
        prev = np.r_[lcl[0], lcl[:-1]]
        it = np.searchsorted(ts + C.H1, P["t"][m], side="left")
        good = (it < len(ts)) & (ts[np.minimum(it, len(ts) - 1)] + C.H1 == P["t"][m]) & (it + C.H_R72 < len(ts))
        out[s] = {"m": m[good], "it": it[good], "ro": lo_ - prev, "rh": lh - prev, "rl": ll - prev, "rc": lcl - prev, "day": ts // C.DAY,
                  "side": P["side"][m[good]].astype(float), "dist": P["dist"][m[good]], "den": P["den"][m[good]]}
    return out


def rw_core_worlds(prep: dict, n: int, rng, k: int) -> np.ndarray:
    d0 = min(int(q["day"].min()) for q in prep.values())
    d1 = max(int(q["day"].max()) for q in prep.values())
    SG = C.day_signs(d1 - d0 + 1, rng, k)
    W = np.full((k, n), np.nan, np.float32)
    for w in range(k):
        r = C.rw_r72_world(prep, lambda dd, w=w: SG[w][dd - d0])
        for s, q in prep.items():
            W[w, q["m"]] = r[s]
    return W


# ============================================================================ LSR random-walk residuals
def lsr_resid(T: dict, idx: np.ndarray) -> tuple[list, list, np.ndarray, int]:
    from ai_trader.research.sideh import common as SH
    from ai_trader.research.sideh import premise as SP

    RR = SP.returns()
    R, syms, first = RR["R"], RR["syms"], RR["first_ms"]
    col = {s: j for j, s in enumerate(syms)}
    d0 = C.GRID_START // C.DAY
    res_l, day_l, scale = [], [], np.zeros(len(idx))
    for k, i in enumerate(idx):
        s = str(T["symbol"][i])
        cols = SH.constituents(syms, first, s, int(T["entry_ms"][i]))
        h0, h1 = SH.window(int(T["entry_ms"][i]), int(T["exit_ms"][i]))
        h0, h1 = max(h0, 0), min(max(h1, h0), R.shape[0])
        bm = SH.basket_mean(R[h0:h1][:, cols]) if cols else np.zeros(h1 - h0)
        rc = np.nan_to_num(R[h0:h1, col[s]])
        res_l.append(rc - bm)
        day_l.append(((C.GRID_START + np.arange(h0, h1, dtype=np.int64) * C.H1) // C.DAY - d0).astype(np.int64))
        scale[k] = int(T["side"][i]) / (abs(T["entry"][i] - T["stop"][i]) / T["entry"][i])
    nd = int((C.BN_END + 20 * C.DAY - C.GRID_START) // C.DAY) + 1
    return res_l, day_l, scale, nd


# ============================================================================ null families
def shift_lsr(zr_by: dict, sym: np.ndarray, j: np.ndarray, side: np.ndarray, rng, k: int, thr: float = C.Z_THR) -> np.ndarray:
    """(k, n) group worlds: each coin's z rows rolled circularly (over the coin's finite-z span) by its own random offset of
    >= 90 days (540 rows) both ways; the entries' row indices kept."""
    n = len(sym)
    G = np.zeros((k, n), np.int64)
    for s in np.unique(sym):
        m = np.flatnonzero(sym == s)
        zr = zr_by.get(str(s))
        if zr is None:
            continue
        fin = np.flatnonzero(np.isfinite(zr))
        if len(fin) < 3 * C.Z_ROWS:
            continue
        a, L = fin[0], fin[-1] - fin[0] + 1
        off = rng.integers(C.Z_ROWS, L - C.Z_ROWS, size=k)
        jm = j[m]
        okj = jm >= a
        idx = a + ((jm[None, :] - a + off[:, None]) % L)
        zz = np.where(okj[None, :], zr[idx], np.nan)
        G[:, m] = C.lsr_group(zz.ravel(), np.tile(side[m], k), thr).reshape(k, len(m))
    return G


def shift_oiq(q: np.ndarray, gi: np.ndarray, side: np.ndarray, rng, k: int) -> np.ndarray:
    fin = np.flatnonzero(q > 0)
    a, L = fin[0], fin[-1] - fin[0] + 1
    off = rng.integers(C.SHIFT_MIN_D * 6, L - C.SHIFT_MIN_D * 6, size=k)
    out = np.zeros((k, len(gi)), np.int8)
    for c0 in range(0, k, 50):
        o = off[c0:c0 + 50]
        idx = a + ((gi[None, :] - a + o[:, None]) % L)
        out[c0:c0 + 50] = C.oiq_group(q[idx].ravel(), np.tile(side, len(o))).reshape(len(o), len(gi))
    return out


def sdiff_k(Y: np.ndarray, G: np.ndarray, side: np.ndarray, B: np.ndarray, chunk: int = 25, m: np.ndarray | None = None,
            gen=None, k: int | None = None) -> dict:
    """C.sdiff over worlds in chunks (memory). Y or G may be (n,) (broadcast); m selects columns of a (k, N) world array inside each
    chunk; gen(nw) returns an (nw, n) label world chunk (then G is ignored and k worlds are drawn)."""
    Y = np.atleast_2d(Y)
    G = np.atleast_2d(G) if G is not None else None
    if k is None:
        k = max(Y.shape[0], G.shape[0] if G is not None else 1)
    out = {"D": [], "se": [], "t": []}
    for a in range(0, k, chunk):
        nw = min(chunk, k - a)
        yy = Y[a:a + nw] if Y.shape[0] > 1 else Y
        if yy.shape[0] > 1 and m is not None and yy.shape[1] != len(side):
            yy = yy[:, m]
        if gen is not None:
            gg = gen(nw)
        else:
            gg = G[a:a + nw] if G.shape[0] > 1 else G
            if gg.shape[1] != len(side):
                gg = gg[:, m]
        r = C.sdiff(np.asarray(yy, float), np.asarray(gg, np.int64), side, B)
        for key in out:
            out[key].append(r[key])
    return {key: np.concatenate(v) for key, v in out.items()}


def family_t(y: np.ndarray, g: np.ndarray, side: np.ndarray, t: np.ndarray, era: np.ndarray, Gshift: np.ndarray, Yrw: np.ndarray,
             cells: tuple, rng, k: int, fresh: bool = False) -> dict:
    """t* per family and cell (and D*, se*)."""
    out = {}
    for c in cells:
        m = C.cell_mask(t, c) & np.isfinite(y)
        if m.sum() < 20:
            out[c] = None
            continue
        blk = C.block_of(t[m])
        B = C.onehot(blk)
        yy, gg, ss = y[m], g[m], side[m]
        r = {}
        sh = sdiff_k(yy, Gshift, ss, B, m=m)
        r["shift"] = sh
        r["shift_c"] = {"D": sh["D"], "se": sh["se"], "t": C.centred_t(sh["D"], sh["se"])}
        strata = side[m] * 10 + era[m]
        r["swap"] = sdiff_k(yy, None, ss, B, gen=lambda nw: C.swap_labels(gg.astype(np.int8), strata, rng, nw), k=k)
        r["rw"] = sdiff_k(Yrw, gg, ss, B, m=m)
        r["boot"] = C.boot_worlds(yy, gg, ss, blk, rng, k)
        out[c] = {f: {"D": np.asarray(v["D"]), "se": np.asarray(v["se"]), "t": np.asarray(v["t"])} for f, v in r.items()}
        out[c]["_n"] = {"rows": int(m.sum()), "blocks": int(B.shape[1]), "counts": C.sdiff(yy, gg, ss, B)["counts"]}
    return out


def line_families(n_blocks: int) -> tuple:
    """The families whose t* enter a cell's lines (premise fix 2: no block bootstrap below MIN_BLOCKS_BOOT blocks)."""
    return tuple(f for f in C.LSR_FAMS if not (f == "boot" and n_blocks < C.MIN_BLOCKS_BOOT))


def summarise(ft: dict, ft_fresh: dict, effects: tuple, effect: float, y: np.ndarray, g: np.ndarray, side: np.ndarray, t: np.ndarray,
              rng, cells: tuple) -> dict:
    res = {}
    for c in cells:
        F = ft.get(c)
        if F is None:
            res[c] = None
            continue
        line_fams = line_families(F["_n"]["blocks"])
        tn_all = {f: F[f]["t"] for f in C.LSR_FAMS}
        tn = {f: tn_all[f] for f in line_fams}
        L = C.lines(tn)
        rates = {f: {"in_lines": f in line_fams, "above_hi": float(np.nanmean(tn_all[f] > L["hi"])), "below_lo": float(np.nanmean(tn_all[f] < L["lo"])),
                     "naive_t1645": float(np.nanmean(tn_all[f] > 1.645)), "naive_D_pos": float(np.nanmean(F[f]["D"] > 0))} for f in tn_all}
        single = {}
        for f0 in tn:
            q95 = float(np.nanpercentile(tn[f0], 95))
            single[f0] = max(float(np.nanmean(tn[f] > q95)) for f in tn)
        Ff = ft_fresh.get(c) if ft_fresh else None
        fresh = {f: float(np.nanmean(Ff[f]["t"] > L["hi"])) for f in line_fams} if Ff else None
        fresh_lo = {f: float(np.nanmean(Ff[f]["t"] < L["lo"])) for f in line_fams} if Ff else None
        m = C.cell_mask(t, c) & np.isfinite(y)
        blk = C.block_of(t[m])
        pw = {}
        for dlt in effects:
            bw = C.boot_worlds(y[m], g[m], side[m], blk, rng, 300, delta=dlt)
            pw[str(dlt)] = float(np.mean((bw["t"] > L["hi"]) & (bw["D"] > 0)))
        res[c] = {"lines": L, "line_families": list(line_fams), "rates": rates, "single_family_max_false": single, "fresh_above_hi": fresh, "fresh_below_lo": fresh_lo,
                  "power_raw": pw, "power": {k: v * C.HAIRCUT for k, v in pw.items()}, "power_ref": pw[str(effect)] * C.HAIRCUT,
                  "n": F["_n"], "se_boot_median": float(np.nanmedian(F["boot"]["se"]))}
    return res


# ============================================================================ feed (2027 producer; counts only)
def feed() -> dict:
    import duckdb

    from ai_trader.agent import trend_sleeves as TS

    con = duckdb.connect()
    con.execute("SET threads = 1")
    con.execute("SET memory_limit = '300MB'")
    lake = (C.ROOT / "data" / "lake").as_posix()
    syms = ",".join(f"'{s}'" for s in TS.UNIVERSE_L)
    q = (f"select symbol, count(*) n, min(event_ts) a, max(event_ts) b from read_parquet('{lake}/bars/venue=bybit/price_type=last/freq=1h/*/*.parquet', "
         f"hive_partitioning=1, union_by_name=1) where symbol in ({syms}) group by symbol order by symbol")
    try:
        bars = {r[0]: {"n": int(r[1]), "first": str(r[2]), "last": str(r[3])} for r in con.execute(q).fetchall()}
    except Exception as e:  # noqa: BLE001
        bars = {"error": repr(e)[:300]}
    dv = con.execute(f"select count(*), min(event_ts), max(event_ts) from read_parquet('{lake}/alt_series/source=deribit/*/*.parquet', hive_partitioning=1, "
                     f"union_by_name=1) where source = 'deribit' and series_id = 'dvol_close' and entity = 'BTC'").fetchall()[0]
    ls = con.execute(f"select count(*), max(event_ts) from read_parquet('{lake}/ls_ratio/venue=bybit/period=4h/*/*.parquet', hive_partitioning=1, "
                     f"union_by_name=1) where event_ts >= '2026-12-28'").fetchall()[0]
    oi = con.execute(f"select count(*), max(event_ts) from read_parquet('{lake}/open_interest/venue=bybit/interval=4h/*/*.parquet', "
                     f"hive_partitioning=1, union_by_name=1) where event_ts >= '2026-12-28'").fetchall()[0]
    return {"bybit_1h_bars": bars, "dvol": {"rows": int(dv[0]), "first": str(dv[1]), "last": str(dv[2])},
            "ls_after_2026_12_28": {"rows": int(ls[0]), "last": str(ls[1])}, "oi_after_2026_12_28": {"rows": int(oi[0]), "last": str(oi[1])},
            "producers": {"stream": "edge19.later.bybit_stream (lake Bybit universe L, 1h paths from 2026-06-01) + tstop.core.walk_symbol k 4.0",
                          "dvol": "vrptr.common.read_alt_w('deribit', 'dvol_close') under DCHK19b's W view"}}


# ============================================================================ all
def run_all() -> dict:
    from ai_trader.research.edge20 import book as EB

    rng = np.random.default_rng(C.SEED)
    st = EB.stream()
    C.log(f"[stream] {len(st['symbols'])} symbols")
    R1 = rb1(st)
    C.save("premise_rb1.json", R1)
    T = dict(np.load(C.ROOT / "data/research/sideh/trades.npz", allow_pickle=False))
    F = dict(np.load(C.ROOT / "data/research/sideh/features.npz", allow_pickle=False))
    # ------------------------------------------------ LSR build
    LB = ls_build(T)
    closed = T["exit_ms"] < C.INF
    nb = T["symbol"] != C.BTC
    era = C.era_of(T["entry_ms"])
    grp = C.lsr_group(LB["z"], T["side"])
    cen = {}
    for c in C.CELLS:
        m = C.cell_mask(T["entry_ms"], c) & closed & nb
        zf = m & np.isfinite(LB["z"])
        cen[c] = {"nonbtc_closed": int(m.sum()), "with_z": int(zf.sum()), "hR_finite": int((zf & np.isfinite(F["hR"])).sum()),
                  "long_against_with": [int((zf & (T["side"] == 1) & (grp == 1)).sum()), int((zf & (T["side"] == 1) & (grp == -1)).sum())],
                  "short_against_with": [int((zf & (T["side"] == -1) & (grp == 1)).sum()), int((zf & (T["side"] == -1) & (grp == -1)).sum())],
                  "neither": int((zf & (grp == 0)).sum()),
                  "arm_z05": int((zf & (C.lsr_group(LB["z"], T["side"], 0.5) != 0)).sum()),
                  "arm_z15": int((zf & (C.lsr_group(LB["z"], T["side"], 1.5) != 0)).sum()),
                  "fund_z_finite": int((m & np.isfinite(LB["zf"])).sum()),
                  "btc_eth_with_z": int((C.cell_mask(T["entry_ms"], c) & closed & np.isin(T["symbol"], [C.BTC, C.ETH]) & np.isfinite(LB["z"])).sum()),
                  "z_q05_q50_q95": [float(np.nanpercentile(LB["z"][zf], q)) for q in (5, 50, 95)] if zf.any() else None}
    # z and side: the trend-correlation check (share of longs with z <= -1 vs shorts; counts only)
    first_z = C.iso(int(T["entry_ms"][closed & nb & np.isfinite(LB["z"])].min()))
    C.log("[ls]", {c: (cen[c]["with_z"], cen[c]["long_against_with"], cen[c]["short_against_with"]) for c in C.CELLS}, "first z", first_z)
    # ------------------------------------------------ OI build and core panel
    Q = oi_build(st)
    P = core_panel(st, T, Q)
    del st
    import gc
    gc.collect()
    qinfo = {}
    for c in C.SEGS:
        m = C.cell_mask(Q["g"], c)
        qq, qn = Q["q"][m], Q["qn"][m]
        qinfo[c] = {"closes": int(m.sum()), "with_state": int((qq > 0).sum()), "freq": {C.QLAB[k]: int((qq == k).sum()) for k in (1, 2, 3, 4)},
                    "freq_notional": {C.QLAB[k]: int((qn == k).sum()) for k in (1, 2, 3, 4)},
                    "share_quadrant_differs_notional": float(np.mean(qq[(qq > 0) & (qn > 0)] != qn[(qq > 0) & (qn > 0)])) if ((qq > 0) & (qn > 0)).any() else None,
                    "corr_doi_ret_const": float(np.corrcoef(Q["doi"][m][qq > 0], Q["ret"][m][qq > 0])[0, 1]) if (qq > 0).sum() > 10 else None,
                    "corr_doi_ret_notional": float(np.corrcoef(Q["doi_n"][m][qn > 0], Q["ret"][m][qn > 0])[0, 1]) if (qn > 0).sum() > 10 else None,
                    "coins_q05_q50": [float(np.percentile(Q["ncoin"][m], 5)), float(np.percentile(Q["ncoin"][m], 50))],
                    "e1_lag_h_modal": float(np.median((Q["g"][m] - Q["e1"][m])[Q["e1"][m] > 0]) / C.H1) if (Q["e1"][m] > 0).any() else None}
    pc = {}
    for c in C.CELLS:
        m = C.cell_mask(P["t"], c)
        pc[c] = {"states": int(m.sum()), "positions": int(len(np.unique(P["pos"][m]))),
                 "by_inst": {s: int((m & (P["inst"] == k)).sum()) for k, s in enumerate((C.BTC, C.ETH, C.BASKET))},
                 "long_new_unw": [int((m & (P["side"] == 1) & (P["grp"] == 1)).sum()), int((m & (P["side"] == 1) & (P["grp"] == -1)).sum())],
                 "short_new_unw": [int((m & (P["side"] == -1) & (P["grp"] == 1)).sum()), int((m & (P["side"] == -1) & (P["grp"] == -1)).sum())]}
    C.log("[oiq]", {c: (qinfo[c]["with_state"], qinfo[c]["corr_doi_ret_const"], qinfo[c]["corr_doi_ret_notional"]) for c in C.SEGS})
    C.log("[core]", {c: (pc[c]["states"], pc[c]["long_new_unw"], pc[c]["short_new_unw"]) for c in C.CELLS})
    C.save_npz("panel_core.npz", **{k: P[k] for k in ("inst", "pos", "t", "side", "R72", "dist", "den", "gi", "q", "grp")})
    C.save_npz("oi_state.npz", g=Q["g"], q=Q["q"], qn=Q["qn"], doi=Q["doi"], doi_n=Q["doi_n"], ret=Q["ret"], ncoin=Q["ncoin"], e1=Q["e1"])
    # ------------------------------------------------ LSR nulls
    use = np.flatnonzero(closed & nb & np.isfinite(LB["z"]) & np.isfinite(F["hR"]) & (era >= 0))
    y = F["hR"][use]
    side = T["side"][use]
    tt = T["entry_ms"][use]
    er = era[use]
    g_l = grp[use]
    zr_by = {s: v["zr"] for s, v in LB["series"].items()}
    k = C.N_WORLD
    Gs = shift_lsr(zr_by, T["symbol"][use].astype(str), LB["zrow_ix"][use], side, rng, k)
    res_l, day_l, scale, nd = lsr_resid(T, use)
    SG = C.day_signs(nd, rng, C.N_RW)
    Yrw = C.rw_resid_worlds(res_l, day_l, scale, SG)
    # rw has N_RW worlds: pad the other families to k; the rw family keeps its own count
    ft = family_t(y, g_l, side, tt, er, Gs, Yrw, C.CELLS, rng, k)
    Gs2 = shift_lsr(zr_by, T["symbol"][use].astype(str), LB["zrow_ix"][use], side, np.random.default_rng(C.SEED + 1), 300)
    Yrw2 = C.rw_resid_worlds(res_l, day_l, scale, C.day_signs(nd, np.random.default_rng(C.SEED + 2), 300))
    ft2 = family_t(y, g_l, side, tt, er, Gs2, Yrw2, C.CELLS, np.random.default_rng(C.SEED + 3), 300)
    lsr = summarise(ft, ft2, C.LSR_EFFECTS, C.LSR_EFFECT, y, g_l, side, tt, rng, C.CELLS)
    C.log("[lsr lines]", {c: (round(v["lines"]["lo"], 2), round(v["lines"]["hi"], 2), round(v["power_ref"], 2)) for c, v in lsr.items() if v})
    C.save_npz("panel_lsr.npz", use=use, z=LB["z"], zf=LB["zf"], zrow_ix=LB["zrow_ix"])
    lsr_null_t = {f"lsr_{c}_{f}": ft[c][f]["t"] for c in C.CELLS if ft.get(c) for f in C.LSR_FAMS}
    del Gs, Yrw, ft, Gs2, Yrw2, ft2
    gc.collect()
    # ------------------------------------------------ OIQUAD nulls
    yo = P["R72"]
    so = P["side"]
    to = P["t"]
    eo = C.era_of(to)
    Go = shift_oiq(Q["q"], P["gi"], so, rng, k)
    prep = rw_prep_core(P)
    Wrw = rw_core_worlds(prep, len(yo), rng, C.N_RW)
    fo = family_t(yo, P["grp"], so, to, eo, Go, Wrw, C.CELLS, rng, k)
    Go2 = shift_oiq(Q["q"], P["gi"], so, np.random.default_rng(C.SEED + 11), 300)
    Wrw2 = rw_core_worlds(prep, len(yo), np.random.default_rng(C.SEED + 12), 150)
    fo2 = family_t(yo, P["grp"], so, to, eo, Go2, Wrw2, C.CELLS, np.random.default_rng(C.SEED + 13), 300)
    oiq = summarise(fo, fo2, C.OIQ_EFFECTS, C.OIQ_EFFECT, yo, P["grp"], so, to, rng, C.CELLS)
    C.log("[oiq lines]", {c: (round(v["lines"]["lo"], 2), round(v["lines"]["hi"], 2), round(v["power_ref"], 2)) for c, v in oiq.items() if v})
    # null t* kept for the run (lines are recomputed there from these arrays; the boot family is re-drawn on the real y there as well)
    C.save_npz("premise_nulls.npz", **lsr_null_t,
               **{f"oiq_{c}_{f}": fo[c][f]["t"] for c in C.CELLS if fo.get(c) for f in C.OIQ_FAMS})
    # joint power for OIQUAD (E2 and E3 both)
    joint = {}
    for dlt in C.OIQ_EFFECTS:
        joint[str(dlt)] = (oiq["E2"]["power_raw"][str(dlt)] * oiq["E3"]["power_raw"][str(dlt)]) * C.HAIRCUT if oiq.get("E2") and oiq.get("E3") else None
    FD = feed()
    C.log("[feed]", {k: FD[k] for k in ("dvol", "ls_after_2026_12_28", "oi_after_2026_12_28")})
    out = {"rb1": R1, "lsr_census": cen, "first_z_entry": first_z, "ls_series": {s: {k: v for k, v in d.items() if k != "zr"} for s, d in LB["series"].items()},
           "oi": {"coins": Q["coins"], "oi_first": Q["oi_first"], "quadrants": qinfo}, "core_census": pc, "core_positions": int(P["n_pos"]),
           "lsr_nulls": lsr, "oiq_nulls": oiq, "oiq_joint_power": joint, "feed": FD}
    C.save("premise_a.json", out)
    return out


def assemble() -> dict:
    A = C.load("premise_a.json")
    R1 = A["rb1"]
    lsr, oiq = A["lsr_nulls"], A["oiq_nulls"]
    vr = R1["vrptr_view"]
    checks = {
        "rb1_walk_equals_sideh_cache": bool(R1["walk_equals_cache"]),
        "rb1_edge20_counts": R1["closed"] == R1["closed_ref"],
        "rb1_sideh_trades_sha": R1["sideh_trades_sha16"] == R1["sideh_trades_sha16_ref"],
        "rb1_hR_recomputed_equal": bool(R1["hR_equal"]),
        "rb1_vrptr_dvol_view": all(v["n_equal"] == v["n_stored_finite"] for v in vr.values()),
        "ls_all_universe_l_coins_in_majors": len(A["ls_series"]) == 20,
        "lsr_is_classified_ge_300": sum(A["lsr_census"]["IS"]["long_against_with"]) + sum(A["lsr_census"]["IS"]["short_against_with"]) >= 300,
        "lsr_registered_rule_false_support_le_10pct_fresh": all(max(v["fresh_above_hi"].values()) <= 0.10 for c, v in lsr.items() if v and c in ("IS", "HO")),
        "oiq_states_e2_e3": all(A["core_census"][e]["states"] >= 300 for e in ("E2", "E3")),
        "oiq_registered_rule_false_support_le_10pct_fresh": all(max(v["fresh_above_hi"].values()) <= 0.10 for c, v in oiq.items() if v and c in ("E2", "E3", "HO")),
        "feed_dvol_after_2026_12_28": A["feed"]["dvol"]["last"] >= "2026-12-28",
        "feed_bybit_bars_btc": isinstance(A["feed"]["bybit_1h_bars"], dict) and "BTCUSDT" in A["feed"]["bybit_1h_bars"],
    }
    sha = {rel: C.sha_file(C.ROOT / rel) for rel in INPUTS + ["data/research/ctrpty/panel_core.npz", "data/research/ctrpty/oi_state.npz",
                                                           "data/research/ctrpty/premise_nulls.npz", "data/research/ctrpty/panel_lsr.npz"]}
    out = {"checks": checks, "all_pass": all(checks.values()), "sha256": sha, "version": C.VERSION}
    C.save("premise.json", out)
    C.log("[assemble]", checks, "all_pass", out["all_pass"])
    return out


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step == "all":
        run_all()
        assemble()
    elif step == "assemble":
        assemble()
    elif step == "feed":
        C.log(feed())
    else:
        raise SystemExit(step)
