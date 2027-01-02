"""D-SPECQ-P (SPECQ premise; descriptive): RB-1 reproductions (EDGE20's stream, SIDEH's hedge and cells, H-RG1's VR definition),
VR coverage and group census at entries, the ratio walks (ln(alt / BTC) pairs; ln(alt / basket) signals), the exit overlay's
affected-trade counts, PS-1(d) real-design nulls and IP-1 power for MEC-SPECA-VR-BN, DIR-SPECA-RATIO-BN and OVL-SPECA-HEXIT-BN,
committed alone before registration and before any SPECQ statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.specq.premise build | nulls | pairnull | assemble

build     STOPBN's stream walked by edge20.book.walk (frozen, k 4.0) -> trades.npz; RB-1: EDGE20's closed counts per era, equality with
          SIDEH's cached trades.npz; SIDEH's hedge (sideh.premise.hedge_moves, frozen) -> hR, equal to SIDEH's features.npz and SIDEH's
          printed MEC / DIR cells; VR at each entry (H-RG1's estimator; 168 h, arm 720 h); H-RG1 code identity on synthetic series;
          the pair walks ('close' bars registered, 'extreme' arm) -> pairs.npz; the basket-ratio signals -> bsig.npz; overlay
          exits -> hexit.npz. Census: counts only (no group mean of R, hR or pair R, no overlay difference).
nulls     MEC (side-stratified VR gap) and OVL (paired overlay difference): null t* per family and cell, widest lines, sizes, the bare
          t and single-family lines read on the other families, power at planted effects, era clause, DCHK22 haircut.
pairnull  DIR: whole-block bootstrap of centred pair R (both skews) and no-relative-signal pair worlds (ratios built from BTC legs
          circularly shifted by >= 90 days, re-walked with the frozen signal and walk; centred and uncentred), lines, power.
assemble  checks, registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from . import common as C


# ============================================================================ build
def _trades_arrays(allt: list[dict]) -> dict:
    return {"symbol": np.asarray([t["symbol"] for t in allt]), "side": np.asarray([int(t["side"]) for t in allt], np.int64),
            "entry": np.asarray([float(t["entry"]) for t in allt]), "stop": np.asarray([float(t["stop"]) for t in allt]),
            "entry_ms": np.asarray([int(t["entry_ms"]) for t in allt], np.int64),
            "exit_ms": np.asarray([C.INF if t.get("exit_ms") is None else int(t["exit_ms"]) for t in allt], np.int64),
            "net_r": np.asarray([np.nan if t.get("net_r") is None else float(t["net_r"]) for t in allt])}


def pair_walk(st: dict, mode: str = "close", btc_path: dict | None = None) -> dict:
    """Spec A on ln(alt / BTC) for every non-BTC coin (module doc of common): closed pair trades with pair net R and the ratio's own
    single-instrument net R (arm)."""
    from ai_trader.agent.trend_sleeves import _costs
    from ai_trader.research.edge20 import common as E20

    costs = _costs()
    pb = btc_path if btc_path is not None else st["data"][C.BTC]["path"]
    rows = {k: [] for k in ("symbol", "side", "entry_ms", "exit_ms", "E", "S", "X", "b0", "b1", "R_ratio", "why")}
    n_open = 0
    for s in st["symbols"]:
        if s == C.BTC:
            continue
        rb = C.ratio_bars(st["data"][s]["path"], pb, mode)
        d = C.stream_entry(s, C.to_b1(rb))
        if d is None:
            continue
        tr, op = C.walk_entry(s, d, E20.BN_START, E20.BN_END + 10 * C.DAY)
        n_open += op is not None
        for t in tr:
            rows["symbol"].append(s)
            rows["side"].append(int(t["side"]))
            rows["entry_ms"].append(int(t["entry_ms"]))
            rows["exit_ms"].append(int(t["exit_ms"]))
            rows["E"].append(float(t["entry"]))
            rows["S"].append(float(t["stop"]))
            rows["X"].append(float(t["exit"]))
            rows["R_ratio"].append(float(t["net_r"]))
            rows["why"].append(str(t["why"]))
        if tr:
            e_ms = np.asarray([t["entry_ms"] for t in tr], np.int64)
            x_ms = np.asarray([t["exit_ms"] for t in tr], np.int64)
            rows["b0"] += list(C.close_at(pb["ts"], pb["c"], e_ms))
            rows["b1"] += list(C.close_at(pb["ts"], pb["c"], x_ms))
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["side"] = out["side"].astype(np.int64)
    out["entry_ms"] = out["entry_ms"].astype(np.int64)
    out["exit_ms"] = out["exit_ms"].astype(np.int64)
    out["R"] = C.pair_r(out["side"], out["E"], out["S"], out["X"], out["b0"], out["b1"], costs) if len(out["side"]) else np.zeros(0)
    out["n_open"] = np.asarray(n_open)
    return out


def basket_signals(st: dict, R: np.ndarray, syms: list[str], first: dict) -> dict:
    """Spec A's signal on ln(coin / LOO basket) at each of the coin's own 4h closes (NaN where the ratio has no close)."""
    out = {}
    for s in st["symbols"]:
        if s == C.BTC:
            continue
        B = C.basket_index(R, syms, first, s)
        rb = C.basket_ratio_bars(st["data"][s]["path"], B)
        d = C.stream_entry(s, C.to_b1(rb))
        cm = np.asarray(st["data"][s]["close_ms"], np.int64)
        sr = np.full(len(cm), np.nan)
        if d is not None:
            j = np.searchsorted(d["close_ms"], cm)
            j = np.clip(j, 0, len(d["close_ms"]) - 1)
            ok = d["close_ms"][j] == cm
            sr[ok] = d["s"][j[ok]]
        out[s] = sr
    return out


def overlay(st: dict, T: dict, sig: dict, state: bool = False, costs: dict | None = None) -> dict:
    """Per stream trade (closed non-BTC): the overlay's exit index (or -1) and net R (the signal exit's R when unaffected)."""
    from ai_trader.agent.trend_sleeves import _costs, net_r

    costs = costs or _costs()
    n = len(T["entry_ms"])
    R_ovl = np.full(n, np.nan)
    fired = np.zeros(n, bool)
    x_ms = np.full(n, -1, np.int64)
    for i in range(n):
        s = str(T["symbol"][i])
        if s == C.BTC or T["exit_ms"][i] >= C.INF:
            continue
        d = st["data"][s]
        cm = np.asarray(d["close_ms"], np.int64)
        j = C.first_turn(cm, sig[s], int(T["side"][i]), int(T["entry_ms"][i]), int(T["exit_ms"][i]), state=state)
        if j is None:
            R_ovl[i] = T["net_r"][i]
            continue
        fired[i] = True
        x_ms[i] = int(cm[j])
        R_ovl[i] = float(net_r(int(T["side"][i]), float(T["entry"][i]), float(T["stop"][i]), float(d["close"][j]), costs=costs))
    return {"R_ovl": R_ovl, "fired": fired, "x_ms": x_ms}


def build() -> dict:
    from ai_trader.research.edge20 import book as EB
    from ai_trader.research.sideh import common as SHC
    from ai_trader.research.sideh import premise as SHP

    t0 = time.time()
    st = EB.stream()
    closed, opened = EB.walk(st)
    syms = list(st["symbols"])
    T = _trades_arrays(closed + opened)
    C.savez("trades.npz", **T)
    C.log(f"[build] walk {len(closed)} closed / {len(opened)} open in {time.time() - t0:.0f}s")
    # ---- RB-1 EDGE20 and SIDEH's cached trades
    closed_m = T["exit_ms"] < C.INF
    rb_e20 = {e: {"closed": int((C.cell_mask(T["entry_ms"], e) & closed_m).sum()), "ref": C.RB1_EDGE20[e],
                  "long_short": [int((C.cell_mask(T["entry_ms"], e) & closed_m & (T["side"] == 1)).sum()), int((C.cell_mask(T["entry_ms"], e) & closed_m & (T["side"] == -1)).sum())]}
              for e in C.SEGS}
    sh_T = SHC.load_npz("trades.npz")
    same_trades = all(np.array_equal(np.asarray(sh_T[k]), np.asarray(T[k]), equal_nan=(k == "net_r")) for k in T)
    # ---- returns and SIDEH's hedge (frozen)
    nh = int((C.GRID_END - C.GRID_START) // C.H1)
    R = np.full((nh, len(syms)), np.nan)
    first = {}
    for j, s in enumerate(syms):
        p = st["data"][s]["path"]
        R[:, j] = SHC.coin_returns(p["ts"], p["c"], C.GRID_START, nh)
        first[s] = int(p["ts"][0]) if len(p["ts"]) else C.INF
    # SIDEH cached its returns as float32 (returns.npz) and hedged from that cache: the registered hR uses float32-rounded returns
    R = R.astype(np.float32).astype(np.float64)
    RR = {"R": R, "syms": syms, "first_ms": first}
    H = SHP.hedge_moves(T, RR)
    hR = SHC.hedged_r(T["net_r"], T["side"].astype(float), T["entry"], T["stop"], H["move"])
    shF = SHC.load_npz("features.npz")
    same_hR = bool(np.allclose(hR, shF["hR"], rtol=0, atol=1e-10, equal_nan=True))
    dz_is = SHP._design(T, {"hR": hR}, "IS")
    dz_ho = SHP._design(T, {"hR": hR}, "HO")
    sh_mec = SHC.diff2(hR[dz_is["ix"]], dz_is["side"] == -1, dz_is["side"] == 1, dz_is["blk"])
    sh_mec_ho = SHC.diff2(hR[dz_ho["ix"]], dz_ho["side"] == -1, dz_ho["side"] == 1, dz_ho["blk"])
    sh_dir = SHC.mean1(hR[dz_is["ix"]], dz_is["blk"])
    sh_dir_ho = SHC.mean1(hR[dz_ho["ix"]], dz_ho["blk"])
    rb_sh = {"MEC_IS": sh_mec, "MEC_HO_D": sh_mec_ho["D"], "DIR_IS": sh_dir, "DIR_HO_D": sh_dir_ho["D"], "ref": C.RB1_SIDEH}
    sh_ok = (abs(sh_mec["D"] - C.RB1_SIDEH["MEC_IS"]["D"]) < 0.0005 and abs(sh_mec["se"] - C.RB1_SIDEH["MEC_IS"]["se"]) < 0.0005
             and sh_mec["nF"] == C.RB1_SIDEH["MEC_IS"]["nF"] and sh_mec["nA"] == C.RB1_SIDEH["MEC_IS"]["nA"]
             and abs(sh_mec_ho["D"] - C.RB1_SIDEH["MEC_HO_D"]) < 0.0005 and abs(sh_dir["D"] - C.RB1_SIDEH["DIR_IS"]["D"]) < 0.0005
             and abs(sh_dir["se"] - C.RB1_SIDEH["DIR_IS"]["se"]) < 0.0005 and sh_dir["n"] == C.RB1_SIDEH["DIR_IS"]["n"]
             and abs(sh_dir_ho["D"] - C.RB1_SIDEH["DIR_HO_D"]) < 0.0005)
    # ---- VR at entries (H-RG1) and the code identity
    vr = np.full(len(T["entry_ms"]), np.nan)
    vr30 = np.full(len(T["entry_ms"]), np.nan)
    for i in range(len(vr)):
        p = st["data"][str(T["symbol"][i])]["path"]
        vr[i] = C.vr_at(p["ts"], p["c"], int(T["entry_ms"][i]))
        vr30[i] = C.vr_at(p["ts"], p["c"], int(T["entry_ms"][i]), n=C.VR_N_ARM)
    rng = np.random.default_rng(C.SEED)
    from ai_trader.features.regime_features import variance_ratio as vr_rf

    ident = []
    for _ in range(50):
        r = rng.standard_t(4, size=168) * 0.01
        a, b = C.variance_ratio(r), vr_rf(r, 24)
        rq = np.convolve(r, np.ones(24), mode="valid")
        naive = np.var(rq, ddof=1) / (24 * np.var(r, ddof=1))
        ident.append((abs(a - b), abs(a - naive)))
    ident = np.asarray(ident)
    # iid returns: VR near 1 (unbiased estimator check)
    iid = np.asarray([C.variance_ratio(rng.standard_normal(168)) for _ in range(2000)])
    C.log(f"[build] hedge / VR done in {time.time() - t0:.0f}s")
    # ---- the pair walks
    P = pair_walk(st, "close")
    C.log(f"[build] pair walk (close) {len(P['side'])} trades in {time.time() - t0:.0f}s")
    PX = pair_walk(st, "extreme")
    C.log(f"[build] pair walk (extreme) {len(PX['side'])} trades in {time.time() - t0:.0f}s")
    C.savez("pairs.npz", **P)
    C.savez("pairs_extreme.npz", **PX)
    # ---- basket-ratio signals and the overlay
    sig = basket_signals(st, R, syms, first)
    C.savez("bsig.npz", **{s: v for s, v in sig.items()})
    O = overlay(st, T, sig)
    O2 = overlay(st, T, sig, state=True)
    C.savez("hexit.npz", R_ovl=O["R_ovl"], fired=O["fired"], x_ms=O["x_ms"], R_ovl_state=O2["R_ovl"], fired_state=O2["fired"])
    C.savez("features.npz", hR=hR, move=H["move"], vr=vr, vr30=vr30)
    C.log(f"[build] basket signals / overlay in {time.time() - t0:.0f}s")
    # ---- census (counts only)
    nb = (T["symbol"] != C.BTC) & closed_m & np.isfinite(hR)
    g = C.vr_group(vr)
    g8 = C.vr_group(vr, lo=C.VR_LO_RG1)
    cen = {}
    for c in C.CELLS:
        m = C.cell_mask(T["entry_ms"], c) & nb
        pm = C.cell_mask(P["entry_ms"], c)
        pxm = C.cell_mask(PX["entry_ms"], c)
        cen[c] = {"nonbtc_closed": int(m.sum()), "vr_finite": int((m & np.isfinite(vr)).sum()), "vr30_finite": int((m & np.isfinite(vr30)).sum()),
                  "F_short_long": [int((m & (g == 1) & (T["side"] == -1)).sum()), int((m & (g == 1) & (T["side"] == 1)).sum())],
                  "A_short_long": [int((m & (g == 0) & (T["side"] == -1)).sum()), int((m & (g == 0) & (T["side"] == 1)).sum())],
                  "mid_or_missing": int((m & (g == -1)).sum()), "A_lt_0.8": int((m & (g8 == 0)).sum()),
                  "vr_quantiles": [float(np.nanpercentile(vr[m], q)) for q in (5, 25, 50, 75, 95)] if m.any() else None,
                  "short_share_F": float(np.mean(T["side"][m & (g == 1)] == -1)) if (m & (g == 1)).any() else None,
                  "short_share_A": float(np.mean(T["side"][m & (g == 0)] == -1)) if (m & (g == 0)).any() else None,
                  "pairs_close": int(pm.sum()), "pairs_close_short_long": [int((pm & (P["side"] == -1)).sum()), int((pm & (P["side"] == 1)).sum())],
                  "pairs_close_why": {w: int((pm & (P["why"] == w)).sum()) for w in ("stop", "signal")},
                  "pairs_close_b_finite": int((pm & np.isfinite(P["b0"]) & np.isfinite(P["b1"])).sum()),
                  "pairs_extreme": int(pxm.sum()),
                  "hexit_fired": int((m & O["fired"]).sum()), "hexit_fired_state": int((m & O2["fired"]).sum()),
                  "hexit_fired_short_long": [int((m & O["fired"] & (T["side"] == -1)).sum()), int((m & O["fired"] & (T["side"] == 1)).sum())],
                  "blocks": int(len(np.unique(C.block_of(T["entry_ms"][m])))) if m.any() else 0}
    sig_cov = {s: float(np.mean(np.isfinite(v))) for s, v in sig.items()}
    out = {"symbols": syms, "rb1_edge20": rb_e20, "same_trades_as_sideh": bool(same_trades), "same_hR_as_sideh": same_hR, "rb1_sideh": rb_sh,
           "rb1_sideh_printed_ok": bool(sh_ok), "vr_identity": {"max_abs_vs_regime_features": float(ident[:, 0].max()),
                                                               "max_abs_vs_naive_ratio": float(ident[:, 1].max()),
                                                               "iid_mean": float(iid.mean()), "iid_q05_q95": [float(np.percentile(iid, 5)), float(np.percentile(iid, 95))]},
           "census": cen, "pair_open": int(P["n_open"]), "basket_signal_coverage": sig_cov, "runtime_s": time.time() - t0}
    C.save("premise_build.json", out)
    C.log("[build]", {"rb1": rb_e20, "same_trades": same_trades, "same_hR": same_hR, "sideh_ok": sh_ok,
                      "census": {c: (cen[c]["vr_finite"], cen[c]["F_short_long"], cen[c]["A_short_long"], cen[c]["pairs_close"], cen[c]["hexit_fired"]) for c in C.CELLS}})
    return out


# ============================================================================ designs
def trades() -> dict:
    return C.load_npz("trades.npz")


def mec_design(T: dict, F: dict, c: str, lo: float = C.VR_LO, vr_key: str = "vr") -> dict:
    closed = T["exit_ms"] < C.INF
    m = C.cell_mask(T["entry_ms"], c) & closed & (T["symbol"] != C.BTC) & np.isfinite(F["hR"])
    ix = np.flatnonzero(m)
    e = T["entry_ms"][ix]
    d_abs = e // C.DAY
    return {"ix": ix, "grp": C.vr_group(F[vr_key][ix], lo=lo), "side": T["side"][ix].astype(np.int64), "blk": C.block_of(e),
            "day": d_abs - int(d_abs.min()), "nd": int(d_abs.max() - d_abs.min() + 1)}


def ovl_design(T: dict, c: str) -> dict:
    closed = T["exit_ms"] < C.INF
    m = C.cell_mask(T["entry_ms"], c) & closed & (T["symbol"] != C.BTC) & np.isfinite(T["net_r"])
    ix = np.flatnonzero(m)
    return {"ix": ix, "blk": C.block_of(T["entry_ms"][ix])}


def pair_design(P: dict, c: str) -> dict:
    m = C.cell_mask(P["entry_ms"], c) & np.isfinite(P["R"])
    ix = np.flatnonzero(m)
    return {"ix": ix, "blk": C.block_of(P["entry_ms"][ix])}


# ============================================================================ nulls (MEC, OVL)
def mec_worlds(y, dz, rng, n_world: int = C.N_WORLD) -> dict:
    grp, side, blk = dz["grp"], dz["side"], dz["blk"]
    yc = C.centre_cells(y, grp, side)
    W = {"blockboot+": C.strat_blockboot(yc, grp, side, blk, rng, n_world), "blockboot-": C.strat_blockboot(-yc, grp, side, blk, rng, n_world),
         "perm30": C.strat_label_worlds(y, grp, side, blk, dz["day"], dz["nd"], "perm30", rng, n_world),
         "dayshift": C.strat_label_worlds(y, grp, side, blk, dz["day"], dz["nd"], "dayshift", rng, n_world)}
    return W


def placebo_overlay_d(st_close: dict, T: dict, sig: dict, ix: np.ndarray, rng, k: int) -> np.ndarray:
    """(k, len(ix)) overlay differences with every coin's basket-ratio signal circularly shifted by the same >= 90-day lag (in 4h
    closes) per world: the overlay's exit timing with the real signal's persistence and no information about the trade."""
    from ai_trader.agent.trend_sleeves import _costs, net_r

    costs = _costs()
    lo = C.PLACEBO_MIN_D * 6
    out = np.zeros((k, len(ix)))
    for w in range(k):
        sh = int(rng.integers(lo, 10_000))
        ssig = {s: np.roll(v, sh % max(len(v), 1)) for s, v in sig.items()}
        for jj, i in enumerate(ix):
            s = str(T["symbol"][i])
            cm, cl = st_close[s]
            j = C.first_turn(cm, ssig[s], int(T["side"][i]), int(T["entry_ms"][i]), int(T["exit_ms"][i]))
            if j is not None:
                out[w, jj] = float(net_r(int(T["side"][i]), float(T["entry"][i]), float(T["stop"][i]), float(cl[j]), costs=costs)) - T["net_r"][i]
    return out


def stream_closes() -> dict:
    """Each coin's 4h close times and closes from the stream (the overlay's exit prices)."""
    from ai_trader.research.edge20 import book as EB

    st = EB.stream()
    return {s: (np.asarray(st["data"][s]["close_ms"], np.int64), np.asarray(st["data"][s]["close"], float)) for s in st["symbols"]}


def nulls() -> dict:
    T, F = trades(), C.load_npz("features.npz")
    HX = C.load_npz("hexit.npz")
    sig = {k: v for k, v in C.load_npz("bsig.npz").items()}
    stc = stream_closes()
    out, store = {"MEC": {}, "OVL": {}}, {"MEC": {}, "OVL": {}}
    wsave = {"MEC": {}, "OVL": {}}
    for kk, c in enumerate(C.CELLS):
        rng = np.random.default_rng(C.SEED + 10 * kk)
        # ---- MEC: stratified VR gap on hR
        dz = mec_design(T, F, c)
        y = F["hR"][dz["ix"]]
        W = mec_worlds(y, dz, rng)
        thr = C.lines({f: v["t"] for f, v in W.items()})
        pw = {}
        for e in C.VR_EFFECTS:
            yc = C.centre_cells(y, dz["grp"], dz["side"])
            P1 = C.strat_blockboot(yc, dz["grp"], dz["side"], dz["blk"], rng, C.N_WORLD, delta=e)
            P2 = C.strat_blockboot(-yc, dz["grp"], dz["side"], dz["blk"], rng, C.N_WORLD, delta=e)
            pw[str(e)] = {"blockboot+": float(np.nanmean(P1["t"] > thr["hi"])), "blockboot-": float(np.nanmean(P2["t"] > thr["hi"]))}
            pw[str(e)]["pm"] = 0.5 * (pw[str(e)]["blockboot+"] + pw[str(e)]["blockboot-"])
            wsave["MEC"].setdefault(c, {})[str(e)] = P1["t"]
        # pooled (side-ignoring) arm's lines, same families
        Wp = {"blockboot+": C.strat_blockboot(C.centre_cells(y, dz["grp"], dz["side"]), dz["grp"], dz["side"], dz["blk"], rng, C.N_WORLD, pooled=True),
              "blockboot-": C.strat_blockboot(-C.centre_cells(y, dz["grp"], dz["side"]), dz["grp"], dz["side"], dz["blk"], rng, C.N_WORLD, pooled=True),
              "perm30": C.strat_label_worlds(y, dz["grp"], dz["side"], dz["blk"], dz["day"], dz["nd"], "perm30", rng, 500, pooled=True)}
        thr_p = C.lines({f: v["t"] for f, v in Wp.items()})
        out["MEC"][c] = {"n_grouped": int((dz["grp"] >= 0).sum()), "G": int(len(np.unique(dz["blk"][dz["grp"] >= 0]))), "lines": thr, "size": C.size(W, thr),
                         "blockboot_alone": C.single(W, "blockboot+"), "perm_alone": C.single(W, "perm30"), "power": pw, "pooled_arm_lines": thr_p}
        store["MEC"][c] = {f: v["t"] for f, v in W.items()}
        # ---- OVL: paired overlay difference
        do = ovl_design(T, c)
        d = HX["R_ovl"][do["ix"]] - T["net_r"][do["ix"]]
        dc = d - d.mean()
        Wo = {"blockboot+": C.blockboot1(dc, do["blk"], rng, C.N_WORLD), "blockboot-": C.blockboot1(-dc, do["blk"], rng, C.N_WORLD),
              "flip": C.flip1(d, do["blk"], rng, C.N_WORLD)}
        t0 = time.time()
        Dp = placebo_overlay_d(stc, T, sig, do["ix"], rng, C.N_PLACEBO)
        Ds, ses = [], []
        for row in Dp:
            st1 = C.mean1(row, do["blk"])
            Ds.append(st1["D"])
            ses.append(st1["se"])
        Ds, ses = np.asarray(Ds), np.asarray(ses)
        Dcen = Ds - np.nanmean(Ds)
        Wo["placebo_shift"] = {"D": Dcen, "se": ses, "t": np.where(ses > 0, Dcen / ses, np.nan)}
        thr_o = C.lines({f: v["t"] for f, v in Wo.items()})
        pwo = {}
        for e in C.HEXIT_EFFECTS:
            pwo[str(e)] = {f: C.power_hi(Wo[f]["D"], Wo[f]["se"], thr_o["hi"], e) for f in ("blockboot+", "blockboot-")}
            pwo[str(e)]["pm"] = 0.5 * (pwo[str(e)]["blockboot+"] + pwo[str(e)]["blockboot-"])
        fired_share = float(np.mean(HX["fired"][do["ix"]]))
        out["OVL"][c] = {"n": int(len(do["ix"])), "fired": int(HX["fired"][do["ix"]].sum()), "fired_share": fired_share, "G": int(len(np.unique(do["blk"]))),
                         "lines": thr_o, "size": C.size(Wo, thr_o), "blockboot_alone": C.single(Wo, "blockboot+"), "power": pwo,
                         "placebo_uncentred_t_q05_q50_q95": [float(np.nanpercentile(Ds / ses, q)) for q in (5, 50, 95)], "placebo_s": time.time() - t0}
        store["OVL"][c] = {f: v["t"] for f, v in Wo.items()}
        C.log(f"[nulls] {c}: MEC lines {thr} power {pw}; OVL lines {thr_o} power {pwo} fired {out['OVL'][c]['fired']} ({time.time() - t0:.0f}s placebo)")
    # MEC era clause (planted effect in each era; t_era >= lo_era) and the joint power with DCHK22's haircut
    joint = {}
    for e in C.VR_EFFECTS:
        era = 1.0
        for sg in C.IS_ERAS:
            era *= float(np.nanmean(wsave["MEC"][sg][str(e)] >= out["MEC"][sg]["lines"]["lo"]))
        p = out["MEC"]["IS"]["power"][str(e)]["pm"]
        joint[str(e)] = {"pooled_pm": p, "era_clause": era, "joint": p * era, "joint_haircut": C.HAIRCUT * p * era,
                         "HO_pm": out["MEC"]["HO"]["power"][str(e)]["pm"], "HO_haircut": C.HAIRCUT * out["MEC"]["HO"]["power"][str(e)]["pm"]}
    out["joint_power"] = {"MEC": joint, "OVL": {str(e): {"pooled_pm": out["OVL"]["IS"]["power"][str(e)]["pm"], "HO_pm": out["OVL"]["HO"]["power"][str(e)]["pm"]}
                                                for e in C.HEXIT_EFFECTS}}
    C.save("premise_nulls.json", out)
    C.save("premise_nulls_t.json", store)
    C.log("[nulls] joint", out["joint_power"])
    return out


# ============================================================================ pairnull (DIR)
def shifted_path(p: dict, k_h: int) -> dict:
    """The path circularly shifted forward by k_h hours within its own span (open times move, prices keep their order)."""
    ts = np.asarray(p["ts"], np.int64)
    t0, span = int(ts[0]), int(ts[-1] - ts[0] + C.H1)
    ts2 = (ts - t0 + k_h * C.H1) % span + t0
    o = np.argsort(ts2, kind="stable")
    return {"ts": ts2[o], **{x: np.asarray(p[x], float)[o] for x in ("o", "h", "l", "c")}}


def pairnull(n_shift: int | None = None) -> dict:
    from ai_trader.research.edge20 import book as EB

    n_shift = n_shift or int(__import__("os").environ.get("SPECQ_N_SHIFT", "100"))
    P = C.load_npz("pairs.npz")
    st = EB.stream()
    rng = np.random.default_rng(C.SEED + 777)
    pb = st["data"][C.BTC]["path"]
    span_h = int((pb["ts"][-1] - pb["ts"][0]) // C.H1 + 1)
    sh_stats = {c: {"D": [], "se": [], "t": [], "n": []} for c in C.CELLS}
    t0 = time.time()
    for w in range(n_shift):
        k = int(rng.integers(C.PLACEBO_MIN_D * 24, span_h - C.PLACEBO_MIN_D * 24))
        Q = pair_walk(st, "close", btc_path=shifted_path(pb, k))
        for c in C.CELLS:
            dz = pair_design(Q, c)
            if len(dz["ix"]) < 10:
                for kk in ("D", "se", "t"):
                    sh_stats[c][kk].append(np.nan)
                sh_stats[c]["n"].append(len(dz["ix"]))
                continue
            m = C.mean1(Q["R"][dz["ix"]], dz["blk"])
            for kk in ("D", "se", "t"):
                sh_stats[c][kk].append(m[kk])
            sh_stats[c]["n"].append(m["n"])
        C.log(f"[pairnull] world {w + 1}/{n_shift} shift {k} h: {len(Q['side'])} trades ({time.time() - t0:.0f}s)")
    out, store = {"n_shift": n_shift}, {}
    for kk, c in enumerate(C.CELLS):
        rng2 = np.random.default_rng(C.SEED + 800 + kk)
        dz = pair_design(P, c)
        y = P["R"][dz["ix"]]
        yc = y - y.mean()
        W = {"blockboot+": C.blockboot1(yc, dz["blk"], rng2, C.N_WORLD), "blockboot-": C.blockboot1(-yc, dz["blk"], rng2, C.N_WORLD)}
        sD, sse, sT = (np.asarray(sh_stats[c][x], float) for x in ("D", "se", "t"))
        Dcen = sD - np.nanmean(sD)
        W["shiftbtc_centred"] = {"D": Dcen, "se": sse, "t": np.where(sse > 0, Dcen / sse, np.nan)}
        W["shiftbtc_raw"] = {"D": sD, "se": sse, "t": sT}
        thr = C.lines({f: v["t"] for f, v in W.items()})
        pw = {}
        for e in C.RATIO_EFFECTS:
            pw[str(e)] = {f: C.power_hi(W[f]["D"], W[f]["se"], thr["hi"], e) for f in ("blockboot+", "blockboot-")}
            pw[str(e)]["pm"] = 0.5 * (pw[str(e)]["blockboot+"] + pw[str(e)]["blockboot-"])
            Pe = C.blockboot1(yc + e, dz["blk"], rng2, C.N_WORLD)
            pw[str(e)]["era_t"] = Pe["t"]
        out[c] = {"n": int(len(y)), "G": int(len(np.unique(dz["blk"]))), "lines": thr, "size": C.size(W, thr), "power": {e: {k2: v for k2, v in d.items() if k2 != "era_t"} for e, d in pw.items()},
                  "shift_raw_t_q05_q50_q95": [float(np.nanpercentile(sT, q)) for q in (5, 50, 95)], "shift_raw_D_median": float(np.nanmedian(sD)),
                  "shift_n_median": float(np.median(sh_stats[c]["n"]))}
        store[c] = {f: v["t"] for f, v in W.items()}
        out.setdefault("_era_t", {})[c] = {e: d["era_t"] for e, d in pw.items()}
    joint = {}
    for e in C.RATIO_EFFECTS:
        era = 1.0
        for sg in C.IS_ERAS:
            era *= float(np.nanmean(out["_era_t"][sg][str(e)] >= out[sg]["lines"]["lo"]))
        p = out["IS"]["power"][str(e)]["pm"]
        joint[str(e)] = {"pooled_pm": p, "era_clause": era, "joint": p * era, "HO_pm": out["HO"]["power"][str(e)]["pm"]}
    out["joint_power"] = joint
    del out["_era_t"]
    C.save("premise_pairnull.json", out)
    C.save("premise_pairnull_t.json", store)
    C.log("[pairnull]", {c: (out[c]["n"], out[c]["lines"], out[c]["shift_raw_t_q05_q50_q95"]) for c in C.CELLS}, joint)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    b, nl, pn = C.load("premise_build.json"), C.load("premise_nulls.json"), C.load("premise_pairnull.json")
    e20 = b["rb1_edge20"]

    def cal(sz, fams=None):
        return max(max(v["false_hi"], v["false_lo"]) for f, v in sz.items() if fams is None or f in fams)

    cen = b["census"]
    checks = {
        "stream_20": len(b["symbols"]) == 20,
        "rb1_edge20_closed_counts": all(e20[e]["closed"] == e20[e]["ref"] for e in C.SEGS),
        "rb1_same_trades_as_sideh_cache": b["same_trades_as_sideh"],
        "rb1_sideh_hR_exact": b["same_hR_as_sideh"],
        "rb1_sideh_printed_cells": b["rb1_sideh_printed_ok"],
        "rb1_hrg1_vr_identity": b["vr_identity"]["max_abs_vs_regime_features"] < 1e-12 and abs(b["vr_identity"]["iid_mean"] - 1.0) < 0.05,
        "vr_coverage_ge_95pct_IS": cen["IS"]["vr_finite"] >= 0.95 * cen["IS"]["nonbtc_closed"],
        "vr_groups_ge_100_each_IS": min(sum(cen["IS"]["F_short_long"]), sum(cen["IS"]["A_short_long"])) >= 100,
        "vr_each_side_group_ge_20_each_era": all(min(cen[e]["F_short_long"] + cen[e]["A_short_long"]) >= 20 for e in C.IS_ERAS),
        "pair_trades_ge_300_IS": cen["IS"]["pairs_close"] >= 300,
        "pair_btc_prices_found": all(cen[c]["pairs_close_b_finite"] == cen[c]["pairs_close"] for c in C.CELLS),
        "basket_signal_coverage_ge_80pct": min(b["basket_signal_coverage"].values()) >= 0.8,
        "hexit_fires_on_ge_50_IS": cen["IS"]["hexit_fired"] >= 50,
        "mec_lines_calibrated": all(cal(nl["MEC"][c]["size"]) <= 0.055 for c in C.CELLS),
        "ovl_lines_calibrated": all(cal(nl["OVL"][c]["size"]) <= 0.055 for c in C.CELLS),
        "dir_lines_calibrated": all(cal(pn[c]["size"], ("blockboot+", "blockboot-")) <= 0.055 for c in C.CELLS),
    }
    rel = ["data/research/specq/trades.npz", "data/research/specq/features.npz", "data/research/specq/pairs.npz", "data/research/specq/pairs_extreme.npz",
           "data/research/specq/bsig.npz", "data/research/specq/hexit.npz", "data/research/sideh/features.npz"]
    mp, op, dp = nl["joint_power"]["MEC"], nl["joint_power"]["OVL"], pn["joint_power"]
    out = {"id": "D-SPECQ-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"mec_lines": {c: nl["MEC"][c]["lines"] for c in C.CELLS}, "ovl_lines": {c: nl["OVL"][c]["lines"] for c in C.CELLS},
                          "dir_lines": {c: pn[c]["lines"] for c in C.CELLS}, "vr": {"n": C.VR_N, "q": C.VR_Q, "hi": C.VR_HI, "lo": C.VR_LO},
                          "block_d": 30, "n_world": C.N_WORLD, "n_placebo": C.N_PLACEBO, "n_shift": pn["n_shift"]},
           "power": {"MEC": mp, "OVL": op, "DIR": dp},
           "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"MEC-SPECA-VR-BN-L": mp["0.2"]["HO_pm"] < 0.5, "DIR-SPECA-RATIO-BN-L": dp["0.2"]["HO_pm"] < 0.5, "OVL-SPECA-HEXIT-BN-L": op["0.1"]["HO_pm"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["build", "nulls", "pairnull", "assemble"]:
        {"build": build, "nulls": nulls, "pairnull": pairnull, "assemble": assemble}[part]()
