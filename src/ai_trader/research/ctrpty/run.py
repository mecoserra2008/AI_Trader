"""CTRPTY run (frozen at the premise commit; refuses without the premise's all_pass; executed once after registration).

    CTRPTY_SCRATCH=<scratch> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ctrpty.run

MEC-LSR-SPECA-SIDE  side-stratified D = mean over sides of [mean hR(against) - mean hR(with)] on the premise's LSR panel (non-BTC
                    closed trades with a finite z, E1 .. HO); per cell IS / E1 / E2 / E3 / HO: D, CR1 se over 30-day entry blocks, t,
                    the premise's lines (widest q95 / q05 over its line families) and p_hi / p_lo from the premise's null t*.
                    Arms (no verdict weight; t read against the primary cell's lines): |z| >= 0.5 and >= 1.5; BTC + ETH trades;
                    unhedged net R; BTC-hedged hR; funding z (the same rule on the trailing-90-day funding-rate z); Rfix72 (the
                    coin's log move over the first 72 h in R units, the stop ignored: the geometry check); per side.
MEC-OIQUAD-CORE     side-stratified D = mean over sides of [mean R72(new money) - mean R72(unwinding)] on the premise's core panel;
                    per cell E1 / E2 / E3 / IS / HO as above. Arms: per instrument (BTC, ETH, basket; t against the cell's lines);
                    the notional-quadrant reading (the ideation's literal 'summed USD notional' change, the premise's fix 1 found it
                    mechanically tied to price: corr 0.58-0.75 with the basket return); per side.
Verdicts: common.lsr_verdicts / common.oiq_verdicts. Holm over the two historical ids' IS p_hi; Sidak at the family counts.
"""

from __future__ import annotations

import numpy as np

from . import common as C


def _lines(A: dict, key: str, c: str) -> dict:
    v = A[key][c]
    return {"hi": v["lines"]["hi"], "lo": v["lines"]["lo"], "fams": v["line_families"]}


def _cell(y, g, side, t, c, L, NZ, prefix) -> dict:
    m = C.cell_mask(t, c) & np.isfinite(y)
    B = C.onehot(C.block_of(t[m]))
    r = C.sdiff(y[m], g[m], side[m], B)
    out = {"D": float(r["D"][0]), "se": float(r["se"][0]), "t": float(r["t"][0]), "counts": r["counts"], "sides": r["sides"],
           "blocks": int(B.shape[1]), "hi": L["hi"], "lo": L["lo"]}
    tn = {f: NZ[f"{prefix}_{c}_{f}"] for f in L["fams"] if f"{prefix}_{c}_{f}" in NZ}
    if tn and np.isfinite(out["t"]):
        out["p_hi"], out["p_lo"] = C.pvals(out["t"], tn)
    for sd, nm in ((1, "long"), (-1, "short")):
        ms_ = m & (side == sd)
        a, w = ms_ & (g == 1), ms_ & (g == -1)
        out[f"{nm}_mean_a"] = float(np.mean(y[a])) if a.any() else None
        out[f"{nm}_mean_b"] = float(np.mean(y[w])) if w.any() else None
    return out


def _arm(y, g, side, t, c, L) -> dict:
    m = C.cell_mask(t, c) & np.isfinite(y)
    if m.sum() < 20:
        return {"n": int(m.sum())}
    B = C.onehot(C.block_of(t[m]))
    r = C.sdiff(y[m], g[m], side[m], B)
    return {"D": float(r["D"][0]), "se": float(r["se"][0]), "t": float(r["t"][0]), "counts": r["counts"], "sides": r["sides"],
            "above_primary_hi": bool(r["t"][0] > L["hi"]), "below_primary_lo": bool(r["t"][0] < L["lo"])}


def run() -> dict:
    pr = C.gate()
    A = C.load("premise_a.json")
    NZ = C.load_npz("premise_nulls.npz")
    T = dict(np.load(C.ROOT / "data/research/sideh/trades.npz", allow_pickle=False))
    F = dict(np.load(C.ROOT / "data/research/sideh/features.npz", allow_pickle=False))
    PL = C.load_npz("panel_lsr.npz")
    use = PL["use"]
    z, zf = PL["z"], PL["zf"]
    side = T["side"][use]
    t = T["entry_ms"][use]
    y = F["hR"][use]
    g = C.lsr_group(z[use], side)
    lsr = {c: _cell(y, g, side, t, c, _lines(A, "lsr_nulls", c), NZ, "lsr") for c in C.CELLS}
    v_lsr = C.lsr_verdicts(lsr)
    # arms
    Lis = _lines(A, "lsr_nulls", "IS")
    arms = {}
    for thr in C.Z_ARMS:
        arms[f"z{thr}"] = {c: _arm(y, C.lsr_group(z[use], side, thr), side, t, c, _lines(A, "lsr_nulls", c)) for c in ("IS", "HO")}
    arms["net_R_unhedged"] = {c: _arm(T["net_r"][use], g, side, t, c, _lines(A, "lsr_nulls", c)) for c in ("IS", "HO")}
    arms["hR_btc"] = {c: _arm(F["hR_btc"][use], g, side, t, c, _lines(A, "lsr_nulls", c)) for c in ("IS", "HO")}
    arms["funding_z"] = {c: _arm(y, C.lsr_group(zf[use], side), side, t, c, _lines(A, "lsr_nulls", c)) for c in ("IS", "HO")}
    # BTC + ETH (hR: BTC's with the 19-alt basket, ETH's leave-one-out)
    closed = T["exit_ms"] < C.INF
    be = np.flatnonzero(closed & np.isin(T["symbol"], [C.BTC, C.ETH]) & np.isfinite(z) & np.isfinite(F["hR"]) & (C.era_of(T["entry_ms"]) >= 0))
    arms["btc_eth"] = {c: _arm(F["hR"][be], C.lsr_group(z[be], T["side"][be]), T["side"][be], T["entry_ms"][be], c, _lines(A, "lsr_nulls", c))
                       for c in ("IS", "HO")}
    # Rfix72: the coin's close 72 h after entry (BETATR's forward-filled hourly closes), the stop ignored
    Z = np.load(C.ROOT / "data/research/betatr/closes.npz", allow_pickle=False)
    CL, cs = Z["CL"], [str(s) for s in Z["syms"]]
    rf = np.full(len(use), np.nan)
    for k, i in enumerate(use):
        j = cs.index(str(T["symbol"][i]))
        h = (int(T["entry_ms"][i]) + 72 * C.H1 - C.GRID_START) // C.H1 - 1
        if 0 <= h < CL.shape[1] and np.isfinite(CL[j, h]):
            den = abs(T["entry"][i] - T["stop"][i]) / T["entry"][i]
            rf[k] = int(T["side"][i]) * np.log(CL[j, h] / T["entry"][i]) / den
    arms["Rfix72"] = {c: _arm(rf, g, side, t, c, _lines(A, "lsr_nulls", c)) for c in ("IS", "HO")}
    # ---------------------------------------------------------------- OIQUAD
    P = C.load_npz("panel_core.npz")
    Q = C.load_npz("oi_state.npz")
    yo, so, to, go = P["R72"], P["side"], P["t"], P["grp"]
    oiq = {c: _cell(yo, go, so, to, c, _lines(A, "oiq_nulls", c), NZ, "oiq") for c in C.CELLS}
    v_oiq = C.oiq_verdicts(oiq)
    oarms = {}
    for k, s in enumerate((C.BTC, C.ETH, C.BASKET)):
        mi = P["inst"] == k
        oarms[s] = {c: _arm(yo[mi], go[mi], so[mi], to[mi], c, _lines(A, "oiq_nulls", c)) for c in ("E2", "E3", "IS", "HO")}
    gn = C.oiq_group(Q["qn"][P["gi"]], so)
    oarms["notional_quadrant"] = {c: _arm(yo, gn, so, to, c, _lines(A, "oiq_nulls", c)) for c in ("E2", "E3", "IS", "HO")}
    # ---------------------------------------------------------------- multiplicity
    ph = {"MEC-LSR-SPECA-SIDE": lsr["IS"].get("p_hi", 1.0), "MEC-OIQUAD-CORE": max(oiq["E2"].get("p_hi", 1.0), oiq["E3"].get("p_hi", 1.0))}
    hm = C.holm(ph) if callable(C.holm) else None
    fam_n = {}
    for hid in ph:
        lab = C.FAMILY[hid]
        try:
            fam_n[hid] = {"registry": lab, "ledger": C.ledger_family(lab), "n_trials": C.n_trials(C.ledger_family(lab))}
        except Exception as e:  # noqa: BLE001
            fam_n[hid] = {"registry": lab, "error": repr(e)[:200]}
    sid = {hid: (C.sidak(ph[hid], v["n_trials"]) if "n_trials" in v else None) for hid, v in fam_n.items()}
    out = {"premise_all_pass": pr["all_pass"], "lsr": lsr, "lsr_verdicts": v_lsr, "lsr_arms": arms, "lsr_lines_is": Lis,
           "oiq": oiq, "oiq_verdicts": v_oiq, "oiq_arms": oarms, "p_hi": ph, "holm": hm, "families": fam_n, "sidak": sid}
    C.save("res.json", out)
    C.log("[lsr]", {c: (round(v["D"], 3), round(v["t"], 2), round(v["hi"], 2), round(v["lo"], 2)) for c, v in lsr.items()}, v_lsr)
    C.log("[oiq]", {c: (round(v["D"], 3), round(v["t"], 2), round(v["hi"], 2), round(v["lo"], 2)) for c, v in oiq.items()}, v_oiq)
    return out


if __name__ == "__main__":
    run()
