"""LEADS run (frozen at the premise commit): MEC-DRVHEDGE-BY and MEC-CASC2-BN read against the premise's registered lines, with their
arms (no verdict weight).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads.run

Refuses to start unless common.gate passes (BYSTREAM's gate; premise all_pass; input shas unchanged) and the rebuilt DRVHEDGE panel
matches the premise's fingerprint.
MEC-DRVHEDGE-BY: per segment (state time), D = mean hR72 (point on) - mean hR72 (point off) over states with finite hR72, CR1 se over
30-day state-time blocks from the segment start; pass iff D < 0 and t < lo; contra iff t > hi. MEC-CASC2-BN: per cell, D = mean R72
(cascade) - mean R72 (one-stop) over universe states with finite R72, CR1 se over 30-day state-time blocks from each era's start
(unique across eras); the verdict reads the pooled IS cell (E1-E3) and HO; eras are reported against their own lines. p values: the
largest over the stored line families (+1 rule). Arms are read against their own premise lines where those exist (marked 'arm').
"""

from __future__ import annotations

import numpy as np

from . import common as C


def _tn(key: str) -> dict:
    f = np.load(C.OUT / "premise_nulls_t.npz", allow_pickle=False)
    return {k.split("__", 1)[1]: f[k] for k in f.files if k.startswith(key + "__")}


def _cell(blk, lab, y, a, b, thr=None, tn=None) -> dict:
    blk, G = C.compress(blk)
    fin = np.isfinite(y)
    D, se, t = (float(x[0]) for x in C.cstat(C.blocks_cb(blk, lab, y, G, a, b)))
    out = {"D": D, "se": se, "t": t, "G": G, "n_a": int((fin & (lab == a)).sum()), "n_b": int((fin & (lab == b)).sum()),
           "mean_a": float(np.mean(y[fin & (lab == a)])) if (fin & (lab == a)).any() else None,
           "mean_b": float(np.mean(y[fin & (lab == b)])) if (fin & (lab == b)).any() else None}
    if thr is not None:
        out.update({k: v for k, v in C.cell_reading(D, se, thr, tn).items() if k not in ("D", "se", "t")})
    return out


def drvhedge(pn: dict) -> dict:
    from . import premise as P

    B = P.by_build()[0]
    if P.fingerprint(B) != C.load("census_by.json")["fingerprint"]:
        raise SystemExit("LEADS: the rebuilt DRVHEDGE panel differs from the premise's fingerprint (RB-1)")
    lab, t = B["lab"], B["t"]
    res = {"cells": {}, "arms": {}}
    for sg in C.BY_SEG_LIST:
        m = C.by_seg(t, sg) & (lab != C.NA)
        blk = C.by_block(t[m], sg)
        lm, sd = lab[m], B["side"][m]
        res["cells"][sg] = _cell(blk, lm, B["hR72"][m], C.ON, C.OFF, pn["by"][sg]["hR72"]["lines"], _tn(f"by_{sg}_hR72"))
        arms = {}
        for yk in ("R72", "hR72_bk"):
            arms[yk] = {"arm": True, **_cell(blk, lm, B[yk][m], C.ON, C.OFF, pn["by"][sg][yk]["lines"], _tn(f"by_{sg}_{yk}"))}
        for yk in ("fh72", "hfh72"):
            arms[yk] = _cell(blk, lm, B[yk][m], C.ON, C.OFF)
        y = B["hR72"][m]
        arms["longs"] = _cell(blk[sd > 0], lm[sd > 0], y[sd > 0], C.ON, C.OFF)
        arms["shorts"] = _cell(blk[sd < 0], lm[sd < 0], y[sd < 0], C.ON, C.OFF)
        w = arms["longs"]["n_a"] / max(1, arms["longs"]["n_a"] + arms["shorts"]["n_a"])
        arms["side_stratified_D"] = w * arms["longs"]["D"] + (1 - w) * arms["shorts"]["D"]
        fin = np.isfinite(y)
        _, inv = np.unique(B["trade"][m], return_inverse=True)
        tw = []
        for k in (C.ON, C.OFF):
            mm = fin & (lm == k)
            _, ii = np.unique(inv[mm], return_inverse=True)
            tw.append(float(np.mean(np.bincount(ii, weights=y[mm]) / np.bincount(ii))) if mm.any() else float("nan"))
        arms["trade_weighted_D"] = tw[0] - tw[1]
        arms["P_hR72_lt_-0.5"] = {"on": float(np.mean(y[fin & (lm == C.ON)] < -0.5)), "off": float(np.mean(y[fin & (lm == C.OFF)] < -0.5))}
        arms["median_hR72"] = {"on": float(np.median(y[fin & (lm == C.ON)])), "off": float(np.median(y[fin & (lm == C.OFF)]))}
        beta = B["beta"][m]
        arms["beta_mean_on_off"] = [float(np.nanmean(beta[lm == C.ON])), float(np.nanmean(beta[lm == C.OFF]))]
        res["arms"][sg] = arms
        C.log(f"[run] DRVHEDGE {sg}: D {res['cells'][sg]['D']:+.4f} t {res['cells'][sg]['t']:+.2f} ({res['cells'][sg]['lo']:.3f}/{res['cells'][sg]['hi']:.3f}); "
              f"net {arms['R72']['D']:+.4f} t {arms['R72']['t']:+.2f}")
    res["verdicts"] = C.seg_verdicts(res["cells"]["IS"], res["cells"]["HO"])
    res["decisive_p"] = res["cells"]["IS"]["p_lo"]
    res["p_contra"] = res["cells"]["IS"]["p_hi"]
    return res


def casc2(pn: dict) -> dict:
    Bn = C.load_npz("bn_states.npz")
    sc = Bn["sc"]
    res = {"cells": {}, "arms": {}}
    rows = __import__("ai_trader.research.clusx.frozen", fromlist=["_rows"])._rows("bn1h")
    z = C.bn_states({"entry_ms": Bn["entry_ms"]}, {"o": Bn["p_o"], "m": Bn["p_m"], "c": Bn["p_c"]}, Bn[f"T_{C.PART}"], rows, Bn["sym_i"])
    rng = np.random.default_rng(C.SEED + 4242)
    wc = np.zeros(z["n"])
    for _ in range(400):                              # CLUSEXIT's placebo comparator: share of persistent relabels with a cascade
        wc += C.relabel_lab(Bn[f"T_{C.PART}"], z, rng, "persistent") == C.CASC
    wc /= 400
    org = np.asarray([int(r["origin_ms"]) for r in rows], np.int64)
    q = np.searchsorted(org, sc, side="right") - 1
    cls = Bn[f"T_{C.PART}"][np.maximum(q, 0), Bn["sym_i"][Bn["so"]]]
    for cell in C.BN_CELLS:
        E, lab = Bn[f"E_{C.PART}"], Bn[f"lab_{C.PART}"]
        m = C.bn_cell(sc, cell) & E
        blk = C.era_block(sc[m])
        lm = lab[m]
        res["cells"][cell] = _cell(blk, lm, Bn["R72"][m], C.CASC, C.ONE, pn["bn"][cell]["R72"]["lines"], _tn(f"bn_{cell}_R72"))
        arms = {"hR72": {"arm": True, **_cell(blk, lm, Bn["hR72"][m], C.CASC, C.ONE, pn["bn"][cell]["hR72"]["lines"], _tn(f"bn_{cell}_hR72"))},
                "fh72": _cell(blk, lm, Bn["fh72"][m], C.CASC, C.ONE)}
        for a in C.ARM_PARTS:
            ma = C.bn_cell(sc, cell) & Bn[f"E_{a}"]
            arms[f"part_{a}"] = _cell(C.era_block(sc[ma]), Bn[f"lab_{a}"][ma], Bn["R72"][ma], C.CASC, C.ONE)
        y = Bn["R72"][m]
        fin = np.isfinite(y)
        if fin.any():
            from ai_trader.research.specliq import common as SQ

            bb, G = C.compress(blk[fin])
            B1 = np.zeros((int(fin.sum()), G))
            B1[np.arange(int(fin.sum())), bb] = 1.0
            Dw, sw, tw_ = SQ.wdiff(y[fin], (lm[fin] == C.CASC).astype(float)[None, :], wc[m][fin][None, :], None, B1)
            arms["cascade_vs_placebo_comparator"] = {"D": float(Dw[0]), "se": float(sw[0]), "t": float(tw_[0]), "sum_w": float(wc[m][fin].sum())}
        cm = cls[m]
        arms["btc_beta_class_cascades"] = _cell(blk, np.where((lm == C.CASC) & (cm != 0), C.NONE, lm), y, C.CASC, C.ONE)
        arms["cluster_class_cascades"] = _cell(blk, np.where((lm == C.CASC) & (cm <= 0), C.NONE, lm), y, C.CASC, C.ONE)
        arms["P_R72_lt_-0.5"] = {"cascade": float(np.mean(y[fin & (lm == C.CASC)] < -0.5)) if (fin & (lm == C.CASC)).any() else None,
                                 "one": float(np.mean(y[fin & (lm == C.ONE)] < -0.5)) if (fin & (lm == C.ONE)).any() else None}
        arms["median_R72"] = {"cascade": float(np.median(y[fin & (lm == C.CASC)])) if (fin & (lm == C.CASC)).any() else None,
                              "one": float(np.median(y[fin & (lm == C.ONE)])) if (fin & (lm == C.ONE)).any() else None}
        tx, t0 = Bn["tx"][m], sc[m]
        own = (tx > 0) & (tx < t0 + C.H_R72 * C.H1) & fin
        arms["stop_within_72h_share"] = {"cascade": float(np.mean(own[fin & (lm == C.CASC)])) if (fin & (lm == C.CASC)).any() else None,
                                         "one": float(np.mean(own[fin & (lm == C.ONE)])) if (fin & (lm == C.ONE)).any() else None}
        res["arms"][cell] = arms
        c = res["cells"][cell]
        C.log(f"[run] CASC2 {cell}: D {c['D']:+.4f} t {c['t']:+.2f} ({c['lo']:.3f}/{c['hi']:.3f}) n {c['n_a']}/{c['n_b']}; hedged {arms['hR72']['D']:+.4f} t {arms['hR72']['t']:+.2f}")
    res["verdicts"] = C.seg_verdicts(res["cells"]["IS"], res["cells"]["HO"])
    res["decisive_p"] = res["cells"]["IS"]["p_lo"]
    res["p_contra"] = res["cells"]["IS"]["p_hi"]
    return res


def main() -> dict:
    C.gate()
    pn = C.load("premise_nulls.json")
    res = {"MEC-DRVHEDGE-BY": drvhedge(pn), "MEC-CASC2-BN": casc2(pn)}
    C.save("res.json", res)
    C.log({k: v["verdicts"] for k, v in res.items()})
    return res


if __name__ == "__main__":
    main()
