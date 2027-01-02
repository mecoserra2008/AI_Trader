"""CLUSBR run (frozen at the premise commit): the registered statistics of MEC-CLUSBR-BY and OVL-CLUSBR-BOOK-BY on BYSTREAM's
frozen stream, read against the premise's stored null t samples, plus the arms (no verdict weight).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusbr.run

Refuses to start unless bystream.common.gate() and the CLUSBR premise gate pass (RB-1; features.npz and input shas unchanged).
Writes data/research/clusbr/res.json.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import premise as P


def _plain(y, f, a, blk) -> dict:
    st = C.diff(y, f, a, blk)
    if f.sum() >= 2 and a.sum() >= 2:
        st.update({"medF": float(np.median(y[f])), "medA": float(np.median(y[a])), "posF": float(np.mean(y[f] > 0)), "posA": float(np.mean(y[a] > 0))})
    return st


def _slope(y, x, blk) -> dict:
    """OLS slope of y on x with a CR1 se over blocks (nominal; arm)."""
    if len(y) < 10:
        return {"n": int(len(y))}
    X = np.c_[np.ones(len(y)), x]
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    e = y - X @ b
    u, inv = np.unique(blk, return_inverse=True)
    G = len(u)
    sc = np.zeros((G, 2))
    np.add.at(sc, inv, X * e[:, None])
    V = XtX @ (sc.T @ sc) @ XtX * G / max(G - 1, 1)
    return {"slope": float(b[1]), "se": float(np.sqrt(V[1, 1])), "t": float(b[1] / np.sqrt(V[1, 1])), "n": int(len(y))}


def mec(S: dict, Fe: dict, pr: dict) -> dict:
    from ai_trader.research.specliq import common as SQ

    tn = C.load("premise_nulls_t.json")
    dz = C.design(S)
    f0, a0 = C.groups({"B": Fe["B"], "qual": Fe["qual"]})
    side = S["side"]
    out = {"cells": {}, "cells_hR_arm": {}, "arms": {}}
    for sg in C.SEG_LIST:
        u = (dz["seg"] == sg) & dz["closed"] & np.isfinite(S["R"])
        blk = dz["blk"]
        for key, y, lines in (("cells", S["R"], pr["registered"]["mec_lines"][sg]), ("cells_hR_arm", Fe["hR"], pr["registered"]["mec_lines_hR_arm"][sg])):
            uu = u & np.isfinite(y)
            st = C.diff(y, f0 & uu, a0 & uu, blk)
            c = SQ.t_cell(st["D"], st["se"], lines, {k: np.asarray(v, float) for k, v in tn[sg]["R" if key == "cells" else "hR"].items()})
            c.update({k: st[k] for k in ("nF", "nA", "mF", "mA", "G")})
            out[key][sg] = c
        R, hR, B, q = S["R"], Fe["hR"], Fe["B"], Fe["qual"] & u
        a = {}
        a["hR"] = _plain(hR, f0 & u, a0 & u, blk)
        a["B_continuous_slope_R"] = _slope(R[q], B[q], blk[q])
        a["B_continuous_slope_hR"] = _slope(hR[q], B[q], blk[q])
        bins = np.digitize(B, [0.25, 0.5, 0.75])
        a["mean_R_by_B_quartile_bin"] = {str(k): {"n": int((q & (bins == k)).sum()), "R": float(R[q & (bins == k)].mean()) if (q & (bins == k)).any() else None,
                                                   "hR": float(hR[q & (bins == k)].mean()) if (q & (bins == k)).any() else None} for k in range(4)}
        a["extreme_B_ge_075_vs_le_025"] = _plain(R, q & (B >= 0.75), q & (B <= 0.25), blk)
        big = Fe["size"] >= 20
        a["giant_cluster_ge20"] = _plain(R, f0 & u & big, a0 & u & big, blk)
        a["small_clusters_3_19"] = _plain(R, f0 & u & ~big, a0 & u & ~big, blk)
        a["giant_cluster_ge20_hR"] = _plain(hR, f0 & u & big, a0 & u & big, blk)
        a["small_clusters_3_19_hR"] = _plain(hR, f0 & u & ~big, a0 & u & ~big, blk)
        a["shorts_only"] = _plain(R, f0 & u & (side < 0), a0 & u & (side < 0), blk)
        a["longs_only"] = _plain(R, f0 & u & (side > 0), a0 & u & (side > 0), blk)
        a["shorts_only_hR"] = _plain(hR, f0 & u & (side < 0), a0 & u & (side < 0), blk)
        a["longs_only_hR"] = _plain(hR, f0 & u & (side > 0), a0 & u & (side > 0), blk)
        fa, aa = C.groups({"B": Fe["B_all"], "qual": Fe["qual_all"]})
        a["all_partition_labelled_included"] = _plain(R, fa & u, aa & u, blk)
        a["all_partition_hR"] = _plain(hR, fa & u, aa & u, blk)
        sq_ = Fe["SB_qual"] & u
        a["signal_breadth_any_vs_none"] = _plain(R, sq_ & (Fe["SB"] > 0), sq_ & (Fe["SB"] == 0), blk)
        med = float(np.nanmedian(Fe["SB"][Fe["SB_qual"] & (dz["seg"] == "IS") & dz["closed"]]))
        a["signal_breadth_median_split"] = {"median_IS": med, **_plain(R, sq_ & (Fe["SB"] >= med), sq_ & (Fe["SB"] < med), blk)}
        a["unqualified_mean_R"] = {"n": int((u & ~Fe["qual"]).sum()), "R": float(R[u & ~Fe["qual"]].mean())}
        out["arms"][sg] = a
        C.log(f"[run] {sg}: MEC {out['cells'][sg]}; hR arm {out['cells_hR_arm'][sg]}")
    out["verdicts"] = SQ.seg_verdicts(out["cells"])
    out["verdicts_hR_arm"] = SQ.seg_verdicts(out["cells_hR_arm"])
    out["decisive_p"] = out["cells"]["IS"]["p_hi"]
    out["p_contra"] = out["cells"]["IS"]["p_lo"]
    return out


def book(S: dict, Fe: dict, pr: dict) -> dict:
    from ai_trader.research.specliq import common as SQ

    SQ.book_setup(S)
    tn = C.load("premise_book_t.json")
    pb = C.load("premise_book.json")
    rs = C.rsig(S)
    sym = np.unique(S["symbol"], return_inverse=True)[1]
    rk = C.breadth_rank(Fe["B"], Fe["qual"], sym)
    grids = {sg: SQ.seg_days(S, sg) for sg in C.SEG_LIST}
    e = S["entry_ms"]
    out = {"cells": {}, "arms": {}}
    for slots in (C.SLOTS, *C.SLOT_ARMS):
        base = C.real_base(S, slots, rs, grids)
        bd = C.book_diff(S, rk, slots, rs, grids, base)
        for sg in C.SEG_LIST:
            lo, hi = C.SEGS[sg]
            st = SQ.book_t(bd[sg]["dd"])
            a1 = [i for i in bd["adm1"] if lo <= e[i] < hi]
            a0 = [i for i in bd["adm0"] if lo <= e[i] < hi]
            extra = {"R_per_day_breadth": float(bd[sg]["r1"].mean()), "R_per_day_firstcome": float(bd[sg]["r0"].mean()), "days": int(len(bd[sg]["dd"])),
                     "n_breadth": len(a1), "n_firstcome": len(a0), "mean_R_breadth": float(np.mean(rs[a1])) if a1 else None,
                     "mean_R_firstcome": float(np.mean(rs[a0])) if a0 else None}
            if slots == C.SLOTS:
                c = SQ.t_cell(st["D"], st["se"], pr["registered"]["book_lines"][sg], {k: np.asarray(v, float) for k, v in tn[sg].items()})
                c.update(extra)
                out["cells"][sg] = c
            else:
                out["arms"].setdefault(f"slots_{slots}", {})[sg] = {**st, **extra, "lines_nominal": pb["arms"][str(slots)]["lines"][sg]}
        C.log(f"[run] book {slots}: {out['cells'] if slots == C.SLOTS else out['arms'][f'slots_{slots}']}")
    out["verdicts"] = SQ.seg_verdicts(out["cells"])
    out["decisive_p"] = out["cells"]["IS"]["p_hi"]
    out["p_contra"] = out["cells"]["IS"]["p_lo"]
    return out


def main(S: dict | None = None) -> dict:
    from ai_trader.research.bystream import common as BS

    pr = C.gate()
    S = S if S is not None else BS.read_stream()
    Fe = P._feat()
    out = {"MEC-CLUSBR-BY": mec(S, Fe, pr), "OVL-CLUSBR-BOOK-BY": book(S, Fe, pr), "stream_sha256": pr["stream_sha256"]}
    C.save("res.json", out)
    C.log({k: v["verdicts"] for k, v in out.items() if isinstance(v, dict) and "verdicts" in v})
    return out


if __name__ == "__main__":
    main()
