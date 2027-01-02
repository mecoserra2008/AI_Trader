"""SPECLIQ run (frozen at the premise commit): the registered statistics of MEC-SPECA-LIQ-BY, MEC-SPECA-SIDE-BY and
OVL-SPECA-LIQBOOK-BY on BYSTREAM's frozen stream, read against the premise's stored null t samples, plus the arms (no verdict
weight).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.specliq.run

Refuses to start unless bystream.common.gate() and the SPECLIQ premise gate pass (RB-1; features.npz sha unchanged). Writes
data/research/specliq/res.json.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import premise as P


def _strat(y: np.ndarray, f: np.ndarray, a: np.ndarray, blk: np.ndarray) -> float | None:
    """Within-block (stratified) difference: sum_g w_g (mean_F,g - mean_A,g) / sum w_g, w_g = n_F n_A / (n_F + n_A)."""
    num = den = 0.0
    for g in np.unique(blk[f | a]):
        fi, ai = f & (blk == g), a & (blk == g)
        nf, na = int(fi.sum()), int(ai.sum())
        if nf and na:
            w = nf * na / (nf + na)
            num += w * (y[fi].mean() - y[ai].mean())
            den += w
    return num / den if den else None


def _cell(y, f, a, blk, thr, tn) -> dict:
    B, G = C.onehot(blk)
    D, se, t = C.wdiff(y, f[None, :], a[None, :], None, B)
    c = C.t_cell(float(D[0]), float(se[0]), thr, {k: np.asarray(v, float) for k, v in tn.items()})
    c.update({"nF": int(f.sum()), "nA": int(a.sum()), "mF": float(y[f].mean()), "mA": float(y[a].mean()), "G": int(G)})
    return c


def _plain(y, f, a, blk) -> dict:
    if f.sum() < 2 or a.sum() < 2:
        return {"nF": int(f.sum()), "nA": int(a.sum())}
    B, _ = C.onehot(blk)
    D, se, t = C.wdiff(y, f[None, :], a[None, :], None, B)
    return {"D": float(D[0]), "se": float(se[0]), "t": float(t[0]), "nF": int(f.sum()), "nA": int(a.sum()), "mF": float(y[f].mean()), "mA": float(y[a].mean())}


def liq_side(S: dict, F: dict, pr: dict) -> tuple[dict, dict]:
    tn = C.load("premise_nulls_t.json")
    liq, side = {"cells": {}, "arms": {}}, {"cells": {}, "arms": {}}
    for sg in C.SEG_LIST:
        dz = P._design(S, F, sg)
        # ---- LIQ
        u = P._liq_used(S, F, dz)
        ix = np.flatnonzero(u)
        lab, y, blk = F["lab"][ix], S["R"][ix], dz["blk"][ix]
        liq["cells"][sg] = _cell(y, lab == 2, lab == 0, blk, pr["registered"]["liq_lines"][sg], tn[sg]["LIQ"])
        a = {}
        X = np.c_[np.ones(len(ix)), lab.astype(float)]
        a["slope_R_per_tercile_step_ols"] = float(np.linalg.lstsq(X, y, rcond=None)[0][1])
        a["mean_R_by_tercile"] = {str(t): float(y[lab == t].mean()) for t in (0, 1, 2)}
        a["gross_R"] = _plain(F["gR"][ix], lab == 2, lab == 0, blk)
        a["within_block_D"] = _strat(y, lab == 2, lab == 0, blk)
        lc = F["lab_cap"][ix]
        a["cap595_cross_section"] = _plain(y, lc == 2, lc == 0, blk)
        q = F["qv_prev"][ix]
        ok = np.isfinite(q)
        qt = np.full(len(ix), -1)
        if ok.sum() >= 30:
            c1, c2 = np.nanpercentile(q[ok], [100 / 3, 200 / 3])
            qt = np.where(~ok, -1, np.where(q < c1, 0, np.where(q < c2, 1, 2)))
        a["entry_hour_qv_terciles"] = _plain(y, qt == 2, qt == 0, blk)
        yg = F["young"][ix]
        a["young_only"] = _plain(y, (lab == 2) & yg, (lab == 0) & yg, blk)
        a["old_only"] = _plain(y, (lab == 2) & ~yg, (lab == 0) & ~yg, blk)
        a["share_pos_by_tercile"] = {str(t): float(np.mean(y[lab == t] > 0)) for t in (0, 1, 2)}
        a["median_R_by_tercile"] = {str(t): float(np.median(y[lab == t])) for t in (0, 1, 2)}
        liq["arms"][sg] = a
        # ---- SIDE
        u2 = P._side_used(S, F, dz)
        ix2 = np.flatnonzero(u2)
        sd, h, R2, blk2, wk2 = S["side"][ix2], F["hR"][ix2], S["R"][ix2], dz["blk"][ix2], dz["wk"][ix2]
        side["cells"][sg] = _cell(h, sd == -1, sd == 1, blk2, pr["registered"]["side_lines"][sg], tn[sg]["SIDE"])
        b = {}
        b["raw_net_R"] = _plain(R2, sd == -1, sd == 1, blk2)
        b["within_week_D_hR"] = _strat(h, sd == -1, sd == 1, wk2)
        b["within_block_D_hR"] = _strat(h, sd == -1, sd == 1, blk2)
        yg = F["young"][ix2]
        b["young_only_hR"] = _plain(h, (sd == -1) & yg, (sd == 1) & yg, blk2)
        b["old_only_hR"] = _plain(h, (sd == -1) & ~yg, (sd == 1) & ~yg, blk2)
        lab2 = F["lab"][ix2]
        b["by_tercile_hR"] = {str(t): _plain(h, (sd == -1) & (lab2 == t), (sd == 1) & (lab2 == t), blk2) for t in (0, 1, 2)}
        b["by_tercile_raw_R"] = {str(t): _plain(R2, (sd == -1) & (lab2 == t), (sd == 1) & (lab2 == t), blk2) for t in (0, 1, 2)}
        b["median_hR"] = {"short": float(np.median(h[sd == -1])), "long": float(np.median(h[sd == 1]))}
        side["arms"][sg] = b
        C.log(f"[run] {sg}: LIQ {liq['cells'][sg]}; SIDE {side['cells'][sg]}")
    liq["verdicts"] = C.seg_verdicts(liq["cells"])
    side["verdicts"] = C.seg_verdicts(side["cells"])
    for d in (liq, side):
        d["decisive_p"] = d["cells"]["IS"]["p_hi"]
        d["p_contra"] = d["cells"]["IS"]["p_lo"]
    return liq, side


def book(S: dict, F: dict, pr: dict) -> dict:
    from ai_trader.research.bybook import common as BB

    C.book_setup(S)
    tn = C.load("premise_book_t.json")
    pb = C.load("premise_book.json")
    rs = np.nan_to_num(P._rsig(S))
    cd = BB.candidates(S)
    lab = F["lab"].astype(np.int64)
    out = {"cells": {}, "arms": {}}
    for slots in (C.SLOTS, *C.SLOT_ARMS):
        b0 = BB.run_book(cd, slots)["admitted"]
        sc = C.sub_cd(cd, lab[cd["idx"]] == 2)
        b1 = BB.run_book(sc, slots)["admitted"]
        for sg in C.SEG_LIST:
            grid = C.seg_days(S, sg)
            dd = C.book_days(sc, b1, rs, *grid) - C.book_days(cd, b0, rs, *grid)
            st = C.book_t(dd)
            r1 = C.book_days(sc, b1, rs, *grid)
            r0 = C.book_days(cd, b0, rs, *grid)
            extra = {"R_per_day_floor": float(r1.mean()), "R_per_day_unrestricted": float(r0.mean()), "days": int(len(dd)),
                     "n_floor": int(sum(1 for i in sc["idx"][b1] if C.SEGS[sg][0] <= C.BOOK_E0[i] < C.SEGS[sg][1])),
                     "n_unrestricted": int(sum(1 for i in cd["idx"][b0] if C.SEGS[sg][0] <= C.BOOK_E0[i] < C.SEGS[sg][1]))}
            if slots == C.SLOTS:
                c = C.t_cell(st["D"], st["se"], pr["registered"]["book_lines"][sg], {k: np.asarray(v, float) for k, v in tn[sg].items()})
                c.update(extra)
                out["cells"][sg] = c
            else:
                out["arms"].setdefault(f"slots_{slots}", {})[sg] = {**st, **extra, "lines_nominal": pb["arms"][str(slots)]["lines"][sg]}
        C.log(f"[run] book {slots}: {out['cells'] if slots == C.SLOTS else out['arms'][f'slots_{slots}']}")
    out["verdicts"] = C.seg_verdicts(out["cells"])
    out["decisive_p"] = out["cells"]["IS"]["p_hi"]
    out["p_contra"] = out["cells"]["IS"]["p_lo"]
    return out


def main() -> dict:
    from ai_trader.research.bystream import common as BS

    pr = C.gate()
    S = BS.read_stream()
    F = P._feat()
    liq, side = liq_side(S, F, pr)
    out = {"MEC-SPECA-LIQ-BY": liq, "MEC-SPECA-SIDE-BY": side, "OVL-SPECA-LIQBOOK-BY": book(S, F, pr), "stream_sha256": pr["stream_sha256"]}
    C.save("res.json", out)
    C.log({k: v["verdicts"] for k, v in out.items() if isinstance(v, dict) and "verdicts" in v})
    return out


if __name__ == "__main__":
    main()
