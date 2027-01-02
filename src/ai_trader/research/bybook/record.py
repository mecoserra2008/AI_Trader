"""BYBOOK bookkeeping (added after the run; not frozen): labelled post hoc diagnostics (no verdict weight), multiplicity, the result
rows via hypotheses.record and the diary entries (captured for the commit on origin's blobs).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bybook.record posthoc | record
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

from ai_trader.research.bystream import common as BS

from . import common as C


def posthoc() -> dict:
    """LABELLED POST HOC (chosen after the run; no verdict weight): (1) rho without the 5 days with most same-cluster joint
    stops (pbar recomputed on the same subset from 200 persistent relabels); (2) the co-EXIT ratio (both trades closed, any exit
    type, exits within 24 h) against its own pbar - how much of rho is exit timing rather than stops; (3) per calendar half-year
    rho (own pbar each)."""
    from ai_trader.research.clusrisk import common as CR
    from ai_trader.research.clusx import frozen as FZ

    S = BS.read_stream()
    rows = FZ._rows("by1h")
    PF = C.pair_frame(S, rows)
    J = CR.joint_stop(S["why"], S["exit_i"], PF["a"], PF["b"], C.WIN_H)
    closed = S["exit_i"] < C.INF
    xa, xb = S["exit_i"][PF["a"]], S["exit_i"][PF["b"]]
    Jx = closed[PF["a"]] & closed[PF["b"]] & (np.abs(np.where(closed[PF["a"]] & closed[PF["b"]], xa - xb, 0)) <= int(C.WIN_H * C.H1))
    day = C.pair_day_arr(S, PF)
    T = PF["T"][C.PART]
    rng = np.random.default_rng(C.SEED + 800)
    res = {}

    def rho_on(idx, JJ, n_rel=200):
        _, s = C.same_in(T, PF, idx)
        dx = dn = 0.0
        for _ in range(n_rel):
            _, s2 = C.same_in(C.placebo(T, rng, "persistent"), PF, idx)
            dx += float((JJ[idx] & s2).sum())
            dn += float(s2.sum())
        pb = dx / dn if dn else float("nan")
        r_, n_, x_ = CR.ratio(JJ[idx], s, pb)
        return {"rho": r_, "n": n_, "x": x_, "pbar": pb}

    for seg in C.SEGS:
        base = np.flatnonzero((PF["seg"] == seg) & PF["same"])
        el, s = C.same_in(T, PF, base)
        idx = base[el]
        ss = s[el]
        u, cnt = np.unique(day[idx][J[idx] & ss], return_counts=True)
        top = set(u[np.argsort(-cnt)[:5]].tolist())
        keep = idx[~np.isin(day[idx], list(top))]
        out = {"without_top5_days": rho_on(keep, J), "co_exit_any_type": rho_on(idx, Jx)}
        if seg == "IS":
            for lo, hi, name in ((C.ms(2025, 1, 1), C.ms(2025, 7, 1), "2025H1"), (C.ms(2025, 7, 1), C.ms(2026, 1, 1), "2025H2"),
                                 (C.ms(2026, 1, 1), C.ms(2026, 7, 1), "2026H1")):
                sub = idx[(PF["t"][idx] >= lo) & (PF["t"][idx] < hi)]
                out[f"half_{name}"] = rho_on(sub, J, 100)
        res[seg] = out
        C.log(f"[posthoc] {seg}: {out}")
    C.save("posthoc.json", res)
    return res


def _ledger_counts() -> dict:
    from ai_trader.research import ledger as L

    root = Path(tempfile.gettempdir()) / "bybook_ledger_root"
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml", "research/ledger/forward_reads.yaml",
                "scripts/ops/desk_start.sh"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(BS.origin_text(rel), encoding="utf-8", newline="\n")
    return {"family": L.family_of("DESKAUD", root=root), "FORECAST": L.n_trials("FORECAST", as_of="2027-01-02", root=root),
            "PROGRAM": L.n_trials("PROGRAM", as_of="2027-01-02", root=root)}


def record() -> list[dict]:
    from ai_trader.research.cryeq import common as CQ

    cap = C.CAP
    r = C.load("res.json")
    pr = C.load("premise.json")
    ph = C.load("posthoc.json")
    lc = _ledger_counts()
    mec, ref = r["MEC-CLUS-JOINTSTOP-BY"], r["MEC-REFUSED-BY"]
    ps = {"MEC-CLUS-JOINTSTOP-BY": mec["decisive_p"], "MEC-REFUSED-BY": ref["decisive_p"]}
    hm = CQ.holm(ps)
    sd = {k: {"FORECAST": CQ.sidak(p, lc["FORECAST"]), "PROGRAM": CQ.sidak(p, lc["PROGRAM"])} for k, p in ps.items()}
    rows = []
    rows.append(BS.record("D-BYBOOK-P", "pooled", "inconclusive", {"result": "descriptive", "descriptive": True, "checks": pr["checks"], "all_pass": pr["all_pass"],
                                                                  "registered_lines": pr["registered"], "power": pr["power"], "premise_commit": "0335eb7"},
                          note="D-BYBOOK-P 8 / 8 checks; lines widest over placebo structures (MEC) and over permutation / replay t worlds (REFUSED); two ideation-era rules fixed before registration (21ee4b3).",
                          data="data/research/bybook/premise.json", programme=C.PROGRAMME, version=C.VERSION, cap_dir=cap))
    for seg in C.SEGS:
        c = mec["cells"][seg]
        m = {"rho": c["rho"], "n_same": c["n_same"], "joint_stops_same": c["joint_stops_same"], "p_same": c["p_same"], "pbar": c["pbar"], "hi": c["hi"], "lo": c["lo"],
             "lb_cal": c.get("lb_cal"), "ub_cal": c.get("ub_cal"), "p_hi": c.get("p_hi"), "p_lo": c.get("p_lo"), "pass": c["pass"], "contra": c["contra"],
             "decisive_p": mec["decisive_p"], "holm": hm["MEC-CLUS-JOINTSTOP-BY"], "sidak": sd["MEC-CLUS-JOINTSTOP-BY"], "n_trials": lc, "arms": mec["arms"][seg],
             "posthoc_labelled": ph[seg], "prior": 0.26, "family": "DESKAUD", "tier3a": False, "monte_carlo_floor": 1 / 1001}
        rows.append(BS.record("MEC-CLUS-JOINTSTOP-BY", C.SEG_NAME[seg], mec["verdicts"][C.SEG_NAME[seg]], m,
                              note=f"{seg}: rho {c['rho']:.3f} on {c['n_same']} same-'unlab'-cluster pairs ({c['joint_stops_same']} joint stops; P(J|same) {c['p_same']:.4f} vs pbar {c['pbar']:.4f}); "
                                   f"lines hi {c['hi']:.3f} / lo {c['lo']:.3f}; p_hi {c.get('p_hi'):.4f}",
                              data="data/research/bybook/res.json", programme=C.PROGRAMME, version=C.VERSION, cap_dir=cap))
    for seg in C.SEGS:
        c = ref["cells"][seg]
        m = {k: c.get(k) for k in ("D", "se", "nF", "nA", "G", "mF", "mA", "t_ni", "t0", "hi_t", "lo_t", "lb_ni", "p_ni", "p_contra", "pass", "contra",
                                   "median_R_F", "median_R_A", "share_pos_F", "share_pos_A", "replay_mean_D", "replay_q05_q95_D")}
        m.update({"decisive_p": ref["decisive_p"], "holm": hm["MEC-REFUSED-BY"], "sidak": sd["MEC-REFUSED-BY"], "n_trials": lc,
                  "arms": {k: (v[seg] if isinstance(v, dict) and seg in v else v) for k, v in ref["arms"].items()}, "prior": 0.26, "family": "DESKAUD", "tier3a": False})
        rows.append(BS.record("MEC-REFUSED-BY", C.SEG_NAME[seg], ref["verdicts"][C.SEG_NAME[seg]], m,
                              note=f"{seg}: D = mean R(refused) - mean R(admitted) = {c['mF']:+.3f} - {c['mA']:+.3f} = {c['D']:+.3f} R (nF {c['nF']}, nA {c['nA']}), se {c['se']:.3f}; "
                                   f"t_NI {c['t_ni']:+.2f} vs hi_t {c['hi_t']:.2f}; t0 {c['t0']:+.2f} vs lo_t {c['lo_t']:.2f}",
                              data="data/research/bybook/res.json", programme=C.PROGRAMME, version=C.VERSION, cap_dir=cap))
    C.save("multiplicity.json", {"decisive_p": ps, "holm": hm, "sidak": sd, "n_trials": lc})
    C.log({"holm": hm, "sidak": sd, "n_trials": lc})
    return rows


if __name__ == "__main__":
    for part in sys.argv[1:] or ["posthoc", "record"]:
        {"posthoc": posthoc, "record": record}[part]()
