"""TFFNQ bookkeeping (added after the registration ea77eea; not frozen): result rows via hypotheses.record (the registry read
from origin) and the labelled post hoc diagnostics. Reads the run's outputs; computes no new verdict statistic.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 \
        --name tffnq -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tffnq.record <registered> <premise>

D-TFFNQ-P: one pooled descriptive row (verdict inconclusive as a placeholder; metrics.descriptive true). MEC-TFF-AMTIE: one
llm_in_sample and one clean_holdout row. POST HOC (labelled, no weight): P4 with only the 2024-09-17 step out, P2 with only the
2021-11-02 step out, the levels-versus-changes contrast.
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np

from . import common as C
from . import data as D
from . import stats as S

HID = "MEC-TFF-AMTIE"


def _slim(c: dict) -> dict:
    return {k: c.get(k) for k in ("n", "b", "se", "t", "lag", "corr", "spearman", "pass", "contra") if k in c}


def posthoc() -> dict:
    t = D.tff_weekly()
    p = D.panel(t=t)
    I = D.segments(p)["IS"]
    out = {}
    for name, per, step in (("P4_without_2024_09_17", "P4", date(2024, 9, 17)), ("P2_without_2021_11_02", "P2", date(2021, 11, 2))):
        sub = I[I.seg == per]
        keep = ~D.spans_step(sub, [step])
        out[name] = _slim(S.hac_cell(sub.x.to_numpy(float)[keep], sub.y.to_numpy(float)[keep]))
        out[name.replace("without", "only")] = {"n": int((~keep).sum()), "x_mean": float(sub.x[~keep].mean()), "y_mean": float(sub.y[~keep].mean())}
    out["label"] = "post hoc (chosen after the run's cells were seen); no verdict weight"
    C.save("post_hoc.json", out)
    return out


def rows(reg: str, prem: str) -> None:
    pr = C.load("premise.json")
    a, b, c = (C.load(f"premise_{k}.json") for k in "abc")
    r = C.load("res.json")
    M = C.load("res_multiplicity.json")
    ph = C.load("post_hoc.json")
    reg_o = C.origin_registry()
    C.record("D-TFFNQ-P", "pooled", "inconclusive",
             {"registered": reg, "premise_commit": prem, "descriptive": True, "result": "descriptive", "family": "DESKAUD",
              "checks": pr["checks"], "all_pass": pr["all_pass"], "tff_used": a["tff_btc"]["used"], "pairs": a["pairs"]["by_period"],
              "x_concentration": a["x_concentration"], "rb1": {"dtffbtc_counts_exact": b["dtffbtc_counts_exact"],
                                                              "cotr_is_fit": b["cotr_is_fit"]["exact"], "basis_cells": b["basis_cells"]["exact"],
                                                              "btcnq2_qa": b["btcnq2_qa"]["exact"]},
              "lines": pr["lines"], "lines_later": pr["lines_later"], "power": pr["power"], "power_later": pr["power_later"],
              "size_registered": c["primary"]["size_registered"]},
             note="D-TFFNQ-P descriptive: 15 / 15 checks; no data gap (NQ / ES TFF on disk); RB-1 exact (D-TFF-BTC counts, OSA-COTR-BTC IS "
                  "fit, MEC-TFFBTC-BASIS cells, BTCNQ2 QA); two positioning steps carry 73 % of x's IS sum of squares; bare HAC rule "
                  "7.8-10.8 % pooled false passes -> surrogate lines (descriptive placeholder verdict)",
             data="data/raw/cftc/gpe5-46if.parquet; data/research/cotx/raw BTC_F / NQ_F / ES_F", registry=reg_o)
    cl, V, L = r["cells"], r["verdict"], r["lines"]
    arms = r["arms"]
    common = {"registered": reg, "premise_commit": prem, "family": C.FAMILY, "ledger_family": pr["family"]["ledger_family"],
              "n_trials": M["n_trials"], "holm_programme": M["holm_programme"][HID], "sidak_family": M["sidak_family"][HID],
              "sidak_program": M["sidak_program"][HID], "lines": L, "prior": C.PRIOR[HID], "tier3a": False, "tier3a_eligible": False}
    po, so, ho = cl["pooled"], cl["steps_out"], cl["HO"]
    C.record(HID, "llm_in_sample", V["llm_in_sample"],
             common | {"cells": {k: _slim(cl[k]) for k in ("pooled", *C.PERIODS, "steps_out")}, "decisive_p": r["p_decisive_IS"],
                       "arms": {k: ({s: _slim(x) for s, x in v.items()} if isinstance(v, dict) and "pooled" in v else v) for k, v in arms.items()},
                       "post_hoc": ph},
             note=(f"IS {V['llm_in_sample']}: pooled b {po['b']:+.3f} (HAC t {po['t']:.2f}; pass > {L['pooled']['pass']:.3f}, contra < "
                   f"{L['pooled']['contra']:.3f}) on {po['n']} changes; periods P1 {cl['P1']['b']:+.3f} ({cl['P1']['t']:.2f}), P2 "
                   f"{cl['P2']['b']:+.3f} ({cl['P2']['t']:.2f}), P3 {cl['P3']['b']:+.3f} ({cl['P3']['t']:.2f}), P4 {cl['P4']['b']:+.3f} "
                   f"({cl['P4']['t']:.2f}; line {L['P4']['contra']:.3f}), none contradicts; steps out {so['b']:+.3f} ({so['t']:.2f}); "
                   f"levels corr {arms['levels']['levels_slope_beta_on_A']['corr']:+.2f} vs changes {po['corr']:+.2f} (trend trap); calibrated "
                   f"p {r['p_decisive_IS']:.3f}, Holm {M['holm_programme'][HID]:.3f}, Sidak 1.0 / 1.0"),
             data="data/raw/cftc/gpe5-46if.parquet (133741); data/research/cotx/raw BTC_F / NQ_F", registry=reg_o)
    C.record(HID, "clean_holdout", V["clean_holdout"],
             common | {"cells": {"HO": _slim(ho)}, "decisive_p_HO": r["p_decisive_HO"], "ho_window": r["ho_window"],
                       "ho_changes_starting_in_is": a["pairs"]["ho_pairs_with_prev_in_is"], "later_read": "MEC-TFF-AMTIE-L"},
             note=(f"HO {V['clean_holdout']}: b {ho['b']:+.3f} (HAC t {ho['t']:.2f}; lines {L['HO']['pass']:.3f} / {L['HO']['contra']:.3f}) "
                   f"on {ho['n']} changes known {r['ho_window'][0]} .. {r['ho_window'][1]} ({a['pairs']['ho_pairs_with_prev_in_is']} start from an "
                   f"IS report); premise HO power 0.04 at rho 0.3; the 2027 read MEC-TFF-AMTIE-L decides out of sample"),
             data="data/raw/cftc/gpe5-46if.parquet (133741); data/research/cotx/raw BTC_F / NQ_F", registry=reg_o)


def main(argv: list[str]) -> int:
    reg, prem = (argv + ["", ""])[:2]
    C.log("post hoc", posthoc())
    rows(reg, prem)
    C.log("recorded", np.nan)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
