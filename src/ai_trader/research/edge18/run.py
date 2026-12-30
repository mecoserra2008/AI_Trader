"""EDGE18 run: MNT-WICKFADE-BTC as registered (refuses without the premise's all_pass and unchanged pins, RB-1).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name edge18 --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.edge18.run

Registered: k 4, 1-tick limit beyond the stop, 1-tick trade-through fill, exit at the close of fill bar + 3 as taker, maker
2.0 / taker 5.5 bp; mean net per fill per era, day-cluster bootstrap lb90 / ub90 (fade.era_test). Arms (own labels, no
verdict weight): exits at the fill bar's close / +5 / +30 min; long / short; touch fills (no trade-through); k 2.5; gross
(no fees: the break-even round-trip fee). Holm over the programme's one tested id; Sidak at origin's ledger N (the family
of 'adverse_selection' and PROGRAM).
"""

from __future__ import annotations

import numpy as np

from ai_trader.research.edge18 import common as C
from ai_trader.research.edge18 import fade as F


def _cells(u: dict, Cl: np.ndarray, h: int, maker: float = C.MAKER_BP, taker: float = C.TAKER_BP, side: int | None = None, seed: int = C.SEED) -> dict:
    out = {}
    for e in C.SEGS:
        m = (u["era"] == e) & u["has_fill"]
        if side is not None:
            m = m & (u["side"] == side)
        y = F.pnl_bp(Cl, u["fbar"][m], u["lim"][m], u["side"][m], h, maker, taker)
        out[e] = F.era_test(y, u["day"][m], seed=seed)
    return out


def main() -> dict:
    from ai_trader.research.edge18 import premise as PR

    pr = C.gate()
    table = pr["pins"]["tick_table_ms"]
    D = PR.load_all()
    g, org = D["g"], D["org"]
    logs = (np.log(g["H"]), np.log(g["L"]), np.log(g["Cl"]))
    lC = logs[2]
    u4 = F.design(g, org, table, C.K, logs)
    cnt = {e: int(((u4["era"] == e) & u4["has_fill"]).sum()) for e in C.SEGS}
    if any(cnt[e] != pr["counts"][e]["fills"] for e in C.SEGS):
        raise SystemExit(f"EDGE18: fills differ from the premise counts {cnt} (RB-1)")
    prim = _cells(u4, lC, C.OUT_BAR)
    for e in C.SEGS:
        C.log(f"primary {e}: n {prim[e]['n']} mean {prim[e].get('mean_bp'):+.3f} bp lb90 {prim[e].get('lb90'):+.3f} ub90 {prim[e].get('ub90'):+.3f} -> {prim[e]['verdict']}")
    arms = {f"exit_h{h}": _cells(u4, lC, h) for h in C.OUT_ARMS}
    arms["gross_h3"] = _cells(u4, lC, C.OUT_BAR, 0.0, 0.0)
    arms["long_h3"] = _cells(u4, lC, C.OUT_BAR, side=1)
    arms["short_h3"] = _cells(u4, lC, C.OUT_BAR, side=-1)
    ut = F.design(g, org, table, C.K, logs, through_ticks=0)
    arms["touch_fill_h3"] = _cells(ut, lC, C.OUT_BAR)
    u25 = F.design(g, org, table, C.K_ARM, logs)
    arms["k25_h3"] = _cells(u25, lC, C.OUT_BAR)
    for k, v in arms.items():
        C.log(f"arm {k}: " + " / ".join(f"{e} {v[e].get('mean_bp', float('nan')):+.2f}" for e in C.SEGS))
    vs = {e: prim[e]["verdict"] for e in C.SEGS}
    li = C.era_verdicts(vs)
    p_is = max(prim[e].get("p_boot") or 1.0 for e in C.IS_ERAS)
    p_ho = prim["HO"].get("p_boot")
    fam = C.ledger_family(C.FAMILY["MNT-WICKFADE-BTC"])
    n_fam, n_prog = C.n_trials(fam), C.n_trials("PROGRAM")
    out = {"primary": prim, "arms": arms,
           "verdict": {"llm_in_sample": li, "era_verdicts": {e: vs[e] for e in C.IS_ERAS}, "clean_holdout": vs["HO"], "decisive_p_IS": p_is, "p_HO": p_ho,
                       "strict_both_support": li == "supports" and vs["HO"] == "supports"},
           "multiplicity": {"ledger_family": fam, "n_family": n_fam, "n_PROGRAM": n_prog, "holm_programme": {"IS": p_is, "HO": p_ho},
                            "sidak_family": {"IS": C.sidak(p_is, n_fam), "HO": C.sidak(p_ho, n_fam)},
                            "sidak_PROGRAM": {"IS": C.sidak(p_is, n_prog), "HO": C.sidak(p_ho, n_prog)}},
           "tier3a": bool(li == "supports" and vs["HO"] == "supports")}
    C.save("res.json", out)
    C.log("verdict", out["verdict"], out["multiplicity"])
    return out


if __name__ == "__main__":
    main()
