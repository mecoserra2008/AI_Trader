"""IX: verdicts (Holm within family per segment, registered rules) and result rows -> research/hypotheses_results.jsonl.

    uv run python -m ai_trader.research.ix.record [--dry]
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ai_trader.research.ix import common as C


def _j(name: str) -> dict:
    return json.loads((C.OUTD / f"{name}.json").read_text(encoding="utf-8"))


def _p(r: dict | None, d: str) -> float:
    if not r:
        return float("nan")
    return float(r["p_lt"] if d == "lt" else r["p_gt"])


def _opp(d: str) -> str:
    return "gt" if d == "lt" else "lt"


def collect() -> dict:
    """id -> {family, dir, ins: stat dict | None, hold: stat dict, hold_seg, metrics}"""
    H: dict = {}
    q = _j("quality_tests")
    for hid in [f"H-IX-{i}" for i in range(1, 10)]:
        r = q[hid]
        d = "lt" if r["dir"].startswith("lt") else "gt"
        if hid == "H-IX-8":
            H[hid] = {"fam": "ix_quality", "dir": d, "ins": r["ins"], "hold": r["val"], "seg": "validation (selected)",
                      "metrics": {"fit_val": r["fit_val"], "fit_ins": r["fit_ins"]}}
        else:
            H[hid] = {"fam": "ix_quality", "dir": d, "ins": r.get("ins"), "hold": r["clean"], "seg": "clean 07-01..END (fixed)",
                      "metrics": {k: r[k] for k in ("disc", "val") if k in r}}
    t = _j("trend_tests")
    r = t["H-IX-10"]
    H["H-IX-10"] = {"fam": "ix_trend", "dir": "gt", "ins": r["ins"], "hold": r["val"], "seg": "validation (selected)",
                    "metrics": {k: r[k] for k in ("pick", "disc", "val_per_trade", "disc_per_trade", "dsr_disc", "n_positive_disc_net",
                                                  "n_positive_val_net", "top5_disc", "detail") if k in r}}
    for hid in ("H-IX-11", "H-IX-12", "H-IX-13"):
        r = t[hid]
        H[hid] = {"fam": "ix_trend", "dir": "gt", "ins": r["ins"], "hold": r["clean"], "seg": "clean 07-01..END (fixed)",
                  "metrics": {k: r[k] for k in ("disc", "val", "spec") if k in r}}
    f = _j("trend_flow")
    H["H-IX-14"] = {"fam": "ix_trend", "dir": "gt", "ins": None, "hold": f["imb_and_ofi"]["all"], "seg": "flow 11-07..END (fixed, flow-only)",
                    "metrics": f}
    rg = _j("trend_ridge")
    H["H-IX-15"] = {"fam": "ix_trend", "dir": "gt", "ins": rg["ins"]["ic"], "hold": rg["val"]["ic"], "seg": "validation (selected)",
                    "metrics": {"coef": rg["val"]["coef"], "alpha": rg["val"]["alpha"]}}
    H["H-IX-16"] = {"fam": "ix_trend", "dir": "gt", "ins": rg["ins"]["trade"], "hold": rg["val"]["trade"], "seg": "validation (selected)",
                    "metrics": {k: rg["val"][k] for k in ("n_trades", "net_per_trade", "long_net", "short_net", "n_long")}}
    g = _j("grid_tests")
    for hid in ("H-IX-17", "H-IX-18", "H-IX-19"):
        H[hid] = {"fam": "ix_grid", "dir": "gt", "ins": g[hid]["ins"], "hold": g[hid]["val"], "seg": "validation (selected)",
                  "metrics": {"pick": g["pick"], "disc": g[hid]["disc"], "describe_val": g["describe"].get("D10_grid_val"),
                              "sizing": g["sizing"]}}
    im = _j("impact_tests")
    H["H-IX-20"] = {"fam": "ix_impact", "dir": "lt", "ins": None, "hold": im["H-IX-20_1m"]["dm"], "seg": "validation (flow-only)",
                    "metrics": {"1m": im["H-IX-20_1m"], "5m": im["H-IX-20_5m"]}}
    v21 = im["H-IX-21"]["val"]
    H["H-IX-21"] = {"fam": "ix_impact", "dir": "lt", "ins": None,
                    "hold": {"mean": v21["delta"], "p_lt": v21["p_delta_ge_1"], "p_gt": 1 - v21["p_delta_ge_1"]},
                    "seg": "validation (flow-only)", "metrics": im["H-IX-21"]}
    H["H-IX-22"] = {"fam": "ix_impact", "dir": "lt", "ins": None, "hold": im["H-IX-22"]["dm"], "seg": "validation (flow-only)",
                    "metrics": {k: im["H-IX-22"][k] for k in ("aD", "aV", "r2_D_val", "r2_V_val")}}
    return H


def decide(H: dict) -> dict:
    fams: dict = {}
    for hid, h in H.items():
        fams.setdefault(h["fam"], []).append(hid)
    out = {}
    for fam, ids in fams.items():
        ph = C.holm({i: _p(H[i]["hold"], H[i]["dir"]) for i in ids})
        pi = C.holm({i: _p(H[i]["ins"], H[i]["dir"]) for i in ids if H[i]["ins"]})
        for i in ids:
            h = H[i]
            ins = h["ins"]
            ins_ok = None
            if ins:
                m = ins.get("mean", np.nan)
                ins_ok = bool(np.isfinite(m) and ((m < 0) if h["dir"] == "lt" else (m > 0)))
            v_h = C.verdict(ph[i], _p(h["hold"], _opp(h["dir"])), ins_ok)
            v_i = C.verdict(pi[i], _p(ins, _opp(h["dir"])), None) if ins else None
            out[i] = {"family": fam, "dir": h["dir"], "seg": h["seg"], "hold": h["hold"], "hold_holm": ph[i], "ins": ins,
                      "ins_holm": pi.get(i), "ins_ok": ins_ok, "verdict_hold": v_h, "verdict_ins": v_i, "metrics": h["metrics"]}
    return out


def main(dry: bool) -> dict:
    from ai_trader.research.hypotheses import record
    D = decide(collect())
    C.save_out("verdicts", D)
    for i, d in D.items():
        print(f"{i:8s} {d['family']:10s} ins={d['verdict_ins']} hold={d['verdict_hold']} mean={d['hold'].get('mean')} "
              f"p={_p(d['hold'], d['dir']):.3g} holm={d['hold_holm']:.3g}")
    if dry:
        return D
    data = "data/research/ix (Bybit public 1m/1d klines, funding, OI; lake flow_1m/3s); src/ai_trader/research/ix"
    for i, d in D.items():
        if d["ins"] is not None:
            record(i, "llm_in_sample", d["verdict_ins"], {"stat": d["ins"], "holm_p": d["ins_holm"]},
                   note="IX 2026-12-05; registered rule, Holm within family", data=data)
        record(i, "clean_holdout", d["verdict_hold"], {"stat": d["hold"], "holm_p": d["hold_holm"], "segment_used": d["seg"],
                                                        "ins_on_registered_side": d["ins_ok"], **{"detail": d["metrics"]}},
               note=f"IX 2026-12-05; {d['seg']}; Holm within {d['family']}", data=data)
    return D


if __name__ == "__main__":
    main("--dry" in sys.argv)
