"""OFX verdicts: the registered success rules (research/hypotheses_pending/OFX.yaml) applied to the result files.

    uv run python -m ai_trader.research.ofx_verdicts            # -> data/research/ofx/verdicts.json (no registry write)
    uv run python -m ai_trader.research.ofx_verdicts record     # + hypotheses.record(...) (run under `governor.py lock results`)
"""

from __future__ import annotations

import json
from typing import Any

from ai_trader.research.ofx_data import OUT
from ai_trader.research.ofx_models import MOD, holm

SEG = {"FIT": "llm_in_sample", "HOLD": "clean_holdout"}


def _j(name: str) -> dict[str, Any]:
    return json.loads((MOD / name).read_text(encoding="utf-8"))


def _p(r: dict) -> float:
    return float(r.get("p_one", 1.0))


def _prev(r: dict) -> float:
    """One-sided p of the reverse direction (base better than model)."""
    return 1.0 - float(r.get("p_one", 0.0))


def _small(r: dict) -> dict:
    return {k: r[k] for k in ("mean_d", "se", "t", "p_one", "mde", "T", "rel_improvement", "base_mean", "model_mean") if k in r}


def v_h1() -> dict[str, Any]:
    st = json.loads((OUT / "types" / "stability.json").read_text(encoding="utf-8"))
    m = {k: st[k] for k in ("k", "ari_fit_half", "ari_hold_refit", "ari_core_refit", "ari_rest_refit", "share_cells_lt_0_5",
                            "notional_share_fit", "notional_share_hold", "ari_symbol_refit")}
    fit_ok = st["ari_fit_half"] >= 0.6 and st["ari_core_refit"] >= 0.6 and st["ari_rest_refit"] >= 0.6
    fit_v = "supports" if fit_ok else ("contradicts" if st["ari_fit_half"] < 0.3 else "inconclusive")
    return {"FIT": (fit_v, m), "HOLD": (st["verdict"], m)}


def v_h2() -> dict[str, Any]:
    a = {h: _j(f"asym_{h}.json") for h in ("5m", "1h")}
    out = {}
    for seg in ("FIT", "HOLD"):
        b1 = {h: a[h][f"b1_{seg}"] for h in a}
        b1_ok = all(b1[h]["p_one"] < 0.05 for h in b1)
        tests = {f"{tg}_{h}": a[h][f"b2_{tg}"]["dm"][seg]["ASYM>FLOWIMB"] for h in a for tg in ("z", "lnrv")}
        rej = holm({k: _p(v) for k, v in tests.items()})
        fitpos = {f"{tg}_{h}": a[h][f"b2_{tg}"]["dm"]["FIT"]["ASYM>FLOWIMB"].get("mean_d", -1) > 0 for h in a for tg in ("z", "lnrv")}
        b2_ok = any(rej[k] and fitpos[k] for k in rej)
        if b1_ok and b2_ok:
            v = "supports"
        elif all(b1[h]["mean_E"] <= 0 for h in b1):
            v = "contradicts"
        else:
            v = "inconclusive"
        out[seg] = (v, {"b1": {h: {k: b1[h][k] for k in ("mean_E", "t", "p_one", "T", "mean_D", "mean_D0", "share_symbols_E_pos")} for h in b1},
                        "b2": {k: {**_small(t), "holm_reject": rej[k]} for k, t in tests.items()},
                        "b2_r2": {f"{tg}_{h}": a[h][f"b2_{tg}"]["models"][seg] for h in a for tg in ("z", "lnrv")}})
    return out


def v_ordinal(hid: str) -> dict[str, Any]:
    o = {h: _j(f"ordinal_{h}.json") for h in ("5m", "1h")}
    out = {}
    for seg in ("FIT", "HOLD"):
        dm = {h: o[h]["dm"][seg] for h in o}
        if hid == "H-OFX-3":
            keys = {f"{h}:{b}:{s}": dm[h][f"COMP_OL>{b}:{s}"] for h in o for b in ("CLIM", "VOL_OL") for s in ("rps", "log")}
            rej = holm({k: _p(v) for k, v in keys.items()})
            fitpos = all(o[h]["dm"]["FIT"][f"COMP_OL>{b}:{s}"]["mean_d"] > 0 for h in o for b in ("CLIM", "VOL_OL") for s in ("rps", "log"))
            if all(rej.values()) and fitpos:
                v = "supports"
            elif all(_prev(dm[h]["COMP_OL>VOL_OL:rps"]) < 0.05 for h in o):
                v = "contradicts"
            else:
                v = "inconclusive"
        elif hid == "H-OFX-4":
            keys = {h: dm[h]["COMP_OL>FLOW_OL:rps"] for h in o}
            rej = holm({k: _p(v) for k, v in keys.items()})
            if any(rej[h] and o[h]["dm"]["FIT"]["COMP_OL>FLOW_OL:rps"]["mean_d"] > 0 for h in o):
                v = "supports"
            elif all(_prev(keys[h]) < 0.05 for h in o):
                v = "contradicts"
            else:
                v = "inconclusive"
            keys.update({f"{h}:FLOWIMB": dm[h]["COMP_OL>FLOWIMB_OL:rps"] for h in o})
        else:  # H-OFX-8
            keys = {h: dm[h]["COMP_PPO>COMP_OL:rps"] for h in o}
            rej = holm({k: _p(v) for k, v in keys.items()})
            brant_rej = {h: o[h]["brant"]["omnibus"]["p"] < 0.05 for h in o}
            if any(brant_rej[h] and rej[h] for h in o):
                v = "supports"
            elif all(_prev(keys[h]) < 0.05 for h in o):
                v = "contradicts"
            else:
                v = "inconclusive"
            keys.update({f"{h}:MNL>PO": dm[h]["COMP_MNL>COMP_OL:rps"] for h in o})
            rej.update({"brant_p": {h: o[h]["brant"]["omnibus"]["p"] for h in o}, "flagged": {h: o[h]["brant_flagged"] for h in o}})
        scores = {h: {m: {s: o[h]["models"][seg][m][s] for s in ("rps", "log", "brier")} for m in o[h]["models"][seg] if not m.startswith("_")} for h in o}
        out[seg] = (v, {"tests": {k: _small(t) for k, t in keys.items()}, "holm": rej, "scores": scores})
    return out


def v_states(hid: str) -> dict[str, Any]:
    s = {h: _j(f"state_{h}.json") for h in ("5m", "1h")}
    out = {}
    for seg in ("FIT", "HOLD"):
        if hid == "H-OFX-5":
            keys = {f"{h}:{b}": s[h]["dm"][seg][f"MNL_S>{b}:log"] for h in s for b in ("MARKOV", "PERSIST")}
            rej = holm({k: _p(v) for k, v in keys.items()})
            fitpos = all(s["5m"]["dm"]["FIT"][f"MNL_S>{b}:log"]["mean_d"] > 0 for b in ("MARKOV", "PERSIST"))
            if rej["5m:MARKOV"] and rej["5m:PERSIST"] and fitpos:
                v = "supports"
            elif _prev(keys["5m:MARKOV"]) < 0.05:
                v = "contradicts"
            else:
                v = "inconclusive"
            extra = {h: {m: s[h]["models"][seg][m]["log"] for m in s[h]["models"][seg] if not m.startswith("_")} for h in s}
            extra["k_s"] = {h: s[h]["k_s"] for h in s}
            extra["nested"] = {h: s[h]["use_nested"] for h in s}
        else:  # H-OFX-6
            keys = {f"{h}:{tg}": s[h]["voljump"][tg]["dm"][seg]["VOL+STATE>VOL"] for h in s for tg in ("lnrv", "jump")}
            rej = holm({k: _p(v) for k, v in keys.items()})
            fitpos = {f"{h}:{tg}": s[h]["voljump"][tg]["dm"]["FIT"]["VOL+STATE>VOL"]["mean_d"] > 0 for h in s for tg in ("lnrv", "jump")}
            if any(rej[k] and fitpos[k] for k in rej):
                v = "supports"
            elif all(_prev(keys[k]) < 0.05 for k in keys):
                v = "contradicts"
            else:
                v = "inconclusive"
            extra = {f"{h}:{tg}": s[h]["voljump"][tg]["models"][seg] for h in s for tg in ("lnrv", "jump")}
            extra.update({f"{h}:{tg}:COMP": _small(s[h]["voljump"][tg]["dm"][seg]["VOL+COMP>VOL"]) for h in s for tg in ("lnrv", "jump")})
        out[seg] = (v, {"tests": {k: _small(t) for k, t in keys.items()}, "holm": rej, "extra": extra})
    return out


def v_h7() -> dict[str, Any]:
    o = {h: _j(f"ordinal_{h}.json") for h in ("5m", "1h")}
    s5 = _j("state_5m.json")
    out = {}
    for seg in ("FIT", "HOLD"):
        keys = {}
        for h in o:
            for ch in ("COMP_LGBM", "COMP_MLP"):
                keys[f"ord{h}:{ch}"] = o[h]["dm"][seg][f"{ch}>{o[h]['best_linear']}:rps"]
        for ch in ("LGBM_S", "MLP_S"):
            keys[f"state5m:{ch}"] = s5["dm"][seg][f"{ch}>{s5['best_linear']}:log"]
        rej = holm({k: _p(v) for k, v in keys.items()})
        fitpos = {}
        for h in o:
            for ch in ("COMP_LGBM", "COMP_MLP"):
                fitpos[f"ord{h}:{ch}"] = o[h]["dm"]["FIT"][f"{ch}>{o[h]['best_linear']}:rps"]["mean_d"] > 0
        for ch in ("LGBM_S", "MLP_S"):
            fitpos[f"state5m:{ch}"] = s5["dm"]["FIT"][f"{ch}>{s5['best_linear']}:log"]["mean_d"] > 0
        if any(rej[k] and keys[k]["rel_improvement"] >= 0.01 and fitpos[k] for k in keys):
            v = "supports"
        elif all(keys[k]["mean_d"] < 0 for k in keys):
            v = "contradicts"
        else:
            v = "inconclusive"
        out[seg] = (v, {"tests": {k: _small(t) for k, t in keys.items()}, "holm": rej,
                        "best_linear": {**{f"ord{h}": o[h]["best_linear"] for h in o}, "state5m": s5["best_linear"]}})
    return out


def all_verdicts() -> dict[str, Any]:
    v = {"H-OFX-1": v_h1(), "H-OFX-2": v_h2(), "H-OFX-3": v_ordinal("H-OFX-3"), "H-OFX-4": v_ordinal("H-OFX-4"),
         "H-OFX-5": v_states("H-OFX-5"), "H-OFX-6": v_states("H-OFX-6"), "H-OFX-7": v_h7(), "H-OFX-8": v_ordinal("H-OFX-8")}
    (OUT / "verdicts.json").write_text(json.dumps(v, indent=1, default=float), encoding="utf-8")
    return v


def record_all() -> None:
    from ai_trader.research.hypotheses import record

    v = all_verdicts()
    for hid, segs in v.items():
        for seg, (verdict, metrics) in segs.items():
            record(hid, SEG[seg], verdict, json.loads(json.dumps(metrics, default=float)),
                   note="OFX 2026-11-29; rules in research/hypotheses_pending/OFX.yaml; report research/reports/ofx_2026-11-29.md",
                   data="data/research/ofx (464 symbol-days, universe L, Bybit public trades + PART ob200 1 s books)")
            print(hid, SEG[seg], verdict)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "record":
        record_all()
    else:
        for hid, segs in all_verdicts().items():
            print(hid, {s: segs[s][0] for s in segs})
