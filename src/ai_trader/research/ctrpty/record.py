"""CTRPTY records (added after the run): D-ACTORS-P and the two historical ids' llm_in_sample / clean_holdout rows via
ai_trader.research.hypotheses.record (registry patched in memory to origin's; the exact lines captured for the commit on origin's blob).

    CTRPTY_SCRATCH=<scratch> PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.ctrpty.record
"""

from __future__ import annotations

from . import common as C

DATA = ("EDGE20 frozen Binance universe-L stream (sideh/trades.npz 467bdeec6b2ace62, features.npz hR); lake ls_ratio bybit 4h; "
        "BETATR core (core_basket.npz 0a084aefc2d15319, basket.npz, closes.npz); lake open_interest bybit 4h")


def _m(cell: dict, extra: dict) -> dict:
    keep = ("D", "se", "t", "hi", "lo", "p_hi", "p_lo", "counts", "sides", "blocks", "long_mean_a", "long_mean_b", "short_mean_a", "short_mean_b")
    return {**{k: cell.get(k) for k in keep}, **extra}


def main() -> list[dict]:
    pr = C.load("premise.json")
    R = C.load("res.json")
    rows = []
    rows.append(C.record("D-ACTORS-P", "llm_in_sample", "inconclusive", {"checks": pr["checks"], "all_pass": pr["all_pass"], "descriptive": True},
                         note="CTRPTY premise (commit 80feef3): 12 / 12 checks; RB-1 exact; two fixes before registration (constant-price OI change; no block bootstrap below 10 blocks)",
                         data=DATA))
    L = R["lsr"]
    v = R["lsr_verdicts"]
    fam = R["families"]["MEC-LSR-SPECA-SIDE"]
    ex = {"prior": C.PRIOR["MEC-LSR-SPECA-SIDE"], "family_ledger": fam.get("ledger"), "n_trials": fam.get("n_trials"),
          "holm_p": (R["holm"] or {}).get("MEC-LSR-SPECA-SIDE"), "sidak_p": R["sidak"].get("MEC-LSR-SPECA-SIDE"), "tier3a": False,
          "eras": {e: {k: L[e][k] for k in ("D", "t", "hi", "lo")} for e in ("E1", "E2", "E3")},
          "power_ref_premise": 0.06, "arms": {k: {c: {kk: vv for kk, vv in a.items() if kk in ("D", "t", "counts")} for c, a in d.items()}
                                              for k, d in R["lsr_arms"].items()}}
    rows.append(C.record("MEC-LSR-SPECA-SIDE", "llm_in_sample", v["llm_in_sample"], _m(L["IS"], ex),
                         note=f"side-stratified D = {L['IS']['D']:+.3f} R, t {L['IS']['t']:+.2f} vs lines {L['IS']['lo']:+.2f} / {L['IS']['hi']:+.2f}", data=DATA))
    rows.append(C.record("MEC-LSR-SPECA-SIDE", "clean_holdout", v["clean_holdout"], _m(L["HO"], {"prior": C.PRIOR["MEC-LSR-SPECA-SIDE"], "tier3a": False,
                                                                                                  "power_ref_premise": 0.01}),
                         note=f"HO D = {L['HO']['D']:+.3f} R, t {L['HO']['t']:+.2f} vs {L['HO']['lo']:+.2f} / {L['HO']['hi']:+.2f} (powerless; later read MEC-LSR-SPECA-SIDE-L)",
                         data=DATA))
    O = R["oiq"]
    v2 = R["oiq_verdicts"]
    fam2 = R["families"]["MEC-OIQUAD-CORE"]
    ex2 = {"prior": C.PRIOR["MEC-OIQUAD-CORE"], "family_ledger": fam2.get("ledger"), "n_trials": fam2.get("n_trials"),
           "holm_p": (R["holm"] or {}).get("MEC-OIQUAD-CORE"), "sidak_p": R["sidak"].get("MEC-OIQUAD-CORE"), "tier3a": False,
           "E2": _m(O["E2"], {}), "E3": _m(O["E3"], {}), "E1_arm": {k: O["E1"][k] for k in ("D", "t", "hi", "lo")},
           "IS_pooled_arm": {k: O["IS"][k] for k in ("D", "t", "hi", "lo")}, "power_joint_premise": 0.01,
           "arms": {k: {c: {kk: vv for kk, vv in a.items() if kk in ("D", "t", "counts")} for c, a in d.items()} for k, d in R["oiq_arms"].items()}}
    rows.append(C.record("MEC-OIQUAD-CORE", "llm_in_sample", v2["llm_in_sample"], ex2,
                         note=f"D E2 {O['E2']['D']:+.3f} (t {O['E2']['t']:+.2f} vs {O['E2']['lo']:+.2f} / {O['E2']['hi']:+.2f}), "
                              f"E3 {O['E3']['D']:+.3f} (t {O['E3']['t']:+.2f} vs {O['E3']['lo']:+.2f} / {O['E3']['hi']:+.2f}) R72", data=DATA))
    rows.append(C.record("MEC-OIQUAD-CORE", "clean_holdout", v2["clean_holdout"], _m(O["HO"], {"prior": C.PRIOR["MEC-OIQUAD-CORE"], "tier3a": False}),
                         note=f"HO D {O['HO']['D']:+.3f}, t {O['HO']['t']:+.2f} vs {O['HO']['lo']:+.2f} / {O['HO']['hi']:+.2f} (powerless; later read MEC-OIQUAD-CORE-L)",
                         data=DATA))
    C.log("[record]", [(r.get("id"), r.get("segment"), r.get("verdict")) for r in rows])
    return rows


if __name__ == "__main__":
    main()
