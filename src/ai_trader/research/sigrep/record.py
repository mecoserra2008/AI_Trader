"""SIGREP verdicts, multiple testing, harsh readings, result rows and diary.

    SIGREP_LEDGER_ROOT=<copy of origin's research/ files> PYTHONIOENCODING=utf-8 \
        .venv/Scripts/python.exe -m ai_trader.research.sigrep.record verdicts|record <registration commit> <premise commit>

Block verdict rule (registered): AUD-HOD-4H is the primary (raw; arm Holm inside). REP-HOD-X, REP-REG2-X and REP-PX10-BN are
Holm-adjusted over their decisive p (the larger of the two segments' p, after any arm Holm); a secondary's segment supports
only if it passes its rule and its block-Holm-adjusted decisive p < 0.05. Per id: IS supports iff the pass condition holds,
contradicts iff the fail condition holds; HO supports iff IS supports and HO passes, contradicts iff HO fails; overall by
repl2b.common.two_seg. REP-HOD-X's ETH 2017-2020 arm is IS-only and reported.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ai_trader.research.sigrep import common as C

FAMILY = {"AUD-HOD-4H": "DESKAUD", "REP-HOD-X": "DESKAUD", "REP-REG2-X": "regime", "REP-PX10-BN": "trend_breakout", "D-SIGREP-0": "DESKAUD"}
SECONDARIES = ("REP-HOD-X", "REP-REG2-X", "REP-PX10-BN")


def _arm_holm(ps: dict) -> dict:
    return C.holm({k: v for k, v in ps.items() if v is not None})


def v_hod4(R: dict) -> dict:
    seg = {}
    for s in ("IS", "HO"):
        by, bn = R["bybit"][s]["rule"], R["binance"][s]["rule"]
        h = _arm_holm({"bybit": by["p"], "binance": bn["p"]})
        ha = _arm_holm({"bybit": by["p_analytic"], "binance": bn["p_analytic"]})
        passed = bool(by["pass"] and bn["pass"] and (h.get("bybit") or 1) < 0.05 and (h.get("binance") or 1) < 0.05)
        seg[s] = {"pass": passed, "fail": bool(by["fail"]), "p": max(h.values()), "p_analytic": max(v for v in ha.values() if v is not None), "holm": h, "holm_analytic": ha}
    return seg


def v_hodx(R: dict) -> dict:
    seg = {}
    for s, arms in (("IS", ("binance", "eth_2017_2020", "deribit")), ("HO", ("binance", "deribit"))):
        rr = {a: R[a][s]["rule"] for a in arms if s in R[a] and "rule" in R[a][s]}
        h = _arm_holm({a: r["p"] for a, r in rr.items()})
        ha = _arm_holm({a: r["p_analytic"] for a, r in rr.items()})
        b = rr["binance"]
        seg[s] = {"pass": bool(b["pass"] and (h.get("binance") or 1) < 0.05), "fail": bool(b["fail"]), "p": h.get("binance"),
                  "p_analytic": ha.get("binance"), "holm": h, "holm_analytic": ha,
                  "arms": {a: {"pass_holm": bool(r["pass"] and (h.get(a) or 1) < 0.05), "fail": r["fail"]} for a, r in rr.items()}}
    return seg


def v_reg(R: dict) -> dict:
    seg = {}
    for s in ("IS", "HO"):
        b, t = R["binance"][s], R["tradfi"][s]
        h = _arm_holm({"binance": b.get("p"), "tradfi": t.get("p")})
        ha = _arm_holm({"binance": b.get("p_analytic"), "tradfi": t.get("p_analytic")})
        seg[s] = {"pass": bool(b.get("pass") and (h.get("binance") or 1) < 0.05), "fail": bool(b.get("fail")), "p": h.get("binance"),
                  "p_analytic": ha.get("binance"), "holm": h, "holm_analytic": ha,
                  "tradfi": {"pass_holm": bool(t.get("pass") and (h.get("tradfi") or 1) < 0.05), "fail": bool(t.get("fail"))}}
    return seg


def v_px10(R: dict) -> dict:
    seg = {}
    bi = R["binance"]["IS"]["rule"]
    seg["IS"] = {"pass": bi["pass"], "fail": bi["fail"], "p": bi["p"], "p_analytic": bi["p"], "p_boot": bi.get("p_boot")}
    bh, bp = R["binance"]["HO"]["rule"], R["bybit_post"]["rule"]
    h = _arm_holm({"binance": bh["p"], "bybit_post": bp["p"]})
    ho = _arm_holm({"binance": bh["p_opp"], "bybit_post": bp["p_opp"]})
    seg["HO"] = {"pass": bool(bh["pass"] and (h.get("binance") or 1) < 0.05), "fail": bool(any((v or 1) < 0.05 for v in ho.values())),
                 "p": h.get("binance"), "p_analytic": h.get("binance"), "p_boot": bh.get("p_boot"), "holm": h, "holm_opp": ho,
                 "bybit_post": {"pass_holm": bool(bp["pass"] and (h.get("bybit_post") or 1) < 0.05), "fail_holm": bool((ho.get("bybit_post") or 1) < 0.05)}}
    return seg


def verdicts() -> dict:
    R = {k: C.load(f"res_{k}.json") for k in ("hod4", "hodx", "reg", "px10")}
    V = {"AUD-HOD-4H": v_hod4(R["hod4"]), "REP-HOD-X": v_hodx(R["hodx"]), "REP-REG2-X": v_reg(R["reg"]), "REP-PX10-BN": v_px10(R["px10"])}
    dec = {h: max(V[h][s]["p"] if V[h][s]["p"] is not None else 1.0 for s in ("IS", "HO")) for h in SECONDARIES}
    dec_an = {h: max(V[h][s]["p_analytic"] if V[h][s]["p_analytic"] is not None else 1.0 for s in ("IS", "HO")) for h in SECONDARIES}
    hb, hba = C.holm(dec), C.holm(dec_an)
    out = {}
    for h, seg in V.items():
        prim = h == "AUD-HOD-4H"
        ok = prim or (hb[h] is not None and hb[h] < 0.05)
        pa = seg["IS"]["pass"] and ok
        pb = seg["HO"]["pass"] and ok
        vi, vh, vo = C.two_seg(pa, seg["IS"]["fail"], pb, seg["HO"]["fail"])
        out[h] = {"IS": vi, "HO": vh, "overall": vo, "seg": seg, "decisive_p": max(seg["IS"]["p"] or 1, seg["HO"]["p"] or 1),
                  "decisive_p_analytic": max(seg["IS"]["p_analytic"] or 1, seg["HO"]["p_analytic"] or 1),
                  "block_holm": None if prim else hb[h], "block_holm_analytic": None if prim else hba[h]}
    env = os.environ.get("SIGREP_LEDGER_ROOT")
    root = Path(env) if env else None
    from ai_trader.research.ledger import family_of, n_trials

    n_p = n_trials("PROGRAM", root=root)
    nt = {"PROGRAM": n_p}
    for h in out:
        fam = family_of(FAMILY[h], root=root)
        nt[fam] = n_trials(fam, root=root)
        o = out[h]
        o["ledger_family"] = fam
        o["sidak"] = {"family": C.sidak(o["decisive_p"], nt[fam]), "program": C.sidak(o["decisive_p"], n_p),
                      "family_analytic": C.sidak(o["decisive_p_analytic"], nt[fam]), "program_analytic": C.sidak(o["decisive_p_analytic"], n_p)}
    return {"ids": out, "n_trials": nt, "ledger_root": str(root) if root else "working tree"}


def record(reg_commit: str, premise_commit: str) -> None:
    V = verdicts()
    C.save("verdicts.json", V)
    R = {k: C.load(f"res_{k}.json") for k in ("hod4", "hodx", "reg", "px10")}
    common = {"registered": reg_commit, "premise_commit": premise_commit, "n_trials": V["n_trials"]}
    data = {"AUD-HOD-4H": "data/research/sigrep/res_hod4.json", "REP-HOD-X": "data/research/sigrep/res_hodx.json",
            "REP-REG2-X": "data/research/sigrep/res_reg.json", "REP-PX10-BN": "data/research/sigrep/res_px10.json"}
    key = {"AUD-HOD-4H": "hod4", "REP-HOD-X": "hodx", "REP-REG2-X": "reg", "REP-PX10-BN": "px10"}
    for h, o in V["ids"].items():
        r = R[key[h]]
        for s in ("IS", "HO"):
            arms = {a: (r[a][s] if s in r.get(a, {}) else None) for a in r if isinstance(r[a], dict) and s in r[a]} if h != "REP-PX10-BN" else \
                {"binance": r["binance"][s]} | ({"bybit_post": r["bybit_post"]} if s == "HO" else {})
            m = common | {"family": FAMILY[h], "ledger_family": o["ledger_family"], "seg_rule": o["seg"][s], "arms": arms,
                          "decisive_p": o["decisive_p"], "decisive_p_analytic": o["decisive_p_analytic"], "block_holm": o["block_holm"],
                          "block_holm_analytic": o["block_holm_analytic"], "sidak": o["sidak"], "overall": o["overall"]}
            C.record(h, C.SEG_NAMES[s], o[s], m, note=f"SIGREP {h} {s}: {o[s]} (overall {o['overall']})", data=data[h])
    # D-SIGREP-0: premise outputs (descriptive)
    pr = {p: C.load(f"premise_{p}.json") for p in ("repro", "pit", "counts", "sanity", "pilot")}
    C.record("D-SIGREP-0", "pooled", "inconclusive",
             common | {"family": "DESKAUD", "repro_checks": pr["repro"]["checks"], "repro_all_pass": pr["repro"]["all_pass"],
                       "pit_sizes": pr["pit"]["sizes"], "pit_all_pass": pr["pit"]["all_pass"], "descriptive": True},
             note="SIGREP reproductions and PIT checks (descriptive placeholder verdict)", data="data/research/sigrep/premise_*.json")


def main(argv: list[str]) -> None:
    if argv[0] == "verdicts":
        V = verdicts()
        C.save("verdicts.json", V)
        for h, o in V["ids"].items():
            C.log(h, o["IS"], o["HO"], o["overall"], "dec p", o["decisive_p"], "an", o["decisive_p_analytic"], "holm", o["block_holm"])
    elif argv[0] == "record":
        record(argv[1], argv[2])


if __name__ == "__main__":
    main(sys.argv[1:])
