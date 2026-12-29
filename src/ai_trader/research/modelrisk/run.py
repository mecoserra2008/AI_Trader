"""MODELRISK test runs (after registration 40ec75e). RB-1: refuses unless the premise outputs exist with their checks passed
(the card check excepted: its one non-matching card is TradFi from REST bars, outside universe L) and pit.json is ok.

    python -m ai_trader.research.modelrisk.run sig|nn|reg
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import polars as pl

from ai_trader.research.modelrisk import common as C

SEG = ("IS", "HO")


def rb1() -> None:
    for part in ("sig", "nn", "reg", "tz"):
        p = C.OUT / f"premise_{part}.json"
        if not p.is_file():
            raise SystemExit(f"RB-1: {p} missing")
        chk = json.loads(p.read_text(encoding="utf-8")).get("checks", {})
        bad = [k for k, v in chk.items() if v is False and k != "card_sigma_reproduced"]
        if bad:
            raise SystemExit(f"RB-1: premise {part} failed {bad}")
    sigp = json.loads((C.OUT / "premise_sig.json").read_text(encoding="utf-8"))
    cards = [r for r in sigp["card_rows"] if r["recomputed_1h"] is not None]
    if not all(r["recomputed_1h"] == r["card_1h"] for r in cards):
        raise SystemExit("RB-1: a universe card did not reproduce")
    pit = C.OUT / "pit.json"
    if not pit.is_file() or not json.loads(pit.read_text(encoding="utf-8")).get("ok"):
        raise SystemExit("RB-1: pit.json missing or not ok")


def _strip(st: dict) -> dict:
    return {k: v for k, v in st.items() if k != "boot"}


def run_sig() -> dict:
    from ai_trader.research.modelrisk import sig as S

    P = S.build_panel()
    for k, v in P.items():
        v.write_parquet(C.out(f"panel_{k}.parquet"))
    res: dict = {"counts": {k: v.height for k, v in P.items()}}
    for hid, df, col in (("MRA-SIG-2", P["p1"], "y_rb"), ("MRA-SIG-2-CARD", P["p1"], "y_card"), ("S6_ARM", P["p4"], "y_s6")):
        st = {s: S.logmean_stat(S.segment(df, s), col) for s in SEG}
        d = 1 if st["IS"]["B"] >= 0 else -1
        rules = {s: S.bias_rule(st[s], d, s) for s in SEG}
        res[hid] = {"direction": d, **{s: {**_strip(st[s]), **rules[s]} for s in SEG}}
        C.log(hid, {s: (round(st[s]["B"], 4), round(rules[s]["p"], 4)) for s in SEG})
    st = {s: S.hod_stat(S.segment(P["p1"], s)) for s in SEG}
    res["MRA-SIG-2-HOD"] = {s: {**st[s], **S.hod_rule(st[s])} for s in SEG}
    st = {s: S.ql_stat(S.segment(P["pd"], s)) for s in SEG}
    res["MRA-SIG-2-QL"] = {s: {**st[s], **S.ql_rule(st[s])} for s in SEG}
    C.save("res_sig.json", res)
    return res


def run_nn() -> dict:
    from ai_trader.research.modelrisk import nn as N

    parts = {"A": C.NN_A, "B": C.NN_B}
    res: dict = {}
    r1 = {p: N.rows(C.NN_V1, "1h", w) for p, w in parts.items()}
    r24 = {p: N.rows(C.NN_V1, "24h", w) for p, w in parts.items()}
    r2 = {p: N.rows(C.NN_V2, "1h", w, pin=N.V21_PIN) for p, w in parts.items()}
    res["counts"] = {"v1_1h": {p: len(v) for p, v in r1.items()}, "v1_24h": {p: len(v) for p, v in r24.items()}, "v21_1h": {p: len(v) for p, v in r2.items()}}
    res["MRA-NN-3"] = {p: N.nn3_part(r1[p]) for p in parts}
    res["MRA-NN-2"] = {p: N.nn2_part(r24[p]) for p in parts}
    res["MRA-NNV2"] = {p: N.nnv2_part(r1[p], r2[p]) for p in parts}
    # descriptive: 24h coverage of the 00:00 band (MRA-NN-3 reported arm)
    res["nn3_24h_k0"] = {p: {"n": len([x for x in r24[p] if x["k"] == 0]),
                             "cov80": float(np.mean([x["hit80"] for x in r24[p] if x["k"] == 0])) if any(x["k"] == 0 for x in r24[p]) else None} for p in parts}
    C.save("res_nn.json", res)
    for h in ("MRA-NN-3", "MRA-NN-2", "MRA-NNV2"):
        C.log(h, {p: {k: res[h][p].get(k) for k in ("pass", "fail", "p", "p_analytic")} for p in parts})
    return res


def run_reg() -> dict:
    from ai_trader.research.modelrisk import reg as R

    P = R.panel()
    P.write_parquet(C.out("panel_reg.parquet"))
    res: dict = {"counts": {"rows": P.height}}
    res["MRA-REG-2"] = {s: R.share_stat(R.segment(P, s), "dis_dir") for s in SEG}
    res["vol_state"] = {s: {k: v for k, v in R.share_stat(R.segment(P, s), "dis_vol").items() if k in ("share", "lb95", "ub95", "n")} for s in SEG}
    res["crosstab_dir"] = {s: R.crosstab(R.segment(P, s)) for s in SEG}
    res["crosstab_vol"] = {s: R.crosstab(R.segment(P, s), "v1", "v4") for s in SEG}
    C.save("res_reg.json", res)
    C.log("REG", {s: (res["MRA-REG-2"][s]["share"], res["MRA-REG-2"][s]["lb95"]) for s in SEG})
    return res


if __name__ == "__main__":
    rb1()
    t0 = time.time()
    {"sig": run_sig, "nn": run_nn, "reg": run_reg}[sys.argv[1]]()
    C.log(f"done in {time.time() - t0:.0f} s")
    _ = pl
