"""Record the KILLMON / RISKIN descriptive rows and diary entries (registered 290e05a).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.killmon.record rows riskin|killmon
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.killmon.record diary <kind> <title> <body-file> <hyp,...>

hypotheses.record runs with the registry patched in memory to origin's (the working tree's registry is not origin's); the
bytes it appends to the results file and the bytes diary.entry appends are captured (LF) under data/research/killmon/append/
so the commit is built on origin's blobs plus exactly those bytes.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from . import common as C

REG = "290e05a"
RISKIN_OUT = C.ROOT / "data" / "research" / "riskin"


def _origin_registry() -> dict:
    import yaml

    txt = subprocess.run(["git", "show", "origin/main:research/hypotheses.yaml"], cwd=C.ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _capture(path: Path, size0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(size0)
        b = f.read()
    with C.guard(C.OUT / "append" / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def _metrics(hid: str, programme: str, payload: dict, bug: bool = False) -> dict:
    return {"result": "descriptive", "bug": bug, "descriptive": True, "registered": REG, "family": "DESKAUD", "programme": programme,
            "tier3a": False, "tier3a_eligible": False, **payload}


def _items_riskin() -> list[tuple]:
    liq = json.loads((RISKIN_OUT / "D-LIQ-STOP.json").read_text(encoding="utf-8"))
    bind = json.loads((RISKIN_OUT / "D-RISKCFG-BIND.json").read_text(encoding="utf-8"))
    tr = liq["trades"]
    beyond = [t["id"] for t in tr if t["initial_base"]["stop_beyond_liq"]]
    slip = [t["id"] for t in tr if t["initial_base"]["gap_below_stop_slip"]]
    gaps = sorted((t["initial_base"]["gap_pct"], t["symbol"], t["id"]) for t in tr)
    liq_trades = [{k: t[k] for k in ("id", "symbol", "side", "status", "leverage", "mmr", "mmr_source")} | {
        "stop_dist_pct": t["initial_base"]["stop_dist_pct"], "liq_dist_pct": t["initial_base"]["liq_dist_pct"], "gap_pct": t["initial_base"]["gap_pct"],
        "gap_pct_fee_arm": t["initial_fee"]["gap_pct"], "beyond": t["initial_base"]["stop_beyond_liq"], "slip_flag": t["initial_base"]["gap_below_stop_slip"],
        "cross_bucket": t["cross"].get("bucket_bot_positions"), "cross_bucket_with_foreign": t["cross"].get("bucket_with_foreign")} for t in tr]
    return [
        ("D-LIQ-STOP", "RISKIN", {"code": liq["code"], "caps": liq["caps"], "trades": liq_trades, "worst_case": {k: v for k, v in liq["worst_case"].items()}},
         f"RISKIN D-LIQ-STOP descriptive: no liquidation-distance check in at-risk / atx live; margin mode never set or read (UTA default cross, inferred); "
         f"leverage min(10, max); {len(tr)} filled live trades: isolated-margin stop beyond liquidation {len(beyond)} ({', '.join(beyond)}), gap below the "
         f"tier stop slip {len(slip)}; smallest gaps {', '.join(f'{s} {g:+.2f} %' for g, s, _ in gaps[:3])}; cross-margin move to account liquidation >= 20x "
         f"the stop for every trade; {liq['worst_case']['share_cap_beyond_isolated_liq']:.3f} of {liq['worst_case']['n_symbols']} LQ2 symbols have an isolated "
         f"liquidation inside the 10 % live stop cap", "data/research/riskin/D-LIQ-STOP.json"),
        ("D-RISKCFG-BIND", "RISKIN", {"by_source": bind["by_source"], "slot_replacement_hurdle_r": bind["slot_replacement_hurdle_r"], "min_obs_fail_closed": bind["min_obs_fail_closed"]},
         "RISKIN D-RISKCFG-BIND descriptive: " + "; ".join(f"{s} {v['decisions']} decisions ({v['rejected']} rejected)" for s, v in bind["by_source"].items())
         + "; slot_replacement_hurdle_r inert (should_replace has no caller)", "data/research/riskin/D-RISKCFG-BIND.json"),
    ]


def _items_killmon() -> list[tuple]:
    ks = C.load("D-KILL-COHORT_SEQ.json")
    k1 = C.load("D-K1-OC.json")
    sc = C.load("D-STOPCAP-ORDER.json")
    return [
        ("D-KILL-COHORT", "KILLMON", {"premise_all_ok": ks["premise_all_ok"], "premise": ks["premise"], "cohort": ks["cohort"]},
         "KILLMON D-KILL-COHORT descriptive: " + "; ".join(
             f"{s} +0.10: P(kill by 300 check) a {ks['cohort'][s]['m_+0.10']['a']['P_kill_by_300_check']:.3f} b {ks['cohort'][s]['m_+0.10']['b']['P_kill_by_300_check']:.3f} "
             f"c {ks['cohort'][s]['m_+0.10']['c']['P_kill_by_300_check']:.3f} d {ks['cohort'][s]['m_+0.10']['d']['P_kill_by_300_check']:.3f}" for s in ks["cohort"]),
         "data/research/killmon/D-KILL-COHORT_SEQ.json"),
        ("D-KILL-SEQ", "KILLMON", {"seq": ks["seq"]},
         "KILLMON D-KILL-SEQ descriptive: " + "; ".join(
             f"{s} SPRT c {v['sprt_c']:.1f}: P(kill) +0.10 {v['by_m']['m_+0.10']['sprt']['P_kill']:.3f}, -0.30 {v['by_m']['m_-0.30']['sprt']['P_kill']:.3f}; "
             f"GS b {v['gs_b_sim']:.2f}: -0.30 {v['by_m']['m_-0.30']['gs_sim_b']['P_kill']:.3f}" for s, v in ks["seq"].items()),
         "data/research/killmon/D-KILL-COHORT_SEQ.json"),
        ("D-K1-OC", "KILLMON", k1,
         f"KILLMON D-K1-OC descriptive: K1 crypto P(fires | +0.10) coded {k1['K1_crypto']['m']['m_+0.10']['P_fires_coded']:.3f}, entry cohort "
         f"{k1['K1_crypto']['m']['m_+0.10']['P_fires_entry_cohort']:.3f}, P(100th exit within 181 d) {k1['K1_crypto']['m']['m_+0.10']['P_100th_exit_within_181d']:.3f}; "
         f"K1 FUT P(fires | 0.47) {k1['K1_FUT']['by_S']['+0.47']['P_K1_fires']:.4f}; K2 FcP P(DD > 18.11 % in 181 d | S_d3) "
         f"{k1['K2']['bases']['v1cP_official_shape']['days']['181']['S_d3']['P_K2_FcP_18.11']:.4f}", "data/research/killmon/D-K1-OC.json"),
        ("D-STOPCAP-ORDER", "KILLMON", {"premise": sc["premise"], "segments": {seg: {"statistic_monday": v["statistic_monday"], "end_monday": v["end_monday"],
                                                                                   "variants": {k: {kk: vv for kk, vv in x.items() if kk != "path"} for k, x in v["variants"].items()}}
                                                                             for seg, v in sc["segments"].items()}},
         "KILLMON D-STOPCAP-ORDER descriptive: IS cap at the statistic Monday " + ", ".join(
             f"{k} {x['at_statistic']['cap']:.2f}" for k, x in sc["segments"]["IS"]["variants"].items()), "data/research/killmon/D-STOPCAP-ORDER.json"),
    ]


def rows(which: str) -> list[dict]:
    from ai_trader.research import hypotheses as H

    items = _items_riskin() if which == "riskin" else _items_killmon()
    out_rows = []
    reg = _origin_registry()
    rf = C.ROOT / "research" / "hypotheses_results.jsonl"
    old = H.registry
    H.registry = lambda: reg
    try:
        for hid, prog, payload, note, data in items:
            if hid not in reg:
                raise KeyError(f"{hid} not on origin's registry")
            s0 = rf.stat().st_size if rf.exists() else 0
            out_rows.append(H.record(hid, "pooled", "inconclusive", C.jsonable(_metrics(hid, prog, payload)), note=note, data=data))
            _capture(rf, s0, f"{which}_results.append")
    finally:
        H.registry = old
    return out_rows


def diary(kind: str, title: str, body: str, hyps: list[str], prefix: str = "") -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    dd = C.ROOT / "research" / "diary"
    md, ix = dd / f"{now():%Y-%m-%d}.md", dd / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=["KILLMON", "RISKIN"], hypotheses=hyps)
    _capture(md, s_md, f"{prefix}{md.name}.append")
    _capture(ix, s_ix, f"{prefix}index.jsonl.append")
    return row


if __name__ == "__main__":
    if sys.argv[1] == "rows":
        for r in rows(sys.argv[2]):
            print(r["id"] if "id" in r else r.get("hypothesis"), "recorded")
    elif sys.argv[1] == "diary":
        diary(sys.argv[2], sys.argv[3], Path(sys.argv[4]).read_text(encoding="utf-8").strip(), sys.argv[5].split(","), sys.argv[6] if len(sys.argv) > 6 else "")
        print("diary entry written")
