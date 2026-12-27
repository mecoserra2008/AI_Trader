"""O6FOMC result rows (one llm_in_sample and one clean_holdout row per registered id, failures and descriptive ids included).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.o6fomc.record [--write]
      -> data/research/o6fomc/result_rows.jsonl (always); appended to research/hypotheses_results.jsonl only with --write
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

from ai_trader.research.o6fomc import events as EV

RES = EV.ROOT / "research" / "hypotheses_results.jsonl"
NOTE = ("O6FOMC (registered c0b4a9c before any O6FOMC statistic); event dates = pre-published FOMC schedule "
        "(data/research/news/events/events.parquet, matches research.fomcbase 2026); event-date unit, NW lag 1; OPTW3 execution hierarchy")
DATA = "data/research/o6fomc/results.json; research/reports/o6fomc_2026-12-27.md"
SEGS = (("IS", "llm_in_sample"), ("HO", "clean_holdout"))
KEEP = ("n", "mean", "t", "p", "p_neg", "sd", "median", "wmean", "share_pos", "tloc_loc", "tloc_df", "mde80")


def _s(st: dict | None) -> dict:
    return {k: st.get(k) for k in KEEP if st and k in st} if st else {}


def rows(r: dict) -> list[dict]:
    ts = datetime.now(UTC).isoformat()
    S, V = r["stats"], r["verdicts"]
    out = []
    units = {"H-O6F-1": "pi (normal-day implied variances)", "H-O6F-1a": "IEV / w_bar", "H-O6F-1c": "log ratio", "H-O6F-2": "vega imbalance excess",
             "H-O6F-3a": "% of CAP per event (gross at mid, event - matched)", "H-O6F-M1": "% of CAP per event (net, real prints / model)",
             "H-O6F-M1b": "% of CAP per event", "H-O6F-M3": "% of CAP per event", "H-O6F-M1x": "% of CAP per event (event - matched)",
             "H-O6F-P1": "log RV ratio", "H-O6F-P2": "z (vol-standardised 24 h log return)"}
    for hid in ("H-O6F-1", "H-O6F-1a", "H-O6F-1c", "H-O6F-2", "H-O6F-3a", "H-O6F-M1", "H-O6F-M1x", "H-O6F-M1b", "H-O6F-M3", "H-O6F-P1", "H-O6F-P2"):
        for s, seg in SEGS:
            m = {"unit": units[hid], **_s(S[hid][s]), "bh_q_family": r["bh_q"].get(hid)}
            if hid in ("H-O6F-M1", "H-O6F-M1b", "H-O6F-M3"):
                mo = r["monetisation"][hid]
                m["all_model"] = _s(mo["modes"]["model"][s])
                m["model_x1.4"] = _s(mo["modes"]["model14"][s])
                m["print_240min"] = _s(mo["modes"]["hier240"][s])
                m["gross_mid"] = _s(mo["gross_mid"][s])
                m["unhedged"] = _s(mo["unhedged"][s])
                if s == "IS":
                    m["sub_IS_model"] = _s(mo["sub_IS_model"])
                    m["sub_IS_ticks"] = _s(mo["sub_IS_ticks"])
                    m["tier_3a"] = mo["verdict"].get("tier_3a")
            if hid == "H-O6F-M1" and s == "IS":
                m["dsr"] = r["dsr_M1"]
                m["n_trials_dsr"] = r["n_trials_dsr"]
            out.append({"ts": ts, "id": hid, "segment": seg, "verdict": V[hid]["verdict"], "metrics": m, "data": DATA, "note": NOTE})
    bk = r["H-O6F-BK"]
    for s, seg in SEGS:
        b = r["D-O6F-BKn"][bk["stream"]].get(s, {})
        out.append({"ts": ts, "id": "H-O6F-BK", "segment": seg, "verdict": bk["verdict"],
                    "metrics": {"stream": bk["stream"], "wf": b.get("wf"), "static": b.get("static"), "sharpe_v1c": b.get("sharpe_v1c"),
                                "on_share": b.get("on_share"), "gates_open": [g for g, x in (bk.get("gates") or {}).items() if x]},
                    "data": DATA, "note": NOTE + "; gate never opened -> walk-forward Delta 0"})
    desc = {
        "D-O6F-1d": lambda s: {"pi_subperiods": r["D-O6F-1d"]["pi"], "iev_subperiods": r["D-O6F-1d"]["iev"], "rev_subperiods": r["D-O6F-1d"]["rev"]},
        "D-O6F-1e": lambda s: {k: _s(v[s]) for k, v in r["D-O6F-1e"].items()},
        "D-O6F-2b": lambda s: {k: _s(v[s]) for k, v in r["D-O6F-2b"].items() if isinstance(v, dict) and s in v},
        "D-O6F-P3": lambda s: {k: _s(v[s]) for k, v in r["D-O6F-P3"].items() if isinstance(v, dict) and s in v},
        "D-O6F-BKn": lambda s: {k: {"wf": v.get(s, {}).get("wf"), "static": v.get(s, {}).get("static"), "corr": v.get("corr"),
                                    "corr_dd_days": v.get("corr_dd_days"), "gates_open": [g for g, x in v["gates"].items() if x]}
                                for k, v in r["D-O6F-BKn"].items()},
        "D-O6F-0": lambda s: {k: v for k, v in r["D-O6F-0"].items() if k.endswith("_" + s)},
        "D-O6F-N": lambda s: {**{k: _s(v[s]) for k, v in r["D-O6F-N"].items() if isinstance(v, dict) and s in v}, "bh_q_IS": r["D-O6F-N"]["bh_q_IS"]},
    }
    for hid, f in desc.items():
        for s, seg in SEGS:
            out.append({"ts": ts, "id": hid, "segment": seg, "verdict": "inconclusive", "metrics": {"descriptive": True, **f(s)},
                        "data": DATA, "note": NOTE + "; descriptive (no verdict; 'inconclusive' is the placeholder)"})
    return out


def main(write: bool = False) -> list[dict]:
    r = json.loads((EV.OUT / "results.json").read_text(encoding="utf-8"))
    rs = rows(r)
    txt = "".join(json.dumps(x) + "\n" for x in rs)
    (EV.OUT / "result_rows.jsonl").write_text(txt, encoding="utf-8")
    if write:
        with RES.open("a", encoding="utf-8") as f:
            f.write(txt)
    return rs


if __name__ == "__main__":
    rs = main("--write" in sys.argv)
    print(len(rs), "rows", sorted({x["id"] for x in rs}).__len__(), "ids")
