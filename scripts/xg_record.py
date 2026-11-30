"""XG verdicts from data/research/xg/stage1.json (and stage2.json when present), with Holm within each registered family
and BH over all registered tests as a sensitivity. Prints the table; with --write records every cell (both segments) via
ai_trader.research.hypotheses.record. Run the write under the results lock:

    .venv/Scripts/python.exe scripts/ops/governor.py lock results -- .venv/Scripts/python.exe scripts/xg_record.py --write
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ai_trader.research import xg  # noqa: E402

OUT = ROOT / "data" / "research" / "xg"
FAMILIES = {
    "xg_level": ["H-XG-1", "H-XG-21:s2", "H-XG-21:s3"],
    "xg_mr": ["H-XG-2", "H-XG-4", "H-XG-22:s2", "H-XG-22:s3"],
    "xg_drivers": ["H-XG-3"],
    "xg_carry": ["H-XG-5", "H-XG-6", "H-XG-20", "H-XG-23"],
    "xg_print": ["H-XG-7:XAUUSDT", "H-XG-7:XAUTUSDT", "H-XG-7:PAXGUSDT"],
    "xg_closed": ["H-XG-8", "H-XG-9", "H-XG-10", "H-XG-11"],
    "xg_tick": ["H-XG-12", "H-XG-13", "H-XG-14", "H-XG-15", "H-XG-16:1k", "H-XG-16:5k", "H-XG-16:20k"],
    "xg_dated": ["H-XG-17", "H-XG-18", "H-XG-19"],
    "xg_usdc": ["H-XG-24:XAUT", "H-XG-24:PAXG"],
    "xg_event": ["H-XG-25", "H-XG-26", "H-XG-27"],
}


def _p(x) -> float:
    return 1.0 if x is None or (isinstance(x, float) and not math.isfinite(x)) else float(x)


def f(x, nd=2):
    if x is None:
        return "-"
    if isinstance(x, float) and not math.isfinite(x):
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def g(d: dict, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def trade_cell(c: dict, i: dict, n_min: int, need_ins: bool = True, ins_if_traded: bool = False) -> dict:
    """Generic trade-P&L cell: p = one-sided bootstrap p (mean > 0) on clean_holdout."""
    n = c.get("n", 0) or 0
    ni = i.get("n", 0) or 0
    ins_ok = (i.get("mean", float("nan")) > 0) if ni else (ins_if_traded or not need_ins)
    return {"p": c.get("p_gt0") if n else None, "cond": n >= n_min and bool(ins_ok),
            "contra": bool(n >= n_min and c.get("p_lt0", 1) < 0.05),  # a contradiction also needs the registered minimum sample
            "why": f"clean n={n} mean={f(c.get('mean'))} [{f(c.get('lo95'))}, {f(c.get('hi95'))}] bp; in-sample n={ni} mean={f(i.get('mean'))}"}


def ts_cell(c: dict, i: dict, direction: str = "gt") -> dict:
    """Newey-West mean cell (direction of the registered sign)."""
    if not c or c.get("n", 0) < 3:
        return {"p": None, "cond": False, "contra": False, "why": "no data"}
    if direction == "gt":
        p, contra, ins = c.get("p_gt0"), c.get("p_lt0", 1) < 0.05, (i.get("mean") or -1) > 0
    else:
        p, contra, ins = c.get("p_lt0"), c.get("p_gt0", 1) < 0.05, (i.get("mean") or 1) < 0
    return {"p": p, "cond": bool(ins), "contra": bool(contra),
            "why": f"clean mean={f(c.get('mean'), 3)} t={f(c.get('t'))} n={c.get('n')}; in-sample mean={f(i.get('mean'), 3)} n={i.get('n')}"}


def cells_stage1(R: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    # levels
    for hid, sp in (("H-XG-1", "s1"), ("H-XG-21:s2", "s2"), ("H-XG-21:s3", "s3")):
        r = R["level"][sp]
        c, i = r["clean_holdout"], r["llm_in_sample"]
        hc, hi = c.get("half_life", {}), i.get("half_life", {})
        enough = c["weeks"] >= 8 and i["weeks"] >= 8
        out[hid] = {"p": c["p_gt"] if enough else None,
                    "cond": enough and hc.get("hl_hi95", math.inf) < 240 and (i["share"] or 0) > 0.5 and hi.get("half_life_min", math.inf) < 240,
                    "contra": enough and (c["p_lt"] < 0.05 or hc.get("hl_lo95", 0) > 1440),
                    "why": f"clean weeks {c['pass']}/{c['weeks']} pass, half-life {f(hc.get('half_life_min'), 0)} min [{f(hc.get('hl_lo95'), 0)}, {f(hc.get('hl_hi95'), 0)}]; in-sample {i['pass']}/{i['weeks']}, hl {f(hi.get('half_life_min'), 0)}",
                    "metrics": {"clean_holdout": _strip(c), "llm_in_sample": _strip(i)}}
    # mean reversion
    m = R["mr"]
    for hid, node in (("H-XG-2", m["s1"]["primary"]), ("H-XG-22:s2", m["s2"]["primary"]), ("H-XG-22:s3", m["s3"]["primary"])):
        out[hid] = trade_cell(node["clean_holdout"], node["llm_in_sample"], 20) | {"metrics": node}
    h = R["hour"]["trades"]
    out["H-XG-4"] = trade_cell(h["clean_holdout"], h["llm_in_sample"], 20, ins_if_traded=True) | {"metrics": {"trades": h, "folds": R["hour"]["folds"]}}
    # decomposition
    d = R["decomp"]
    c, i = d.get("clean_holdout", {}), d.get("llm_in_sample", {})
    enough = c.get("days", 0) >= 40 and i.get("days", 0) >= 40
    out["H-XG-3"] = {"p": c.get("p_gt") if enough else None, "cond": enough and g(i, "shares", "I", default=0) > 0.5,
                     "contra": enough and c.get("I_share_hi95", 1) < 0.5,
                     "why": f"clean I share {f(g(c, 'shares', 'I'))} [{f(c.get('I_share_lo95'))}, {f(c.get('I_share_hi95'))}], pT {f(g(c, 'shares', 'pT'))}, -pX {f(g(c, 'shares', 'pX'))}; in-sample I {f(g(i, 'shares', 'I'))}",
                     "metrics": {k: v for k, v in d.items()}}
    # carry
    for hid, node in (("H-XG-5", R["carry"]["s1"]), ("H-XG-23", R["carry"]["s2"]), ("H-XG-6", R["carry_trade"]), ("H-XG-20", R["spot_carry"])):
        out[hid] = ts_cell(node.get("clean_holdout", {}), node.get("llm_in_sample", {}), "gt") | {"metrics": node}
    # pre-print
    for sym in ("XAUUSDT", "XAUTUSDT", "PAXGUSDT"):
        node = R["preprint"][sym]
        out[f"H-XG-7:{sym}"] = ts_cell(node.get("clean_holdout", {}), node.get("llm_in_sample", {}), "lt") | {"metrics": node}
    # closed hours
    for hid, kind, nmin in (("H-XG-8", "weekend", 8), ("H-XG-9", "daily", 30)):
        c, i = g(R, "closed", kind, "clean_holdout", "ols_T", default={}), g(R, "closed", kind, "llm_in_sample", "ols_T", default={})
        enough = c.get("n", 0) >= nmin and i.get("n", 0) >= nmin
        out[hid] = {"p": c.get("p_gt") if enough else None,
                    "cond": enough and c.get("r2", 0) >= 0.5 and i.get("b", 0) > 0.5,
                    "contra": enough and c.get("b_hi95", 9) < 0.5,
                    "why": f"clean b={f(c.get('b'))} (se {f(c.get('se'))}) R2={f(c.get('r2'))} n={c.get('n')}; in-sample b={f(i.get('b'))} R2={f(i.get('r2'))} n={i.get('n')}",
                    "metrics": {"clean_holdout": g(R, "closed", kind, "clean_holdout"), "llm_in_sample": g(R, "closed", kind, "llm_in_sample"),
                                "forward": g(R, "closed", kind, "forward")}}
    c, i = g(R, "closed", "weekend", "clean_holdout", "h10", default={}), g(R, "closed", "weekend", "llm_in_sample", "h10", default={})
    enough = c.get("qualifying", 0) >= 8 and i.get("qualifying", 0) >= 8
    out["H-XG-10"] = {"p": g(c, "ratio", "p_gt") if enough else None,
                      "cond": enough and _p(c.get("halving_p_gt")) < 0.05 and g(i, "ratio", "ratio", default=0) > 0.5 and (i.get("halving_share") or 0) > 0.5,
                      "contra": enough and g(c, "ratio", "hi95", default=9) < 0.5,
                      "why": f"clean ratio {f(g(c, 'ratio', 'ratio'))} [{f(g(c, 'ratio', 'lo95'))}, {f(g(c, 'ratio', 'hi95'))}], halving {f(c.get('halving_share'))}, qualifying {c.get('qualifying')}; in-sample ratio {f(g(i, 'ratio', 'ratio'))} qualifying {i.get('qualifying')}",
                      "metrics": {"clean_holdout": c, "llm_in_sample": i}}
    c, i = g(R, "closed", "weekend", "clean_holdout", "h11", default={}), g(R, "closed", "weekend", "llm_in_sample", "h11", default={})
    out["H-XG-11"] = trade_cell(c, i, 8) | {"metrics": {"clean_holdout": c, "llm_in_sample": i, "daily_break_sensitivity": g(R, "closed", "daily")}}
    # dated futures
    dd = R.get("dated", {})
    for hid, key in (("H-XG-17", "h17"), ("H-XG-18", "h18"), ("H-XG-19", "h19")):
        node = dd.get(key, {})
        out[hid] = trade_cell(node.get("clean_holdout", {}), node.get("llm_in_sample", {}), 10, ins_if_traded=True) | {"metrics": {key: node}}
    # usdc
    for k in ("XAUT", "PAXG"):
        c, i = g(R, "usdc", k, "clean_holdout", default={}), g(R, "usdc", k, "llm_in_sample", default={})
        out[f"H-XG-24:{k}"] = {"p": c.get("tost_p"), "cond": abs(i.get("mean", 99)) < 3 if i.get("n", 0) >= 100 else True,
                               "contra": min(c.get("p_gt3", 1), c.get("p_ltm3", 1)) < 0.05,
                               "why": f"clean mean e {f(c.get('mean'))} bp (se {f(c.get('se'))}), median {f(c.get('median'))}, p5/p95 {f(c.get('p5'))}/{f(c.get('p95'))}; in-sample mean {f(i.get('mean'))}",
                               "metrics": {"clean_holdout": c, "llm_in_sample": i}}
    # events
    ev = R.get("events", {})
    c, i = ev.get("clean_holdout", {}), ev.get("llm_in_sample", {})
    enough = c.get("events", 0) >= 8 and i.get("events", 0) >= 8
    out["H-XG-25"] = {"p": g(c, "ratio", "p_gt") if enough else None, "cond": enough and g(i, "ratio", "ratio", default=0) > 1,
                      "contra": enough and g(c, "ratio", "hi95", default=9) < 1,
                      "why": f"clean ratio {f(g(c, 'ratio', 'ratio'))} [{f(g(c, 'ratio', 'lo95'))}, {f(g(c, 'ratio', 'hi95'))}] events {c.get('events')}; in-sample {f(g(i, 'ratio', 'ratio'))} events {i.get('events')}",
                      "metrics": {"clean_holdout": c, "llm_in_sample": i}}
    out["H-XG-26"] = trade_cell(c.get("h26", {}), i.get("h26", {}), 8) | {"metrics": {"clean_holdout": c.get("h26"), "llm_in_sample": i.get("h26")}}
    lq = R.get("liq", {})
    ex = lq.get("excess", {})
    out["H-XG-27"] = {"p": ex.get("p_gt0") if lq.get("cascades", 0) else None,
                      "cond": lq.get("cascades", 0) >= 10 and _p(lq.get("halving_p_gt")) < 0.05,
                      "contra": lq.get("cascades", 0) >= 10 and ex.get("hi95", 9) < 0,
                      "why": f"cascades {lq.get('cascades')} in {lq.get('record')}; excess |dev| {f(ex.get('mean'))} [{f(ex.get('lo95'))}, {f(ex.get('hi95'))}] bp; halving share {f(lq.get('halving_share'))}",
                      "metrics": {k: v for k, v in lq.items() if k != "rows"} | {"rows": lq.get("rows", [])[:50]}}
    return out


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "week_rows"} | {"week_rows": d.get("week_rows", [])}


def ins_verdict(k: str, c: dict) -> tuple[str, str]:
    """llm_in_sample row: that segment's own registered one-sided test at 5% (no Holm; consistency rules do not apply)."""
    if "ins" in c:  # stage-2 cells carry their own in-sample verdict
        return c["ins"]
    det = c.get("metrics", {})
    hid = k.split(":")[0]
    try:
        if hid in ("H-XG-1", "H-XG-21"):
            i = det["llm_in_sample"]
            ok = i["weeks"] >= 8
            hl = i.get("half_life", {})
            if ok and (i["p_lt"] < 0.05 or hl.get("hl_lo95", 0) > 1440):
                return "contradicts", "in-sample mirror test"
            if ok and i["p_gt"] < 0.05 and hl.get("hl_hi95", 1e9) < 240:
                return "supports", "in-sample own test"
            return "inconclusive", "in-sample own test"
        if hid in ("H-XG-2", "H-XG-22", "H-XG-4", "H-XG-11", "H-XG-17", "H-XG-18", "H-XG-19", "H-XG-26"):
            i = det.get("llm_in_sample") or det.get("trades", {}).get("llm_in_sample") or next(
                (v.get("llm_in_sample") for v in det.values() if isinstance(v, dict) and "llm_in_sample" in v), {}) or {}
            n = i.get("n", 0) or 0
            if not n:
                return "inconclusive", "no in-sample trades"
            if i.get("p_lt0", 1) < 0.05:
                return "contradicts", f"in-sample n={n} mean={f(i.get('mean'))}"
            if i.get("p_gt0", 1) < 0.05:
                return "supports", f"in-sample n={n} mean={f(i.get('mean'))}"
            return "inconclusive", f"in-sample n={n} mean={f(i.get('mean'))}"
        if hid in ("H-XG-5", "H-XG-6", "H-XG-20", "H-XG-23", "H-XG-7"):
            i = det.get("llm_in_sample", {})
            if not i or i.get("n", 0) < 3:
                return "inconclusive", "no in-sample data"
            gt = hid != "H-XG-7"
            if _p(i.get("p_lt0") if gt else i.get("p_gt0")) < 0.05:
                return "contradicts", f"in-sample mean={f(i.get('mean'), 3)} t={f(i.get('t'))}"
            if _p(i.get("p_gt0") if gt else i.get("p_lt0")) < 0.05:
                return "supports", f"in-sample mean={f(i.get('mean'), 3)} t={f(i.get('t'))}"
            return "inconclusive", f"in-sample mean={f(i.get('mean'), 3)} t={f(i.get('t'))}"
        if hid in ("H-XG-8", "H-XG-9"):
            i = det["llm_in_sample"]["ols_T"]
            nmin = 8 if hid == "H-XG-8" else 30
            if i.get("n", 0) < nmin:
                return "inconclusive", "too few closures"
            if i.get("b_hi95", 9) < 0.5:
                return "contradicts", f"in-sample b={f(i.get('b'))}"
            if i.get("p_gt", 1) < 0.05 and i.get("r2", 0) >= 0.5:
                return "supports", f"in-sample b={f(i.get('b'))} R2={f(i.get('r2'))}"
            return "inconclusive", f"in-sample b={f(i.get('b'))} R2={f(i.get('r2'))}"
        if hid == "H-XG-10":
            i = det["llm_in_sample"]
            if i.get("qualifying", 0) < 8:
                return "inconclusive", f"qualifying weekends {i.get('qualifying')} < 8"
            if g(i, "ratio", "hi95", default=9) < 0.5:
                return "contradicts", "in-sample ratio upper bound < 0.5"
            if g(i, "ratio", "p_gt", default=1) < 0.05 and _p(i.get("halving_p_gt")) < 0.05:
                return "supports", "in-sample own test"
            return "inconclusive", f"in-sample ratio {f(g(i, 'ratio', 'ratio'))}"
        if hid == "H-XG-3":
            i = det.get("llm_in_sample", {})
            if i.get("days", 0) < 40:
                return "inconclusive", "too few days"
            if i.get("I_share_hi95", 1) < 0.5:
                return "contradicts", "in-sample I share upper bound < 0.5"
            if i.get("p_gt", 1) < 0.05:
                return "supports", f"in-sample I share {f(g(i, 'shares', 'I'))}"
            return "inconclusive", f"in-sample I share {f(g(i, 'shares', 'I'))}"
        if hid == "H-XG-24":
            i = det.get("llm_in_sample", {})
            if i.get("n", 0) < 100:
                return "inconclusive", "no in-sample data"
            if min(i.get("p_gt3", 1), i.get("p_ltm3", 1)) < 0.05:
                return "contradicts", f"in-sample mean {f(i.get('mean'))}"
            if i.get("tost_p", 1) < 0.05:
                return "supports", f"in-sample mean {f(i.get('mean'))}"
            return "inconclusive", f"in-sample mean {f(i.get('mean'))}"
        if hid == "H-XG-25":
            i = det.get("llm_in_sample", {})
            if i.get("events", 0) < 8:
                return "inconclusive", "too few events"
            if g(i, "ratio", "hi95", default=9) < 1:
                return "contradicts", "in-sample ratio upper bound < 1"
            if g(i, "ratio", "p_gt", default=1) < 0.05:
                return "supports", f"in-sample ratio {f(g(i, 'ratio', 'ratio'))}"
            return "inconclusive", f"in-sample ratio {f(g(i, 'ratio', 'ratio'))}"
    except (KeyError, TypeError, IndexError):
        return "inconclusive", "no in-sample data"
    return "inconclusive", "no in-sample segment for this test"


def decide(cells: dict[str, dict]) -> dict[str, dict]:
    allp = {}
    for fam, ids in FAMILIES.items():
        pv = {k: (cells[k]["p"] if k in cells and cells[k]["p"] is not None and math.isfinite(cells[k]["p"]) else 1.0) for k in ids}
        hm = xg.holm(pv)
        for k in ids:
            allp[k] = pv[k]
            if k not in cells:
                continue
            c = cells[k]
            c["family"], c["holm"] = fam, hm[k]
            if c["contra"]:
                c["verdict"] = "contradicts"
            elif hm[k]["reject"] and c["cond"]:
                c["verdict"] = "supports"
            else:
                c["verdict"] = "inconclusive"
    bhr = xg.bh(allp)
    for k, c in cells.items():
        c["bh"] = bhr.get(k)
    return cells


def segment_verdict(c: dict) -> str:
    return c["verdict"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    R = json.loads((OUT / "stage1.json").read_text(encoding="utf-8"))
    cells = cells_stage1(R)
    s2 = OUT / "stage2.json"
    if s2.exists():
        from xg_stage2 import cells_stage2  # noqa: PLC0415
        cells.update(cells_stage2(json.loads(s2.read_text(encoding="utf-8"))))
    cells = decide(cells)
    for fam, ids in FAMILIES.items():
        for k in ids:
            if k in cells:
                c = cells[k]
                iv, _ = ins_verdict(k, c)
                print(f"{fam:10s} {k:16s} {c['verdict']:12s} (ins {iv:12s}) p={f(c['p'], 4)} holm={f(c['holm']['p_holm'], 4)} | {c['why']}")
    (OUT / "verdicts.json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "metrics"} for k, v in cells.items()},
                                                  indent=1, default=str))
    if a.write:
        from ai_trader.research.hypotheses import record  # noqa: PLC0415
        done = set()
        prev = ROOT / "research" / "hypotheses_results.jsonl"
        for line in prev.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("id", "").startswith("H-XG-"):
                done.add((r["id"], r.get("metrics", {}).get("cell"), r["segment"]))
        n = 0
        for k, c in cells.items():
            hid, _, cell = k.partition(":")
            if (hid, cell or None, "clean_holdout") in done:
                continue
            data = c.get("data", "Bybit public REST 1 m klines (last / mark / index / premium), funding, OI, dated futures, spot; data/research/xg/rest")
            metrics = {"cell": cell or None, "family": c["family"], "p_one_sided": c["p"], "holm": c["holm"], "bh": c["bh"],
                       "summary": c["why"], "detail": c["metrics"]}
            record(hid, "clean_holdout", c["verdict"], json.loads(json.dumps(metrics, default=str)), note=c.get("note", ""), data=data)
            n += 1
            iv, iwhy = ins_verdict(k, c)
            tick = k.startswith(("H-XG-12", "H-XG-13", "H-XG-14", "H-XG-15", "H-XG-16"))
            want_ins = (c.get("has_ins") if tick else not k.startswith("H-XG-27"))
            if (hid, cell or None, "llm_in_sample") not in done and want_ins:
                record(hid, "llm_in_sample", iv, json.loads(json.dumps({"cell": cell or None, "family": c["family"], "summary": iwhy,
                                                                        "rule": "the segment's own one-sided test at 5%, no Holm"}, default=str)),
                       note="llm_in_sample row: consistency check only; the verdict is the clean_holdout row", data=data)
                n += 1
        print(f"recorded {n} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
