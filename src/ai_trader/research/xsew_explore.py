"""XSEW post-hoc controls (EXPLORATORY, labelled so; they decide nothing and re-use registered configs' inputs).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsew_explore prepare   (slim arrays + manifest)
    target/release/atx-xsew replay --manifest data/research/xsew/books/lake_4h_anti.manifest.json
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsew_explore analyse   -> data/research/xsew/explore.json

1. Anti-breakout control for the H-XSEW-9 cells that passed or nearly passed (4h Keltner B2, 4h Donchian B1): long names must
   NOT be in the breakout state of their direction (short names likewise). It thins the book like the breakout filter but
   with the opposite information. If the anti filter "improves" the net stream as much as the breakout, the registered
   support is mechanical (fewer trades in a cost-dominated grid), as in VOLTF.
2. Robust replacement of the registered constant-vol difference for sparse books (the frozen z construction blows up when a
   book is flat for 60 days): the mean over configs of per-config Sharpe differences, gross and net.
"""

from __future__ import annotations

import json

import numpy as np

from ai_trader.research import xsew_book as XB
from ai_trader.research import xsew_data as XD
from ai_trader.research import xsew_eval as XE
from ai_trader.research import xsew_features as XF

OUT = XD.OUT / "explore.json"
BRK = ("B1_20", "B1_55", "B2_1", "B2_2")


def build_slim(grid: str = "lake_4h") -> str:
    from ai_trader.research.voltf_rules import write_arrays

    d = XF.read_grid(grid)
    f = d["f64"]
    keep = ["ret", "fund", "sig", "beta", "ctk", "cmk", "tie", "elig_pit"] + [f"score_{a}" for a in XF.AGGS] + [f"brk_{b}" for b in BRK]
    f64 = {k: f[k] for k in keep}
    for a in XF.AGGS:
        s = f[f"score_{a}"]
        for b in BRK:
            st = f[f"brk_{b}"]
            f64[f"brk_ANTI_{b}_{a}"] = np.where((s > 0) & (st < 0.5), 1.0, np.where((s < 0) & (st > -0.5), -1.0, 0.0))
    name = f"{grid}_anti"
    write_arrays(XF.ARR / name, {k: np.ascontiguousarray(v, float).ravel() for k, v in f64.items()},
                 {k: np.ascontiguousarray(v, np.int64).ravel() for k, v in d["i64"].items()}, d["meta"])
    return name


def configs() -> list[dict]:
    out = []
    for a in XF.AGGS:
        for q in XB.QS:
            for w in XB.WTS:
                for n in XB.NEUT:
                    out.append(XB._c("pit", a, "S", None, q, w, n))
                    for b in BRK:
                        out.append(XB._c("pit", a, "S", b, q, w, n))
                        out.append(XB._c("pit", a, "S", f"ANTI_{b}_{a}", q, w, n))
    return out


def prepare(grid: str = "lake_4h") -> str:
    arr = build_slim(grid)
    cfgs = configs()
    hdr = json.loads((XF.ARR / f"{arr}.json").read_text(encoding="utf-8"))
    raw = np.fromfile((XF.ARR / arr).with_suffix(".bin"), dtype="<u1")
    off = 0
    for a in hdr["arrays"]:
        if a["name"] == "day":
            day = raw[off: off + 8 * a["len"]].view("<i8")
            break
        off += 8 * a["len"]
    del raw
    man = {"arrays": str(XF.ARR / arr), "out": str(XB.BOOKS / f"{grid}_anti"), "day0": int(day.min()), "n_days": int(day.max() - day.min() + 1),
           "min_names": XB.MIN_NAMES, "threads": 3,
           "configs": [{"univ": c["univ"], "ranker": c["ranker"], "mode": "S", "brk": c["brk"], "nondir": False, "q": c["q"], "iv": c["wt"] == "IV",
                        "bn": c["neut"] == "BN", "maker": False} for c in cfgs]}
    mp = XB.BOOKS / f"{grid}_anti.manifest.json"
    mp.write_text(json.dumps(man), encoding="utf-8")
    (XB.BOOKS / f"{grid}_anti.cfg.json").write_text(json.dumps([XB.cfg_id(c) for c in cfgs]), encoding="utf-8")
    return str(mp)


def analyse(grid: str = "lake_4h") -> dict:
    cfgs = configs()
    G = XE.Grid(f"{grid}_anti")
    start = XE.Grid(grid).start_day("pit")
    act = XE.span(G.days, start)
    seg = XE.segmask(G.days[act])
    res: dict = {"grid": grid, "label": "EXPLORATORY post-hoc control; decides nothing"}
    for b in BRK:
        cell: dict = {}
        for kind, tag in (("breakout", lambda a: b), ("anti", lambda a: f"ANTI_{b}_{a}")):  # noqa: B023
            d_net, d_gross, turn = {s: [] for s in seg}, {s: [] for s in seg}, []
            dz = []
            for c in cfgs:
                if c["brk"] is not None:
                    continue
                base = XB.cfg_id(c)
                alt = XB.cfg_id(dict(c, brk=tag(c["ranker"])))
                for s, m in seg.items():
                    for net, store in (("fund", d_net), ("gross", d_gross)):
                        xa, xb = G.b.stream(alt, "ls", net)[act][m], G.b.stream(base, "ls", net)[act][m]
                        store[s].append(XE.sharpe(xa) - XE.sharpe(xb))
                ia, ib = G.b.index[alt], G.b.index[base]
                turn.append(G.b.sums[ia, 4] / max(G.b.sums[ib, 4], 1e-12))
                dz.append(XE.const_vol(G.b.stream(alt)[act]) - XE.const_vol(G.b.stream(base)[act]))
            dzm = np.nanmean(np.column_stack(dz), axis=1)
            cell[kind] = {"turnover_ratio": float(np.mean(turn)),
                          **{s: {"dSR_net_mean": float(np.nanmean(d_net[s])), "dSR_gross_mean": float(np.nanmean(d_gross[s])),
                                 "share_net_pos": float(np.mean(np.array(d_net[s]) > 0)), "share_gross_pos": float(np.mean(np.array(d_gross[s]) > 0)),
                                 "registered_dz": XE.mstat(dzm[m])} for s, m in seg.items()}}
        res[b] = cell
    OUT.write_text(json.dumps(res, indent=1, default=XE._js), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "prepare":
        print(prepare())
        raise SystemExit(0)
    r = analyse()
    for b in BRK:
        for k in ("breakout", "anti"):
            v = r[b][k]
            print(b, k, "turn x%.2f" % v["turnover_ratio"], *[f"{s[:3]} dSRnet {v[s]['dSR_net_mean']:+.2f} dSRgross {v[s]['dSR_gross_mean']:+.2f} dz {v[s]['registered_dz']['mean']:+.3f} (t {v[s]['registered_dz']['t']:+.2f})" for s in XE.SEGS])
