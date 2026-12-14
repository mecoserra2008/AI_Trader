"""VOLTF report tables: renders data/research/voltf/eval.json into markdown blocks for research/reports/voltf_2026-12-13.md.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.voltf_report > data/research/voltf/tables.md
"""

from __future__ import annotations

import json
import math

from ai_trader.research import voltf_data as V
from ai_trader.research.voltf_verdicts import verdicts

HS = ("30m", "1h", "4h", "24h")
FREQS = ("5m", "15m", "1h", "4h")
SEGS = ("llm_in_sample", "clean_holdout")
SG = {"llm_in_sample": "IS", "clean_holdout": "HO"}


def f(x, d: int = 3, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def stage1(ev: dict) -> str:
    s1 = ev["stage1"]
    rows = []
    for h in HS:
        for sg in SEGS:
            r = s1[h][sg]
            q = r["qlike"]
            dm = r["dm"]
            g = r["garch_d8"]
            rows.append([h, SG[sg], f"{r['n_common']:,}", *(f(q[m], 3, False) for m in ("M0", "M1", "M2", "M3", "M4")),
                         f"{f(dm['M2_vs_M0'].get('rel', float('nan')) * 100, 1)}% (t {f(dm['M2_vs_M0'].get('t'), 1)})",
                         f"{f(dm['M3_vs_M2'].get('rel', float('nan')) * 100, 1)}% (t {f(dm['M3_vs_M2'].get('t'), 1)})",
                         f"{f(dm['M4_vs_M3'].get('rel', float('nan')) * 100, 1)}% (t {f(dm['M4_vs_M3'].get('t'), 1)})",
                         f"{f(g['qlike']['M2'], 3, False)} / {f(g['qlike']['M5'], 3, False)} / {f(g['qlike']['M6'], 3, False)}"])
    return table(["h", "seg", "n", "QLIKE M0 EWMA", "M1 HAR", "M2 +diurnal", "M3 RS-J-L", "M4 +GK", "M2 vs M0", "M3 vs M2", "M4 vs M3",
                  "D8 QLIKE M2 / GARCH / GJR"], rows)


def prob(ev: dict) -> str:
    rows = []
    for h in HS:
        for sg in SEGS:
            p = ev["stage1"][h][sg]["prob"]
            rows.append([h, SG[sg], f"{p['n']:,}", f(p["up_rate"], 3, False), *(f(p["logloss"][k], 4, False) for k in ("P0", "P1", "P2")),
                         *(f(p["brier"][k], 4, False) for k in ("P0", "P1", "P2")), f(p["P1_vs_P0"].get("t"), 1), f(p["P2_vs_P1"].get("t"), 1),
                         f(p["rel"]["P2"].get("ece"), 3, False), f(p["share_p2_gt_05"], 2, False)])
    return table(["h", "seg", "n", "UP rate", "logloss P0", "P1", "P2", "Brier P0", "P1", "P2", "t P1 vs P0", "t P2 vs P1", "ECE P2", "share P2>0.5"], rows)


def grid(ev: dict, key: str = "grid") -> str:
    rows = []
    for fq, g in ev[key].items():
        for sg in SEGS:
            if sg not in g:
                continue
            r = g[sg]
            c = r["cond_50"]
            s = r["sr_G50_vs_U"]
            rows.append([fq, SG[sg], f"{r['days']}", f"{f(r['U']['mean_r'])} [{f(r['U']['lo95'], 2)}, {f(r['U']['hi95'], 2)}]", f"{r['U']['n']:,}",
                         f(r["U"]["mean_vsr"], 3), f(r["G50"]["mean_r"]), f(r["A50"]["mean_r"]), f(r["Gmed"]["mean_r"]), f(r["Amed"]["mean_r"]),
                         f"{f(c['diff'])} (t {f(c['t'], 1)})", f"{f(r['cond_med']['diff'])} (t {f(r['cond_med']['t'], 1)})",
                         f"{f(s['sr_b_ann'], 2)} -> {f(s['sr_a_ann'], 2)} (t {f(s['t'], 1)})"])
    return table(["bar", "seg", "days", "U mean R [95% CI]", "U trades", "U vsr", "G50", "A50", "Gmed", "Amed", "R(p>.5)-R(p<=.5)", "same at median",
                  "EW SR U -> G50"], rows)


def breakdown(ev: dict, by: str) -> str:
    vals = sorted(ev["grid"]["4h"]["llm_in_sample"]["breakdown"][by])
    rows = []
    for v in vals:
        row = [v]
        for fq in FREQS:
            for sg in SEGS:
                d = ev["grid"][fq].get(sg, {}).get("breakdown", {}).get(by, {}).get(v)
                row.append(f"{f(d['U']['mean_r'], 2)} / {f(d['cond_50']['diff'], 2)} ({f(d['cond_50']['t'], 1)})" if d else "n/a")
        rows.append(row)
    return table([by] + [f"{fq} {SG[sg]}" for fq in FREQS for sg in SEGS], rows)


def spec(ev: dict) -> str:
    rows = []
    for sig in ("zoo_ew", "tsmom_30d"):
        for sg in SEGS:
            d = ev["spec"][sig].get(sg)
            if not d:
                continue
            p = d["paired"]
            rows.append([sig, SG[sg], f"{f(d['U']['mean_r'])} ({d['U']['n']})", *(f"{f(p[m]['diff'])} (t {f(p[m]['t'], 1)}, n {p[m]['n']})" for m in ("G50", "A50", "H50")),
                         f"{f(d['cond_50']['diff'])} (t {f(d['cond_50']['t'], 1)})", f"{f(d['sr_H50_vs_U']['diff_ann'], 2)} (t {f(d['sr_H50_vs_U']['t'], 1)})",
                         f(p["_spa"]["p"], 2, False)])
    return table(["spec", "seg", "U mean R (n)", "G50 - U", "A50 - U", "H50 - U", "R(p>.5)-R(p<=.5) in U", "SR H50 - U (ann)", "SPA p (5 variants)"], rows)


def brk(ev: dict) -> str:
    rows = []
    for c in ev["brk"]["cfgs"]:
        row = [c]
        for sg in SEGS:
            d = ev["brk"][sg]["per_cfg"][c]
            row += [f"{f(d['U'][0])} ({d['U'][1]:,})", f(d["G50"][0]), f(d["A50"][0])]
        rows.append(row)
    rows.append(["pooled"] + sum(([f(ev["brk"][sg]["U"]["mean_r"]), f(ev["brk"][sg]["G50"]["mean_r"]), f(ev["brk"][sg]["A50"]["mean_r"])] for sg in SEGS), []))
    return table(["config", "IS U (n)", "IS G50", "IS A50", "HO U (n)", "HO G50", "HO A50"], rows)


def verdict_table(ev: dict) -> str:
    import yaml

    reg = yaml.safe_load((V.ROOT / "research" / "hypotheses_pending" / "VOLTF.yaml").read_text(encoding="utf-8"))
    rows = []
    for k, d in verdicts(ev).items():
        v = d["v"]
        rows.append([k, reg[k]["title"], v.get("llm_in_sample", "-"), v.get("clean_holdout", "-"), v.get("pooled", "-")])
    return table(["id", "hypothesis", "llm_in_sample", "clean_holdout", "pooled"], rows)


def main() -> int:
    ev = json.loads((V.OUT / "eval.json").read_text(encoding="utf-8"))
    for title, fn in (("VERDICTS", verdict_table), ("STAGE1", stage1), ("PROB", prob), ("GRID", grid), ("SPEC", spec), ("BRK", brk)):
        print(f"\n<!-- {title} -->\n" + fn(ev))
    if ev.get("grid_T"):
        print("\n<!-- GRID_T -->\n" + grid(ev, "grid_T"))
    for by in ("family", "form", "n1", "group"):
        print(f"\n<!-- BREAKDOWN {by} -->\n" + breakdown(ev, by))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
