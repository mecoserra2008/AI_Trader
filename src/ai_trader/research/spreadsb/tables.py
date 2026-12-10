"""SPREADSB markdown tables from summary.json / stress.json / quotes.json / ewy.json -> data/research/spreadsb/tables.md."""
from __future__ import annotations

import json

from ai_trader.research.spreadsb import ladder as LD

OUT = LD.OUT


def f(x, k=2, pct=False):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    try:
        return f"{100 * x:.{k - 1}f}%" if pct else f"{x:.{k}f}"
    except (TypeError, ValueError):
        return str(x)


def ladder_table(summ: dict) -> str:
    h = ("| strategy | var | Sharpe | CAGR | vol | Sortino | MaxDD | Calmar | hit | trades/d | n | turnover x/yr | cost share | "
         "MT i | ii_miss | TT | PO | NW p | DSR | HO Sharpe | HO n | HO PO |")
    out = [h, "|" + "---|" * h.count("|")[:-1] if False else "|" + "|".join(["---"] * (h.count("|") - 1)) + "|"]
    for r in summ["rows"]:
        out.append("| " + " | ".join([r["sid"], r["var"], f(r["sharpe"]), f(r["cagr"], 2, True), f(r["ann_vol"], 2, True),
                                      f(r["sortino"]), f(r["maxdd"], 2, True), f(r["calmar"]), f(r["hit_trades"]),
                                      f(r["trades_per_day"]), f(r["n_trades"]), f(r["turnover_x_year"], 0),
                                      f(r["cost_share"]), f(r["MT_i"]), f(r["ii_miss"]), f(r["TT"]), f(r["po"]),
                                      f(r["nw_p"], 3), f(r.get("dsr"), 3), f(r.get("ho_sharpe")), f(r.get("ho_n_trades")),
                                      f(r.get("ho_po"))]) + " |")
    return "\n".join(out)


def stress_tables(st: dict) -> str:
    out = []
    for sid, r in st.items():
        out.append(f"\n### {sid} ({r['segment']}, {r['n_trades']} trades, mean {f(r['mean_bp'])} bp)\n")
        out.append("| condition | n in | mean in | mean out | diff | t | p | q |\n|---|---|---|---|---|---|---|---|")
        for c in sorted(r["conditions"], key=lambda c: (c.get("t") if c.get("t") is not None else 99)):
            out.append(f"| {c['condition']} | {c['n_in']} | {f(c['mean_in'])} | {f(c['mean_out'])} | {f(c['diff'])} | "
                       f"{f(c['t'])} | {f(c['p'], 3)} | {f(c.get('q'), 3)} |")
        out.append("\nSensitivities (Sharpe): " + ", ".join(f"{k} {f(v)}" for k, v in r["sens"].items()))
        if "sens_holdout" in r:
            out.append("\nHoldout sensitivities: " + ", ".join(f"{k} {f(v)}" for k, v in r["sens_holdout"].items()))
        out.append("\nKill rules: " + "; ".join(f"{k}: Sharpe {f(v['sharpe'])}, MaxDD {f(v['maxdd'], 2, True)}, n {v['n']}"
                                               for k, v in r["kill"].items()))
        sc = r.get("scenarios", {})
        out.append("\nScenarios: " + json.dumps(sc, default=str))
    return "\n".join(out)


def main() -> None:
    summ = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    parts = ["# SPREADSB tables\n", "## Ladder (realistic level, out of sample)\n", ladder_table(summ),
             "\n\n## Meta\n", "```\n" + json.dumps(summ["meta"], indent=1) + "\n```"]
    p = OUT / "stress" / "stress.json"
    if p.is_file():
        parts += ["\n## Stress\n", stress_tables(json.loads(p.read_text(encoding="utf-8")))]
    (OUT / "tables.md").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
