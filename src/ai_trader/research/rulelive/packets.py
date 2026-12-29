"""Readers for the journaled decision packets (data/sessions/*/PACKET.md, session.json, candidates.json) and the static
rule-book checks D-RL-PKT-1..5, D-RL-RULE-1/2/4/5/6 (no market data)."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

from ai_trader.research.rulelive import common as C

SESS = C.ROOT / "data" / "sessions"
RULE_LINE = re.compile(r"^\[([ABC])\] (R-[A-Z0-9]+(?:-[A-Za-z0-9]+)*) \(")
CELL_LINE = re.compile(r"^- ([A-Z0-9]+USDT?) [^|]*\|[^|]*\| cell (R[1-9])\b")
CELL_ALT = re.compile(r"^- ([A-Z0-9]+) [^|]*\|[^|]*\| cell (R[1-9])\b")
TREND_SLEEVES = ("trend_zoo_ew", "trend_tsmom30", "trend_4h", "bookv1_specA")
CELL_AVOID = ("R-BOS-3", "R-BOS-4", "R-STRESS-4", "R-RB-1", "R-RB-2", "R-RB-3", "R-RB-4", "R-RB-5", "R-PX-8", "R-ANA-3")


def lineno(path: str, needle: str) -> int | None:
    """1-based line of the first occurrence of `needle` in a repo file (None if absent)."""
    p = C.ROOT / path
    if not p.exists():
        return None
    for i, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if needle in ln:
            return i
    return None


def parse_packet(d: Path) -> dict | None:
    p = d / "PACKET.md"
    if not p.exists():
        return None
    txt = p.read_text(encoding="utf-8", errors="replace").splitlines()
    out = {"session": d.name, "rules": [], "grades": {}, "cells": {}, "as_of": None, "packet_version": None, "rules_hash": None,
           "sleeves": [], "fired": [], "pipeline_test": None}
    in_rules = False
    for ln in txt:
        if ln.startswith("as_of "):
            m = re.match(r"as_of (\S+)", ln)
            out["as_of"] = m.group(1) if m else None
            m2 = re.search(r"packet (\S+)", ln)
            out["packet_version"] = m2.group(1) if m2 else None
        if ln.startswith("## "):
            in_rules = ln.startswith("## Rules")
            continue
        if in_rules:
            m = RULE_LINE.match(ln)
            if m:
                out["rules"].append(m.group(2))
                out["grades"][m.group(2)] = m.group(1)
        m = CELL_LINE.match(ln) or CELL_ALT.match(ln)
        if m:
            out["cells"][m.group(1)] = m.group(2)
    sj = d / "session.json"
    if sj.exists():
        try:
            s = json.loads(sj.read_text(encoding="utf-8"))
            out["rules_hash"] = (s.get("tool_versions") or {}).get("rules_hash")
            out["pipeline_test"] = s.get("pipeline_test")
            out["as_of"] = out["as_of"] or s.get("as_of")
        except ValueError:
            pass
    cj = d / "candidates.json"
    if cj.exists():
        try:
            cs = json.loads(cj.read_text(encoding="utf-8"))
            out["sleeves"] = [c.get("sleeve") for c in cs]
            out["cand_symbols"] = [c.get("symbol") for c in cs]
            out["fired"] = [x for c in cs for x in (c.get("fired") or [])]
            out["gate_applied"] = [x for c in cs for x in ((c.get("gate") or {}).get("rules_applied") or [])]
            out["gate_blocked"] = [x for c in cs for x in ((c.get("gate") or {}).get("blocked_by") or [])]
            out["gate_strategy"] = sorted({(c.get("gate") or {}).get("gate_strategy") for c in cs if c.get("gate")} - {None})
        except ValueError:
            pass
    return out


def packets() -> list[dict]:
    out = []
    for d in sorted(SESS.iterdir()):
        if d.is_dir():
            p = parse_packet(d)
            if p and p["as_of"]:
                out.append(p)
    return out


def _wd(as_of: str) -> str:
    return datetime.fromisoformat(as_of.replace("Z", "+00:00")).strftime("%a").lower()


def simulated_states(rid: str | list[str]) -> dict:
    """playbook.select('strategy_choice') over the 63 crypto (cell x weekday) states, exactly as decision.packet_rules
    calls it for one symbol (before fired rules are prepended and before the 8-rule cut)."""
    from ai_trader.execution.gate import MACHINE_RULES
    from ai_trader.research.playbook import WEEKDAYS, select
    from ai_trader.research.rules import load_rules

    rules = load_rules()
    ids = [rid] if isinstance(rid, str) else list(rid)
    hits = {i: [] for i in ids}
    rosters = {}
    for c in [f"R{i}" for i in range(1, 10)]:
        for wd in WEEKDAYS:
            s = select("strategy_choice", {"asset_class": "crypto", "weekday": wd, "cell": c}, rules)
            shown = [r["id"] for r in s["rules"] if r["id"] not in MACHINE_RULES]
            rosters[f"{c}|{wd}"] = shown
            for i in ids:
                if i in shown:
                    hits[i].append(f"{c}|{wd}")
    return {"hits": hits, "rosters": rosters}


# ============================================================================ D-RL-PKT-1..5
def d_pkt(P: list[dict]) -> dict:
    from ai_trader.research.playbook import conditions
    from ai_trader.research.rules import load_rules

    rules = load_rules()
    by = {r["id"]: r for r in rules}
    real = [p for p in P if p["rules"]]
    res: dict = {"n_sessions": len(P), "n_packets_with_rules": len(real),
                 "packet_versions": {v: sum(1 for p in real if p["packet_version"] == v) for v in sorted({p["packet_version"] for p in real} - {None})}}
    # ---- PKT-1: R-PX-10 filed under cell R1
    c10 = sorted(conditions(by["R-PX-10"]).get("cell", set()))
    sim = simulated_states(["R-PX-10", "R-MAP-1", "R-ANA-3", "R-BOS-3", "R-BOS-4", "R-STRESS-4", "R-RB-3", "R-RB-5", "R-PX-8", "R-TREND-1"])
    shown10 = [p for p in real if "R-PX-10" in p["rules"]]
    r1_pk = [p for p in real if "R1" in p["cells"].values()]
    res["PKT1"] = {"parsed_cells_R-PX-10": c10, "regex": "playbook.py:%s re.findall(r'\\bR([1-9])\\b', w)" % lineno("src/ai_trader/research/playbook.py", 'cells = set(re.findall(r"\\bR([1-9])\\b", w))'),
                   "simulated_states_showing": len(sim["hits"]["R-PX-10"]), "simulated_cells": sorted({h.split("|")[0] for h in sim["hits"]["R-PX-10"]}),
                   "real_packets_showing": len(shown10), "real_showing_with_an_R1_symbol": sum(1 for p in shown10 if "R1" in p["cells"].values()),
                   "real_packets_with_an_R1_symbol": len(r1_pk), "real_R1_packets_without_it": sum(1 for p in r1_pk if "R-PX-10" not in p["rules"]),
                   "sessions_showing": [p["session"] for p in shown10][:20]}
    # ---- PKT-2: every rule whose parsed cell set differs from its text's intent
    rows = []
    for r in rules:
        if r["status"] not in ("active", "provisional"):
            continue
        w = str(r["rule"]).split(" THEN ", 1)[0] + " " + str(r["when"])
        cells = sorted(conditions(r).get("cell", set()))
        if not cells:
            continue
        kinds = []
        for m in re.finditer(r"\bR([1-9])\b", w):
            a, b = max(0, m.start() - 3), min(len(w), m.end() + 4)
            ctx = w[a:b]
            if re.match(r"R[1-9]\s*/\s*S[1-9]", w[m.start():m.start() + 6]) or re.search(r"S[1-9]\s*/\s*$", w[a:m.start()]):
                kinds.append(("pivot", ctx))
            elif re.match(r"R[1-9]\s*[-–]\s*R[1-9]", w[m.start():m.start() + 7]) or re.search(r"R[1-9]\s*[-–]\s*$", w[max(0, m.start() - 5):m.start()]):
                kinds.append(("range", ctx))
            else:
                kinds.append(("cell", ctx))
        bad = [k for k in kinds if k[0] != "cell"]
        intent = cells
        if any(k[0] == "range" for k in kinds):
            lo, hi = re.search(r"R([1-9])\s*[-–]\s*R([1-9])", w).groups()
            intent = sorted(set(cells) | {f"R{i}" for i in range(int(lo), int(hi) + 1)})
        if any(k[0] == "pivot" for k in kinds):
            intent = sorted({c for c, (kk, _) in zip(cells, kinds, strict=False) if kk == "cell"})
        if bad:
            rows.append({"id": r["id"], "grade": r["confidence"], "status": r["status"], "parsed": cells, "intent": intent,
                         "kinds": sorted({k[0] for k in bad}), "snippets": [k[1] for k in bad]})
    res["PKT2"] = {"rules_with_cells": sum(1 for r in rules if r["status"] in ("active", "provisional") and conditions(r).get("cell")),
                   "mismatches": rows}
    # ---- PKT-3: roster after the 8-rule cut (real packets) and grade-A rules that never appear
    from ai_trader.execution.gate import MACHINE_RULES

    cnt: dict[str, int] = {}
    for p in real:
        for x in p["rules"]:
            cnt[x] = cnt.get(x, 0) + 1
    a_rules = [r["id"] for r in rules if r["status"] == "active" and r["confidence"] == "A" and r["id"] not in MACHINE_RULES]
    sizes = [len(p["rules"]) for p in real]
    sim_pre = {k: v for k, v in sim["rosters"].items()}
    res["PKT3"] = {"rules_per_packet": {str(k): sizes.count(k) for k in sorted(set(sizes))}, "shown_counts": dict(sorted(cnt.items(), key=lambda kv: -kv[1])),
                   "grade_A_active_not_machine": len(a_rules), "grade_A_never_shown_in_real": sorted(x for x in a_rules if x not in cnt),
                   "grade_A_shown_in_real": {x: cnt[x] for x in a_rules if x in cnt},
                   "simulated_roster_sizes": {str(k): sum(1 for v in sim_pre.values() if len(v) == k) for k in sorted({len(v) for v in sim_pre.values()})}}
    # ---- PKT-4: cell-avoid rules beside R-TREND-1 in packets with trend candidates
    tr = [p for p in real if any(s in TREND_SLEEVES for s in p["sleeves"])]
    with_t1 = [p for p in tr if "R-TREND-1" in p["rules"]]
    co = [p for p in with_t1 if any(x in p["rules"] for x in CELL_AVOID)]
    res["PKT4"] = {"packets_with_trend_candidates": len(tr), "of_which_show_R-TREND-1": len(with_t1),
                   "of_which_also_show_a_cell_avoid_rule": len(co),
                   "by_rule": {x: sum(1 for p in with_t1 if x in p["rules"]) for x in CELL_AVOID},
                   "trend_packets_showing_cell_avoid_any": sum(1 for p in tr if any(x in p["rules"] for x in CELL_AVOID))}
    # ---- PKT-5: R-ANA-3's other conditions dropped
    ca = {k: sorted(v) for k, v in conditions(by["R-ANA-3"]).items()}
    sh = [p for p in real if "R-ANA-3" in p["rules"]]
    res["PKT5"] = {"parsed_conditions": ca, "text_conditions_not_parsed": ["BTCUSDT scope (scope.assets lists BTCUSDT; the packet passes asset_class 'crypto')",
                                                                            "dd30 < -0.20", "rv_pct > 0.95", "funding_pct < 0.10"],
                   "simulated_states_showing": sim["hits"]["R-ANA-3"], "real_packets_showing": len(sh),
                   "real_showing_without_BTC_in_R9": sum(1 for p in sh if p["cells"].get("BTCUSDT") != "R9"),
                   "real_showing_weekdays": sorted({_wd(p["as_of"]) for p in sh})}
    res["simulated_hits"] = {k: len(v) for k, v in sim["hits"].items()}
    res["simulated_cells"] = {k: sorted({h.split("|")[0] for h in v}) for k, v in sim["hits"].items()}
    res["checks"] = {"packets_parsed": len(real) >= 50, "R-PX-10_parses_as_R1": c10 == ["R1"],
                     "R-MAP-1_in_mismatch_list": any(r["id"] == "R-MAP-1" for r in rows)}
    return res


# ============================================================================ D-RL-RULE-1: grades vs latest verdicts
def origin_results() -> list[dict]:
    raw = subprocess.run(["git", "show", "origin/main:research/hypotheses_results.jsonl"], cwd=C.ROOT, capture_output=True, check=True).stdout
    out = []
    for ln in raw.decode("utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


def d_rule_1() -> dict:
    from ai_trader.research.rules import load_rules

    rows = origin_results()
    last: dict[tuple[str, str], str] = {}
    for r in rows:
        last[(r["id"], r["segment"])] = r["verdict"]
    reg_ids = {k for k, _ in last}
    out = []
    for r in load_rules():
        if r["status"] not in ("active", "provisional") or r["confidence"] not in ("A", "B"):
            continue
        cited = [e for e in r.get("evidence") or [] if isinstance(e, str) and e in reg_ids]
        ho = {e: last.get((e, "clean_holdout")) for e in cited}
        is_ = {e: last.get((e, "llm_in_sample")) for e in cited}
        flag = (not any(v in ("supports", "contradicts") for v in ho.values())) if cited else None
        out.append({"id": r["id"], "grade": r["confidence"], "status": r["status"], "cited_ids": cited, "is": is_, "ho": ho,
                    "no_decisive_ho": flag, "no_cited_id": not cited})
    # no_decisive_ho: every cited registry id's latest clean_holdout row is 'inconclusive' or missing (D7a's one-sided rule);
    # an avoid rule whose positive claim 'contradicts' (e.g. H-RB1 behind R-RB-1) counts as decisive
    return {"n_ab_rules": len(out), "no_decisive_holdout": [o["id"] for o in out if o["no_decisive_ho"]],
            "no_cited_registry_id": [o["id"] for o in out if o["no_cited_id"]], "rows": out,
            "checks": {"results_read": len(rows) > 1000}}


# ============================================================================ D-RL-RULE-2: label provenance map
PROV = [
    # rule, evidence label tf, anchor, evidence file + needle, live file + needle
    ("R-RB-1", "4h", "4h flush close (cell of that 4h bar)", "src/ai_trader/research/post_cascade_study.py", "f = label(f, 4.0)",
     "src/ai_trader/desk/contract.py", 'if side == "long" and cell == "R9"'),
    ("R-RB-2", "4h", "4h flush close", "src/ai_trader/research/post_cascade_study.py", "def flush_events", "src/ai_trader/desk/xs.py", "f = label(enrich_min(b), 1.0)"),
    ("R-RB-3", "4h", "4h flush close; 4h cell path", "src/ai_trader/research/post_cascade_study.py", "f = label(f, 4.0)", "src/ai_trader/agent/session.py", 'f = label(market_frame(sym, "1h", t), 1.0)'),
    ("R-RB-4", "4h", "4h flush close", "src/ai_trader/research/post_cascade_study.py", "def rb3", "src/ai_trader/desk/xs.py", "f = label(enrich_min(b), 1.0)"),
    ("R-RB-5", "4h", "4h flush close; 4h EMA20 cross", "src/ai_trader/research/post_cascade_study.py", "def rb2", "src/ai_trader/agent/session.py", 'f = label(market_frame(sym, "1h", t), 1.0)'),
    ("R-PX-8", "1d", "daily close", "scripts/dow_regime_study.py", 'label(enrich_bars(df.select("event_ts", "close_ts", "close")), 24.0)', "src/ai_trader/agent/session.py", 'f = label(market_frame(sym, "1h", t), 1.0)'),
    ("R-BOS-3", "4h", "last closed 4h bar at entry (asof on close_ts)", "src/ai_trader/research/bos_regimes_study.py", "lab = regimes.label(f, bar_hours=4.0)", "src/ai_trader/agent/session.py", 'f = label(market_frame(sym, "1h", t), 1.0)'),
    ("R-BOS-4", "4h", "last closed 4h bar at entry (or 4h vol tercile)", "src/ai_trader/research/bos_regimes_study.py", 'f = f.sort("close_ts").join_asof(reg.sort("close_ts"), on="close_ts", strategy="backward")', "src/ai_trader/agent/session.py", 'f = label(market_frame(sym, "1h", t), 1.0)'),
    ("R-STRESS-4", "1h", "1h cell at entry (asof on close_ts <= entry_ts); the rule TEXT says start of day", "src/ai_trader/research/stress.py", 'df = df.sort("entry_ts").join_asof(cells, left_on="entry_ts", right_on="_k", strategy="backward")', "src/ai_trader/agent/session.py", 'f = label(market_frame(sym, "1h", t), 1.0)'),
    ("R-ANA-3", "1h", "current 1h bar + dd30 / rv / funding / weekend / BTC", "src/ai_trader/research/analog_study.py", 'f = label(enrich_bars(b), 1.0).select("event_ts", "cell", "dir_score")', "src/ai_trader/agent/session.py", 'f = label(market_frame(sym, "1h", t), 1.0)'),
    ("R-MAP-3..7", "1h", "start of day (the 1h row closing at 00:00 UTC)", "src/ai_trader/research/strategy_panel.py", "lab = label(f1, bar_hours=1.0)", "src/ai_trader/execution/gate.py", 'sod = (f.filter((pl.col("close_ts").dt.hour() == 0)'),
    ("R-TREND-1", "1h", "1h cell at the 4h entry (H-WS16-8)", "src/ai_trader/research/stress.py", "f1 = label(f1, 1.0)", "src/ai_trader/agent/session.py", 'f = label(market_frame(sym, "1h", t), 1.0)'),
]


def d_rule_2() -> dict:
    rows = []
    for rid, tf, anchor, ef, en, lf, ln_ in PROV:
        rows.append({"rule": rid, "evidence_label_tf": tf, "evidence_anchor": anchor, "evidence_code": f"{ef}:{lineno(ef, en)}",
                     "live_label_tf": "1h (R-MAP: 1h start of day)" if rid.startswith("R-MAP") else "1h, last closed bar",
                     "live_code": f"{lf}:{lineno(lf, ln_)}", "match": tf == "1h" and rid in ("R-TREND-1", "R-MAP-3..7", "R-STRESS-4", "R-ANA-3")})
    return {"rows": rows, "checks": {"all_lines_found": all(":None" not in r["evidence_code"] and ":None" not in r["live_code"] for r in rows)}}


# ============================================================================ D-RL-RULE-4 / 5 / 6 (static and journaled)
def d_rule_4_5_6(P: list[dict]) -> dict:
    from ai_trader.agent import decision as Dn
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.execution.gate import RuleBook
    from ai_trader.research.rules import load_rules

    by = {r["id"]: r for r in load_rules()}
    book = RuleBook()
    cr = [{"id": c["id"], "strategies": list(c["strategies"]), "cells": sorted(c["cells"])} for c in book.cell_rules]
    names_zoo = [c["id"] for c in cr if "zoo_ensemble" in c["strategies"]]
    gs = sorted(set(Dn.GATE_STRATEGY.values()))
    real = [p for p in P if p.get("gate_applied") is not None]
    map_applied = sum(1 for p in real for x in p["gate_applied"] if str(x).startswith("R-MAP-"))
    map_blocked = sum(1 for p in real for x in p["gate_blocked"] if str(x).startswith("R-MAP-"))
    px2_blocked = sum(1 for p in real for x in p["gate_blocked"] if x == "R-PX-2")
    r4 = {"gates_py_D2": f"src/ai_trader/live/gates.py:{lineno('src/ai_trader/live/gates.py', 'No NEW entry whose stop is closer than 2 sigma')}",
          "R-WS05-2_then": str(by.get("R-WS05-2", {}).get("then", ""))[:300], "R-WS05-2_rule": str(by.get("R-WS05-2", {}).get("rule", ""))[:300],
          "trend_stop_k": TS.STOP_K, "trend_stop_unit": "per-4h-bar sigma_risk_next", "binds_trend_intent": TS.STOP_K * 0.99 < 2.0,
          "note": "D2 floors a stop at 2 sigma of the intent's horizon; the 4h trend stop is 3.93-4.0 sigma_4h, so D2 can never bind it; R-WS05-2's text speaks of 2 sigma_1h"}
    r5 = {"R-EXEC-1_rule": str(by.get("R-EXEC-1", {}).get("rule", ""))[:300], "R-EXEC-1_evidence": by.get("R-EXEC-1", {}).get("evidence"),
          "live_trigger": f"crates/at-bybit/src/trading.rs:{lineno('crates/at-bybit/src/trading.rs', 'sl_trigger_by: \"MarkPrice\"')} (slTriggerBy MarkPrice)",
          "paper": f"crates/at-exec/src/paper.rs:{lineno('crates/at-exec/src/paper.rs', 'stand-in for MarkPrice')} (bar low / high as a stand-in)",
          "mentions_mark_in_rule": "mark" in (str(by.get("R-EXEC-1", {}).get("rule", "")) + str(by.get("R-EXEC-1", {}).get("effect", ""))).lower()}
    r6 = {"cell_rules": cr, "zoo_ensemble_named_by": names_zoo, "live_gate_strategies": gs,
          "decision_py": f"src/ai_trader/agent/decision.py:{lineno('src/ai_trader/agent/decision.py', 'GATE_STRATEGY = ')}",
          "gate_py_cell_rules": f"src/ai_trader/execution/gate.py:{lineno('src/ai_trader/execution/gate.py', 'if not r[\"id\"].startswith(\"R-MAP-\")')}",
          "journaled_candidates_sessions": len(real), "R-MAP_in_rules_applied": map_applied, "R-MAP_blocks": map_blocked, "R-PX-2_blocks_in_sessions": px2_blocked}
    return {"RULE4": r4, "RULE5": r5, "RULE6": r6,
            "checks": {"no_R-MAP_names_zoo_ensemble": not names_zoo, "live_gates_only_zoo_ensemble": gs == ["zoo_ensemble"],
                       "no_journaled_R-MAP_application": map_applied == 0, "D2_cannot_bind_trend": not r4["binds_trend_intent"]}}


def d_rule_3() -> dict:
    from datetime import UTC
    from datetime import datetime as dt

    from ai_trader.risk.sigma import settings, spec_in_force

    s = settings()
    dates = [dt(2026, 12, d, 12, tzinfo=UTC) for d in (10, 11, 12, 20, 29)]
    st = {x.date().isoformat(): spec_in_force(x) for x in dates}
    return {"spec": s.get("spec"), "shadow": s.get("shadow"), "switch_on": s.get("switch_on"), "spec_in_force": st,
            "sigma_py": f"src/ai_trader/risk/sigma.py:{lineno('src/ai_trader/risk/sigma.py', 'def spec_in_force')}",
            "settings_yaml": f"config/settings.yaml:{lineno('config/settings.yaml', 'switch_on')}",
            "note": "R-WS04-1 / R-VOL-3 prefer the clock log-HAR; the live stop sigma in force is the spec above",
            "checks": {"read": True}}


# ============================================================================ the playbook.py:191 parse fix (documented, NOT applied)
def fixed_cells(w: str) -> set[str]:
    """The proposed replacement for playbook.conditions' cell line (playbook.py:191 `cells = set(re.findall(r"\\bR([1-9])\\b", w))`):
    a floor pivot named with its support twin ('R1/S1', 'R1 or S1', 'S1 and R1', same level number) is a level, not a cell;
    a cell list 'R1/R4/R7' stays; a range 'R1-R9' names every cell in it; all nine cells = no cell condition."""
    w2 = re.sub(r"\bR([1-9])\s*(?:/|or|and)\s*S\1\b|\bS([1-9])\s*(?:/|or|and)\s*R\2\b", " ", w)
    cells: set[str] = set()
    for a, b in re.findall(r"\bR([1-9])\s*[-–]\s*R([1-9])\b", w2):
        cells |= {str(i) for i in range(int(a), int(b) + 1)}
    w2 = re.sub(r"\bR[1-9]\s*[-–]\s*R[1-9]\b", " ", w2)
    cells |= set(re.findall(r"\bR([1-9])\b", w2))
    return set() if len(cells) == 9 else cells


def _patched_conditions():
    from ai_trader.research import playbook as PB

    orig = PB.conditions

    def cond(r: dict) -> dict[str, set[str]]:
        c = orig(r)
        w = str(r["rule"]).split(" THEN ", 1)[0] + " " + str(r["when"])
        cells = fixed_cells(w)
        c.pop("cell", None)
        if cells:
            c["cell"] = {f"R{x}" for x in cells}
        return c
    return cond


def _packet_rules_b(states: dict[str, dict], fired: list[str], k: int = 8) -> list[str]:
    """decision.packet_rules with fix B: machine rules are removed BEFORE playbook.select's top-k cut (today they are
    removed after it, decision.py:363, so a machine rule that matches the state costs the packet a slot)."""
    from ai_trader.execution.gate import MACHINE_RULES
    from ai_trader.research import rules as RR
    from ai_trader.research.playbook import select

    rules = RR.load_rules()
    by = {r["id"]: r for r in rules}
    pool = [r for r in rules if r["id"] not in MACHINE_RULES]
    ids = [x for x in dict.fromkeys(fired) if x in by]
    for st in states.values():
        stt = {"asset_class": "crypto", "weekday": st.get("weekday"), "cell": st.get("cell")}
        s = select("strategy_choice", {a: b for a, b in stt.items() if b is not None}, pool)
        ids += [r["id"] for r in s["rules"] if r["id"] not in ids]
    keep = [by[x] for x in ids[:k]]
    return [ln if len(ln) <= 230 else ln[:227] + "..." for ln in RR.for_prompt(keep).splitlines()]


def parse_fix_impact() -> dict:
    """Which outputs the fix changes. Fix A = fixed_cells in playbook.conditions; fix B = machine rules removed before
    select's cut in decision.packet_rules. Outputs: parsed cell sets, the 63-state rosters, real packets rebuilt (current
    rules.yaml and 62f3aa4's), the gate's cell rules, playbook.pair_conflicts. Monkeypatched in this process only."""
    import subprocess
    import tempfile
    from unittest import mock

    from ai_trader.agent.decision import packet_rules
    from ai_trader.execution import gate as G
    from ai_trader.research import playbook as PB
    from ai_trader.research import rules as RR

    rules = RR.load_rules()
    new_cond = _patched_conditions()
    changed = []
    for r in rules:
        if r["status"] not in ("active", "provisional"):
            continue
        a, b = PB.conditions(r).get("cell", set()), new_cond(r).get("cell", set())
        if a != b:
            changed.append({"id": r["id"], "grade": r["confidence"], "machine": r["id"] in G.MACHINE_RULES, "old": sorted(a), "new": sorted(b)})
    old_sim = simulated_states([])["rosters"]
    with mock.patch.object(PB, "conditions", new_cond):
        new_sim = simulated_states([])["rosters"]
        cr_new = sorted((c["id"], tuple(sorted(c["cells"]))) for c in G.RuleBook().cell_rules)
        pc_new = len(PB.pair_conflicts(rules))
    cr_old = sorted((c["id"], tuple(sorted(c["cells"]))) for c in G.RuleBook().cell_rules)
    pc_old = len(PB.pair_conflicts(rules))
    sim_diff = {k: {"old": old_sim[k], "new": new_sim[k]} for k in old_sim if old_sim[k] != new_sim[k]}
    px10_old = sum(1 for v in old_sim.values() if "R-PX-10" in v)
    px10_new = sum(1 for v in new_sim.values() if "R-PX-10" in v)
    blob = subprocess.run(["git", "show", "62f3aa4:research/rules.yaml"], cwd=C.ROOT, capture_output=True, check=True).stdout
    tmp = Path(tempfile.gettempdir()) / "rulelive_rules_62f3aa4.yaml"
    tmp.write_bytes(blob)
    old_rules = RR.load_rules(tmp)
    hashes = {PB.rules_hash(): None, PB.rules_hash(old_rules): old_rules}
    real = [p for p in packets() if p["rules"] and p["rules_hash"] in hashes]
    res = {k: {"changed": 0, "examples": [], "px10_shown": 0, "grade_A_shown": {}} for k in ("A", "AB")}
    gradeA = {r["id"] for r in rules if r["confidence"] == "A" and r["status"] == "active"}
    for p in real:
        sj = json.loads((SESS / p["session"] / "session.json").read_text(encoding="utf-8"))
        as_of = datetime.fromisoformat(sj["as_of"].replace("Z", "+00:00"))
        withc = [s for s in sj["symbols"] if s in set(p.get("cand_symbols") or [])]
        states = {s: {"cell": p["cells"].get(s), "weekday": as_of.strftime("%a")} for s in withc} or \
            {sj["symbols"][0]: {"cell": p["cells"].get(sj["symbols"][0]), "weekday": as_of.strftime("%a")}}
        rr = hashes[p["rules_hash"]]
        lr = (lambda *a, _r=rr, **k: _r) if rr is not None else RR.load_rules
        for key, fn in (("A", packet_rules), ("AB", _packet_rules_b)):
            with mock.patch.object(RR, "load_rules", lr), mock.patch.object(PB, "conditions", new_cond):
                ids = [m.group(2) for ln in fn(states, p["fired"]) if (m := RULE_LINE.match(ln))]
            if "R-PX-10" in ids:
                res[key]["px10_shown"] += 1
            for x in ids:
                if x in gradeA:
                    res[key]["grade_A_shown"][x] = res[key]["grade_A_shown"].get(x, 0) + 1
            if ids != p["rules"]:
                res[key]["changed"] += 1
                if len(res[key]["examples"]) < 4:
                    res[key]["examples"].append({"session": p["session"], "shown": p["rules"], "with_fix": ids})
    return {"changed_cell_sets": changed, "simulated_states_changed_A": len(sim_diff), "simulated_examples_A": dict(list(sim_diff.items())[:4]),
            "R-PX-10_simulated_states_old_new": [px10_old, px10_new], "gate_cell_rules_unchanged": cr_old == cr_new,
            "pair_conflicts_old_new": [pc_old, pc_new], "real_packets_rebuilt": len(real), "real": res, "checks": {"ran": True}}
