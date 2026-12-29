"""PKTAUD exact checks D-PK8-1..5 and D-ER-1..3 (registered in 804e41c; definitions in research/hypotheses_pending/PKTAUD.yaml).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name pktaud_checks -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.pktaud.checks

Writes data/research/pktaud/checks.json. Read-only on every input; nothing in the packet, playbook, rules.yaml or the engine
is changed (rules.yaml versions are patched into research.rules.path in this process only).
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.pktaud import common as C
from ai_trader.research.pktaud import packets as P

POP_END = datetime(2026, 12, 30, tzinfo=UTC)
REG_COMMIT_TIME = datetime(2026, 12, 29, 14, 1, tzinfo=UTC)
RELABEL = re.compile(r"label_tf 4h|label_tf 1d|label_tf daily|4h cell|daily cell|4h bars|daily bars|4h v0|last closed 4h cell|daily R9|4h R9", re.I)
TREND_WORDS = re.compile(r"\btrend|\b4h\b|zoo|tsmom|\bstop\b|siz(e|ing)|position", re.I)


def population() -> list[dict]:
    out = []
    for d in P.session_dirs():
        S = P.read_session(d)
        if S["pipeline_test"] or S["packet_version"] != "compact-3" or not S["cands"] or S["as_of"] >= POP_END:
            continue
        S["after_registration"] = S["as_of"] >= REG_COMMIT_TIME
        out.append(S)
    return out


def current_rev() -> str:
    return subprocess.run(["git", "log", "-1", "--format=%H", "origin/main", "--", "research/rules.yaml"], cwd=C.ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


# ============================================================================ D-PK8-1
def _cut_stats(S: dict, rules: list[dict], shown: list[str]) -> dict:
    sel = P.per_symbol_selection(S, rules)
    rows = []
    for pos, sym in enumerate(S["order"]):
        cm = sel[sym]["cell_matched"]
        rows.append({"symbol": sym, "pos": pos, "cell": sel[sym]["cell"], "n_cell_matched": len(cm),
                     "cut": bool(cm) and not any(x in shown for x in cm), "partly_cut": bool(cm) and any(x not in shown for x in cm)})
    return {"rows": rows, "distinct_cells": len({r["cell"] for r in rows if r["cell"]})}


def d_pk8_1(pop: list[dict], vers: dict) -> dict:
    from ai_trader.research import rules as R

    cur = current_rev()
    res = {}
    for mode in ("journaled", "current"):
        syms = cut = cut_first = cut_later = with_cm = sess_cut = 0
        sess_multi_cell = 0
        dropped_by_8 = 0
        mism = []
        for S in pop:
            rev = vers.get(S["rules_hash"]) if mode == "journaled" else cur
            if rev is None:
                continue
            with P.rules_at(rev) as rules:
                lines = P.rebuild(S)
                ids_all = _ids_before_cut(S, R.load_rules())
                shown = P.rule_ids(lines)
                st = _cut_stats(S, rules, shown)
            if mode == "journaled" and lines != S["rule_lines"]:
                mism.append(S["session"])
            dropped_by_8 += max(len(ids_all) - 8, 0)
            sess_multi_cell += st["distinct_cells"] > 1
            any_cut = False
            for r in st["rows"]:
                syms += 1
                if r["n_cell_matched"]:
                    with_cm += 1
                    if r["cut"]:
                        cut += 1
                        any_cut = True
                        if r["pos"] == 0:
                            cut_first += 1
                        else:
                            cut_later += 1
            sess_cut += any_cut
        res[mode] = {"sessions": len(pop), "candidate_symbols": syms, "symbols_with_cell_matched_rules": with_cm, "symbols_all_cut": cut,
                     "share_all_cut": cut / with_cm if with_cm else None, "cut_first_position": cut_first, "cut_later_positions": cut_later,
                     "sessions_with_a_cut_symbol": sess_cut, "sessions_with_more_than_one_distinct_cell": sess_multi_cell,
                     "rules_dropped_by_the_8_cut_total": dropped_by_8, "rebuild_mismatches_vs_packet": mism}
    bug = res["journaled"]["symbols_all_cut"] > 0 or res["current"]["symbols_all_cut"] > 0
    return {"result": "bug" if bug else "match", "bug": bug, "current_rules_rev": cur[:7], **res,
            "fix": "packet_rules: allot slots per distinct state before the cut (e.g. round-robin: one cell-matched rule per distinct (cell, weekday) state, "
                   "then fill by score), or dedupe candidates by state and show one rules block per state; drop machine rules before the cut (RULELIVE fix B)",
            "decides": "user (packet change: PACKET_VERSION bump, new LLM track record)"}


def _ids_before_cut(S: dict, rules: list[dict]) -> list[str]:
    """packet_rules' id list before ids[:k] (the same loop, decision.py:358-363)."""
    from ai_trader.execution.gate import MACHINE_RULES
    from ai_trader.research.playbook import select

    by = {r["id"]: r for r in rules}
    ids = [x for x in dict.fromkeys(S["fired"]) if x in by]
    for st in P.states_of(S).values():
        stt = {"asset_class": "crypto", "weekday": st.get("weekday"), "cell": st.get("cell")}
        s = select("strategy_choice", {a: b for a, b in stt.items() if b is not None}, rules)
        ids += [r["id"] for r in s["rules"] if r["id"] not in MACHINE_RULES and r["id"] not in ids]
    return ids


# ============================================================================ D-PK8-2 / -3 / -4 (current rules, 63 states)
def _states63(rules: list[dict], cls: str = "crypto") -> dict:
    from ai_trader.execution.gate import MACHINE_RULES
    from ai_trader.research.playbook import WEEKDAYS, select

    out = {}
    for c in [f"R{i}" for i in range(1, 10)]:
        for wd in WEEKDAYS:
            s = select("strategy_choice", {"asset_class": cls, "weekday": wd, "cell": c}, rules)
            out[f"{c}|{wd}"] = [r["id"] for r in s["rules"] if r["id"] not in MACHINE_RULES]
    return out


def d_pk8_2(pop: list[dict], rules: list[dict]) -> dict:
    rows = [c for S in pop for c in S["cands"]]
    all_rows = []
    for d in P.session_dirs():
        cj = d / "candidates.json"
        all_rows += json.loads(cj.read_text(encoding="utf-8")) if cj.exists() else []
    noncrypto = [c for c in all_rows if c.get("asset_class") not in (None, "crypto")]
    a, b = _states63(rules, "crypto"), _states63(rules, "tradfi")
    changed = [k for k in a if a[k] != b[k]]
    ex = changed[0] if changed else None
    line = subprocess.run(["git", "show", "origin/main:src/ai_trader/agent/decision.py"], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8").splitlines()
    hard = [i for i, ln in enumerate(line, 1) if '"asset_class": "crypto", "weekday"' in ln]
    return {"result": "bug (latent)" if (hard and not noncrypto) else ("bug" if noncrypto else "match"), "bug": bool(hard), "latent": not noncrypto,
            "hard_coded_line": hard, "candidate_rows_population": len(rows), "candidate_rows_all_sessions": len(all_rows), "non_crypto_rows": len(noncrypto),
            "states_changed_crypto_vs_tradfi": len(changed), "of_states": len(a),
            "example": {"state": ex, "crypto": a.get(ex), "tradfi": b.get(ex)} if ex else None,
            "fix": "decision.py:361: stt = {'asset_class': <the candidate row's asset_class (gate_candidates sets it from the symbol)>, ...}; "
                   "states need the class per symbol (pass it in the state dict built at decision.py:516)",
            "decides": "user (packet change; with the next packet version, before the first TradFi or stock trend candidate)"}


def d_pk8_3(pop: list[dict], rules: list[dict], cur_rev: str) -> dict:
    from ai_trader.research.playbook import conditions

    relab = []
    for r in rules:
        if r["status"] not in ("active", "provisional"):
            continue
        txt = f"{r.get('rule', '')} {r.get('when', '')}"
        if RELABEL.search(txt):
            cells = sorted(conditions(r).get("cell", set()))
            if cells:
                relab.append({"id": r["id"], "grade": r["confidence"], "parsed_cells": cells, "label_hits": sorted({m.group(0).lower() for m in RELABEL.finditer(txt)})})
    st = _states63(rules)
    for x in relab:
        hits = [k for k, v in st.items() if x["id"] in v]
        x["states_shown"] = len(hits)
        x["r9_states_shown"] = sum(1 for k in hits if k.startswith("R9|"))
        x["cells_shown"] = sorted({k.split("|")[0] for k in hits})
    # real sessions on the current rules (if any were prepared after RULEFIX)
    cur_hash = next((h for h, rv in P.rules_versions().items() if rv == cur_rev), None)
    real = [S for S in pop if S["rules_hash"] == cur_hash]
    real_hits = {}
    for S in real:
        for x in relab:
            if x["id"] in S["packet_rules"]:
                real_hits.setdefault(x["id"], []).append({"session": S["session"], "cells": sorted(set(S["cells"].values()))})
    # rebuilt packets of every population session on the current rules: how many would show a re-labelled rule
    rebuilt = 0
    rebuilt_r9 = 0
    with P.rules_at(cur_rev):
        for S in pop:
            ids = P.rule_ids(P.rebuild(S))
            if any(x["id"] in ids for x in relab):
                rebuilt += 1
                if "R9" in [S["cells"].get(s) for s in S["order"]]:
                    rebuilt_r9 += 1
    shown = [x for x in relab if x["states_shown"]]
    return {"result": "bug" if shown else "match", "bug": bool(shown), "current_rules_rev": cur_rev[:7], "relabelled_rules": relab,
            "relabelled_shown_on_1h_states": [x["id"] for x in shown], "real_sessions_on_current_rules": [S["session"] for S in real],
            "real_packets_showing_relabelled": real_hits, "population_sessions_rebuilt_on_current_rules_showing_one": rebuilt,
            "of_which_with_an_R9_symbol": rebuilt_r9, "population_sessions": len(pop),
            "fix": "playbook.conditions: read a cell condition only when the rule's label_tf is 1h (or none); for 4h / daily cells give the rule a "
                   "label_tf facet and have the packet state carry the 4h and daily cells (decision.analyse already has the 4h frame) so state_ok "
                   "matches like with like. Until then, drop rules with a non-1h label_tf from strategy_choice",
            "decides": "user (packet change); the rule text is the desk's"}


def d_pk8_4(pop: list[dict], rules: list[dict], cur_rev: str) -> dict:
    from ai_trader.execution.gate import MACHINE_RULES
    from ai_trader.research.playbook import CONTEXTS, context_key, facets, relevance, state_ok

    st = _states63(rules)
    sim_shown = {x for v in st.values() for x in v}
    with P.rules_at(cur_rev):
        real_shown = {x for S in pop for x in P.rule_ids(P.rebuild(S))}
    ctx = CONTEXTS[context_key("strategy_choice")]
    out = []
    for r in rules:
        if r["status"] != "active" or r["confidence"] != "A" or r["id"] in MACHINE_RULES:
            continue
        if r["id"] in sim_shown or r["id"] in real_shown:
            continue
        f = facets(r)
        rel = relevance(r, f, ctx)
        dropped = 0
        for k in st:
            c, wd = k.split("|")
            ok, _m = state_ok(f, {"asset_class": "crypto", "weekday": wd, "cell": c})
            dropped += not ok
        reason = "not relevant to strategy_choice (relevance 0)" if rel <= 0 else ("dropped by state on every state" if dropped == len(st) else "ranked below the 8 cut")
        txt = f"{r.get('rule', '')} {r.get('when', '')} {r.get('then', '')}"
        out.append({"id": r["id"], "kind": r["kind"], "assets": (r.get("scope") or {}).get("assets"), "horizon": (r.get("scope") or {}).get("horizon"),
                    "relevance": round(float(rel), 2), "states_dropped": dropped, "reason": reason,
                    "names_trend_4h_stop_or_sizing_term": bool(TREND_WORDS.search(txt)), "rule": str(r.get("rule"))[:160]})
    ga = [r["id"] for r in rules if r["status"] == "active" and r["confidence"] == "A" and r["id"] not in MACHINE_RULES]
    return {"result": "descriptive", "grade_a_active_non_machine": len(ga), "never_shown": len(out),
            "shown": sorted(set(ga) & (sim_shown | real_shown)), "rules": out,
            "by_reason": {k: sum(1 for x in out if x["reason"] == k) for k in sorted({x["reason"] for x in out})},
            "naming_a_trend_term": sum(1 for x in out if x["names_trend_4h_stop_or_sizing_term"]),
            "fix": "packet redesign scope: a separate 'trend sleeve' rule block keyed on the sleeve (not the 1h cell) for the grade-A rules whose text names the "
                   "trend / stop terms; the rest belong to other decision contexts (quoting, options, desk)",
            "decides": "user (packet redesign)"}


# ============================================================================ D-PK8-5
TABLE_ROW = re.compile(r"^\| (\S+) \| (\S+) \| (\S+) \| (\S+) \| (\S+) ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| ([^|]+) \| (pass|BLOCK) \|")


def _fmt(x) -> str:
    if x is None or not isinstance(x, (int, float)) or not math.isfinite(x):
        return "-"
    return format(x, ",.6g")


def d_pk8_5(pop: list[dict]) -> dict:
    mism = {"entry": 0, "stop": 0, "stop_sigma": 0, "net_er": 0, "gate": 0, "rows_missing": 0}
    n_rows = 0
    ex = []
    for S in pop:
        txt = (C.SESS / S["session"] / "PACKET.md").read_text(encoding="utf-8").splitlines()
        rows = {}
        for ln in txt:
            m = TABLE_ROW.match(ln)
            if m and m.group(1) != "id":
                rows[m.group(1)] = m.groups()
        for c in S["cands"]:
            n_rows += 1
            g = rows.get(c["id"])
            if g is None:
                mism["rows_missing"] += 1
                continue
            entry_s, stop_s, ss_s, er_s, gate_s = g[5].strip(), g[6].strip(), g[9].strip(), g[11].strip(), g[12]
            if entry_s != _fmt(c["entry"]):
                mism["entry"] += 1
                ex.append((S["session"], c["id"], "entry", entry_s, _fmt(c["entry"])))
            if stop_s != _fmt(c["stop"]):
                mism["stop"] += 1
                ex.append((S["session"], c["id"], "stop", stop_s, _fmt(c["stop"])))
            if ss_s != f"{(c.get('stop_sigma') or float('nan')):.2f}":
                mism["stop_sigma"] += 1
                ex.append((S["session"], c["id"], "stop_sigma", ss_s, c.get("stop_sigma")))
            er = f"{c['net_er']:+.3f}" + (" (prior)" if c.get("take_profit") is None else "")
            if er_s != er:
                mism["net_er"] += 1
                ex.append((S["session"], c["id"], "net_er", er_s, er))
            if gate_s != ("pass" if not c["blocked"] else "BLOCK"):
                mism["gate"] += 1
    # takes: intent vs candidate, engine decision vs intent
    dec = {}
    for ln in (C.ROOT / "data" / "exec" / "paper_book" / "decisions" / "ai.jsonl").read_text(encoding="utf-8").splitlines():
        x = json.loads(ln)
        dec[x["intent_id"]] = x
    takes, tm = 0, {"entry": 0, "stop": 0, "net_er_r": 0, "sigma_per_bar": 0, "engine_stop_rel_gt_1e-4": 0, "engine_net_er_diff_gt_1e-3": 0, "engine_missing": 0}
    tex = []
    for S in pop:
        f = C.ROOT / "data" / "exec" / "paper_book" / "intents" / f"{S['session']}.jsonl"
        if not f.exists():
            continue
        by = {c["id"]: c for c in S["cands"]}
        for ln in f.read_text(encoding="utf-8").splitlines():
            it = json.loads(ln)
            cid = (it.get("context") or {}).get("candidate_id")
            c = by.get(cid)
            if c is None:
                continue
            takes += 1
            if abs(it["entry"]["price"] - c["entry"]) > 1e-12 * max(1.0, c["entry"]):
                tm["entry"] += 1
            if abs(it["stop"] - c["stop"]) > 1e-9 * max(1.0, c["stop"]):
                tm["stop"] += 1
            if abs((it.get("net_er_r") or 0) - c["net_er"]) > 1e-12:
                tm["net_er_r"] += 1
            if c.get("sigma_per_bar") is not None and abs((it.get("sigma") or {}).get("per_bar", float("nan")) - c["sigma_per_bar"]) > 1e-12:
                tm["sigma_per_bar"] += 1
            e = dec.get(it["intent_id"])
            if e is None:
                tm["engine_missing"] += 1
                continue
            rel = abs(e["stop"] - it["stop"]) / it["stop"]
            if rel > 1e-4:
                tm["engine_stop_rel_gt_1e-4"] += 1
            if e.get("net_er_r") is not None and abs(e["net_er_r"] - (it.get("net_er_r") or 0)) > 1e-3:
                tm["engine_net_er_diff_gt_1e-3"] += 1
            tex.append({"session": S["session"], "cand": cid, "decision": e.get("decision"), "stop_intent": it["stop"], "stop_engine": e["stop"], "rel": rel,
                        "net_er_intent": it.get("net_er_r"), "net_er_engine": e.get("net_er_r"), "rejections": e.get("rejections")})
    any_m = any(v for k, v in mism.items()) or any(v for k, v in tm.items() if k != "engine_missing")
    return {"result": "mismatch" if any_m else "match", "candidate_rows": n_rows, "packet_vs_candidates": mism, "examples": ex[:12],
            "takes": takes, "intent_vs_candidate_and_engine": tm, "take_rows": tex[:20],
            "fix": "none needed where match; engine stop rounding to the tick is expected (relative difference < 1e-4)", "decides": "-"}


# ============================================================================ D-ER-1 / -2 / -3
def _tier_lookup():
    """(symbol, day) -> tier: COSTAUD's turnover table (previous day), else the lake proxy."""
    from ai_trader.research.pktaud.ermeas import daily_tiers

    lk = daily_tiers()
    lk = {(s, int(d)): C.tier_from(r, t) for s, d, r, t in lk.iter_rows()}
    tv = pl.read_parquet(C.ROOT / "data" / "research" / "costaud" / "turnover.parquet").select("symbol", "day", "rank", "turnover_ok")
    ca = {}
    for s, d, r, t in tv.iter_rows():
        dd = int(datetime.fromisoformat(d).replace(tzinfo=UTC).timestamp() * 1000) // C.DAY + 1
        ca[(s, dd)] = C.tier_from(r, t)

    def f(sym: str, t_ms: int) -> tuple[str, str]:
        k = (sym, int(t_ms) // C.DAY)
        if ca.get(k):
            return ca[k], "costaud"
        if lk.get(k):
            return lk[k], "lake"
        return "illiquid", "default"
    return f


def d_er_1() -> dict:
    tl = _tier_lookup()
    rows = []
    for d in P.session_dirs():
        s = json.loads((d / "session.json").read_text(encoding="utf-8"))
        cs = json.loads((d / "candidates.json").read_text(encoding="utf-8")) if (d / "candidates.json").exists() else []
        g = s.get("paper_gate") or {"min_net_er": 0.0, "exclusive": True}
        t = C.ms(datetime.fromisoformat(s["as_of"].replace("Z", "+00:00")))
        for c in cs:
            if c.get("take_profit") is None or c.get("p_quant") is None:
                continue
            tier, src = tl(c["symbol"], t)
            rows.append({"src": "candidate", "session": d.name, "symbol": c["symbol"], "sleeve": c["sleeve"], "entry_type": c["entry_type"], "p": c["p_quant"],
                         "entry": c["entry"], "stop": c["stop"], "tp": c["take_profit"], "er_old": c["net_er"], "min": g.get("min_net_er", 0.0),
                         "excl": bool(g.get("exclusive")), "tier": tier, "tier_src": src})
    for f in sorted((C.ROOT / "data" / "live" / "intents").glob("*.json")):
        x = json.loads(f.read_text(encoding="utf-8"))
        if not (x.get("targets") and x.get("p_tp") is not None) or "template" in f.stem:
            continue
        et = "pegged_limit" if (x["entry"].get("peg") == "touch") else x["entry"]["type"]
        tier, src = tl(x["symbol"], x["ts_ms"])
        e = x["entry"]["price"]
        old = C.net_er_bracket(x["p_tp"], e, x["stop"], x["targets"][0], _entry_bps(et, None), C.ENGINE["taker"] + C.ENGINE["slip"])
        rows.append({"src": "live_intent", "session": f.stem, "symbol": x["symbol"], "sleeve": x.get("strategy"), "entry_type": et, "p": x["p_tp"], "entry": e,
                     "stop": x["stop"], "tp": x["targets"][0], "er_old": old, "er_journaled": x.get("net_er_r"), "min": C.LIVE_MIN_NET_ER, "excl": False,
                     "tier": tier, "tier_src": src})
    cross_down = cross_up = 0
    deltas = []
    for r in rows:
        r["er_new"] = C.net_er_bracket(r["p"], r["entry"], r["stop"], r["tp"], _entry_bps(r["entry_type"], r["tier"]), C.ENGINE["taker"] + C.TAKER_SLIP[r["tier"]])
        r["er_old_recomputed"] = C.net_er_bracket(r["p"], r["entry"], r["stop"], r["tp"], _entry_bps(r["entry_type"], None), C.ENGINE["taker"] + C.ENGINE["slip"])
        ok_old = r["er_old"] > r["min"] if r["excl"] else r["er_old"] >= r["min"]
        ok_new = r["er_new"] > r["min"] if r["excl"] else r["er_new"] >= r["min"]
        r["pass_old"], r["pass_new"] = ok_old, ok_new
        cross_down += ok_old and not ok_new
        cross_up += ok_new and not ok_old
        deltas.append(r["er_new"] - r["er_old"])
    repro = sum(1 for r in rows if r["src"] == "candidate" and abs(r["er_old_recomputed"] - r["er_old"]) < 1e-9)
    crossing = [r for r in rows if r["pass_old"] != r["pass_new"]]
    return {"result": "descriptive", "rows": len(rows), "candidate_rows": sum(1 for r in rows if r["src"] == "candidate"),
            "live_intents": sum(1 for r in rows if r["src"] == "live_intent"), "old_reproduced_candidate_rows": repro,
            "crossing_pass_to_fail": int(cross_down), "crossing_fail_to_pass": int(cross_up), "mean_change": float(np.mean(deltas)) if deltas else None,
            "median_change": float(np.median(deltas)) if deltas else None, "passing_old": sum(1 for r in rows if r["pass_old"]),
            "by_tier": {t: sum(1 for r in rows if r["tier"] == t) for t in C.TIERS}, "tier_sources": {k: sum(1 for r in rows if r["tier_src"] == k) for k in ("costaud", "lake", "default")},
            "crossing": [{k: r[k] for k in ("src", "session", "symbol", "sleeve", "tier", "er_old", "er_new", "min")} for r in crossing][:30],
            "fix": "if the measured table is adopted (COSTAUD's budgets), net_er uses the per-tier legs; nothing to change otherwise",
            "decides": "user (engine cost inputs, with COSTAUD's budgets)"}


def _entry_bps(et: str, tier: str | None) -> float:
    if et == "market":
        return C.ENGINE["taker"] + (C.ENGINE["slip"] if tier is None else C.TAKER_SLIP[tier])
    if et == "pegged_limit":
        return C.ENGINE["maker"] + (C.ENGINE["peg_slip"] if tier is None else C.PEG_SLIP[tier])
    return C.ENGINE["maker"]


def _is_tradfi(sym: str) -> bool:
    inst = C.ROOT / "data" / "research" / "micro" / "instruments.parquet"
    try:
        d = pl.read_parquet(inst, columns=["symbol", "symbol_type", "category"]).filter((pl.col("symbol") == sym) & (pl.col("category") == "linear"))
        return d.height > 0 and d["symbol_type"][-1] not in ("", "innovation")
    except Exception:
        return False


def d_er_2() -> dict:
    st = json.loads((C.ROOT / "data" / "live" / "state.json").read_text(encoding="utf-8"))
    rows = []
    for t in st["trades"]:
        if (t.get("filled_qty") or 0) <= 0:
            continue
        tf = _is_tradfi(t["symbol"])
        maker, taker = (0.0, 2.75) if tf else (C.ENGINE["maker"], C.ENGINE["taker"])
        e = t.get("first_peg_price") or t.get("entry_ref")
        q = t["qty"]
        j = C.max_loss_usd(q, e, t["stop"], maker, C.ENGINE["peg_slip"], taker, t["stop_slip_bps"])
        tier = t.get("tier") or "illiquid"
        new = C.max_loss_usd(q, e, t["stop"], maker, C.PEG_COST_MEAS[tier], taker, C.STOP_P99_TRADFI if tf else C.STOP_P99_TAPE[tier])
        newf = C.max_loss_usd(t["filled_qty"], t.get("avg_entry") or e, t["stop"], maker, C.PEG_COST_MEAS[tier], taker,
                              C.STOP_P99_TRADFI if tf else C.STOP_P99_TAPE[tier])
        rows.append({"id": t["id"], "symbol": t["symbol"], "tier": tier, "tradfi": tf, "journaled": t["max_loss_usd"], "reproduced": j,
                     "repro_ok": abs(j - t["max_loss_usd"]) < 1e-6, "measured": new, "measured_at_fill": newf, "over_2": new > C.MAX_LOSS_USD + 1e-9,
                     "stop_dist_bp": abs(math.log(t["stop"] / e)) * 1e4, "realised_usd": t.get("realised_usd")})
    return {"result": "descriptive", "trades": len(rows), "reproduced": sum(r["repro_ok"] for r in rows), "over_2_measured": sum(r["over_2"] for r in rows),
            "over_2_measured_at_fill": sum(r["measured_at_fill"] > C.MAX_LOSS_USD + 1e-9 for r in rows),
            "max_measured": max((r["measured"] for r in rows), default=None), "mean_ratio": float(np.mean([r["measured"] / r["journaled"] for r in rows])) if rows else None,
            "rows": rows,
            "fix": "if the user adopts the tape p99 budgets (STOPTAPE: mid above the 60 bp grid) and the measured peg, live.rs max_loss_usd's stop_slip / entry "
                   "inputs change (risk.yaml live_small.tiers stop_slip_bps, entry.slip_bps)", "decides": "user (hard live limits)"}


def d_er_3() -> dict:
    import glob
    from pathlib import Path

    st = json.loads((C.ROOT / "data" / "live" / "state.json").read_text(encoding="utf-8"))
    jr = []
    for t in st["trades"]:
        if (t.get("filled_qty") or 0) <= 0 or t.get("tier") != "illiquid":
            continue
        e = t.get("first_peg_price") or t.get("entry_ref")
        unit = abs(e - t["stop"]) + e * (C.ENGINE["maker"] + C.ENGINE["peg_slip"]) / 1e4 + t["stop"] * (C.ENGINE["taker"] + C.ENGINE["slip"]) / 1e4
        risk_notional = C.RISK_TO_STOP_USD / unit * e
        jr.append({"symbol": t["symbol"], "notional": t["notional_usd"], "risk_notional": risk_notional, "cap_binds": risk_notional > C.LIVE_CAPS["illiquid"]})
    k_list = {"4sigma_4h": 8.0, "1sigma_1h": 1.0, "2sigma_1h": 2.0}
    tot = {k: 0 for k in k_list}
    bind = {k: 0 for k in k_list}
    n = 0
    syms = 0
    for f in glob.glob(str(C.ROOT / "data" / "research" / "costaud" / "meas" / "full" / "taker" / "*.parquet")):
        d = pl.read_parquet(f, columns=["tier", "sig1h", "cls", "stype"]).filter((pl.col("tier") == 2) & (pl.col("cls") == "crypto") & pl.col("sig1h").is_not_nan()
                                                                                 & pl.col("sig1h").is_not_null())
        if d.height == 0:
            continue
        syms += 1
        sg = d["sig1h"].to_numpy()
        n += len(sg)
        for k, m in k_list.items():
            dist = m * sg
            risk_notional = C.RISK_TO_STOP_USD / ((dist + C.ENGINE["maker"] + C.ENGINE["peg_slip"] + C.ENGINE["taker"] + C.ENGINE["slip"]) / 1e4)
            tot[k] += len(sg)
            bind[k] += int((risk_notional > C.LIVE_CAPS["illiquid"]).sum())
        _ = Path(f)
    return {"result": "descriptive", "journaled_illiquid": jr, "journaled_cap_binds": sum(x["cap_binds"] for x in jr),
            "simulated_decisions": n, "simulated_symbols": syms, "share_cap_binds": {k: bind[k] / tot[k] if tot[k] else None for k in k_list},
            "break_even_stop_bp": C.RISK_TO_STOP_USD / C.LIVE_CAPS["illiquid"] * 1e4 - (C.ENGINE["maker"] + C.ENGINE["peg_slip"] + C.ENGINE["taker"] + C.ENGINE["slip"]),
            "fix": "none: a lower illiquid stop budget changes sizes only where the cap does not bind", "decides": "user (with AUD-STOPB-IL's budget)"}


def run() -> dict:
    pr = C.load("premise.json")
    if not pr.get("all_pass"):
        raise SystemExit("RB-1: premise.json all_pass is not true")
    pop = population()
    vers = P.rules_versions()
    cur = current_rev()
    with P.rules_at(cur) as rules:
        out = {"population_sessions": len(pop), "after_registration": [S["session"] for S in pop if S["after_registration"]], "current_rules_rev": cur[:7]}
        out["D-PK8-2"] = d_pk8_2(pop, rules)
        C.log("pk8-2")
        out["D-PK8-3"] = d_pk8_3(pop, rules, cur)
        C.log("pk8-3")
        out["D-PK8-4"] = d_pk8_4(pop, rules, cur)
        C.log("pk8-4")
    out["D-PK8-1"] = d_pk8_1(pop, vers)
    C.log("pk8-1")
    out["D-PK8-5"] = d_pk8_5(pop)
    C.log("pk8-5")
    out["D-ER-1"] = d_er_1()
    out["D-ER-2"] = d_er_2()
    out["D-ER-3"] = d_er_3()
    C.save("checks.json", out)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({k: (v.get("result") if isinstance(v, dict) else v) for k, v in r.items()}), indent=1))
