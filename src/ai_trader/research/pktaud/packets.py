"""Packet readers and the exact rebuild of decision.packet_rules for a journaled session (D-PK8-*, premise).

The rebuild calls the live decision.packet_rules itself, with research.rules.path patched (in this process only) to the
rules.yaml version that was in force for the session (matched by its logged rules_hash) or to the current file. The states
are the session's symbols with candidates, in the session's symbol order (decision.render_packet), with the cell printed on
the packet's market-state card and the weekday of as_of; the fired rules come from candidates.json.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import yaml

from ai_trader.research.pktaud import common as C

CELL_LINE = re.compile(r"^- ([A-Z0-9]+) [^|]*\|[^|]*\| cell (R[1-9])\b")
RULE_LINE = re.compile(r"^\[([ABC])\] (R-[A-Z0-9]+(?:-[A-Za-z0-9]+)*) \(")


def session_dirs() -> list[Path]:
    return [d for d in sorted(C.SESS.iterdir()) if d.is_dir() and (d / "session.json").exists()]


def read_session(d: Path) -> dict:
    s = json.loads((d / "session.json").read_text(encoding="utf-8"))
    cj = d / "candidates.json"
    cs = json.loads(cj.read_text(encoding="utf-8")) if cj.exists() else []
    pk = (d / "PACKET.md").read_text(encoding="utf-8").splitlines() if (d / "PACKET.md").exists() else []
    cells, rules, in_rules, rule_lines, pv = {}, [], False, [], None
    for ln in pk:
        if ln.startswith("as_of ") and pv is None:
            m0 = re.search(r"packet (\S+)", ln)
            pv = m0.group(1) if m0 else None
        if ln.startswith("## "):
            in_rules = ln.startswith("## Rules")
            continue
        m = CELL_LINE.match(ln)
        if m:
            cells[m.group(1)] = m.group(2)
        if in_rules and ln.strip():
            rule_lines.append(ln)
            mm = RULE_LINE.match(ln)
            if mm:
                rules.append(mm.group(2))
    as_of = datetime.fromisoformat(s["as_of"].replace("Z", "+00:00"))
    with_c = sorted({c["symbol"] for c in cs})
    order = [x for x in s.get("symbols", []) if x in with_c] + [x for x in with_c if x not in s.get("symbols", [])]
    return {"session": d.name, "as_of": as_of, "meta": s, "cands": cs, "cells": cells, "packet_rules": rules, "rule_lines": rule_lines,
            "order": order, "weekday": as_of.strftime("%a"), "fired": [x for c in cs for x in (c.get("fired") or [])],
            "rules_hash": (s.get("tool_versions") or {}).get("rules_hash"), "pipeline_test": bool(s.get("pipeline_test")), "packet_version": pv}


def rules_versions() -> dict[str, str]:
    """rules_hash (playbook.rules_hash of the parsed file) -> the commit whose research/rules.yaml has it."""
    from ai_trader.research.playbook import rules_hash

    out = {}
    revs = subprocess.run(["git", "log", "--format=%H", "origin/main", "--", "research/rules.yaml"], cwd=C.ROOT, capture_output=True, text=True, check=True).stdout.split()
    for r in revs:
        txt = subprocess.run(["git", "show", f"{r}:research/rules.yaml"], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8")
        h = rules_hash(yaml.safe_load(txt).get("rules", []))
        out.setdefault(h, r)
    return out


def rules_text(rev: str) -> str:
    return subprocess.run(["git", "show", f"{rev}:research/rules.yaml"], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8")


_REV: list = [None]
_SEL: dict = {}


def _cached_select(orig):
    """playbook.select memoised on (rules revision in force, context, state, k): select is a pure function of those for
    the rules.yaml patched by rules_at (the same rules object family), so the result is identical and 100x faster."""
    def f(context, state=None, rules=None, k=None):
        if _REV[0] is None:
            return orig(context, state, rules) if k is None else orig(context, state, rules, k)
        key = (_REV[0], context, tuple(sorted((state or {}).items())), k)
        if key not in _SEL:
            _SEL[key] = orig(context, state, rules) if k is None else orig(context, state, rules, k)
        return _SEL[key]
    f._pktaud_cached = True
    return f


@contextmanager
def rules_at(rev: str | None):
    """Patch research.rules.path() to a temp copy of rules.yaml at `rev` (None: origin/main's current file), and memoise
    playbook.select for that revision (in this process only)."""
    from ai_trader.research import playbook as PB
    from ai_trader.research import rules as R

    txt = rules_text(rev or "origin/main")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "rules.yaml"
        p.write_text(txt, encoding="utf-8")
        old, old_sel = R.path, PB.select
        R.path = lambda: p  # noqa: E731
        if not getattr(PB.select, "_pktaud_cached", False):
            PB.select = _cached_select(PB.select)
        _REV[0] = rev or "origin/main"
        try:
            yield yaml.safe_load(txt).get("rules", [])
        finally:
            R.path, PB.select = old, old_sel
            _REV[0] = None


def states_of(S: dict, cls: str = "crypto") -> dict:
    return {sym: {"weekday": S["weekday"], "cell": S["cells"].get(sym)} for sym in S["order"]}


def rebuild(S: dict) -> list[str]:
    """decision.packet_rules on the session's states and fired rules (rules.yaml as currently patched)."""
    from ai_trader.agent.decision import packet_rules

    return packet_rules(states_of(S), S["fired"])


def rule_ids(lines: list[str]) -> list[str]:
    return [m.group(2) for m in (RULE_LINE.match(x) for x in lines) if m]


def per_symbol_selection(S: dict, rules: list[dict], cls: str = "crypto") -> dict:
    """For each candidate symbol: playbook.select's strategy_choice rules for its state alone (machine rules removed), and
    which of them are state-matched (a weekday or cell condition of the rule matched the state)."""
    from ai_trader.execution.gate import MACHINE_RULES
    from ai_trader.research.playbook import facets, select, state_ok

    out = {}
    for sym in S["order"]:
        st = {"asset_class": cls, "weekday": S["weekday"], "cell": S["cells"].get(sym)}
        s = select("strategy_choice", {a: b for a, b in st.items() if b is not None}, rules)
        ids = [r["id"] for r in s["rules"] if r["id"] not in MACHINE_RULES]
        matched, cell = [], []
        for r in s["rules"]:
            if r["id"] in MACHINE_RULES:
                continue
            ok, m = state_ok(facets(r), s["state"])
            if ok and any(k in ("weekday", "cell") for k in m):
                matched.append(r["id"])
            if ok and "cell" in m:
                cell.append(r["id"])
        out[sym] = {"selected": ids, "state_matched": matched, "cell_matched": cell, "cell": S["cells"].get(sym)}
    return out
