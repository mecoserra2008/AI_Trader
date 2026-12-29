"""PACKETV2 before / after: rebuild the changed parts of every past decision packet under v1 (origin code) and v2 (the
patched copy), with the deterministic packet builder only. No LLM is called; no decision is read, scored or backtested
(CLAUDE.md principle 1). Nothing under data/ is written.

    # v1: PYTHONPATH = a clean checkout of origin's src;  v2: PYTHONPATH = the patched copy's src
    AI_TRADER_ROOT=<repo> PYTHONPATH=<v1>/src python rebuild_compare.py dump --variant v1 --out v1.json
    AI_TRADER_ROOT=<repo> PYTHONPATH=<v2>/src python rebuild_compare.py dump --variant v2 --out v2.json --exact-sample 30
    python rebuild_compare.py compare v1.json v2.json --md table.md --json table.json

What is rebuilt per session (data/sessions/S*/ with session.json and PACKET.md):
  rules block   decision.packet_rules on the session's candidate symbols (session symbol order), the 1h cell printed on the
                packet's market-state card, the weekday of as_of and the fired rules of candidates.json, with
                research.rules.path patched (this process only) to (a) the rules.yaml in force (matched by the logged
                rules_hash) and (b) origin's current rules.yaml. v2 adds each symbol's asset class (execution.signals.
                asset_class_of) and its 4h / daily v0 cell at as_of (higher_cells; see --exact-sample).
                v2 variants: 'full' (all switches), one item alone ('parse', 'tf', 'rr', 'asset') and 'off' (no switch:
                must equal v1 exactly).
  trend text    D-PKT-1: the 'one trend position' sentence against decision.trend_cap_text(risk.yaml in force at as_of).
  positions     D-EXE-21: the journaled position_update of the session (data/journal/*/position_update.jsonl): printed
                gross R vs decision.net_unrealised_r.
  cards         D-PK8-3: the 4h / daily cell suffix on each candidate symbol's card line.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("AI_TRADER_ROOT", Path(__file__).resolve().parents[3]))
SESS = ROOT / "data" / "sessions"
JOURNAL = ROOT / "data" / "journal"
CELL_LINE = re.compile(r"^- ([A-Z0-9]+) [^|]*\|[^|]*\| cell (R[1-9])\b")
RULE_LINE = re.compile(r"^\[([ABC])\] (R-[A-Z0-9]+(?:-[A-Za-z0-9]+)*) \(")
POS_ROW = re.compile(r"^\| (\S+/\S+) \| ([A-Z0-9]+) \|.*\| ([+-]\d+\.\d\d) \| (\d+) \|$")   # compact-1..3 layouts
OLD_CAP = "one trend position in the book at a time"
V2_ITEMS = {"full": dict(parse_v2=True, tf_aware=True, round_robin=True, per_asset=True),
            "off": dict(parse_v2=False, tf_aware=False, round_robin=False, per_asset=False),
            "parse": dict(parse_v2=True, tf_aware=False, round_robin=False, per_asset=False),
            "tf": dict(parse_v2=False, tf_aware=True, round_robin=False, per_asset=False),
            "rr": dict(parse_v2=False, tf_aware=False, round_robin=True, per_asset=False),
            "asset": dict(parse_v2=False, tf_aware=False, round_robin=False, per_asset=True)}


def git(*a: str) -> str:
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")


# ============================================================================ sessions

def read_session(d: Path) -> dict:
    s = json.loads((d / "session.json").read_text(encoding="utf-8"))
    cs = json.loads((d / "candidates.json").read_text(encoding="utf-8")) if (d / "candidates.json").exists() else []
    pk = (d / "PACKET.md").read_text(encoding="utf-8").splitlines()
    cells, rule_lines, in_rules, pv, pos_rows, cap_line = {}, [], False, None, [], None
    for ln in pk:
        if ln.startswith("as_of ") and pv is None:
            m0 = re.search(r"\bpacket (\S+)$", ln)
            pv = m0.group(1) if m0 else None
        if ln.startswith("## "):
            in_rules = ln.startswith("## Rules")
            continue
        m = CELL_LINE.match(ln)
        if m:
            cells[m.group(1)] = m.group(2)
        if in_rules and ln.strip():
            rule_lines.append(ln)
        mp = POS_ROW.match(ln)
        if mp:
            pos_rows.append({"symbol": mp.group(2), "r_printed": mp.group(3)})
        if OLD_CAP in ln:
            cap_line = True
    as_of = datetime.fromisoformat(s["as_of"].replace("Z", "+00:00"))
    with_c = sorted({c["symbol"] for c in cs})
    order = [x for x in s.get("symbols", []) if x in with_c] + [x for x in with_c if x not in s.get("symbols", [])]
    return {"session": d.name, "as_of": as_of, "cands": cs, "cells": cells, "rule_lines": rule_lines, "order": order,
            "weekday": as_of.strftime("%a"), "fired": [x for c in cs for x in (c.get("fired") or [])],
            "rules_hash": (s.get("tool_versions") or {}).get("rules_hash"), "pipeline_test": bool(s.get("pipeline_test")),
            "dry_run": bool(s.get("dry_run")), "packet_version": pv, "pos_rows": pos_rows, "cap_line": bool(cap_line),
            "first_symbol": (s.get("symbols") or [None])[0]}


def sessions() -> list[dict]:
    return [read_session(d) for d in sorted(SESS.iterdir()) if d.is_dir() and (d / "session.json").exists() and (d / "PACKET.md").exists()]


# ============================================================================ rules versions and select memo

def rules_versions() -> dict[str, str]:
    from ai_trader.research.playbook import rules_hash

    out = {}
    for r in git("log", "--format=%H", "origin/main", "--", "research/rules.yaml").split():
        out.setdefault(rules_hash(yaml.safe_load(git("show", f"{r}:research/rules.yaml")).get("rules", [])), r)
    return out


def rules_commit_before(t: datetime) -> str:
    """Fallback when the logged rules_hash matches no commit: the last commit at or before t, else the oldest one."""
    h = None
    for line in git("log", "--format=%H %cI", "origin/main", "--", "research/rules.yaml").splitlines():
        h, ts = line.split()
        if datetime.fromisoformat(ts.replace("Z", "+00:00")) <= t:
            return h
    return h


_REV: list = [None]
_MEMO: dict = {}


def install_memo() -> None:
    """playbook.select memoised on (rules revision, context, state, k, flags, pool ids): select is a pure function of these."""
    from ai_trader.research import playbook as PB

    orig = PB.select

    def f(context, state=None, rules=None, k=None, **kw):
        key = (_REV[0], context, tuple(sorted((state or {}).items())), k, tuple(sorted(kw.items())),
               hash(tuple(r["id"] for r in rules)) if rules is not None else None)
        if key not in _MEMO:
            _MEMO[key] = orig(context, state, rules, **kw) if k is None else orig(context, state, rules, k, **kw)
        return _MEMO[key]
    PB.select = f

    # research.rules.load_rules() (a 4,000-line YAML parse, called inside every packet_rules) and playbook.facets (pure per
    # rule) memoised per rules revision: same objects, same results, about 20x faster
    from ai_trader.research import rules as R

    orig_load, orig_fac = R.load_rules, PB.facets

    def load(p=None):
        if p is not None or _REV[0] is None:
            return orig_load(p)
        if ("rules", _REV[0]) not in _MEMO:
            _MEMO[("rules", _REV[0])] = orig_load()
        return _MEMO[("rules", _REV[0])]

    def fac(r, **kw):
        key = ("facets", _REV[0], r["id"], tuple(sorted(kw.items())))
        if _REV[0] is None:
            return orig_fac(r, **kw)
        if key not in _MEMO:
            _MEMO[key] = orig_fac(r, **kw)
        return _MEMO[key]
    R.load_rules, PB.facets = load, fac


class RulesAt:
    def __init__(self, rev: str):
        self.rev = rev

    def __enter__(self):
        from ai_trader.research import rules as R

        self.td = tempfile.TemporaryDirectory()
        p = Path(self.td.name) / "rules.yaml"
        p.write_text(git("show", f"{self.rev}:research/rules.yaml"), encoding="utf-8")
        self.old = R.path
        R.path = lambda: p  # noqa: E731
        _REV[0] = self.rev
        return yaml.safe_load(p.read_text(encoding="utf-8")).get("rules", [])

    def __exit__(self, *a):
        from ai_trader.research import rules as R

        R.path = self.old
        _REV[0] = None
        self.td.cleanup()


def rule_ids(lines: list[str]) -> list[str]:
    return [m.group(2) for m in (RULE_LINE.match(x) for x in lines) if m]


# ============================================================================ higher-timeframe cells (v2)

_FRAMES: dict = {}


def cells_fast(sym: str, as_of: datetime, t_max: datetime) -> dict:
    """The same output as decision.higher_cells(sym, as_of), from one labelled frame per symbol read point in time at t_max
    and cut at known_ts <= as_of. Exact because every column regimes.label reads (close, sigma_next) is causal and the
    burn-in starts at the first bar (checked against higher_cells on a random sample, --exact-sample)."""
    import polars as pl

    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    out = {}
    for key, freq, hours in (("cell_4h", "4h", 4.0), ("cell_1d", "1d", 24.0)):
        if (sym, freq) not in _FRAMES:
            f = market_frame(sym, freq, t_max, funding=False, oi=False)
            _FRAMES[(sym, freq)] = label(f, hours).select("event_ts", "known_ts", "cell") if f.height else None
        f = _FRAMES[(sym, freq)]
        if f is None:
            continue
        g = f.filter(pl.col("known_ts") <= as_of)
        if g.height == 0:
            continue
        last = g.tail(1).row(0, named=True)
        if last["cell"]:
            out[key] = str(last["cell"])
            out[f"{key}_bar_ts"] = str(last["event_ts"])
    return out


# ============================================================================ dump

def risk_at(t: datetime) -> dict:
    for line in git("log", "--format=%H %cI", "origin/main", "--", "config/risk.yaml").splitlines():
        h, ts = line.split()
        if datetime.fromisoformat(ts.replace("Z", "+00:00")) <= t:
            return yaml.safe_load(git("show", f"{h}:config/risk.yaml"))
    return {}


def journal_positions() -> dict[str, dict]:
    out = {}
    for p in sorted(JOURNAL.glob("*/position_update.jsonl")):
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                o = json.loads(ln)
            except json.JSONDecodeError:
                continue
            out[o.get("session_id")] = o.get("positions") or {}
    return out


def dump(variant: str, out: Path, exact_sample: int) -> None:
    from ai_trader.agent import decision as D
    from ai_trader.execution.gate import MACHINE_RULES
    from ai_trader.research.playbook import facets, select, state_ok

    install_memo()
    S_all = sessions()
    vers = rules_versions()
    cur = git("rev-parse", "origin/main").strip()
    t_max = max(S["as_of"] for S in S_all)
    v2 = variant == "v2"
    if v2:
        from ai_trader.execution.signals import asset_class_of
        jpos = journal_positions()
    res = {"variant": variant, "origin": cur, "sessions": []}
    for S in S_all:
        syms = S["order"] or ([S["first_symbol"]] if S["first_symbol"] else [])
        st1 = {sym: {"weekday": S["weekday"], "cell": S["cells"].get(sym)} for sym in syms}
        row = {k: S[k] for k in ("session", "weekday", "pipeline_test", "dry_run", "packet_version", "rules_hash", "cap_line", "order")}
        row["as_of"] = S["as_of"].isoformat()
        row["journal_rule_ids"] = rule_ids(S["rule_lines"])
        rev_s = vers.get(S["rules_hash"])
        row["rules_rev_at_session"] = rev_s
        row["rules_rev_matched"] = rev_s is not None
        rev_s = rev_s or rules_commit_before(S["as_of"])
        if v2:
            sts = {}
            for sym in syms:
                x = {"weekday": S["weekday"], "cell": S["cells"].get(sym), "asset_class": asset_class_of(sym)}
                x.update(cells_fast(sym, S["as_of"], t_max))
                sts[sym] = x
            row["states_v2"] = sts
        for tag, rev in (("at_session", rev_s), ("current", cur)):
            with RulesAt(rev) as rules:
                if not v2:
                    lines = D.packet_rules(st1, S["fired"])
                    row[f"{tag}_v1"] = {"ids": rule_ids(lines), "lines": lines, "cell_cut": cell_cut_v1(st1, rules, rule_ids(lines), select, facets,
                                                                                                         state_ok, MACHINE_RULES)}
                else:
                    for name, kw in V2_ITEMS.items():
                        stt = sts if name != "off" else st1
                        lines = D.packet_rules(stt, S["fired"], **kw)
                        row[f"{tag}_{name}"] = {"ids": rule_ids(lines), "lines": lines,
                                                "cell_cut": cell_cut_v2(stt, rules, rule_ids(lines), kw, select, facets, state_ok, MACHINE_RULES)}
        if v2:
            rk = risk_at(S["as_of"])
            row["cap_text_v2"] = D.trend_cap_text(rk)
            row["cap_at_session"] = {k: rk.get(k) for k in ("max_positions_per_cluster", "cluster_risk_split", "cluster_count_pending", "risk_per_trade_pct")}
            pos = (jpos.get(S["session"]) or {}).get("positions", [])
            row["positions"] = [{"symbol": p["symbol"], "gross": p.get("unrealised_r"), "net": D.net_unrealised_r(p)} for p in pos]
            row["pos_rows_printed"] = S["pos_rows"]
            row["card_suffix"] = {sym: (f" | 4h cell {sts[sym].get('cell_4h') or '-'} | daily cell {sts[sym].get('cell_1d') or '-'}") for sym in S["order"]}
        res["sessions"].append(row)
        print(S["session"], file=sys.stderr, flush=True)
    if v2 and exact_sample:
        rnd = random.Random(20261229)
        pairs = [(S["as_of"], sym) for S in S_all for sym in S["order"]]
        chk = []
        for t, sym in rnd.sample(pairs, min(exact_sample, len(pairs))):
            a, b = D.higher_cells(sym, t), cells_fast(sym, t, t_max)
            chk.append({"symbol": sym, "as_of": t.isoformat(), "exact": a == b, "higher_cells": a, "fast": b})
        res["exact_sample"] = chk
    out.write_text(json.dumps(res, default=str, indent=1), encoding="utf-8")


def _cellm(st: dict, rules: list, kw: dict, select, facets, state_ok, machine) -> list[str]:
    s = select("strategy_choice", st, rules, **kw)
    fk = {k: v for k, v in kw.items() if k in ("parse_v2", "tf_aware")}
    return [r["id"] for r in s["rules"] if r["id"] not in machine
            and any(m in ("cell", "cell_4h", "cell_1d") for m in state_ok(facets(r, **fk), s["state"])[1])]


def cell_cut_v1(states: dict, rules: list, shown: list[str], select, facets, state_ok, machine) -> dict:
    """D-PK8-1 metric: candidate symbols with >= 1 cell-matched rule in their own select list, and those with all cut."""
    have, cut = [], []
    for sym, st in states.items():
        stt = {a: b for a, b in {"asset_class": "crypto", **st}.items() if b is not None}
        cm = _cellm(stt, rules, {}, select, facets, state_ok, machine)
        if cm:
            have.append(sym)
            if not set(cm) & set(shown):
                cut.append(sym)
    return {"with_cell_rule": have, "all_cut": cut}


def cell_cut_v2(states: dict, rules: list, shown: list[str], kw: dict, select, facets, state_ok, machine) -> dict:
    have, cut = [], []
    pool = [r for r in rules if r["id"] not in machine] if kw.get("round_robin") else rules
    for sym, st in states.items():
        stt = {"asset_class": (st.get("asset_class") or "crypto") if kw.get("per_asset") else "crypto", "weekday": st.get("weekday"), "cell": st.get("cell")}
        if kw.get("tf_aware"):
            stt.update(cell_4h=st.get("cell_4h"), cell_1d=st.get("cell_1d"))
        stt = {a: b for a, b in stt.items() if b is not None}
        cm = _cellm(stt, pool, {k: kw[k] for k in ("parse_v2", "tf_aware")}, select, facets, state_ok, machine)
        if cm:
            have.append(sym)
            if not set(cm) & set(shown):
                cut.append(sym)
    return {"with_cell_rule": have, "all_cut": cut}


# ============================================================================ compare

def compare(p1: Path, p2: Path, md: Path, js: Path) -> None:
    a = {r["session"]: r for r in json.loads(p1.read_text(encoding="utf-8"))["sessions"]}
    b2 = json.loads(p2.read_text(encoding="utf-8"))
    b = {r["session"]: r for r in b2["sessions"]}
    names = sorted(a)
    for s in names:   # read from PACKET.md here (cheap): packet version and the printed positions rows
        S = read_session(SESS / s)
        a[s]["packet_version"] = S["packet_version"]
        b[s]["pos_rows_printed"] = S["pos_rows"]
    out: dict = {"n_sessions": len(names), "by_kind": {}, "checks": {}, "items": {}}
    real = [s for s in names if not a[s]["pipeline_test"] and not a[s]["dry_run"]]
    out["by_kind"] = {"real": len(real), "pipeline_test": sum(a[s]["pipeline_test"] for s in names),
                      "packet_versions": {v: sum(1 for s in names if a[s]["packet_version"] == v) for v in sorted({str(a[s]["packet_version"]) for s in names})},
                      "rules_rev_matched": sum(a[s]["rules_rev_matched"] for s in names)}
    # checks: v1 rebuild == journaled block; v2 'off' == v1
    rep = [s for s in names if a[s]["rules_rev_matched"] and a[s]["at_session_v1"]["ids"] == a[s]["journal_rule_ids"]]
    out["checks"]["v1_rebuild_equals_journal_ids"] = {"match": len(rep), "of_matched_rules": out["by_kind"]["rules_rev_matched"],
                                                      "mismatch": [s for s in names if a[s]["rules_rev_matched"] and s not in rep]}
    for tag in ("at_session", "current"):
        out["checks"][f"v2_off_equals_v1_{tag}"] = sum(1 for s in names if b[s][f"{tag}_off"]["lines"] == a[s][f"{tag}_v1"]["lines"])
    if "exact_sample" in b2:
        out["checks"]["cells_fast_exact"] = {"n": len(b2["exact_sample"]), "exact": sum(x["exact"] for x in b2["exact_sample"])}

    def diff(tag: str, name: str) -> dict:
        ch, add, rem, cut0, cut1, have1 = [], {}, {}, 0, 0, 0
        for s in names:
            i0, i1 = a[s][f"{tag}_v1"]["ids"], b[s][f"{tag}_{name}"]["ids"]
            cut0 += len(a[s][f"{tag}_v1"]["cell_cut"]["all_cut"])
            cut1 += len(b[s][f"{tag}_{name}"]["cell_cut"]["all_cut"])
            have1 += len(b[s][f"{tag}_{name}"]["cell_cut"]["with_cell_rule"])
            if i0 != i1:
                ch.append(s)
                for x in set(i1) - set(i0):
                    add[x] = add.get(x, 0) + 1
                for x in set(i0) - set(i1):
                    rem[x] = rem.get(x, 0) + 1
        real_ch = [s for s in ch if s in real]
        return {"packets_changed": len(ch), "real_changed": len(real_ch), "added": dict(sorted(add.items(), key=lambda kv: -kv[1])),
                "removed": dict(sorted(rem.items(), key=lambda kv: -kv[1])), "symbols_all_cell_rules_cut_v1": cut0,
                "symbols_all_cell_rules_cut_v2": cut1, "symbols_with_cell_rule_v2": have1,
                "mean_rules_v1": round(sum(len(a[s][f"{tag}_v1"]["ids"]) for s in names) / len(names), 2),
                "mean_rules_v2": round(sum(len(b[s][f"{tag}_{name}"]["ids"]) for s in names) / len(names), 2),
                "order_only": sum(1 for s in ch if sorted(a[s][f"{tag}_v1"]["ids"]) == sorted(b[s][f"{tag}_{name}"]["ids"]))}

    for tag in ("at_session", "current"):
        out["items"][tag] = {n: diff(tag, n) for n in ("parse", "tf", "rr", "asset", "full")}
    # item 1: trend text
    with_line = [s for s in names if a[s]["cap_line"]]
    wrong = [s for s in with_line if (b[s]["cap_at_session"].get("max_positions_per_cluster") or 1) != 1]
    out["items"]["trend_text"] = {"packets_with_old_line": len(with_line), "packets_text_changes": len(with_line),
                                  "semantically_wrong_under_v1": len(wrong), "first_wrong": min(wrong) if wrong else None,
                                  "v2_texts": sorted({b[s]["cap_text_v2"] for s in with_line})}
    # item 6: net R
    with_pos = [s for s in names if b[s]["positions"]]
    rows = [(s, p) for s in with_pos for p in b[s]["positions"] if p["net"] is not None and p["gross"] is not None]
    printed_ok = sum(1 for s in with_pos if [f"{p['gross']:+.2f}" for p in b[s]["positions"]] == [r["r_printed"] for r in b[s]["pos_rows_printed"]])
    chg = [s for s in with_pos if any(f"{p['gross']:+.2f}" != f"{p['net']:+.2f}" for p in b[s]["positions"] if p["net"] is not None)]
    d = [p["gross"] - p["net"] for _, p in rows]
    out["items"]["net_r"] = {"packets_with_positions": len(with_pos), "position_rows": len(rows), "journal_gross_matches_printed": printed_ok,
                             "packets_value_changes": len(chg), "rows_value_changes": sum(1 for _, p in rows if f"{p['gross']:+.2f}" != f"{p['net']:+.2f}"),
                             "gross_minus_net_mean": round(sum(d) / len(d), 4) if d else None, "gross_minus_net_min": round(min(d), 4) if d else None,
                             "gross_minus_net_max": round(max(d), 4) if d else None,
                             "packets_printed_rows_without_journal": sum(1 for s in names if b[s]["pos_rows_printed"] and not b[s]["positions"])}
    # cards: 4h / daily cell suffix
    cs = [s for s in names if b[s]["card_suffix"]]
    dif4 = sum(1 for s in names for sym, x in b[s]["states_v2"].items() if sym in b[s]["card_suffix"] and x.get("cell_4h") and x.get("cell_4h") != x.get("cell"))
    difd = sum(1 for s in names for sym, x in b[s]["states_v2"].items() if sym in b[s]["card_suffix"] and x.get("cell_1d") and x.get("cell_1d") != x.get("cell"))
    nsym = sum(len(b[s]["card_suffix"]) for s in names)
    r9 = [(s, sym) for s in names for sym, x in b[s]["states_v2"].items() if sym in b[s]["card_suffix"] and x.get("cell") == "R9"]
    r9_4 = sum(1 for s, sym in r9 if b[s]["states_v2"][sym].get("cell_4h") == "R9")
    out["items"]["cards"] = {"packets_card_lines_change": len(cs), "candidate_symbol_lines": nsym, "cell_4h_differs_from_1h": dif4, "cell_1d_differs_from_1h": difd,
                             "missing_4h": sum(1 for s in names for sym, x in b[s]["states_v2"].items() if sym in b[s]["card_suffix"] and not x.get("cell_4h")),
                             "missing_1d": sum(1 for s in names for sym, x in b[s]["states_v2"].items() if sym in b[s]["card_suffix"] and not x.get("cell_1d")),
                             "1h_R9_lines": len(r9), "of_which_4h_R9": r9_4}
    # asset class
    out["items"]["asset_class"] = {"candidate_symbol_lines_non_crypto": sum(1 for s in names for sym, x in b[s]["states_v2"].items()
                                                                           if sym in b[s]["card_suffix"] and x.get("asset_class") != "crypto")}
    anych = [s for s in names if b[s]["at_session_full"]["ids"] != a[s]["at_session_v1"]["ids"] or a[s]["cap_line"] or b[s]["card_suffix"] or s in chg]
    out["any_change_at_session"] = len(anych)
    js.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    md.write_text(render_md(out), encoding="utf-8")


def render_md(o: dict) -> str:
    L = [f"# PACKETV2 before / after ({o['n_sessions']} packets)", "",
         f"Population: {o['n_sessions']} sessions with session.json and PACKET.md ({o['by_kind']['real']} real, {o['by_kind']['pipeline_test']} pipeline tests); "
         f"packet versions {o['by_kind']['packet_versions']}; rules.yaml in force matched by hash for {o['by_kind']['rules_rev_matched']}.", "",
         "## Checks", ""]
    c = o["checks"]
    L += [f"- v1 rebuild = journaled rules block (ids, order): {c['v1_rebuild_equals_journal_ids']['match']} of {c['v1_rebuild_equals_journal_ids']['of_matched_rules']}"
          + (f"; mismatches {c['v1_rebuild_equals_journal_ids']['mismatch']}" if c['v1_rebuild_equals_journal_ids']['mismatch'] else ""),
          f"- v2 with every switch off = v1, line for line: {c['v2_off_equals_v1_at_session']} (rules at session), {c['v2_off_equals_v1_current']} (current rules) of {o['n_sessions']}"]
    if "cells_fast_exact" in c:
        L.append(f"- fast 4h / daily cells = decision.higher_cells: {c['cells_fast_exact']['exact']} of {c['cells_fast_exact']['n']} random symbol-sessions")
    for tag, title in (("at_session", "rules.yaml in force at each session"), ("current", "origin's current rules.yaml")):
        L += ["", f"## Rules block ({title})", "",
              "| item | packets changed (real) | order only | symbols with all cell rules cut v1 -> v2 | mean rules v1 -> v2 | rules added (packets) | rules removed (packets) |",
              "|---|---|---|---|---|---|---|"]
        for n, lab in (("parse", "2 parse fix"), ("tf", "3 timeframe-aware"), ("rr", "4 round-robin + machine out"), ("asset", "5 asset class"), ("full", "**v2 bundle (2-5)**")):
            x = o["items"][tag][n]
            fa = ", ".join(f"{k} {v}" for k, v in list(x["added"].items())[:8]) or "-"
            fr = ", ".join(f"{k} {v}" for k, v in list(x["removed"].items())[:8]) or "-"
            L.append(f"| {lab} | {x['packets_changed']} ({x['real_changed']}) | {x['order_only']} | {x['symbols_all_cell_rules_cut_v1']} -> {x['symbols_all_cell_rules_cut_v2']} | "
                     f"{x['mean_rules_v1']} -> {x['mean_rules_v2']} | {fa} | {fr} |")
    t, n, cd, ac = o["items"]["trend_text"], o["items"]["net_r"], o["items"]["cards"], o["items"]["asset_class"]
    L += ["", "## Text items", "",
          f"- 1 trend-cap text: the old sentence is in {t['packets_with_old_line']} packets, so the text changes in all of them; it was wrong (cap 3 in risk.yaml) in "
          f"{t['semantically_wrong_under_v1']} (from {t['first_wrong']}). v2 texts: {t['v2_texts']}",
          f"- 3 card suffix (4h / daily cell): {cd['packets_card_lines_change']} packets, {cd['candidate_symbol_lines']} candidate-symbol lines; 4h cell differs from the 1h "
          f"cell on {cd['cell_4h_differs_from_1h']}, daily on {cd['cell_1d_differs_from_1h']}; missing 4h {cd['missing_4h']}, daily {cd['missing_1d']}; "
          f"1h-R9 lines {cd['1h_R9_lines']}, of which 4h R9 {cd['of_which_4h_R9']}",
          f"- 5 asset class: candidate-symbol lines that are not crypto: {ac['candidate_symbol_lines_non_crypto']}",
          f"- 6 net unrealised R: {n['packets_with_positions']} packets show open positions ({n['position_rows']} rows; journal gross = printed value in "
          f"{n['journal_gross_matches_printed']}); the printed value changes in {n['packets_value_changes']} packets ({n['rows_value_changes']} rows); gross - net "
          f"mean {n['gross_minus_net_mean']} R [min {n['gross_minus_net_min']}, max {n['gross_minus_net_max']}]",
          "", f"Packets with at least one change under v2 (rules at session): {o['any_change_at_session']} of {o['n_sessions']}."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--variant", choices=("v1", "v2"), required=True)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--exact-sample", type=int, default=0)
    c = sub.add_parser("compare")
    c.add_argument("v1", type=Path)
    c.add_argument("v2", type=Path)
    c.add_argument("--md", type=Path, required=True)
    c.add_argument("--json", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "dump":
        dump(a.variant, a.out, a.exact_sample)
    else:
        compare(a.v1, a.v2, a.md, a.json)


if __name__ == "__main__":
    _ = UTC
    main()
