"""Shadow graded mode of the bias gate (program BIAS stage 2, 2026-12-07): what would a graded gate have done?

The user (2026-12-06) wants the rules applied softly instead of as hard vetoes, trading only what fits the current biases.
The bias ledger (research.biases) grades every rule (strength in [0, 1] and a direction). The proposal in
research/reports/bias_ledger_2026-12-06.md turns a fired avoid rule into
    block     strength >= block_at (0.8) and direction 'with', or the rule is listed `hard` (research/bias_links.yaml graded:)
    penalty   penalty_from (0.2) <= strength < block_at: net E[R] -= lambda x strength x effect_R (the rule's measured R cost,
              default 0.10 R; R-PX-9 0.63 R from H-WKD-3), then the paper E[R] gate decides
    info      strength < penalty_from, or the evidence now points against the rule
Here it runs in SHADOW only, for >= 4 weekends before any switch: the real gate, candidate list, approvals, sizing and the
paper / live decisions are never touched. This module only reads a session's files (session.json, candidates.json) and the
ledger history, and writes under data/research/biases/shadow/.

    hook(session_dir)            called by scripts/decision_session.py after `prepare` (wrapped in try / except there)
    backfill(as_of)              shadow files for sessions that have none (hourly loop; a session newer than 15 min is left
                                 to the hook)
    score(as_of)                 forward outcome of every shadow candidate, as the ledger scores blocked candidates: entry at
                                 the candidate's price, its stop, exit at the stop or after 24 h on lake 1h bars read as of
                                 as_of, net of 10.8 bp (research.biases.score_event)
    report()                     veto (real) vs graded: CLI `python -m ai_trader.research.biases shadow-report`

Non-bias blocks stay hard in both modes: the E[R] gate (re-checked after the penalty), the family cap, one position per
symbol, the kill switch, the H-WS16-15 monitor kill, re-entry, missing data or sigma. Point in time: the ledger used for a
session is the newest history row with as_of <= the session's as_of (research.biases update writes one per run).

Files: data/research/biases/shadow/<session_id>.json, index.jsonl (one summary row per session, replaced on re-run),
scored.jsonl (scored candidates, rewritten by score()).
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

VERSION = "bias_shadow.v1"
DEFAULTS = {"block_at": 0.8, "penalty_from": 0.2, "lambda": 1.0, "default_effect_r": 0.10, "effect_r": {"R-PX-9": 0.63}, "hard": ["R-AVOID-1"]}
S4 = "TradFi weekend: no new directional entries (S4)"     # agent.session's own R-PX-9 block of the candidate builder
EV_RE = re.compile(r"net E\[R\][^;(]*(?:\([^)]*\))?")     # "... (paper gate; engine rejects)" has a ";" inside
HOOK_GRACE = timedelta(minutes=15)
MIN_WEEKENDS = 4


# ====================================================================== paths / io
def out_dir() -> Path:
    from ai_trader.research.biases import out_dir as bdir

    return bdir() / "shadow"


def _ts(s: str) -> datetime:
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def _atomic(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def load_config(path: Path | None = None) -> dict[str, Any]:
    """research/bias_links.yaml `graded:` over DEFAULTS (thresholds, lambda, effect_R per rule, hard rules)."""
    import yaml

    from ai_trader.research.biases import root

    p = path or root() / "research" / "bias_links.yaml"
    g = ((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("graded") or {}) if p.exists() else {}
    cfg = {**DEFAULTS, **{k: v for k, v in g.items() if k in DEFAULTS}}
    cfg["effect_r"] = {**DEFAULTS["effect_r"], **(g.get("effect_r") or {})}
    cfg["hard"] = sorted(set(g.get("hard") or DEFAULTS["hard"]))
    return cfg


# ====================================================================== ledger at as_of
def ledger_at(as_of: datetime, hist_path: Path | None = None) -> dict[str, Any] | None:
    """{as_of, targets: id -> {mu, p_claim, n_eff, strength, direction}} from the newest ledger history row <= as_of."""
    from ai_trader.research.biases import out_dir as bdir
    from ai_trader.research.biases import strength

    p = hist_path or bdir() / "history.jsonl"
    if not p.exists():
        return None
    best = None
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:  # a torn line (seen 2026-12-21: an orphan fragment at line 2) is skipped, never fatal
            r = json.loads(ln)
        except json.JSONDecodeError:
            continue
        t = _ts(r["as_of"])
        if t <= as_of and (best is None or t > _ts(best["as_of"])):
            best = r
    if best is None:
        return None
    tg = {k: {"mu": v[0], "p_claim": v[1], "n_eff": v[2], "strength": round(strength(v[0], v[1]), 3), "direction": "with" if v[1] >= 0.5 else "against"}
          for k, v in best["t"].items()}
    return {"as_of": best["as_of"], "targets": tg}


# ====================================================================== per candidate
def split_blocked(row: dict[str, Any]) -> dict[str, Any]:
    """The real block reasons of one candidates.json row, split into bias pieces (the gate's rules, the S4 weekend block),
    E[R] pieces and the remaining hard pieces. The pieces are found by the exact strings agent.decision.prepare writes."""
    txt = row.get("blocked") or ""
    g = row.get("gate") or {}
    bias_rules: list[str] = []
    if g.get("decision") == "block":
        gp = "gate: " + ("; ".join(r for r in g.get("reasons", []) if r.startswith("block")) or ", ".join(g.get("blocked_by", [])) or "block")
        txt = txt.replace(gp, "", 1)
        bias_rules += [r for r in g.get("blocked_by", []) if isinstance(r, str) and r.startswith("R-")]
        if any(not (isinstance(r, str) and r.startswith("R-")) for r in g.get("blocked_by", [])):
            txt += "; gate: " + ", ".join(r for r in g.get("blocked_by", []) if not (isinstance(r, str) and r.startswith("R-")))
    s4 = S4 in txt
    if s4:
        txt = txt.replace(S4, "", 1)
        if "R-PX-9" not in bias_rules:
            bias_rules.append("R-PX-9")
    ev = EV_RE.findall(txt)
    txt = EV_RE.sub("", txt)
    other = re.sub(r"(;\s*)+", "; ", txt).strip("; ").strip()
    warns = [r for r in g.get("warnings", []) if isinstance(r, str) and r.startswith("R-")]
    return {"bias_rules": list(dict.fromkeys(bias_rules)), "warn_rules": [w for w in dict.fromkeys(warns) if w not in bias_rules], "s4": s4,
            "ev": [e.strip() for e in ev], "other": other or None}


def grade_rule(rid: str, ledger: dict[str, Any] | None, cfg: dict[str, Any], real_severity: str) -> dict[str, Any]:
    v = (ledger or {}).get("targets", {}).get(rid)
    eff = float(cfg["effect_r"].get(rid, cfg["default_effect_r"]))
    hard = rid in cfg["hard"]
    if v is None:   # not graded (no ledger row, or a rule the ledger does not know): keep the real gate's behaviour
        sev = "block" if real_severity == "block" or hard else "info"
        return {"rule": rid, "strength": None, "direction": None, "p_claim": None, "hard": hard, "effect_r": eff, "severity": sev, "penalty_r": 0.0,
                "note": "not in ledger: real gate behaviour kept"}
    s, d = float(v["strength"]), v["direction"]
    if hard:
        sev = "block"
    elif d != "with" or s < cfg["penalty_from"]:
        sev = "info"
    elif s >= cfg["block_at"]:
        sev = "block"
    else:
        sev = "penalty"
    pen = float(cfg["lambda"]) * s * abs(eff) if sev == "penalty" else 0.0
    return {"rule": rid, "strength": s, "direction": d, "p_claim": v.get("p_claim"), "hard": hard, "effect_r": eff, "severity": sev, "penalty_r": round(pen, 4)}


def _ev_pass(er: float, gate: dict[str, Any]) -> bool:
    m = float(gate.get("min_net_er", 0.0))
    return er > m if gate.get("exclusive") else er >= m


def shadow_candidate(row: dict[str, Any], ledger: dict[str, Any] | None, cfg: dict[str, Any], paper_gate: dict[str, Any]) -> dict[str, Any]:
    sp = split_blocked(row)
    rules = [grade_rule(r, ledger, cfg, "block") for r in sp["bias_rules"]] + [grade_rule(r, ledger, cfg, "warn") for r in sp["warn_rules"]]
    pen = float(sum(r["penalty_r"] for r in rules))
    outcome = "block" if any(r["severity"] == "block" for r in rules) else "penalise" if pen > 0 else "allow"
    er = row.get("net_er")
    er = float(er) if isinstance(er, (int, float)) and math.isfinite(er) else None
    er_adj = None if er is None else er - pen
    ev_ok = er_adj is not None and not sp["ev"] and _ev_pass(er_adj, paper_gate)
    eligible = outcome != "block" and sp["other"] is None and ev_ok
    real_ok = not row.get("blocked")
    why = []
    if outcome == "block":
        why.append("bias block " + ", ".join(r["rule"] for r in rules if r["severity"] == "block"))
    if sp["other"]:
        why.append(sp["other"])
    if not ev_ok:
        why.append(f"net E[R] after penalty {er_adj:+.3f} fails the paper gate" if er_adj is not None and not sp["ev"] else "; ".join(sp["ev"]) or "no net E[R]")
    return {"id": row.get("id"), "symbol": row.get("symbol"), "sleeve": row.get("sleeve"), "side": row.get("side"), "entry": row.get("entry"),
            "stop": row.get("stop"), "signal_close": row.get("signal_close") or row.get("shock_ts"), "net_er": er,
            "real": {"eligible": real_ok, "gate": (row.get("gate") or {}).get("decision"), "bias_rules": sp["bias_rules"], "warn_rules": sp["warn_rules"],
                     "blocked": row.get("blocked")},
            "graded": {"outcome": outcome, "rules": rules, "penalty_r": round(pen, 4), "net_er_adj": None if er_adj is None else round(er_adj, 4),
                       "ev_pass": ev_ok, "other_block": sp["other"], "eligible": eligible, "why": "; ".join(why) or None},
            "differs": eligible != real_ok}


def in_weekend(t: datetime) -> bool:
    from ai_trader.research.wkd_study import in_window_ms

    return bool(in_window_ms(np.array([int(t.timestamp() * 1000)]))[0])


def shadow_session(session_dir: Path, *, ledger: dict[str, Any] | None = None, cfg: dict[str, Any] | None = None,
                   hist_path: Path | None = None) -> dict[str, Any]:
    """The shadow document of one session (pure: reads the session's files and the ledger history, writes nothing)."""
    meta = json.loads((session_dir / "session.json").read_text(encoding="utf-8"))
    rows = json.loads((session_dir / "candidates.json").read_text(encoding="utf-8"))
    as_of = _ts(meta["as_of"])
    led = ledger if ledger is not None else ledger_at(as_of, hist_path)
    cfg = cfg or load_config()
    gate = meta.get("paper_gate") or {"min_net_er": 0.0, "exclusive": True}
    cands = [shadow_candidate(r, led, cfg, gate) for r in rows if isinstance(r, dict) and "gate" in r]
    age = (as_of - _ts(led["as_of"])).total_seconds() / 3600 if led else None
    summ = {"n": len(cands), "allow": sum(c["graded"]["outcome"] == "allow" for c in cands),
            "penalise": sum(c["graded"]["outcome"] == "penalise" for c in cands), "block": sum(c["graded"]["outcome"] == "block" for c in cands),
            "real_eligible": sum(c["real"]["eligible"] for c in cands), "graded_eligible": sum(c["graded"]["eligible"] for c in cands),
            "differ": sum(c["differs"] for c in cands), "penalty_r_sum": round(sum(c["graded"]["penalty_r"] for c in cands), 4)}
    return {"version": VERSION, "session_id": meta["session_id"], "as_of": meta["as_of"], "pipeline_test": bool(meta.get("pipeline_test")),
            "weekend": in_weekend(as_of), "ledger_as_of": led["as_of"] if led else None, "ledger_age_h": None if age is None else round(age, 2),
            "config": cfg, "paper_gate": gate, "rules_hash": (meta.get("tool_versions") or {}).get("rules_hash"), "summary": summ, "candidates": cands}


def write_shadow(doc: dict[str, Any], out: Path | None = None) -> Path:
    d = out or out_dir()
    p = d / f"{doc['session_id']}.json"
    _atomic(p, json.dumps(doc, indent=1, default=str))
    idx = d / "index.jsonl"
    rows = [json.loads(x) for x in idx.read_text(encoding="utf-8").splitlines() if x.strip()] if idx.exists() else []
    rows = [r for r in rows if r.get("session_id") != doc["session_id"]]
    rows.append({"session_id": doc["session_id"], "as_of": doc["as_of"], "weekend": doc["weekend"], "pipeline_test": doc["pipeline_test"],
                 "ledger_as_of": doc["ledger_as_of"], "backfilled": bool(doc.get("backfilled")), "version": VERSION, **doc["summary"],
                 "differs": [c["id"] for c in doc["candidates"] if c["differs"]]})
    rows.sort(key=lambda r: r["as_of"])
    _atomic(idx, "".join(json.dumps(r) + "\n" for r in rows))
    return p


def hook(session_dir: Path, *, out: Path | None = None, hist_path: Path | None = None) -> Path | None:
    """Decision-session hook: shadow file for a just-prepared session (pipeline tests are not part of the track)."""
    doc = shadow_session(Path(session_dir), hist_path=hist_path)
    if doc["pipeline_test"]:
        return None
    return write_shadow(doc, out)


def recomputed_ledger(as_of: datetime) -> dict[str, Any]:
    """The ledger as it is computed at as_of (research.biases.update(as_of, write=False): point in time, deterministic),
    for sessions older than the first ledger history row. Nothing is written."""
    from ai_trader.research.biases import update

    st = update(as_of, write=False)
    return {"as_of": st["as_of"], "recomputed": True,
            "targets": {k: {"mu": v["mu"], "p_claim": v["p_claim"], "n_eff": v["n_eff"], "strength": round(v["strength"], 3), "direction": v["direction"]}
                        for k, v in st["targets"].items()}}


def backfill(as_of: datetime, *, sessions: Path | None = None, out: Path | None = None, recompute: bool = False,
             since: datetime | None = None) -> list[str]:
    """Shadow files for sessions without one. With recompute, a session older than the first ledger history row gets the
    ledger recomputed at its as_of (marked `ledger_recomputed`); otherwise it is skipped (not computable point in time)."""
    from ai_trader.research.biases import root

    sdir = sessions or root() / "data" / "sessions"
    d = out or out_dir()
    done = []
    for s in sorted(sdir.glob("S*")):
        if (d / f"{s.name}.json").exists() or not (s / "candidates.json").exists():
            continue
        try:
            meta = json.loads((s / "session.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        t = _ts(meta["as_of"])
        if meta.get("pipeline_test") or _ts(meta.get("prepared_at") or meta["as_of"]) + HOOK_GRACE > as_of or (since and t < since):
            continue
        led = ledger_at(t)
        if led is None:
            if not recompute:
                continue   # no ledger was known at the session's as_of
            led = recomputed_ledger(t)
        doc = shadow_session(s, ledger=led)
        doc["backfilled"] = True
        doc["ledger_recomputed"] = bool(led.get("recomputed"))
        write_shadow(doc, d)
        done.append(s.name)
    return done


# ====================================================================== forward scoring
def score(as_of: datetime, *, out: Path | None = None, reader=None, write: bool = True) -> list[dict[str, Any]]:
    """Forward R of every shadow candidate (24 h or stop-out, net of costs; research.biases.score_event), unique per
    (symbol, side, sleeve, signal close), first session wins. Unscored (window still open) candidates are left out."""
    from ai_trader.research.biases import lake_reader, score_event

    d = out or out_dir()
    seen: dict[tuple, dict[str, Any]] = {}
    for p in sorted(d.glob("S2*.json")):          # session files only (Windows globs are case-insensitive: not scored_meta.json)
        doc = json.loads(p.read_text(encoding="utf-8"))
        if "candidates" not in doc or doc.get("pipeline_test") or _ts(doc["as_of"]) > as_of:
            continue
        for c in doc["candidates"]:
            if c["side"] not in ("long", "short") or not c.get("signal_close"):
                continue
            e, s = c.get("entry"), c.get("stop")
            if not isinstance(e, (int, float)) or not isinstance(s, (int, float)) or e <= 0 or s <= 0 or e == s:
                continue
            key = (c["symbol"], c["side"], c["sleeve"], str(c["signal_close"]))
            if key in seen:
                continue
            seen[key] = {"session": doc["session_id"], "session_as_of": doc["as_of"], "weekend": doc["weekend"], "backfilled": bool(doc.get("backfilled")),
                         "id": c["id"], "symbol": c["symbol"],
                         "sleeve": c["sleeve"], "side": c["side"], "t0": _ts(c["signal_close"]), "entry": float(e), "stop": float(s),
                         "net_er": c["net_er"], "real_eligible": c["real"]["eligible"], "graded_eligible": c["graded"]["eligible"],
                         "outcome": c["graded"]["outcome"], "penalty_r": c["graded"]["penalty_r"],
                         "rules": [f"{r['rule']}:{r['severity']}" for r in c["graded"]["rules"]]}
    reader = reader or lake_reader(as_of)
    out_rows = []
    for ev in seen.values():
        r = score_event(ev, reader(ev["symbol"], ev["t0"], as_of), as_of)
        if r is not None:
            out_rows.append({**ev, "t0": ev["t0"].isoformat(), "r": round(float(r), 5)})
    out_rows.sort(key=lambda x: (x["t0"], x["symbol"], x["sleeve"]))
    if write:
        _atomic(d / "scored.jsonl", "".join(json.dumps(x) + "\n" for x in out_rows))
        _atomic(d / "scored_meta.json", json.dumps({"as_of": as_of.isoformat(), "n_candidates": len(seen), "n_scored": len(out_rows), "version": VERSION}))
    return out_rows


def _stats(xs: list[dict[str, Any]]) -> dict[str, Any]:
    """n, mean R, sum R and a t over daily means (crypto candidates of one day move together)."""
    if not xs:
        return {"n": 0, "mean_r": None, "sum_r": 0.0, "days": 0, "t_days": None}
    rs = np.array([x["r"] for x in xs])
    by: dict[str, list[float]] = {}
    for x in xs:
        by.setdefault(x["t0"][:10], []).append(x["r"])
    dm = np.array([np.mean(v) for v in by.values()])
    t = float(dm.mean() / (dm.std(ddof=1) / math.sqrt(len(dm)))) if len(dm) >= 2 and dm.std(ddof=1) > 0 else None
    return {"n": len(xs), "mean_r": round(float(rs.mean()), 4), "sum_r": round(float(rs.sum()), 3), "days": len(by), "t_days": None if t is None else round(t, 2)}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    wk = [r for r in rows if r["weekend"]]

    def fri(r: dict[str, Any]) -> str:
        return (_ts(r["t0"]) - timedelta(days=(_ts(r["t0"]).weekday() - 4) % 7)).date().isoformat()

    fridays = sorted({fri(r) for r in wk})
    fwd_fridays = sorted({fri(r) for r in wk if not r.get("backfilled")})
    rule_pen: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        for x in r["rules"]:
            rule_pen.setdefault(x, []).append(r)
    return {
        "n_scored": len(rows), "weekends": len(fridays), "weekend_fridays": fridays, "forward_weekends": len(fwd_fridays),
        "forward_fridays": fwd_fridays, "min_weekends": MIN_WEEKENDS,
        "veto": _stats([r for r in rows if r["real_eligible"]]),
        "graded": _stats([r for r in rows if r["graded_eligible"]]),
        "graded_only": _stats([r for r in rows if r["graded_eligible"] and not r["real_eligible"]]),
        "veto_only": _stats([r for r in rows if r["real_eligible"] and not r["graded_eligible"]]),
        "by_outcome": {o: _stats([r for r in rows if r["outcome"] == o]) for o in ("allow", "penalise", "block")},
        "weekend": {"veto": _stats([r for r in wk if r["real_eligible"]]), "graded": _stats([r for r in wk if r["graded_eligible"]]),
                    "all": _stats(wk)},
        "by_rule": {k: _stats(v) for k, v in sorted(rule_pen.items())},
    }


def load_scored(out: Path | None = None) -> list[dict[str, Any]]:
    p = (out or out_dir()) / "scored.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def report_lines(out: Path | None = None) -> list[str]:
    d = out or out_dir()
    idx = d / "index.jsonl"
    sess = [json.loads(x) for x in idx.read_text(encoding="utf-8").splitlines() if x.strip()] if idx.exists() else []
    rows = load_scored(d)
    meta = json.loads((d / "scored_meta.json").read_text(encoding="utf-8")) if (d / "scored_meta.json").exists() else {}
    s = summarize(rows)

    def f(x: dict[str, Any]) -> str:
        if not x["n"]:
            return "n 0"
        return f"n {x['n']}, mean {x['mean_r']:+.3f} R, sum {x['sum_r']:+.2f} R, {x['days']} days" + (f", t(days) {x['t_days']:+.2f}" if x["t_days"] is not None else "")

    cfg = load_config()
    L = [f"Shadow graded bias gate ({VERSION}; block >= {cfg['block_at']}, penalty from {cfg['penalty_from']}, lambda {cfg['lambda']}, "
         f"effect_R {cfg['effect_r']} default {cfg['default_effect_r']}, hard {cfg['hard']})",
         f"sessions shadowed {len(sess)}; candidates: allow {sum(r['allow'] for r in sess)}, penalise {sum(r['penalise'] for r in sess)}, "
         f"block {sum(r['block'] for r in sess)}; eligible real (veto) {sum(r['real_eligible'] for r in sess)} vs graded {sum(r['graded_eligible'] for r in sess)}; "
         f"differ {sum(r['differ'] for r in sess)}",
         f"scored as of {meta.get('as_of', '-')}: {s['n_scored']} of {meta.get('n_candidates', '-')} unique candidates (24 h or stop, net 10.8 bp)",
         f"weekends covered {s['weekends']} {s['weekend_fridays']}, of which forward (hook / history ledger, not backfilled) "
         f"{s['forward_weekends']} / {MIN_WEEKENDS} needed before any switch",
         f"  veto (real) eligible   : {f(s['veto'])}",
         f"  graded eligible        : {f(s['graded'])}",
         f"  graded only (veto blocked, graded lets through): {f(s['graded_only'])}",
         f"  veto only (graded blocks / penalises below the gate): {f(s['veto_only'])}",
         "  by graded outcome: " + "; ".join(f"{k} {f(v)}" for k, v in s["by_outcome"].items()),
         f"  weekend: all {f(s['weekend']['all'])} | veto {f(s['weekend']['veto'])} | graded {f(s['weekend']['graded'])}",
         "  by rule:severity: " + ("; ".join(f"{k} {f(v)}" for k, v in s["by_rule"].items()) or "-")]
    if sess:
        last = sess[-1]
        L.append(f"latest {last['session_id']} (ledger {str(last['ledger_as_of'])[:16]}): allow {last['allow']} penalise {last['penalise']} block {last['block']}; "
                 f"real {last['real_eligible']} vs graded {last['graded_eligible']} eligible; differs {last['differs'] or '-'}")
    return L


__all__ = ["backfill", "hook", "ledger_at", "load_config", "report_lines", "score", "shadow_candidate", "shadow_session", "split_blocked", "summarize"]
