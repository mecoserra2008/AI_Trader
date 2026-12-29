"""D-PKT-1..5 and D-PNR-1: the decision packet and session harness against config and the risk engine."""

from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime

import yaml

from ai_trader.research.dchk5 import common as C

ROOT = C.ROOT
SENT = "one trend position in the book at a time"
CAP3_TS = C.utc(2026, 12, 27, 6, 40)          # commit 188c8d1: config/risk.yaml max_positions_per_cluster 1 -> 3
RX_ONE = re.compile(r"one trend|one position|only one|single (trend )?position", re.I)
RX_CAP = re.compile(r"family (cap|full)|at the cap|engine cap|cluster", re.I)


def _dt(s: str | None) -> datetime | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def sessions() -> list[dict]:
    out = []
    for sd in C.session_dirs():
        m = C.read_json(sd / "session.json") or {}
        dec = C.read_json(sd / "decisions.json") or {}
        cands = C.read_json(sd / "candidates.json") or []
        pk = (sd / "PACKET.md").read_text(encoding="utf-8") if (sd / "PACKET.md").is_file() else None
        out.append({"id": sd.name, "meta": m, "decisions": dec.get("decisions", []) if isinstance(dec, dict) else [], "cands": cands, "packet": pk})
    return out


def d_pkt_1(S: list[dict]) -> dict:
    risk = yaml.safe_load((ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))
    after = [s for s in S if (_dt(s["meta"].get("as_of")) or C.utc(2000, 1, 1)) >= CAP3_TS and s["packet"] is not None]
    carry = [s for s in after if SENT in s["packet"]]
    real = [s for s in carry if not s["meta"].get("pipeline_test")]
    acts, one_cite, cap_cite, takes, sess_one = Counter(), 0, 0, 0, []
    for s in real:
        hit = False
        for d in s["decisions"]:
            acts[d.get("action")] += 1
            r = d.get("reason") or ""
            if RX_ONE.search(r):
                one_cite += 1
                hit = True
            if RX_CAP.search(r):
                cap_cite += 1
            takes += d.get("action") == "take"
        if hit:
            sess_one.append(s["id"])
    before = [s for s in S if s["packet"] is not None and SENT in s["packet"] and (_dt(s["meta"].get("as_of")) or C.utc(2000, 1, 1)) < CAP3_TS]
    unblocked = sum(1 for s in real for c in s["cands"] if isinstance(c, dict) and not c.get("blocked"))
    blocked_cap = sum(1 for s in real for c in s["cands"] if isinstance(c, dict) and "engine cap" in str(c.get("blocked") or ""))
    n_c = sum(1 for s in real for c in s["cands"] if isinstance(c, dict))
    return {"result": "mismatch" if carry else "match", "bug": bool(carry), "risk_yaml_max_positions_per_cluster": risk.get("max_positions_per_cluster"),
            "cap3_from": CAP3_TS, "packets_after_cap3": len(after), "packets_after_cap3_with_sentence": len(carry),
            "non_test_sessions_with_sentence": len(real), "sessions": [s["id"] for s in carry],
            "packet_versions": dict(Counter(s["meta"].get("packet_version") for s in carry)), "harness": dict(Counter(s["meta"].get("harness") for s in carry)),
            "decisions_in_those_sessions": dict(acts), "takes": takes, "reasons_citing_one_position": one_cite,
            "sessions_citing_one_position": sess_one, "reasons_citing_family_cap": cap_cite,
            "packets_before_cap3_with_sentence": len(before), "candidates_in_those_sessions": n_c,
            "candidates_unblocked": unblocked, "candidates_blocked_at_engine_cap": blocked_cap,
            "note": "candidates.json 'blocked' text is built from risk.yaml (cap 3), so the same packet states both the cap-1 rule line and cap-3 block reasons"}


def d_pkt_2(S: list[dict]) -> dict:
    st = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
    from ai_trader.agent.decision import SLOT_HOURS

    cfg = sorted(int(x[:2]) for x in st["schedule"]["sessions_utc"])
    slots = Counter()
    combos: dict[str, set] = {}
    for s in S:
        m = s["meta"]
        sl = _dt(m.get("slot"))
        if sl is not None and not m.get("pipeline_test"):
            slots[sl.hour] += 1
        pv = m.get("prompt_version")
        if pv:
            combos.setdefault(pv, set()).add(f"{m.get('packet_version')}|{m.get('harness')}")
    a = sorted(SLOT_HOURS) != cfg
    b = any(len(v) > 1 for v in combos.values())
    return {"result": "mismatch" if (a or b) else "match", "bug": False, "label": True, "settings_sessions_utc": st["schedule"]["sessions_utc"],
            "harness_SLOT_HOURS": list(SLOT_HOURS), "recorded_slot_hours": dict(sorted(slots.items())), "a_slots_differ": a,
            "settings_prompt_version": st["llm"]["prompt_version"], "pairs_per_prompt_version": {k: sorted(v) for k, v in combos.items()},
            "b_prompt_version_spans_pairs": b}


def d_pkt_3(S: list[dict]) -> dict:
    n_s = n_c = bad_c = null_c = 0
    bad_s, bad_take = [], []
    for s in S:
        m = s["meta"]
        sl = _dt(m.get("slot"))
        if sl is None:
            continue
        n_s += 1
        bad = 0
        for c in s["cands"]:
            if not isinstance(c, dict):
                continue
            n_c += 1
            sc = _dt(c.get("signal_close"))
            if sc is None:
                null_c += 1
                continue
            if sc != sl:
                bad += 1
        if bad:
            bad_c += bad
            bad_s.append({"id": s["id"], "slot": m.get("slot"), "bad": bad, "test": bool(m.get("pipeline_test")),
                          "closes": sorted({c.get("signal_close") for c in s["cands"] if isinstance(c, dict) and c.get("signal_close")})})
            if any(d.get("action") == "take" for d in s["decisions"]):
                bad_take.append(s["id"])
    return {"result": "mismatch" if bad_c else "match", "bug": bool(bad_c), "sessions": n_s, "candidates": n_c, "null_signal_close": null_c,
            "candidates_signal_close_ne_slot": bad_c, "sessions_affected": len(bad_s), "sessions_affected_with_take": bad_take, "examples": bad_s[:20]}


def d_pkt_4(S: list[dict]) -> dict:
    import numpy as np

    first: dict[tuple, dict] = {}
    for p in sorted((ROOT / "data" / "journal" / "sigma_shadow").glob("20*.jsonl")):
        for x in C.jsonl(p):
            h = (x.get("h") or {}).get("4h") or {}
            if not h or h.get("late"):
                continue
            k = (x.get("symbol"), h.get("bar_start"))
            if k not in first or x.get("run_ts", "") < first[k].get("run_ts", ""):
                first[k] = {"run_ts": x.get("run_ts"), "robust_bc": h.get("robust_bc"), "spec": x.get("spec_in_force")}
    rat, n, null_shadow, nomatch, rows = [], 0, 0, 0, []
    for s in S:
        for c in s["cands"]:
            if not isinstance(c, dict) or c.get("freq") != "4h" or c.get("sigma_per_bar") is None or not c.get("signal_close"):
                continue
            n += 1
            sc = _dt(c["signal_close"]).isoformat()
            f = first.get((c["symbol"], sc))
            if f is None:
                nomatch += 1
                continue
            if f["robust_bc"] is None:
                null_shadow += 1
                continue
            r = float(c["sigma_per_bar"]) / float(f["robust_bc"])
            rat.append(r)
            if len(rows) < 12:
                rows.append({"session": s["id"], "symbol": c["symbol"], "bar": sc, "sigma_per_bar": c["sigma_per_bar"], "robust_bc_4h": f["robust_bc"], "ratio": r})
    a = np.array(rat)
    mis = int((np.abs(a - 1) > 1e-9).sum()) if len(a) else 0
    q = (lambda v: float(np.quantile(a, v))) if len(a) else (lambda v: None)
    return {"result": "mismatch" if mis else ("match" if len(a) else "descriptive"), "bug": bool(mis), "candidates_4h": n,
            "shadow_keys": len(first), "no_shadow_line": nomatch, "shadow_robust_bc_null": null_shadow, "matched": len(a),
            "differ_gt_1e-9": mis, "ratio_q05_q50_q95": [q(0.05), q(0.5), q(0.95)], "ratio_min_max": [float(a.min()), float(a.max())] if len(a) else None,
            "abs_log_ratio_gt_5pct": int((np.abs(np.log(a)) > 0.05).sum()) if len(a) else 0, "examples": rows}


def d_pkt_5() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    src = (ROOT / "src" / "ai_trader" / "agent" / "decision.py").read_text(encoding="utf-8").splitlines()
    line = src[309]
    m = re.search(r"entry \|s\| >= ([0-9.]+); WS16: fragile edge, IC ~([0-9.]+)", line)
    rep = (ROOT / "research" / "reports" / "ws16_2026-11-27.md").read_text(encoding="utf-8").splitlines()
    ic = re.search(r"zoo_ew IC with the next 7-day standardised return is \+?([0-9.]+)|IC of zoo_ew with the next 7-day standardised return is \+?([0-9.]+)", rep[13])
    ic_zoo = float(next(g for g in ic.groups() if g)) if ic else None
    tsm = re.search(r"tsmom_30d is the strongest single signal \(IC \+?([0-9.]+)", rep[13])
    th_text, ic_text = (float(m.group(1)), float(m.group(2))) if m else (None, None)
    ok = m is not None and th_text == TS.THETA == 0.30 and ic_zoo is not None and round(ic_zoo, 2) == ic_text
    return {"result": "match" if ok else "mismatch", "bug": not ok, "decision_py_310": line.strip(), "theta_text": th_text, "THETA": TS.THETA,
            "ic_text": ic_text, "ws16_ic_zoo_ew": ic_zoo, "ws16_ic_tsmom_30d": float(tsm.group(1)) if tsm else None,
            "note": "the line sits under both signals; tsmom_30d's IC (+0.056) rounds to 0.06 (reported, not judged)"}


def d_pnr_1() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.dchk5.sect import risk_decisions

    risk = yaml.safe_load((ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))
    live_min = (risk.get("live_small") or risk.get("live") or {}).get("min_net_expected_r") if isinstance(risk.get("live_small") or risk.get("live"), dict) else None
    rows = risk_decisions()
    tr = []
    for x in rows:
        it = x.get("intent") or {}
        d = x.get("decision") if isinstance(x.get("decision"), dict) else {}
        if it.get("family") == "trend" or str(it.get("strategy", "")).startswith("trend"):
            tr.append({"ts": x.get("ts"), "file": x["_file"], "strategy": it.get("strategy"), "net_er_r_sent": it.get("net_er_r"),
                       "net_er_r_engine": d.get("net_er_r"), "decision": d.get("decision"), "rejections": d.get("rejections"),
                       "env": x.get("environment")})
    at10 = [t for t in tr if t["net_er_r_sent"] is not None and math.isclose(float(t["net_er_r_sent"]), 0.1, abs_tol=1e-12)]
    ev_rej = [t for t in at10 if "net_er_below_min" in (t["rejections"] or [])]
    return {"result": "mismatch" if ev_rej else "match", "bug": False, "fragility": True, "PRIOR_NET_R": TS.PRIOR_NET_R,
            "risk_yaml_min_net_expected_r": risk.get("min_net_expected_r"), "risk_yaml_live_min_net_expected_r": live_min,
            "margin_R": TS.PRIOR_NET_R - float(risk.get("min_net_expected_r")), "gate_code": "crates/at-risk/src/live.rs:903 rejects x < min (inclusive pass at equality)",
            "f64_equal": float("0.10") == float("0.1"), "journaled_trend_decisions": len(tr), "journaled_at_0p10": len(at10),
            "at_0p10_rejected_for_ev": len(ev_rej), "at_0p10_decisions": dict(Counter(t["decision"] for t in at10)),
            "at_0p10_rejection_reasons": dict(Counter(r for t in at10 for r in (t["rejections"] or []))), "rows": tr[:20]}
