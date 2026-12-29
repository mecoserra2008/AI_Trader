"""H-DCAL-1: the desk's avoid rules block worse trades than the desk takes: forward from 2027-01-01, the counterfactual net
R of candidates blocked ONLY by avoid rules is lower than that of the candidates the gate passes (block DESKCAL).

Feed (writer): the desk's decision sessions, scripts/decision_session.py -> ai_trader.agent.decision.prepare (harness
decision_session.v5, every 4 h at hh:09 in the desk cycle; not a desk_start.sh loop):
  data/sessions/S<yyyymmdd-hhmm>/session.json     as_of, pipeline_test, paper_gate, tool_versions.rules_hash
  data/sessions/S<yyyymmdd-hhmm>/candidates.json  one row per candidate: symbol, side, sleeve, signal_close (or shock_ts),
                                                  entry, stop, net_er, blocked (the full block string, empty if passed) and
                                                  gate {decision, blocked_by, reasons, warnings}
  The same candidate set feeds the bias ledger's blocked-trade outcomes (research.biases.veto_events -> vetoes.parquet)
  and the shadow graded gate (research.bias_shadow -> data/research/biases/shadow/).

Definitions (frozen):
  candidate   a gated row (has 'gate') with side long / short, a signal time t0 = signal_close or shock_ts, numeric entry and
              stop with entry != stop; unique by (symbol, side, sleeve, t0), the FIRST session (in time) wins, as in
              research.biases.veto_events / bias_shadow.score. Pipeline-test sessions are skipped. t0 >= 2027-01-01 00:00 UTC.
  taken       the row's `blocked` is empty (the gate passed it; the paper decision is downstream and identical for both).
  blocked     split_blocked (copied verbatim from research.bias_shadow) finds >= 1 avoid-rule block (gate blocked_by R-...,
              or the S4 TradFi-weekend block = R-PX-9) and NO E[R] block and NO other block piece: the avoid rules alone
              blocked it. Every blocking rule must be in the frozen rule list (research/rules.yaml at registration,
              frozen_dcal1.json); otherwise the candidate is a descriptive row only.
  sleeves     only sleeves present in the sessions at registration (frozen_dcal1.json); new sleeves are descriptive only.
  outcome     score_event (copied verbatim from research.biases): entry at the candidate's price, its stop, exit at the stop
              (worst case inside a bar) or at the close 24 h after t0 on Bybit 1h bars read point in time, net of 10.8 bp.
Unit: the UTC day of t0. B_d = mean R of the blocked candidates of day d, T_d = mean R of the taken candidates of day d
  (days with >= 1 scored candidate of the kind). Blocked days are mostly TradFi weekends (R-PX-9), so the comparison is
  across days, which is exactly what the avoid rules claim (blocked days earn less than taken days).
Sample: let D_B / D_T be the dates of the 24th blocked-day / 24th taken-day; E = max(D_B, D_T); every blocked-day and
  taken-day with date <= E. Test: Welch t of mean(B_d) - mean(T_d), H1 < 0. Backstop 2027-12-31 (minimum 10 / 10 days).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.dcal1 status
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskcal.dcal1 read      # refuses until due
"""

from __future__ import annotations

import json
import re
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from ai_trader.research.deskcal import common as C

HID = "H-DCAL-1"
FROZEN = json.loads((C.PKG / "frozen_dcal1.json").read_text(encoding="utf-8"))
FROZEN_RULES = frozenset(FROZEN["rule_ids"])
FROZEN_SLEEVES = frozenset(FROZEN["sleeves"])
MIN_RULE_ARM = 30

# ---- copied verbatim from research.bias_shadow (bias_shadow.v1) so the read cannot drift with that module
S4 = "TradFi weekend: no new directional entries (S4)"     # agent.session's own R-PX-9 block of the candidate builder
EV_RE = re.compile(r"net E\[R\][^;(]*(?:\([^)]*\))?")     # "... (paper gate; engine rejects)" has a ";" inside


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


# ---- copied verbatim from research.biases (biases.v1): the ledger's blocked-trade scorer
VETO_H_HOURS = 24
VETO_COST_BPS = 10.8          # peg entry 2 + 1.3 slip, taker exit 5.5 + 2 slip (stress.Costs defaults)


def score_event(ev: dict[str, Any], bars: Any, as_of: datetime, horizon_h: int = VETO_H_HOURS) -> float | None:
    """Net R of the blocked candidate had it been taken: stop first (worst case inside a bar), else the close after
    horizon_h hours. None if the window is not complete at as_of or bars are missing."""
    t0 = ev["t0"]
    t1 = t0 + timedelta(hours=horizon_h)
    if t1 > as_of or bars is None:
        return None
    ts, hi, lo, cl = bars
    a = int(np.searchsorted(ts, int(t0.timestamp() * 1000), "left"))
    b = int(np.searchsorted(ts, int(t1.timestamp() * 1000), "left"))
    if b - a < 0.9 * horizon_h:
        return None
    d = 1.0 if ev["side"] == "long" else -1.0
    e, s = ev["entry"], ev["stop"]
    risk = abs(e - s)
    if (d > 0 and s >= e) or (d < 0 and s <= e):
        return None
    cost = VETO_COST_BPS * 1e-4 * e / risk
    for i in range(a, b):
        if (d > 0 and lo[i] <= s) or (d < 0 and hi[i] >= s):
            return -1.0 - cost
    return d * (cl[b - 1] - e) / risk - cost


def lake_bars(as_of: datetime):
    """(symbol, start) -> (open_ms, high, low, close) of Bybit 1h bars known at as_of (as research.biases.lake_reader)."""
    from ai_trader.research.frame import market_frame

    cache: dict[str, Any] = {}

    def read(sym: str, start: datetime):
        if sym not in cache:
            try:
                f = market_frame(sym, "1h", as_of, start=start - timedelta(days=40), funding=False, oi=False)
                cache[sym] = (f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), f["high"].to_numpy().astype(float),
                              f["low"].to_numpy().astype(float), f["close"].to_numpy().astype(float))
            except Exception:  # noqa: BLE001 - a symbol the lake cannot serve is unscored
                cache[sym] = None
        return cache[sym]

    return read


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def candidates(sessions_dir: Path | None = None, since: datetime | None = None) -> list[dict]:
    """Unique forward candidates with their category: taken | blocked | desc_new_rule | desc_new_sleeve | other."""
    sdir = sessions_dir or C.ROOT / "data" / "sessions"
    since = since or C.DCAL_FROM
    seen: dict[tuple, dict] = {}
    for d in sorted(sdir.glob("S*")):
        try:
            meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
            rows = json.loads((d / "candidates.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("pipeline_test"):
            continue
        for r in rows if isinstance(rows, list) else []:
            if not isinstance(r, dict) or "gate" not in r or r.get("side") not in ("long", "short"):
                continue
            t0 = r.get("signal_close") or r.get("shock_ts")
            e, s = _num(r.get("entry")), _num(r.get("stop"))
            if not t0 or e is None or s is None or e <= 0 or s <= 0 or e == s:
                continue
            t0 = C.utc(t0)
            key = (r.get("symbol"), r.get("side"), r.get("sleeve"), t0.isoformat())
            if t0 < since or key in seen:
                continue
            sp = split_blocked(r)
            sleeve_ok = r.get("sleeve") in FROZEN_SLEEVES
            if not r.get("blocked"):
                cat = "taken" if sleeve_ok else "desc_new_sleeve"
            elif sp["bias_rules"] and not sp["ev"] and sp["other"] is None:
                if not sleeve_ok:
                    cat = "desc_new_sleeve"
                elif all(x in FROZEN_RULES for x in sp["bias_rules"]):
                    cat = "blocked"
                else:
                    cat = "desc_new_rule"
            else:
                cat = "other"
            seen[key] = {"session": d.name, "symbol": r.get("symbol"), "side": r["side"], "sleeve": r.get("sleeve"), "t0": t0,
                         "entry": e, "stop": s, "cat": cat, "rules": sp["bias_rules"], "day": t0.date()}
    return sorted(seen.values(), key=lambda x: (x["t0"], x["symbol"] or "", x["sleeve"] or "", x["side"]))


def _days(cands: list[dict], cat: str) -> list[date]:
    return sorted({c["day"] for c in cands if c["cat"] == cat})


def status(sessions_dir: Path | None = None, today: date | None = None) -> dict:
    """Counts only (no outcome is scored): forward candidates by category and the days with >= 1 candidate of each kind
    whose 24 h windows are complete (day + 2 <= today; an upper bound on the scored days at a read)."""
    today = C.today_utc(today)
    cs = candidates(sessions_dir)
    done = [c for c in cs if c["day"] + timedelta(days=2) <= today]
    cats: dict[str, int] = {}
    for c in cs:
        cats[c["cat"]] = cats.get(c["cat"], 0) + 1
    return {"id": HID, "candidates": cats, "blocked_days_complete": len(_days(done, "blocked")),
            "taken_days_complete": len(_days(done, "taken")), "need": C.N[HID], "backstop": str(C.BACKSTOP[HID])}


def sample(scored: list[dict], need: dict[str, int]) -> tuple[list[dict], date | None]:
    """The registered sample: every blocked / taken scored candidate with day <= E, E = max(24th blocked-day, 24th taken-day)."""
    bd, td = _days(scored, "blocked"), _days(scored, "taken")
    if len(bd) < need["blocked_days"] or len(td) < need["taken_days"]:
        return [], None
    E = max(bd[need["blocked_days"] - 1], td[need["taken_days"] - 1])
    return [c for c in scored if c["cat"] in ("blocked", "taken") and c["day"] <= E], E


def day_means(xs: list[dict], cat: str) -> dict[date, float]:
    by: dict[date, list[float]] = {}
    for c in xs:
        if c["cat"] == cat:
            by.setdefault(c["day"], []).append(c["r"])
    return {d: float(np.mean(v)) for d, v in sorted(by.items())}


def decide(xs: list[dict]) -> dict:
    B, T = day_means(xs, "blocked"), day_means(xs, "taken")
    w = C.welch(list(B.values()), list(T.values()))
    verdict = C.seg_verdict(w["diff"], w["p_lt"], w["p_gt"], -1)
    arms, p = {}, {}
    rules = sorted({r for c in xs if c["cat"] == "blocked" for r in c["rules"]})
    for rid in rules:
        sub = [c for c in xs if c["cat"] == "blocked" and rid in c["rules"]]
        if len(sub) < MIN_RULE_ARM:
            arms[rid] = {"n": len(sub), "note": f"< {MIN_RULE_ARM} blocked candidates: no arm test"}
            continue
        wr = C.welch(list(day_means(sub, "blocked").values()), list(T.values()))
        arms[rid] = {"n": len(sub), **wr}
        p[rid] = wr["p_lt"]
    hp = C.holm(p)
    for rid in hp:
        arms[rid]["holm_p_lt"] = hp[rid]
    by_sleeve = {}
    for sl in sorted({c["sleeve"] for c in xs}):
        sx = [c for c in xs if c["sleeve"] == sl]
        by_sleeve[sl] = C.welch(list(day_means(sx, "blocked").values()), list(day_means(sx, "taken").values()))
    cand = {k: {"n": sum(c["cat"] == k for c in xs), "mean_r": float(np.mean([c["r"] for c in xs if c["cat"] == k]))}
            for k in ("blocked", "taken") if any(c["cat"] == k for c in xs)}
    return {"verdict": verdict, "welch_days": w, "blocked_days": len(B), "taken_days": len(T), "candidate_level": cand,
            "rule_arms_information": arms, "by_sleeve_information": by_sleeve}


def read(today: date | None = None, sessions_dir: Path | None = None, as_of: datetime | None = None, bars=None,
         record: bool = False) -> dict:
    today = C.today_utc(today)
    st = status(sessions_dir, today)
    C.count_gate(HID, {"blocked_days": st["blocked_days_complete"], "taken_days": st["taken_days_complete"]}, today)
    as_of = as_of or datetime.now(UTC)
    reader = bars or lake_bars(as_of)
    cs = [c for c in candidates(sessions_dir) if c["cat"] != "other"]
    scored = []
    for c in cs:
        r = score_event(c, reader(c["symbol"], c["t0"]), as_of)
        if r is not None:
            scored.append({**c, "r": float(r)})
    have = {"blocked_days": len(_days(scored, "blocked")), "taken_days": len(_days(scored, "taken"))}
    n = C.count_gate(HID, have, today)
    xs, E = sample(scored, n)
    if not xs:
        C.refuse(HID, f"scored days {have} below {n}")
    out = {"id": HID, "as_of": as_of, "window_end_day": E, "n": n, "backstop_read": n != C.N[HID], **decide(xs),
           "descriptive_rows": {k: sum(c["cat"] == k for c in scored if c["day"] <= E) for k in ("desc_new_rule", "desc_new_sleeve")},
           "info": C.ledger_n("DESK-BLK")}
    C.write_json("dcal1_read.json", out)
    if record:
        from ai_trader.research.hypotheses import record as rec

        w = out["welch_days"]
        rec(HID, "clean_holdout", out["verdict"],
            {"diff_r": w["diff"], "mean_blocked_days": w.get("mean_a"), "mean_taken_days": w.get("mean_b"), "t": w["t"], "df": w["df"],
             "p_lt": w["p_lt"], "p_gt": w["p_gt"], "blocked_days": out["blocked_days"], "taken_days": out["taken_days"],
             "backstop_read": out["backstop_read"], "tier3a": False},
            note=f"{HID}: avoid-rule-only blocked vs taken candidates, day-mean counterfactual net R (Welch, H1 < 0)",
            data="data/research/deskcal/dcal1_read.json")
    return out


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"
    if cmd == "status":
        print(json.dumps(status(), indent=1, default=str))
    elif cmd == "read":
        print(json.dumps(C.jsonable(read(record="--record" in argv)), indent=1, default=str))
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
