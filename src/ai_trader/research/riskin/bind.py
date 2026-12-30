"""D-RISKCFG-BIND (RISKIN, registered with block KILLMON): how often does each never-audited risk limit bind?

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.riskin.bind     # -> data/research/riskin/D-RISKCFG-BIND.json

Read-only on every risk decision journaled by at-risk: paper (data/journal/<day>/risk_decision.jsonl, both the book's
`decisions` lists and the exec-intents `decision` rows; data/exec/paper_book/decisions/*.jsonl), replay (data/exec/decisions/replay-*.jsonl) and live
(data/journal/live*/<day>/risk_decision.jsonl). Per source: decisions, unique intents, rejections by reason, the decisions
where a reason is the ONLY rejection (it alone bound), first / last date. Limits audited (risk.yaml) and their reason codes:
  daily_loss_limit_pct -> daily_loss_limit (paper) | daily_loss_stop, daily_loss_budget (live)
  max_gross_exposure_x -> max_gross_exposure (paper) | max_gross_notional (live)
  max_open_positions -> max_open_positions | cluster cap -> max_positions_per_cluster (paper) | max_same_direction, correlated_hedge (live)
  max_stop_distance_pct -> stop_too_far | margin_buffer -> insufficient_margin (live)
  slot_replacement_hurdle_r -> no reason code; at-risk's should_replace has no caller (code inspection)
  min_obs fail-closed -> not journaled per decision; corr_cache.json nulls counted (current cache only)
No balance / equity / margin amount is written.
"""

from __future__ import annotations

import glob
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from .liq import OUT, ROOT, guard

LIMITS = {
    "daily_loss_limit_pct": ("daily_loss_limit", "daily_loss_stop", "daily_loss_budget"),
    "max_gross_exposure_x": ("max_gross_exposure", "max_gross_notional"),
    "max_open_positions": ("max_open_positions",),
    "cluster_cap": ("max_positions_per_cluster", "max_same_direction", "correlated_hedge"),
    "max_stop_distance_pct": ("stop_too_far",),
    "margin_buffer": ("insufficient_margin",),
    "max_new_trades_per_day": ("max_new_trades_per_day", "max_entries_per_day"),
    "max_loss_per_trade": ("max_loss_per_trade", "min_lot_over_max_loss"),
    "stop_cap_sigma": ("stop_beyond_max_sigma",),
}


def _rows(path: str) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
    return out


def decisions() -> list[dict]:
    """(source, mode, day, intent_id, decision, rejections) for every journaled at-risk decision."""
    out = []

    seen: set = set()

    def add(src: str, d: dict, day: str) -> None:
        """Paper / replay rows are keyed by their own mode and run (a replay journaled under data/journal counts as replay);
        the same decision journaled twice (journal and data/exec/decisions) counts once."""
        if not isinstance(d, dict) or "rejections" not in d:
            return
        mode = d.get("mode")
        if not src.startswith("live"):
            run_ = str(d.get("run") or "")
            src = "replay" if (mode == "replay" or run_.startswith("replay")) else f"paper_{run_ or 'unknown'}"
        key = (src, d.get("run"), d.get("intent_id"), d.get("decided_at_ms") or d.get("decided_at"), d.get("symbol"), tuple(d.get("rejections") or []))
        if key in seen:
            return
        seen.add(key)
        out.append({"source": src, "mode": mode, "day": day, "intent_id": d.get("intent_id"), "decision": d.get("decision"),
                    "action": d.get("action"), "rejections": list(d.get("rejections") or []), "symbol": d.get("symbol"), "clusters": d.get("clusters")})

    for f in sorted(glob.glob(str(ROOT / "data" / "journal" / "*" / "risk_decision.jsonl"))):
        day = Path(f).parent.name
        for r in _rows(f):
            for d in r.get("decisions") or []:
                add("paper_book", d, day)
            if isinstance(r.get("decision"), dict):
                add(f"paper_{r.get('source', 'exec')}", r["decision"], day)
    for f in sorted(glob.glob(str(ROOT / "data" / "journal" / "live*" / "*" / "risk_decision.jsonl"))):
        src, day = Path(f).parent.parent.name, Path(f).parent.name
        for r in _rows(f):
            if isinstance(r.get("decision"), dict):
                add(src, r["decision"], day)
    for f in sorted(glob.glob(str(ROOT / "data" / "exec" / "decisions" / "*.jsonl")) + glob.glob(str(ROOT / "data" / "exec" / "paper_book" / "decisions" / "*.jsonl"))):
        for r in _rows(f):
            add("replay" if "replay" in Path(f).name else "exec_paper", r, (r.get("decided_at") or "")[:10])
    return out


def summarise(rows: list[dict]) -> dict:
    by: dict[str, dict] = {}
    for src in sorted({r["source"] for r in rows}):
        rs = [r for r in rows if r["source"] == src]
        rej = [r for r in rs if r["rejections"]]
        reasons = Counter(x for r in rs for x in set(r["rejections"]))
        sole = Counter(r["rejections"][0] for r in rs if len(set(r["rejections"])) == 1)
        uniq = {r["intent_id"] for r in rs if r["intent_id"]}
        lim = {}
        for name, codes in LIMITS.items():
            hit = [r for r in rs if set(r["rejections"]) & set(codes)]
            alone = [r for r in hit if set(r["rejections"]) <= set(codes)]
            lim[name] = {"decisions_with_reason": len(hit), "sole_binding": len(alone), "unique_intents_sole": len({r["intent_id"] for r in alone}),
                         "share_of_decisions": len(hit) / len(rs) if rs else None, "share_of_rejections": len(hit) / len(rej) if rej else None}
        by[src] = {"decisions": len(rs), "unique_intents": len(uniq), "accepted": sum(1 for r in rs if r["decision"] == "accept"), "rejected": len(rej),
                   "days": [min(r["day"] for r in rs), max(r["day"] for r in rs)], "reasons": dict(reasons.most_common()), "sole_reason": dict(sole.most_common()),
                   "limits": lim}
    return by


def run() -> dict:
    rows = decisions()
    cc = ROOT / "data" / "live" / "corr_cache.json"
    corr = json.loads(cc.read_text(encoding="utf-8")) if cc.is_file() else {}
    res = {"id": "D-RISKCFG-BIND", "computed_at": datetime.now(UTC).isoformat(timespec="seconds"), "n_rows": len(rows), "by_source": summarise(rows),
           "slot_replacement_hurdle_r": {"reason_code": None, "callers_of_should_replace": 0,
                                         "note": "crates/at-risk/src/lib.rs should_replace is defined and unit-tested but called nowhere (grep over crates/ and src/): the limit is inert"},
           "min_obs_fail_closed": {"corr_cache_symbols": len(corr), "corr_cache_null": sum(1 for v in corr.values() if v.get("corr") is None),
                                   "note": "the unknown-correlation -> btc_beta path is not journaled per decision; only the current cache is visible"}}
    p = guard(OUT / "D-RISKCFG-BIND.json")
    p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8", newline="\n")
    return res


if __name__ == "__main__":
    r = run()
    for s, v in r["by_source"].items():
        print(s, v["decisions"], v["unique_intents"], v["accepted"], v["rejected"], v["days"])
        print("   ", {k: (x["decisions_with_reason"], x["sole_binding"]) for k, x in v["limits"].items() if x["decisions_with_reason"]})
        print("    top reasons", dict(list(v["reasons"].items())[:8]))
