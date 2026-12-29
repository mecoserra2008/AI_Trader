"""DCHK6 section 7a: execution path (intent -> engine -> order -> fill -> journal -> scorecard). Read-only.

Every function returns a dict with `result` (match / mismatch / gap / descriptive), `bug`, `premise` (PS-1 on the cited
lines at origin/main), the rate and the impact. Nothing here writes outside data/research/dchk6/.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from ai_trader.research.dchk6 import common as C

CAP_HARD = 4.0


# ------------------------------------------------------------------------------------------------------------ loaders
def paper_decisions() -> list[dict]:
    return list(C.jsonl(C.PAPER / "decisions" / "ai.jsonl"))


def paper_fills() -> list[dict]:
    return list(C.jsonl(C.PAPER / "paper" / "ai" / "fills.jsonl"))


def paper_trades() -> list[dict]:
    return list(C.jsonl(C.PAPER / "paper" / "ai" / "trades.jsonl"))


def session_docs() -> list[dict]:
    out = []
    for s in C.sessions():
        out.append({"dir": s, "name": s.name, "session": C.read_json(s / "session.json", {}) or {},
                    "submitted": C.read_json(s / "submitted.json"), "candidates": C.read_json(s / "candidates.json", []) or [],
                    "decision": C.read_json(s / "decision.json")})
    return out


def _bars_1h(lake, sym: str, start, end):
    import polars as pl

    try:
        b = lake.bars(sym, "1h", end, start=start)
    except Exception:  # noqa: BLE001 - a symbol without lake bars is counted as missing
        return None
    if b is None or b.height == 0:
        return None
    return b.select("event_ts", "open", "high", "low", "close").sort("event_ts").unique("event_ts", keep="last", maintain_order=True).with_columns(
        pl.col("event_ts").dt.convert_time_zone("UTC"))


# ------------------------------------------------------------------------------------------------------------ D-EXE-1
def d_exe_1(lake=None) -> dict:
    """Decision-to-fill drift of paper entries and the stop distance at the fill; candidate-wide size at the next 1h open."""
    from ai_trader.storage.lake import Lake

    lake = lake or Lake()
    cites = [C.cited("src/ai_trader/agent/session.py", 276, 277, ['px = float(last["close"])']),
             C.cited("crates/at-exec/src/paper.rs", 513, 529, ["peg_slip_bps", "let px = open * (1.0 + s * slip / 1e4);"]),
             C.cited("crates/at-exec/src/paper.rs", 476, 476, ["r_multiple: if p.risk_usd > 0.0 { pnl / p.risk_usd }"]),
             C.cited("src/ai_trader/risk/stop_posterior.py", 249, 249, ['abs(math.log(float(t["entry_price"]) / float(stop)))'])]
    fills = {f["id"]: f for f in paper_fills() if f.get("kind") == "entry"}
    rows = []
    for d in paper_decisions():
        if d.get("decision") != "accept" or d.get("action") != "open":
            continue
        f = fills.get(d["intent_id"])
        if f is None:
            rows.append({"intent_id": d["intent_id"], "symbol": d["symbol"], "filled": False})
            continue
        e, fp, st = float(d["entry"]), float(f["price"]), float(d["stop"])
        sig = abs(math.log(st / e)) / float(d["stop_sigma"]) if d.get("stop_sigma") else None
        at_fill = abs(math.log(st / fp)) / sig if sig else None
        risk_fill = abs(fp - st) * float(d["qty"]) + fp * float(d["qty"]) * (2.0 + 5.5 + 2.0) / 1e4
        rows.append({"intent_id": d["intent_id"], "symbol": d["symbol"], "strategy": d["strategy"], "side": d["side"], "filled": True,
                     "decided_at": d["decided_at"], "fill_ts": C.iso_ms(f["ts"]), "decision_px": e, "fill_px": fp,
                     "drift_bp": 1e4 * math.log(fp / e) * (1 if d["side"] == "long" else -1),
                     "stop_sigma_planned": d.get("stop_sigma"), "stop_sigma_at_fill": at_fill,
                     "risk_usd_planned": d["risk_usd"], "risk_usd_at_fill_approx": risk_fill})
    filled = [r for r in rows if r["filled"]]
    past_cap = [r for r in filled if r["stop_sigma_at_fill"] is not None and r["stop_sigma_at_fill"] > CAP_HARD]
    drifts = np.array([r["drift_bp"] for r in filled]) if filled else np.zeros(0)

    # candidate-wide size: stop distance at the next 1h open after as_of (what a fill at the next open would see)
    import polars as pl

    cand = []
    for s in session_docs():
        a = s["session"].get("as_of")
        if not a:
            continue
        t0 = C.parse_ts(a)
        cap = s["session"].get("stop_cap_sigma")
        for c in s["candidates"]:
            if not c.get("sigma_per_bar") or not c.get("stop") or not c.get("entry"):
                continue
            cand.append((t0, cap, c))
    syms = sorted({c["symbol"] for _, _, c in cand})
    bars = {}
    if cand:
        lo = min(t for t, _, _ in cand) - timedelta(hours=2)
        hi = max(t for t, _, _ in cand) + timedelta(hours=3)
        for sy in syms:
            bars[sy] = _bars_1h(lake, sy, lo, hi)
    stats = {"n": 0, "no_bar": 0, "past_cap_at_next_open": 0, "past_hard4_at_next_open": 0, "past_cap_at_decision": 0, "stop_through_at_next_open": 0}
    dd = []
    for t0, cap, c in cand:
        b = bars.get(c["symbol"])
        if b is None:
            stats["no_bar"] += 1
            continue
        nxt = b.filter(pl.col("event_ts") > t0).head(1)
        if nxt.height == 0:
            stats["no_bar"] += 1
            continue
        o = float(nxt["open"][0])
        e, st, sg = float(c["entry"]), float(c["stop"]), float(c["sigma_per_bar"])
        side = 1 if c["side"] == "long" else -1
        stats["n"] += 1
        dd.append(1e4 * math.log(o / e) * side)
        if (o - st) * side <= 0:
            stats["stop_through_at_next_open"] += 1
            continue
        k_dec = abs(math.log(st / e)) / sg
        k_next = abs(math.log(st / o)) / sg
        capv = float(cap) if cap else CAP_HARD
        stats["past_cap_at_decision"] += int(k_dec > capv + 1e-9)
        stats["past_cap_at_next_open"] += int(k_next > capv + 1e-9)
        stats["past_hard4_at_next_open"] += int(k_next > CAP_HARD)
    dd = np.array(dd)
    bug = bool(past_cap) or (len(drifts) and float(np.median(np.abs(drifts))) > 1.3)
    return {"result": "mismatch" if bug else "match", "bug": bool(bug), "premise": C.premise(*cites), "cites": cites,
            "paper_entries": len(rows), "paper_filled": len(filled), "entries_past_4sigma_at_fill": len(past_cap),
            "drift_bp_adverse_positive": [round(x, 1) for x in drifts.tolist()],
            "median_abs_drift_bp": float(np.median(np.abs(drifts))) if len(drifts) else None, "entries": filled,
            "candidates": stats, "candidate_drift_bp_quantiles": {q: float(np.quantile(dd, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)} if len(dd) else None,
            "candidate_median_abs_drift_bp": float(np.median(np.abs(dd))) if len(dd) else None,
            "share_past_cap_at_next_open": stats["past_cap_at_next_open"] / stats["n"] if stats["n"] else None}


# ------------------------------------------------------------------------------------------------------------ D-EXE-2
def d_exe_2(df=None) -> dict:
    """AI arm by submitted ids vs engine-accepted ids; n_ai and the paired difference both ways (scorecard read-only)."""
    import polars as pl

    from ai_trader.agent import scorecard as sc

    cites = [C.cited("src/ai_trader/agent/scorecard.py", 183, 183, ['"ai": c["id"] in submitted.get("ids", [])']),
             C.cited("src/ai_trader/agent/decision.py", 1002, 1012, ['"accepted": acc', 'if d["decision"] == "accept":'])]
    docs = session_docs()
    sub_ids, acc_ids, rej = 0, 0, []
    acc_set = set()
    for s in docs:
        sb = s["submitted"]
        if not sb or sb.get("pipeline_test"):
            continue
        ids = [i for i in sb.get("ids", []) if i not in (sb.get("tests") or [])]
        acc = set(sb.get("accepted") or [])
        sub_ids += len(ids)
        acc_ids += len([i for i in ids if i in acc])
        for i in ids:
            if i in acc:
                acc_set.add((s["name"], i))
            else:
                c = next((c for c in s["candidates"] if c["id"] == i), {})
                rej.append({"session": s["name"], "id": i, "symbol": c.get("symbol"), "sleeve": c.get("sleeve"),
                            "rejections": (sb.get("rejected") or {}).get(i), "has_accepted_field": "accepted" in sb})
    # retaken later: same symbol + sleeve accepted in a later session
    acc_later = defaultdict(list)
    for (sname, i) in acc_set:
        acc_later[i].append(sname)
    for r in rej:
        r["retaken_accepted_in"] = sorted(x for x in acc_later.get(r["id"], []) if x > r["session"])
    out = {"result": "mismatch" if rej else "match", "bug": bool(rej), "premise": C.premise(*cites), "cites": cites,
           "submitted_ai_ids": sub_ids, "accepted_ai_ids": acc_ids, "rejected_but_counted": len(rej), "rejected": rej}
    if df is None:
        df = sc.run()
    if df.height:
        keys = pl.DataFrame({"session": [a for a, _ in acc_set], "id": [b for _, b in acc_set], "acc": [True] * len(acc_set)}) if acc_set else None
        d2 = df.join(keys, on=["session", "id"], how="left").with_columns(pl.col("acc").fill_null(False)) if keys is not None else df.with_columns(pl.lit(False).alias("acc"))
        st_ids = sc.ai_stats(df)
        st_acc = sc.ai_stats(d2.with_columns(pl.col("acc").alias("ai")))
        ai_rows = d2.filter(pl.col("ai") & ~pl.col("test"))
        out.update({"scorecard_ai_rows": ai_rows.height, "scorecard_ai_rows_not_accepted": ai_rows.filter(~pl.col("acc")).height,
                    "ai_rows_detail": ai_rows.select("session", "id", "symbol", "sleeve", "acc", "blocked", "status", "R").to_dicts(),
                    "ai_stats_ids": st_ids, "ai_stats_accepted": st_acc})
    return out


# ------------------------------------------------------------------------------------------------------------ D-EXE-3
def d_exe_3() -> dict:
    """Watchdog exits after time stops (logs), due ids, trades held past time stops; review of the 6be2cca fix."""
    import re

    cites = [C.cited("crates/atx/src/exec.rs", 149, 164, ['"position_update"', '"manual_action"']),
             C.cited("crates/atx/src/live.rs", 2096, 2102, ['let ev = json!({"kind": "time_stop"', 'self.jw("position_update", ev']),
             C.cited("crates/atx/src/live.rs", 2096, 2096, ['self.jw("time_stop"'], ref="0aa2a91")]
    ev = C.origin_text("crates/atx/src/exec.rs")
    has_time_stop_type = '"time_stop"' in ev.split("pub const EVENT_TYPES")[1].split("];")[0]
    logs = sorted((C.ROOT / "logs").glob("watchdog_*.log"))
    starts = exits_journal = firings = 0
    by_id: dict[str, Counter] = defaultdict(Counter)
    first_seen: dict[str, str] = {}
    by_day = {}
    pat = re.compile(r"^(\S+Z) time stop (\S+): (.*)$")
    for p in logs:
        s = e = f = 0
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("### start"):
                s += 1
            elif 'unknown journal event type "time_stop"' in line:
                e += 1
            else:
                m = pat.match(line)
                if m:
                    f += 1
                    by_id[m.group(2)][m.group(3)[:40]] += 1
                    first_seen.setdefault(m.group(2), m.group(1))
        starts += s
        exits_journal += e
        firings += f
        by_day[p.stem.split("_")[1]] = {"starts": s, "time_stop_lines": f, "journal_error_exits": e}
    st = C.read_json(C.ROOT / "data" / "live" / "state.json", {}) or {}
    trades = []
    for t in st.get("trades", []):
        ts = t.get("time_stop_ms")
        if ts is None:
            continue
        cm = t.get("closed_ms")
        trades.append({"id": t["id"], "symbol": t["symbol"], "status": t["status"], "time_stop": C.iso_ms(ts), "closed": C.iso_ms(cm),
                       "exit_kind": t.get("exit_kind"), "closed_after_time_stop_h": round((cm - ts) / 3.6e6, 2) if cm and cm > ts else None,
                       "closed_before_time_stop": bool(cm and cm <= ts), "watchdog_lines": dict(by_id.get(t["id"], {})),
                       "first_watchdog_line": first_seen.get(t["id"])})
    # ids that were due at the same time as a failing id but never reached (later in state order)
    due_blocked = []
    failing = {i for i, c in by_id.items() if any("no active bot trade" in k for k in c)}
    for t in trades:
        if t["id"] not in by_id and t["time_stop"] and t["status"] != "open":
            if t["closed_before_time_stop"]:
                continue
            due_blocked.append(t["id"])
    held_past = [t for t in trades if t["closed_after_time_stop_h"]]
    fix_ok = (not has_time_stop_type) and cites[1]["premise"] == "confirmed"
    return {"result": "mismatch", "bug": True, "premise": cites[2]["premise"], "cites": cites,
            "time_stop_in_EVENT_TYPES": has_time_stop_type, "watchdog_logs": len(logs), "watchdog_starts": starts,
            "time_stop_firings_logged": firings, "exits_on_journal_error": exits_journal,
            "rate_exits_per_firing": exits_journal / firings if firings else None, "by_day": by_day,
            "ids_fired": {k: dict(v) for k, v in by_id.items()}, "ids_failing_no_active_bot_trade": sorted(failing),
            "trades_with_time_stop": trades, "held_past_time_stop": held_past, "due_never_reached": due_blocked,
            "open_trades_pending_time_stop": [t for t in trades if t["status"] == "open"],
            "fix_6be2cca_review": {"journals_as": "position_update (listed in EVENT_TYPES)", "loop_survives_journal_error": True,
                                   "position_update_readers": "agent/live_scorecard.py:104 keys on action == 'closed'; the new row has kind 'time_stop' and no action, so it is ignored",
                                   "residual": "a close that keeps failing ('no active bot trade' while state says active) is retried and journaled every interval (60 s): one row per minute until state is reconciled; no crash",
                                   "correct": fix_ok, "deployed": False}}


# ------------------------------------------------------------------------------------------------------------ D-EXE-4
def d_exe_4() -> dict:
    """Exit attribution of closed live trades."""
    cites = [C.cited("crates/atx/src/live.rs", 877, 896, ['let close_tag = format!("{tag}x-");', 'or_else(|| e["createType"]'])]
    st = C.read_json(C.ROOT / "data" / "live" / "state.json", {}) or {}
    orders = [(d, r) for d, r in C.live_rows("order")]
    manual = [(d, r) for d, r in C.live_rows("manual_action")]
    out = []
    for t in st.get("trades", []):
        if t.get("status") != "closed":
            continue
        cm = t.get("closed_ms") or 0
        tid = t["id"]
        bot = [r for _, r in orders if r.get("trade_id") == tid and ("close" in str(r.get("action", "")) or "reduce" in str(r.get("action", "")))]
        man = [r for _, r in manual if r.get("trade_id") == tid or r.get("proposal_id") == tid]
        man_close = [r for r in man if "close" in str(r.get("action", ""))]
        sym_man = [r for _, r in manual if r.get("symbol") == t["symbol"] and "close" in str(r.get("action", ""))
                   and abs(C.parse_ts(r["ts"]).timestamp() * 1000 - cm) < 6 * 3.6e6]
        kind = t.get("exit_kind")
        venue = kind in ("StopLoss", "TakeProfit", "take_profit_limit", "time_exit_limit", "bot_close", "PartialStopLoss", "TrailingStop")
        attributed = venue or bool(bot) or bool(man_close) or bool(sym_man)
        out.append({"id": tid, "symbol": t["symbol"], "exit_kind": kind, "closed": C.iso_ms(cm), "bot_close_orders": len(bot),
                    "manual_close_rows": len(man_close), "manual_close_same_symbol_6h": len(sym_man),
                    "manual_rows_any": [r.get("action") for r in man], "attributed": attributed, "notes": t.get("notes")})
    un = [r for r in out if not r["attributed"]]
    kinds = Counter(r["exit_kind"] for r in out)
    order_actions = Counter(str(r.get("action")) for _, r in orders)
    return {"result": "gap" if un else "match", "bug": False, "premise": C.premise(*cites), "cites": cites,
            "closed_trades": len(out), "by_exit_kind": dict(kinds), "unattributed": len(un), "rate_unattributed": len(un) / len(out) if out else None,
            "order_actions": dict(order_actions), "manual_actions": dict(Counter(str(r.get("action")) for _, r in manual)), "trades": out}


# ------------------------------------------------------------------------------------------------------------ D-EXE-5
def d_exe_5() -> dict:
    """'closed' lines and exit fills per trade in the live journal; live_scorecard with and without exec_id dedupe."""
    cites = [C.cited("crates/atx/src/live.rs", 860, 923, ['"position_update"', '"action": "closed"', '"fill"']),
             C.cited("crates/atx/src/live.rs", 1175, 1182, ["if lock.is_some()", "st.save(&self.paths.state())?;"])]
    closed = Counter()
    closed_day = Counter()
    pu_lines = 0
    for d, r in C.live_rows("position_update"):
        pu_lines += 1
        if r.get("action") == "closed":
            closed[r.get("trade_id")] += 1
            closed_day[d] += 1
    fills = 0
    exec_ids = Counter()
    for d, r in C.live_rows("fill"):
        fills += 1
        exec_ids[(r.get("trade_id"), r.get("leg"), r.get("exec_id"))] += 1
    dup_closed = sum(v - 1 for v in closed.values())
    dup_fills = sum(v - 1 for v in exec_ids.values())
    # live_scorecard (read-only) on raw vs exec-id-deduped fills
    lsc = {}
    try:
        from ai_trader.agent import live_scorecard as L

        from dataclasses import asdict

        orig = L.read
        root = L.journal_root("mainnet")
        raw_t, raw_c = L.trades(root), [asdict(c) for c in L.scorecard(root)]

        def dedup_read(r, kind):
            rows = orig(r, kind)
            if kind != "fill":
                return rows
            seen, keep = set(), []
            for x in rows:
                k = (x.get("trade_id"), x.get("leg"), x.get("exec_id"))
                if x.get("exec_id") is not None and k in seen:
                    continue
                seen.add(k)
                keep.append(x)
            return keep

        L.read = dedup_read
        try:
            dd_t, dd_c = L.trades(root), [asdict(c) for c in L.scorecard(root)]
        finally:
            L.read = orig
        diffs = {}
        for a1, b1 in zip(raw_t, dd_t):
            for k in ("entry_slip_bps", "stop_slip_bps", "r_net", "realised_usd", "exit_kind"):
                if getattr(a1, k) != getattr(b1, k):
                    diffs.setdefault(a1.trade_id, {})[k] = [getattr(a1, k), getattr(b1, k)]
        lsc = {"root": str(root), "trades_raw": len(raw_t), "trades_dedup": len(dd_t), "cards_identical": raw_c == dd_c,
               "trade_field_differences": diffs, "cards_raw": raw_c, "cards_dedup": dd_c if raw_c != dd_c else "same"}
    except Exception as e:  # noqa: BLE001
        lsc = {"error": f"{type(e).__name__}: {e}"}
    return {"result": "mismatch" if dup_closed else "match", "bug": bool(dup_closed), "premise": C.premise(*cites), "cites": cites,
            "position_update_lines": pu_lines, "closed_lines": sum(closed.values()), "closed_unique_trades": len(closed),
            "closed_lines_per_trade": dict(closed.most_common()), "duplicate_closed_lines": dup_closed,
            "rate_duplicate_closed": dup_closed / sum(closed.values()) if closed else None, "closed_lines_by_day": dict(sorted(closed_day.items())),
            "fill_lines": fills, "unique_exec_fills": len(exec_ids), "duplicate_fill_lines": dup_fills, "live_scorecard": lsc}


# ------------------------------------------------------------------------------------------------------------ D-EXE-6 / 7 / 13 / 8
def d_exe_6(df, lake=None) -> dict:
    """Scorecard stops that opened through the stop (gap) on lake 1h bars; R difference vs the paper gap rule."""
    import polars as pl

    from ai_trader.agent import scorecard as sc
    from ai_trader.storage.lake import Lake

    lake = lake or Lake()
    cites = [C.cited("src/ai_trader/agent/scorecard.py", 92, 112, ['return {"R": -1 - cost_r, "status": "stop"']),
             C.cited("crates/at-exec/src/paper.rs", 577, 580, ["let px = if !intrabar && (open - p.stop) * s < 0.0 { open } else { p.stop };"])]
    stops = df.filter((pl.col("status") == "stop") & ~pl.col("test"))
    cand = {}
    for s in session_docs():
        for c in s["candidates"]:
            cand[(s["name"], c["id"])] = c
    gaps, diffs, n = 0, [], 0
    rule_diff = []
    bars_cache: dict = {}
    for r in stops.iter_rows(named=True):
        c = cand.get((r["session"], r["id"]))
        if not c or not r.get("closed"):
            continue
        t = C.parse_ts(r["closed"])
        if r["symbol"] not in bars_cache:
            bars_cache[r["symbol"]] = _bars_1h(lake, r["symbol"], datetime(2026, 11, 1, tzinfo=UTC), datetime.now(UTC))
        b = bars_cache[r["symbol"]]
        if b is None:
            continue
        row = b.filter(pl.col("event_ts") == t)
        if row.height == 0:
            continue
        n += 1
        o = float(row["open"][0])
        e, st = float(c["entry"]), float(c["stop"])
        d = 1 if c["side"] == "long" else -1
        if (o - st) * d < 0:
            gaps += 1
            risk = abs(e - st)
            cost_r = e * sc.cost_bps(c.get("entry_type")) / 1e4 / risk
            r_gap = d * (o - e) / risk - cost_r
            diffs.append(r_gap - r["R"])
            if not r["blocked"]:
                rule_diff.append(r_gap - r["R"])
    rule = sc.dedupe(df.filter(~pl.col("test") & ~pl.col("blocked")))
    dm = float(np.sum(rule_diff)) / rule.height if rule.height else None
    return {"result": "mismatch" if gaps else "match", "bug": bool(gaps), "premise": C.premise(*cites), "cites": cites,
            "scorecard_stops_checked": n, "gap_throughs": gaps, "rate_gap": gaps / n if n else None,
            "R_diff_per_gap_median": float(np.median(diffs)) if diffs else None, "R_diff_per_gap_min": float(np.min(diffs)) if diffs else None,
            "rule_rows": rule.height, "rule_mean_R": float(rule["R"].mean()) if rule.height else None,
            "rule_mean_change_upper_bound": dm, "note": "rule_mean_change sums gap R differences over non-blocked stop rows (before dedupe) / RULE rows"}


def d_exe_7(df) -> dict:
    """Accepted AI trades: scorecard entry / exit vs the paper book's fill and exit; R difference."""
    import polars as pl

    cites = [C.cited("src/ai_trader/agent/scorecard.py", 82, 98, ['b = bars.filter(pl.col("close_ts") > t0)']),
             C.cited("crates/atx/src/exec_intents.rs", 105, 108, ["pub fn effective_ts(ts: Ms, bar_ms: Ms) -> Ms"])]
    dec = {d["intent_id"]: d for d in paper_decisions()}
    fills = defaultdict(dict)
    for f in paper_fills():
        fills[f["id"]][f["kind"]] = f
    trades = {t["id"]: t for t in paper_trades()}
    # map candidate (session, id) -> intent id via data/exec/paper_book/ids.jsonl
    ids = list(C.jsonl(C.PAPER / "ids.jsonl"))
    rows = []
    for m in ids:
        iid = m.get("intent_id") or m.get("id")
        sess, cid = m.get("session_id") or m.get("session"), m.get("candidate_id")
        if not iid or iid not in dec or dec[iid].get("decision") != "accept":
            continue
        sc_row = df.filter((pl.col("session") == sess) & (pl.col("id") == cid))
        sr = sc_row.to_dicts()[0] if sc_row.height else {}
        d = dec[iid]
        f = fills.get(iid, {})
        t = trades.get(iid)
        sess_t = C.read_json(C.SESS / str(sess) / "session.json", {}) or {}
        rows.append({"session": sess, "candidate": cid, "symbol": d["symbol"], "scorecard_entry_time": sess_t.get("as_of"),
                     "paper_fill_time": C.iso_ms(f["entry"]["ts"]) if "entry" in f else None,
                     "entry_delay_min": ((f["entry"]["ts"] / 1000) - C.parse_ts(sess_t["as_of"]).timestamp()) / 60 if "entry" in f and sess_t.get("as_of") else None,
                     "scorecard_status": sr.get("status"), "scorecard_closed": sr.get("closed"), "scorecard_R": sr.get("R"),
                     "paper_exit_time": C.iso_ms(t["closed_ts"]) if t else None, "paper_exit_reason": t.get("exit_reason") if t else None,
                     "paper_R": t.get("r_multiple") if t else None,
                     "R_diff": (sr.get("R") - t["r_multiple"]) if (t and sr.get("R") is not None and sr.get("status") != "open") else None})
    differ = [r for r in rows if r["entry_delay_min"] is not None and abs(r["entry_delay_min"]) > 1]
    rd = [r["R_diff"] for r in rows if r["R_diff"] is not None]
    return {"result": "mismatch" if differ else "match", "bug": bool(differ), "premise": C.premise(*cites), "cites": cites,
            "accepted_ai_trades_matched": len(rows), "entry_time_differs": len(differ),
            "entry_delay_min": [round(r["entry_delay_min"], 1) for r in rows if r["entry_delay_min"] is not None],
            "closed_pairs": len(rd), "R_diff_median": float(np.median(rd)) if rd else None, "R_diff_max_abs": float(np.max(np.abs(rd))) if rd else None,
            "rows": rows}


def d_exe_13() -> dict:
    """cost_r = entry x round trip / |entry - stop| per candidate by sleeve (the term the scorecard leaves out of R's unit)."""
    from ai_trader.agent import scorecard as sc

    cites = [C.cited("src/ai_trader/agent/scorecard.py", 87, 98, ["risk = abs(entry - stop)"]),
             C.cited("src/ai_trader/agent/trend_sleeves.py", 296, 314, ["def net_r"])]
    by = defaultdict(list)
    for s in session_docs():
        for c in s["candidates"]:
            if not c.get("entry") or not c.get("stop") or c["entry"] == c["stop"]:
                continue
            e, st = float(c["entry"]), float(c["stop"])
            by[c.get("sleeve")].append(e * sc.cost_bps(c.get("entry_type")) / 1e4 / abs(e - st))
    out = {k: {"n": len(v), "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))} for k, v in by.items()}
    allv = [x for v in by.values() for x in v]
    return {"result": "mismatch", "bug": True, "premise": C.premise(*cites), "cites": cites, "candidates": len(allv),
            "cost_r_by_sleeve": out, "cost_r_median_all": float(np.median(allv)) if allv else None,
            "impact": "scorecard R = pnl / |entry - stop|; engine / paper / live R = pnl / (|entry - stop| + cost); scorecard |R| is larger by about cost_r (median above)"}


def d_exe_8() -> dict:
    cites = [C.cited("src/ai_trader/agent/decision.py", 557, 561, ["at the engine cap", "symbol already in the paper book"]),
             C.cited("src/ai_trader/agent/scorecard.py", 205, 205, ['rule = dd(d.filter(~pl.col("blocked")))'])]
    n = cap = held = either = only_book = 0
    sess_aff = set()
    for s in session_docs():
        for c in s["candidates"]:
            n += 1
            b = c.get("blocked") or ""
            a1, a2 = "at the engine cap" in b, "already in the paper book" in b
            cap += a1
            held += a2
            if a1 or a2:
                either += 1
                sess_aff.add(s["name"])
                rest = [x for x in b.split(";") if x.strip() and "engine cap" not in x and "already in the paper book" not in x and "rule exit is sent" not in x]
                only_book += int(not rest)
    return {"result": "mismatch" if either else "match", "bug": False, "label": True, "premise": C.premise(*cites), "cites": cites,
            "candidates": n, "blocked_engine_cap": cap, "blocked_symbol_in_book": held, "either": either, "only_ai_book_blocks": only_book,
            "rate_either": either / n if n else None, "sessions_affected": len(sess_aff)}


# ------------------------------------------------------------------------------------------------------------ D-EXE-9 / 10 / 14 / 15
def d_exe_9() -> dict:
    cites = [C.cited("src/ai_trader/agent/trend_sleeves.py", 245, 256, ["strategy"]),
             C.cited("src/ai_trader/agent/bookv1_sleeve.py", 80, 92, ["strategy"])]
    ts_src = C.origin_text("src/ai_trader/agent/trend_sleeves.py")
    bv_src = C.origin_text("src/ai_trader/agent/bookv1_sleeve.py")
    # evidence lines for the re-entry block (printed verbatim in the report)
    ev = {"trend_sleeves": [f"{i + 1}: {l.strip()}" for i, l in enumerate(ts_src.split("\n")) if "reentry" in l.lower() or "re-entry" in l.lower()][:8],
          "bookv1_sleeve": [f"{i + 1}: {l.strip()}" for i, l in enumerate(bv_src.split("\n")) if "reentry" in l.lower() or "re-entry" in l.lower()][:8]}
    trades = paper_trades()
    stops = [t for t in trades if t.get("exit_reason") == "stop"]
    cross = []
    fam_a = {"trend_zoo_ew", "bookv1_specA"}
    for t in stops:
        if t["strategy"] not in fam_a:
            continue
        other = fam_a - {t["strategy"]}
        for s in session_docs():
            a = s["session"].get("as_of")
            if not a or C.parse_ts(a).timestamp() * 1000 <= t["closed_ts"] or C.parse_ts(a).timestamp() * 1000 > t["closed_ts"] + 3 * 86400e3:
                continue
            for c in s["candidates"]:
                if c["symbol"] == t["symbol"] and c.get("sleeve") in other and not c.get("blocked"):
                    cross.append({"stop": t["id"], "session": s["name"], "candidate": c["id"]})
    return {"result": "mismatch", "bug": True, "latent": True, "premise": C.premise(*cites), "cites": cites, "evidence_lines": ev,
            "paper_stops": len(stops), "spec_a_paper_stops": len([t for t in stops if t["strategy"] in fam_a]),
            "cross_sleeve_reentries_observed": len(cross), "cases": cross}


def d_exe_10() -> dict:
    cites = [C.cited("src/ai_trader/agent/trend_sleeves.py", 314, 314, ["STOP_K"]),
             C.cited("src/ai_trader/agent/trend_sleeves.py", 237, 239, ["def stop_k"])]
    src = C.origin_text("src/ai_trader/agent/trend_sleeves.py").split("\n")
    stopk_lines = [f"{i + 1}: {l.strip()}" for i, l in enumerate(src) if "STOP_K" in l or "def stop_k" in l][:12]
    caps = []
    for s in session_docs():
        cs = s["session"].get("stop_cap_sigma")
        if cs is not None:
            caps.append((s["name"], float(cs)))
    ks = [(n, min(4.0, 0.99 * c)) for n, c in caps]
    differ = [x for x in ks if abs(x[1] - 4.0) > 1e-9]
    widths = [100 * (4.0 / k - 1) for _, k in ks]
    mon = C.read_json(C.ROOT / "data" / "models" / "risk" / "trend_sleeves" / "monitor.json", {}) or {}
    return {"result": "mismatch" if differ else "match", "bug": bool(differ), "premise": C.premise(*cites), "cites": cites, "stop_k_lines": stopk_lines,
            "sessions_with_cap": len(caps), "sessions_book_k_ne_4": len(differ), "rate": len(differ) / len(caps) if caps else None,
            "book_k_min_max": [min(k for _, k in ks), max(k for _, k in ks)] if ks else None,
            "stream_width_excess_pct_median": float(np.median(widths)) if widths else None, "latest_cap": caps[-1] if caps else None,
            "monitor_keys": sorted(mon.keys())[:20]}


def d_exe_14() -> dict:
    cites = [C.cited("src/ai_trader/agent/trend_sleeves.py", 390, 398, ["15"])]
    mins = []
    for s in session_docs():
        a, slot = s["session"].get("as_of"), s["session"].get("slot")
        if a and slot and s["session"].get("harness"):
            mins.append((C.parse_ts(a) - C.parse_ts(slot)).total_seconds() / 60)
    mins = np.array(mins)
    fills = [f for f in paper_fills() if f.get("kind") == "entry"]
    out = sum(1 for m in mins if not (0 <= m < 15))
    return {"result": "mismatch" if len(mins) and out / len(mins) > 0.5 else "match", "bug": bool(len(mins) and out / len(mins) > 0.5),
            "premise": C.premise(*cites), "cites": cites, "harness_sessions": len(mins), "outside_0_15_min": int(out),
            "share_outside": out / len(mins) if len(mins) else None,
            "minutes_after_slot_quantiles": {q: float(np.quantile(mins, q)) for q in (0.0, 0.1, 0.5, 0.9, 1.0)} if len(mins) else None,
            "paper_fill_minutes_after_hour": sorted({int((f["ts"] / 60000) % 60) for f in fills})}


def d_exe_15() -> dict:
    cites = [C.cited("src/ai_trader/agent/scorecard.py", 172, 181, ["resolve_signal_exit"]),
             C.cited("src/ai_trader/agent/decision.py", 941, 950, ['"decision": "close"'])]
    closes = []
    for s in session_docs():
        sb = s["submitted"] or {}
        for c in sb.get("closes") or []:
            closes.append({"session": s["name"], "position": c})
    return {"result": "mismatch", "bug": True, "latent": True, "premise": C.premise(*cites), "cites": cites,
            "close_decisions": len(closes), "cases": closes}


# ------------------------------------------------------------------------------------------------------------ D-EXE-11 / 12 / 18 / 23 (live)
def _live_trades() -> list[dict]:
    return (C.read_json(C.ROOT / "data" / "live" / "state.json", {}) or {}).get("trades", [])


def d_exe_11() -> dict:
    cites = [C.cited("crates/atx/src/live.rs", 915, 915, ["let r_net = if x.risk_to_stop_usd > 0.0 { pnl / x.risk_to_stop_usd }"])]
    rows = []
    for t in _live_trades():
        if t.get("status") != "closed" or not t.get("filled_qty"):
            continue
        q, fq, r = float(t["qty"]), float(t["filled_qty"]), float(t.get("risk_to_stop_usd") or 0)
        pnl = float(t.get("realised_usd") or 0)
        if r <= 0:
            continue
        rows.append({"id": t["id"], "symbol": t["symbol"], "qty": q, "filled_qty": fq, "r_net_planned": pnl / r,
                     "r_net_filled": pnl / (r * fq / q) if fq < q else pnl / r, "partial": fq < q - 1e-12})
    part = [x for x in rows if x["partial"]]
    return {"result": "mismatch" if part else "match", "bug": bool(part), "premise": C.premise(*cites), "cites": cites,
            "closed_filled": len(rows), "partial": len(part), "rate": len(part) / len(rows) if rows else None,
            "cases": part, "mean_abs_r_diff_all": float(np.mean([abs(x["r_net_filled"] - x["r_net_planned"]) for x in rows])) if rows else None}


def d_exe_12() -> dict:
    cites = [C.cited("crates/at-risk/src/live.rs", 606, 612, ["max_loss"])]
    rows = []
    for t in _live_trades():
        if t.get("status") != "closed":
            continue
        k = t.get("exit_kind") or ""
        if "Stop" not in k:
            continue
        loss = -float(t.get("realised_usd") or 0)
        ml = float(t.get("max_loss_usd") or 0)
        rows.append({"id": t["id"], "symbol": t["symbol"], "exit_kind": k, "loss_usd": loss, "max_loss_usd": ml, "excess_usd": loss - ml,
                     "loss_R": loss / float(t["risk_to_stop_usd"]) if t.get("risk_to_stop_usd") else None, "stop": t.get("stop"), "exit_avg": t.get("exit_avg")})
    exc = [r for r in rows if r["excess_usd"] > 1e-9]
    return {"result": "mismatch" if exc else "match", "bug": False, "label": True, "premise": C.premise(*cites), "cites": cites,
            "stop_exits": len(rows), "loss_above_max_loss": len(exc), "rate": len(exc) / len(rows) if rows else None,
            "cases": rows, "two_usd_cap_breached": any(r["loss_usd"] > 2.0 for r in rows)}


def d_exe_18() -> dict:
    cites = [C.cited("src/ai_trader/agent/live_scorecard.py", 184, 188, ["c.fill_rate = len(filled) / len(ts) if ts else None"])]
    reasons = Counter()
    for t in _live_trades():
        reasons[t.get("entry_end_reason")] += 1
    orders = Counter()
    for _, r in C.live_rows("order"):
        if r.get("action") == "entry_done" and not r.get("test_hooks"):
            orders[r.get("reason") or r.get("entry_end_reason") or r.get("end_reason")] += 1
    venue = {"filled", "window_expired", "expired", "timeout", None}
    nonvenue = sum(v for k, v in orders.items() if k not in venue)
    tot = sum(orders.values())
    return {"result": "mismatch" if nonvenue else "match", "bug": bool(nonvenue), "premise": C.premise(*cites), "cites": cites,
            "state_entry_end_reason": dict(reasons), "entry_done_reasons": dict(orders), "entries": tot, "non_venue_in_denominator": nonvenue,
            "rate": nonvenue / tot if tot else None}


def d_exe_23() -> dict:
    cites = [C.cited("crates/at-risk/src/live.rs", 905, 930, ["min"])]
    rs = [float(t["risk_to_stop_usd"]) for t in _live_trades() if t.get("risk_to_stop_usd")]
    n = acc = mins = 0
    rts = []
    for _, r in C.live_rows("risk_decision"):
        d = r.get("decision") if isinstance(r.get("decision"), dict) else {}
        if not d:
            continue
        n += 1
        if d.get("decision") == "accept":
            acc += 1
            mins += int(bool(d.get("min_lot_used")))
            if d.get("risk_to_stop_usd"):
                rts.append(float(d["risk_to_stop_usd"]))
    return {"result": "descriptive", "bug": False, "premise": C.premise(*cites), "cites": cites, "live_trades": len(rs),
            "risk_to_stop_usd_min_med_max": [min(rs), float(np.median(rs)), max(rs)] if rs else None,
            "risk_decisions": n, "accepted": acc, "accepted_min_lot_used": mins, "share_min_lot": mins / acc if acc else None,
            "accepted_risk_to_stop_usd_min_med_max": [min(rts), float(np.median(rts)), max(rts)] if rts else None}


# ------------------------------------------------------------------------------------------------------------ D-EXE-16 / 17 / 19 / 20 / 21 / 22 (code + counts)
def d_exe_16() -> dict:
    cites = [C.cited("crates/atx/src/exec_intents.rs", 488, 490, ['j.write("fill", json!({"status": "paper"']),
             C.cited("src/ai_trader/agent/decision.py", 601, 602, ['j.write("fill", {"status": "paper"'])]
    rows = Counter()
    writers = Counter()
    n = 0
    for d in sorted((C.ROOT / "data" / "journal").glob("2026-*/")):
        for r in C.jsonl(d / "fill.jsonl"):
            f = r.get("fill") if isinstance(r.get("fill"), dict) else None
            if r.get("status") != "paper" or f is None:
                continue
            n += 1
            key = (f.get("id"), f.get("kind"), f.get("ts"), f.get("qty"))
            rows[key] += 1
            writers[("rust" if str(r.get("session_id", "")).startswith("exec-") else "python")] += 1
    dup = sum(v - 1 for v in rows.values())
    return {"result": "mismatch" if dup else "match", "bug": bool(dup), "premise": C.premise(*cites), "cites": cites,
            "paper_fill_rows": n, "unique_fills": len(rows), "duplicate_rows": dup, "rate": dup / len(rows) if rows else None, "rows_by_writer": dict(writers)}


def d_exe_17() -> dict:
    cites = [C.cited("crates/atx/src/exec_intents.rs", 278, 282, ["day.trades_opened += 1;"]),
             C.cited("crates/atx/src/exec.rs", 500, 512, ["trades"])]
    live_src = C.origin_lines("crates/atx/src/live.rs")
    ev = [f"live.rs:{i + 1}: {l.strip()}" for i, l in enumerate(live_src) if "entries_today" in l][:10]
    return {"result": "mismatch", "bug": False, "label": True, "premise": C.premise(*cites), "cites": cites, "live_entries_today_lines": ev,
            "note": "paper counts accepted orders at submit (exec_intents.rs:278-282, later cancels included, dated by effective_ts); live counts entries_today (lines listed); definitions differ in code"}


def d_exe_19() -> dict:
    import yaml

    cites = [C.cited("crates/at-risk/src/lib.rs", 85, 96, ["bps"])]
    risk = yaml.safe_load(C.origin_text("config/risk.yaml"))
    fees = yaml.safe_load(C.origin_text("config/fees.yaml"))
    rk = risk.get("costs", {})
    cls = fees.get("classes") or fees
    crypto = cls.get("crypto", {}) if isinstance(cls, dict) else {}
    comp = {}
    for k_r, k_f in (("taker_bps", "taker_bps"), ("maker_bps", "maker_bps"), ("slippage_bps", "slippage_bps")):
        comp[k_r] = {"risk.yaml": rk.get(k_r), "fees.yaml crypto": crypto.get(k_f)}
    differ = [k for k, v in comp.items() if v["risk.yaml"] is not None and v["fees.yaml crypto"] is not None and float(v["risk.yaml"]) != float(v["fees.yaml crypto"])]
    return {"result": "mismatch" if differ else "match", "bug": bool(differ), "premise": C.premise(*cites), "cites": cites,
            "compare": comp, "differ": differ, "fees_classes": sorted(cls.keys()) if isinstance(cls, dict) else None,
            "python_has_tradfi_class": "tradfi" in str(rk).lower()}


def d_exe_20() -> dict:
    cites = [C.cited("crates/at-exec/src/lib.rs", 4, 5, ["PaperBroker", "used for the paired baselines"])]
    import subprocess

    r = subprocess.run(["git", "-C", str(C.ROOT), "grep", "-n", "PaperBroker", "origin/main", "--", "crates", "src", "scripts"], capture_output=True, text=True)
    hits = [h for h in r.stdout.splitlines() if h]
    paper_src = C.origin_lines("crates/at-exec/src/paper.rs")
    test_start = min((i + 1 for i, l in enumerate(paper_src) if l.strip() == "#[cfg(test)]"), default=10**9)
    def code_line(h: str) -> bool:
        txt = h.split(":", 3)[3].strip() if h.count(":") >= 3 else h
        return not txt.startswith(("//", "#", "-", "*")) and "->" not in txt
    in_paper_impl = [h for h in hits if "paper.rs" in h and int(h.split(":")[2]) < test_start]
    test_uses = [h for h in hits if "paper.rs" in h and int(h.split(":")[2]) >= test_start]
    other = [h for h in hits if "paper.rs" not in h]
    callers = [h for h in other if code_line(h) and h.endswith(".rs") is False and ".rs:" in h]
    doc_mentions = [h for h in other if h not in callers]
    return {"result": "mismatch" if not callers else "match", "bug": False, "doc": True, "premise": C.premise(*cites), "cites": cites,
            "definition_lines_in_paper_rs": in_paper_impl, "test_uses": len(test_uses), "first_cfg_test_line": test_start,
            "non_test_code_callers": callers, "doc_mentions": doc_mentions}


def d_exe_21() -> dict:
    cites = [C.cited("crates/atx/src/exec_intents.rs", 438, 439, ['v["unrealised_r"]']),
             C.cited("crates/at-exec/src/paper.rs", 591, 594, ["p.qty * (px - p.entry_price) * p.side.sign()"])]
    pos = (C.read_json(C.PAPER / "paper" / "ai" / "positions.json", {}) or {}).get("positions", [])
    rows = []
    for p in pos:
        fees = p.get("fees", {})
        mark = float(p["mark"])
        exit_cost = p["qty"] * mark * (fees.get("taker_bps", 5.5) + fees.get("slippage_bps", 2.0)) / 1e4
        net = (float(p["unrealised"]) - float(p["entry_fee"]) - exit_cost) / float(p["risk_usd"])
        rows.append({"id": p["id"], "symbol": p["symbol"], "unrealised_r": p["unrealised_r"], "net_r": net, "diff_r": p["unrealised_r"] - net})
    return {"result": "mismatch", "bug": True, "premise": C.premise(*cites), "cites": cites, "open_positions": len(rows), "rows": rows,
            "diff_r_mean": float(np.mean([r["diff_r"] for r in rows])) if rows else None}


def d_exe_22() -> dict:
    cites = [C.cited("crates/atx/src/exec_intents.rs", 426, 444, ['write_jsonl(&paper_dir.join("fills.jsonl")', "write_json(&state_path, &state)?;"])]
    ids = Counter((f["id"], f["kind"]) for f in paper_fills())
    tids = Counter(t["id"] for t in paper_trades())
    dup = sum(v - 1 for v in ids.values()) + sum(v - 1 for v in tids.values())
    return {"result": "mismatch", "bug": True, "latent": True, "premise": C.premise(*cites), "cites": cites,
            "paper_fills": sum(ids.values()), "paper_trades": sum(tids.values()), "observed_duplicates": dup}


def scorecard_frame(path: Path | None = None):
    """scorecard.run() once (read-only), cached to data/research/dchk6/scorecard.parquet."""
    import polars as pl

    from ai_trader.agent import scorecard as sc

    p = path or (C.OUT / "scorecard.parquet")
    if p.is_file():
        return pl.read_parquet(p)
    df = sc.run()
    C.OUT.mkdir(parents=True, exist_ok=True)
    df.write_parquet(p)
    return df
