"""D-LIVE-1, D-LIVE-2, D-UNI-1, D-SIG-2, D-FLD-1, D-D3-1: ops coverage, universe copies, sigma inputs, field anchor, D3."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import UTC, datetime

import numpy as np
import polars as pl
import yaml

from ai_trader.research.dchk5 import common as C

ROOT = C.ROOT


def _dt(s) -> datetime | None:
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return datetime.fromtimestamp(s / 1000 if s > 1e11 else s, UTC)
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------ D-LIVE-1
def d_live_1() -> dict:
    fr = yaml.safe_load((ROOT / "research" / "ledger" / "forward_reads.yaml").read_text(encoding="utf-8"))["reads"]
    loops = set((yaml.safe_load((ROOT / "research" / "ledger" / "loops.yaml").read_text(encoding="utf-8")) or {}).get("loops", {}))
    ok_feeds = {"desk_sessions", "passive", "count"}
    gaps, other = [], []
    for r in fr:
        st, feed, loop = str(r.get("status")), r.get("feed"), r.get("loop")
        covered = feed in ok_feeds or (feed == "loop" and loop in loops)
        if covered:
            continue
        row = {"id": r["id"], "status": st, "feed": feed, "loop": loop, "program": r.get("program"), "start": r.get("start")}
        (gaps if st.startswith("running") else other).append(row)
    return {"result": "gap" if gaps else "match", "bug": False, "reads": len(fr), "running_uncovered": len(gaps), "running_uncovered_rows": gaps,
            "running_uncovered_by_feed": dict(Counter(str(g["feed"]) for g in gaps)),
            "other_status_uncovered": len(other), "other_status_uncovered_by_status": dict(Counter(o["status"] for o in other)),
            "other_status_uncovered_rows": other, "loops_yaml_keys": len(loops)}


# ------------------------------------------------------------------------------------------------ D-LIVE-2
def _ts_of(x: dict) -> datetime | None:
    for k in ("ts", "origin", "as_of", "written", "end", "started", "t", "now", "bar_close"):
        if k in x:
            d = _dt(x[k])
            if d is not None:
                return d
    return None


def d_live_2() -> dict:
    from ai_trader.ops import liveness as LV

    loops = LV.parse_desk_start((ROOT / LV.DESK_START).read_text(encoding="utf-8"))
    ov_all = (yaml.safe_load((ROOT / "research" / "ledger" / "loops.yaml").read_text(encoding="utf-8")) or {}).get("loops", {})
    since = C.utc(2026, 12, 4)
    episodes, covered = [], []
    for name, ov in ov_all.items():
        lp = loops.get(name)
        cad = (ov or {}).get("cadence_s") or (lp.period_s if lp else None)
        for o in (ov or {}).get("outputs") or []:
            o = {"path": o} if isinstance(o, str) else dict(o)
            p = o["path"]
            if "*" in p or not p.endswith(".jsonl"):
                continue
            ocad = int(o.get("cadence_s") or cad or 0)
            if not ocad:
                continue
            lag = int(o.get("lag_s") if o.get("lag_s") is not None else (min(lp.timeout_s, ocad) if (lp and lp.timeout_s) else min(ocad // 2, 1800)))
            f = ROOT / p
            if not f.is_file():
                continue
            ts = sorted({t for t in (_ts_of(x) for x in C.jsonl(f)) if t is not None and t >= since - (since - since)})
            ts = [t for t in ts if t >= C.utc(2026, 12, 3)]
            covered.append({"loop": name, "path": p, "cadence_s": ocad, "lag_s": lag, "points_since_12_03": len(ts)})
            lim = 2 * ocad + lag
            for a, b in zip(ts[:-1], ts[1:], strict=True):
                gap = (b - a).total_seconds()
                if gap > lim and b >= since:
                    episodes.append({"loop": name, "path": p, "last_output": a, "next_output": b, "gap_h": round(gap / 3600, 2),
                                     "rule_fires_at": datetime.fromtimestamp(a.timestamp() + lim, UTC), "limit_h": round(lim / 3600, 2),
                                     "lag_from_first_missed_h": round((ocad + lag) / 3600, 2)})
    named = {"fpt_fwd": "fpt_fwd" in ov_all, "biases": "biases" in ov_all, "GX recorder": any("gx" in k.lower() for k in ov_all),
             "live_claude logs": any("claude" in k.lower() for k in ov_all)}
    return {"result": "descriptive", "bug": False, "outputs_checked": covered, "episodes": episodes, "episodes_n": len(episodes),
            "episodes_by_loop": dict(Counter(e["loop"] for e in episodes)), "named_episode_outputs_declared": named,
            "note": "detection lag from the first missed output = cadence + lag; from the last good output = 2 x cadence + lag; "
                    "undeclared outputs are never detected by this rule"}


# ------------------------------------------------------------------------------------------------ D-UNI-1
def d_uni_1() -> dict:
    from ai_trader.agent.trend_sleeves import UNIVERSE_L
    from ai_trader.live.gates import POOL

    st = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text(encoding="utf-8"))
    reg = st["risk_sigma"]["symbols"]          # settings.yaml:117-118 (the registration called it regimes.symbols: a label slip)
    ls4 = None
    if ls4 is None:
        def find(d):
            if isinstance(d, dict):
                if d.get("kind") == "ls_ratio" and d.get("period") == "4h":
                    return d["symbols"]
                for v in d.values():
                    r = find(v)
                    if r:
                        return r
            if isinstance(d, list):
                for v in d:
                    r = find(v)
                    if r:
                        return r
            return None
        ls4 = find(st)
    copies = {"settings.risk_sigma.symbols": list(reg), "settings.ls_ratio_4h": list(ls4 or []), "gates.POOL": list(POOL), "trend_sleeves.UNIVERSE_L": list(UNIVERSE_L)}
    ref = copies["trend_sleeves.UNIVERSE_L"]
    diffs = {k: {"same_set": set(v) == set(ref), "same_order": v == ref, "n": len(v)} for k, v in copies.items()}
    bad = any(not (d["same_set"] and d["same_order"]) for d in diffs.values())
    return {"result": "mismatch" if bad else "match", "bug": bad, "copies": diffs, "n_symbols": len(ref)}


# ------------------------------------------------------------------------------------------------ D-SIG-2
def d_sig_2() -> dict:
    lines = Counter()
    nul, late = Counter(), Counter()
    first: dict[tuple, dict] = {}
    by_day = defaultdict(Counter)
    by_sym = defaultdict(Counter)
    for p in sorted((ROOT / "data" / "journal" / "sigma_shadow").glob("20*.jsonl")):
        for x in C.jsonl(p):
            for h, v in (x.get("h") or {}).items():
                lines[h] += 1
                n_, l_ = v.get("robust_bc") is None, bool(v.get("late"))
                nul[h] += n_
                late[h] += l_
                k = (x.get("symbol"), h, v.get("bar_start"))
                if k not in first or x.get("run_ts", "") < first[k]["run_ts"]:
                    first[k] = {"run_ts": x.get("run_ts", ""), "null": n_, "late": l_}
    fb = defaultdict(Counter)
    for (sym, h, bs), v in first.items():
        fb[h]["bars"] += 1
        fb[h]["null"] += v["null"]
        fb[h]["late"] += v["late"]
        fb[h]["null_or_late"] += v["null"] or v["late"]
        d = str(bs)[:10]
        by_day[(h, d)]["bars"] += 1
        by_day[(h, d)]["bad"] += v["null"] or v["late"]
        by_sym[(h, sym)]["bars"] += 1
        by_sym[(h, sym)]["bad"] += v["null"] or v["late"]
    worst_days = sorted(((k, v["bad"] / v["bars"], v["bars"]) for k, v in by_day.items() if k[0] == "4h"), key=lambda r: -r[1])[:10]
    worst_syms = sorted(((k[1], v["bad"] / v["bars"], v["bars"]) for k, v in by_sym.items() if k[0] == "4h"), key=lambda r: -r[1])[:8]
    return {"result": "descriptive", "bug": False, "lines_by_h": dict(lines), "null_lines_by_h": dict(nul), "late_lines_by_h": dict(late),
            "first_line_per_bar": {h: dict(v) for h, v in fb.items()},
            "first_line_null_or_late_share": {h: v["null_or_late"] / v["bars"] for h, v in fb.items() if v["bars"]},
            "worst_days_4h": [{"day": k[1], "share": s, "bars": n} for k, s, n in worst_days], "worst_symbols_4h": [{"symbol": k, "share": s, "bars": n} for k, s, n in worst_syms]}


# ------------------------------------------------------------------------------------------------ D-FLD-1
def d_fld_1() -> dict:
    n = old = gap = both = nofield = 0
    ages, gaps, rows = [], [], []
    for p in sorted(C.DESK.glob("20*/[0-9][0-9][0-9][0-9]/geometry.json")):
        g = C.read_json(p) or {}
        f = g.get("btc_field")
        if not f:
            nofield += 1
            continue
        xs = C.read_json(p.parent / "xs.json") or {}
        px = next((t.get("last") for t in xs.get("tokens", []) if t.get("symbol") == "BTCUSDT"), None)
        a_snap = _dt(g.get("as_of")) or _dt(xs.get("as_of"))
        a_line = _dt(f.get("line_as_of"))
        if a_snap is None or a_line is None or not f.get("close"):
            continue
        n += 1
        age = (a_snap - a_line).total_seconds() / 60
        ages.append(age)
        lg = abs(math.log(px / f["close"])) if px else None
        if lg is not None:
            gaps.append(lg)
        o, gg = age > 70, (lg is not None and lg > 0.005)
        old += o
        gap += gg
        both += o and gg
        if (o or gg) and len(rows) < 25:
            rows.append({"snapshot": p.parent.relative_to(ROOT).as_posix(), "age_min": round(age, 1), "line": f.get("line"),
                         "abs_ln_gap_pct": round(100 * lg, 3) if lg is not None else None})
    a, gp = np.array(ages), np.array(gaps)
    return {"result": "mismatch" if (old or gap) else "match", "bug": bool(old or gap), "snapshots_with_field": n, "snapshots_without_field": nofield,
            "age_gt_70min": old, "gap_gt_0p5pct": gap, "both": both, "share_age_gt_70": old / max(1, n), "share_gap_gt_0p5": gap / max(1, n),
            "age_min_q50_q90_max": [float(np.quantile(a, 0.5)), float(np.quantile(a, 0.9)), float(a.max())] if len(a) else None,
            "abs_ln_gap_pct_q50_q90_max": [float(100 * np.quantile(gp, 0.5)), float(100 * np.quantile(gp, 0.9)), float(100 * gp.max())] if len(gp) else None,
            "examples": rows}


# ------------------------------------------------------------------------------------------------ D-D3-1
def d_d3_1() -> dict:
    from ai_trader.live import gates as G
    from ai_trader.research.readaud import common as RC
    from ai_trader.research.dchk5.sect import risk_decisions

    fs = sorted(G.CACHE_DIR.glob("flow1m_*.parquet"))
    m1 = pl.concat([pl.read_parquet(f) for f in fs]).filter(pl.col("symbol").is_in(G.POOL)).unique(["symbol", "minute"]).sort(["symbol", "minute"])
    t0, t1 = int(m1["minute"].min()), int(m1["minute"].max()) + 1
    ev = pl.read_parquet(G.EVENTS_PATH).filter(pl.col("kind").is_in(list(G.RELEASE_KINDS)))
    rel = np.sort(ev["scheduled_ts"].dt.epoch("ms").to_numpy())
    liq = RC.lake().read_asof("liquidations", datetime(2026, 12, 29, 9, tzinfo=UTC), symbols=list(G.POOL),
                              start=datetime.fromtimestamp(t0 * 60 - 2 * 86400, UTC), filters={"venue": "bybit"},
                              columns=["venue", "symbol", "event_ts", "side", "price", "size"])
    rp = G.replay(m1, liq, rel, list(G.POOL))
    grid = np.arange(t0, t1, dtype=np.int64)
    tot = Counter()
    per_day = defaultdict(Counter)
    per_sym = {}
    for sym in G.POOL:
        d = m1.filter(pl.col("symbol") == sym)
        mn, n3 = d["minute"].to_numpy().astype(np.int64), d["n3"].to_numpy().astype(int)
        valid = np.sort(mn[n3 >= 17])
        # last valid minute strictly before minute m (live: evaluated at the start of minute m)
        j = np.searchsorted(valid, grid, side="left") - 1
        lv = np.where(j >= 0, valid[np.clip(j, 0, None)], -10**12)
        stale = (grid - (lv + 1)) * 60_000 > G.FLOW_STALE_MS
        r = rp.filter(pl.col("symbol") == sym)
        model = np.zeros(len(grid), dtype=bool)
        if r.height:
            idx = r["minute"].to_numpy().astype(np.int64) - t0
            el = r["elevated"].to_numpy() & r["valid"].to_numpy()
            model[idx] = el
        c = Counter(stale_only=int((stale & ~model).sum()), model_only=int((model & ~stale).sum()), both=int((stale & model).sum()),
                    neither=int((~stale & ~model).sum()))
        per_sym[sym] = {**c, "stale_share": float(stale.mean())}
        tot.update(c)
        day = grid // 1440
        for dd in np.unique(day):
            k = day == dd
            per_day[int(dd)]["stale"] += int(stale[k].sum())
            per_day[int(dd)]["model"] += int(model[k].sum())
            per_day[int(dd)]["n"] += int(k.sum())
    n = sum(tot.values())
    el = tot["stale_only"] + tot["model_only"] + tot["both"]
    days = sorted(((datetime.fromtimestamp(d * 86400, UTC).date().isoformat(), v["stale"] / v["n"]) for d, v in per_day.items()), key=lambda r: -r[1])
    jr = risk_decisions()
    j_el = [x for x in jr if (((x.get("decision") or {}) if isinstance(x.get("decision"), dict) else {}).get("gates") or {}).get("jump", {}).get("elevated")]
    j_stale = [x for x in j_el if "stale" in str(((x["decision"].get("gates") or {}).get("jump") or {}).get("reason") or "")]
    return {"result": "descriptive", "bug": False, "pool_minutes": n, "span": [datetime.fromtimestamp(t0 * 60, UTC), datetime.fromtimestamp(t1 * 60, UTC)],
            "counts": dict(tot), "elevated_share": el / max(1, n), "failsafe_only_share_of_minutes": tot["stale_only"] / max(1, n),
            "failsafe_only_share_of_elevated": tot["stale_only"] / max(1, el), "model_share_of_minutes": (tot["model_only"] + tot["both"]) / max(1, n),
            "per_symbol": per_sym, "worst_days_stale_share": days[:10], "journaled_decisions_with_gates": sum(1 for x in jr if isinstance(x.get("decision"), dict) and x["decision"].get("gates")),
            "journaled_jump_elevated": len(j_el), "journaled_jump_elevated_flow_stale": len(j_stale),
            "note": "model flag = gates.replay elevated & valid (a minute without a valid flow candle has no model reading); stale = no valid minute (n3 >= 17) for > 20 min"}
