"""DCHK6 section 7b: live models (NN bands, bias ledger, robust_bc, trend signals, walk). Read-only.

research.biases, risk.sigma_shadow, research.regimes.label and scripts/meta_study.py are pinned: they are imported and
called, never edited. Monkeypatches below replace only *inputs* (the registry / results readers) inside this process.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

import numpy as np

from ai_trader.research.dchk6 import common as C

V1 = C.ROOT / "data" / "journal" / "live_nn"
V2 = C.ROOT / "data" / "journal" / "live_nn_v2"
HIST = C.ROOT / "data" / "research" / "biases" / "history.jsonl"


# ------------------------------------------------------------------------------------------------------------ origin inputs
def origin_results() -> list[dict]:
    txt = C.origin_text("research/hypotheses_results.jsonl")
    out = []
    for line in txt.split("\n"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def origin_registry() -> dict:
    import yaml

    return yaml.load(C.origin_text("research/hypotheses.yaml"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))["hypotheses"]


def nn_lines(d) -> list[dict]:
    out = []
    for p in sorted(d.glob("2026-*.jsonl")):
        out.extend(C.jsonl(p))
    return out


# ------------------------------------------------------------------------------------------------------------ D-MR-1
def d_mr_1() -> dict:
    cites = [C.cited("src/ai_trader/live/nn_v2.py", 336, 352, ["aci"]), C.cited("src/ai_trader/live/nn.py", 55, 60, ["BAND"])]
    res = {}
    for name, d, key in (("v2_band", V2, "band"), ("v2_aci", V2, "aci"), ("v1_aci", V1, "aci")):
        for h in ("1h", "24h"):
            bars, cross, rows = set(), set(), 0
            ex = []
            for ln in nn_lines(d):
                b = ((ln.get("net") or {}).get(h) or {}).get(key) or {}
                b90, b95 = b.get("90") or {}, b.get("95") or {}
                if b90.get("lo_pct") is None or b95.get("lo_pct") is None:
                    continue
                rows += 1
                fid = ln.get("forecast_hour")
                bars.add(fid)
                if b90["lo_pct"] < b95["lo_pct"] - 1e-12 or b90["hi_pct"] > b95["hi_pct"] + 1e-12:
                    cross.add(fid)
                    if len(ex) < 12:
                        ex.append({"id": ln.get("id"), "lo90": b90["lo_pct"], "lo95": b95["lo_pct"], "hi90": b90["hi_pct"], "hi95": b95["hi_pct"],
                                   "alpha90": b90.get("alpha_t", b90.get("alpha_eff")), "alpha95": b95.get("alpha_t", b95.get("alpha_eff"))})
            res[f"{name}_{h}"] = {"lines": rows, "bars": len(bars), "crossing_bars": len(cross), "rate": len(cross) / len(bars) if bars else None,
                                  "crossing_ids": sorted(cross)[:40], "examples": ex}
    anyc = any(v["crossing_bars"] for v in res.values())
    return {"result": "mismatch" if anyc else "match", "bug": anyc, "premise": C.premise(*cites), "cites": cites, "by_version_horizon": res}


# ------------------------------------------------------------------------------------------------------------ D-MR-2
def d_mr_2() -> dict:
    cites = [C.cited("src/ai_trader/research/deskcal/dcal2.py", 99, 111, ["id"])]
    out = {}
    for name, d in (("v1", V1), ("v2", V2)):
        lines = nn_lines(d)
        c = Counter(ln.get("id") for ln in lines)
        dup = {k: v for k, v in c.items() if v > 1}
        by_day = Counter(str(k)[-11:-3] for k in dup)
        same = 0
        groups = defaultdict(list)
        for ln in lines:
            if ln.get("id") in dup:
                groups[ln["id"]].append(ln)
        for g in groups.values():
            a = json.dumps(g[0].get("net"), sort_keys=True)
            same += int(all(json.dumps(x.get("net"), sort_keys=True) == a for x in g[1:]))
        scores = []
        sp = d / "scores.jsonl"
        for p in [sp] + sorted(d.glob("*scores*.jsonl")):
            if p.is_file() and p not in [x for x in []]:
                scores = list(C.jsonl(p))
                break
        sk = Counter((s.get("id"), s.get("horizon")) for s in scores)
        out[name] = {"lines": len(lines), "unique_ids": len(c), "duplicated_ids": len(dup), "extra_rows": sum(v - 1 for v in dup.values()),
                     "dup_ids_by_day": dict(sorted(by_day.items())), "dup_groups_identical_net": same,
                     "score_rows": len(scores), "score_unique": len(sk), "score_extra_rows": sum(v - 1 for v in sk.values() if v > 1)}
    anyd = any(v["duplicated_ids"] for v in out.values())
    return {"result": "mismatch" if anyd else "match", "bug": anyd, "premise": C.premise(*cites), "cites": cites, "versions": out}


# ------------------------------------------------------------------------------------------------------------ D-MR-3 / 4 / 9 / 10 (bias ledger)
def _targets(as_of):
    from ai_trader.research import biases as B

    links = B.load_links()
    st_path = C.ROOT / "data" / "research" / "forward_tests" / "status.json"
    status = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else None
    streams = B.stream_statuses(as_of, C.ROOT)
    all_tests = {"tests": [t for st in [status, *streams] if st for t in st.get("tests", [])]}
    return B.build_targets(B.rules_at(as_of), origin_registry(), B.tracked_hypotheses(all_tests, links, B.load_track())), links


def d_mr_3() -> dict:
    from ai_trader.research import biases as B

    cites = [C.cited("src/ai_trader/research/biases.py", 300, 326, ["for tid, sign in by_h[row[\"id\"]]:", "out.append(Item(tid, ts, zz, w, \"result\""])]
    rows = origin_results()
    keys = Counter((r["id"], r.get("segment")) for r in rows)
    rep = {k: v for k, v in keys.items() if v > 1}
    hist = [json.loads(x) for x in HIST.read_text(encoding="utf-8").splitlines() if x.strip()]
    last = hist[-1]
    as_of = C.parse_ts(last["as_of"])
    targets, links = _targets(as_of)
    items = B.result_items(rows, targets, links, as_of, B.load_orient())
    # one row per (id, segment): the last row (file order)
    lastrow = {}
    for r in rows:
        lastrow[(r["id"], r.get("segment"))] = r
    items1 = B.result_items(list(lastrow.values()), targets, links, as_of, B.load_orient())
    per_t = Counter(i.target for i in items)
    per_t1 = Counter(i.target for i in items1)
    multi = Counter()
    for i in items:
        multi[(i.target, i.ref)] += 1
    multi_keys = {k: v for k, v in multi.items() if v > 1}
    stress_rules = sorted(t.id for t in targets.values() if "H-STRESS0" in t.links)
    stress_hist = {r: last["t"].get(r) for r in stress_rules}
    others = [v[2] for k, v in last["t"].items() if k.startswith("R-") and k not in stress_rules and v and v[2] is not None]
    return {"result": "mismatch" if multi_keys else "match", "bug": bool(multi_keys), "premise": C.premise(*cites), "cites": cites,
            "results_rows": len(rows), "id_segment_keys": len(keys), "keys_repeated": len(rep), "extra_rows": sum(v - 1 for v in rep.values()),
            "h_stress0_pooled_rows": keys.get(("H-STRESS0", "pooled"), 0), "rules_citing_h_stress0": stress_rules,
            "history_last_as_of": last["as_of"], "stress_rules_mu_p_neff": stress_hist,
            "other_rules_neff_median": float(np.median(others)) if others else None,
            "result_items": len(items), "result_items_one_per_key": len(items1), "extra_items": len(items) - len(items1),
            "rate_extra_items": (len(items) - len(items1)) / len(items) if items else None,
            "rule_item_pairs_repeated": len(multi_keys), "top_repeated": sorted(((f"{a}|{b}", v) for (a, b), v in multi_keys.items()), key=lambda x: -x[1])[:15],
            "targets_with_fewer_items_after_dedupe": sum(1 for t in per_t if per_t1.get(t, 0) < per_t[t])}


def d_mr_4() -> dict:
    from ai_trader.research import biases as B

    cites = [C.cited("src/ai_trader/research/biases.py", 154, 159, ['return tid.split("-")[1] if tid.count("-") >= 2 else ""'])]
    targets, _ = _targets(datetime.now(UTC))
    cited_ids = sorted({h for t in targets.values() for h in t.links} | {t.id for t in targets.values() if t.kind == "hypothesis"})
    empty = [h for h in cited_ids if B.area_of(h) == ""]
    fast_missed = []
    for h in empty:
        head = h.split("-")[1] if "-" in h else ""
        pref = "".join(ch for ch in head if ch.isalpha())
        if head in B.FAST_AREAS or pref in B.FAST_AREAS:
            fast_missed.append(h)
    rules_aff = sorted(t.id for t in targets.values() if t.kind == "hypothesis" and t.id in fast_missed)
    rules_citing = sorted(t.id for t in targets.values() if t.kind != "hypothesis" and any(h in fast_missed for h in t.links))
    return {"result": "mismatch" if fast_missed else "match", "bug": bool(fast_missed), "premise": C.premise(*cites), "cites": cites,
            "cited_ids": len(cited_ids), "area_empty": empty, "fast_area_ids_missed": fast_missed, "rate": len(fast_missed) / len(cited_ids) if cited_ids else None,
            "hypothesis_targets_affected": rules_aff, "rules_citing_them_unaffected": len(rules_citing), "note": "the half-life of a rule target comes from the rule id (R-...), so only hypothesis targets use area_of on an H- id"}


def _update(as_of, rows=None, vetoes=True):
    """biases.update(write=False) with origin's registry and the given results rows (read-only, pinned code unedited)."""
    from ai_trader.research import biases as B
    from ai_trader.research import hypotheses as H

    reg = origin_registry()
    rows = origin_results() if rows is None else rows
    o_reg, o_res = H.registry, H.results
    H.registry = lambda: reg
    H.results = lambda hid=None: [r for r in rows if hid is None or r["id"] == hid]
    try:
        return B.update(as_of, vetoes=vetoes, write=False)
    finally:
        H.registry, H.results = o_reg, o_res


def d_mr_9() -> dict:
    hist = [json.loads(x) for x in HIST.read_text(encoding="utf-8").splitlines() if x.strip()]
    last = hist[-1]
    as_of = C.parse_ts(last["as_of"])
    rows = origin_results()
    lastrow = {}
    for r in rows:
        if C.parse_ts(r["ts"]) <= as_of:
            lastrow[(r["id"], r.get("segment"))] = r
    a = _update(as_of, rows)
    b = _update(as_of, list(lastrow.values()))
    ta, tb = a["targets"], b["targets"]
    ch = []
    for k in ta:
        if k not in tb:
            continue
        x, y = ta[k], tb[k]
        ch.append({"id": k, "p": x["p_claim"], "p1": y["p_claim"], "neff": x["n_eff"], "neff1": y["n_eff"], "mu": x["mu"], "mu1": y["mu"],
                   "strength": x["strength"], "strength1": y["strength"], "dir": x["direction"], "dir1": y["direction"]})
    neff_changed = [c for c in ch if abs(c["neff"] - c["neff1"]) > 1e-6]
    big_dp = [c for c in ch if abs(c["p"] - c["p1"]) > 0.05]
    flips = [c for c in ch if c["dir"] != c["dir1"]]
    rules = [c for c in ch if c["id"].startswith("R-")]
    top = [c["id"] for c in sorted(rules, key=lambda c: -c["strength"])[:10]]
    top1 = [c["id"] for c in sorted(rules, key=lambda c: -c["strength1"])[:10]]
    # agreement of arm A with the logged history line (sanity of the replay)
    agree = sum(1 for k, v in last["t"].items() if k in ta and v and abs(round(ta[k]["p_claim"], 4) - v[1]) <= 1e-4)
    return {"result": "descriptive", "bug": False, "as_of": last["as_of"], "targets": len(ch), "neff_changed": len(neff_changed),
            "p_claim_change_gt_0_05": len(big_dp), "direction_flips": len(flips), "flips": flips,
            "largest_changes": sorted(ch, key=lambda c: -abs(c["p"] - c["p1"]))[:15],
            "neff_largest_drops": sorted(ch, key=lambda c: -(c["neff"] - c["neff1"]))[:15],
            "top10_strength_rules": top, "top10_strength_rules_dedup": top1, "top10_overlap": len(set(top) & set(top1)),
            "replay_vs_logged_history_p_agree_4dp": agree, "history_targets": len(last["t"])}


def d_mr_10() -> dict:
    cites = [C.cited("src/ai_trader/research/biases.py", 497, 503, ["0.5 ** (max(0.0, (as_of - end).total_seconds() / 86400) / tgt.half_life)"]),
             C.cited("src/ai_trader/research/biases.py", 523, 530, ["w = it.w * 0.5 ** (max(0.0, (at - it.ts).total_seconds() / 86400) / tgt.half_life)"])]
    hist = [json.loads(x) for x in HIST.read_text(encoding="utf-8").splitlines() if x.strip()]
    after = [h for h in hist if h["as_of"] >= "2026-12-27T12:00"]
    picks = [after[0]] + [after[int(round(i * (len(after) - 1) / 4))] for i in (1, 2, 3, 4)] if len(after) >= 5 else after
    seen, sel = set(), []
    for p in picks:
        if p["as_of"] not in seen:
            seen.add(p["as_of"])
            sel.append(p)
    rows = origin_results()
    reps = []
    for h in sel:
        as_of = C.parse_ts(h["as_of"])
        st = _update(as_of, rows)
        diffs = []
        for k, v in h["t"].items():
            if k in st["targets"] and v:
                diffs.append(abs(st["targets"][k]["p_claim"] - v[1]))
        reps.append({"as_of": h["as_of"], "targets_logged": len(h["t"]), "compared": len(diffs), "p_equal_1e-4": sum(1 for x in diffs if x <= 1e-4 + 5e-5),
                     "max_abs_dp": max(diffs) if diffs else None, "share_equal": (sum(1 for x in diffs if x <= 1.5e-4) / len(diffs)) if diffs else None})
    doc = C.origin_text("src/ai_trader/research/biases.py")
    double = "outcome_track" in doc and cites[0]["premise"] != "wrong" and cites[1]["premise"] != "wrong"
    all_eq = all(r["share_equal"] == 1.0 for r in reps if r["share_equal"] is not None)
    return {"result": "mismatch" if (double or not all_eq) else "match", "bug": bool(double or not all_eq), "premise": C.premise(*cites), "cites": cites,
            "replays": reps, "double_forgetting": double,
            "double_forgetting_note": "outcome_track weights each day by 0.5 ** (age / half_life) (biases.py ~:497-503) and posterior applies 0.5 ** (age(item.ts = last outcome) / half_life) again to the summary item (:523-530)"}


# ------------------------------------------------------------------------------------------------------------ D-MR-5
def d_mr_5() -> dict:
    from ai_trader.research import biases as B

    cites = [C.cited("src/ai_trader/research/biases.py", 412, 416, ['t0 = c.get("signal_close") or c.get("shock_ts")']),
             C.cited("src/ai_trader/research/biases.py", 456, 471, ['a = int(np.searchsorted(ts, int(t0.timestamp() * 1000), "left"))'])]
    now = datetime.now(UTC)
    ev = B.veto_events(C.SESS, now)
    lag = []
    for e in ev:
        lag.append((e["seen"] - e["t0"]).total_seconds() / 60)
    lag = np.array(lag)
    late15 = [e for e, m in zip(ev, lag) if m > 15]
    reader = B.lake_reader(now)
    decided_pre = 0
    checked = 0
    for e in late15:
        bars = reader(e["symbol"], e["t0"], now)
        if bars is None:
            continue
        ts, hi, lo, cl = bars
        a = int(np.searchsorted(ts, int(e["t0"].timestamp() * 1000), "left"))
        b = int(np.searchsorted(ts, int((e["seen"] - timedelta(hours=1)).timestamp() * 1000), "right"))  # bars fully closed before as_of
        checked += 1
        d = 1.0 if e["side"] == "long" else -1.0
        for i in range(a, max(a, b)):
            if (d > 0 and lo[i] <= e["stop"]) or (d < 0 and hi[i] >= e["stop"]):
                decided_pre += 1
                break
    return {"result": "mismatch" if decided_pre else "match", "bug": bool(decided_pre), "premise": C.premise(*cites), "cites": cites,
            "veto_events": len(ev), "as_of_minus_t0_min_quantiles": {q: float(np.quantile(lag, q)) for q in (0.0, 0.5, 0.9, 1.0)} if len(lag) else None,
            "vetoes_gt_15min": len(late15), "late_checked": checked, "stop_hit_in_bars_closed_before_as_of": decided_pre,
            "rate": decided_pre / len(ev) if ev else None,
            "note": "1h bars: only bars that closed before the session as_of are counted as pre-entry; minutes inside the first bar cannot be split"}


# ------------------------------------------------------------------------------------------------------------ D-MR-6
def d_mr_6() -> dict:
    cites = [C.cited("src/ai_trader/agent/decision.py", 268, 296, ["live_nn"]),
             C.cited("config/live_nn_v2.yaml", 1, 3, ["shadow"]),
             C.cited("config/live_nn_v2.yaml", 12, 14, ["alpha_t < 0"]),
             C.cited("src/ai_trader/live/nn.py", 296, 306, ["alpha"])]
    src = C.origin_lines("src/ai_trader/agent/decision.py")
    reads = [f"{i + 1}: {l.strip()}" for i, l in enumerate(src) if "live_nn" in l][:10]
    nn_src = C.origin_lines("src/ai_trader/live/nn.py")
    aci = [f"{i + 1}: {l.strip()}" for i, l in enumerate(nn_src[290:310], start=290)]
    yaml_l = C.origin_lines("config/live_nn_v2.yaml")[:16]
    last_pkt = sorted(C.SESS.glob("S*/PACKET.md"))[-1]
    pkt = last_pkt.read_text(encoding="utf-8", errors="replace")
    band_lines = [l for l in pkt.splitlines() if "band" in l.lower() and ("%" in l or "BTC" in l)][:6]
    dcal = C.origin_text("src/ai_trader/research/deskcal/dcal2.py") if True else ""
    dcal_reads = sorted({w for w in ("live_nn_v2", "live_nn.v2.1", "live_nn/") if w in dcal})
    return {"result": "mismatch", "bug": False, "premise_doc": True, "premise": C.premise(*cites), "cites": cites,
            "decision_py_live_nn_lines": reads, "packet": last_pkt.parent.name, "packet_band_lines": band_lines,
            "dcal2_reads": dcal_reads, "nn_py_alpha_lines": aci, "live_nn_v2_yaml_head": yaml_l}


# ------------------------------------------------------------------------------------------------------------ D-MR-7
def d_mr_7(step: int = 10) -> dict:
    """Every 10th v1 and v2 line: recompute the 1h and 24h inputs at the line's as_of from today's lake (live.nn builders)."""
    import polars as pl

    from ai_trader.live import nn
    from ai_trader.ml.hourly import HOURLY_FEATURES
    from ai_trader.research.frame import market_frame
    from ai_trader.research.pnn_study import DAILY_FEATURES
    from ai_trader.storage.lake import Lake

    cites = [C.cited("src/ai_trader/live/nn.py", 201, 213, ["def hourly_frame"]), C.cited("src/ai_trader/live/nn.py", 249, 270, ["def daily_row"])]
    lake = Lake()
    v1 = [ln for i, ln in enumerate(nn_lines(V1)) if i % step == 0]
    v2 = [ln for i, ln in enumerate(nn_lines(V2)) if i % step == 0]
    todo = {}
    for tag, L in (("v1", v1), ("v2", v2)):
        for ln in L:
            todo.setdefault(ln["as_of"], []).append((tag, ln))
    rows = []
    for a, lns in sorted(todo.items()):
        as_of = C.parse_ts(a)
        try:
            f1 = market_frame(nn.SYMBOL, "1h", as_of, funding=False, oi=False, lake=lake)
            f4 = market_frame(nn.SYMBOL, "4h", as_of, funding=False, oi=False, lake=lake)
            H, S = nn.hourly_frame(f1)
            S = nn._utc(S)
            x_now = nn._np(H.tail(1), HOURLY_FEATURES)[0]
            dr = nn.daily_row(f1, f4, lake, S, as_of)
            x24 = np.array([dr.get(c, np.nan) if dr.get(c) is not None else np.nan for c in DAILY_FEATURES], float) if dr.get("ok") else np.full(len(DAILY_FEATURES), np.nan)
            ih = hashlib.sha256(json.dumps([S.isoformat(), [float(f"{v:.12g}") for v in x_now], [float(f"{v:.12g}") for v in x24]]).encode()).hexdigest()[:20]
        except Exception as e:  # noqa: BLE001
            for tag, ln in lns:
                rows.append({"tag": tag, "id": ln["id"], "error": f"{type(e).__name__}: {e}"})
            continue
        for tag, ln in lns:
            inp = ln.get("inputs") or {}
            l1 = np.array([inp.get("1h", {}).get(c, np.nan) for c in HOURLY_FEATURES], float)
            l24 = np.array([inp.get("24h", {}).get(c, np.nan) for c in DAILY_FEATURES], float)
            d1 = np.nanmax(np.abs(l1 - x_now)) if np.isfinite(l1).any() else None
            d24 = np.nanmax(np.abs(l24 - x24)) if np.isfinite(l24).any() and np.isfinite(x24).any() else None
            worst = []
            for nm, a_, b_ in list(zip(HOURLY_FEATURES, l1, x_now)) + list(zip(DAILY_FEATURES, l24, x24)):
                if np.isfinite(a_) and np.isfinite(b_) and abs(a_ - b_) > 1e-9:
                    worst.append(nm)
            rows.append({"tag": tag, "id": ln["id"], "S_match": ln.get("forecast_hour") == S.isoformat(), "hash_equal": ln.get("inputs_hash") == ih,
                         "max_abs_1h": float(d1) if d1 is not None else None, "max_abs_24h": float(d24) if d24 is not None else None, "revised": worst})
        del f1, f4, H
    ok = [r for r in rows if "error" not in r]
    agree = [r for r in ok if r["hash_equal"] or ((r["max_abs_1h"] or 0) < 1e-9 and (r["max_abs_24h"] or 0) < 1e-9)]
    share = len(agree) / len(ok) if ok else None
    rev = Counter(n for r in ok for n in r["revised"])
    res = "gap" if not ok else ("match" if share >= 0.99 else "mismatch")
    return {"result": res, "bug": res == "mismatch", "premise": C.premise(*cites), "cites": cites, "replayed_lines": len(rows), "errors": len(rows) - len(ok),
            "agree": len(agree), "share_agree": share, "hash_equal": sum(r["hash_equal"] for r in ok), "revised_inputs": dict(rev.most_common(20)),
            "by_tag": {t: {"n": sum(1 for r in ok if r["tag"] == t), "agree": sum(1 for r in agree if r["tag"] == t)} for t in ("v1", "v2")},
            "disagreeing": [r for r in ok if r not in agree][:25], "error_examples": [r for r in rows if "error" in r][:5]}


# ------------------------------------------------------------------------------------------------------------ D-MR-8
def _rbc_spec(r: np.ndarray, lam: float = 0.94, lam_b: float = 0.999, clip: float = 4.0, warm: int = 30) -> np.ndarray:
    """H-V1b written from its registry text: robust EWMA of r^2 with r winsorised at clip x its own sigma, times
    b = EWMA_0.999(r^2) / EWMA_0.999(x_clipped^2). Returns the forecast sigma for bar t+1 made after bar t."""
    n = len(r)
    out = np.full(n, np.nan)
    if n <= warm:
        return out
    v = float(np.mean(r[:warm] ** 2)) or 1e-12
    re, ce = v, v
    for t in range(warm, n):
        x = float(np.clip(r[t], -clip * math.sqrt(v), clip * math.sqrt(v)))
        v = lam * v + (1 - lam) * x * x
        re = lam_b * re + (1 - lam_b) * r[t] * r[t]
        ce = lam_b * ce + (1 - lam_b) * x * x
        out[t] = math.sqrt(v * re / ce)
    return out


def d_mr_8(per_symbol: int = 40) -> dict:
    import polars as pl

    from ai_trader.agent.trend_sleeves import UNIVERSE_L
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    cites = [C.cited("src/ai_trader/features/vol_models.py", 27, 84, ["lim = cfg.clip * np.sqrt(v)", "raw_e / clip_e"]),
             C.cited("src/ai_trader/research/frame.py", 76, 90, ["VolModel(bias_correct=True, use_weekend=False)"])]
    lines = defaultdict(list)
    for p in sorted((C.ROOT / "data" / "journal" / "sigma_shadow").glob("2026-*.jsonl")):
        for ln in C.jsonl(p):
            h4 = (ln.get("h") or {}).get("4h") or {}
            if h4.get("robust_bc") and ln.get("symbol") in UNIVERSE_L:
                lines[ln["symbol"]].append((ln["as_of"], h4.get("rbc_bar_start") or h4.get("bar_start"), float(h4["robust_bc"])))
    lake = Lake()
    now = datetime.now(UTC)
    rel, rows, young = [], [], []
    for sym, L in sorted(lines.items()):
        L = L[-per_symbol:]
        try:
            f = market_frame(sym, "4h", now, funding=False, oi=False, lake=lake)
        except Exception:  # noqa: BLE001
            continue
        f = f.sort("event_ts")
        r = np.nan_to_num(f["ret"].cast(pl.Float64).to_numpy())
        mine = _rbc_spec(r)
        code = f["sigma_rbc_next"].cast(pl.Float64).to_numpy() if "sigma_rbc_next" in f.columns else None
        ts = [x.isoformat() for x in f["event_ts"].dt.convert_time_zone("UTC").to_list()]
        idx = {t: i for i, t in enumerate(ts)}
        first_ts = ts[0] if ts else None
        if first_ts:
            n_before_first_line = sum(1 for t in ts if t < L[0][1])
            if n_before_first_line < 1000:
                young.append({"symbol": sym, "bars_before_first_line": n_before_first_line})
        for a, bs, v in L:
            prev = (C.parse_ts(bs) - timedelta(hours=4)).isoformat()
            i = idx.get(prev)
            if i is None or not np.isfinite(mine[i]):
                continue
            rel.append(mine[i] / v - 1)
            rows.append({"symbol": sym, "bar_start": bs, "logged": v, "spec": float(mine[i]), "code_today": float(code[i]) if code is not None else None,
                         "rel_spec": mine[i] / v - 1, "rel_code_today": (code[i] / v - 1) if code is not None else None})
        del f
    rel = np.array(rel)
    rc = np.array([x["rel_code_today"] for x in rows if x["rel_code_today"] is not None])
    med = float(np.median(np.abs(rel))) if len(rel) else None
    ch = C.origin_lines("desk/challenge.py") if False else C.origin_lines("src/ai_trader/desk/challenge.py")
    return {"result": "gap" if med is None else ("mismatch" if med > 1e-6 else "match"), "bug": False if med is None else med > 1e-6,
            "premise": C.premise(*cites), "cites": cites, "symbols": len(lines), "lines_compared": len(rel),
            "median_abs_rel_spec_vs_logged": med, "p90_abs_rel_spec_vs_logged": float(np.quantile(np.abs(rel), 0.9)) if len(rel) else None,
            "median_abs_rel_code_today_vs_logged": float(np.median(np.abs(rc))) if len(rc) else None,
            "p90_abs_rel_code_today_vs_logged": float(np.quantile(np.abs(rc), 0.9)) if len(rc) else None,
            "share_code_today_equal_1e-9": float(np.mean(np.abs(rc) < 1e-9)) if len(rc) else None,
            "clip_b": "spec: the robust EWMA is winsorised at 4 x its own sigma, then multiplied by b; code: lim = clip * sqrt(v) on the uncorrected v (same reading). Relative to the corrected sigma the clip is 4 / sqrt(b)",
            "young_symbols_lt_1000_bars": young, "challenge_window_line": [f"{i + 1}: {l.strip()}" for i, l in enumerate(ch) if "500" in l][:4],
            "examples": rows[:8]}


# ------------------------------------------------------------------------------------------------------------ D-MR-11 / 12 (trend)
def d_mr_11() -> dict:
    import polars as pl

    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    cites = [C.cited("src/ai_trader/agent/trend_sleeves.py", 9, 9, ["s = tanh(z), z = ln(c_t / c_{t-180}) / (sigma_next_t sqrt 180)"]),
             C.cited("src/ai_trader/agent/trend_sleeves.py", 69, 70, ["THETA"])]
    cands = []
    for s in C.sessions():
        for c in C.read_json(s / "candidates.json", []) or []:
            if c.get("sleeve_signal") is not None and c.get("signal_close"):
                cands.append((s.name, c))
    syms = sorted({c["symbol"] for _, c in cands})
    lake = Lake()
    now = datetime.now(UTC)
    frames = {}
    for sy in syms:
        try:
            f = market_frame(sy, "4h", now, funding=False, oi=False, lake=lake).sort("event_ts")
            frames[sy] = f
        except Exception:  # noqa: BLE001
            frames[sy] = None
    res = {"tsmom": {"n": 0, "within_1e-6": 0, "sign_agree": 0, "entry_rule_agree": 0, "missing": 0, "examples": []},
           "zoo_first20": {"n": 0, "within_1e-6": 0, "sign_agree": 0, "examples": []}, "zoo_all": {"n": 0, "within_1e-6": 0, "sign_agree": 0}}
    zoo_cache = {}
    zseen = 0
    for sname, c in cands:
        f = frames.get(c["symbol"])
        if f is None:
            res["tsmom"]["missing"] += c["sleeve"] == "trend_tsmom30"
            continue
        cms = f["close_ts"].dt.epoch("ms").to_numpy()
        t = int(C.parse_ts(c["signal_close"]).timestamp() * 1000)
        i = int(np.searchsorted(cms, t))
        if i >= len(cms) or cms[i] != t:
            res["tsmom"]["missing"] += c["sleeve"] == "trend_tsmom30"
            continue
        if c["sleeve"] == "trend_tsmom30":
            cl = f["close"].cast(pl.Float64).to_numpy()
            sn = f["sigma_next"].cast(pl.Float64).to_numpy()
            if i < 180 or not (sn[i] > 0):
                res["tsmom"]["missing"] += 1
                continue
            s_f = math.tanh(math.log(cl[i] / cl[i - 180]) / (sn[i] * math.sqrt(180)))
            g = res["tsmom"]
            g["n"] += 1
            g["within_1e-6"] += int(abs(s_f - c["sleeve_signal"]) < 1e-6)
            g["sign_agree"] += int(np.sign(s_f) == np.sign(c["sleeve_signal"]))
            side_f = "long" if s_f > 0 else "short"
            g["entry_rule_agree"] += int((abs(s_f) >= TS.THETA) == (abs(c["sleeve_signal"]) >= TS.THETA) and side_f == c["side"])
            if abs(s_f - c["sleeve_signal"]) >= 1e-6 and len(g["examples"]) < 10:
                g["examples"].append({"session": sname, "id": c["id"], "logged": c["sleeve_signal"], "formula": s_f})
        elif c["sleeve"] in ("trend_zoo_ew", "bookv1_specA"):
            if c["symbol"] not in zoo_cache:
                zoo_cache[c["symbol"]] = TS.compute_signals(f)["zoo_ew"]
            z = float(zoo_cache[c["symbol"]][i])
            for key in (["zoo_first20"] if zseen < 20 else []) + ["zoo_all"]:
                g = res[key]
                g["n"] += 1
                g["within_1e-6"] += int(abs(z - c["sleeve_signal"]) < 1e-6)
                g["sign_agree"] += int(np.sign(z) == np.sign(c["sleeve_signal"]))
                if "examples" in g and abs(z - c["sleeve_signal"]) >= 1e-6 and len(g["examples"]) < 10:
                    g["examples"].append({"session": sname, "id": c["id"], "logged": c["sleeve_signal"], "recomputed": z})
            zseen += 1
    t = res["tsmom"]
    bad = t["n"] and ((t["n"] - t["within_1e-6"]) / t["n"] > 0.01 or t["sign_agree"] < t["n"])
    return {"result": "mismatch" if bad else ("match" if t["n"] else "gap"), "bug": bool(bad), "premise": C.premise(*cites), "cites": cites,
            "candidates_with_signal": len(cands), "symbols": len(syms), **res,
            "note": "today's lake, full-history frame evaluated at each signal close (the signal is causal); differences mix formula and data revisions"}


def d_mr_12() -> dict:
    import polars as pl

    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research import stress as SR
    from ai_trader.research.frame import market_frame
    from ai_trader.storage.lake import Lake

    cites = [C.cited("src/ai_trader/agent/trend_sleeves.py", 313, 316, ["def walk("]), C.cited("src/ai_trader/research/stress.py", 283, 285, ["def walk_signal("])]
    lake = Lake()
    now = datetime.now(UTC)
    t_lo = int(datetime(2025, 11, 27, tzinfo=UTC).timestamp() * 1000)
    out = {}
    for sym in ("BTCUSDT", "ETHUSDT", "SOLUSDT"):
        f4 = market_frame(sym, "4h", now, funding=False, oi=False, lake=lake).sort("event_ts")
        sg = TS.signals_from_frame(sym, f4, now)
        b1 = lake.bars(sym, "1h", now, start=datetime(2025, 9, 1, tzinfo=UTC))
        path = TS._path_from_bars(b1)
        k0 = int(np.searchsorted(sg.close_ms, t_lo))
        cm, cl, s, sig = sg.close_ms[k0:], sg.close[k0:], sg.s["zoo_ew"][k0:], sg.sigma4[k0:]
        a = TS.walk(cm, cl, s, sig, path, theta=TS.THETA, stop_k_=4.0)["trades"]
        P = SR.Path(path["ts"], path["o"], path["h"], path["l"], path["c"])
        b = SR.walk_signal(s, cm, cl, sig, P, theta=0.3, stop_k=4.0, stop_mode="gap")
        b = [x for x in b if x["why"] != "end"]
        ka = {(x["entry_ms"], x["side"]): x for x in a}
        kb = {(x["entry_ms"], x["side"]): x for x in b}
        both = set(ka) & set(kb)
        exit_diff = [k for k in both if ka[k]["exit_ms"] != kb[k]["exit_ms"] or abs(ka[k]["exit"] - kb[k]["exit"]) > 1e-9]
        out[sym] = {"stream_trades": len(a), "harness_trades": len(b), "matched_entries": len(both), "only_stream": len(set(ka) - set(kb)),
                    "only_harness": len(set(kb) - set(ka)), "exit_differs": len(exit_diff),
                    "examples": [{"key": k, "stream": ka.get(k), "harness": kb.get(k)} for k in sorted((set(ka) ^ set(kb)) | set(exit_diff))[:4]],
                    "theta_stream": TS.THETA, "exit_thr_stream": TS.EXIT_THR}
        del f4, b1
    bad = any(v["only_stream"] or v["only_harness"] or v["exit_differs"] for v in out.values())
    return {"result": "mismatch" if bad else "match", "bug": bad, "premise": C.premise(*cites), "cites": cites, "by_symbol": out,
            "note": "identical inputs (live symbol signals zoo_ew, sigma4, 1h path) fed to both trade layers, stop_k 4.0, gap fills; harness 'end' marks dropped"}


CHECKS = [("D-MR-1", d_mr_1), ("D-MR-2", d_mr_2), ("D-MR-3", d_mr_3), ("D-MR-4", d_mr_4), ("D-MR-6", d_mr_6), ("D-MR-5", d_mr_5),
          ("D-MR-11", d_mr_11), ("D-MR-12", d_mr_12), ("D-MR-8", d_mr_8), ("D-MR-9", d_mr_9), ("D-MR-10", d_mr_10), ("D-MR-7", d_mr_7)]
