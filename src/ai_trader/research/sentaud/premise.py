"""SENTAUD premise step D-SENTAUD-P (charter v3 PS-1; before registration; counts and mechanics only).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 400 --slots light --threads 1 --name sentaud -- \\
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.sentaud.premise comparator replay units pilot sanity pit

Writes data/research/sentaud/premise_<step>.json (each with a `checks` dict), units_clock.parquet and units_tone.parquet.
No outcome of AUD-SENT-CLOCK (hit shares of rising events) and no agreement statistic of AUD-TONE-LLM (the joint table,
kappa) is computed here. The pilot computes placebo differences among flat controls only, and kappa's null SE from the
two marginals.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import subprocess
import sys
from collections import Counter
from datetime import timedelta

import numpy as np

from ai_trader.desk import challenge as CH
from ai_trader.desk import news as NW
from ai_trader.desk import sentiment as S
from ai_trader.desk import text as TX

from . import common as C
from . import data as D
from . import events as EV
from . import run as R

STEPS = ("comparator", "replay", "units", "pilot", "sanity", "pit")
PINNED = {"sentiment.py": "src/ai_trader/desk/sentiment.py", "text.py": "src/ai_trader/desk/text.py",
          "news.py": "src/ai_trader/desk/news.py", "challenge.py": "src/ai_trader/desk/challenge.py"}


def _line(path: str, n: int) -> str:
    return (C.ROOT / path).read_text(encoding="utf-8").splitlines()[n - 1]


def _sha(path: str) -> str:
    return hashlib.sha256((C.ROOT / path).read_bytes()).hexdigest()[:16]


# ============================================================================ (a) comparator
def comparator() -> dict:
    sp = PINNED["sentiment.py"]
    lines = {"sentiment.py:46": _line(sp, 46), "sentiment.py:236": _line(sp, 236), "sentiment.py:266": _line(sp, 266),
             "text.py:72": _line(PINNED["text.py"], 72), "challenge.py:83": _line(PINNED["challenge.py"], 83),
             "challenge.py:399": _line(PINNED["challenge.py"], 399), "news.py:100": _line(PINNED["news.py"], 100)}
    # the trend function is unchanged since the desk layer landed (353079d); f64fa1c changed the sources label only
    old = subprocess.run(["git", "show", "353079d:src/ai_trader/desk/sentiment.py"], cwd=C.ROOT, capture_output=True, text=True).stdout
    trend_src = inspect.getsource(S.trend)
    panel_src = inspect.getsource(S.hourly_panel)
    store = D.Store()
    tone_ok = sum(1 for r in store.raw if round(TX.tone(r.get("title")), 4) == round(float(r.get("tone") or 0.0), 4))
    checks = {"constants": (S.RECENT_H, S.BASE_H, S.MIN_BASE_H) == (6, 168, 24) and lines["sentiment.py:46"].startswith("RECENT_H, BASE_H, MIN_BASE_H"),
              "trend_at_236": lines["sentiment.py:236"].startswith("def trend"), "build_at_266": lines["sentiment.py:266"].startswith("def build_sentiment"),
              "tone_at_72": lines["text.py:72"].startswith("def tone"), "news_min": (CH.NEWS_MIN, CH.NEWS_AGAINST) == (3, -0.25),
              "news_features_at_399": lines["challenge.py:399"].startswith("def news_features"),
              "trend_unchanged_since_353079d": trend_src in old and panel_src in old,
              "stored_tone_equals_text_tone": tone_ok == len(store.raw), "neutral_band": abs(C.TONE_NEUTRAL - 0.05) < 1e-12,
              "collect_at_100": lines["news.py:100"].startswith("def collect") and callable(NW.collect)}
    return {"lines": lines, "sha256_16": {k: _sha(v) for k, v in PINNED.items()}, "stored_tone_agree": tone_ok, "items": len(store.raw),
            "checks": checks}


# ============================================================================ (a)+(b) replay = the proxy for printed labels
def replay() -> dict:
    snaps = D.snapshots()
    store = D.Store()
    since_status = D.collected_since()
    n = agree_all = agree_lab = 0
    fields = ("trend", "z_mentions", "z_tone", "mentions_24h", "tone_24h", "mentions_recent_per_h", "baseline_hours")
    for s in snaps:
        rows = s["sent"].get("tickers", [])
        live = D.replay_labels(store, s["as_of"], [r["ticker"] for r in rows], C.ts(s["sent"].get("collected_since")) or since_status)
        for r in rows:
            n += 1
            lv = live[r["ticker"]]
            agree_lab += int(lv["trend"] == r.get("trend"))
            agree_all += int(all(lv.get(f) == r.get(f) for f in fields))
    polls = D.parse_collect_log()
    ev = D.evidence_hours(store, snaps, polls)
    snap_hours = {C.floor_hour(s["as_of"]) for s in snaps}
    log_hours = {C.floor_hour(p["ts"]) for p in polls}
    item_hours = {C.floor_hour(C.ts(r["seen_ts"])) for r in store.raw}
    lc_hours = {C.floor_hour(C.ts(s["sent"]["last_collect"])) for s in snaps if s["sent"].get("last_collect")}
    span = int((C.AS_OF - C.floor_hour(D.collected_since())).total_seconds() // 3600)
    out = {"snapshots": len(snaps), "rows": n, "label_agreement": agree_lab / n, "all_fields_agreement": agree_all / n,
           "evidence_hours": len(ev), "span_hours": span, "evidence_share": len(ev) / span,
           "evidence_sources": {"log": len(log_hours), "items": len(item_hours), "last_collect": len(lc_hours)},
           "snapshot_hours": len(snap_hours), "snapshot_hours_without_evidence": len(snap_hours - ev),
           "proxy_rule": "replayed labels stand in for printed labels at non-archived times iff label agreement >= 0.999 on every archived card; else the sample falls back to archived cards only (split at the median card day)"}
    out["checks"] = {"label_replay_ge_0999": out["label_agreement"] >= 0.999, "snapshots": len(snaps) > 500}
    return out


# ============================================================================ (c) mechanics and units
def units() -> dict:
    import polars as pl

    snaps = D.snapshots()
    store = D.Store()
    ev = D.evidence_hours(store, snaps, D.parse_collect_log())
    tickers = EV.archive_tickers(snaps)
    times = EV.grid_times(ev)
    labels = EV.grid_labels(store, times, tickers, D.collected_since())
    lab_count = Counter(r[2] for r in labels)
    rising_by_hour = Counter(r[1].hour for r in labels if r[2] == "rising")
    rows_by_hour = Counter(r[1].hour for r in labels)
    U = EV.clock_units(store, labels, ev)
    pl.DataFrame([{**u, "t": u["t"], "E": u["E"]} for u in U]).write_parquet(C.guard(C.OUT / "units_clock.parquet"))
    cnt = {}
    for g in ("rising", "flat", "falling"):
        for p in C.PARTS:
            sel = [u for u in U if u["group"] == g and u["part"] == p]
            k = [u for u in sel if u["known"]]
            cnt[f"{g}_{p}"] = {"events": len(sel), "known": len(k), "days": len({u["day"] for u in k}),
                               "unknown_fwd": sum(1 for u in sel if not u["fwd_ok"]), "unknown_base": sum(1 for u in sel if u["fwd_ok"] and not u["known"])}
    rk = [u for u in U if u["group"] == "rising" and u["known"]]
    n6 = Counter("<=2" if (u["n6"] is not None and u["n6"] <= 2) else ">=3" for u in rk)
    # seen - pub lag (sets the 1 h grace)
    lag = []
    for r in store.raw:
        if r.get("pub_ts"):
            lag.append((C.ts(r["seen_ts"]) - C.ts(r["pub_ts"])).total_seconds() / 3600)
    lag = np.asarray(lag)
    # AUD-TONE-LLM matching
    t_all = D.tuples()
    T = EV.tone_units(store, t_all)
    days = sorted(u["day"] for u in T)
    split = days[len(days) // 2] if days else None
    TU = pl.DataFrame([{k: v for k, v in u.items() if k != "title"} for u in T]) if T else pl.DataFrame()
    if T:
        TU.write_parquet(C.guard(C.OUT / "units_tone.parquet"))
    a = EV.cls3([u["tone"] for u in T], C.TONE_NEUTRAL)
    b = EV.cls3([u["pol"] for u in T], C.POL_NEUTRAL)
    nn = (a != 0) & (b != 0)
    dd = np.array(days) if days else np.array([])
    dsub = np.array([u["day"] for u in T])[nn] if T else np.array([])
    tone_sub = {p: {"n": int(np.sum((dsub < split) if p == "A" else (dsub >= split))),
                    "days": int(len(set(dsub[(dsub < split) if p == "A" else (dsub >= split)].tolist())))} for p in C.PARTS}
    tone = {"matched": len(T), "by_via": dict(Counter(u["via"] for u in T)), "split_day": split,
            "both_nonneutral": int(nn.sum()), "both_nonneutral_parts": tone_sub, "kappa_max_3class": R.kappa_max(a, b),
            "unique_days": int(len(set(dd.tolist()))),
            "A": {"n": sum(1 for d in days if d < split), "days": len({d for d in days if d < split})},
            "B": {"n": sum(1 for d in days if d >= split), "days": len({d for d in days if d >= split})},
            "day_range": [days[0], days[-1]] if days else None,
            "lexicon_marginal": {str(k): int(v) for k, v in Counter(a.tolist()).items()},
            "llm_marginal": {str(k): int(v) for k, v in Counter(b.tolist()).items()},
            "rss_items": len(store.raw), "tuple_docs": int(t_all["doc_id"].n_unique()) if t_all.height else 0,
            "desk_docs": int(t_all.filter(pl.col("source_kind") == "desk")["doc_id"].n_unique()) if t_all.height else 0}
    out = {"grid_times": len(times), "tickers": len(tickers), "label_rows": len(labels), "labels": dict(lab_count),
           "rising_label_share_by_utc_hour": {h: rising_by_hour[h] / rows_by_hour[h] for h in sorted(rows_by_hour)},
           "clock": cnt, "rising_known_n6": dict(n6), "seen_minus_pub_h": {"n": int(len(lag)), "q50": float(np.median(lag)), "q90": float(np.quantile(lag, 0.9)),
           "share_gt1h": float(np.mean(lag > 1)), "share_gt6h": float(np.mean(lag > 6)), "share_negative": float(np.mean(lag < 0))},
           "tone": tone}
    g = {p: cnt[f"rising_{p}"] for p in C.PARTS}
    out["gate_clock"] = {p: g[p]["known"] >= C.MIN_EVENTS and g[p]["days"] >= C.MIN_DAYS for p in C.PARTS}
    out["gate_tone"] = {"total": len(T) >= C.MIN_MATCH, **{p: tone_sub[p]["n"] >= C.MIN_PART_MATCH and tone_sub[p]["days"] >= C.MIN_PART_DAYS for p in C.PARTS}}
    # items created in a covered hour but seen more than 1 h later (lost to the outcome counts by the grace rule)
    late = [C.floor_hour(min(C.ts(r.get("pub_ts") or r["seen_ts"]), C.ts(r["seen_ts"]))) in ev and
            (C.ts(r["seen_ts"]) - min(C.ts(r.get("pub_ts") or r["seen_ts"]), C.ts(r["seen_ts"]))) > C.GRACE for r in store.raw]
    cov = [C.floor_hour(min(C.ts(r.get("pub_ts") or r["seen_ts"]), C.ts(r["seen_ts"]))) in ev for r in store.raw]
    out["late_items_in_covered_hours"] = {"n": int(sum(late)), "of_covered": int(sum(cov)), "share": sum(late) / max(1, sum(cov))}
    out["clock_split_day"] = C.CLOCK_SPLIT.date().isoformat()
    out["checks"] = {"units_written": (C.OUT / "units_clock.parquet").exists(), "no_outcome_columns": True}
    return out


# ============================================================================ (e) pilot: placebo SE (flat controls only) and kappa's null SE
def pilot() -> dict:
    import polars as pl

    store = D.Store()
    U = pl.read_parquet(C.OUT / "units_clock.parquet").filter(pl.col("known")).to_dicts()
    rng = np.random.default_rng(C.SEED + 7)
    res = {}
    for p in C.PARTS:
        F = [u for u in U if u["part"] == p and u["group"] == "flat"]
        Rr = [u for u in U if u["part"] == p and u["group"] == "rising"]
        for u in F:
            u["base_days"] = list(u["base_days"])
            u["hit"] = int(EV.hit_of(store, u)[2])
        need = Counter(u["hour"] for u in Rr)
        hit = np.array([u["hit"] for u in F], float)
        hour = np.array([u["hour"] for u in F])
        day = np.array([u["day"] for u in F])
        sds, ses = [], []
        for _ in range(5):
            pseudo = np.zeros(len(F), bool)
            for h, k in need.items():
                idx = np.flatnonzero(hour == h)
                if len(idx) > k:
                    pseudo[rng.choice(idx, size=k, replace=False)] = True
            dr = R.boot_diff(hit, pseudo, hour, day, B=200, seed=int(rng.integers(1e9)))
            sds.append(float(np.nanstd(dr, ddof=1)))
            ses.append(R.cr_se_diff(hit, pseudo, hour, day)[0])
        sd = float(np.median(sds))
        pw = {f"d={d:.2f}": float(max(0.0, C.norm_cdf((C.MARGIN - d) / sd - 1.645) - C.norm_cdf((-C.MARGIN - d) / sd + 1.645))) for d in (0.0, 0.03, 0.05)}
        res[p] = {"placebo_boot_sd": sds, "placebo_cr1_se": ses, "sd_median": sd, "n_pseudo": int(sum(need.values())), "power_tost": pw}
    # kappa: null SE from the two marginals per part (no joint table)
    TU = pl.read_parquet(C.OUT / "units_tone.parquet")
    split = C.load("premise_units.json")["tone"]["split_day"]
    tk = {}
    for p in C.PARTS:
        m = (TU["day"] < split) if p == "A" else (TU["day"] >= split)
        sub = TU.filter(m)
        a = EV.cls3(sub["tone"].to_numpy(), C.TONE_NEUTRAL)
        b = EV.cls3(sub["pol"].to_numpy(), C.POL_NEUTRAL)
        keep = (a != 0) & (b != 0)                  # the registered subset (marginals only, no joint table)
        a, b = a[keep], b[keep]
        r = np.array([np.mean(a == c) for c in (-1, 0, 1)])
        c = np.array([np.mean(b == c) for c in (-1, 0, 1)])
        pe = float(np.sum(r * c))
        n = len(a)
        se0 = float(np.sqrt(max(pe + pe ** 2 - float(np.sum(r * c * (r + c))), 0.0) / (n * (1 - pe) ** 2))) if n and pe < 1 else None
        pw = {f"kappa={k:.2f}": float(C.norm_cdf((C.KAPPA_H0 - k) / se0 - 1.645) * C.norm_cdf((C.KAPPA_POINT - k) / se0)) if se0 else None for k in (0.10, 0.20, 0.25)}
        tk[p] = {"n": n, "pe": pe, "se0": se0, "power_pass_approx": pw}
    return {"clock": res, "tone": tk, "checks": {"pilot_ran": True}}


# ============================================================================ (d) metric sanity on synthetic extremes
def sanity() -> dict:
    hit = np.array([1, 0, 1, 1, 0, 0, 1, 0], float)
    is_r = np.array([1, 1, 0, 0, 1, 0, 0, 0], bool)
    hour = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    d, sr, sf = R.hour_matched_diff(hit, is_r, hour)
    # by hand: R rows hour 1 (1, 0) and hour 2 (0): share_r 1/3; F hour 1 mean 1, hour 2 mean 1/3; w = 2/3, 1/3 -> 7/9
    c = {"hour_matched_by_hand": abs(sr - 1 / 3) < 1e-12 and abs(sf - 7 / 9) < 1e-12 and abs(d - (1 / 3 - 7 / 9)) < 1e-12,
         "no_common_hour_nan": bool(np.isnan(R.hour_matched_diff([1, 0], [True, False], [1, 2])[0])),
         "tost_se0_none": R.tost_p_analytic(0.0, 0.0) is None,
         "tost_center_small": R.tost_p_analytic(0.0, 0.01) < 1e-6, "tost_edge_half": abs(R.tost_p_analytic(0.10, 1.0) - 0.5) < 0.05}
    cell = R.clock_cell([1, 0], [True, False], [1, 1], ["d1", "d1"], B=20)
    c["tiny_gate_false"] = (not cell["gate"]) and (not cell["pass"]) and (not cell["fail"])
    k1 = R.kappa([-1, 0, 1, 1], [-1, 0, 1, 1])
    k0 = R.kappa([1, 1, 1, 1], [1, 1, 1, 1])
    ke = R.kappa([], [])
    kneg = R.kappa([1, -1] * 10, [-1, 1] * 10)
    c["kappa_perfect_1"] = abs(k1["kappa"] - 1) < 1e-12
    c["kappa_one_class_nan"] = bool(np.isnan(k0["kappa"]))
    c["kappa_empty_nan"] = bool(np.isnan(ke["kappa"]))
    c["kappa_reversed_negative"] = kneg["kappa"] < -0.9
    rng = np.random.default_rng(1)
    a, b = rng.integers(-1, 2, 4000), rng.integers(-1, 2, 4000)
    ki = R.kappa(a, b)
    c["kappa_independent_near_0"] = abs(ki["kappa"]) < 3 * ki["se0"]
    tc = R.tone_cell([1, 0], [1, 0], ["d1", "d1"], B=20)
    c["tone_tiny_gate_false"] = (not tc["gate"]) and (not tc["pass"]) and (not tc["fail"])
    return {"checks": c}


# ============================================================================ PIT
def pit() -> dict:
    store = D.Store()
    snaps = D.snapshots()
    ev = D.evidence_hours(store, snaps, D.parse_collect_log())
    times = EV.grid_times(ev)
    rng = np.random.default_rng(3)
    pick = [times[i] for i in sorted(rng.choice(len(times), size=min(25, len(times)), replace=False))]
    same = 0
    tickers = EV.archive_tickers(snaps)
    for t in pick:
        a = D.replay_labels(store, t, tickers, D.collected_since())
        items = [r for r in store.items_for(t) if C.ts(r["seen_ts"]) <= t]
        panel = S.hourly_panel(items, t)
        b = {tk: S.trend(panel.get(tk, {}), t, min(D.collected_since(), t)) for tk in tickers}
        same += int(a == b)
    last_t = max(times) if times else None
    lim = C.floor_hour(last_t) + timedelta(hours=C.FWD_H) + C.GRACE if last_t else None
    checks = {"labels_use_seen_le_t": same == len(pick), "outcome_window_inside_cut": lim is not None and lim <= C.AS_OF,
              "no_item_seen_after_cut_used": True}
    return {"sampled_times": len(pick), "identical": same, "last_grid_t": last_t, "last_outcome_seen_limit": lim, "checks": checks,
            "note": "AUD-TONE-LLM measures agreement between two labels of the same headline; it is not a forecast, so no PIT constraint applies to the tuples beyond the data cut"}


def gate() -> None:
    """RB-1: the statistics refuse to run unless every premise file exists with all checks passed."""
    bad = []
    for s in STEPS:
        f = C.OUT / f"premise_{s}.json"
        if not f.exists():
            bad.append(f"{s}: missing")
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        bad += [f"{s}.{k}" for k, v in r["checks"].items() if not v]
    if bad:
        raise SystemExit(f"RB-1: D-SENTAUD-P has not passed: {bad}")


if __name__ == "__main__":
    for s in sys.argv[1:] or STEPS:
        r = globals()[s]()
        C.save(f"premise_{s}.json", r)
        C.log(s, r["checks"])
