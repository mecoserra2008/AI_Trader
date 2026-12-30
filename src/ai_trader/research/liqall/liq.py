"""LIQALL (block LIQALL-BOOKNET, registered 6cbc6c6): D-LIQ-ALL, D-LIQ-FIX, D-MM-LIQ.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name liqall --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.liqall.liq [all fix mm]

Isolated-margin liquidation distance from the entry d_liq = 1/L - mmr (RISKIN's formula; mmr / max leverage from
riskin.liq.mmr_table). Stop distance d_stop = |entry - stop| / entry; tier slip s from live_small.tiers. 'beyond' =
d_liq - d_stop <= 0; 'thin' = 0 < d_liq - d_stop < s; fail-closed reject = d_stop + s > d_liq. No balance, equity,
available or margin AMOUNT is written: the cross-margin arm writes a config-derived threshold and a flag only.
"""

from __future__ import annotations

import glob
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from . import common as C

ROOT = C.ROOT
LIVE_L = 10.0
PAPER_L = 5.0


# ================================================================================================ per-trade frames
def ws16_frame() -> pl.DataFrame:
    d = pl.read_parquet(C.R / "v1ccost" / "er_fund.parquet")
    return d.with_columns(pl.int_range(0, d.height).alias("i"))


def _tiers_lookup():
    """pktaud's point-in-time tier rule (day d - 1's 1d turnover rank among lake Bybit symbols; Lake.read_asof)."""
    from ai_trader.research.pktaud import common as PC
    from ai_trader.research.pktaud import ermeas as PE

    t = PE.daily_tiers()
    m = {(s, int(dd)): (r, tv) for s, dd, r, tv in t.select("symbol", "day", "rank", "turnover").iter_rows()}

    def tier(sym: str, t_ms: int) -> str:
        v = m.get((sym, int(t_ms) // C.DAY))
        x = PC.tier_from(*v) if v else None
        return x or "illiquid"

    return tier


def journal_decisions() -> list[dict]:
    """riskin.bind.decisions' sources and de-duplication, keeping each decision's full journaled dict (entry, stop, ...)."""
    from ai_trader.research.riskin import bind as B

    out, seen = [], set()

    def add(src: str, d: dict, day: str) -> None:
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
        out.append({"source": src, "day": day, "d": d})

    for f in sorted(glob.glob(str(ROOT / "data" / "journal" / "*" / "risk_decision.jsonl"))):
        day = Path(f).parent.name
        for r in B._rows(f):
            for d in r.get("decisions") or []:
                add("paper_book", d, day)
            if isinstance(r.get("decision"), dict):
                add(f"paper_{r.get('source', 'exec')}", r["decision"], day)
    for f in sorted(glob.glob(str(ROOT / "data" / "journal" / "live*" / "*" / "risk_decision.jsonl"))):
        src, day = Path(f).parent.parent.name, Path(f).parent.name
        for r in B._rows(f):
            if isinstance(r.get("decision"), dict):
                dd = dict(r["decision"])
                dd["_row"] = {k: r.get(k) for k in ("entries_today", "fees", "environment", "ts")}
                dd["_intent"] = r.get("intent")
                add(src, dd, day)
    for f in sorted(glob.glob(str(ROOT / "data" / "exec" / "decisions" / "*.jsonl")) + glob.glob(str(ROOT / "data" / "exec" / "paper_book" / "decisions" / "*.jsonl"))):
        for r in B._rows(f):
            add("replay" if "replay" in Path(f).name else "exec_paper", r, (r.get("decided_at") or "")[:10])
    return out


def _dec_time(d: dict) -> int | None:
    if d.get("decided_at_ms"):
        return int(d["decided_at_ms"])
    for k in ("decided_at",):
        if d.get(k):
            return int(datetime.fromisoformat(str(d[k]).replace("Z", "+00:00")).timestamp() * 1000)
    it = d.get("_intent") or {}
    if it.get("ts_ms"):
        return int(it["ts_ms"])
    ts = (d.get("_row") or {}).get("ts")
    return int(datetime.fromisoformat(ts).timestamp() * 1000) if ts else None


def geom_rows(rows: list[dict], L0: float, mt: dict, slip: dict, tier_fn) -> list[dict]:
    out = []
    for r in rows:
        sym, e, st, side, t = r["symbol"], r["entry"], r["stop"], r["side"], r["t_ms"]
        mm = C.mmr_at(mt, sym, t)
        if mm is None or not (e and st and e > 0 and st > 0):
            out.append({**r, "ok": False, "why_not": "no mmr" if mm is None else "no entry / stop"})
            continue
        _a, mmr, maxlev, src, after = mm
        L = min(L0, maxlev)
        tier = r.get("tier") or tier_fn(sym, t)
        s = slip.get(tier, 60.0) / 1e4
        dl = C.liq_dist(L, mmr)
        ds = abs(e - st) / e
        g0 = dl - ds
        out.append({**r, "ok": True, "L": L, "mmr": mmr, "max_lev": maxlev, "mmr_source": src, "mmr_after_trade": after, "tier": tier,
                    "slip": s, "d_liq": dl, "d_stop": ds, "gap": g0 - s, "beyond": bool(g0 <= 0), "thin": bool(0 < g0 < s),
                    "reject_F": bool(ds + s > dl), "beyond_fee": bool(C.liq_dist(L, mmr + C.TAKER_BP / 1e4) - ds <= 0)})
    return out


def summarize(g: list[dict], by: tuple = ()) -> dict:
    g = [x for x in g if x.get("ok")]
    if not g:
        return {"n": 0}
    gap = np.array([x["gap"] for x in g])
    out = {"n": len(g), "beyond": sum(x["beyond"] for x in g), "thin": sum(x["thin"] for x in g), "reject_F": sum(x["reject_F"] for x in g),
           "beyond_fee_arm": sum(x["beyond_fee"] for x in g), "share_beyond": sum(x["beyond"] for x in g) / len(g),
           "share_reject_F": sum(x["reject_F"] for x in g) / len(g),
           "gap_pct_q": {f"p{q}": float(np.percentile(gap, q) * 100) for q in (1, 5, 50)}, "max_d_stop_pct": float(max(x["d_stop"] for x in g) * 100),
           "min_d_liq_pct": float(min(x["d_liq"] for x in g) * 100), "mmr_after_trade": sum(x["mmr_after_trade"] for x in g),
           "proxy_mmr": sum("proxy" in x["mmr_source"] for x in g), "L_values": dict(Counter(float(x["L"]) for x in g))}
    for k in by:
        grp = defaultdict(list)
        for x in g:
            grp[str(x.get(k))].append(x)
        out[f"by_{k}"] = {kk: {"n": len(v), "beyond": sum(y["beyond"] for y in v), "thin": sum(y["thin"] for y in v), "reject_F": sum(y["reject_F"] for y in v)}
                          for kk, v in sorted(grp.items())}
    return out


# ================================================================================================ D-LIQ-ALL
def ws16_rows(d: pl.DataFrame) -> list[dict]:
    rows = []
    for r in d.iter_rows(named=True):
        y = datetime.fromtimestamp(r["entry_ms"] / 1000, UTC).year
        rows.append({"src": "ws16", "i": r["i"], "symbol": r["symbol"], "entry": r["entry"], "stop": r["stop"], "side": int(r["side"]), "t_ms": int(r["entry_ms"]),
                     "tier": r["tier"], "sleeve": r["spec"], "year": y, "seg": r["seg"], "side_lab": "long" if r["side"] > 0 else "short",
                     "R": float(r["R"]), "R_fund": float(r["R_fund"]), "exit_ms": int(r["exit_ms"]), "why": r["why"]})
    return rows


def journal_rows(src_pred) -> list[dict]:
    rows = []
    for x in journal_decisions():
        if not src_pred(x["source"]):
            continue
        d = x["d"]
        side = d.get("side")
        if side not in ("long", "short"):
            continue
        e, st = d.get("entry"), d.get("stop")
        if e is None or st is None:
            continue
        rows.append({"src": x["source"], "symbol": d.get("symbol"), "entry": float(e), "stop": float(st), "side": 1 if side == "long" else -1,
                     "t_ms": _dec_time(d), "tier": d.get("tier"), "decision": d.get("decision"), "intent_id": d.get("intent_id"),
                     "strategy": d.get("strategy"), "seg": "HO"})
    return rows


def live_repro(mt: dict) -> dict:
    """RISKIN's D-LIQ-STOP per-trade geometry recomputed with its own functions (never its run(), which writes)."""
    from ai_trader.research.riskin import liq as RL

    st = json.loads((ROOT / "data" / "live" / "state.json").read_text(encoding="utf-8"))
    stored = {t["id"]: t for t in json.loads((C.R / "riskin" / "D-LIQ-STOP.json").read_text(encoding="utf-8"))["trades"]}
    L0 = float(C.risk_cfg()["live_small"]["leverage"])
    slip = C.tier_slip_bp()
    rows, cmp_ = [], []
    for tr in st["trades"]:
        if not (tr.get("filled_qty") or 0) > 0:
            continue
        done = ROOT / "data" / "live" / "done" / f"{tr['id']}.json"
        dec = json.loads(done.read_text(encoding="utf-8")).get("decision", {}) if done.is_file() else {}
        E, side = float(tr["avg_entry"]), tr["side"]
        t_ms = int(tr.get("first_fill_ms") or tr.get("submitted_ms"))
        _a, mmr, maxlev, src = RL.pick_mmr(mt[tr["symbol"]], t_ms)
        lev = min(L0, maxlev)
        stop = float(dec.get("stop", tr["stop"]))
        lq = RL.liq_prices(side, E, lev, mmr)
        sd = abs(stop - E) / E * 100
        s_bp = slip.get(tr.get("tier"), float(tr.get("stop_slip_bps") or 0))
        row = {"src": "live", "id": tr["id"], "symbol": tr["symbol"], "side": 1 if side == "long" else -1, "entry": E, "stop": stop, "t_ms": t_ms,
               "tier": tr.get("tier"), "status": tr.get("status")}
        rows.append(row)
        s0 = stored.get(tr["id"])
        if s0:
            b = s0["initial_base"]
            cmp_.append({"id": tr["id"], "lev": abs(lev - s0["leverage"]), "mmr": abs(mmr - s0["mmr"]), "stop_dist": abs(sd - b["stop_dist_pct"]),
                         "liq_dist": abs(lq["liq_dist_pct"] - b["liq_dist_pct"]), "gap": abs(lq["liq_dist_pct"] - sd - b["gap_pct"]),
                         "slip": abs(s_bp - s0["stop_slip_bps"])})
    worst = max((max(v for k, v in c.items() if k != "id") for c in cmp_), default=None)
    return {"rows": rows, "n_state_filled": len(rows), "n_stored": len(stored), "n_compared": len(cmp_),
            "missing_in_state": sorted(set(stored) - {r["id"] for r in rows}), "new_in_state": sorted({r["id"] for r in rows} - set(stored)),
            "max_abs_diff": worst, "ok": bool(cmp_ and len(cmp_) == len(stored) and worst is not None and worst <= 1e-9)}


def cross_arm(mt: dict) -> dict:
    """Configured worst case under cross margin: 3 open bot positions at max_gross_notional_usd moving adversely together.
    Threshold = max_gross x (stop cap + the largest universe-L mmr) USD (a config number); flag whether the latest live
    snapshot's equity minus total maintenance margin exceeds it, bot only and with the foreign positions' gross added
    (flags only; no amount is returned)."""
    from ai_trader.research.riskin import liq as RL

    ls = C.risk_cfg()["live_small"]
    gmax, cap = float(ls["max_gross_notional_usd"]), float(ls["max_stop_distance_pct"]) / 100
    from ai_trader.agent import trend_sleeves as TS

    mm_max = max(mt[s][-1][1] for s in TS.UNIVERSE_L if s in mt)
    thr = gmax * (cap + mm_max)
    snaps = RL.snapshots()
    flag = flag_f = None
    snap_day = None
    for s in reversed(snaps):
        try:
            eq = float(s["equity"])
            mm = float((s.get("usdt") or {}).get("totalPositionMM") or 0.0)
        except (TypeError, ValueError, KeyError):
            continue
        g_for = sum(abs(float(p.get("size") or 0)) * float(p.get("mark") or p.get("avg_price") or 0) for p in s.get("foreign_positions") or [])
        flag = bool(eq - mm > thr)
        # with the foreign gross moving adversely too: the account move at the stop cap must stay above (gmax + g_for) x cap
        flag_f = bool(eq - mm > (gmax + g_for) * (cap + mm_max))
        snap_day = str(s.get("ts"))[:10]
        break
    return {"max_gross_notional_usd": gmax, "stop_cap": cap, "mmr_max_universe_L": mm_max, "threshold_usd_from_config": thr,
            "latest_snapshot_day": snap_day, "account_buffer_exceeds_threshold_bot": flag, "account_buffer_exceeds_threshold_with_foreign": flag_f,
            "note": "flags only: whether equity minus maintenance margin (never written) covers a 10 % adverse move of 400 USD gross (and of the foreign gross too) plus maintenance"}


def build_frames() -> dict:
    mt = C.mmr_rows()
    slip = C.tier_slip_bp()
    tier_fn = _tiers_lookup()
    ws = ws16_rows(ws16_frame())
    paper = journal_rows(lambda s: s == "paper_ai")
    replay = journal_rows(lambda s: s == "replay")
    live = live_repro(mt)
    return {"mt": mt, "slip": slip, "tier_fn": tier_fn, "ws": ws, "paper": paper, "replay": replay, "live": live}


def d_liq_all(F: dict | None = None) -> dict:
    F = F or build_frames()
    mt, slip, tf = F["mt"], F["slip"], F["tier_fn"]
    res = {"id": "D-LIQ-ALL", "frozen_hashes_before": C.frozen_hashes(), "live_rb": {k: v for k, v in F["live"].items() if k != "rows"}}
    if not F["live"]["ok"]:
        res.update(result="mismatch", rate=None, rate_text="RISKIN's 14-trade D-LIQ-STOP table not reproduced", fix_class=None)
        C.save("D-LIQ-ALL.json", res)
        return res
    by = ("tier", "year", "sleeve", "side_lab", "seg")
    g10 = geom_rows(F["ws"], LIVE_L, mt, slip, tf)
    g5 = geom_rows(F["ws"], PAPER_L, mt, slip, tf)
    res["ws16_live_L"] = summarize(g10, by)
    res["ws16_paper_L5"] = summarize(g5, by)
    res["ws16_beyond_by_symbol"] = dict(Counter(x["symbol"] for x in g10 if x.get("ok") and x["beyond"]).most_common())
    res["ws16_reject_by_symbol"] = dict(Counter(x["symbol"] for x in g10 if x.get("ok") and x["reject_F"]).most_common())
    res["ws16_d_stop_pct_q"] = {f"p{q}": float(np.percentile([x["d_stop"] for x in g10 if x.get("ok")], q) * 100) for q in (50, 90, 99, 100)}
    gp5 = geom_rows(F["paper"], PAPER_L, mt, slip, tf)
    gp10 = geom_rows(F["paper"], LIVE_L, mt, slip, tf)
    res["paper_ai_L5"] = summarize(gp5, ("decision", "strategy"))
    res["paper_ai_live_L"] = summarize(gp10, ("decision", "strategy"))
    res["paper_ai_rows"] = [{k: x.get(k) for k in ("symbol", "strategy", "decision", "L", "mmr", "d_stop", "d_liq", "gap", "beyond", "thin")} for x in gp5]
    gr5 = geom_rows(F["replay"], PAPER_L, mt, slip, tf)
    gr10 = geom_rows(F["replay"], LIVE_L, mt, slip, tf)
    res["replay_n_journaled"] = len(F["replay"])
    res["replay_L5"] = summarize(gr5, ("decision", "strategy", "tier"))
    res["replay_live_L"] = summarize(gr10, ("decision", "strategy", "tier"))
    res["replay_not_ok"] = dict(Counter(x.get("why_not") for x in gr5 if not x.get("ok")))
    gl = geom_rows(F["live"]["rows"], LIVE_L, mt, slip, tf)
    res["live_14"] = summarize(gl, ("status", "tier"))
    res["live_rows"] = [{k: x.get(k) for k in ("id", "symbol", "tier", "L", "mmr", "d_stop", "d_liq", "gap", "beyond", "thin", "reject_F")} for x in gl]
    res["cross_margin_arm"] = cross_arm(mt)
    w = res["ws16_live_L"]
    any_bad = any(res[k].get("beyond", 0) + res[k].get("thin", 0) > 0 for k in ("ws16_live_L", "paper_ai_L5", "replay_L5", "live_14"))
    res.update(result="descriptive", rate=w["beyond"] / w["n"],
               rate_text=f"{w['beyond']} / {w['n']} WS16 stops beyond isolated liquidation at L = min(10, max) (thin {w['thin']}, fail-closed rejects {w['reject_F']}); "
                         f"paper AI {res['paper_ai_L5'].get('beyond', 0)} / {res['paper_ai_L5'].get('n', 0)} at 5x; replay {res['replay_L5'].get('beyond', 0)} / {res['replay_L5'].get('n', 0)} at 5x; "
                         f"live {res['live_14'].get('beyond', 0)} / {res['live_14'].get('n', 0)} at 10x",
               fix_class="user-decision" if any_bad else None)
    res["frozen_hashes_after"] = C.frozen_hashes()
    C.save("D-LIQ-ALL.json", res)
    # per-trade frame for D-LIQ-FIX (WS16 only; rates and distances, no amounts)
    pl.DataFrame([{k: x[k] for k in ("i", "symbol", "sleeve", "side", "tier", "seg", "year", "t_ms", "exit_ms", "R", "R_fund", "L", "mmr", "max_lev", "slip", "d_liq", "d_stop", "beyond", "thin", "reject_F")}
                  for x in g10 if x.get("ok")]).write_parquet(C.guard(C.OUT / "ws16_geom.parquet"))
    return res


# ================================================================================================ D-LIQ-FIX
def _rstream(df: pl.DataFrame, seg: str, keep: np.ndarray | None = None) -> np.ndarray:
    """Daily R sums booked on the exit's UTC day over every calendar day of the segment."""
    lo = int(df["exit_ms"].min()) // C.DAY
    hi = int(df["exit_ms"].max()) // C.DAY
    if seg == "IS":
        hi = min(hi, C.CUT_MS // C.DAY - 1)
    else:
        lo = max(lo, C.CUT_MS // C.DAY)
    x = np.zeros(hi - lo + 1)
    d = (df["exit_ms"].to_numpy() // C.DAY).astype(np.int64)
    r = df["R"].to_numpy()
    m = (d >= lo) & (d <= hi)
    if keep is not None:
        m &= keep
    np.add.at(x, d[m] - lo, r[m])
    return x


def sharpe(x: np.ndarray) -> float:
    sd = x.std(ddof=1) if len(x) > 2 else 0.0
    return float(x.mean() / sd * math.sqrt(365)) if sd > 0 else float("nan")


def _boot_delta(a: np.ndarray, b: np.ndarray, B: int = 2000) -> list:
    from ai_trader.research.v1ch import odds as OD

    idx = OD.path_idx(len(a), len(a), B, block=20.0, seed=C.SEED)
    d = np.array([sharpe(b[i]) - sharpe(a[i]) for i in idx])
    d = d[np.isfinite(d)]
    return [float(np.percentile(d, 5)), float(np.percentile(d, 95))] if len(d) else [None, None]


def _rule_stats(df: pl.DataFrame, refuse: np.ndarray) -> dict:
    out = {"refused": int(refuse.sum()), "share": float(refuse.mean())}
    q = df.filter(pl.Series(refuse))
    out["refused_mean_R"] = float(q["R"].mean()) if q.height else None
    out["refused_mean_R_fund"] = float(q["R_fund"].mean()) if q.height else None
    for k in ("sleeve", "tier", "side", "seg", "year"):
        out[f"by_{k}"] = {str(kk): int(v) for kk, v in Counter(np.asarray(df[k].to_list(), dtype=object)[refuse].tolist()).most_common()}
    out["sleeves"] = {}
    for sl in ("A", "B"):
        for seg in ("IS", "HO"):
            m = (df["sleeve"] == sl).to_numpy()
            sub = df.filter(pl.Series(m))
            keep = ~refuse[m]
            a = _rstream(sub, seg)
            b = _rstream(sub, seg, keep)
            segm = (sub["seg"] == seg).to_numpy()
            out["sleeves"][f"{sl}|{seg}"] = {"n": int(segm.sum()), "refused": int((~keep & segm).sum()), "mean_R_all": float(sub.filter(pl.Series(segm))["R"].mean()),
                                             "mean_R_kept": float(sub.filter(pl.Series(segm & keep))["R"].mean()) if (segm & keep).any() else None,
                                             "sharpe_all": sharpe(a), "sharpe_kept": sharpe(b), "sharpe_change": sharpe(b) - sharpe(a),
                                             "sharpe_change_90": _boot_delta(a, b) if int((~keep & segm).sum()) else [0.0, 0.0]}
    return out


def d_liq_fix() -> dict:
    df = pl.read_parquet(C.OUT / "ws16_geom.parquet")
    L = df["L"].to_numpy()
    mmr, s, ds, mx = df["mmr"].to_numpy(), df["slip"].to_numpy(), df["d_stop"].to_numpy(), df["max_lev"].to_numpy()
    refuse_F = ds + s > 1 / L - mmr
    L9 = np.minimum(9.0, mx)
    refuse_C = ds + s > 1 / L9 - mmr
    # rule R: the largest integer L' <= L with d_stop + s <= 1/L' - mmr (L' >= 1), else refused
    Lp = np.floor(1.0 / (ds + s + mmr))
    Lp = np.minimum(Lp, np.floor(L))
    refuse_R = Lp < 1
    fac = np.where(refuse_R, np.nan, L / np.maximum(Lp, 1))
    resized = (~refuse_R) & (Lp < np.floor(L))
    res = {"id": "D-LIQ-FIX", "n": df.height, "rule_F_live_L": _rule_stats(df, refuse_F), "rule_C_L9": _rule_stats(df, refuse_C),
           "rule_R_resize": {"refused": int(refuse_R.sum()), "resized": int(resized.sum()), "share_resized": float(resized.mean()),
                             "L_prime_counts": {str(int(k)): int(v) for k, v in Counter(Lp[resized].tolist()).most_common()},
                             "margin_factor_q": {f"p{q}": float(np.nanpercentile(fac[resized], q)) for q in (50, 90, 100)} if resized.any() else None,
                             "R_change": 0.0, "note": "fixed-risk sizing: R per trade is unchanged; only the initial margin rises by L / L'"},
           "margin_rate": {"buffer": float(C.risk_cfg()["live_small"]["margin_buffer"]), "required_share_of_notional_L10": 1.5 / 10, "required_share_of_notional_L9": 1.5 / 9,
                           "increase_10_to_9": 10 / 9 - 1}}
    # added after the D-LIQ-ALL run (not registered; disclosed): the live 10 % stop cap already refuses d_stop > 10 %,
    # so the fail-closed check's own bite is on trades that pass that cap
    cap10 = ds <= float(C.risk_cfg()["live_small"]["max_stop_distance_pct"]) / 100
    beyond = (ds >= 1 / L - mmr)
    res["interplay_live_stop_cap_10pct"] = {"pass_cap": int(cap10.sum()), "beyond_and_pass_cap": int((beyond & cap10).sum()),
                                            "reject_F_and_pass_cap": int((refuse_F & cap10).sum()), "reject_F_and_fail_cap": int((refuse_F & ~cap10).sum()),
                                            "refused_F_pass_cap_mean_R": float(df.filter(pl.Series(refuse_F & cap10))["R"].mean()) if (refuse_F & cap10).any() else None,
                                            "fail_cap_mean_R": float(df.filter(pl.Series(~cap10))["R"].mean()) if (~cap10).any() else None,
                                            "reject_C_and_pass_cap": int((refuse_C & cap10).sum())}
    # AI paper book (from D-LIQ-ALL's rows)
    a = C.load("D-LIQ-ALL.json")
    res["paper_ai"] = {"L5_reject_F": a["paper_ai_L5"].get("reject_F"), "live_L_reject_F": a["paper_ai_live_L"].get("reject_F"), "n": a["paper_ai_L5"].get("n")}
    f = res["rule_F_live_L"]
    res.update(result="descriptive", rate=f["share"],
               rate_text=f"{f['refused']} / {df.height} WS16 trades refused by the fail-closed check at L = min(10, max); L <= 9: {res['rule_C_L9']['refused']}; resize-L: {int(resized.sum())} re-margined, {int(refuse_R.sum())} refused",
               fix_class="user-decision" if f["refused"] else None)
    C.save("D-LIQ-FIX.json", res)
    return res


# ================================================================================================ D-MM-LIQ
def _catalog() -> dict:
    d = pl.read_parquet(ROOT / "data" / "catalog" / "bybit_instruments_2026-11-07.parquet")
    d = d.filter(pl.col("category") == "linear") if "category" in d.columns else d
    out = {}
    for r in d.select("symbol", "qtyStep", "minNotional", "maxLeverage", "lastPrice").iter_rows(named=True):
        try:
            out[r["symbol"]] = {k: float(r[k]) if r[k] not in (None, "") else None for k in ("qtyStep", "minNotional", "maxLeverage", "lastPrice")}
        except (TypeError, ValueError):
            continue
    return out


def _sym_mmr(mt: dict, cat: dict, sym: str) -> tuple:
    rows = mt.get(sym)
    if rows:
        a, m, ml, src = rows[-1]
        return m, ml, src
    c = cat.get(sym) or {}
    ml = c.get("maxLeverage")
    if ml:
        return 0.5 / ml, ml, "catalog proxy 0.5 / max leverage"
    return None, None, "unknown"


def mm_config_table(mt: dict, cat: dict) -> dict:
    out = {}
    for f in sorted(glob.glob(str(ROOT / "config" / "mm*.yaml"))):
        cfg = yaml.safe_load(Path(f).read_text(encoding="utf-8"))
        lev = float(cfg.get("leverage") or 1)
        lim_sym = cfg.get("symbol_loss_limit_usd")
        lim = float(lim_sym if lim_sym is not None else cfg.get("loss_limit_usd"))
        bias = cfg.get("bias") or {}
        rows = []
        for sym in cfg.get("symbols") or []:
            mmr, ml, src = _sym_mmr(mt, cat, sym)
            c = cat.get(sym) or {}
            lot = max((c.get("qtyStep") or 0) * (c.get("lastPrice") or 0), c.get("minNotional") or 0)
            b = bias.get(sym) or {}
            cap_l = float(b.get("max_long_usd", cfg.get("max_long_usd") or 0))
            cap_s = float(b.get("max_short_usd", cfg.get("max_short_usd") or 0))
            if mmr is None:
                rows.append({"symbol": sym, "ok": False})
                continue
            L = min(lev, ml)
            dl = C.liq_dist(L, mmr)
            sides = {}
            for nm, cap in (("long", cap_l), ("short", cap_s)):
                if cap <= 0:                      # the side is not allowed by the config / bias
                    sides[nm] = None
                    continue
                inv = cap + lot
                de = lim / inv if inv > 0 else math.inf
                sides[nm] = {"cap_plus_lot": inv, "d_exit": de, "liq_first": bool(de >= dl)}
            worst = max((v["d_exit"] for v in sides.values() if v), default=None)
            rows.append({"symbol": sym, "ok": True, "L": L, "mmr": mmr, "mmr_source": src, "d_liq": dl, "lot_usd": lot, "sides": sides,
                         "d_exit_worst": worst, "liq_first": bool(worst is not None and worst >= dl)})
        ok = [r for r in rows if r["ok"]]
        g_exit = float(cfg.get("loss_limit_usd")) / float(cfg.get("max_gross_usd") or math.inf)
        out[Path(f).stem] = {"leverage": lev, "symbol_loss_limit_usd": lim_sym, "loss_limit_usd": cfg.get("loss_limit_usd"), "n_symbols": len(rows),
                             "n_ok": len(ok), "L_range": [min(r["L"] for r in ok), max(r["L"] for r in ok)] if ok else None,
                             "d_liq_min": min(r["d_liq"] for r in ok) if ok else None, "d_liq_median": float(np.median([r["d_liq"] for r in ok])) if ok else None,
                             "d_exit_worst_median": float(np.median([r["d_exit_worst"] for r in ok if r["d_exit_worst"] is not None])) if ok else None,
                             "n_liq_first": sum(r["liq_first"] for r in ok), "share_liq_first": sum(r["liq_first"] for r in ok) / len(ok) if ok else None,
                             "global_exit_at_max_gross": g_exit, "global_exit_beyond_min_d_liq": bool(ok and g_exit >= min(r["d_liq"] for r in ok)),
                             "proxy_mmr": sum("proxy" in r["mmr_source"] for r in ok), "unknown": [r["symbol"] for r in rows if not r["ok"]],
                             "liq_first_symbols": [r["symbol"] for r in ok if r["liq_first"]], "rows": rows}
    return out


def _states(fills: list[tuple], L: float, mmr: float, limit: float) -> list[dict]:
    """fills: (ts, signed qty, price, fee) in time order -> per fill the distances (fraction of price) to the isolated
    liquidation price (from the average entry) and to the USD-loss exit price (symbol fill-ledger P&L = -limit)."""
    q = 0.0
    avg = 0.0
    realised = 0.0
    out = []
    for _ts, dq, px, fee in fills:
        realised -= fee
        if q == 0 or (q > 0) == (dq > 0):
            avg = (avg * abs(q) + px * abs(dq)) / (abs(q) + abs(dq)) if (abs(q) + abs(dq)) > 0 else px
            q += dq
        else:
            close = min(abs(dq), abs(q))
            realised += close * (px - avg) * (1 if q > 0 else -1)
            rem = abs(dq) - close
            q += dq
            if abs(q) < 1e-12:
                q, avg = 0.0, 0.0
            elif rem > 1e-12:
                avg = px
        if abs(q) < 1e-12:
            continue
        pnl = realised + q * (px - avg)
        if q > 0:
            liq = avg * (1 - 1 / L + mmr)
            d_l = (px - liq) / px
        else:
            liq = avg * (1 + 1 / L - mmr)
            d_l = (liq - px) / px
        d_e = max(limit + pnl, 0.0) / (abs(q) * px)
        out.append({"d_liq": d_l, "d_exit": d_e, "liq_closer": bool(d_l < d_e), "inv_usd_bucket": "<=15" if abs(q) * px <= 15 else "15-50" if abs(q) * px <= 50 else ">50"})
        if limit + pnl <= 0:           # the USD-loss exit has fired: the bot flattens and stops quoting the symbol
            break
    return out


def mm_run_states(mt: dict, cat: dict) -> dict:
    per_run, allst = {}, []
    for f in sorted(glob.glob(str(ROOT / "data" / "mm" / "*" / "executions.json"))):
        run = Path(f).parent.name
        sp = Path(f).parent / "summary.json"
        if not sp.is_file():
            continue
        cfg = (json.loads(sp.read_text(encoding="utf-8")) or {}).get("config") or {}
        try:
            ex = json.loads(Path(f).read_text(encoding="utf-8"))
        except ValueError:
            continue
        lev = float(cfg.get("leverage") or 1)
        lim_sym = cfg.get("symbol_loss_limit_usd")
        lim = float(lim_sym if lim_sym is not None else (cfg.get("loss_limit_usd") or 0))
        by = defaultdict(list)
        for e in ex if isinstance(ex, list) else []:
            if e.get("execType", "Trade") != "Trade":
                continue
            try:
                qv = float(e["execQty"]) * (1 if e["side"] == "Buy" else -1)
                by[e["symbol"]].append((int(e["execTime"]), qv, float(e["execPrice"]), float(e.get("execFee") or 0)))
            except (KeyError, ValueError, TypeError):
                continue
        st_run = []
        for sym, fl in by.items():
            mmr, ml, _src = _sym_mmr(mt, cat, sym)
            if mmr is None:
                continue
            fl.sort()
            st_run += _states(fl, min(lev, ml), mmr, lim)
        if not st_run:
            continue
        per_run[run] = {"env": run.split("-")[0], "leverage": lev, "limit": lim, "states": len(st_run), "liq_closer": sum(s["liq_closer"] for s in st_run)}
        allst += [(lev, s) for s in st_run]
    by_lev = {}
    for lev in sorted({x[0] for x in allst}):
        ss = [s for lv, s in allst if lv == lev]
        by_lev[str(lev)] = {"states": len(ss), "liq_closer": sum(s["liq_closer"] for s in ss), "share": sum(s["liq_closer"] for s in ss) / len(ss),
                            "runs": sum(1 for v in per_run.values() if v["leverage"] == lev),
                            "runs_any_liq_closer": sum(1 for v in per_run.values() if v["leverage"] == lev and v["liq_closer"]),
                            "d_liq_q": {f"p{q}": float(np.percentile([s["d_liq"] for s in ss], q)) for q in (5, 50)},
                            "d_exit_q": {f"p{q}": float(np.percentile([s["d_exit"] for s in ss], q)) for q in (50, 95)},
                            "by_inv_bucket": _buckets(ss)}
    return {"per_run": per_run, "by_leverage": by_lev, "states": len(allst)}


def _buckets(ss: list[dict]) -> dict:
    out = {}
    for b in ("<=15", "15-50", ">50"):
        x = [s for s in ss if s["inv_usd_bucket"] == b]
        out[b] = {"states": len(x), "liq_closer": sum(s["liq_closer"] for s in x)}
    return out


def mm_replay_states(mt: dict, cat: dict) -> dict:
    out = {}
    for L in (20.0, 10.0):
        ss = []
        for f in sorted(glob.glob(str(C.R / "mm_replay" / "days" / "*" / "*" / "fills.jsonl.gz"))):
            sym = Path(f).parent.parent.name
            mmr, ml, _src = _sym_mmr(mt, cat, sym)
            if mmr is None:
                continue
            byv = defaultdict(list)
            with gzip.open(f, "rt", encoding="utf-8") as g:
                for line in g:
                    r = json.loads(line)
                    qv = float(r["qty"]) * (1 if r["side"] == "Buy" else -1)
                    byv[r.get("variant")].append((int(r["ts"]), qv, float(r["price"]), float(r.get("fee") or 0)))
            for fl in byv.values():
                fl.sort()
                ss += _states(fl, min(L, ml), mmr, 1.5)
        out[str(L)] = {"states": len(ss), "liq_closer": sum(s["liq_closer"] for s in ss), "share": (sum(s["liq_closer"] for s in ss) / len(ss)) if ss else None,
                       "d_liq_q": {f"p{q}": float(np.percentile([s["d_liq"] for s in ss], q)) for q in (5, 50)} if ss else None,
                       "d_exit_q": {f"p{q}": float(np.percentile([s["d_exit"] for s in ss], q)) for q in (50, 95)} if ss else None,
                       "by_inv_bucket": _buckets(ss)}
    return out


def d_mm_liq() -> dict:
    mt = C.mmr_rows()
    cat = _catalog()
    tab = mm_config_table(mt, cat)
    runs = mm_run_states(mt, cat)
    rep = mm_replay_states(mt, cat)
    pairs = [(k, r) for k, v in tab.items() if v["leverage"] >= 10 for r in v["rows"] if r["ok"]]
    nf = sum(r["liq_first"] for _k, r in pairs)
    res = {"id": "D-MM-LIQ", "configs": tab, "runs": runs, "mm_replay_what_if": rep, "result": "descriptive", "rate": nf / len(pairs) if pairs else None,
           "rate_text": f"{nf} / {len(pairs)} symbol-config pairs of the 20x / 10x configs where the per-symbol USD-loss exit at the inventory cap lies at or beyond isolated liquidation",
           "fix_class": "user-decision" if nf else None}
    C.save("D-MM-LIQ.json", res)
    return res


# ================================================================================================ post hoc (not registered)
def d_liq_mae_posthoc() -> dict:
    """POST HOC diagnostic (added after reading D-LIQ-ALL; not registered, no verdict depends on it): for the WS16 trades
    whose stop sits beyond (or thinly inside) the isolated liquidation at L = min(10, max), the 1h last-price adverse
    excursion between entry and exit (lake bars, Lake.read_asof at pktaud's AS_OF; a proxy for the mark-price path).
    A trade is 'liquidated first' if the excursion reaches d_liq before the exit. Liquidated R = -(1/L) / den_frac (the
    whole isolated margin), against the realised R."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.pktaud import common as PC

    df = pl.read_parquet(C.OUT / "ws16_geom.parquet").filter(pl.col("reject_F"))
    full = pl.read_parquet(C.R / "v1ccost" / "er_fund.parquet").with_columns(pl.int_range(0, 4941).alias("i")).select("i", "entry", "stop", "exit")
    df = df.join(full, on="i", how="left")
    rows = []
    for sym in sorted(df["symbol"].unique().to_list()):
        p = TS._path_from_bars(TS._lake().bars(sym, "1h", PC.AS_OF))
        for r in df.filter(pl.col("symbol") == sym).iter_rows(named=True):
            a = np.searchsorted(p["ts"], r["t_ms"], "left")
            b = np.searchsorted(p["ts"], r["exit_ms"], "left")
            if b <= a:
                rows.append({**r, "mae": None})
                continue
            e = r["entry"]
            mae = (e - p["l"][a:b].min()) / e if r["side"] > 0 else (p["h"][a:b].max() - e) / e
            den = (abs(e - r["stop"]) + e * 10.8e-4) / e
            rows.append({**r, "mae": float(mae), "liq_first": bool(mae >= r["d_liq"]), "R_liq": float(-(1 / r["L"]) / den)})
    ok = [r for r in rows if r.get("mae") is not None]
    liq = [r for r in ok if r["liq_first"]]
    res = {"id": "D-LIQ-ALL post hoc MAE", "posthoc": True, "n_reject_F": df.height, "n_with_path": len(ok), "liquidated_first": len(liq),
           "beyond_liquidated_first": sum(1 for r in liq if r["beyond"]), "thin_liquidated_first": sum(1 for r in liq if r["thin"]),
           "mean_R_realised_liquidated": float(np.mean([r["R"] for r in liq])) if liq else None,
           "mean_R_if_liquidated": float(np.mean([r["R_liq"] for r in liq])) if liq else None,
           "liquidated_that_were_winners": sum(1 for r in liq if r["R"] > 0), "sum_R_change": float(sum(r["R_liq"] - r["R"] for r in liq)),
           "sum_R_all_4941": float(full.height and pl.read_parquet(C.R / "v1ccost" / "er_fund.parquet")["R"].sum()),
           "by_seg": dict(Counter(r["seg"] for r in liq)), "by_sleeve": dict(Counter(r["sleeve"] for r in liq))}
    res["mean_R_change_per_trade_all_4941"] = res["sum_R_change"] / 4941
    C.save("D-LIQ-ALL_posthoc_mae.json", res)
    return res


def main(argv: list[str]) -> None:
    what = argv or ["all", "fix", "mm"]
    if "all" in what:
        r = d_liq_all()
        C.log("D-LIQ-ALL", r.get("result"), r.get("rate_text"))
    if "fix" in what:
        r = d_liq_fix()
        C.log("D-LIQ-FIX", r.get("result"), r.get("rate_text"))
    if "mm" in what:
        r = d_mm_liq()
        C.log("D-MM-LIQ", r.get("result"), r.get("rate_text"))
    if "mae" in what:
        r = d_liq_mae_posthoc()
        C.log("post hoc MAE", {k: v for k, v in r.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    main(sys.argv[1:])
