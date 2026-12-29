"""PKTAUD premise step D-PKTAUD-P (charter v3 PS-1): comparators reproduced from live code, the tier proxy, mechanics and
unit counts after exclusions, metric sanity on synthetic extremes, and pilot SEs. Counts and mechanics only: no AUD-ER-MEAS
Delta, no AUD-PAPERFILL cost and no D-check outcome is computed here.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 \
        --name pktaud_premise -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.pktaud.premise

Needs data/research/pktaud/er_trades.parquet, er_pilot.parquet (ermeas trades) and pf_units_list.parquet (paperfill units).
Writes data/research/pktaud/premise.json (all_pass gates every later run: RB-1).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import polars as pl

from ai_trader.research.pktaud import common as C
from ai_trader.research.pktaud import packets as P


def lineno(rel: str, needle: str) -> int | None:
    import subprocess

    txt = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    for i, ln in enumerate(txt.splitlines(), 1):
        if needle in ln:
            return i
    return None


# ============================================================================ (a) comparators
def comparators() -> dict:
    from ai_trader.agent import decision as D
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.core.config import load

    r = load().risk
    k = r["costs"]
    cfg = {"taker": k["taker_bps"], "maker": k["maker_bps"], "slip": k["slippage_bps"], "peg_slip": r["paper_entry"]["slip_bps"]}
    tiers = {t["name"]: (t.get("max_rank"), t["min_turnover_usd"], t["notional_cap_usd"]) for t in r["live_small"]["tiers"]}
    out = {"config": cfg, "config_ok": cfg == C.ENGINE, "prior_net_r": TS.PRIOR_NET_R, "live_min": r["live_small"]["min_net_expected_r"],
           "paper_gate": r.get("min_net_expected_r_paper"), "tiers": tiers,
           "tiers_ok": all(tiers[n][:2] == (mr, tv) and tiers[n][2] == C.LIVE_CAPS[n] for n, mr, tv in C.TIER_RULES),
           "risk_to_stop": r["live_small"]["risk_to_stop_usd"], "max_loss": r["live_small"]["max_loss_per_trade_usd"],
           "max_packet_rules": D.MAX_PACKET_RULES,
           "lines": {"decision.py packet_rules asset_class": lineno("src/ai_trader/agent/decision.py", '"asset_class": "crypto", "weekday"'),
                     "decision.py cut": lineno("src/ai_trader/agent/decision.py", "keep = [by[x] for x in ids[:k]]"),
                     "playbook.py cells": lineno("src/ai_trader/research/playbook.py", 'cells = set(re.findall(r"\\bR([1-9])\\b", w))'),
                     "trend_sleeves.py PRIOR_NET_R": lineno("src/ai_trader/agent/trend_sleeves.py", "PRIOR_NET_R = 0.10"),
                     "trend_sleeves.py net_r": lineno("src/ai_trader/agent/trend_sleeves.py", "def net_r("),
                     "session.py net_er": lineno("src/ai_trader/agent/session.py", "def net_er("),
                     "paper.rs peg fill": lineno("crates/at-exec/src/paper.rs", "let px = open * (1.0 + s * slip / 1e4);"),
                     "live.rs max_loss_usd": lineno("crates/at-risk/src/live.rs", "pub fn max_loss_usd("),
                     "live.rs qty": lineno("crates/at-risk/src/live.rs", "let mut qty = round_to_step((cfg.risk_to_stop_usd / plan_unit).min(cap / entry)")}}
    out["values_ok"] = (out["prior_net_r"] == C.PRIOR_NET_R and out["live_min"] == C.LIVE_MIN_NET_ER and out["max_packet_rules"] == 8
                        and out["risk_to_stop"] == C.RISK_TO_STOP_USD and out["max_loss"] == C.MAX_LOSS_USD)
    # r_engine == the live trend_sleeves.net_r on random inputs
    rng = np.random.default_rng(C.SEED)
    diffs = []
    for _ in range(2000):
        side = int(rng.choice([-1, 1]))
        e = float(rng.uniform(0.01, 100000))
        st = e * math.exp(-side * rng.uniform(0.005, 0.2))
        x = e * math.exp(rng.normal(0, 0.1))
        diffs.append(abs(C.r_engine(side, e, st, x) - TS.net_r(side, e, st, x, "peg")))
    out["r_engine_max_diff"] = float(max(diffs))
    out["r_engine_ok"] = out["r_engine_max_diff"] < 1e-12
    return out


def net_er_repro() -> dict:
    """session.net_er on the 3 journaled bracket paper intents = the intent's net_er_r = the candidate row's net_er."""
    from ai_trader.agent.session import net_er

    rows = []
    for f in sorted((C.ROOT / "data" / "exec" / "paper_book" / "intents").glob("*.jsonl")):
        for ln in f.read_text(encoding="utf-8").splitlines():
            x = json.loads(ln)
            if not (x.get("targets") and x.get("p_tp") is not None):
                continue
            sid = f.stem
            cs = json.loads((C.SESS / sid / "candidates.json").read_text(encoding="utf-8"))
            cand = next((c for c in cs if c["symbol"] == x["symbol"] and c.get("take_profit") is not None and abs(c["stop"] - x["stop"]) < 1e-9 * max(1, x["stop"])), None)
            et = "pegged_limit" if (x["entry"].get("peg") == "touch") else x["entry"]["type"]
            c = SimpleNamespace(take_profit=x["targets"][0], expected_r=None, entry_type=et, entry=x["entry"]["price"], stop=x["stop"], p_quant=x["p_tp"])
            mine = float(net_er(c))
            rows.append({"session": sid, "symbol": x["symbol"], "strategy": x["strategy"], "mine": mine, "intent_net_er_r": x["net_er_r"],
                         "candidate_net_er": cand["net_er"] if cand else None, "match_intent": abs(mine - x["net_er_r"]) < 1e-9,
                         "match_candidate": cand is not None and abs(mine - cand["net_er"]) < 1e-9})
    return {"rows": rows, "n": len(rows), "pass": len(rows) >= 3 and all(r["match_intent"] and r["match_candidate"] for r in rows)}


def stream_repro() -> dict:
    """trend_sleeves.stream on packet S20261229-0809 = the packet's monitor line (RULELIVE reproduced it exactly)."""
    from ai_trader.agent import trend_sleeves as TS

    sid = "S20261229-0809"
    sj = json.loads((C.SESS / sid / "session.json").read_text(encoding="utf-8"))
    as_of = datetime.fromisoformat(sj["as_of"].replace("Z", "+00:00"))
    st = TS.stream(as_of)
    got = {k: {"closed": len(v["closed"]), "mean": float(np.mean([t["R"] for t in v["closed"]])) if v["closed"] else None} for k, v in st.items()}
    pub = {"trend_zoo_ew": {"closed": 8, "mean": -1.000}, "trend_tsmom30": {"closed": 7, "mean": -0.605}}
    ok = all(got[k]["closed"] == pub[k]["closed"] and abs(got[k]["mean"] - pub[k]["mean"]) < 0.0006 for k in pub)
    TS._SIG.clear()
    TS._PATH.clear()
    return {"session": sid, "mine": got, "packet": pub, "pass": ok}


def packet_repro() -> dict:
    """decision.packet_rules rebuilt on real sessions with the rules.yaml matched by the session's rules_hash equals the
    PACKET.md rules section line for line. Sessions: the first, middle and last compact-3 sessions with candidates, plus
    every session prepared on origin's current rules (if any)."""
    vers = P.rules_versions()
    S = [P.read_session(d) for d in P.session_dirs()]
    S = [s for s in S if s["cands"] and s["rule_lines"] and not s["pipeline_test"] and s["packet_version"] == "compact-3"]
    cur = vers
    import subprocess

    head = subprocess.run(["git", "log", "-1", "--format=%H", "origin/main", "--", "research/rules.yaml"], cwd=C.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    cur_hash = next((h for h, r in cur.items() if r == head), None)
    pick = [S[0], S[len(S) // 2], S[-1]] if len(S) >= 3 else S
    pick += [s for s in S if s["rules_hash"] == cur_hash and s not in pick]
    rows = []
    for s in pick:
        rev = vers.get(s["rules_hash"])
        if rev is None:
            rows.append({"session": s["session"], "rules_hash": s["rules_hash"], "rev": None, "match": False, "why": "rules_hash not found in git history"})
            continue
        with P.rules_at(rev):
            got = P.rebuild(s)
        rows.append({"session": s["session"], "rules_hash": s["rules_hash"], "rev": rev[:7], "n_lines": len(got), "match": got == s["rule_lines"],
                     "ids": P.rule_ids(got), "packet_ids": s["packet_rules"]})
    hashes = {}
    for s in S:
        hashes[s["rules_hash"]] = hashes.get(s["rules_hash"], 0) + 1
    return {"rows": rows, "pass": len(rows) >= 3 and all(r["match"] for r in rows), "n_sessions_eligible": len(S),
            "sessions_by_rules_hash": hashes, "hash_found": {h: (h in vers) for h in hashes}, "current_rules_hash": cur_hash, "current_rules_rev": head[:7],
            "sessions_on_current_rules": sum(1 for s in S if s["rules_hash"] == cur_hash)}


# ============================================================================ (b) proxy: the historical tier
def tier_proxy() -> dict:
    """The lake-1d turnover-rank tier (AUD-ER-MEAS) against COSTAUD's turnover-table tier on the 23 universe-L coins,
    UTC days 2026-11-08 .. 12-28 (both previous-day based)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.pktaud.ermeas import daily_tiers

    a = daily_tiers().filter(pl.col("symbol").is_in(list(TS.UNIVERSE_L)))
    a = a.with_columns(pl.Series("t_lake", [C.tier_from(r, t) for r, t in zip(a["rank"].to_list(), a["turnover"].to_list(), strict=True)], dtype=pl.String))
    tv = pl.read_parquet(C.ROOT / "data" / "research" / "costaud" / "turnover.parquet").select("symbol", "day", "rank", "turnover_ok")
    tv = tv.with_columns((pl.col("day").str.to_date().cast(pl.Datetime("ms")).dt.epoch("ms") // C.DAY + 1).alias("dnext"))
    tv = tv.with_columns(pl.Series("t_ca", [C.tier_from(r, t) for r, t in zip(tv["rank"].to_list(), tv["turnover_ok"].to_list(), strict=True)], dtype=pl.String))
    j = a.join(tv.select("symbol", "dnext", "t_ca"), left_on=["symbol", "day"], right_on=["symbol", "dnext"], how="inner").filter(pl.col("t_ca").is_not_null())
    agree = float((j["t_lake"].fill_null("none") == j["t_ca"]).mean()) if j.height else None
    conf = {f"{x}|{y}": int(n) for x, y, n in j.group_by(["t_lake", "t_ca"]).len().iter_rows()}
    return {"n_symbol_days": int(j.height), "agreement": agree, "confusion_lake_vs_costaud": conf, "pass": agree is not None and agree >= 0.5,
            "note": "the lake ranks only its 92 symbols (about 20 before 2024), so history leans liquid / mid; reported, the decision rule is fixed (see block)"}


# ============================================================================ (c) mechanics and counts
def counts() -> dict:
    d = pl.read_parquet(C.OUT / "er_trades.parquet")
    er = {"n_trades": int(d.height), "symbols": int(d["symbol"].n_unique()),
          "by_spec_seg": {f"{s}|{g}": int(d.filter((pl.col("spec") == s) & (pl.col("seg") == g)).height) for s in ("A", "B") for g in ("IS", "HO")},
          "weeks_by_seg": {g: int(d.filter(pl.col("seg") == g)["week"].n_unique()) for g in ("IS", "HO")},
          "tier_raw": {str(k): int(v) for k, v in d.group_by("tier_raw").len().iter_rows()},
          "by_exit": {str(k): int(v) for k, v in d.group_by("why").len().iter_rows()},
          "overrides": int(d["override"].is_not_null().sum()),
          "first_entry": C.iso(int(d["entry_ms"].min())), "last_exit": C.iso(int(d["exit_ms"].max())),
          "stop_distance_bp": {"median": float(np.median(np.abs(np.log(d["stop"].to_numpy() / d["entry"].to_numpy())) * 1e4)),
                               "p10": float(np.percentile(np.abs(np.log(d["stop"].to_numpy() / d["entry"].to_numpy())) * 1e4, 10))}}
    from ai_trader.research.pktaud.paperfill import units

    pf = units()
    # D-check populations (no outcome)
    S = [P.read_session(dd) for dd in P.session_dirs()]
    multi = sum(1 for s in S if len({c["symbol"] for c in s["cands"]}) > 1)
    nc = sum(1 for s in S if s["cands"])
    live = json.loads((C.ROOT / "data" / "live" / "state.json").read_text(encoding="utf-8"))
    filled = [t for t in live["trades"] if (t.get("filled_qty") or 0) > 0]
    brackets_c = sum(1 for s in S for c in s["cands"] if c.get("take_profit") is not None)
    brackets_l = 0
    for f in sorted((C.ROOT / "data" / "live" / "intents").glob("*.json")):
        x = json.loads(f.read_text(encoding="utf-8"))
        if x.get("targets") and x.get("p_tp") is not None and "template" not in f.stem:
            brackets_l += 1
    dck = {"sessions_on_disk": len(list(C.SESS.iterdir())), "sessions_with_session_json": len(S), "sessions_with_candidates": nc,
           "sessions_with_more_than_one_candidate_symbol": multi, "candidate_rows": sum(len(s["cands"]) for s in S),
           "asset_class_values": sorted({str(c.get("asset_class")) for s in S for c in s["cands"]}),
           "live_trades": len(live["trades"]), "live_trades_filled": len(filled), "live_tiers": sorted({str(t.get("tier")) for t in filled}),
           "bracket_candidate_rows": brackets_c, "bracket_live_intents": brackets_l}
    return {"er": er, "pf": pf, "dchecks": dck}


# ============================================================================ (d) metric sanity
def sanity() -> dict:
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(50), 20)
    z = C.tost(rng.normal(0, 0.001, 1000), g, C.ER_MARGIN)                 # true 0: passes
    f = C.tost(0.05 + rng.normal(0, 0.001, 1000), g, C.ER_MARGIN)          # true 0.05: fails
    e = C.tost(np.array([]), np.array([]), C.ER_MARGIN)                     # empty: no crash
    o = C.one_sided_gt(np.full(100, 3.0), np.repeat(np.arange(10), 10), 0.5)  # constant: p at the floor, analytic 0
    one = C.cluster_boot_means(np.ones(5), np.zeros(5), reps=10)            # one cluster
    rm = C.r_measured(1, 100.0, 99.99, 100.0, "stop", "mid")                 # near-zero stop distance: finite
    checks = {"tost_zero_passes": bool(z["pass"]), "tost_far_fails": bool(f["fail"] and not f["pass"]), "tost_empty_ok": e["n"] == 0,
              "gt_floor": abs(o["p_gt"] - 1 / 2001) < 1e-12, "gt_analytic_zero_se": o["p_gt_analytic"] == 0.0,
              "one_cluster_ok": bool(np.all(one == 1.0)), "near_zero_stop_finite": bool(np.isfinite(rm)),
              "tier_none": C.tier_from(float("nan"), 1e9) is None, "tier_liquid": C.tier_from(3, 2e8) == "liquid", "tier_mid": C.tier_from(30, 5e7) == "mid",
              "tier_illiquid": C.tier_from(80, 5e6) == "illiquid", "tier_below": C.tier_from(80, 1e6) is None}
    return {"checks": checks, "pass": all(checks.values())}


# ============================================================================ (e) pilots
def pilots(n_by_part: dict) -> dict:
    from ai_trader.research.pktaud.ermeas import price

    out = {}
    d = price(pl.read_parquet(C.OUT / "er_pilot.parquet"))
    pe = {}
    for s in ("A", "B"):
        x = d.filter(pl.col("spec") == s)
        c = C.cr1_mean(x["delta"].to_numpy(), x["week"].to_numpy())
        pe[s] = {"n": c["n"], "G": c["G"], "se_cr1": c["se"], "mean_delta": c["mean"], "mde": 2.49 * c["se"] if c["se"] else None,
                 "symbols": sorted(x["symbol"].unique().to_list())}
    out["er_pilot"] = pe
    # AUD-PAPERFILL: (i) peg cost SE from COSTAUD's published 4h-close peg rows (peg4h) on the unit symbols; (ii) the staleness
    # SE from October 2026 1h returns (before the c3 window) at the session slots, clustered by day
    import glob
    from pathlib import Path

    syms = C.load("pf_premise_symbols.json") if (C.OUT / "pf_premise_symbols.json").exists() else None
    u = pl.read_parquet(C.OUT / "pf_units_list.parquet")
    syms = sorted(u["symbol"].unique().to_list())
    rows = []
    for f in glob.glob(str(C.ROOT / "data" / "research" / "costaud" / "meas" / "full" / "peg4h" / "*.parquet")):
        if Path(f).stem in syms:
            p = pl.read_parquet(f, columns=["t", "side", "cost"]).filter(pl.col("cost").is_not_nan() & pl.col("cost").is_not_null())
            rows.append(p.with_columns(pl.lit(Path(f).stem).alias("symbol")))
    pg = pl.concat(rows) if rows else pl.DataFrame()
    ppf = {}
    if pg.height:
        pg = pg.with_columns((pl.col("t") // C.DAY).alias("day"), pl.when(pl.col("t") < C.ms(C.MONTH_SPLIT)).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))
        for part in ("A", "B"):
            x = pg.filter(pl.col("part") == part)
            c = C.cr1_mean(x["cost"].to_numpy(), x["day"].to_numpy())
            scale = math.sqrt(max(c["n"], 1) / max(n_by_part.get(part, 1), 1))     # SE at the unit count (iid within day scaling, rough)
            ppf[part] = {"n_peg4h": c["n"], "G": c["G"], "se_cr1": c["se"], "se_at_units": c["se"] * scale if c["se"] else None,
                         "mde_paperslip": 2.49 * c["se"] * scale if c["se"] else None}
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", C.AS_OF, symbols=syms, start=datetime(2026, 10, 1, tzinfo=UTC),
                         filters={"venue": "bybit", "price_type": "last", "freq": "1h"}).select("symbol", "event_ts", "open", "close")
    b = b.filter(pl.col("event_ts") < datetime(2026, 11, 1, tzinfo=UTC)).sort(["symbol", "event_ts"])
    b = b.with_columns((pl.col("close") / pl.col("open")).log().alias("r1h"), pl.col("event_ts").dt.hour().alias("h"), (pl.col("event_ts").dt.epoch("ms") // C.DAY).alias("day"))
    b = b.filter(pl.col("h") % 4 == 0)            # the hour after each 4h close (the session slot's paper-fill hour)
    r = b["r1h"].to_numpy() * 1e4 * math.sqrt(50.7 / 60)
    c = C.cr1_mean(r, b["day"].to_numpy())
    per_unit_sd = float(np.std(r))
    stale = {"october_1h_rows": int(b.height), "per_unit_sd_bp": per_unit_sd, "se_cr1_october": c["se"],
             "se_at_units": {p: c["se"] * math.sqrt(c["n"] / max(n_by_part.get(p, 1), 1)) for p in ("A", "B")}}
    stale["mde_paperfill"] = {p: 2.49 * stale["se_at_units"][p] for p in ("A", "B")}
    out["pf_pilot"] = {"peg_cost": ppf, "staleness": stale}
    return out


def run() -> dict:
    out: dict = {"as_of": C.AS_OF.isoformat(), "version": C.VERSION}
    out["comparators"] = comparators()
    C.log("comparators", out["comparators"]["config_ok"], out["comparators"]["r_engine_ok"])
    out["net_er"] = net_er_repro()
    C.log("net_er", out["net_er"]["pass"])
    out["packets"] = packet_repro()
    C.log("packets", out["packets"]["pass"])
    out["stream"] = stream_repro()
    C.log("stream", out["stream"]["pass"])
    out["tier_proxy"] = tier_proxy()
    C.log("tier_proxy", out["tier_proxy"]["agreement"])
    out["counts"] = counts()
    out["sanity"] = sanity()
    n_by_part = {p: v for p, v in out["counts"]["pf"]["by_part"].items()}
    out["pilots"] = pilots(n_by_part)
    gating = {"config": out["comparators"]["config_ok"] and out["comparators"]["values_ok"] and out["comparators"]["tiers_ok"],
              "r_engine": out["comparators"]["r_engine_ok"], "net_er": out["net_er"]["pass"], "packets": out["packets"]["pass"],
              "stream": out["stream"]["pass"], "sanity": out["sanity"]["pass"]}
    out["gating"] = gating
    out["all_pass"] = all(gating.values())
    C.save("premise.json", out)
    return out


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({k: r[k] for k in ("gating", "all_pass")}), indent=1))
