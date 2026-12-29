"""D-COSTSESS-P (charter v3 PS-1 / RB-1): reproductions, comparators, posting times, session definitions, counts, metric
sanity and power, before the COSTSESS registration. No statistic on a COSTSESS target: no cross-session rank, no off-close peg
fill or cost.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name costsess --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costsess.premise all

Writes data/research/costsess/premise.json (all_pass gates every test run: common.gate).
"""

from __future__ import annotations

import gc
import json
import math
import re
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl
import yaml

from ai_trader.research.costaud import common as CA
from ai_trader.research.costsess import common as C
from ai_trader.research.costsess import pegt as PG
from ai_trader.research.costsess import sess as SS

TOL = 1e-9


def _close(a, b, tol=TOL) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


# ============================================================================ (a) comparators
def comparators() -> dict:
    fees = yaml.safe_load((C.ROOT / "config" / "fees.yaml").read_text(encoding="utf-8"))
    risk = yaml.safe_load((C.ROOT / "config" / "risk.yaml").read_text(encoding="utf-8"))
    fees_rs = (C.ROOT / "crates" / "at-risk" / "src" / "fees.rs").read_text(encoding="utf-8").splitlines()
    ts = (C.ROOT / "src" / "ai_trader" / "agent" / "trend_sleeves.py").read_text(encoding="utf-8").splitlines()
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.agent.decision import SLOT_HOURS

    seg = "\n".join(fees_rs[85:105])
    pk = json.loads((C.ROOT / "data" / "research" / "dchk5" / "D-PKT-2.json").read_text(encoding="utf-8"))
    from ai_trader.research.dchk5 import pkt as DP

    today = DP.d_pkt_2(DP.sessions())
    le = risk.get("live_small", {}).get("entry", {})
    pe = risk.get("paper_entry", {})
    out = {
        "fees_symbols": fees.get("symbols"),
        "fees_symbols_empty": not fees.get("symbols"),
        "fees_rs_90_105_mentions_session": bool(re.search(r"session", seg, re.I)),
        "fees_rs_90_105": seg,
        "live_small_entry": le, "paper_entry": pe,
        "peg_window_min_live": le.get("window_min"), "peg_slip_live": le.get("slip_bps"),
        "trend_sleeves_peg_window_min": TS.PEG_WINDOW_MIN, "trend_sleeves_peg_through_bps": TS.PEG_THROUGH_BPS,
        "trend_sleeves_394_395": ts[393:395], "universe_l": list(TS.UNIVERSE_L), "slot_hours": list(SLOT_HOURS),
        "d_pkt_2_saved_recorded_slot_hours": pk.get("recorded_slot_hours"),
        "d_pkt_2_today_recorded_slot_hours": today.get("recorded_slot_hours"),
        "d_pkt_2_saved_total_sessions": int(sum(pk.get("recorded_slot_hours", {}).values())),
    }
    out["pass"] = bool(out["fees_symbols_empty"] and not out["fees_rs_90_105_mentions_session"] and out["peg_window_min_live"] == 15
                       and abs(float(out["peg_slip_live"]) - 1.3) < 1e-12 and TS.PEG_WINDOW_MIN == 15.0 and len(TS.UNIVERSE_L) == 23
                       and "PEG_WINDOW_MIN" in " ".join(out["trend_sleeves_394_395"]))
    return out


# ============================================================================ (b) RB-1 reproductions
def repro_costaud(T: pl.DataFrame) -> dict:
    """COSTAUD's taker, peg and TradFi tables re-read: row counts, means, medians against its stats_results.json."""
    ref = json.loads((C.COSTAUD_OUT / "stats_results.json").read_text(encoding="utf-8"))
    cr = T.filter((pl.col("cls") == "crypto") & pl.col("slip").is_not_nan())
    items = {}
    for code, name in enumerate(CA.TIER_NAMES):
        g = cr.filter(pl.col("tier") == code)
        r = ref["H-AUD-SLIPT"]["desc"][name]
        got = {"n": g.height, "mean": float(g["slip"].mean()), "median": float(g["slip"].median())}
        items[f"taker_{name}"] = {"got": got, "ref": {k: r[k] for k in ("n", "mean", "median")},
                                  "ok": got["n"] == r["n"] and _close(got["mean"], r["mean"]) and _close(got["median"], r["median"])}
    P = pl.concat([pl.read_parquet(f) for f in sorted((CA.MEAS / "full" / "peg").glob("*.parquet"))], how="diagonal_relaxed")
    P = P.join(T.select("symbol", "i", "tier", "cls"), on=["symbol", "i"], how="left")
    pc = P.filter((pl.col("cls") == "crypto") & pl.col("cost").is_not_nan())
    for code, name in enumerate(CA.TIER_NAMES):
        g = pc.filter(pl.col("tier") == code)
        r = ref["H-AUD-SLIPT-P"]["desc"][name]
        got = {"n": g.height, "mean_cost": float(g["cost"].mean()), "fill_15m": float(g["filled"].mean()), "median_cost": float(g["cost"].median())}
        items[f"peg_{name}"] = {"got": got, "ref": {k: r[k] for k in ("n", "mean_cost", "fill_15m")},
                                "ok": got["n"] == r["n"] and _close(got["mean_cost"], r["mean_cost"]) and _close(got["fill_15m"], r["fill_15m"])}
    del P, pc
    gc.collect()
    tf = T.filter((pl.col("cls") == "tradfi") & pl.col("slip").is_not_nan())
    s4 = C.tf_session(tf["t"].to_numpy())
    tf = tf.with_columns(pl.Series("session", s4.astype(str)))
    for s in ("us_cash", "extended", "closed_weekday", "weekend"):
        g = tf.filter(pl.col("session") == s)
        r = ref["H-AUD-TFSLIP"]["desc"][s]
        got = {"n": g.height, "symbols": g["symbol"].n_unique(), "mean": float(g["slip"].mean()), "median": float(g["slip"].median())}
        items[f"tf_{s}"] = {"got": got, "ref": {k: r[k] for k in ("n", "symbols", "mean", "median")},
                            "ok": got["n"] == r["n"] and got["symbols"] == r["symbols"] and _close(got["mean"], r["mean"]) and _close(got["median"], r["median"])}
    from ai_trader.research.costaud import stats as CS

    tp = CS.trtpeg()["spearman"]
    r = ref["H-TRT-PEG"]["spearman"]
    items["h_trt_peg"] = {"got": {"n": tp["n"], "rho": tp["rho"], "p10": tp["p10"]}, "ref": {"n": r["n"], "rho": r["rho"], "p10": r["p10"]},
                          "ok": tp["n"] == r["n"] and _close(tp["rho"], r["rho"]) and abs(tp["p10"] - r["p10"]) <= 0.01,
                          "note": "rho exact; p10 within 0.01 (Monte Carlo: costaud.stats.trtpeg's unsorted join changes which rows each draw picks)"}
    return {"items": items, "pass": all(v["ok"] for v in items.values())}


def repro_costtrt(T: pl.DataFrame) -> dict:
    """COSTTRT's unit tables rebuilt from COSTAUD's files (rows, keys, sums) and its H-TRT-TAKSLIP / H-TRT-TFSLIP rho."""
    ref = json.loads((C.COSTTRT_OUT / "stats_results.json").read_text(encoding="utf-8"))
    cr = SS.crypto_table(T)
    tf = SS.tf_table(T)
    ct = pl.read_parquet(C.COSTTRT_DATA / "taker.parquet")
    ctf = pl.read_parquet(C.COSTTRT_DATA / "tf.parquet")
    items = {}
    a = cr.select("unit", "i", "slip").sort("unit", "i")
    b = ct.select("unit", "i", "slip").sort("unit", "i")
    items["taker_table"] = {"rows": [a.height, b.height], "ok": a.height == b.height and (a["unit"] == b["unit"]).all() and (a["i"] == b["i"]).all()
                            and bool(np.allclose(a["slip"].to_numpy(), b["slip"].to_numpy(), equal_nan=True, rtol=0, atol=0))}
    a = tf.select("symbol", "i", "slip", "session").sort("symbol", "i")
    b = ctf.select("symbol", "i", "slip", "session").sort("symbol", "i")
    items["tf_table"] = {"rows": [a.height, b.height], "ok": a.height == b.height and (a["symbol"] == b["symbol"]).all() and (a["i"] == b["i"]).all()
                         and bool(np.allclose(a["slip"].to_numpy(), b["slip"].to_numpy(), equal_nan=True, rtol=0, atol=0))
                         and (a["session"] == b["session"]).all()}

    def month_rho(d: pl.DataFrame, min_n: int) -> tuple[int, float]:
        f = d.filter(pl.col("slip").is_not_null() & pl.col("slip").is_not_nan())
        g = f.group_by("unit", "part").agg(pl.col("slip").mean().alias("x"), pl.len().alias("n")).filter(pl.col("n") >= min_n)
        w = g.filter(pl.col("part") == "A").join(g.filter(pl.col("part") == "B"), on="unit", suffix="_B")
        return w.height, C.rank_rho(w["x"].to_numpy(), w["x_B"].to_numpy())

    from ai_trader.research.costtrt import common as CT

    n1, r1 = month_rho(cr, CT.MIN_TAKER)
    n2, r2 = month_rho(tf, CT.MIN_TF)
    ra, rb = ref["TAKSLIP"], ref["TFSLIP"]
    items["h_trt_takslip"] = {"got": {"units": n1, "rho": r1}, "ref": {"units": ra["units"], "rho": ra["rho"]}, "ok": n1 == ra["units"] and _close(r1, ra["rho"])}
    items["h_trt_tfslip"] = {"got": {"units": n2, "rho": r2}, "ref": {"units": rb["units"], "rho": rb["rho"]}, "ok": n2 == rb["units"] and _close(r2, rb["rho"])}
    return {"items": items, "pass": all(v["ok"] for v in items.values())}


def session_checks(T: pl.DataFrame) -> dict:
    """session_of on known timestamps (both costaud's and tfrisk's versions), their agreement on every TradFi decision time in
    the window, and the crypto Asia / US labels on known timestamps."""
    from ai_trader.research.tfrisk.common import session_of as tf_sess

    def u(s: str) -> int:
        return C.ms(datetime.fromisoformat(s).replace(tzinfo=UTC))

    known = {  # UTC -> expected US-equity session
        "2026-12-07T11:46:00": "extended",        # Mon 06:46 ET (the live TSLA stop, COSTAUD premise)
        "2026-12-08T15:00:00": "us_cash",         # Tue 10:00 ET
        "2026-11-26T15:00:00": "closed_weekday",  # Thanksgiving
        "2026-11-27T19:00:00": "extended",        # Black Friday 14:00 ET, after the 13:00 early close
        "2026-12-24T17:30:00": "us_cash",         # Christmas Eve 12:30 ET, before the early close
        "2026-12-05T12:00:00": "weekend",         # Saturday
        "2026-12-04T22:30:00": "weekend",         # Fri 17:30 ET
        "2026-12-02T03:00:00": "closed_weekday",  # Tue 12-01 22:00 ET (after 20:00)
        "2026-11-09T14:29:00": "extended",        # Mon 09:29 ET (EST from 11-01)
        "2026-11-09T14:30:00": "us_cash",         # Mon 09:30 ET
    }
    got = {k: str(C.tf_session([u(k)])[0]) for k in known}
    got_tf = {k: str(tf_sess([u(k)])[0]) for k in known}
    ok_known = all(got[k] == v and got_tf[k] == v for k, v in known.items())
    tt = T.filter(pl.col("cls") == "tradfi")["t"].to_numpy()
    a, b = C.tf_session(tt), tf_sess(tt)
    agree = float((a == b).mean()) if len(tt) else None
    ck = {"2026-12-08T03:15:00": "asia", "2026-12-08T07:59:57": "asia", "2026-12-08T08:00:00": "other",
          "2026-12-08T13:00:00": "us", "2026-12-08T20:45:00": "us", "2026-12-08T21:00:00": "other"}
    got_c = {k: str(C.crypto_session([u(k)])[0]) for k, v in ck.items()}
    return {"known": known, "costaud_session_of": got, "tfrisk_session_of": got_tf, "known_ok": ok_known, "tradfi_decisions": int(len(tt)),
            "costaud_vs_tfrisk_agree": agree, "crypto_known": ck, "crypto_got": got_c, "crypto_ok": got_c == ck,
            "pass": bool(ok_known and agree == 1.0 and got_c == ck)}


# ============================================================================ (c) posting times, (b) offset-0 peg rows, counts
def posting() -> dict:
    raw = PG.sessions_raw()
    posts = PG.posting_times(raw)
    reasons = {"no_session_json": 0, "not_ai_or_test": 0, "no_decided_at": 0, "outside_window": 0, "duplicate_slot": 0}
    seen = set()
    for r in raw:
        if not r.get("has_session"):
            reasons["no_session_json"] += 1
            continue
        if r.get("book_run") != "ai" or r.get("pipeline_test") or r.get("dry_run"):
            reasons["not_ai_or_test"] += 1
            continue
        if r.get("decided_at") is None:
            reasons["no_decided_at"] += 1
            continue
        sl = r.get("slot")
        if sl is None or sl < CA.DAY0 or C.ms(r["decided_at"]) + 15 * C.MS_MIN + 3 * C.S3 >= C.ms(CA.END):
            reasons["outside_window"] += 1
            continue
        if C.ms(sl) in seen:
            reasons["duplicate_slot"] += 1
        seen.add(C.ms(sl))
    lag_post = np.array([(p["post_ms"] - p["close_ms"]) / C.MS_MIN for p in posts])
    lag_asof = np.array([(p["asof_ms"] - p["close_ms"]) / C.MS_MIN for p in posts])
    after = [r for r in raw if r.get("has_session") and r.get("book_run") == "ai" and not r.get("pipeline_test") and r.get("slot") and r.get("as_of")]
    all_asof = np.array([(C.ms(r["as_of"]) - C.ms(r["slot"])) / C.MS_MIN for r in after])
    all_post = np.array([(C.ms(r["decided_at"]) - C.ms(r["slot"])) / C.MS_MIN for r in after if r.get("decided_at")])

    def summ(x):
        if len(x) == 0:
            return {}
        return {"n": int(len(x)), "min": float(x.min()), "p10": float(np.quantile(x, 0.1)), "median": float(np.median(x)),
                "mean": float(x.mean()), "p90": float(np.quantile(x, 0.9)), "max": float(x.max()),
                "share_9_39": float(((x >= 9) & (x <= 39)).mean()), "share_gt_15": float((x > 15).mean())}

    by_h = {}
    for p in posts:
        by_h.setdefault(p["harness"], []).append((p["post_ms"] - p["close_ms"]) / C.MS_MIN)
    parts = C.part_of(np.array([p["close_ms"] for p in posts], np.int64)) if posts else np.array([])
    return {"sessions_dirs": len(raw), "posts": posts, "excluded": reasons, "posts_by_part": {p: int((parts == p).sum()) for p in ("A", "B")},
            "lag_post_used": summ(lag_post), "lag_asof_used": summ(lag_asof), "lag_asof_all_ai": summ(all_asof), "lag_post_all_ai": summ(all_post),
            "lag_post_by_harness": {k: summ(np.array(v)) for k, v in by_h.items()},
            "first_post": C.iso(posts[0]["close_ms"]) if posts else None, "last_post": C.iso(posts[-1]["close_ms"]) if posts else None}


PEG_DIR = C.OUT / "premise_pegs"
GROUP = 6


def peg_group(syms: list[str]) -> None:
    """Child process (allocator retention: COSTAUD's lesson): per Universe L coin, one c3 load; the offset-0 peg rows rebuilt
    with costaud.measure.peg_rows checked against COSTAUD's frozen peg4h rows; validity counts (no fill, no cost) at the
    other anchors. Writes premise_pegs/<sym>_{check.json,valid.parquet,close.parquet}."""
    anc = PG.anchors(PG.posting_times())
    names = ("post", "asof", "m9", "m39", "m60")
    for s in syms:
        loaded = PG.load_symbol(s)
        P = PG.sim_symbol(s, anc, ("close",), loaded=loaded)
        chk = PG.close_rows_check(s, P)
        V = PG.sim_symbol(s, anc, names, counts_only=True, loaded=loaded)
        C.guard(PEG_DIR / f"{s}_check.json").write_text(json.dumps(C.jsonable(chk)), encoding="utf-8", newline="\n")
        V.write_parquet(C.guard(PEG_DIR / f"{s}_valid.parquet"))
        P.select("symbol", "close_ms", "side", "filled", "cost").write_parquet(C.guard(PEG_DIR / f"{s}_close.parquet"))
        C.log(s, chk["ok"], P.height)
        del loaded, P, V
        gc.collect()


def peg_close_and_counts(posts: list[dict]) -> dict:
    """The offset-0 checks, pair counts per anchor and part (validity only), and the offset-0 fill and cost (already published
    as peg4h) at the registered anchor's closes for the power statement; one child process per 6 coins."""
    import subprocess

    syms = list(C.universe_l())
    names = ("post", "asof", "m9", "m39", "m60")
    for k in range(0, len(syms), GROUP):
        grp = syms[k:k + GROUP]
        if all((PEG_DIR / f"{s}_close.parquet").is_file() for s in grp):
            continue
        rc = subprocess.run([sys.executable, "-W", "ignore", "-m", "ai_trader.research.costsess.premise", "pegs", ",".join(grp)]).returncode
        if rc != 0:
            raise SystemExit(f"premise pegs group {grp} failed rc {rc}")
    checks = [json.loads((PEG_DIR / f"{s}_check.json").read_text(encoding="utf-8")) for s in syms]
    cnt = [pl.read_parquet(PEG_DIR / f"{s}_valid.parquet") for s in syms]
    close_rows = [pl.read_parquet(PEG_DIR / f"{s}_close.parquet") for s in syms]
    V = pl.concat(cnt)
    R = pl.concat(close_rows)
    cl = (R.filter(pl.col("cost").is_not_nan()).group_by("symbol", "close_ms").agg(pl.len().alias("sides"), pl.col("filled").cast(pl.Float64).mean().alias("fill"),
                                                                                  pl.col("cost").mean().alias("cost")).filter(pl.col("sides") == 2))
    pairs = {}
    for nm in names:
        v = V.filter((pl.col("anchor") == nm) & pl.col("valid")).select("symbol", "close_ms")
        j = v.join(cl, on=["symbol", "close_ms"])
        part = C.part_of(j["close_ms"].to_numpy())
        pairs[nm] = {p: {"pairs_upper": int((part == p).sum()), "coins": int(j.filter(pl.Series(part == p))["symbol"].n_unique()),
                         "closes": int(j.filter(pl.Series(part == p))["close_ms"].n_unique())} for p in ("A", "B")}
        pairs[nm]["anchor_valid"] = int(v.height)
        pairs[nm]["anchor_total"] = int(V.filter(pl.col("anchor") == nm).height)
    # power from offset-0 values only (published peg4h quantities), at the registered anchor's closes
    pc = V.filter((pl.col("anchor") == "post") & pl.col("valid")).select("symbol", "close_ms").join(cl, on=["symbol", "close_ms"])
    pc = pc.with_columns(pl.Series("part", C.part_of(pc["close_ms"].to_numpy())), (pl.col("close_ms") // C.MS_D).alias("day"))
    power = {}
    for p in ("A", "B"):
        g = pc.filter(pl.col("part") == p)
        e = {}
        for comp, bar in (("fill", C.FILL_BAR), ("cost", C.COST_BAR)):
            c = CA.cluster2_mean(g[comp].to_numpy(), g["symbol"].to_numpy(), g["day"].to_numpy())
            se_ub = (c["se"] or float("nan")) * math.sqrt(2)          # paired-difference SE upper bound (corr >= 0)
            e[comp] = {"n": c["n"], "level_close": c["mean"], "se_close": c["se"], "se_diff_upper": se_ub,
                       "power_at_2x_bar": C.power_bar(2 * bar, se_ub, bar), "power_at_1.5x_bar": C.power_bar(1.5 * bar, se_ub, bar),
                       "power_contra_at_0": C.power_bar(bar, se_ub, 0.0)}
        power[p] = e
    # pilot of the same estimator on offset-0 data only: the paired difference between a registered close and the same coin's
    # next 4h close (both already in COSTAUD's peg4h table), pigeonhole bootstrap / CGM SE per part (PS-1 (e))
    nxt = cl.with_columns((pl.col("close_ms") - 4 * C.MS_H).alias("close_ms")).rename({"fill": "fill_n", "cost": "cost_n"}).drop("sides")
    pl4 = pc.join(nxt, on=["symbol", "close_ms"])
    pilot = {}
    for p in ("A", "B"):
        g = pl4.filter(pl.col("part") == p)
        e = {}
        for comp, bar in (("fill", C.FILL_BAR), ("cost", C.COST_BAR)):
            y = (g[comp] - g[f"{comp}_n"]).to_numpy()
            m = C.mean_vs_bar(y, g["symbol"].to_numpy(), g["day"].to_numpy(), 0.0, reps=C.N_BOOT, seed=C.SEED + 55)
            se = max(m["boot_sd"] or 0.0, m["se_cgm"] or 0.0)
            e[comp] = {"n": m["n"], "boot_sd": m["boot_sd"], "se_cgm": m["se_cgm"], "se_used": se,
                       "power_at_2x_bar": C.power_bar(2 * bar, se, bar), "power_at_3x_bar": C.power_bar(3 * bar, se, bar),
                       "power_contra_at_0": C.power_bar(bar, se, 0.0)}
        pilot[p] = e
    joint = {comp: {"at_2x_bar": pilot["A"][comp]["power_at_2x_bar"] * pilot["B"][comp]["power_at_2x_bar"],
                    "at_3x_bar": pilot["A"][comp]["power_at_3x_bar"] * pilot["B"][comp]["power_at_3x_bar"],
                    "contra_at_0": pilot["A"][comp]["power_contra_at_0"] * pilot["B"][comp]["power_contra_at_0"]} for comp in ("fill", "cost")}
    return {"close_checks": checks, "close_pass": all(c["ok"] for c in checks), "pairs": pairs, "power": power,
            "pilot_lag4h": pilot, "pilot_joint_power": joint}


def cost_sess_counts(T: pl.DataFrame) -> dict:
    cr, tf = SS.crypto_table(T), SS.tf_table(T)
    out = {"crypto_min100": SS.counts(cr, "asia", "us", 100), "tradfi_min100": SS.counts(tf, "cash", "off", 100),
           "tradfi_min30": SS.counts(tf, "cash", "off", 30), "tradfi_closed_min30": SS.counts(tf, "cash", "off", 30, "sess_closed")}
    # minimum for the TradFi arm, decided from counts before registration: 100 (the round-6 universe line) if Part A keeps
    # >= 30 of the 37 perps at 100; otherwise COSTTRT's per-session minimum 30.
    a100 = out["tradfi_min100"]["A"]["units"]
    out["min_tf"] = 100 if a100 >= 30 else 30
    out["tradfi_decisions_per_symbol_partA_cash"] = (tf.filter((pl.col("part") == "A") & (pl.col("sess") == "cash") & pl.col("slip").is_not_nan())
                                                     .group_by("unit").agg(pl.len().alias("n")).sort("n")["n"].to_list())
    out["tradfi_days_partA_cash"] = int(tf.filter((pl.col("part") == "A") & (pl.col("sess") == "cash"))["day"].n_unique())
    out["crypto_days"] = {p: int(cr.filter(pl.col("part") == p)["day"].n_unique()) for p in ("A", "B")}
    pw = {}
    for arm, key in (("crypto", "crypto_min100"), ("tradfi", f"tradfi_min{out['min_tf']}")):
        pw[arm] = {p: {f"rho_{r}": C.power_trait(r, out[key][p]["units"]) for r in (0.6, 0.7, 0.8)} | {"units": out[key][p]["units"]} for p in ("A", "B")}
        pw[arm]["joint_rho_0.7"] = pw[arm]["A"]["rho_0.7"] * pw[arm]["B"]["rho_0.7"]
        pw[arm]["joint_rho_0.8"] = pw[arm]["A"]["rho_0.8"] * pw[arm]["B"]["rho_0.8"]
    out["power"] = pw
    return out


# ============================================================================ (d) metric sanity
def sanity() -> dict:
    rng = np.random.default_rng(1)
    x = rng.normal(size=60)
    r = {}
    r["perfect"] = C.trait_part(x, 2 * x + 1, reps=300)["rho"]
    r["independent_rho_abs_lt_0.4"] = abs(C.trait_part(x, rng.normal(size=60), reps=300)["rho"]) < 0.4
    r["constant_side"] = C.trait_part(x, np.ones(60), reps=300)["rho"] is None
    r["empty"] = C.trait_part([], [], reps=10)["rho"] is None
    r["ties_ceiling"] = C.rank_rho(np.r_[np.ones(30), x[:30]], np.r_[np.ones(30), x[:30]])
    y = rng.normal(0.8, 1.0, size=4000)
    sym = rng.integers(20, size=4000)
    day = rng.integers(25, size=4000)
    m = C.mean_vs_bar(y, sym, day, 0.5, reps=300)
    r["mean_vs_bar_mean"] = m["mean"]
    r["mean_vs_bar_rejects"] = m["p_gt"] < 0.05
    one = C.mean_vs_bar(y, np.zeros(4000), day, 0.5, reps=100)
    r["one_symbol_runs"] = one["mean"] is not None
    r["empty_pairs"] = C.mean_vs_bar(np.array([]), np.array([]), np.array([]), 0.5)["mean"] is None
    ok = (abs(r["perfect"] - 1) < 1e-12 and r["independent_rho_abs_lt_0.4"] and r["constant_side"] and r["empty"]
          and abs(r["ties_ceiling"] - 1) < 1e-12 and abs(r["mean_vs_bar_mean"] - y.mean()) < 1e-12 and r["mean_vs_bar_rejects"]
          and r["one_symbol_runs"] and r["empty_pairs"])
    return {"items": r, "pass": bool(ok)}


def run_all() -> dict:
    C.log("comparators")
    res = {"version": C.VERSION, "run_at": datetime.now(UTC).isoformat(), "comparators": comparators()}
    C.log("posting times")
    res["posting"] = posting()
    C.log("peg close rows and counts (child processes first, before the parent loads the tables)")
    res["pegt"] = peg_close_and_counts(res["posting"]["posts"])
    gc.collect()
    T = SS.taker_all()
    C.log("repro costaud")
    res["repro_costaud"] = repro_costaud(T)
    C.log("repro costtrt")
    res["repro_costtrt"] = repro_costtrt(T)
    res["sessions"] = session_checks(T)
    res["cost_sess_counts"] = cost_sess_counts(T)
    del T
    gc.collect()
    res["sanity"] = sanity()
    res["pegt_posts"] = res["posting"]["posts"]
    res["pegt_post_lag_summary"] = res["posting"]["lag_post_used"]
    res["cost_sess_min_tf"] = res["cost_sess_counts"]["min_tf"]
    gates = {"comparators": res["comparators"]["pass"], "repro_costaud": res["repro_costaud"]["pass"], "repro_costtrt": res["repro_costtrt"]["pass"],
             "sessions": res["sessions"]["pass"], "peg_close_rows": res["pegt"]["close_pass"], "sanity": res["sanity"]["pass"],
             "posts_found": len(res["posting"]["posts"]) >= 100}
    res["gates"] = gates
    res["all_pass"] = all(gates.values())
    C.save("premise.json", res)
    return res


if __name__ == "__main__":
    if sys.argv[1] == "pegs":
        peg_group(sys.argv[2].split(","))
    elif sys.argv[1] == "all":
        r = run_all()
        print(json.dumps(C.jsonable({k: r[k] for k in ("gates", "all_pass", "cost_sess_min_tf", "pegt_post_lag_summary")}), indent=1))
