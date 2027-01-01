"""ETHOPT premise D-ETHOPT-P (RB-1 / PS-1 / PS-1(d) / IP-1), run BEFORE registration. No ETH CPI / NFP / FOMC event-day w1
or lev is computed (part b compares rebuilt ETH w1 with O6F's own rows by their difference only; O6F's per-coin ETH FOMC
reading was already printed in research/reports/o6fomc_2026-12-27.md and is disclosed, not recomputed).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.ethopt.premise [a|b|c|e]
      -> data/research/ethopt/premise.json (+ premise_a / _b / _c / _e.json)

a  coverage and fit quality: rows built, ok rows, strikes / hour-07 D+1 trades / RMSE per segment, fit on S(D, 07) vs fallback,
   source labels (DCHK20); per kind and segment the event days with an ok row and >= 2 matched days (frozen rule, strict arm),
   event-day fit diagnostics (strikes, trades, RMSE, source; no w1).
b  RB-1: OPTREL's BTC lev (every event of both ids) reproduced from its rows with the frozen optrel.common.events; five BTC
   event days (with their matched days) re-priced from scratch with o6fomc.build.price_day and their lev compared to OPTREL's
   res.json; rebuilt ETH w1 equal to O6F's days_ETH.parquet on its days; the scheduled-FOMC calendar equals O6F's schedule in
   the ETH window; ledger family O6FOMC -> OPTIONS on origin's trials.yaml.
c  PS-1(d) on the real design: calibrated pseudo-event thresholds per kind and segment; the rule's size on REAL placebo days
   (non-event days of the same weekday and segment, with their own matched sets and own thresholds); power with injected log
   bumps on the placebo design; recovery of 0.25; HO power (IP-1).
e  pins (sha256[:16]).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.fomcx import stats as FS

from . import common as C
from . import stats as ST

BUMPS = (0.1, 0.2, 0.25, 0.3, 0.4)
PLACEBO_SIMS = 2000
PLACEBO_REPS = 2000
# fit-quality feasibility thresholds (fixed before the rows were inspected)
FEAS = {"ok_share_min": 0.90, "median_strikes_min": 5, "rmse_p90_max": 0.03}
BTC_RB1_DAYS = ("2021-06-04", "2023-03-14", "2025-06-11", "2026-12-04", "2026-12-10")   # NFP E1, CPI E2, CPI E3, NFP HO, CPI HO


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def _q(x, q):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.quantile(x, q)) if x else None


# ============================================================================ a
def part_a() -> dict:
    d = pl.read_parquet(C.ROWS)
    rows = C.ok_rows(C.ROWS)
    cal = C.calendar()
    out: dict = {"rows_built": d.height, "first": str(d["day"].min()), "last": str(d["day"].max()), "checks": {}}
    ok = d.filter(pl.col("ok").fill_null(False))
    out["src_counts_all_rows"] = {str(k): int(v) for k, v in d.group_by("src").len().iter_rows()}
    seg = {}
    for s, (a, b) in C.SEGS.items():
        xa = d.filter((pl.col("day") >= a) & (pl.col("day") < b))
        x = ok.filter((pl.col("day") >= a) & (pl.col("day") < b))
        if x.height == 0:
            continue
        seg[s] = {"days_built": xa.height, "ok_days": x.height, "ok_share": x.height / max(xa.height, 1),
                  "n_strikes_median": float(x["n_strikes"].median()), "n_strikes_p10": float(x["n_strikes"].quantile(0.1)),
                  "n_trades_e1_median": float(x["n_trades_e1"].median()), "n_trades_e1_p10": float(x["n_trades_e1"].quantile(0.1)),
                  "share_trades_ge_20": float((x["n_trades_e1"].fill_null(0) >= 20).mean()),
                  "rmse_median": float(x["rmse"].median()), "rmse_p90": float(x["rmse"].quantile(0.9)), "rmse_max": float(x["rmse"].max()),
                  "fit_same_day_hh7": float(((x["fit_day"] == x["day"]) & (x["fit_hh"] == 7)).mean()),
                  "src": {str(k): int(v) for k, v in x.group_by("src").len().iter_rows()}}
    out["fit_by_segment"] = seg
    # the strike-filtered arm's fixed cut: n_strikes >= 5, n_trades_e1 >= 20, rmse <= IS q90 of every ok row (all days)
    out["strike_filter"] = {"n_strikes_min": 5, "n_trades_e1_min": 20, "rmse_max": seg["IS"]["rmse_p90"]}
    cov: dict = {}
    evdiag: dict = {}
    byd = {r["day"]: r for r in d.iter_rows(named=True)}
    for kind in ("cpi", "nfp", "fomc"):
        cov[kind] = {}
        for strict in (False, True):
            r = C.events(kind, rows, cal, strict=strict, with_event=False)
            per = {}
            for s in C.SEGS:
                ds = [x for x in cal[kind] if C.seg_of(x) == s and x <= date.fromisoformat(out["last"])]
                ev = [x for x in r["events"] if x["seg"] == s]
                per[s] = {"calendar": len(ds), "ok_row": sum(1 for x in ds if x in rows), "usable": len(ev),
                          "matched_mean": float(np.mean([len(x["wm"]) for x in ev])) if ev else None,
                          "matched_min": int(min(len(x["wm"]) for x in ev)) if ev else None}
            cov[kind]["strict" if strict else "frozen"] = {"per_segment": per, "missing": r["missing"]}
        ev = C.events(kind, rows, cal, with_event=False)["events"]
        evdiag[kind] = [{"event": str(x["event"]), "seg": x["seg"], "n_matched": len(x["wm"]),
                         "n_strikes": byd[x["event"]]["n_strikes"], "n_trades_e1": byd[x["event"]]["n_trades_e1"],
                         "rmse": byd[x["event"]]["rmse"], "src": byd[x["event"]]["src"],
                         "fit_same_day_hh7": byd[x["event"]]["fit_day"] == x["event"] and byd[x["event"]]["fit_hh"] == 7} for x in ev]
    out["coverage"] = cov
    out["event_fit_diag"] = evdiag
    fz = {k: cov[k]["frozen"]["per_segment"] for k in cov}
    out["checks"]["rows_cover_2024_11_21_to_2026_12_10"] = out["first"] == "2024-11-21" and out["last"] >= "2026-12-10"
    out["checks"]["usable_events_ge_5_IS_every_kind"] = all(fz[k]["IS"]["usable"] >= C.MIN_EV_IS for k in fz)
    out["checks"]["ho_usable_ge_2_every_kind"] = all(fz[k]["HO"]["usable"] >= C.MIN_EV_HO for k in fz)
    out["checks"]["every_event_row_source_labelled"] = all(e["src"] not in (None, "none") for k in evdiag for e in evdiag[k])
    out["checks"]["fit_ok_share_IS_ge_0.90"] = seg["IS"]["ok_share"] >= FEAS["ok_share_min"]
    out["checks"]["fit_median_strikes_IS_ge_5"] = seg["IS"]["n_strikes_median"] >= FEAS["median_strikes_min"]
    out["checks"]["fit_rmse_p90_IS_le_0.03"] = seg["IS"]["rmse_p90"] <= FEAS["rmse_p90_max"]
    return out


# ============================================================================ b
def part_b() -> dict:
    import json

    from ai_trader.research.o6fomc import build as OB
    from ai_trader.research.o6fomc import events as EV
    from ai_trader.research.optrel import common as OC

    out: dict = {"checks": {}}
    res = json.loads(C.OPTREL_RES.read_text(encoding="utf-8"))
    ocal = OC.calendar()
    orows = OC.ok_rows(C.OPTREL_ROWS)
    # (i) every OPTREL event lev from its own rows with the frozen construction
    rep = {}
    ref_all = {}
    for hid, kind in OC.KINDS.items():
        ref = {x["event"]: x["lev"] for x in res[hid]["per_event"]}
        ref_all.update({(kind, k): v for k, v in ref.items()})
        got = {str(x["event"]): x["lev"] for x in OC.events(kind, orows, ocal)["events"]}
        common = sorted(set(got) & set(ref))
        md = max((abs(got[k] - ref[k]) for k in common), default=None)
        rep[hid] = {"n_ref": len(ref), "n_got": len(got), "same_set": set(got) == set(ref), "max_abs_diff": md}
        out["checks"][f"optrel_{kind}_all_events_reproduced_1e-12"] = bool(rep[hid]["same_set"] and md is not None and md < 1e-12)
    out["optrel_rows_reproduction"] = rep
    # (ii) five BTC event days re-priced from scratch (event + matched days) with the frozen estimator
    from ai_trader.research.optw3 import common as CM

    ctx = CM.Ctx3("BTC")
    OB.fix_ext(ctx)
    five = {}
    for ds in BTC_RB1_DAYS:
        D = date.fromisoformat(ds)
        kind = "nfp" if D in ocal["nfp"] else "cpi"
        days = [x for x in [D] + OC.matched(D, ocal) if x <= OB.LAST]   # OPTREL's build stops at O6F's LAST (2026-12-17)
        fresh = {}
        for x in days:
            pr = OB.price_day(ctx, x)
            if pr is not None and pr.get("ok") and C.finite(pr.get("w1")) and pr["w1"] > 0:
                fresh[x] = pr
        cal1 = dict(ocal)
        cal1[kind] = [D]
        ev = OC.events(kind, fresh, cal1)["events"]
        lev = ev[0]["lev"] if ev else None
        ref = ref_all.get((kind, ds))
        src = "history" if D <= date(2026, 11, 13) else ("opx_every_print" if D <= date(2026, 12, 4) else "svix_ext_deribit_ticks")
        five[ds] = {"kind": kind, "lev_fresh": lev, "lev_optrel": ref, "abs_diff": abs(lev - ref) if lev is not None and ref is not None else None,
                    "n_matched": len(ev[0]["wm"]) if ev else 0, "event_fit_src_dchk20": src}
    del ctx
    out["btc_five_days"] = five
    out["checks"]["btc_five_days_lev_equal_1e-9"] = all(v["abs_diff"] is not None and v["abs_diff"] < 1e-9 for v in five.values())
    # (iii) ETH rebuilt rows vs O6F's days_ETH (difference only)
    o6 = pl.read_parquet(C.O6F_DAYS_ETH).select("day", "ok", "w1")
    rb = pl.read_parquet(C.ROWS).select("day", pl.col("ok").alias("ok_r"), pl.col("w1").alias("w1_r"))
    j = o6.join(rb, on="day", how="left")
    both = j.filter(pl.col("w1").is_not_null() & pl.col("w1_r").is_not_null() & (pl.col("w1") > 0) & (pl.col("w1_r") > 0))
    dl = (both["w1"].log() - both["w1_r"].log()).abs()
    out["eth_o6f_days"] = o6.height
    out["eth_o6f_days_in_rebuild"] = int(j["ok_r"].is_not_null().sum())
    out["eth_w1_pairs"] = both.height
    out["eth_w1_max_abs_log_diff"] = float(dl.max()) if both.height else None
    out["eth_ok_flag_agree"] = int((j["ok"].fill_null(False) == j["ok_r"].fill_null(False)).sum())
    out["checks"]["eth_rebuild_covers_o6f_days"] = out["eth_o6f_days_in_rebuild"] == o6.height
    out["checks"]["eth_w1_equal_o6f_1e-9"] = both.height > 0 and out["eth_w1_max_abs_log_diff"] < 1e-9
    out["checks"]["eth_ok_flags_equal_o6f"] = out["eth_ok_flag_agree"] == o6.height
    # (iv) scheduled FOMC calendar == O6F's schedule inside the ETH window
    cal = C.calendar()
    last = pl.read_parquet(C.ROWS)["day"].max()
    sched = sorted(d for d, _ in EV.schedule()[0] if C.FIRST <= d <= last)
    mine = [d for d in cal["fomc"] if C.FIRST <= d <= last]
    out["fomc_dates_eth_window"] = [str(x) for x in mine]
    out["checks"]["fomc_calendar_equals_o6f_schedule"] = mine == sched
    # (v) ledger family on origin
    root = origin_ledger_root()
    from ai_trader.research.ledger import family_of, n_trials

    fam = family_of(C.FAMILY, root=root)
    out["ledger_family"] = fam
    out["n_trials"] = {"OPTIONS": n_trials("OPTIONS", root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    out["checks"]["ledger_family_O6FOMC_is_OPTIONS"] = fam == "OPTIONS"
    return out


SCRATCH_LEDGER = Path(os.environ.get("ETHOPT_SCRATCH", tempfile.gettempdir())) / "ethopt_ledger_root"   # origin copies (scratch)


def origin_ledger_root(root: Path = SCRATCH_LEDGER) -> Path:
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/forward_reads.yaml",
                "research/ledger/trials.yaml", "scripts/ops/desk_start.sh"):
        r = subprocess.run(["git", "show", f"origin/main:{rel}"], cwd=C.ROOT, capture_output=True)
        if r.returncode != 0:
            continue
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(r.stdout)
    return root


# ============================================================================ c
def placebo_pool(kind: str, rows: dict, cal: dict, last: date) -> dict:
    """Per real event D (no event-day value read): candidate placebo days P = ok non-calendar days of D's weekday in D's
    segment (up to the last row), no FOMC statement within 3 days, each with its frozen matched set (>= 2 ok rows with rv1)."""
    ev = C.events(kind, rows, cal, with_event=False)["events"]
    every = cal["every"]
    cand_cache: dict = {}
    out: dict = {"IS": [], "HO": []}
    for x in ev:
        D, s = x["event"], x["seg"]
        lo, hi = C.SEGS[s]
        hi = min(hi, last + timedelta(days=1))
        key = (s, D.weekday())
        if key not in cand_cache:
            c = []
            P = lo + timedelta(days=(D.weekday() - lo.weekday()) % 7)
            while P < hi:
                if P in rows and P not in every and not any(abs((P - f).days) <= 3 for f in cal["fomc_all"]):
                    m = [y for y in C.matched(P, cal) if y in rows and C.finite(rows[y].get("rv1")) and C.finite(rows[y].get("w1"))]
                    if len(m) >= C.MIN_MATCHED:
                        wm = [float(rows[y]["w1"]) for y in m]
                        c.append({"event": P, "wm": wm, "lev": float(np.log(rows[P]["w1"]) - np.mean(np.log(wm)))})
                P += timedelta(days=7)
            cand_cache[key] = c
        out[s].append(cand_cache[key])
    return out


def placebo_sim(pools: list[list[dict]], seed: int, sims: int = PLACEBO_SIMS, reps: int = PLACEBO_REPS) -> dict:
    """Size and power of the calibrated rule on real placebo sets: per sim, one placebo day per event (distinct days where the
    pool allows), its mean lev (+ bump), thresholds from the placebo set's own pseudo null (reps draws, two streams)."""
    rng = np.random.default_rng(seed)
    n = len(pools)
    res = {f"b{b}": {"pass": 0, "fail": 0} for b in (0.0,) + BUMPS}
    means = []
    for i in range(sims):
        used: set = set()
        q = []
        for pool in pools:
            free = [j for j in range(len(pool)) if pool[j]["event"] not in used] or list(range(len(pool)))
            p = pool[free[int(rng.integers(0, len(free)))]]
            used.add(p["event"])
            q.append(p)
        m0 = float(np.mean([p["lev"] for p in q]))
        means.append(m0)
        s = seed + 17 + 2 * i
        t = FS.thresholds(FS.pseudo_mean(q, 0.0, reps, s), FS.pseudo_mean(q, 0.0, reps, s + 1))
        for b in (0.0,) + BUMPS:
            ps, fl = FS.cal_flags(m0 + b, t, 0.0)
            res[f"b{b}"]["pass"] += ps
            res[f"b{b}"]["fail"] += fl
    out = {k: {"pass_rate": v["pass"] / sims, "fail_rate": v["fail"] / sims} for k, v in res.items()}
    means = np.array(means)
    out["n_events"] = n
    out["pool_sizes"] = [len(p) for p in pools]
    out["placebo_mean_of_means"] = float(means.mean())
    out["placebo_sd_of_means"] = float(means.std())
    out["placebo_q95_of_means"] = float(np.quantile(means, 0.95))
    out["placebo_q05_of_means"] = float(np.quantile(means, 0.05))
    return out


def part_c() -> dict:
    rows = C.ok_rows(C.ROWS)
    cal = C.calendar()
    last = max(rows)
    out: dict = {"checks": {}, "thr": {}, "pseudo_sd": {}, "pseudo_power": {}, "placebo": {}, "recovery_0.25": {}}
    for kind in ("cpi", "nfp", "fomc"):
        ev = C.events(kind, rows, cal, with_event=False)["events"]
        pools = placebo_pool(kind, rows, cal, last)
        for s in ("IS", "HO"):
            q = [x for x in ev if x["seg"] == s]
            key = f"{kind}_{s}"
            if len(q) < 2:
                continue
            t, d0 = ST.thresholds(q, kind, s)
            out["thr"][key] = t
            out["pseudo_sd"][key] = float(np.std(d0))
            pw = {}
            for b in BUMPS:
                dist = FS.pseudo_mean(q, float(np.exp(b) - 1), 4000, ST.thr_seed(kind, s) + 60 + int(100 * b))
                pw[f"b{b}"] = FS.power_of(dist, t, 0.0)
                if b == 0.25:
                    out["recovery_0.25"][key] = float(np.mean(dist))
            out["pseudo_power"][key] = pw
            C.log("placebo", key, len(pools[s]), [len(p) for p in pools[s]][:3])
            out["placebo"][key] = placebo_sim(pools[s], ST.thr_seed(kind, s) + 700)
    sz = {k: v["b0.0"]["pass_rate"] for k, v in out["placebo"].items()}
    fr = {k: v["b0.0"]["fail_rate"] for k, v in out["placebo"].items()}
    out["placebo_size_pass"] = sz
    out["placebo_size_fail"] = fr
    out["checks"]["recovery_0.25_within_0.02_IS"] = all(abs(out["recovery_0.25"][f"{k}_IS"] - 0.25) < 0.02 for k in ("cpi", "nfp", "fomc"))
    out["checks"]["placebo_pass_size_IS_le_0.075"] = all(sz[f"{k}_IS"] <= 0.075 for k in ("cpi", "nfp", "fomc"))
    out["checks"]["placebo_fail_size_IS_le_0.075"] = all(fr[f"{k}_IS"] <= 0.075 for k in ("cpi", "nfp", "fomc"))
    out["ho_power_b0.25"] = {k: out["placebo"][f"{k}_HO"]["b0.25"]["pass_rate"] for k in ("cpi", "nfp", "fomc")}
    out["is_power_b0.25"] = {k: out["placebo"][f"{k}_IS"]["b0.25"]["pass_rate"] for k in ("cpi", "nfp", "fomc")}
    out["ip1_later_reads"] = {k: out["ho_power_b0.25"][k] < 0.5 for k in ("cpi", "nfp", "fomc")}
    return out


# ============================================================================ e
def part_e() -> dict:
    sm = sorted((C.ROOT / "data" / "research" / "optw2" / "surface" / "ETH").glob("smiles_*.parquet"))
    rw = sorted((C.ROOT / "data" / "research" / "optw2" / "surface" / "ETH").glob("rows_*.parquet"))
    hs = hashlib.sha256("".join(sha(p) for p in sm).encode()).hexdigest()[:16]
    hr = hashlib.sha256("".join(sha(p) for p in rw).encode()).hexdigest()[:16]
    pins = {"events.parquet": sha(C.EVENTS), "o6fomc/days_ETH.parquet": sha(C.O6F_DAYS_ETH), "ethopt/days_ETH.parquet": sha(C.ROWS),
            "optrel/days_BTC.parquet": sha(C.OPTREL_ROWS), "optrel/res.json": sha(C.OPTREL_RES),
            f"optw2 ETH smiles ({len(sm)} files, hash of hashes)": hs, f"optw2 ETH rows ({len(rw)} files, hash of hashes)": hr,
            "optw3/cache/ETH_perp.npz": sha(C.ROOT / "data" / "research" / "optw3" / "cache" / "ETH_perp.npz")}
    return {"pins": pins, "n_pins": len(pins), "checks": {"events_hash_matches_ideation": pins["events.parquet"] == "6133404fe9cba040"}}


def assemble() -> dict:
    P = {}
    for k, f in (("a", part_a), ("b", part_b), ("c", part_c), ("e", part_e)):
        C.log("premise part", k)
        P[k] = f()
        C.save(f"premise_{k}.json", P[k])
    return finish(P)


def finish(P: dict | None = None) -> dict:
    P = P or {k: C.load(f"premise_{k}.json") for k in "abce"}
    checks = {f"{k}.{c}": v for k, p in P.items() for c, v in p["checks"].items()}
    pr = {"checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values())}
    C.save("premise.json", pr)
    C.log("premise", pr["n_pass"], "/", pr["n_checks"], "all_pass", pr["all_pass"])
    return pr


if __name__ == "__main__":
    if len(sys.argv) < 2:
        assemble()
    elif sys.argv[1] == "finish":
        finish()
    else:
        k = sys.argv[1]
        C.save(f"premise_{k}.json", {"a": part_a, "b": part_b, "c": part_c, "e": part_e}[k]())
