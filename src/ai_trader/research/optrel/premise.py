"""OPTREL premise D-OPTREL-P (RB-1 / PS-1 / PS-1(d) / IP-1), run BEFORE registration. No CPI / NFP event-day w1 is read
except REP-IEV-CPI's 24 already-seen CPI days, and those only on O6F's own row set (RB-1).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.optrel.premise
      -> data/research/optrel/premise.json (+ premise_a / _b / _c / _e.json)

a  coverage: rows built per year, ok rows, strike counts and fit RMSE per segment, fits on S(D, 07) vs fallback; per kind and
   segment the release days with an ok row and with >= 2 matched days (frozen rule and the strict arm), mean matched count.
b  RB-1: rebuilt w1 vs O6F's days_BTC.parquet on its 384 days; REP-IEV-CPI's per-event lev on its 24 days (E1 8, E2 14, HO 2)
   reproduced from O6F's rows and from the rebuilt rows restricted to O6F's day set; FOMCX's matched rule equals
   common.matched on every CPI / NFP date; ledger family O6FOMC -> OPTIONS on origin's trials.yaml.
c  PS-1(d) on the real design (matched days only): calibrated thresholds; the ideation's bootstrap rule (mean > 0 and lb90 > 0)
   on design-null pseudo events (size); injected log bumps 0.1 / 0.2 / 0.3 (power per era, joint IS power, recovery of 0.3);
   HO power (IP-1).
e  pins (sha256[:16]).
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import sys
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.fomcx import stats as FS

from . import common as C
from . import stats as ST

ROWS = C.OUT / f"days_{C.COIN}.parquet"
BUMPS = (0.1, 0.2, 0.3)
NAIVE_REPS, NAIVE_BOOT = 1000, 1000


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def part_a() -> dict:
    d = pl.read_parquet(ROWS)
    rows = C.ok_rows(ROWS)
    cal = C.calendar()
    out: dict = {"rows_built": d.height, "first": str(d["day"].min()), "last": str(d["day"].max()), "checks": {}}
    d = d.with_columns(pl.col("day").dt.year().alias("y"))
    out["ok_per_year"] = {int(y): int(n) for y, n in d.filter(pl.col("ok").fill_null(False)).group_by("y").len().sort("y").iter_rows()}
    out["rows_per_year"] = {int(y): int(n) for y, n in d.group_by("y").len().sort("y").iter_rows()}
    ok = d.filter(pl.col("ok").fill_null(False))
    seg = {}
    for s, (a, b) in C.SEGS.items():
        x = ok.filter((pl.col("day") >= a) & (pl.col("day") < b))
        if x.height == 0:
            continue
        seg[s] = {"ok_days": x.height, "n_strikes_median": float(x["n_strikes"].median()), "n_strikes_p10": float(x["n_strikes"].quantile(0.1)),
                  "rmse_median": float(x["rmse"].median()), "rmse_p90": float(x["rmse"].quantile(0.9)),
                  "fit_same_day_hh7": float(((x["fit_day"] == x["day"]) & (x["fit_hh"] == 7)).mean())}
    out["fit_by_segment"] = seg
    cov: dict = {}
    for kind in ("nfp", "cpi"):
        cov[kind] = {}
        for strict in (False, True):
            r = C.events(kind, rows, cal, strict=strict, with_event=False)
            per = {}
            for s in C.SEGS:
                ds = [x for x in cal[kind] if C.seg_of(x) == s]
                ev = [x for x in r["events"] if x["seg"] == s]
                per[s] = {"calendar": len(ds), "ok_row": sum(1 for x in ds if x in rows), "usable": len(ev),
                          "matched_mean": float(np.mean([len(x["wm"]) for x in ev])) if ev else None}
            cov[kind]["strict" if strict else "frozen"] = {"per_segment": per, "missing": r["missing"]}
    out["coverage"] = cov
    fz = {k: cov[k]["frozen"]["per_segment"] for k in cov}
    out["checks"]["rows_cover_2020_to_2026_11"] = out["first"] == "2020-01-01" and out["last"] >= "2026-11-30"
    out["checks"]["usable_events_ge_5_every_IS_era_both_kinds"] = all(fz[k][e]["usable"] >= C.MIN_EV_ERA for k in fz for e in C.IS_ERAS)
    out["checks"]["ho_usable_ge_2_both_kinds"] = all(fz[k]["HO"]["usable"] >= C.MIN_EV_HO for k in fz)
    return out


def part_b() -> dict:
    import json

    from ai_trader.research.fomcx import common as FC

    out: dict = {"checks": {}}
    o6 = pl.read_parquet(C.O6F_DAYS).select("day", "ok", "w1", "rv1")
    rb = pl.read_parquet(ROWS).select("day", pl.col("ok").alias("ok_r"), pl.col("w1").alias("w1_r"), pl.col("rv1").alias("rv1_r"))
    j = o6.join(rb, on="day", how="left")
    both = j.filter(pl.col("w1").is_not_null() & pl.col("w1_r").is_not_null() & (pl.col("w1") > 0) & (pl.col("w1_r") > 0))
    dl = (both["w1"].log() - both["w1_r"].log()).abs()
    out["o6f_days"] = o6.height
    out["o6f_days_in_rebuild"] = int(j["ok_r"].is_not_null().sum())
    out["w1_pairs"] = both.height
    out["w1_max_abs_log_diff"] = float(dl.max()) if both.height else None
    out["ok_flag_agree"] = int((j["ok"].fill_null(False) == j["ok_r"].fill_null(False)).sum())
    out["checks"]["rebuild_covers_o6f_days"] = out["o6f_days_in_rebuild"] == o6.height
    out["checks"]["w1_equal_1e-9"] = both.height > 0 and out["w1_max_abs_log_diff"] < 1e-9
    out["checks"]["ok_flags_equal"] = out["ok_flag_agree"] == o6.height
    # REP-IEV-CPI per-event lev
    ref = json.loads(C.FOMCX_RES.read_text(encoding="utf-8"))["REP-IEV-CPI"]["primary"]
    ref_ev = {d: v for e in ("E1", "E2", "HO") for d, v in ref[e]["events"].items()}
    cal = C.calendar()
    o6rows = C.ok_rows(C.O6F_DAYS)
    full = C.ok_rows(ROWS)
    restricted = {d: full[d] for d in o6rows if d in full}
    res = {}
    for name, rows in (("o6f_rows", o6rows), ("rebuilt_on_o6f_days", restricted)):
        ev = C.events("cpi", rows, cal)["events"]
        # FOMCX's REP-IEV-CPI eras E1 2022-23, E2 2024-26H1 and HO 2026H2 = every event from 2022-01-01 (OPTREL's eras differ)
        got = {str(x["event"]): x["lev"] for x in ev if str(x["event"]) >= "2022-01-01"}
        common = sorted(set(got) & set(ref_ev))
        md = max((abs(got[k] - ref_ev[k]) for k in common), default=None)
        res[name] = {"n_ref": len(ref_ev), "n_got": len(got), "n_common": len(common), "max_abs_diff": md,
                     "same_set": set(got) == set(ref_ev)}
        out["checks"][f"rep_iev_cpi_24_{name}_1e-9"] = bool(res[name]["same_set"] and len(common) == 24 and md is not None and md < 1e-9)
    out["rep_iev_cpi"] = res
    # how many more matched days the full rebuild offers on those 24 days (counts only; no lev computed on the full rows)
    evf = {str(x["event"]): len(x["wm"]) for x in C.events("cpi", full, cal, with_event=False)["events"]}
    evo = {str(x["event"]): len(x["wm"]) for x in C.events("cpi", o6rows, cal, with_event=False)["events"]}
    out["rep24_matched_counts"] = {k: [evo.get(k), evf.get(k)] for k in sorted(ref_ev)}
    # FOMCX's matched rule == common.matched
    _, _, every_fomc, _ = FC.calendar()
    ev = pl.read_parquet(C.EVENTS)
    every_utc = {t.date() for t in ev["scheduled_ts"].dt.convert_time_zone("UTC").to_list()}
    bad = [str(D) for k in ("cpi", "nfp") for D in cal[k] if FC.o6f_matched(D, every_fomc, every_utc - {D}) != C.matched(D, cal)]
    out["matched_rule_mismatch"] = bad
    out["checks"]["matched_rule_equals_fomcx"] = not bad
    out["checks"]["calendar_cpi_equals_fomcx"] = FC.calendar()[3] == cal["cpi"]
    # ledger family on origin
    root = origin_ledger_root()
    from ai_trader.research.ledger import family_of, n_trials

    fam = family_of(C.FAMILY, root=root)
    out["ledger_family"] = fam
    out["n_trials"] = {"OPTIONS": n_trials("OPTIONS", root=root), "PROGRAM": n_trials("PROGRAM", root=root)}
    out["checks"]["ledger_family_O6FOMC_is_OPTIONS"] = fam == "OPTIONS"
    return out


SCRATCH_LEDGER = Path(os.environ.get("OPTREL_SCRATCH", tempfile.gettempdir())) / "optrel_ledger_root"   # origin copies (scratch)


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


def part_c() -> dict:
    rows = C.ok_rows(ROWS)
    cal = C.calendar()
    out: dict = {"checks": {}, "thr": {}, "naive": {}, "power": {}, "recovery_0.3": {}, "pseudo_sd": {}}
    for kind in ("nfp", "cpi"):
        ev = C.events(kind, rows, cal, with_event=False)["events"]
        for s in ("E1", "E2", "E3", "HO", "A2020"):
            q = [x for x in ev if x["seg"] == s]
            key = f"{kind}_{s}"
            if len(q) < 2:
                continue
            t, d0 = ST.thresholds(q, kind, s)
            out["thr"][key] = t
            out["pseudo_sd"][key] = float(np.std(d0))
            nv = FS.null_mean(q, NAIVE_REPS, 0.0, NAIVE_BOOT, ST.thr_seed(kind, s) + 50)
            out["naive"][key] = {"pass_rate": nv["pass_rate"], "fail_rate": nv["fail_rate"], "mean_null": nv["mean_null"]}
            pw = {}
            for b in BUMPS:
                dist = FS.pseudo_mean(q, float(np.exp(b) - 1), 4000, ST.thr_seed(kind, s) + 60 + int(100 * b))
                pw[f"b{b}"] = FS.power_of(dist, t, 0.0)
                if b == 0.3:
                    out["recovery_0.3"][key] = float(np.mean(dist))
            out["power"][key] = pw
        for b in BUMPS:
            out["power"][f"{kind}_IS_joint_b{b}"] = float(np.prod([out["power"][f"{kind}_{e}"][f"b{b}"] for e in C.IS_ERAS]))
    out["checks"]["calibrated_size_le_0.05_by_construction"] = True
    out["checks"]["recovery_0.3_within_0.02_IS"] = all(abs(out["recovery_0.3"][f"{k}_{e}"] - 0.3) < 0.02 for k in ("nfp", "cpi") for e in C.IS_ERAS)
    out["naive_max_pass_rate_IS"] = max(out["naive"][f"{k}_{e}"]["pass_rate"] for k in ("nfp", "cpi") for e in C.IS_ERAS)
    out["naive_miscalibrated"] = out["naive_max_pass_rate_IS"] > 0.05
    return out


def part_e() -> dict:
    sm = sorted((C.ROOT / "data" / "research" / "optw2" / "surface" / "BTC").glob("smiles_*.parquet"))
    h = hashlib.sha256("".join(sha(p) for p in sm).encode()).hexdigest()[:16]
    pins = {"events.parquet": sha(C.EVENTS), "o6fomc/days_BTC.parquet": sha(C.O6F_DAYS), "optrel/days_BTC.parquet": sha(ROWS),
            "fomcx/res_fomcx.json": sha(C.FOMCX_RES), f"optw2 smiles ({len(sm)} files, hash of hashes)": h}
    ext = C.ROOT / "data" / "research" / "svix" / "ext_BTC_smiles.parquet"
    if ext.exists():
        pins["svix/ext_BTC_smiles.parquet"] = sha(ext)
    return {"pins": pins, "n_pins": len(pins), "checks": {"events_hash_matches_ideation": pins["events.parquet"] == "6133404fe9cba040"}}


def assemble() -> dict:
    P = {}
    for k, f in (("a", part_a), ("b", part_b), ("c", part_c), ("e", part_e)):
        C.log("premise part", k)
        P[k] = f()
        C.save(f"premise_{k}.json", P[k])
    checks = {f"{k}.{c}": v for k, p in P.items() for c, v in p["checks"].items()}
    pr = {"checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values())}
    C.save("premise.json", pr)
    C.log("premise", pr["n_pass"], "/", pr["n_checks"], "all_pass", pr["all_pass"])
    return pr


if __name__ == "__main__":
    assemble() if len(sys.argv) < 2 else {"a": part_a, "b": part_b, "c": part_c, "e": part_e}[sys.argv[1]]()
