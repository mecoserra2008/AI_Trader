"""STOPTAIL registered read (block STOPTAIL): AUD-STL-AGE (primary) and AUD-STL-EST35 (secondary). Run ONCE.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name stoptail_read --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stoptail.read check
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.stoptail.read run --record

Refuses (before any statistic) unless:
  - data/research/stoptail/repro.json exists with all_pass true (RB-1: the premise reproduction of STOPTAPE's numbers);
  - no result row for AUD-STL-AGE or AUD-STL-EST35 exists yet (single read);
  - the sample is fixed: the first 30 qualifying trigger days from 2027-01-01 are all decided (extract.sample_days), or
    the date is on or after 2027-03-04 (backstop), in which case the qualifying days through 2027-02-28 are used if there
    are at least 20; with fewer the read is void (both ids recorded inconclusive, run false).

Sample: the events of the sample days (events/<D>.parquet) joined to their tape rows (tape/<D>.parquet and
tape/<D+1>.parquet) on (symbol, i, side, k, j); exclusions in order and counted: no tape row, found = false, S not
finite, listing time unknown. S = stoptape.common.tape_slip (STOPTAPE's registered slip). Groups by listing age at the
trigger candle: recent (< 730 days), established (>= 730 days).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.stoptail import common as C
from ai_trader.research.stoptape import common as ST

IDS = ("AUD-STL-AGE", "AUD-STL-EST35")
KEYS = ["symbol", "i", "side", "k", "j"]


# ============================================================================ pure statistics (unit-tested)
def q99(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, C.P99)) if len(x) else float("nan")


def joint_draws(days, groups, x, reps: int = C.N_BOOT, seed: int = C.SEED) -> dict[str, np.ndarray]:
    """Day-block bootstrap (days resampled with replacement, all events of a drawn day, the SAME draw for every group):
    per group label, the draws of its p99 (NaN when a draw has no event of the group)."""
    x = np.asarray(x, float)
    g = np.asarray(groups)
    labs = sorted(set(g.tolist()))
    out = {lab: np.empty(reps) for lab in labs}
    masks = {lab: g == lab for lab in labs}
    for b, idx in enumerate(ST.day_index_draws(days, reps, seed)):
        for lab in labs:
            sel = idx[masks[lab][idx]]
            out[lab][b] = float(np.quantile(x[sel], C.P99)) if len(sel) else np.nan
    return out


def p_boot_gt(draws, thr: float) -> float | None:
    """p of 'stat > thr' = (1 + #draws <= thr) / (1 + B), NaN draws dropped; floor 1 / (B + 1)."""
    return ST.p_gt_boot(draws, thr)


def p_boot_lt(draws, thr: float) -> float | None:
    return ST.p_lt_boot(draws, thr)


def gate(sub: pl.DataFrame) -> dict:
    n = sub.height
    d = int(sub["dayi"].n_unique()) if n else 0
    s = int(sub["symbol"].n_unique()) if n else 0
    return {"events": n, "days": d, "symbols": s,
            "pass": n >= C.GATE_MIN_EVENTS and d >= C.GATE_MIN_DAYS and s >= C.GATE_MIN_SYMBOLS}


def describe(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median": float(np.median(x)), "mean": float(x.mean()), "p90": float(np.quantile(x, 0.9)),
            "p99": float(np.quantile(x, 0.99)), "p995": float(np.quantile(x, 0.995)), "p999": float(np.quantile(x, 0.999)),
            "share_gt25": float((x > 25).mean()), "share_gt35": float((x > 35).mean()), "share_gt60": float((x > 60).mean())}


def verdict(p_holm, p_contra) -> str:
    if p_holm is not None and p_holm < C.ALPHA:
        return "supports"
    if p_contra is not None and p_contra < C.ALPHA:
        return "contradicts"
    return "inconclusive"


def analyse(S: pl.DataFrame, reps: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """The registered statistics on a prepared sample (columns S, dayi, symbol, group in {recent, established})."""
    S = S.filter(pl.col("group").is_in(["recent", "established"]))
    r = S.filter(pl.col("group") == "recent")
    e = S.filter(pl.col("group") == "established")
    out: dict = {"n": S.height, "days": int(S["dayi"].n_unique()) if S.height else 0}
    out["gate"] = {"recent": gate(r), "established": gate(e)}
    dr = joint_draws(S["dayi"].to_numpy(), S["group"].to_numpy(), S["S"].to_numpy(), reps, seed) if S.height else {}
    qr, qe = q99(r["S"].to_numpy()), q99(e["S"].to_numpy())
    wr = ST.woodruff(r["S"].to_numpy(), r["dayi"].to_numpy()) if r.height else {}
    we = ST.woodruff(e["S"].to_numpy(), e["dayi"].to_numpy()) if e.height else {}
    for lab, q, w, sub in (("recent", qr, wr, r), ("established", qe, we, e)):
        d = dr.get(lab, np.array([np.nan]))
        dd = d[np.isfinite(d)]
        out[lab] = {"p99": q, "lo5": float(np.quantile(dd, 0.05)) if len(dd) else None,
                    "hi95": float(np.quantile(dd, 0.95)) if len(dd) else None,
                    "boot_sd": float(np.std(dd, ddof=1)) if len(dd) > 1 else None, "woodruff": w, "desc": describe(sub["S"].to_numpy())}
    # ---- AUD-STL-AGE: D = p99_recent - p99_established > MARGIN
    age = {"margin": C.MARGIN_BP, "run": bool(out["gate"]["recent"]["pass"] and out["gate"]["established"]["pass"])}
    if age["run"]:
        D = qr - qe
        Dd = dr["recent"] - dr["established"]
        Dd = Dd[np.isfinite(Dd)]
        se = None
        if wr.get("se_q") is not None and we.get("se_q") is not None:
            se = float(np.sqrt(wr["se_q"] ** 2 + we["se_q"] ** 2))
        age.update({"D": D, "lo5": float(np.quantile(Dd, 0.05)), "hi95": float(np.quantile(Dd, 0.95)),
                    "boot_sd": float(np.std(Dd, ddof=1)), "p_gt": p_boot_gt(Dd, C.MARGIN_BP), "p_lt": p_boot_lt(Dd, C.MARGIN_BP),
                    "se_analytic": se, "p_gt_analytic": ST.z_p(D, se, C.MARGIN_BP, True),
                    "p_lt_analytic": ST.z_p(D, se, C.MARGIN_BP, False)})
    out["AUD-STL-AGE"] = age
    # ---- AUD-STL-EST35: p99_established < 35
    est = {"thr": C.EST_BUDGET_BP, "run": e.height >= 20}
    if est["run"]:
        de = dr["established"][np.isfinite(dr["established"])]
        a = ST.analytic_q_p(e["S"].to_numpy(), e["dayi"].to_numpy(), C.EST_BUDGET_BP)
        est.update({"p99": qe, "p_lt": p_boot_lt(de, C.EST_BUDGET_BP), "p_gt": p_boot_gt(de, C.EST_BUDGET_BP),
                    "p_lt_analytic": a["p_lt"], "p_gt_analytic": a["p_gt"], "F_thr": a["F_b"]})
    out["AUD-STL-EST35"] = est
    # ---- Holm over the two ids' decisive bootstrap p (an id that did not run is left out)
    praw = {"AUD-STL-AGE": age.get("p_gt") if age["run"] else None, "AUD-STL-EST35": est.get("p_lt") if est["run"] else None}
    pana = {"AUD-STL-AGE": age.get("p_gt_analytic") if age["run"] else None,
            "AUD-STL-EST35": est.get("p_lt_analytic") if est["run"] else None}
    ph, pha = ST.holm(praw), ST.holm(pana)
    out["holm"], out["holm_analytic"] = ph, pha
    age["verdict"] = verdict(ph["AUD-STL-AGE"], age.get("p_lt")) if age["run"] else "inconclusive"
    est["verdict"] = verdict(ph["AUD-STL-EST35"], est.get("p_gt")) if est["run"] else "inconclusive"
    age["verdict_analytic"] = verdict(pha["AUD-STL-AGE"], age.get("p_lt_analytic")) if age["run"] else "inconclusive"
    est["verdict_analytic"] = verdict(pha["AUD-STL-EST35"], est.get("p_gt_analytic")) if est["run"] else "inconclusive"
    return out


def reported(S: pl.DataFrame) -> dict:
    """Reported, not scored: per-symbol tail shares, without the worst day, one event per (symbol, trigger second), the
    STOPTAPE markk-17 split on the new data, p99 by listing-time source."""
    out = {}
    S = S.filter(pl.col("group").is_in(["recent", "established"]))
    for lab in ("recent", "established"):
        g = S.filter(pl.col("group") == lab)
        if g.height < 20:
            continue
        p = q99(g["S"].to_numpy())
        top = g.filter(pl.col("S") > p).group_by("symbol").len().sort("len", descending=True).head(10)
        w = g.filter(pl.col("S") > p).group_by("dayi").len().sort(["len", "dayi"], descending=[True, False])
        wd = int(w["dayi"][0]) if w.height else None
        one = g.with_columns((pl.col("t_trig") // 1000).alias("sec")).sort("S", descending=True).unique(["symbol", "sec"], keep="first")
        out[lab] = {"symbols": int(g["symbol"].n_unique()), "top_symbols_above_p99": top.rows(),
                    "worst_day": C.day_str(wd) if wd is not None else None,
                    "p99_without_worst_day": q99(g.filter(pl.col("dayi") != wd)["S"].to_numpy()) if wd is not None else None,
                    "p99_one_per_symbol_second": q99(one["S"].to_numpy()), "n_one_per_symbol_second": one.height}
    mk = S.filter(pl.col("symbol").is_in(list(C.MARKK17)))
    ot = S.filter(~pl.col("symbol").is_in(list(C.MARKK17)))
    out["markk17_split"] = {"markk17": describe(mk["S"].to_numpy()), "other": describe(ot["S"].to_numpy())}
    out["by_launch_src"] = {k: int(v) for k, v in S.group_by("launch_src").len().iter_rows()}
    return out


# ============================================================================ data
def load_sample(days: list[str]) -> tuple[pl.DataFrame, dict]:
    ev, tp = [], []
    for d in days:
        ev.append(pl.read_parquet(C.EVENTS / f"{d}.parquet"))
    E = pl.concat(ev, how="vertical_relaxed")
    pis = sorted({int(x) for x in E["day_idx"].unique().to_list()})
    for pi in pis:
        tp.append(pl.read_parquet(C.TAPE / f"{C.day_str(pi)}.parquet"))
    T = pl.concat(tp, how="vertical_relaxed").select(KEYS + ["found", "t_trig_us", "px_q", "worst_3000", "beyond_300"])
    T = T.with_columns(pl.col("side").cast(pl.Int8), pl.col("k").cast(pl.Float32))
    E = E.with_columns(pl.col("side").cast(pl.Int8), pl.col("k").cast(pl.Float32))
    X = E.join(T, on=KEYS, how="left")
    cnt = {"events": X.height}
    no_tape = X.filter(pl.col("found").is_null())
    cnt["no_tape_row"] = no_tape.height
    X = X.filter(pl.col("found").is_not_null())
    cnt["not_found"] = int((~X["found"]).sum())
    X = X.filter(pl.col("found"))
    s = ST.tape_slip(X["px_q"].to_numpy(), X["worst_3000"].to_numpy(), X["beyond_300"].to_numpy(), X["level"].to_numpy(),
                     X["side"].to_numpy())
    X = X.with_columns(pl.Series("S", s))
    cnt["S_not_finite"] = int((~X["S"].is_finite()).sum())
    X = X.filter(pl.col("S").is_finite())
    age = C.age_days(X["ms_j"].to_numpy(), X["launch_ms"].cast(pl.Float64).fill_null(np.nan).to_numpy())
    X = X.with_columns(pl.Series("age_days", age), pl.Series("group", C.age_group(age).astype(str)),
                       pl.col("trig_day").alias("dayi"),
                       pl.when(pl.col("t_trig_us") >= 0).then(pl.col("t_trig_us") // 1000).otherwise(pl.col("ms_j")).alias("t_trig"))
    cnt["launch_unknown"] = int((X["group"] == "unknown").sum())
    cnt["final"] = {g: int(v) for g, v in X.group_by("group").len().iter_rows()}
    return X, cnt


# ============================================================================ guard / run
def existing_rows() -> list[str]:
    p = C.ROOT / "research" / "hypotheses_results.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("id") in IDS:
            out.append(r["id"])
    return out


def check(now: datetime | None = None) -> dict:
    """The refuse-before conditions. Returns {'ok': bool, 'void': bool, 'days': [...], 'why': [...]}; computes nothing on S."""
    from ai_trader.research.stoptail.extract import sample_days

    now = now or datetime.now(UTC)
    why = []
    rp = C.OUT / "repro.json"
    if not rp.exists() or not json.loads(rp.read_text(encoding="utf-8")).get("all_pass"):
        why.append("repro.json missing or not all_pass (RB-1)")
    if existing_rows():
        why.append(f"result rows already exist: {sorted(set(existing_rows()))}")
    s = sample_days(now)
    void = False
    if s["complete"]:
        days = s["days"][: C.N_QUAL]
    elif s["backstop"]:
        days = s["days"]
        if len(days) < C.MIN_QUAL_BACKSTOP:
            void = True
    else:
        days = []
        why.append(f"sample not complete: {s['n']} of {C.N_QUAL} qualifying days, pending {s['pending'][:3]}; backstop "
                   f"{C.READ_BACKSTOP.date()}")
    return {"ok": not why, "void": void, "days": days, "skipped": s["skipped"], "why": why, "now": now.isoformat()}


def run(record: bool = False, now: datetime | None = None) -> dict:
    g = check(now)
    if not g["ok"]:
        raise SystemExit("STOPTAIL read refused: " + "; ".join(g["why"]))
    res = {"version": C.VERSION, "check": g}
    if g["void"]:
        res["void"] = f"only {len(g['days'])} qualifying days by the backstop (< {C.MIN_QUAL_BACKSTOP})"
        for k in IDS:
            res[k] = {"run": False, "verdict": "inconclusive"}
    else:
        X, cnt = load_sample(g["days"])
        res["counts"] = cnt
        res.update(analyse(X))
        res["reported"] = reported(X)
    try:
        from ai_trader.research import ledger

        res["harsh"] = {}
        for fam in ("FORECAST", "PROGRAM"):
            n = ledger.n_trials(fam)
            res["harsh"][fam] = {"n": n, **{k: ST.sidak((res.get(k) or {}).get("p_gt" if k == IDS[0] else "p_lt"), n) for k in IDS}}
    except Exception as e:  # noqa: BLE001 - reported only
        res["harsh"] = {"error": repr(e)[:200]}
    C.save("res.json", res)
    if record:
        _record(res)
    return res


def _record(res: dict) -> None:
    from ai_trader.research import hypotheses as H

    days = res["check"]["days"]
    for k in IDS:
        r = res.get(k) or {}
        m = {"programme": "STOPTAIL", "version": C.VERSION, "tier3a": False, "tier3a_eligible": False,
             "run": bool(r.get("run")), "days": days, "n_days": len(days),
             "window": f"{days[0]}..{days[-1]}" if days else None, "holm": (res.get("holm") or {}).get(k),
             "holm_analytic": (res.get("holm_analytic") or {}).get(k), **{kk: v for kk, v in r.items() if kk != "verdict"}}
        if "counts" in res:
            m["counts"] = res["counts"]
            m["gate"] = res.get("gate")
        H.record(k, "clean_holdout", r.get("verdict", "inconclusive"), C.jsonable(m),
                 note=f"STOPTAIL single read ({res.get('void') or 'fixed sample'}); research/reports/stoptail_*.md")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stoptail.read")
    ap.add_argument("cmd", choices=["check", "run"])
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        print(json.dumps(C.jsonable(check()), indent=1))
        return 0
    r = run(a.record)
    print(json.dumps(C.jsonable({k: r.get(k) for k in ("check", "counts", "AUD-STL-AGE", "AUD-STL-EST35", "holm")}), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
