"""D-BOOKRES-P: BOOKRES premise (before registration; no statistic of MEC-LIQ-BOOKRES / MEC-LIQ-PERMIMP on the real labels).

Steps:
  units   - date units of flow_1m and liquidations (epoch-ms ints; rows inside their UTC day partition);
  rb1     - RB-1: H-AS2's 866 event hours (and n_events, n_symbols, parts, h1 / h5 medians) re-run on LIQPIT's minute cache with
            the frozen liqpit.micro.as2_symbol; H-AS2's printed result columns (names only);
  family  - ledger.family_of of H-AS2's registry label on origin's trials.yaml (path passed as --root);
  pass1   - counts on the spec's literal rule (events per part / tier, holes < 0.9 D0, coverage, control match rates, |r|
            balance), with the min_n = 3 and refined-|r|-bin alternatives counted beside it; decides the frozen design by the
            rules stated below (disclosed);
  pass2   - PS-1(d) null worlds with the frozen design (F1 control-vs-control, F2 event times shifted 1-7 days, F4 labels
            redrawn among equal-|r|-bin minutes; F3 symbol-day bootstrap of F4 world 0's pseudo rows), widest centred lines,
            false rates (the rule and a naive iid t), planted power x 0.5 (DCHK22), IP-1 power of the 2027 H1 later read.

    .venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name bookres -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookres.premise --root <dir holding origin's research/ledger>
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.bookres import common as C

REFINED = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
REFINED2 = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999)
W = {"F1": 300, "F2": 200, "F4": 300}
B3 = 1000
T0 = time.time()
LOG = []


def _mb() -> int:
    try:
        import psutil

        return int(psutil.Process().memory_info().private / 2 ** 20)
    except Exception:
        return -1


def log(*a):
    s = f"[{time.time() - T0:7.1f}s {_mb()} MB] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ====================================================================== units
def units() -> dict:
    o = {}
    for d in (C.MAIN.flow_lo, C.date(2026, 12, 15), C.MAIN.flow_hi):
        f = C.day_files(d)[0]
        g = C.read_pq(f, ["event_ts", "known_ts"])
        typ = str(g.schema["event_ts"])
        g = C._to_ms(g, "event_ts")
        t = g["event_ts"].to_numpy()
        lo, hi = C.ms(d), C.ms(d) + C.MS_D
        o[str(d)] = {"dtype": typ, "rows": len(t), "inside_day": float(np.mean((t >= lo) & (t < hi))),
                     "min_utc": str(C.datetime.fromtimestamp(t.min() / 1000, C.UTC)), "max_utc": str(C.datetime.fromtimestamp(t.max() / 1000, C.UTC))}
    f0 = sorted(C.LIQ_DIR.glob("year=*/month=*/*.parquet"))[0]
    typ = str(C.read_pq(f0, ["event_ts"]).schema["event_ts"])
    g = C.liq_raw(["event_ts", "known_ts"])
    o["liquidations"] = {"dtype": typ, "rows_raw": g.height}
    t = g["event_ts"].to_numpy()
    lag = (g["known_ts"].to_numpy() - t) / 1000
    o["liquidations"].update({"min_utc": str(C.datetime.fromtimestamp(t.min() / 1000, C.UTC)),
                              "max_utc": str(C.datetime.fromtimestamp(t.max() / 1000, C.UTC)),
                              "known_lag_s_median": float(np.median(lag)), "known_lag_s_p99": float(np.quantile(lag, 0.99))})
    return o


# ====================================================================== RB-1
def rb1() -> dict:
    from ai_trader.research.liqpit import build as LB
    from ai_trader.research.liqpit import common as LC
    from ai_trader.research.liqpit import micro as LM

    syms = sorted(set().union(*[set(C.read_pq(f, ["symbol"])["symbol"].unique().to_list())
                                for f in sorted(LC.MIN_DIR.glob("*.parquet"))]))
    log("rb1 symbols", len(syms))
    Es = []
    # LIQPIT read 24 symbols per scan of all 51 day files (build.minutes); here one day file at a time (same rows, same
    # sort), because the all-file scan exceeds --mb 600. as2_symbol is per symbol, so batching does not touch the results.
    files = sorted(LC.MIN_DIR.glob("*.parquet"))
    bt = 12
    for i in range(0, len(syms), bt):
        bs = syms[i:i + bt]
        m = pl.concat([C.read_pq(f, ["symbol", "ts", *LM.AS2_COLS], bs)
                       for f in files], how="vertical_relaxed").sort("symbol", "ts")
        for (s,), g in m.group_by("symbol", maintain_order=True):
            E, _K = LM.as2_symbol(s, g.select("ts", *LM.AS2_COLS))
            Es.append(E)
        del m
    split = LC.ms(LC.SPLIT)
    E = pl.concat(Es).with_columns(pl.when(pl.col("t") < split).then(pl.lit("A")).otherwise(pl.lit("B")).alias("part"))
    o = {}
    for nm, e in (("full", E), ("A", E.filter(pl.col("part") == "A")), ("B", E.filter(pl.col("part") == "B"))):
        o[nm] = {"n_events": e.height, "n_event_hours": int(len(np.unique(e["t"].to_numpy() // LC.MS_H))),
                 "n_symbols": e["symbol"].n_unique(), "h1_median": float(np.nanmedian(e["R1"].to_numpy())),
                 "h5_median": float(np.nanmedian(e["R5"].to_numpy()))}
    stored = None
    for line in (C.ROOT / "research" / "hypotheses_results.jsonl").read_text(encoding="utf-8").splitlines():
        if '"H-AS2"' in line:
            r = json.loads(line)
            if r.get("id") == "H-AS2":
                stored = r
    sm = stored["metrics"]
    exp = {"full": (123119, 866, 238, sm["full"]["h1"]["median"], sm["full"]["h5"]["median"]),
           "A": (20188, 284, 104, sm["A"]["h1"]["median"], sm["A"]["h5"]["median"]),
           "B": (102931, 582, 237, sm["B"]["h1"]["median"], sm["B"]["h5"]["median"])}
    chk = {}
    for nm, (ne, nh, ns, h1, h5) in exp.items():
        r = o[nm]
        chk[nm] = bool(r["n_events"] == ne and r["n_event_hours"] == nh and r["n_symbols"] == ns
                       and abs(r["h1_median"] - h1) < 1e-5 and abs(r["h5_median"] - h5) < 1e-5)
    cols = {"metrics_keys": sorted(sm.keys()), "full_keys": sorted(sm["full"].keys()), "h1_keys": sorted(sm["full"]["h1"].keys())}
    return {"reproduced": o, "stored_ts": stored["ts"], "exact": chk, "all_exact": all(chk.values()), "printed_columns": cols,
            "what_the_866_are": "distinct UTC clock hours holding >= 1 H-AS2 depth-withdrawal event (123,119 symbol-minute "
                                "events on 238 symbols), not liquidation cascades"}


def family(root: str) -> dict:
    from ai_trader.research import ledger

    return {"label": "adverse_selection", "ledger_family": ledger.family_of("adverse_selection", root=Path(root)),
            "root": "origin/main research/ledger/trials.yaml (copy)"}


# ====================================================================== pass 1 (counts only)
class Counter1:
    def __init__(self, win: C.Window, cfg: C.Cfg):
        self.win, self.cfg = win, cfg
        self.rows = []

    def __call__(self, S: C.Sym):
        inr = S.inrange
        thr = S.info["thr"]
        cand = np.array(sorted(thr), np.int64)
        tv = np.array([thr[i] for i in cand]) if len(cand) else np.zeros(0)
        liq, ln = S.info["liq"], S.info["liq_n"]
        with np.errstate(invalid="ignore"):
            h3 = cand[np.isfinite(tv) & (liq[cand] > tv) & (ln[cand] >= 3)] if len(cand) else cand
        ev3 = C.decluster(h3, self.cfg.decl)
        ev3 = ev3[S.cell[ev3] >= 0] if len(ev3) else ev3
        # refined |r| bins: balance of |r| between events and R10-eligible controls in the refined cells
        rb2 = C.qbins(S.M["absr"], inr, REFINED)
        cell2 = np.where((rb2 >= 0) & (S.cell >= 0), (S.cell // 1000) * 1000 + rb2 * 20 + (S.cell % 20), -1)
        v = S.cand & np.isfinite(S.M["R10"])
        L = int(cell2.max()) + 1 if cell2.max() >= 0 else 1
        cc = np.bincount(cell2[v & (cell2 >= 0)], minlength=L).astype(float)
        sa = np.bincount(cell2[v & (cell2 >= 0)], weights=S.M["absr"][v & (cell2 >= 0)], minlength=L)
        ev = S.ev
        c2 = cell2[ev]
        okr = np.isfinite(S.M["R10"][ev]) & (c2 >= 0)
        c2c = np.where(c2 >= 0, c2, 0)
        t = S.t[ev]
        part = np.full(len(ev), "", dtype=object)
        for nm, lo, hi in self.win.parts:
            part[(t >= C.ms(lo)) & (t < C.ms(hi))] = nm
        t3 = S.t[ev3]
        p3 = np.full(len(ev3), "", dtype=object)
        for nm, lo, hi in self.win.parts:
            p3[(t3 >= C.ms(lo)) & (t3 < C.ms(hi))] = nm
        self.rows.append({"symbol": S.sym, "ev3_A": int((p3 == "A").sum()), "ev3_B": int((p3 == "B").sum()),
                          "ev3_holes": int(np.isfinite(S.M["R10"][ev3]).sum()) if len(ev3) else 0,
                          "ev_ref_matched": int((okr & (cc[c2c] > 0)).sum()),
                          "ev_ref_absr_sum": float(np.nansum(np.where(okr & (cc[c2c] > 0), S.M["absr"][ev], 0))),
                          "ctl_ref_absr_sum": float(np.nansum(np.where(okr & (cc[c2c] > 0), sa[c2c] / np.maximum(cc[c2c], 1), 0))),
                          "n_cand": int(S.cand.sum()), "n_cand_R10": int(v.sum()),
                          "liq_minutes": int(((liq > 0) & inr).sum()), "inr_minutes": int(inr.sum())})


def summarise_pass1(res: dict, cnt: Counter1) -> dict:
    ev = res["events"]
    cov = res["cov"]
    X = pl.DataFrame(cnt.rows)
    o = {"n_flow_syms": res["n_flow_syms"], "n_liq_syms": res["n_liq_syms"], "n_used": res["n_used"],
         "liq_prints": res["liq_rows"], "l0_utc": str(C.datetime.fromtimestamp(res["l0_ms"] / 1000, C.UTC))}
    tier = pl.when(pl.col("symbol").is_in(list(C.MAJORS))).then(pl.lit("BTC/ETH")).otherwise(pl.lit("rest"))
    e = ev.with_columns(tier.alias("tier"))
    o["events_by_part_tier"] = e.group_by("part", "tier").agg(pl.len().alias("n"), pl.col("hole").sum().alias("holes"),
                                                              (pl.col("liq_n") == 1).sum().alias("single_print"),
                                                              pl.col("R10_nc").gt(0).sum().alias("R10_matched"),
                                                              pl.col("P_nc").gt(0).sum().alias("P_matched")).sort("part", "tier").to_dicts()
    o["events_total"] = ev.height
    o["events_single_print_share"] = float((ev["liq_n"] == 1).mean()) if ev.height else None
    o["events_hole_share"] = float(ev["hole"].mean()) if ev.height else None
    o["events_symbols"] = ev["symbol"].n_unique() if ev.height else 0
    o["event_symbol_days"] = ev.select("symbol", "day").n_unique() if ev.height else 0
    o["events_per_part_symbol_days"] = ev.group_by("part").agg(pl.struct("symbol", "day").n_unique().alias("sd")).to_dicts()
    o["match"] = {}
    for m in ("R10", "P", "PH", "RS10", "R100", "O10"):
        v = int(ev[f"{m}_v"].sum())
        mt = int(ev[f"{m}_e" if m not in C.P_PAIRS else f"{C.P_PAIRS[m][0]}_e"].is_not_nan().sum())
        o["match"][m] = {"defined_at_event": v, "matched": mt, "match_rate": mt / v if v else None}
    o["match_by_part"] = {p: {m: int(ev.filter(pl.col("part") == p)[f"{m}_e" if m not in C.P_PAIRS else f"{C.P_PAIRS[m][0]}_e"]
                                     .is_not_nan().sum()) for m in ("R10", "P")} for p in ("A", "B")}
    # balance on the R10 pool (decile design)
    okb = ev.filter(pl.col("absr_R_e").is_not_nan() & pl.col("absr_R_c").is_not_nan())
    o["balance_decile"] = {"n": okb.height, "ev_mean_absr": float(okb["absr_R_e"].mean()) if okb.height else None,
                           "ctl_mean_absr": float(okb["absr_R_c"].mean()) if okb.height else None}
    if okb.height:
        o["balance_decile"]["ratio"] = o["balance_decile"]["ev_mean_absr"] / o["balance_decile"]["ctl_mean_absr"]
    nref = int(X["ev_ref_matched"].sum())
    o["balance_refined"] = {"n": nref, "ev_mean_absr": float(X["ev_ref_absr_sum"].sum() / max(nref, 1)),
                            "ctl_mean_absr": float(X["ctl_ref_absr_sum"].sum() / max(nref, 1))}
    o["balance_refined"]["ratio"] = o["balance_refined"]["ev_mean_absr"] / max(o["balance_refined"]["ctl_mean_absr"], 1e-18)
    o["min_n3"] = {"A": int(X["ev3_A"].sum()), "B": int(X["ev3_B"].sum()), "holes": int(X["ev3_holes"].sum())}
    o["liq_minute_share"] = float(X["liq_minutes"].sum() / max(X["inr_minutes"].sum(), 1))
    c = cov.group_by("part").agg(pl.col("minutes").sum(), pl.col("present").sum(), pl.col("good").sum())
    o["coverage"] = [{**r, "present_share": r["present"] / r["minutes"], "good_share": r["good"] / r["minutes"]} for r in c.sort("part").to_dicts()]
    ev_syms = ev["symbol"].unique().to_list() if ev.height else []
    cs = cov.filter(pl.col("symbol").is_in(ev_syms)).group_by("part").agg(pl.col("minutes").sum(), pl.col("good").sum())
    o["coverage_event_symbols"] = [{**r, "good_share": r["good"] / r["minutes"]} for r in cs.sort("part").to_dicts()]
    if ev.height:
        sp = ev.with_columns(tier.alias("tier")).group_by("tier").agg(
            pl.col("span").quantile(0.1).alias("q10"), pl.col("span").median().alias("q50"), (pl.col("span") < 25).mean().alias("lt25"))
        o["span_at_events"] = sp.to_dicts()
    o["n_cand"] = int(X["n_cand"].sum())
    o["n_cand_R10"] = int(X["n_cand_R10"].sum())
    return o


def decide(p1: dict, cfg: C.Cfg) -> tuple[C.Cfg, list[str]]:
    """Registered-before-registration decision rules (stated here, applied to counts only):
    (a) single prints: if more than half of the literal rule's events are one print, the literal p99 (zeros included) is
        miscalibrated for thin books (p99 = 0: any print is a 'burst') -> min_n = 3 (features.flow_anomaly's cluster rule,
        the desk's R-FLOW-2 event definition);
    (b) size match: if events' mean |r| exceeds their matched controls' by > 25 % with deciles, the top decile is too coarse
        -> refined edges (deciles to 0.9, then 0.95, 0.99)."""
    notes = []
    if p1["events_single_print_share"] is not None and p1["events_single_print_share"] > 0.5:
        cfg = replace(cfg, min_n=3)
        notes.append(f"fix (a): {p1['events_single_print_share']:.2f} of literal events are single prints -> min_n = 3")
    r = p1["balance_decile"].get("ratio")
    if r is not None and r > 1.25:
        cfg = replace(cfg, rbin=REFINED)
        notes.append(f"fix (b): decile |r| balance ratio {r:.2f} > 1.25 -> refined bins (refined ratio "
                     f"{p1['balance_refined']['ratio']:.2f})")
    return cfg, notes


# ====================================================================== pass 2 (null worlds)
def f4_rows_as_events(wr: pl.DataFrame) -> pl.DataFrame:
    r = wr.filter(pl.col("ok"))
    a = r.filter(pl.col("metric") == "R10").select("symbol", "day", "part", pl.col("x0").alias("R10_e"), pl.col("c0").alias("R10_c"))
    b = r.filter(pl.col("metric") == "P").select("symbol", "day", "part", pl.col("x0").alias("mm_e"), pl.col("x1").alias("m2_e"),
                                                 pl.col("c0").alias("mm_c"), pl.col("c1").alias("m2_c"))
    return a, b


def pass2(win: C.Window, cfg: C.Cfg) -> dict:
    res = C.process(win, cfg, names=("R10", "P"), W=W, keep_rows=True, log=log)
    ws = res["worlds"]
    parts = [p[0] for p in win.parts]
    rng = np.random.default_rng(C.SEED + 3)
    a, b = f4_rows_as_events(res["wrows"])
    out = {"n_events": res["events"].height}
    for name, rows, sign, deltas in (("R10", a, 1, (0.05, 0.10, 0.15, 0.20)), ("P", b, -1, (0.10, 0.20, 0.30, 0.50))):
        fam = {}
        per = {}
        for f in ("F1", "F2", "F4"):
            s = ws[(name, f)]                         # (W, parts, k)
            pooled = C.stat_from_sums(name, s.sum(1))
            fam[f] = pooled
            per[f] = {p: C.stat_from_sums(name, s[:, j]) for j, p in enumerate(parts)}
            per[f]["n_mean"] = float(s[:, :, -1].sum(1).mean())
        fam["F3"] = C.cluster_boot(rows, name, B3, rng)
        L = C.lines(fam)
        lo, hi = L["lo"], L["hi"]
        # false rates of the rule on F1 / F4 worlds (their own mean as the truth), and of a naive iid-t rule
        fr = {}
        for f in ("F1", "F4"):
            x, xa, xb = fam[f], per[f][parts[0]], per[f][parts[1]]
            mu = np.nanmean(x)
            calls = [C.verdict(x[w] - mu, [xa[w] - mu, xb[w] - mu], lo, hi, sign) for w in range(len(x))]
            fr[f] = {"support": float(np.mean([c == "supports" for c in calls])),
                     "contradict": float(np.mean([c == "contradicts" for c in calls]))}
        # naive: iid t on F4 world 0's pseudo rows vs 0 (R only)
        if name == "R10" and rows.height > 10:
            d = (rows["R10_e"] - rows["R10_c"]).to_numpy()
            fr["naive_t_world0"] = float(d.mean() / (d.std(ddof=1) / math.sqrt(len(d))))
            fr["naive_t_rule"] = "|t| > 1.96 on iid pseudo-event rows (single family); its false rate over F4 worlds below"
            sd_iid = d.std(ddof=1) / math.sqrt(len(d))
            x = fam["F4"] - np.nanmean(fam["F4"])
            fr["naive_iid_false_rate"] = float(np.mean(np.abs(x) > 1.96 * sd_iid))
            fr["iid_se"] = float(sd_iid)
        # planted power on F4 worlds (linear in the planted effect), x 0.5 haircut
        pw = {}
        x, xa, xb = fam["F4"], per["F4"][parts[0]], per["F4"][parts[1]]
        mu, mua, mub = np.nanmean(x), np.nanmean(xa), np.nanmean(xb)
        for dl in deltas:
            eff = sign * dl
            calls = [C.verdict(x[w] - mu + eff, [xa[w] - mua + eff, xb[w] - mub + eff], lo, hi, sign) for w in range(len(x))]
            raw = float(np.mean([c == "supports" for c in calls]))
            pw[str(dl)] = {"raw": raw, "x0.5": 0.5 * raw}
        # IP-1: later read (2027 H1 ~ 180 days vs this window's event count), normal approximation
        sd = float(np.nanstd(x))
        sda, sdb = float(np.nanstd(xa)), float(np.nanstd(xb))
        days_main = (win.ev_hi - win.ev_lo).days
        k = 180 / days_main
        from scipy.stats import norm
        lp = {}
        for dl in deltas:
            hl = max(abs(lo), abs(hi)) / math.sqrt(k)
            sl = sd / math.sqrt(k)
            sq = math.sqrt(sda ** 2 + sdb ** 2) / 2 / math.sqrt(k) * math.sqrt(2)   # each quarter ~ half the events
            p = norm.cdf((dl - hl) / sl) * norm.cdf(dl / sq) ** 2
            lp[str(dl)] = {"raw": float(p), "x0.5": float(0.5 * p)}
        out[name] = {"lines": L, "per_part_sd": {f: {p: float(np.nanstd(per[f][p])) for p in parts} for f in ("F1", "F2", "F4")},
                     "n_valid_mean": {f: per[f]["n_mean"] for f in ("F1", "F2", "F4")}, "f3_rows": rows.height,
                     "false_rates": fr, "power": pw, "later_power": lp, "later_scale": k}
    out["cov"] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--step", choices=["rb1", "main"], required=True)
    ap.add_argument("--reuse-v1", action="store_true", help="reuse premise_v1.json's literal and fix (a, b) counts")
    a = ap.parse_args()
    if a.step == "rb1":                         # its own job (memory): data/research/bookres/premise_rb1.json
        r = rb1()
        log("rb1", json.dumps(C.jsonable(r["reproduced"])), r["exact"])
        C.save("premise_rb1.json", {"rb1": r, "log": LOG})
        return
    o = {"spec": "research/ideation/2027-01-02f_candidates.md (9f38253) section 6 items 4 / 7, section 7 row 6, section 1 PS-1(d) / RB-1"}
    o["rb1"] = json.loads(C.out("premise_rb1.json").read_text(encoding="utf-8"))["rb1"]
    o["units"] = units()
    log("units", json.dumps(C.jsonable(o["units"]))[:900])
    o["family"] = family(a.root)
    log("family", o["family"])
    cfg0 = C.Cfg()
    prev = C.DATA / "premise_v1.json"            # the first full run (fixes a, b; its pass 2 is superseded by fix c)
    if a.reuse_v1 and prev.exists():
        v1 = json.loads(prev.read_text(encoding="utf-8"))
        o["pass1"], o["pass1_fixab"], o["pass2_v1_superseded"] = v1["pass1"], v1["pass1_final"], v1["pass2"]
        cfg, notes = decide(o["pass1"], cfg0)
        o["cfg0"], o["cfg"], o["fixes"] = asdict(cfg0), asdict(cfg), notes
        log("reused premise_v1.json pass1 / fixab", notes)
    else:
        cnt = Counter1(C.MAIN, cfg0)
        r1 = C.process(C.MAIN, cfg0, W=None, on_symbol=cnt, log=log)
        o["pass1"] = summarise_pass1(r1, cnt)
        log("pass1", json.dumps(C.jsonable(o["pass1"]))[:3000])
        cfg, notes = decide(o["pass1"], cfg0)
        o["cfg0"], o["cfg"], o["fixes"] = asdict(cfg0), asdict(cfg), notes
        log("cfg", o["cfg"], notes)
        del r1
    if cfg != cfg0:
        if "pass1_fixab" not in o:
            cnt2 = Counter1(C.MAIN, cfg)
            r1b = C.process(C.MAIN, cfg, W=None, on_symbol=cnt2, log=log)
            o["pass1_fixab"] = summarise_pass1(r1b, cnt2)
            log("pass1_fixab", json.dumps(C.jsonable(o["pass1_fixab"]))[:3000])
            del r1b
        # (c) the spec's cell (hour-of-week x |r| bin x D0 decile, per symbol) on 54 days leaves most events without a
        # control: if fewer than half of the R10-defined events are matched, match on 4-hour block of the UTC day x weekend
        # flag and D0 quintiles, and refine the |r| tail further (0.995, 0.999), then recount
        mr = o["pass1_fixab"]["match"]["R10"]["match_rate"]
        if mr is not None and mr < 0.5:
            cfg = replace(cfg, tod=4, dbin=(0.2, 0.4, 0.6, 0.8), rbin=REFINED2)
            notes.append(f"fix (c): R10 match rate {mr:.3f} < 0.5 under the spec's cell -> 4-hour block x weekend, D0 "
                         "quintiles, |r| edges to 0.995 / 0.999")
            o["cfg"], o["fixes"] = asdict(cfg), notes
            cnt3 = Counter1(C.MAIN, cfg)
            r1c = C.process(C.MAIN, cfg, W=None, on_symbol=cnt3, log=log)
            o["pass1_final"] = summarise_pass1(r1c, cnt3)
            log("pass1_final", json.dumps(C.jsonable(o["pass1_final"]))[:3000])
            del r1c
        else:
            o["pass1_final"] = o["pass1_fixab"]
        log("cfg final", o["cfg"], notes)
    o["pass2"] = pass2(C.MAIN, cfg)
    log("pass2", json.dumps(C.jsonable(o["pass2"]))[:4000])
    o["log"] = LOG
    C.save("premise.json", o)
    log("saved data/research/bookres/premise.json")


if __name__ == "__main__":
    main()
