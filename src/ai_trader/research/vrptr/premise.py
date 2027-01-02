"""D-VRPTR-P (VRPTR premise; descriptive): RB-1 reproductions, the front-end states built point in time, coverage per era (structural
breaks), class counts and on-shares (no R168 contrast, no gated-book difference), PS-1(d) nulls and IP-1 power for MEC-IVTS-TRGATE and
OVL-IVTS-GATE, committed alone before registration and before any VRPTR statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.vrptr.premise r a g assemble

r  RB-1 on the option and DVOL inputs: (i) OPTREL's w1 rebuilt in memory by O6F's estimator (optw3.common.Ctx3('BTC') +
   o6fomc.build.fix_ext, o6fomc.build.price_day for every day 2020-01-01 .. o6fomc.build.LAST; nothing written) equals
   data/research/optrel/days_BTC.parquet exactly, and OPTREL's file equals O6F's rows on O6F's days (OPTREL's RB-1 restated);
   (ii) the lake's DVOL (deribit dvol_close, BTC) under the B view equals FEEDQA's frozen input frame on every common key, DCHK19b's
   late-key table holds the DVOL late keys its late_keys.json states, and the W view (dchk19b.wrap.adjust, frozen) moves exactly those
   rows' known_ts; (iii) the 25d RR history search (lake deribit_svi iv_rr25_30, the daily 08:00 fit WS08 read; W view).
a  RB-1 on the stream: EDGE20's counts (closed 560 / 469 / 790 / 131), SIDEH's pilot counts (BTC / ETH / SOL closed trades by side
   and era, as IDEATION-25's pilot printed from SIDEH's frozen trades.npz), OIEXH's open-state counts (states, trades, finite R72 per
   era from oiexh/premise_a.json) and common.r_h at 72 h equal to oiexh.common.r72 on every state. The daily state table (w1's fit
   known by 08:00; RV24; S; the arms), coverage and on-shares per era, class counts per segment (S and arms; no R168 contrast).
   PS-1(d) for MEC-IVTS-TRGATE: families A (S's day-class series shifted by >= 90 days, circular; centred 30-day block resampling,
   both signs), B (circular re-pairing B 30 / 90, both signs), C (raw shifted worlds, both signs and one-sided), RW (stop-geometry
   random-walk price worlds: each calendar day's hourly bar moves of every coin sign-flipped together with probability 1/2; raw, both
   signs and one-sided). Registered lines: lo = the smallest q05, hi = the largest q95 over the families. Out-of-design checks: 60 fresh
   shifts (raw; the first 20 also resampled) and 40 fresh RW worlds; a bare normal t's false rates. IP-1 power at D = +0.10 / +0.20 /
   +0.30 R168 (pre-stated +0.20), the smallest over the families (delta added to LOW states), joint IS and DCHK22's 0.5 haircut.
g  PS-1(d) for OVL-IVTS-GATE on EDGE20's 3-slot book (sector clause, btc_beta): placebo gates G1 (S's day-class series shifted by
   >= 90 days; the gate = its HIGH days) and G2 (run-length-matched random gates); per cell (E1, E2, E3, HO, pooled IS) the studentized
   t of D = S_gated - S_ungated; lines = the widest q05 / q95 over G1 and G2; out-of-design false rates on fresh worlds; the bare
   normal t's and a bare D > 0 rule's false rates; IP-1 power at +0.01 / +0.02 / +0.04 R per day (pre-stated +0.02). The real gate's
   on-fraction and run lengths only (no gated-book difference on the real gate).
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.oiexh import common as O

from . import common as C

RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}
# IDEATION-25's pilot (section 2), from SIDEH's frozen trades.npz: closed (long, short) by era
RB1_SIDEH = {"BTCUSDT": {"E1": (14, 19), "E2": (13, 12), "E3": (18, 17), "HO": (5, 4)},
             "ETHUSDT": {"E1": (13, 20), "E2": (15, 16), "E3": (18, 19), "HO": (3, 2)},
             "SOLUSDT": {"E1": (15, 19), "E2": (16, 13), "E3": (19, 23), "HO": (4, 3)}}
SEG4 = ("E1", "E2", "E3", "HO")


def _load():
    st = B.stream()
    closed, opened = B.walk(st)
    C.log(f"[premise] stream {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


# ============================================================================ r: option / DVOL inputs
def part_r() -> dict:
    import polars as pl

    from ai_trader.research.o6fomc import build as OB
    from ai_trader.research.optw3 import common as CM

    out: dict = {}
    # (i) w1 rebuilt in memory
    ctx = CM.Ctx3("BTC")
    n_ext = OB.fix_ext(ctx)
    d, rows = date(2020, 1, 1), []
    while d <= OB.LAST:
        pr = OB.price_day(ctx, d)
        if pr is not None:
            rows.append({"day": pr["day"], "ok": bool(pr.get("ok")), "w1": pr.get("w1")})
        d += timedelta(days=1)
    del ctx
    f = pl.read_parquet(C.DAYS_FILE).select("day", "ok", "w1")
    ref = {r["day"]: r for r in f.iter_rows(named=True)}
    n_pairs, n_ok_agree, md, missing = 0, 0, 0.0, 0
    for r in rows:
        q = ref.get(r["day"])
        if q is None:
            missing += 1
            continue
        n_ok_agree += int(bool(q["ok"]) == r["ok"])
        if r["w1"] is not None and q["w1"] is not None and r["w1"] > 0 and q["w1"] > 0 and np.isfinite(r["w1"]) and np.isfinite(q["w1"]):
            n_pairs += 1
            md = max(md, abs(math.log(r["w1"]) - math.log(q["w1"])))
    out["w1_rebuild"] = {"rows_rebuilt": len(rows), "rows_file": f.height, "missing_in_file": missing, "ok_agree": n_ok_agree, "w1_pairs": n_pairs,
                         "max_abs_log_diff": md, "ext_rows_added": n_ext, "last": str(OB.LAST)}
    o6 = pl.read_parquet(C.ROOT / "data" / "research" / "o6fomc" / "days_BTC.parquet").select("day", "w1")
    j = o6.join(f.select("day", pl.col("w1").alias("w1_r")), on="day", how="left").filter(pl.col("w1").is_not_null() & pl.col("w1_r").is_not_null()
                                                                                          & (pl.col("w1") > 0) & (pl.col("w1_r") > 0))
    out["w1_vs_o6f"] = {"o6f_days": o6.height, "pairs": j.height, "max_abs_log_diff": float((j["w1"].log() - j["w1_r"].log()).abs().max()) if j.height else None}
    C.log("[r] w1", out["w1_rebuild"], out["w1_vs_o6f"])
    # (ii) DVOL: B view vs FEEDQA's frozen input; late keys; W moves
    from ai_trader.research.dchk19b import wrap as W
    from ai_trader.storage.lake import Lake

    lk = Lake()
    lk.con.execute("SET threads = 1")
    lk.con.execute("SET memory_limit = '512MB'")
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    dv = lk.read_asof("alt_series", now, filters={"source": "deribit", "series_id": "dvol_close"})
    fq = pl.read_parquet(C.ROOT / "data" / "research" / "feedqa" / "inputs" / "dvol.parquet")
    key = [k for k in ("entity", "event_ts") if k in fq.columns]
    cols_fq = fq.columns
    tz = pl.Datetime("us", "UTC")
    a = dv.select("entity", pl.col("event_ts").cast(tz), pl.col("value").alias("v_lake"))
    b = fq.select(*(["entity"] if "entity" in cols_fq else []), pl.col("event_ts").cast(tz), pl.col("value").alias("v_fq"))
    jj = b.join(a, on=key, how="left")
    common = jj.filter(pl.col("v_lake").is_not_null())
    late = W.load_late()["alt_series"]
    lk_dv = late.filter((pl.col("source") == "deribit") & (pl.col("series_id") == "dvol_close"))
    lkj = json.loads((C.ROOT / "data" / "research" / "dchk19b" / "late_keys.json").read_text(encoding="utf-8"))
    cnt: dict = __import__("collections").defaultdict(int)
    wv = W.adjust(dv, "alt_series", now, "W", late, None, cnt)
    moved = wv.join(dv.select("entity", "event_ts", pl.col("known_ts").alias("k0")), on=["entity", "event_ts"], how="left").filter(pl.col("known_ts") != pl.col("k0"))
    out["dvol"] = {"feedqa_rows": fq.height, "feedqa_cols": cols_fq, "common": common.height, "feedqa_missing_in_lake": int(jj.height - common.height),
                   "max_abs_diff": float((common["v_fq"] - common["v_lake"]).abs().max()) if common.height else None,
                   "late_keys_table": lk_dv.height, "late_keys_json": lkj["late_alt_by_cls"].get("alt:deribit_dvol"),
                   "late_keys_btc": int(lk_dv.filter(pl.col("entity") == "BTC").height), "w_rows_moved": moved.height, "rows_B": dv.height, "rows_W": wv.height,
                   "adjust_counts": cnt}
    C.log("[r] dvol", out["dvol"])
    # (iii) 25d RR history
    rr, rr_info = C.read_alt_w("deribit_svi", "iv_rr25_30")
    yrs = {}
    for e in rr["event_ms"]:
        y = datetime.fromtimestamp(int(e) / 1000, UTC).year
        yrs[y] = yrs.get(y, 0) + 1
    hh = np.unique((rr["event_ms"] % C.DAY) // C.H1, return_counts=True)
    out["rr25"] = {**rr_info, "rows_by_year": yrs, "event_hours": {int(k): int(v) for k, v in zip(*hh, strict=True)},
                   "known_minus_event_min_q50_q90_max": [float(np.percentile((rr["known_ms"] - rr["event_ms"]) / 6e4, q)) for q in (50, 90, 100)]}
    C.log("[r] rr25", out["rr25"])
    C.save("premise_r.json", out)
    return out


# ============================================================================ a
def _states(st: dict) -> tuple[dict, dict]:
    dvol, dinfo = C.read_alt_w("deribit", "dvol_close")
    rr, rinfo = C.read_alt_w("deribit_svi", "iv_rr25_30")
    S = C.build_states(st, dvol=dvol, rr=rr)
    return S, {"dvol": dinfo, "rr": rinfo}


def save_states(S: dict) -> None:
    import polars as pl

    cols = {"day": S["grid"], "w1": S["w1"], "w1_pit": S["w1_pit"], "rv24": S["rv24"], "S": S["S"], "dvol": S["dvol"], "slope": S["slope"],
            "rv30": S["rv30"], "vrp": S["vrp"], "rr": S["rr"], "seg": S["seg"].astype(str), "cls_S_pooled": S["cls_S_pooled"]}
    for v in C.VARS:
        cols[f"cls_{v}"] = S[f"cls_{v}"]
        cols[f"pct_{v}"] = S[f"pct_{v}"]
    pl.DataFrame(cols).write_parquet(C.guard(C.OUT / "states.parquet"))


def part_a() -> dict:
    rng = np.random.default_rng(C.SEED)
    st, closed, opened = _load()
    trades = closed + opened
    # ---- RB-1: EDGE20's counts, SIDEH's pilot counts
    pa20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_a.json").read_text(encoding="utf-8"))
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    rb_e = {e: {"closed": int(((ent >= C.ERAS[e][0]) & (ent < C.ERAS[e][1])).sum()), "closed_stored": pa20["counts"][e]["closed"],
                "open": sum(C.ERAS[e][0] <= o["entry_ms"] < C.ERAS[e][1] for o in opened), "open_stored": pa20["counts"][e]["open"]} for e in SEG4}
    rb_s = {}
    for s, ref in RB1_SIDEH.items():
        rb_s[s] = {}
        for e in SEG4:
            lo, hi = C.ERAS[e]
            tt = [t for t in closed if t["symbol"] == s and lo <= t["entry_ms"] < hi]
            mine = (sum(int(t["side"]) > 0 for t in tt), sum(int(t["side"]) < 0 for t in tt))
            rb_s[s][e] = {"mine": mine, "pilot": ref[e], "equal": tuple(mine) == tuple(ref[e])}
    C.log("[a] RB-1 EDGE20", rb_e, "SIDEH", {s: {e: v["equal"] for e, v in d.items()} for s, d in rb_s.items()})
    # ---- the panel (R168, R72 replica), RB-1 against OIEXH
    P = C.panel(st, trades, with_beta=True, with_r72=True)
    pao = json.loads((C.ROOT / "data" / "research" / "oiexh" / "premise_a.json").read_text(encoding="utf-8"))
    rb_o, r72_eq = {}, True
    era_o = O.era_of(P["t"])
    for e in SEG4:
        m = era_o == e
        mine = {"states": int(m.sum()), "trades": int(len(np.unique(P["trade"][m]))), "R72_finite": int(np.isfinite(P["R72"][m]).sum())}
        ref = {k: pao["counts"][e][k] for k in ("states", "trades", "R72_finite")}
        rb_o[e] = {"mine": mine, "stored": ref, "equal": mine == ref}
    for n, tr in enumerate(trades):
        mm = P["trade"] == n
        if not mm.any():
            continue
        ref = O.r72(tr, st["data"][tr["symbol"]], P["idx"][mm])
        mine = P["R72"][mm]
        if not (np.array_equal(np.isfinite(ref), np.isfinite(mine)) and np.array_equal(ref[np.isfinite(ref)], mine[np.isfinite(mine)])):
            r72_eq = False
    C.log("[a] RB-1 OIEXH", {e: v["equal"] for e, v in rb_o.items()}, "r72 replica", r72_eq, "states", len(P["t"]))
    # ---- the daily states
    S, info = _states(st)
    save_states(S)
    grid, d0 = S["grid"], S["d0"]
    ok_rows = np.isfinite(S["w1"])
    cov = {}
    for e in C.SEGS:
        md = S["seg"] == e
        cov[e] = {"days": int(md.sum()), "w1_ok": int((ok_rows & md).sum()), "w1_pit": int((np.isfinite(S["w1_pit"]) & md).sum()),
                  "w1_not_pit": int((ok_rows & ~S["pit_fit"] & md).sum()), "rv24": int((np.isfinite(S["rv24"]) & md).sum()),
                  "S": int((np.isfinite(S["S"]) & md).sum()), "dvol": int((np.isfinite(S["dvol"]) & md).sum()), "rr": int((np.isfinite(S["rr"]) & md).sum()),
                  **{f"classed_{v}": int(((S[f"cls_{v}"] != C.NA) & md).sum()) for v in C.VARS},
                  **{f"on_share_{v}": {C.LABELS[k]: float(((S[f"cls_{v}"] == k) & md).sum() / max(1, ((S[f"cls_{v}"] != C.NA) & md).sum())) for k in (C.LOW, C.MID, C.HIGH)}
                     for v in C.VARS},
                  "S_q10_q50_q90": [float(np.nanpercentile(S["S"][md], q)) for q in (10, 50, 90)] if np.isfinite(S["S"][md]).any() else None,
                  "ln_w1_q50": float(np.nanmedian(np.log(S["w1_pit"][md]))) if np.isfinite(S["w1_pit"][md]).any() else None,
                  "ln_rv24_q50": float(np.nanmedian(np.log(S["rv24"][md][S["rv24"][md] > 0]))) if (S["rv24"][md] > 0).any() else None}
    # persistence of the classes (outcome-free): mean run length of HIGH / LOW days, lag-1 agreement
    pers = {}
    for v in C.VARS:
        c = S[f"cls_{v}"]
        rr_ = C.runs(c == C.HIGH)
        rl = C.runs(c == C.LOW)
        pers[v] = {"high_run_mean": float(np.mean([n for x, n in rr_ if x])) if any(x for x, _ in rr_) else None,
                   "low_run_mean": float(np.mean([n for x, n in rl if x])) if any(x for x, _ in rl) else None,
                   "lag1_same": float(np.mean((c[1:] == c[:-1])[(c[1:] != C.NA) & (c[:-1] != C.NA)]))}
    cor = {}
    for a_ in C.VARS:
        for b_ in C.VARS:
            if a_ < b_:
                ok = np.isfinite(S[f"pct_{a_}"]) & np.isfinite(S[f"pct_{b_}"])
                cor[f"{a_}~{b_}"] = float(np.corrcoef(S[f"pct_{a_}"][ok], S[f"pct_{b_}"][ok])[0, 1]) if ok.sum() > 30 else None
    C.log("[a] coverage", cov, "persistence", pers, "pct corr", cor)
    # ---- labels on states
    lab = {v: C.labels_at(S[f"cls_{v}"], d0, P["t"]) for v in C.VARS}
    lab["S_pooled"] = C.labels_at(S["cls_S_pooled"], d0, P["t"])
    lab["rr_aligned"] = C.aligned(lab["rr"], P["side"])
    y = P["R"]
    seg = P["seg"]
    cnt = {}
    for e in C.SEGS:
        m = seg == e
        cnt[e] = {"states": int(m.sum()), "trades": int(len(np.unique(P["trade"][m]))), "R168_finite": int(np.isfinite(y[m]).sum()),
                  "by_class_S": {C.LABELS[k]: int(((lab["S"] == k) & m).sum()) for k in C.LABELS},
                  "by_class_S_R168_finite": {C.LABELS[k]: int(((lab["S"] == k) & m & np.isfinite(y)).sum()) for k in (C.LOW, C.HIGH)},
                  "coverage_S": float((lab["S"][m] != C.NA).mean()) if m.any() else None,
                  "low_longs_shorts": [int(((lab["S"] == C.LOW) & m & (P["side"] > 0)).sum()), int(((lab["S"] == C.LOW) & m & (P["side"] < 0)).sum())],
                  "high_longs_shorts": [int(((lab["S"] == C.HIGH) & m & (P["side"] > 0)).sum()), int(((lab["S"] == C.HIGH) & m & (P["side"] < 0)).sum())],
                  "arms_low_high": {v: [int(((lab[v] == C.LOW) & m & np.isfinite(y)).sum()), int(((lab[v] == C.HIGH) & m & np.isfinite(y)).sum())]
                                    for v in ("slope", "vrp", "rr_aligned", "S_pooled")},
                  "distinct_low_days": int(len(np.unique(C.day_of_state(P["t"][m & (lab["S"] == C.LOW)])))),
                  "distinct_high_days": int(len(np.unique(C.day_of_state(P["t"][m & (lab["S"] == C.HIGH)])))),
                  "blocks": int(len(np.unique(C.block_ids(P["t"][m], C.ERAS[e][0])))) if m.any() else 0,
                  "hedged_finite": int((np.isfinite(C.hedged(P)) & m).sum()), "Rfix_finite": int((np.isfinite(P["Rfix"]) & m).sum())}
    C.log("[a] counts", cnt)
    # ---- PS-1(d), MEC
    cls = S["cls_S"]
    valid = np.flatnonzero(cls != C.NA)
    span_d = int(valid[-1] - valid[0] + 1)
    shifts = [int(x) for x in rng.integers(C.PLACEBO_MIN_D, span_d - C.PLACEBO_MIN_D, size=C.N_RAW)]
    shifts_ood = [int(x) for x in np.random.default_rng(C.SEED + 999).integers(C.PLACEBO_MIN_D, span_d - C.PLACEBO_MIN_D, size=C.N_PLACEBO_OOD)]
    pl_lab = [C.labels_at(C.shift_grid(cls, k), d0, P["t"]) for k in shifts + shifts_ood]
    C.log("[a] placebo labels", len(pl_lab), "span_d", span_d)
    segm = {e: seg == e for e in C.SEGS}
    blocks = {e: C.seg_blocks(P["t"][segm[e]], e) for e in C.SEGS}
    # RW worlds: per world, per segment t at delta 0 and at each power effect (delta added to LOW states)
    prep = C.rw_prep(st, P)
    dmin = int(min(int(q["day"].min()) for q in prep.values()))
    dmax = int(max(int(q["day"].max()) for q in prep.values()))
    rw_t = {e: {"0": [], **{str(eff): [] for eff in C.EFFECTS_MEC}} for e in C.SEGS}
    rw_raw = {e: [] for e in C.SEGS}
    rw_ood = {e: [] for e in C.SEGS}
    rng_rw = np.random.default_rng(C.SEED + 77)
    for w in range(C.N_RW + C.N_RW_OOD):
        sg = np.where(rng_rw.random(dmax - dmin + 1) < 0.5, -1.0, 1.0)
        Rw = C.rw_world(prep, len(y), lambda dd, sg=sg: sg[dd - dmin])
        Rw = np.where(np.isfinite(y), Rw, np.nan)
        for e in C.SEGS:
            m = segm[e]
            blk, G = blocks[e]
            if G < 2:
                continue
            cb = C.contrast_blocks(blk, lab["S"][m], Rw[m], G, C.LOW, C.HIGH)
            D_, t_ = C.contrast_t(*cb)
            if w < C.N_RW:
                rw_raw[e].append((float(D_[0]), float(t_[0])))
                for eff in C.EFFECTS_MEC:
                    cb2 = cb.copy()
                    cb2[1] += eff * cb2[0]
                    rw_t[e][str(eff)].append(float(C.contrast_t(*cb2)[1][0]))
            else:
                rw_ood[e].append((float(D_[0]), float(t_[0])))
        if w % 25 == 0:
            C.log(f"[a] RW world {w}")
    null_m, power_m, tn_m = {}, {}, {}
    for k_e, e in enumerate(C.SEGS):
        m = segm[e]
        blk, G = blocks[e]
        if G < 4 or min(int(((lab["S"] == k) & m & np.isfinite(y)).sum()) for k in (C.LOW, C.HIGH)) < 30:
            null_m[e] = {"skipped": True, "blocks": G}
            continue
        ym, tm, labm = y[m], P["t"][m], lab["S"][m]
        rng_e = np.random.default_rng(C.SEED + 300 + k_e)
        fam, fam_cc, tA = {}, [], []
        for j in range(C.N_PLACEBO):
            cc = C.centred(C.contrast_blocks(blk, pl_lab[j][m], ym, G, C.LOW, C.HIGH))
            fam_cc.append(cc)
            tA.append(C.resample_t(cc, C.N_BOOT_PLACEBO, rng_e))
        tA = np.concatenate(tA)
        fam["placebo"] = np.concatenate([tA, -tA])
        sp = (tm.max() - tm.min()) / C.DAY
        nsh = {}
        for Bd in C.REPAIR_B:
            Bc = min(Bd, sp / 4)
            tb, nk = C.repair_worlds(tm, labm, ym, blk, G, Bc)
            fam[f"repair_{Bd}"] = np.concatenate([tb, -tb])
            nsh[f"repair_{Bd}"] = {"B_days": float(Bc), "admissible_shifts": nk}

        def raw_of(js, m=m, blk=blk, G=G, ym=ym):
            r = []
            for j in js:
                D_, t_ = C.contrast_t(*C.contrast_blocks(blk, pl_lab[j][m], ym, G, C.LOW, C.HIGH))
                r.append((float(D_[0]), float(t_[0])))
            return np.asarray(r)

        raw = raw_of(range(C.N_RAW))
        raw_ood = raw_of(range(C.N_RAW, C.N_RAW + C.N_PLACEBO_OOD))
        rwr = np.asarray(rw_raw[e])
        rwo = np.asarray(rw_ood[e])
        fam["placebo_raw"] = np.concatenate([raw[:, 1], -raw[:, 1]])
        fam["placebo_raw_onesided"] = raw[:, 1].copy()
        fam["rw"] = np.concatenate([rwr[:, 1], -rwr[:, 1]])
        fam["rw_onesided"] = rwr[:, 1].copy()
        fin = {kk: v[np.isfinite(v)] for kk, v in fam.items()}
        thr = {"hi": float(max(np.percentile(v, 95) for v in fin.values() if len(v))), "lo": float(min(np.percentile(v, 5) for v in fin.values() if len(v)))}
        drv_fams = [kk for kk in fin if not kk.startswith("rw")]
        thr_drvext = {"hi": float(max(np.percentile(fin[kk], 95) for kk in drv_fams)), "lo": float(min(np.percentile(fin[kk], 5) for kk in drv_fams))}
        ood = []
        for j in range(C.N_RAW, C.N_RAW + C.N_OOD_RESAMPLED):
            cc = C.centred(C.contrast_blocks(blk, pl_lab[j][m], ym, G, C.LOW, C.HIGH))
            ood.append(C.resample_t(cc, 100, rng_e))
        ood = np.concatenate(ood)
        ood = np.concatenate([ood, -ood])

        def rates(r, th):
            return {"pass": float(np.mean((r[:, 0] > 0) & (r[:, 1] > th["hi"]))), "contra": float(np.mean((r[:, 0] < 0) & (r[:, 1] < th["lo"]))), "n": int(len(r))}

        rall = np.vstack([raw, raw_ood])
        wall = np.vstack([rwr, rwo])
        null_m[e] = {"design_t": thr, "drvext_families_only": thr_drvext, "blocks": G, "states": int(m.sum()), "shifts": nsh,
                     "family_q05_q95": {kk: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for kk, v in fin.items() if len(v)},
                     "false_pass_in_design": {kk: float(np.mean(v > thr["hi"])) for kk, v in fin.items() if len(v)},
                     "false_contra_in_design": {kk: float(np.mean(v < thr["lo"])) for kk, v in fin.items() if len(v)},
                     "ood_resampled": {"pass": float(np.mean(ood > thr["hi"])), "contra": float(np.mean(ood < thr["lo"])), "n": int(len(ood))},
                     "raw_placebo": rates(raw, thr), "raw_placebo_ood": rates(raw_ood, thr), "rw": rates(rwr, thr), "rw_ood": rates(rwo, thr),
                     "rw_under_drvext_lines": rates(wall, thr_drvext), "raw_placebo_under_drvext_lines": rates(rall, thr_drvext),
                     "raw_t_mean_sd": [float(np.mean(rall[:, 1])), float(np.std(rall[:, 1], ddof=1))],
                     "rw_t_mean_sd": [float(np.mean(wall[:, 1])), float(np.std(wall[:, 1], ddof=1))],
                     "rw_D_mean": float(np.mean(wall[:, 0])),
                     "bare_normal_t": {"raw_placebo": {"pass": float(np.mean(rall[:, 1] > 1.645)), "contra": float(np.mean(rall[:, 1] < -1.645))},
                                       "rw": {"pass": float(np.mean(wall[:, 1] > 1.645)), "contra": float(np.mean(wall[:, 1] < -1.645))}}}
        tn_m[e] = {kk: np.round(v, 4).tolist() for kk, v in fin.items()}
        pw = {}
        for eff in C.EFFECTS_MEC:
            pA = float(np.mean(np.concatenate([C.resample_t(cc, 100, np.random.default_rng(C.SEED + 500 + j), delta=eff) for j, cc in enumerate(fam_cc)]) > thr["hi"]))
            pB = []
            for Bd in C.REPAIR_B:
                tb, _ = C.repair_worlds(tm, labm, ym, blk, G, min(Bd, sp / 4), delta=eff)
                if len(tb):
                    pB.append(float(np.mean(tb > thr["hi"])))
            pC = []
            for j in range(C.N_RAW):
                cb = C.contrast_blocks(blk, pl_lab[j][m], ym, G, C.LOW, C.HIGH)
                cb[1] += eff * cb[0]
                pC.append(float(C.contrast_t(*cb)[1][0]) > thr["hi"])
            pC = float(np.mean(pC))
            pRW = float(np.mean(np.asarray(rw_t[e][str(eff)]) > thr["hi"]))
            pw[f"pass_at_+{eff}"] = min([pA, pC, pRW] + pB)
            pw[f"pass_at_+{eff}_by_family"] = {"placebo": pA, "placebo_raw": pC, "rw": pRW, **{f"repair_{Bd}": v for Bd, v in zip(C.REPAIR_B, pB, strict=False)}}
            pw[f"contra_at_-{eff}"] = float(np.mean(np.concatenate([C.resample_t(cc, 100, np.random.default_rng(C.SEED + 700 + j), delta=-eff) for j, cc in enumerate(fam_cc)]) < thr["lo"]))
        power_m[e] = pw
        C.log(f"[a] MEC {e}: G {G}, thr {thr} (DRVEXT families only {thr_drvext}), q {null_m[e]['family_q05_q95']}, shifts {nsh}, ood {null_m[e]['ood_resampled']}, "
              f"raw {null_m[e]['raw_placebo']}, raw_ood {null_m[e]['raw_placebo_ood']}, rw {null_m[e]['rw']}, rw_ood {null_m[e]['rw_ood']}, "
              f"rw@drvext {null_m[e]['rw_under_drvext_lines']}, raw t {null_m[e]['raw_t_mean_sd']}, rw t {null_m[e]['rw_t_mean_sd']}, bare {null_m[e]['bare_normal_t']}, "
              f"power {({kk: v for kk, v in pw.items() if 'family' not in kk})}")
    for eff in C.EFFECTS_MEC:
        power_m[f"joint_IS_pass_at_+{eff}"] = float(np.prod([power_m[e][f"pass_at_+{eff}"] for e in C.IS]))
        power_m[f"joint_IS_pass_at_+{eff}_dchk22_haircut"] = 0.5 * power_m[f"joint_IS_pass_at_+{eff}"]
    out = {"symbols": st["symbols"], "n_closed": len(closed), "n_open": len(opened), "rb1_edge20": rb_e, "rb1_sideh_pilot": rb_s, "rb1_oiexh": rb_o,
           "r72_replica_equals_oiexh": r72_eq, "n_states": int(len(P["t"])), "state_inputs": info, "coverage": cov, "persistence": pers, "pct_corr": cor,
           "counts": cnt, "span_days": span_d, "null_mec": null_m, "power_mec": power_m, "placebo_shifts_days": shifts, "placebo_shifts_ood": shifts_ood,
           "rw_worlds": {"in_design": C.N_RW, "ood": C.N_RW_OOD, "states_prepared": int(sum(len(q["m"]) for q in prep.values())),
                         "states_R168_finite": int(np.isfinite(y).sum())}}
    C.save("premise_a.json", out)
    C.save("premise_nulls.json", {"mec": tn_m})
    return out


# ============================================================================ g: the gate's nulls
def part_g() -> dict:
    import polars as pl

    st, closed, opened = _load()
    bk = C.book_setup(st, closed, opened)
    cd = bk["cd"]
    sd = pl.read_parquet(C.OUT / "states.parquet")
    cls = sd["cls_S"].to_numpy().astype(np.int8)
    d0 = int(sd["day"][0])
    lab_e = C.labels_at(cls, d0, cd["entry_ms"])
    refuse_real = lab_e == C.HIGH
    base = C.run_gated(bk, np.zeros(len(cd["sym"]), bool))
    # real gate: on-fraction and run lengths only (no gated-book difference)
    g_day = cls == C.HIGH
    rr = C.runs(g_day)
    seg_c = C.seg_of_ms(cd["entry_ms"])
    gate_desc = {"day_on_share": {e: float(g_day[(sd["seg"].to_numpy() == e)].mean()) for e in C.SEGS},
                 "on_run_mean_days": float(np.mean([n for v, n in rr if v])), "off_run_mean_days": float(np.mean([n for v, n in rr if not v])),
                 "n_on_runs": int(sum(v for v, _ in rr)), "candidates": int(len(cd["sym"])),
                 "candidates_refused": {e: int((refuse_real & (seg_c == e)).sum()) for e in C.SEGS},
                 "candidates_na_state": {e: int(((lab_e == C.NA) & (seg_c == e)).sum()) for e in C.SEGS},
                 "candidates_by_era": {e: int((seg_c == e).sum()) for e in C.SEGS}}
    C.log("[g] gate", gate_desc)
    valid = np.flatnonzero(cls != C.NA)
    span_d = int(valid[-1] - valid[0] + 1)
    rng = np.random.default_rng(C.SEED + 4100)
    cells_keys = ("E1", "E2", "E3", "HO", "IS")
    fam_t = {"G1": {k: [] for k in cells_keys}, "G2": {k: [] for k in cells_keys}}
    fam_D = {"G1": {k: [] for k in cells_keys}, "G2": {k: [] for k in cells_keys}}
    fam_pw = {"G1": {k: {str(e): [] for e in C.EFFECTS_OVL} for k in cells_keys}, "G2": {k: {str(e): [] for e in C.EFFECTS_OVL} for k in cells_keys}}
    ood_t = {"G1": {k: [] for k in cells_keys}, "G2": {k: [] for k in cells_keys}}
    on_frac = {"G1": [], "G2": []}
    dn_e = C.day_of_state(cd["entry_ms"]) - d0
    in_grid = (dn_e >= 0) & (dn_e < len(cls))
    dn_e = np.clip(dn_e, 0, len(cls) - 1)
    for w in range(C.N_GATE + C.N_GATE_OOD):
        for fam in ("G1", "G2"):
            if fam == "G1":
                k = int(rng.integers(C.PLACEBO_MIN_D, span_d - C.PLACEBO_MIN_D))
                g = C.shift_grid(cls, k) == C.HIGH
            else:
                g = np.zeros(len(cls), bool)
                g[valid[0]:valid[-1] + 1] = C.runlength_gate(g_day[valid[0]:valid[-1] + 1], rng)
            on_frac[fam].append(float(g[valid[0]:valid[-1] + 1].mean()))
            adm1 = C.run_gated(bk, g[dn_e] & in_grid)
            cells = C.gate_cells(bk, base, adm1)
            for kk in cells_keys:
                c = cells[kk]
                if w < C.N_GATE:
                    fam_t[fam][kk].append(c["t"])
                    fam_D[fam][kk].append(c["D"])
                    for eff in C.EFFECTS_OVL:
                        fam_pw[fam][kk][str(eff)].append(float(C.t_stat(c["d"] + eff * c["w"], c["w"])[1][0]))
                else:
                    ood_t[fam][kk].append((c["D"], c["t"]))
        if w % 100 == 0:
            C.log(f"[g] world {w}")
    null_g, power_g, tn_g = {}, {}, {}
    for kk in cells_keys:
        fin = {f: np.asarray(fam_t[f][kk], float) for f in fam_t}
        fin = {f: v[np.isfinite(v)] for f, v in fin.items()}
        thr = {"hi": float(max(np.percentile(v, 95) for v in fin.values())), "lo": float(min(np.percentile(v, 5) for v in fin.values()))}
        allw = {f: np.column_stack([np.asarray(fam_D[f][kk]), np.asarray(fam_t[f][kk])]) for f in fam_t}
        oo = {f: np.asarray(ood_t[f][kk], float) for f in ood_t}

        def rates(r, th):
            r = r[np.isfinite(r[:, 1])]
            return {"pass": float(np.mean((r[:, 0] > 0) & (r[:, 1] > th["hi"]))), "contra": float(np.mean((r[:, 0] < 0) & (r[:, 1] < th["lo"]))), "n": int(len(r))}

        null_g[kk] = {"design_t": thr, "family_q05_q95": {f: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for f, v in fin.items()},
                      "family_t_mean_sd": {f: [float(np.mean(v)), float(np.std(v, ddof=1))] for f, v in fin.items()},
                      "family_D_mean": {f: float(np.mean(allw[f][:, 0])) for f in allw},
                      "in_design": {f: rates(allw[f], thr) for f in allw}, "ood": {f: rates(oo[f], thr) for f in oo},
                      "bare_normal_t": {f: {"pass": float(np.mean(allw[f][:, 1] > 1.645)), "contra": float(np.mean(allw[f][:, 1] < -1.645))} for f in allw},
                      "bare_D_gt_0": {f: float(np.mean(allw[f][:, 0] > 0)) for f in allw}}
        tn_g[kk] = {f: np.round(v, 4).tolist() for f, v in fin.items()}
        power_g[kk] = {f"pass_at_+{eff}": float(min(np.mean(np.asarray(fam_pw[f][kk][str(eff)]) > thr["hi"]) for f in fam_pw)) for eff in C.EFFECTS_OVL}
        power_g[kk]["by_family"] = {f: {str(eff): float(np.mean(np.asarray(fam_pw[f][kk][str(eff)]) > thr["hi"])) for eff in C.EFFECTS_OVL} for f in fam_pw}
        C.log(f"[g] {kk}: thr {thr}, q {null_g[kk]['family_q05_q95']}, t {null_g[kk]['family_t_mean_sd']}, ood {null_g[kk]['ood']}, "
              f"bare {null_g[kk]['bare_normal_t']}, bareD {null_g[kk]['bare_D_gt_0']}, power {power_g[kk]}")
    power_g["IS_pass_at_+0.02_dchk22_haircut"] = 0.5 * power_g["IS"]["pass_at_+0.02"]
    out = {"gate": gate_desc, "null_ovl": null_g, "power_ovl": power_g, "span_days": span_d,
           "placebo_on_fraction": {f: [float(np.mean(v)), float(np.min(v)), float(np.max(v))] for f, v in on_frac.items()},
           "real_on_fraction": float(g_day[valid[0]:valid[-1] + 1].mean()), "base_admitted": int(base.sum())}
    C.save("premise_g.json", out)
    C.save("premise_nulls_g.json", {"ovl": tn_g})
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pr_, pa, pg = C.load("premise_r.json"), C.load("premise_a.json"), C.load("premise_g.json")
    nm = pa["null_mec"]
    live = [e for e in C.SEGS if not nm[e].get("skipped")]
    checks = {
        "stream_20": len(pa["symbols"]) == 20,
        "rb1_edge20_counts_exact": all(pa["rb1_edge20"][e]["closed"] == pa["rb1_edge20"][e]["closed_stored"] == RB1_E20[e]
                                       and pa["rb1_edge20"][e]["open"] == pa["rb1_edge20"][e]["open_stored"] for e in SEG4),
        "rb1_sideh_pilot_counts_exact": all(v["equal"] for d in pa["rb1_sideh_pilot"].values() for v in d.values()),
        "rb1_oiexh_state_counts_exact": all(v["equal"] for v in pa["rb1_oiexh"].values()),
        "r72_replica_equals_oiexh_every_state": bool(pa["r72_replica_equals_oiexh"]),
        "rb1_optrel_w1_rebuild_exact": pr_["w1_rebuild"]["max_abs_log_diff"] == 0.0 and pr_["w1_rebuild"]["missing_in_file"] == 0
                                       and pr_["w1_rebuild"]["ok_agree"] == pr_["w1_rebuild"]["rows_rebuilt"] and pr_["w1_rebuild"]["w1_pairs"] > 2000,
        "rb1_optrel_equals_o6f": pr_["w1_vs_o6f"]["max_abs_log_diff"] == 0.0,
        "rb1_dvol_B_equals_feedqa": pr_["dvol"]["common"] > 0 and pr_["dvol"]["max_abs_diff"] == 0.0,
        "rb1_dvol_late_keys_as_dchk19b": pr_["dvol"]["late_keys_table"] == pr_["dvol"]["late_keys_json"] and pr_["dvol"]["w_rows_moved"] <= pr_["dvol"]["late_keys_table"],
        "w1_fit_known_by_0800_share_ge_0.98": all(pa["coverage"][e]["w1_pit"] >= 0.98 * pa["coverage"][e]["w1_ok"] for e in C.SEGS if pa["coverage"][e]["w1_ok"]),
        "S_classed_ge_0.90_of_days_E2_E3": all(pa["coverage"][e]["classed_S"] >= 0.90 * pa["coverage"][e]["days"] for e in C.IS),
        "state_coverage_ge_0.90_E2_E3": all((pa["counts"][e]["coverage_S"] or 0) >= 0.90 for e in C.IS),
        "low_and_high_ge_300_states_per_IS_era": all(min(pa["counts"][e]["by_class_S_R168_finite"].values()) >= 300 for e in C.IS),
        "repair_worlds_ge_15_shifts": all(v["admissible_shifts"] >= 15 for e in live for v in nm[e]["shifts"].values()),
        "mec_null_ood_resampled_le_0.06": all(nm[e]["ood_resampled"]["pass"] <= 0.06 and nm[e]["ood_resampled"]["contra"] <= 0.06 for e in live),
        "mec_raw_placebo_in_design_le_0.05": all(nm[e]["raw_placebo"]["pass"] <= 0.05 and nm[e]["raw_placebo"]["contra"] <= 0.05 for e in live),
        "mec_raw_placebo_ood_le_0.10": all(nm[e]["raw_placebo_ood"]["pass"] <= 0.10 and nm[e]["raw_placebo_ood"]["contra"] <= 0.10 for e in live),
        "mec_rw_ood_le_0.10": all(nm[e]["rw_ood"]["pass"] <= 0.10 and nm[e]["rw_ood"]["contra"] <= 0.10 for e in live),
        "gate_on_share_0.15_0.50_E1_E3": all(0.15 <= pg["gate"]["day_on_share"][e] <= 0.50 for e in ("E1", "E2", "E3")),
        "placebo_gates_match_on_fraction_0.05": all(abs(v[0] - pg["real_on_fraction"]) <= 0.05 for v in pg["placebo_on_fraction"].values()),
        "ovl_null_ood_le_0.10": all(pg["null_ovl"][k]["ood"][f]["pass"] <= 0.10 and pg["null_ovl"][k]["ood"][f]["contra"] <= 0.10
                                    for k in pg["null_ovl"] for f in pg["null_ovl"][k]["ood"]),
    }
    rel = ["data/research/optrel/days_BTC.parquet", "data/research/o6fomc/days_BTC.parquet", "data/research/edge20/premise_a.json",
           "data/research/oiexh/premise_a.json", "data/research/dchk19b/late_alt.parquet", "data/research/dchk19b/late_keys.json",
           "data/research/feedqa/inputs/dvol.parquet", "src/ai_trader/research/oiexh/common.py", "src/ai_trader/research/drvext/common.py",
           "src/ai_trader/research/dchk19b/wrap.py", "src/ai_trader/research/edge20/book.py", "data/research/vrptr/states.parquet"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in pa["symbols"]]
    out = {"id": "D-VRPTR-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"mec_reading": "t = D / se, D = mean R168(S class LOW) - mean R168(S class HIGH) over the era's states with finite R168, se CR1 over "
                                         "30-day state-time blocks (oiexh.common.contrast_t); supports iff D > 0 and t > hi; contradicts iff D < 0 and t < lo; "
                                         "lo / hi = premise_a.json null_mec[e].design_t; IS supports iff E2 and E3 support, contradicts iff both contradict",
                          "ovl_reading": "t = D / se, D = S_gated - S_ungated (net R per day), every 30-day block of E1-E3 pooled (edge20.common.t_stat); "
                                         "supports iff D > 0 and t > hi; contradicts iff D < 0 and t < lo; lines premise_g.json null_ovl.IS.design_t",
                          "block_days": C.BLOCK_D},
           "power_mec": pa["power_mec"], "power_ovl": pg["power_ovl"], "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"MEC-IVTS-TRGATE-L": pa["power_mec"]["HO"][f"pass_at_+{C.EFFECT_MEC}"] < 0.5 if "HO" in pa["power_mec"] else True,
                  "OVL-IVTS-GATE-L": pg["power_ovl"]["HO"][f"pass_at_+{C.EFFECT_OVL}"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["r", "a", "g", "assemble"]:
        {"r": part_r, "a": part_a, "g": part_g, "assemble": assemble}[part]()
