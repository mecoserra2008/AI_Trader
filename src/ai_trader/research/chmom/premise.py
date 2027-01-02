"""D-CHMOM-P and D-CHCARD-CENSUS (CHMOM premise; descriptive): RB-1 reproductions, the stored-card census, state counts per flag
(no R72 contrast of the real flags), firing shares on eventual winners, the random-walk stop-geometry worlds' mechanical centre,
PS-1(d) null families and lines, the planted non-inferiority worlds and IP-1 power; committed alone before registration and before
any CHMOM statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chmom.premise b a assemble

b  RB-1 on data/desk/challenge/forward.jsonl (1,456 rows): the desk's frozen challenge.spec_a (the lake's Bybit 4h bars as of each
   card run, trend_sleeves' market frame; REST disabled) and momentum_block / _stop_sig (row price and stop) / score_points rebuild the
   stored M_level / M_slope / M_stop (registered check: agreement >= 0.95 per point); verdict_of on the stored points reproduces the
   stored verdict and the pilot's cross-tab (full 475 / 728 / 253; M-only 1,234 / 172 / 50; CORE 1,081 / 297 / 78).
   D-CHCARD-CENSUS: the rows under v1 full, CORE, M-only and M + flow: verdict, action_of, rows per position in 'at risk' / 'warning',
   the points behind flagged rows (counts only; the rows hold no outcome).
a  RB-1: EDGE20's trades (560 / 469 / 790 / 131) and OIEXH's open-state counts from its frozen code; common.outcomes' R72 equals
   oiexh.common.r72 on every state; DRVEXT's panel aligns with the non-BTC states; the vectorised points / verdicts equal
   challenge.score_points / verdict_of on 3,000 random states. Counts (no R72 contrast): F_M / F_v1 on-shares per era and side, the
   version cross-tab, each version's share of closed winners / losers flagged at least once. PS-1(d) per era, for the single contrast
   D_M (t = D / CR1 se over 30-day state-time blocks) and the paired Delta = D_M - D_v1 (t from the paired influence): (A) placebo
   worlds, every side-free feature series shifted by the same whole number of days (>= 90; panel.flags), class sums centred and resampled
   as whole blocks (250 per shift, the same blocks for both flags), both signs; (B) circular re-pairing of R72 against both real flags
   (B 30 / 90 capped at a quarter of the era's span), both signs; (C) raw placebo worlds (200 shifts), both signed and one-sided;
   (D) random-walk stop-geometry worlds (common.rw_world, 120 worlds, real flags, real side / stop distance / R72 unit), one-sided:
   its median is the mechanical centre. Lines: common.lines (lo = min(smallest q05, centre_RW + smallest (q05 - median)); hi likewise).
   NI bound: U = Delta - se x lo_pivot (lo_pivot = the smallest q05 - median of the Delta-t families). Planted worlds on (D): only the
   M_* flag carries -0.20 R72 (NI must pass) / the crowd and level points jointly carry -0.20 on F_v1-only states (NI must fail).
   The fixed-horizon arm (stop ignored) gets its own lines from (B), (C) and (D) on R72_fh. IP-1 power at D_M = -0.10 / -0.20 / -0.30
   (smallest over families). OVL-CHMOM-ACT: OIEXH's overlay construction (EDGE20's real-noise worlds regenerated with its seeds, placebo
   fires from shifted spec A signals, both signs), counts of fired trades and power.
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.edge20 import common as E20
from ai_trader.research.fcrowd import common as FC

from . import common as C
from . import panel as PN

RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}
XTAB = {"full": [475, 728, 253], "M": [1234, 172, 50], "CORE": [1081, 297, 78]}
LAB = {"continuation intact": 0, "at risk": 1, "reversal warning": 2}


def _dt(x) -> datetime:
    return x if isinstance(x, datetime) else datetime.fromisoformat(str(x))


# ============================================================================ b: stored rows (RB-1 and the census)
def part_b() -> dict:
    from ai_trader.desk import challenge as CH
    from ai_trader.research.flowpts import common as FP

    rows = [json.loads(ln) for ln in (C.ROOT / "data" / "desk" / "challenge" / "forward.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    data = FP.desk_data()
    FP.lake_limits(data)
    by_run = defaultdict(list)
    for i, r in enumerate(rows):
        by_run[r["as_of"]].append(i)
    rec = [None] * len(rows)
    for n, (a, ix) in enumerate(sorted(by_run.items())):
        as_of = _dt(a)
        syms = sorted({rows[i]["symbol"] for i in ix})
        sigs = CH.spec_a(data, syms, as_of)
        for i in ix:
            r = rows[i]
            sd = 1 if r["side"] == "long" else -1
            sg, src = sigs.get(r["symbol"]) or (None, "n/a")
            em = int(_dt(r["entry_ts"]).timestamp() * 1000) if r.get("entry_ts") else None
            mom = CH.momentum_block(sg, src, sd, as_of, em, None)
            ss = CH._stop_sig(float(r["price"]), r.get("stop"), mom.get("sigma_4h"))
            p = CH.score_points({"side": sd, "a": mom.get("a"), "slope": mom.get("slope_6"), "stop_sig": ss})
            rec[i] = {"pts": {k: p[k]["pts"] for k in C.M_KEYS if k in p}, "src": src, "a": mom.get("a"), "slope": mom.get("slope_6"), "stop_sig": ss}
        if n % 20 == 0:
            C.log(f"[b] run {n + 1} / {len(by_run)} {a}; errors {data.errors[-2:]}")
    agree = {k: float(np.mean([int((r["points"] or {}).get(k, -1)) == int(x["pts"].get(k, -1)) for r, x in zip(rows, rec, strict=True)])) for k in C.M_KEYS}
    mism = [{"as_of": r["as_of"], "symbol": r["symbol"], "side": r["side"], "stored": {k: r["points"].get(k) for k in C.M_KEYS}, "rebuilt": x}
            for r, x in zip(rows, rec, strict=True) if any(int(r["points"].get(k, -1)) != int(x["pts"].get(k, -1)) for k in C.M_KEYS)][:15]
    # ---- verdicts on the stored points and the census
    F_KEYS = ("F_imb", "F_cvd", "F_large", "F_liq")
    versions = {"full": None, "CORE": CH.CORE_KEYS, "M": C.M_KEYS, "M_flow": C.M_KEYS + F_KEYS}
    cen = {}
    vv = {}
    for name, keys in versions.items():
        vs, acts, behind = [], Counter(), Counter()
        for r in rows:
            pts = {k: {"pts": int(v)} for k, v in (r["points"] or {}).items()}
            sub = pts if keys is None else {k: pts[k] for k in keys if k in pts}
            v = CH.verdict_of(pts, keys)[1]
            vs.append(v)
            acts[CH.action_of(v, "open", sub)] += 1
            if v != "continuation intact":
                for k, x in sub.items():
                    if x["pts"] > 0:
                        behind[k] += 1
        vv[name] = vs
        c = Counter(vs)
        cen[name] = {"verdicts": [c["continuation intact"], c["at risk"], c["reversal warning"]], "actions": dict(acts), "points_behind_flagged": dict(behind)}
    stored_eq = int(sum(v == r["verdict"] for v, r in zip(vv["full"], rows, strict=True)))
    pos = defaultdict(lambda: {"rows": 0, **{f"{n}_flagged": 0 for n in versions}})
    for i, r in enumerate(rows):
        kpos = f"{r['symbol']}|{r['side']}|{r['entry_ts']}"
        pos[kpos]["rows"] += 1
        for n in versions:
            pos[kpos][f"{n}_flagged"] += int(vv[n][i] != "continuation intact")
    gaps = sorted({_dt(a) for a in by_run})
    run_h = float(np.median(np.diff([g.timestamp() for g in gaps])) / 3600) if len(gaps) > 1 else None
    flagged_full_no_m = int(sum(vv["full"][i] != "continuation intact" and vv["M"][i] == "continuation intact" for i in range(len(rows))))
    out = {"n_rows": len(rows), "n_runs": len(by_run), "rb1_m_agree": agree, "rb1_m_mismatch": mism, "sources": dict(Counter(x["src"] for x in rec)),
           "stored_verdict_reproduced": stored_eq, "census": cen, "flagged_full_without_M": flagged_full_no_m, "positions": len(pos),
           "median_hours_between_runs": run_h, "per_position": dict(pos), "data_errors": data.errors[:10]}
    C.log("[b]", {k: v for k, v in out.items() if k not in ("per_position", "rb1_m_mismatch")}, mism[:3])
    C.save("premise_b.json", out)
    return out


# ============================================================================ a
def _load():
    st = B.stream()
    closed, opened = B.walk(st)
    C.log(f"[premise] stream {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


def world_stats(P: dict, m: np.ndarray, blk: np.ndarray, G: int, y: np.ndarray, labM: np.ndarray, labV: np.ndarray):
    cM, cV = C.cb(blk, labM[m], y[m], G), C.cb(blk, labV[m], y[m], G)
    tM = float(C.contrast_t(*cM)[1][0])
    dl, se, td, DM, DV = C.paired(cM, cV)
    return tM, float(td), float(dl), float(se), cM, cV


def part_a() -> dict:
    from ai_trader.agent import trend_sleeves as TS

    rng = np.random.default_rng(C.SEED)
    st, closed, opened = _load()
    trades = closed + opened
    syms = st["symbols"]
    pa20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_a.json").read_text(encoding="utf-8"))
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    rb_e = {e: {"closed": int(((ent >= C.ERAS[e][0]) & (ent < C.ERAS[e][1])).sum()), "closed_stored": pa20["counts"][e]["closed"],
                "open": sum(C.ERAS[e][0] <= o["entry_ms"] < C.ERAS[e][1] for o in opened), "open_stored": pa20["counts"][e]["open"]} for e in C.SEGS}
    G = PN.grids(st)
    P = PN.build(st, trades, G)
    n = len(P["t"])
    pao = json.loads((C.ROOT / "data" / "research" / "oiexh" / "premise_a.json").read_text(encoding="utf-8"))
    rb_o = {}
    for e in C.SEGS:
        m = P["era"] == e
        from ai_trader.research.oiexh import common as O

        lab = O.klass(P["fav"], P["dln"])
        mine = {"states": int(m.sum()), "trades": int(len(np.unique(P["trade"][m]))), "R72_finite": int(np.isfinite(P["R72_oiexh"][m]).sum()),
                "by_class": {O.LABELS[k]: int(((lab == k) & m).sum()) for k in O.LABELS}}
        ref = {k: pao["counts"][e][k] for k in ("states", "trades", "R72_finite", "by_class")}
        rb_o[e] = {"mine": mine, "stored": ref, "equal": mine == ref}
    fo, fm = np.isfinite(P["R72_oiexh"]), np.isfinite(P["R72"])
    r72_eq = bool(np.array_equal(fo, fm) and np.array_equal(P["R72_oiexh"][fo], P["R72"][fm]))
    fc = C.frozen_check({**{k: P[k] for k in ("a", "slope", "stop_sig", "side", "v_M", "v_v1")}, **{k: P[k] for k in C.V1_KEYS}}, rng)
    C.log("[a] RB-1", {e: v["equal"] for e, v in rb_o.items()}, "r72", r72_eq, "drv order", P["drv_order_equal"], fc)
    y = P["R72"]
    # ---- counts (no R72 contrast)
    cnt = {}
    for e in C.SEGS:
        m = P["era"] == e
        fin = m & np.isfinite(y)
        xt = Counter(zip(P["v_M"][m].tolist(), P["v_v1"][m].tolist()))
        cnt[e] = {"states": int(m.sum()), "R72_finite": int(fin.sum()), "blocks": int(C.era_blocks(P["t"][m], e)[1]),
                  "F_M_on": int(((P["F_M"] == C.ON) & fin).sum()), "F_M_off": int(((P["F_M"] == C.OFF) & fin).sum()),
                  "F_v1_on": int(((P["F_v1"] == C.ON) & fin).sum()), "F_v1_off": int(((P["F_v1"] == C.OFF) & fin).sum()),
                  "F_core_on": int(((P["F_core"] == C.ON) & fin).sum()),
                  "F_M_on_share_longs_shorts": [float(np.mean(P["F_M"][m & (P["side"] > 0)] == C.ON)), float(np.mean(P["F_M"][m & (P["side"] < 0)] == C.ON))],
                  "F_v1_on_share_longs_shorts": [float(np.mean(P["F_v1"][m & (P["side"] > 0)] == C.ON)), float(np.mean(P["F_v1"][m & (P["side"] < 0)] == C.ON))],
                  "v_M_by_v1": {f"{a}-{b}": int(c) for (a, b), c in sorted(xt.items())},
                  "points_on": {k: int((P[k][m] > 0).sum()) for k in C.V1_KEYS}, "points_scored": {k: int((P[k][m] >= 0).sum()) for k in C.V1_KEYS},
                  "M_stop_on": int((P["M_stop"][m] > 0).sum()), "stop72_share": float(np.mean(P["stop72"][fin]))}
    fire = {}
    for e in C.SEGS:
        ix = [i for i, t in enumerate(closed) if C.ERAS[e][0] <= t["entry_ms"] < C.ERAS[e][1]]
        win = np.asarray([float(closed[i]["net_r"]) > 0 for i in ix])
        out_e = {"closed": len(ix), "winners": int(win.sum())}
        for f in ("F_M", "F_v1"):
            on_tr = set(np.unique(P["trade"][P[f] == C.ON]).tolist())
            on = np.asarray([i in on_tr for i in ix])
            out_e[f"{f}_winners_flagged"] = float((win & on).sum() / max(1, win.sum()))
            out_e[f"{f}_losers_flagged"] = float((~win & on).sum() / max(1, (~win).sum()))
        fire[e] = out_e
    C.log("[a] counts", cnt, fire)
    # ---- placebo flags
    vidx = np.flatnonzero(np.isfinite(G["sym"][C.BTC]["s"]))
    span_d = int((vidx[-1] - vidx[0] + 1) // 6)
    shifts = [int(x) for x in rng.integers(C.PLACEBO_MIN_D, span_d - C.PLACEBO_MIN_D, size=C.N_RAW)]
    pl = []
    for k in shifts:
        f = PN.flags(P, G, k, syms)
        pl.append((f["F_M"], f["F_v1"]))
    C.log("[a] placebo flags built", len(pl), "span_d", span_d)
    # ---- RW worlds (real flags)
    # one world at a time (RAM): per era only the scalars the lines, the planted NI worlds and the power need are kept
    rng_rw = np.random.default_rng(C.SEED + 77)
    eb = {}
    for e in C.SEGS:
        m = P["era"] == e
        blk, Gb = C.era_blocks(P["t"][m], e)
        eb[e] = (m, blk, Gb, P["F_M"][m], P["F_v1"][m])
    rwS = {e: {k: [] for k in ("tM", "tD", "DM", "tF", "stop_on", "stop_off", "ni_dlse", "tM_eff")} for e in C.SEGS}
    for w in range(C.N_RW):
        W = C.rw_world(P, trades, st, rng_rw)
        for e in C.SEGS:
            m, blk, Gb, labM, labV = eb[e]
            yw, fw, sw = W["R72"][m], W["R72_fh"][m], W["stop72"][m]
            on_M, on_V = labM == C.ON, labV == C.ON
            cM, cV = C.cb(blk, labM, yw, Gb), C.cb(blk, labV, yw, Gb)
            DM_, tM_ = C.contrast_t(*cM)
            rS = rwS[e]
            rS["tM"].append(float(tM_[0]))
            rS["DM"].append(float(DM_[0]))
            rS["tD"].append(float(C.paired(cM, cV)[2]))
            rS["tF"].append(float(C.contrast_t(*C.cb(blk, labM, fw, Gb))[1][0]))
            fin = np.isfinite(yw)
            rS["stop_on"].append(float(sw[fin & on_M].mean()) if (fin & on_M).any() else np.nan)
            rS["stop_off"].append(float(sw[fin & ~on_M].mean()) if (fin & ~on_M).any() else np.nan)
            dls = []
            for eff_M, eff_V in ((0.0, 0.0), (-0.2, 0.0), (0.0, -0.2)):
                yy = yw + eff_M * on_M + eff_V * (on_V & ~on_M)
                dl, se, _, _, _ = C.paired(C.cb(blk, labM, yy, Gb), C.cb(blk, labV, yy, Gb))
                dls.append((float(dl), float(se)))
            rS["ni_dlse"].append(dls)
            rS["tM_eff"].append([float(C.contrast_t(*C.cb(blk, labM, yw - eff * on_M, Gb))[1][0]) for eff in C.EFFECTS_MEC])
        del W
        if w % 20 == 0:
            C.log(f"[a] RW world {w}")
    fh = P["R72_fh"]
    null_mec, null_ni, null_fh, power, tn = {}, {}, {}, {}, {}
    for k_e, e in enumerate(C.SEGS):
        m = P["era"] == e
        blk, Gb = C.era_blocks(P["t"][m], e)
        labM, labV = P["F_M"][m], P["F_v1"][m]
        ym, tm_, fhm = y[m], P["t"][m], fh[m]
        rng_e = np.random.default_rng(C.SEED + 300 + k_e)
        famM, famD = {}, {}
        # (A) placebo resampled
        tA_M, tA_D, ccs = [], [], []
        for j in range(C.N_PLACEBO):
            cM, cV = C.cb(blk, pl[j][0][m], ym, Gb), C.cb(blk, pl[j][1][m], ym, Gb)
            ccM, ccV = C.centred(cM), C.centred(cV)
            ccs.append((ccM, ccV))
            idx = rng_e.integers(0, Gb, size=(C.N_BOOT_PLACEBO, Gb))
            wM = np.stack([ccM[q][idx] for q in range(4)], axis=1)
            wV = np.stack([ccV[q][idx] for q in range(4)], axis=1)
            tA_M.append(C.contrast_t(wM[:, 0], wM[:, 1], wM[:, 2], wM[:, 3])[1])
            tA_D.append(C.paired(wM, wV)[2])
        tA_M, tA_D = np.concatenate(tA_M), np.concatenate(tA_D)
        famM["placebo"], famD["placebo"] = np.r_[tA_M, -tA_M], np.r_[tA_D, -tA_D]
        # (B) repair
        sp = (tm_.max() - tm_.min()) / C.DAY
        nsh = {}
        for Bd in C.REPAIR_B:
            Bc = min(Bd, sp / 4)
            a_, b_ = C.repair_pair(tm_, labM, labV, ym, blk, Gb, Bc)
            famM[f"repair_{Bd}"], famD[f"repair_{Bd}"] = np.r_[a_, -a_], np.r_[b_, -b_]
            nsh[f"repair_{Bd}"] = {"B_days": float(Bc), "admissible_shifts": int(len(a_))}
        # (C) raw placebo
        raw = np.asarray([world_stats(P, m, blk, Gb, y, pl[j][0], pl[j][1])[:4] for j in range(C.N_RAW)])
        famM["placebo_raw"], famM["placebo_raw_onesided"] = np.r_[raw[:, 0], -raw[:, 0]], raw[:, 0]
        famD["placebo_raw"], famD["placebo_raw_onesided"] = np.r_[raw[:, 1], -raw[:, 1]], raw[:, 1]
        # (D) RW worlds
        rS = rwS[e]
        famM["rw"], famD["rw"] = np.asarray(rS["tM"]), np.asarray(rS["tD"])
        rw_DM = np.asarray(rS["DM"])
        thrM = C.lines(famM, "rw")
        thrD = C.lines(famD, "rw")
        # fixed-horizon arm lines: (B), (C), (D) on R72_fh
        famF = {}
        for Bd in C.REPAIR_B:
            a_, _ = C.repair_pair(tm_, labM, labV, fhm, blk, Gb, min(Bd, sp / 4))
            famF[f"repair_{Bd}"] = np.r_[a_, -a_]
        rawF = np.asarray([C.contrast_t(*C.cb(blk, pl[j][0][m], fhm, Gb))[1][0] for j in range(C.N_RAW)])
        famF["placebo_raw"], famF["placebo_raw_onesided"] = np.r_[rawF, -rawF], rawF
        famF["rw"] = np.asarray(rS["tF"])
        thrF = C.lines(famF, "rw")
        # NI under the RW worlds (no information; Delta true = the mechanical centre) and planted worlds
        on_M, on_V = labM == C.ON, labV == C.ON
        ni = {}
        for q, name in enumerate(("rw_no_effect", "planted_M_only_-0.2", "planted_crowd_only_-0.2")):
            ni[name] = float(np.mean([(x[q][0] - x[q][1] * thrD["lo_pivot"]) < C.NI_MARGIN for x in rS["ni_dlse"]]))
        ni["rw_Delta_median"] = float(np.median([x[0][0] for x in rS["ni_dlse"]]))
        # bare normal t on raw placebo (disclosed)
        bare = {"pass": float(np.mean(raw[:, 0] < -1.645)), "contra": float(np.mean(raw[:, 0] > 1.645))}
        null_mec[e] = {"design_t": {"lo": thrM["lo"], "hi": thrM["hi"]}, "lines": thrM, "blocks": Gb, "states": int(m.sum()), "shifts": nsh,
                       "rw_centre_D_M_R72": float(np.median(rw_DM)), "rw_D_M_q05_q95": [float(np.percentile(rw_DM, 5)), float(np.percentile(rw_DM, 95))],
                       "rw_stop72_on_off": [float(np.nanmean(rS["stop_on"])), float(np.nanmean(rS["stop_off"]))],
                       "bare_normal_t_on_raw_placebo": bare,
                       "false_in_design": {kk: [float(np.mean(v < thrM["lo"])), float(np.mean(v > thrM["hi"]))] for kk, v in famM.items()}}
        null_ni[e] = {"lines": thrD, "ni_rule": "U = Delta - se x lo_pivot < +0.05", "ni_pass_rate": ni,
                      "false_in_design": {kk: [float(np.mean(v < thrD["lo"])), float(np.mean(v > thrD["hi"]))] for kk, v in famD.items()}}
        null_fh[e] = {"lines": thrF}
        tn[e] = {"M": {kk: np.round(v, 4).tolist() for kk, v in famM.items()}, "D": {kk: np.round(v, 4).tolist() for kk, v in famD.items()},
                 "F": {kk: np.round(v, 4).tolist() for kk, v in famF.items()}}
        pw = {}
        for eff in C.EFFECTS_MEC:
            pA = float(np.mean(np.concatenate([_res_t(cc[0], Gb, np.random.default_rng(C.SEED + 500 + jj), -eff) for jj, cc in enumerate(ccs)]) < thrM["lo"]))
            pB = []
            for Bd in C.REPAIR_B:
                a_, _ = C.repair_pair(tm_, labM, labV, ym, blk, Gb, min(Bd, sp / 4), dM=-eff)
                if len(a_):
                    pB.append(float(np.mean(a_ < thrM["lo"])))
            pC = []
            for j in range(C.N_RAW):
                c_ = C.cb(blk, pl[j][0][m], ym, Gb)
                c_[1] -= eff * c_[0]
                pC.append(float(C.contrast_t(*c_)[1][0]) < thrM["lo"])
            pD = float(np.mean([x[C.EFFECTS_MEC.index(eff)] < thrM["lo"] for x in rS["tM_eff"]]))
            pw[f"pass_at_-{eff}"] = min([pA, float(np.mean(pC)), pD] + pB)
            pw[f"pass_at_-{eff}_by_family"] = {"placebo": pA, "placebo_raw": float(np.mean(pC)), "rw": pD, **{f"repair_{Bd}": v for Bd, v in zip(C.REPAIR_B, pB, strict=False)}}
        power[e] = pw
        C.log(f"[a] {e}: MEC lines {thrM['lo']:.3f}/{thrM['hi']:.3f} (rw centre t {thrM['centre_rw']:.3f}, D_M {null_mec[e]['rw_centre_D_M_R72']:+.4f}); "
              f"NI lo_pivot {thrD['lo_pivot']:.3f} hi {thrD['hi']:.3f} pass {ni}; FH {thrF['lo']:.3f}/{thrF['hi']:.3f}; power {({kk: v for kk, v in pw.items() if 'family' not in kk})}; "
              f"false {null_mec[e]['false_in_design']}; bare {bare}")
    for eff in C.EFFECTS_MEC:
        power[f"joint_IS_pass_at_-{eff}"] = float(np.prod([power[e][f"pass_at_-{eff}"] for e in C.IS]))
        power[f"joint_IS_pass_at_-{eff}_dchk22_haircut"] = 0.5 * power[f"joint_IS_pass_at_-{eff}"]
    power["NI_joint_IS_at_rw_no_effect"] = float(np.prod([null_ni[e]["ni_pass_rate"]["rw_no_effect"] for e in C.IS]))
    power["NI_joint_IS_at_rw_no_effect_dchk22_haircut"] = 0.5 * power["NI_joint_IS_at_rw_no_effect"]
    # ---- OVL
    ovl, tn_o = ovl_premise(st, closed, G, shifts[:C.N_PLACEBO], TS._costs(), pa20)
    tn["ovl"] = tn_o
    out = {"symbols": syms, "n_closed": len(closed), "n_open": len(opened), "rb1_edge20": rb_e, "rb1_oiexh": rb_o, "r72_equals_oiexh": r72_eq,
           "drv_order_equal": P["drv_order_equal"], "frozen_check": fc, "n_states": n, "counts": cnt, "firing": fire, "span_d": span_d, "shifts": shifts,
           "null_mec": null_mec, "null_ni": null_ni, "null_fh": null_fh, "power": power, "ovl": ovl,
           "challenge_version": __import__("ai_trader.desk.challenge", fromlist=["VERSION"]).VERSION}
    C.save("premise_a.json", out)
    C.save("premise_nulls.json", tn)
    return out


def _res_t(ccM: np.ndarray, G: int, rng, delta: float) -> np.ndarray:
    idx = rng.integers(0, G, size=(100, G))
    w = np.stack([ccM[q][idx] for q in range(4)], axis=1)
    return C.contrast_t(w[:, 0], w[:, 1] + delta * w[:, 0], w[:, 2], w[:, 3])[1]


# ============================================================================ OVL premise (OIEXH's overlay construction)
def m_warn_marks(tr: dict, d: dict, g: dict, idx: np.ndarray, k: int) -> np.ndarray:
    """M_*-only 'reversal warning' at the trade's mark closes idx, with the symbol's spec A signal shifted by k days (k = 0: real)."""
    s = g["s"] if k == 0 else C.shift_series(g["s"], np.isfinite(g["s"]), k)
    sd = int(tr["side"])
    a = C.r3(sd * s[idx])
    sl = C.r3(sd * s[idx] - sd * np.where(idx >= 6, s[np.maximum(idx - 6, 0)], np.nan))
    sig = g["sigma"][idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        ss = np.where(sig > 0, np.abs(np.log(float(tr["stop"]) / g["close"][idx])) / sig, np.nan)
    pts = C.m_points(a, sl, ss)
    return C.verdict_codes(pts, C.M_KEYS) == C.WARN


def ovl_rows(st: dict, closed: list[dict], costs: dict) -> list[dict]:
    fund = {s: FC.load_funding(s) for s in st["symbols"]}
    return [{"tr": t, "mk": FC.trade_marks(t, st["data"][t["symbol"]], fund[t["symbol"]], costs), "fu": fund[t["symbol"]]} for t in closed]


def ovl_d(rows: list[dict], st: dict, G: dict, k: int) -> tuple[np.ndarray, list]:
    """Per closed trade: d = 0.5 x (R(exit at the first M_*-only warning close) - R(signal exit)), funding in both; 0 when it never fires."""
    d, fires = np.zeros(len(rows)), []
    for i, r in enumerate(rows):
        tr, mk = r["tr"], r["mk"]
        g = G["sym"][tr["symbol"]]
        w = m_warn_marks(tr, st["data"][tr["symbol"]], g, mk["idx"], k) if len(mk["idx"]) else np.zeros(0, bool)
        f = FC.first_fire(w)
        fires.append(f)
        if f is not None:
            d[i] = C.SCALE_OUT * (FC.exit_r(mk, f) - FC.exit_r(mk, None))
    return d, fires


def ovl_premise(st: dict, closed: list[dict], G: dict, shifts: list[int], costs: dict, pa20: dict) -> dict:
    rows = ovl_rows(st, closed, costs)
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    d_real, fires = ovl_d(rows, st, G, 0)
    del d_real                                              # counts only in the premise
    pl_d = [ovl_d(rows, st, G, k)[0] for k in shifts]
    out, tn_o = {}, {}
    for k_e, e in enumerate(C.SEGS):
        lo, hi = C.ERAS[e]
        m = (ent >= lo) & (ent < hi)
        blk = C.block_ids(ent[m], lo)
        _, inv = np.unique(blk, return_inverse=True)
        n_b = np.bincount(inv).astype(float)
        R = np.asarray([t["net_r"] for t in closed], float)[m]
        fam_t, fam_W = {}, {}
        for sgn, name in ((-1.0, "left"), (1.0, "right")):
            d_b = np.bincount(inv, weights=sgn * (R - R.mean()))
            W, Wn = E20.boot_worlds(d_b, n_b, 1000, np.random.default_rng(E20.SEED + 100 + 10 * k_e + (sgn > 0)))
            fam_W[f"edge20_{name}"] = (W, Wn)
            fam_t[f"edge20_{name}"] = E20.t_stat(W, Wn)[1]
        thr20 = E20.design_thresholds([fam_t["edge20_left"], fam_t["edge20_right"]])
        rb_thr = {"hi": thr20["hi"], "hi_stored": pa20["null"][e]["design_t"]["hi"], "lo": thr20["lo"], "lo_stored": pa20["null"][e]["design_t"]["lo"]}
        rng_p = np.random.default_rng(C.SEED + 200 + k_e)
        for sgn, name in ((-1.0, "left"), (1.0, "right")):
            Ws, Wns = [], []
            for dv in pl_d:
                x = dv[m]
                d_b = np.bincount(inv, weights=sgn * (x - x.mean()))
                W, Wn = E20.boot_worlds(d_b, n_b, C.N_BOOT_PLACEBO, rng_p)
                Ws.append(W)
                Wns.append(Wn)
            fam_W[f"placebo_{name}"] = (np.vstack(Ws), np.vstack(Wns))
            fam_t[f"placebo_{name}"] = E20.t_stat(*fam_W[f"placebo_{name}"])[1]
        thr = E20.design_thresholds(list(fam_t.values()))
        fb = np.asarray([fires[i] is not None for i in np.flatnonzero(m)])
        side = np.asarray([closed[i]["side"] for i in np.flatnonzero(m)])
        win = np.asarray([float(closed[i]["net_r"]) > 0 for i in np.flatnonzero(m)])
        pw = {}
        for eff in C.EFFECTS_OVL:
            ps, cs = [], []
            for W, Wn in fam_W.values():
                ps.append(float(np.mean(E20.t_stat(W + eff * Wn, Wn)[1] > thr["hi"])))
                cs.append(float(np.mean(E20.t_stat(W - eff * Wn, Wn)[1] < thr["lo"])))
            pw[f"pass_at_+{eff}"] = min(ps)
            pw[f"contra_at_-{eff}"] = min(cs)
        out[e] = {"design_t": {"lo": thr["lo"], "hi": thr["hi"]}, "edge20_thresholds_regenerated": rb_thr, "closed": int(m.sum()), "fired": int(fb.sum()),
                  "fired_long_short": [int((fb & (side > 0)).sum()), int((fb & (side < 0)).sum())], "winners_fired": float((fb & win).sum() / max(1, win.sum())),
                  "family_q05_q95": {kk: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for kk, v in fam_t.items()},
                  "false_pass": {kk: float(np.mean(v > thr["hi"])) for kk, v in fam_t.items()},
                  "false_contra": {kk: float(np.mean(v < thr["lo"])) for kk, v in fam_t.items()}, "power": pw}
        tn_o[e] = {kk: np.round(v, 4).tolist() for kk, v in fam_t.items()}
        C.log(f"[a] OVL {e}: {out[e]}")
    return out, tn_o


# ============================================================================ assemble
def assemble() -> dict:
    pa, pb = C.load("premise_a.json"), C.load("premise_b.json")
    checks = {
        "stream_20": len(pa["symbols"]) == 20,
        "rb1_edge20_counts_exact": all(pa["rb1_edge20"][e]["closed"] == pa["rb1_edge20"][e]["closed_stored"] == RB1_E20[e]
                                       and pa["rb1_edge20"][e]["open"] == pa["rb1_edge20"][e]["open_stored"] for e in C.SEGS),
        "rb1_oiexh_state_counts_exact": all(v["equal"] for v in pa["rb1_oiexh"].values()),
        "r72_equals_oiexh_every_state": bool(pa["r72_equals_oiexh"]),
        "drvext_panel_aligned": bool(pa["drv_order_equal"]),
        "vectorised_equals_frozen_3000": all(pa["frozen_check"][k] == pa["frozen_check"]["n"] for k in ("m_points_equal", "verdict_M_equal", "verdict_v1_equal")),
        "rb1_stored_m_points_agree_ge_0.95": all(v >= 0.95 for v in pb["rb1_m_agree"].values()),
        "rb1_stored_verdicts_reproduced": pb["stored_verdict_reproduced"] == pb["n_rows"] == 1456,
        "rb1_pilot_crosstab": pb["census"]["full"]["verdicts"] == XTAB["full"] and pb["census"]["M"]["verdicts"] == XTAB["M"] and pb["census"]["CORE"]["verdicts"] == XTAB["CORE"],
        "F_M_on_and_off_ge_300_per_IS_era": all(min(pa["counts"][e]["F_M_on"], pa["counts"][e]["F_M_off"]) >= 300 for e in C.IS),
        "repair_worlds_ge_15_shifts": all(v["admissible_shifts"] >= 15 for e in C.SEGS for v in pa["null_mec"][e]["shifts"].values()),
        "ni_planted_M_only_passes_ge_0.5": all(pa["null_ni"][e]["ni_pass_rate"]["planted_M_only_-0.2"] >= 0.5 for e in C.IS),
        "ni_planted_crowd_only_fails_le_0.10": all(pa["null_ni"][e]["ni_pass_rate"]["planted_crowd_only_-0.2"] <= 0.10 for e in C.IS),
        "ovl_edge20_thresholds_exact": all(abs(pa["ovl"][e]["edge20_thresholds_regenerated"]["hi"] - pa["ovl"][e]["edge20_thresholds_regenerated"]["hi_stored"]) < 1e-9
                                           and abs(pa["ovl"][e]["edge20_thresholds_regenerated"]["lo"] - pa["ovl"][e]["edge20_thresholds_regenerated"]["lo_stored"]) < 1e-9
                                           for e in C.SEGS),
        "ovl_fires_ge_30_per_IS_era": all(pa["ovl"][e]["fired"] >= 30 for e in C.OVL_IS),
    }
    rel = ["data/research/edge20/premise_a.json", "data/research/oiexh/premise_a.json", "src/ai_trader/desk/challenge.py", "src/ai_trader/research/oiexh/common.py",
           "src/ai_trader/research/drvext/common.py", "src/ai_trader/research/fcrowd/common.py", "data/desk/challenge/forward.jsonl"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in pa["symbols"]]
    out = {"id": "D-CHMOM-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "power": pa["power"], "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"MEC-CHMOM-R72-L": pa["power"]["HO"][f"pass_at_-{C.EFFECT_MEC}"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["b", "a", "assemble"]:
        {"a": part_a, "b": part_b, "assemble": assemble}[part]()
