"""D-TSTOPX-P (TSTOPX premise; descriptive): RB-1 reproductions, counts (incl. D-SLOTBIND's outcome-free rows), PS-1(d) real-noise
nulls and IP-1 power for the three TSTOPX ids, committed alone before registration and before any TSTOPX statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstopx.premise a | b | assemble

a  RB-1 from frozen code: (i) TSTOP's stored bn cells (winners 166 / 127 / 172 / 51 incl. the censoring rule, closed winners,
   losers, share of winner R after 72 h) via tstop.core on edge20.book's walk vs data/research/tstop/res_bn.json; (ii) EDGE20's
   stored counts (closed / open trades, time-stop fires at 24 / 72 / 120 / 1,200 h) vs data/research/edge20/premise_a.json;
   (iii) EDGE20's stored OVL-TSTOP72-WS16 D per era and its 1,200 h arm D vs data/research/edge20/res.json (both published);
   (iv) EDGE20's registered design-null t thresholds and null t samples regenerated with EDGE20's seeds (edge20.common.boot_worlds /
   t_stat) vs premise_a.json / premise_nulls_a.json. Counts for MEC-TSTOP-R72SIGN: trades open at the 72 h mark (and 48 / 120 h),
   winners / losers among them (outcomes are TSTOP's seen winners), trades closed before the mark.
   PS-1(d) MEC-TSTOP-R72SIGN: circular-shift rank worlds (common.shift_null): the outcome labels stay on the real trades open at
   72 h; the u-scores are TSTOP's uniform rank scores of the trades' open R at the mark (tstop.core.rank_scores, ties at random;
   ranks only, no location: no sign, share or quantile of R at the mark is computed, stored or printed) re-paired by a circular
   shift in entry order whose re-paired trades are >= B days apart (B 30 / 90, capped at a quarter of the era's span); u* = score
   < p at p 0.3 / 0.5 / 0.7 (the real share is masked). Thresholds: hi = the largest q95, lo = the smallest q05 of l - w over the
   six worlds; verified out of design on B 60 at p 0.5 (false pass and false contra <= 0.06). Companion: the naive two-proportion
   z test's false rate on the same worlds. IP-1 power: planted alternatives (p_loser, p_winner) = (0.65, 0.35) (true l - w 0.30),
   P(l - w > max(0.20, hi)), the smaller over B 30 / 90; 0.20 and 0.40 descriptive.
   OVL-TSTOPCOND-WS16: EDGE20's registered thresholds apply unchanged (identical trades and blocks; (iv)); IP-1 power on EDGE20's
   regenerated worlds shifted by +-0.10 R per trade.
b  The book (edge20.book: candidates from 2021-01-01, first come, 3 slots, no re-entry). RB-1: the no-clause and sector-cap books
   at signal exits reproduce EDGE20's D-CLUSBLOCK counts (admitted, refused for slots / clause). Recycling on a planted stream
   (known answer). D-SLOTBIND (outcome-free; exit TIMES only): per era and exit rule (signal, 72 h, 900 h, 1,200 h; the conditional
   72 h rule needs the sign at the mark and is computed after registration by run.py): admitted, refused for slots / clause /
   symbol held, share of the era's hours with 3 positions open, mean open count; primary book = no clause (amendment: the live
   engine has no per-class cap), sector cap as an arm. PS-1(d) OVL-TSTOPSLOT-WS16: real-noise worlds of both skews from two
   proxies (signal-exit R of the admitted trades of the signal book and of the 72 h-recycled book; +-(R - mean) summed per 30-day
   block, every block of the era, weights = days; 1,000 block resamples each, edge20.common.boot_worlds); t thresholds = the widest
   q95 / q05 over the four; the ideation's label-swap test's false rates on proxy 1 (companion). IP-1 power at +-0.05 R per day.
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ai_trader.research.edge20 import book as B
from ai_trader.research.edge20 import common as E20

from . import common as C

E20_NA = C.ROOT / "data" / "research" / "edge20" / "premise_nulls_a.json"


def _load():
    st = B.stream()
    closed, opened = B.walk(st)
    C.log(f"[premise] stream {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


def _era(closed: list[dict], e: str) -> list[dict]:
    lo, hi = C.ERAS[e]
    return [t for t in closed if lo <= t["entry_ms"] < hi]


def edge20_worlds(closed: list[dict], k: int, e: str) -> dict:
    """EDGE20's real-noise worlds of era e regenerated with EDGE20's seeds (premise part a: W is drawn before the rng is used
    for anything else)."""
    lo, _ = C.ERAS[e]
    tt = _era(closed, e)
    R = np.asarray([t["net_r"] for t in tt], float)
    blk = C.block_ids(np.asarray([t["entry_ms"] for t in tt], np.int64), lo)
    _, inv = np.unique(blk, return_inverse=True)
    n_b = np.bincount(inv).astype(float)
    out = {}
    for sgn, name in ((-1.0, "left"), (1.0, "right")):
        d_b = np.bincount(inv, weights=sgn * (R - R.mean()))
        rng = np.random.default_rng(E20.SEED + 100 + 10 * k + (sgn > 0))
        out[name] = C.boot_worlds(d_b, n_b, 1000, rng)
    return out


# ============================================================================ a
def part_a() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.tstop import core as TK

    st, closed, opened = _load()
    costs = TS._costs()
    paths = {s: st["data"][s]["path"] for s in st["symbols"]}
    # ---- RB-1 (i): TSTOP's stored cells
    ec = [TK.enrich(t, st["data"][t["symbol"]]) for t in closed]
    eo = [TK.enrich_open({k: v for k, v in o.items() if k not in ("exit_ms", "why", "net_r")}, st["data"][o["symbol"]]) for o in opened]
    ref_t = json.loads((C.ROOT / "data" / "research" / "tstop" / "res_bn.json").read_text(encoding="utf-8"))
    rb_t = {}
    for e in C.SEGS:
        s = TK.cell_sample(ec, eo, *C.ERAS[e])
        r = ref_t["cells"][e]
        sh = TK.share_after_72(s["winners"])
        rb_t[e] = {"n": int(len(s["hold_h"])), "n_stored": r["n"], "closed_winners": s["n_closed_winners"], "closed_winners_stored": r["closed_winners"],
                   "losers": s["n_losers"], "losers_stored": r["losers"], "share_diff": abs((sh or 0) - (r["r_after_72_share"] or 0))}
    C.log("[a] RB-1 TSTOP", rb_t)
    # ---- per-trade marks (in memory only; never saved per trade)
    marks = {}
    for H in (C.TS_H, *C.MARK_ARMS, 24.0, *C.BACKSTOPS):
        marks[H] = [B.time_stop_r(t, paths[t["symbol"]], H, costs) for t in closed]
    # ---- RB-1 (ii), (iii): EDGE20's stored counts and D
    pa20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_a.json").read_text(encoding="utf-8"))
    res20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "res.json").read_text(encoding="utf-8"))["tstop72"]
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    R = np.asarray([t["net_r"] for t in closed], float)
    rb_e, cnt = {}, {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        m = (ent >= lo) & (ent < hi)
        ix = np.flatnonzero(m)
        fires = {str(int(H)): int(sum(marks[H][i][1] for i in ix)) for H in (C.TS_H, 24.0, 120.0, 1200.0)}
        D72 = float(np.mean([marks[C.TS_H][i][0] for i in ix]) - R[m].mean())
        D1200 = float(np.mean([marks[1200.0][i][0] for i in ix]) - R[m].mean())
        ref = pa20["counts"][e]
        rb_e[e] = {"closed": int(m.sum()), "closed_stored": ref["closed"], "open": sum(lo <= o["entry_ms"] < hi for o in opened), "open_stored": ref["open"],
                   "fires": fires, "fires_stored": ref["fires"], "D72": D72, "D72_stored": res20["cells"][e]["D"], "D1200": D1200,
                   "D1200_stored": res20["arms"][e]["1200"]["D"],
                   "max_diff_D": max(abs(D72 - res20["cells"][e]["D"]), abs(D1200 - res20["arms"][e]["1200"]["D"]))}
        win = R > 0
        row = {}
        for H in (C.TS_H, *C.MARK_ARMS):
            f = np.asarray([marks[H][i][1] for i in ix], bool)
            row[str(int(H))] = {"open_at_mark": int(f.sum()), "winners_open": int((f & win[m]).sum()), "losers_open": int((f & ~win[m]).sum()),
                                "closed_before_mark": int((~f).sum()), "winners_closed_before": int((~f & win[m]).sum())}
        cnt[e] = {"closed": int(m.sum()), "winners": int(win[m].sum()), "losers": int((~win[m]).sum()), "marks": row,
                  "entry_days_open72": int(len(np.unique(ent[ix][np.asarray([marks[C.TS_H][i][1] for i in ix], bool)] // C.DAY)))}
    C.log("[a] RB-1 EDGE20", rb_e)
    C.log("[a] counts", cnt)
    # ---- RB-1 (iv): EDGE20's thresholds regenerated; COND power on those worlds
    na20 = json.loads(E20_NA.read_text(encoding="utf-8"))
    rb_thr, cond_power = {}, {}
    for k, e in enumerate(C.SEGS):
        W = edge20_worlds(closed, k, e)
        (_, tl), (_, tr_) = C.t_stat(*W["left"]), C.t_stat(*W["right"])
        thr = C.design_thresholds([tl, tr_])
        ref = pa20["null"][e]["design_t"]
        rb_thr[e] = {"hi": thr["hi"], "hi_stored": ref["hi"], "lo": thr["lo"], "lo_stored": ref["lo"],
                     "max_diff_t_samples": float(max(np.nanmax(np.abs(tl - np.asarray(na20[e]["t_left"]))), np.nanmax(np.abs(tr_ - np.asarray(na20[e]["t_right"])))))}
        (Wl, Wln), (Wr, Wrn) = W["left"], W["right"]
        cond_power[e] = {"pass_at_+0.10": float(np.mean(C.t_stat(Wl + C.COND_EFFECT * Wln, Wln)[1] > thr["hi"])),
                         "pass_at_+0.10_right": float(np.mean(C.t_stat(Wr + C.COND_EFFECT * Wrn, Wrn)[1] > thr["hi"])),
                         "contra_at_-0.10": float(np.mean(C.t_stat(Wl - C.COND_EFFECT * Wln, Wln)[1] < thr["lo"])),
                         "contra_at_-0.10_right": float(np.mean(C.t_stat(Wr - C.COND_EFFECT * Wrn, Wrn)[1] < thr["lo"]))}
    cond_power["joint_IS_pass"] = float(np.prod([min(cond_power[e]["pass_at_+0.10"], cond_power[e]["pass_at_+0.10_right"]) for e in C.IS]))
    C.log("[a] RB-1 EDGE20 thresholds", rb_thr)
    C.log("[a] COND power", cond_power)
    # ---- PS-1(d) MEC-TSTOP-R72SIGN: circular-shift rank worlds
    null, power, nulls = {}, {}, {}
    for k, e in enumerate(C.SEGS):
        lo, hi = C.ERAS[e]
        # entry order (the walk lists trades symbol by symbol; the circular shift needs time order; ties: stable)
        ix = [i for i in np.flatnonzero((ent >= lo) & (ent < hi)) if marks[C.TS_H][i][1]]
        ix = [ix[j] for j in np.argsort(ent[ix], kind="stable")]
        y = R[ix] > 0
        day = ent[ix] // C.DAY
        r72 = np.asarray([marks[C.TS_H][i][0] for i in ix], float)

        def score_fn(rng, r72=r72):
            return TK.rank_scores(r72, rng)

        rng = np.random.default_rng(C.SEED + 100 + k)
        samples, meta = {}, {}
        for Bd in C.WORLD_B:
            for p in C.P_GRID:
                z = C.shift_null(y, score_fn, day, Bd, p, C.N_WORLD, rng)
                samples[f"B{Bd}|p{p}"] = z["stats"]
                meta[f"B{Bd}|p{p}"] = {"B_eff": z["B_eff"], "n_shifts": z["n_shifts"], "q05": float(np.percentile(z["stats"], 5)) if len(z["stats"]) else None,
                                       "q95": float(np.percentile(z["stats"], 95)) if len(z["stats"]) else None, "sd": float(np.std(z["stats"])) if len(z["stats"]) else None}
        ok = all(len(v) for v in samples.values())
        thr = {"hi": float(max(np.percentile(v, 95) for v in samples.values())), "lo": float(min(np.percentile(v, 5) for v in samples.values()))} if ok else None
        chk = C.shift_null(y, score_fn, day, C.WORLD_CHECK, 0.5, C.N_WORLD, rng)
        nL, nW = int((~y).sum()), int(y.sum())
        zden = np.sqrt(0.25 * (1 / nL + 1 / nW))
        naive = float(np.mean(samples["B30|p0.5"] / zden > 1.645)) if ok else None
        naive_c = float(np.mean(samples["B30|p0.5"] / zden < -1.645)) if ok else None
        null[e] = {"worlds": meta, "thresholds": thr, "n_open72": len(ix), "winners": nW, "losers": nL,
                   "check_B60": {"B_eff": chk["B_eff"], "n_shifts": chk["n_shifts"],
                                 "false_pass": float(np.mean(chk["stats"] > thr["hi"])) if ok and len(chk["stats"]) else None,
                                 "false_pass_with_floor": float(np.mean(chk["stats"] > max(C.LW_MIN, thr["hi"]))) if ok and len(chk["stats"]) else None,
                                 "false_contra": float(np.mean(chk["stats"] < thr["lo"])) if ok and len(chk["stats"]) else None},
                   "naive_z_0.05": {"false_pass": naive, "false_contra": naive_c}}
        nulls[e] = {kk: v.tolist() for kk, v in samples.items()}
        pw = {}
        for alt, (pl_, pw_) in (("0.30", (0.65, 0.35)), ("0.20", (0.60, 0.40)), ("0.40", (0.70, 0.30))):
            vals = []
            for Bd in C.WORLD_B:
                z = C.shift_null(y, score_fn, day, Bd, (pl_, pw_), 1000, rng)
                vals.append(float(np.mean(z["stats"] > max(C.LW_MIN, thr["hi"]))) if ok else 0.0)
            pw[f"pass_at_{alt}"] = min(vals)
        power[e] = pw
        C.log(f"[a] MEC {e}: n {len(ix)} (W {nW} / L {nL}); thr {thr}; check {null[e]['check_B60']}; naive {null[e]['naive_z_0.05']}; power {pw}")
    power["joint_IS_pass_at_0.30"] = float(np.prod([power[e]["pass_at_0.30"] for e in C.IS]))
    out = {"symbols": st["symbols"], "n_closed": len(closed), "n_open": len(opened), "costs": costs, "rb1_tstop": rb_t, "rb1_edge20": rb_e,
           "rb1_edge20_thresholds": rb_thr, "counts": cnt, "mec_null": null, "mec_power": power, "cond_power": cond_power,
           "cond_thresholds": {e: {"hi": rb_thr[e]["hi_stored"], "lo": rb_thr[e]["lo_stored"]} for e in C.SEGS}}
    C.save("premise_a.json", out)
    C.save("premise_nulls_a.json", nulls)
    return out


# ============================================================================ b
def planted_recycling() -> dict:
    """Known answer: 3 slots; A, B, C enter at hours 0 / 4 / 8 and hold 200 h; D enters at 80 h, E at 100 h (each holds 10 h).
    Signal exits: D and E refused (slots). 72 h time stops: A leaves at 72 h, B at 76 h, C at 80 h -> D admitted at 80 h (C leaves
    exactly at D's entry) and E admitted. A candidate refused earlier is never admitted late."""
    h = C.H1
    t0 = C.ms(2022, 1, 3)
    names = ["A", "B", "C", "D", "E"]
    ent = np.asarray([t0, t0 + 4 * h, t0 + 8 * h, t0 + 80 * h, t0 + 100 * h], np.int64)
    ex_sig = np.asarray([t0 + 200 * h, t0 + 204 * h, t0 + 208 * h, t0 + 90 * h, t0 + 110 * h], np.int64)
    ex_72 = np.asarray([t0 + 72 * h, t0 + 76 * h, t0 + 80 * h, t0 + 90 * h, t0 + 110 * h], np.int64)
    syms = ["S1", "S2", "S3", "S4", "S5"]
    tab = [{s: frozenset() for s in syms}]
    oidx = np.zeros(5, np.int64)
    a_sig = B.run_book({"sym": syms, "entry_ms": ent, "exit_ms": ex_sig}, oidx, tab)["admitted"]
    a_72 = B.run_book({"sym": syms, "entry_ms": ent, "exit_ms": ex_72}, oidx, tab)["admitted"]
    # a late free slot must not admit an earlier refused candidate: F enters at 50 h (refused), slots free at 72 h; F stays refused
    ent2 = np.r_[ent[:3], t0 + 50 * h]
    a_late = B.run_book({"sym": syms[:4], "entry_ms": ent2, "exit_ms": np.r_[ex_72[:3], t0 + 60 * h]}, np.zeros(4, np.int64), tab)["admitted"]
    got = {"signal": [n for n, a in zip(names, a_sig, strict=True) if a], "72h": [n for n, a in zip(names, a_72, strict=True) if a],
           "late_refused_stays_refused": bool(not a_late[3])}
    got["ok"] = got["signal"] == ["A", "B", "C"] and got["72h"] == ["A", "B", "C", "D", "E"] and got["late_refused_stays_refused"]
    return got


def books(cd: dict, oidx: np.ndarray, tabs: dict, exits: dict) -> dict:
    out = {}
    for rule, ex in exits.items():
        c2 = {**cd, "exit_ms": ex}
        for arm, tab in tabs.items():
            out[(rule, arm)] = B.run_book(c2, oidx, tab)
    return out


def slotbind_rows(cd: dict, bk: dict, exits: dict) -> dict:
    out = {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        m = (cd["entry_ms"] >= lo) & (cd["entry_ms"] < hi)
        row = {"candidates": int(m.sum())}
        for (rule, arm), r in bk.items():
            hf = C.hours_full(cd["entry_ms"], exits[rule], r["admitted"], lo, min(hi, C.BN_END))
            row[f"{rule}|{arm}"] = {"admitted": int((r["admitted"] & m).sum()), "refused_slots": int(((r["why"] == 1) & m).sum()),
                                    "refused_clause": int(((r["why"] == 2) & m).sum()), "refused_held": int(((r["why"] == 3) & m).sum()), **hf}
        out[e] = row
    return out


def part_b() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.redata import sect as RS

    st, closed, opened = _load()
    paths = {s: st["data"][s]["path"] for s in st["symbols"]}
    K = B.Classes(st["symbols"], RS.effective_labels())
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L))
    oidx = K.origin_index(cd["entry_ms"])
    tabs = {"none": K.table("none"), "sector": K.table("sector")}
    exits = {"signal": cd["exit_ms"].copy()}
    for H in (C.TS_H, *C.BACKSTOPS):
        exits[str(int(H))] = C.exit_times(paths, cd["trades"], H)
    bk = books(cd, oidx, tabs, exits)
    # ---- RB-1: EDGE20's D-CLUSBLOCK counts at signal exits
    pb20 = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_b.json").read_text(encoding="utf-8"))["counts_clusblock"]
    rb = {}
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        m = (cd["entry_ms"] >= lo) & (cd["entry_ms"] < hi)
        rb[e] = {}
        for arm in ("none", "sector"):
            r = bk[("signal", arm)]
            mine = {"admitted": int((r["admitted"] & m).sum()), "blocked_slots": int(((r["why"] == 1) & m).sum()), "blocked_clause": int(((r["why"] == 2) & m).sum())}
            rb[e][arm] = {"mine": mine, "stored": pb20[e][arm], "equal": mine == pb20[e][arm]}
    C.log("[b] RB-1 D-CLUSBLOCK", rb)
    planted = planted_recycling()
    C.log("[b] planted recycling", planted)
    sb = slotbind_rows(cd, bk, exits)
    C.log("[b] D-SLOTBIND (outcome-free)", sb)
    # ---- PS-1(d) OVL-TSTOPSLOT-WS16: real-noise worlds of both skews from two proxies (signal-exit R only)
    null, power, tnull = {}, {}, {}
    R = cd["R"]
    for k, e in enumerate(C.SEGS):
        lo, hi = C.ERAS[e]
        end = min(hi, C.BN_END)
        nb = int(np.ceil((end - lo) / C.DAY / C.BLOCK_D))
        w = np.full(nb, float(C.BLOCK_D))
        w[-1] = (end - lo) / C.DAY - C.BLOCK_D * (nb - 1)
        m = (cd["entry_ms"] >= lo) & (cd["entry_ms"] < hi) & np.isfinite(R)
        b = C.block_ids(cd["entry_ms"], lo)
        ts, samples = {}, {}
        rng = np.random.default_rng(C.SEED + 300 + k)
        for proxy, rule in (("p1_signal_book", "signal"), ("p2_recycled_book", "72")):
            a = m & bk[(rule, "none")]["admitted"]
            x0 = R[a] - R[a].mean()
            for sgn, name in ((-1.0, "left"), (1.0, "right")):
                d = np.zeros(nb)
                np.add.at(d, b[a], sgn * x0)
                W, Wn = C.boot_worlds(d, w, C.N_WORLD_SLOT, rng)
                samples[f"{proxy}|{name}"] = (W, Wn)
                ts[f"{proxy}|{name}"] = C.t_stat(W, Wn)[1]
        thr = C.design_thresholds(list(ts.values()))
        Wl, Wln = samples["p1_signal_book|left"]
        Pf = E20.calib_p(Wl[:500], Wln[:500], rng, "flip", 1000)
        Wr, Wrn = samples["p1_signal_book|right"]
        Pfr = E20.calib_p(Wr[:500], Wrn[:500], rng, "flip", 1000)
        null[e] = {"design_t": thr, "false_pass": {kk: float(np.mean(v > thr["hi"])) for kk, v in ts.items()},
                   "false_contra": {kk: float(np.mean(v < thr["lo"])) for kk, v in ts.items()}, "blocks": nb,
                   "flip_0.05": {"left": E20.rates(Pf, 0.05), "right": E20.rates(Pfr, 0.05)}}
        tnull[e] = {kk: v.tolist() for kk, v in ts.items()}
        pw = {}
        for kk, (W, Wn) in samples.items():
            pw[f"pass_at_+{C.SLOT_EFFECT}|{kk}"] = float(np.mean(C.t_stat(W + C.SLOT_EFFECT * Wn, Wn)[1] > thr["hi"]))
            pw[f"contra_at_-{C.SLOT_EFFECT}|{kk}"] = float(np.mean(C.t_stat(W - C.SLOT_EFFECT * Wn, Wn)[1] < thr["lo"]))
        pw["pass"] = min(v for kk, v in pw.items() if kk.startswith("pass_at"))
        pw["contra"] = min(v for kk, v in pw.items() if kk.startswith("contra_at"))
        power[e] = pw
        C.log(f"[b] SLOT {e}: thr {thr}; false {null[e]['false_pass']} / {null[e]['false_contra']}; flip {null[e]['flip_0.05']}; power pass {pw['pass']} contra {pw['contra']}")
    power["joint_IS_pass"] = float(np.prod([power[e]["pass"] for e in C.IS]))
    out = {"rb1_clusblock": rb, "planted": planted, "slotbind": sb, "slot_null": null, "slot_power": power, "n_candidates": int(len(cd["sym"]))}
    C.save("premise_b.json", out)
    C.save("premise_nulls_b.json", tnull)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pa, pb = C.load("premise_a.json"), C.load("premise_b.json")
    RB1_TSTOP = {"E1": 166, "E2": 127, "E3": 172, "HO": 51}
    RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}
    checks = {
        "stream_20": len(pa["symbols"]) == 20,
        "rb1_tstop_exact": all(pa["rb1_tstop"][e][k] == pa["rb1_tstop"][e][k + "_stored"] for e in C.SEGS for k in ("n", "closed_winners", "losers"))
        and all(pa["rb1_tstop"][e]["share_diff"] < 1e-9 for e in C.SEGS) and all(pa["rb1_tstop"][e]["n"] == RB1_TSTOP[e] for e in C.SEGS),
        "rb1_edge20_counts_exact": all(pa["rb1_edge20"][e]["closed"] == pa["rb1_edge20"][e]["closed_stored"] == RB1_E20[e]
                                       and pa["rb1_edge20"][e]["open"] == pa["rb1_edge20"][e]["open_stored"]
                                       and pa["rb1_edge20"][e]["fires"] == pa["rb1_edge20"][e]["fires_stored"] for e in C.SEGS),
        "rb1_edge20_D_exact": all(pa["rb1_edge20"][e]["max_diff_D"] < 1e-9 for e in C.SEGS),
        "rb1_edge20_thresholds_exact": all(abs(pa["rb1_edge20_thresholds"][e]["hi"] - pa["rb1_edge20_thresholds"][e]["hi_stored"]) < 1e-9
                                           and abs(pa["rb1_edge20_thresholds"][e]["lo"] - pa["rb1_edge20_thresholds"][e]["lo_stored"]) < 1e-9
                                           and pa["rb1_edge20_thresholds"][e]["max_diff_t_samples"] < 1e-6 for e in C.SEGS),
        "mec_open72_ge_60_per_era": all(pa["mec_null"][e]["n_open72"] >= 60 and pa["mec_null"][e]["winners"] >= 20 for e in C.SEGS),
        "mec_shift_worlds_exist": all(pa["mec_null"][e]["thresholds"] is not None and min(v["n_shifts"] for v in pa["mec_null"][e]["worlds"].values()) >= 15
                                      for e in C.SEGS),
        "mec_null_verified_B60": all(pa["mec_null"][e]["check_B60"]["false_pass"] is not None and pa["mec_null"][e]["check_B60"]["false_pass"] <= 0.06
                                     and pa["mec_null"][e]["check_B60"]["false_contra"] <= 0.06 for e in C.SEGS),
        "rb1_clusblock_exact": all(pb["rb1_clusblock"][e][a]["equal"] for e in C.SEGS for a in ("none", "sector")),
        "recycling_planted_ok": bool(pb["planted"]["ok"]),
        "slot_design_null_calibrated": all(max(pb["slot_null"][e]["false_pass"].values()) <= 0.05 and max(pb["slot_null"][e]["false_contra"].values()) <= 0.05
                                           for e in C.SEGS),
        "slot_time_stop_changes_book_IS": all(pb["slotbind"][e]["72|none"]["admitted"] != pb["slotbind"][e]["signal|none"]["admitted"] for e in C.IS),
    }
    rel = ["data/research/tstop/res_bn.json", "data/research/edge20/premise_a.json", "data/research/edge20/premise_b.json", "data/research/edge20/res.json",
           "data/research/edge20/premise_nulls_a.json", "data/research/clusx/clusters_bn1h.json", "config/sectors.yaml"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in pa["symbols"]]
    rel += [p.relative_to(C.ROOT).as_posix() for s in pa["symbols"] for p in [C.ROOT / "data" / "research" / "casclong" / "bn1h_refresh" / f"{s}.parquet"] if p.is_file()]
    power = {"mec": pa["mec_power"], "cond": pa["cond_power"], "slot": pb["slot_power"]}
    out = {"id": "D-TSTOPX-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"mec": "l - w > max(0.20, hi) pass; < lo contra (circular-shift rank worlds, premise_a.json mec_null[e].thresholds)",
                          "cond": "EDGE20's design-null t thresholds (edge20 premise_a.json null[e].design_t, regenerated exactly)",
                          "slot": "design-null t thresholds (premise_b.json slot_null[e].design_t), no-clause 3-slot book (amendment)",
                          "block_days": C.BLOCK_D, "slots": C.SLOTS},
           "power": power, "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"MEC-TSTOP-R72SIGN-L": pa["mec_power"]["HO"]["pass_at_0.30"] < 0.5,
                  "OVL-TSTOPCOND-WS16-L": min(pa["cond_power"]["HO"]["pass_at_+0.10"], pa["cond_power"]["HO"]["pass_at_+0.10_right"]) < 0.5,
                  "OVL-TSTOPSLOT-WS16-L": pb["slot_power"]["HO"]["pass"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["a", "b", "assemble"]:
        {"a": part_a, "b": part_b, "assemble": assemble}[part]()
