"""D-TSTOPBY-P (TSTOPBY premise; descriptive): RB-1 reproductions, counts, PS-1(d) real-noise nulls and IP-1 power for the three
TSTOPBY ids, committed alone before registration and before any TSTOPBY statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tstopby.premise a | b | c | assemble

a  RB-1: (i) BYSTREAM's gate and D-BYSTREAM-P's stored counts from the frozen stream (trades, closed, open at the end, held past
   72 h per segment); (ii) TSTOP's stored by cells (winners 2,402 / 669 incl. the censoring rule, closed winners, losers, open at
   the end, added by rule) via tstop.core.cell_sample on the stream's enrich fields; (iii) the stream's stored time-stop columns
   re-derived from frozen code for six coins (captrue.data.coin_stream -> tstop.core.walk_symbol -> edge20.book.time_stop_r);
   (iv) TSTOPX's universe-L cells from frozen code (tstopx.run.mec / cond on edge20.book's walk: l, w, l - w and n per era;
   OVL-TSTOPCOND-WS16's D and t per era and its R < -0.5 arm) vs data/research/tstopx/res.json, and EDGE20's 1,200 h arm D per era
   vs data/research/edge20/res.json. Counts (no R, no sign at a mark): trades open at the 72 h mark (closed / open at the end),
   winners / losers among the closed ones, trades held past 1,200 h (closed / open). Ledger family labels via ledger.family_of.
b  PS-1(d) MEC-TSTOP-R72SIGN-BY: TSTOPX's circular-shift rank worlds (tstopx.common.shift_null; u-scores = tstop.core.rank_scores
   of the 72 h mark's open R, ranks only, ties at random; B 30 / 90 days; p 0.3 / 0.5 / 0.7, the real share masked), hi = the
   largest q95, lo = the smallest q05; out-of-design check B 60 at p 0.5; a second family (u-scores permuted within 30-day entry
   blocks, p grid) checks the shift-world lines; registered lines = the widest over both families. Companion: the naive
   two-proportion z test's false rate. IP-1 power at planted (p_loser, p_winner) with true l - w 0.20 / 0.30 / 0.40.
c  PS-1(d) overlays: EDGE20 / TSTOPX's real-noise worlds of both skews (edge20.common.boot_worlds over 30-day blocks, CR1 t) from
   proxies of the registered population's signal R (every trade of the segment; trades open at the data end marked at the last
   close): p1 all trades; p2 the trades open at the 72 h mark (OVL-TSTOPDEEP-BY acts only there); p3 the trades held past 1,200 h
   (OVL-BACKSTOP50-BY acts only there). Each proxy's values are centred on its own subset and zero elsewhere (block weights = all
   trades). Lines: the widest q95 / q05 over the proxies used (DEEP p1 + p2; BACKSTOP p1 + p3). Checks: the single-proxy (p1,
   EDGE20's) lines' false rates on the sparse proxies' worlds; the ideation's D-scale non-inferiority line's false pass at the
   margin; the block label-swap test's false rates (companion). IP-1 power: DEEP at +-0.10 R per trade; BACKSTOP NI pass at a true
   D of 0 and contradiction at -0.10.
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from ai_trader.research.bystream import common as BS

from . import common as C

RB1_TSTOP = BS.RB1_TSTOP
TX_OUT = C.ROOT / "data" / "research" / "tstopx"
E20_OUT = C.ROOT / "data" / "research" / "edge20"


def _stream() -> tuple[dict, dict]:
    BS.gate()
    S = BS.read_stream()
    return S, C.frame(S)


# ============================================================================ a
def _tstop_cells(S: dict) -> dict:
    from ai_trader.research.tstop import core as TK

    closed, opened = [], []
    for i in range(len(S["symbol"])):
        if S["exit_i"][i] < C.INF:
            closed.append({"entry_ms": int(S["entry_ms"][i]), "net_r": float(S["R"][i]), "hold_h": float(S["hold_h"][i])})
        else:
            opened.append({"entry_ms": int(S["entry_ms"][i]), "elapsed_h": float(S["elapsed_h"][i]), "m2m_r": float(S["m2m_r"][i])})
    out = {}
    for seg, (lo, hi) in C.SEGS.items():
        cs = TK.cell_sample(closed, opened, lo, hi)
        out[seg] = {"winners": int(len(cs["entry_ms"])), "closed_winners": cs["n_closed_winners"], "losers": cs["n_losers"], "open_at_end": cs["n_open"],
                    "open_added_by_rule": cs["n_open_added"]}
    return out


def _coin_check(S: dict, n_coins: int = 6) -> dict:
    """Re-derive the stored time-stop columns for a few coins from frozen code (entry / exit / net R / ts marks equal)."""
    from ai_trader.agent.trend_sleeves import stop_k
    from ai_trader.research.captrue import data as CD
    from ai_trader.research.edge20.book import time_stop_r
    from ai_trader.research.tstop import core as K

    syms = sorted(set(S["symbol"].tolist()))
    pick = [syms[int(j)] for j in np.linspace(0, len(syms) - 1, n_coins).round().astype(int)]
    res, worst = {}, 0.0
    for s in pick:
        st, _inf, _cl = CD.coin_stream(s)
        d = st["data"][s]
        tr, op = K.walk_symbol(s, d, stop_k(4.0), BS.BY_START, BS.BY_END + 10 * C.DAY)
        mine = []
        for t in tr:
            row = [int(t["entry_ms"]), int(t["exit_ms"]), float(t["net_r"])]
            for H in BS.TS_HOURS:
                x, f = time_stop_r(t, d["path"], H)
                row += [np.nan if x is None else float(x), bool(f)]
            mine.append(row)
        if op is not None:
            row = [int(op["entry_ms"]), None, np.nan]
            for H in BS.TS_HOURS:
                x, f = time_stop_r({**op, "exit_ms": None, "net_r": None}, d["path"], H)
                row += [np.nan if x is None else float(x), bool(f)]
            mine.append(row)
        ix = np.flatnonzero(S["symbol"] == s)
        ix = ix[np.argsort(S["entry_ms"][ix], kind="stable")]
        theirs = []
        for i in ix:
            row = [int(S["entry_ms"][i]), None if S["exit_i"][i] == C.INF else int(S["exit_i"][i]), float(S["R"][i])]
            for H in BS.TS_HOURS:
                x = S[f"ts{int(H)}_r"][i]
                row += [np.nan if x is None else float(x), bool(S[f"ts{int(H)}_fired"][i])]
            theirs.append(row)
        mine.sort(key=lambda r: r[0])
        same_n = len(mine) == len(theirs)
        ok = same_n
        if same_n:
            for a, b in zip(mine, theirs, strict=True):
                if a[0] != b[0] or a[1] != b[1] or any(a[k] != b[k] for k in range(4, len(a), 2)):
                    ok = False
                for k in [2] + list(range(3, len(a), 2)):
                    if np.isfinite(a[k]) or np.isfinite(b[k]):
                        worst = max(worst, abs(a[k] - b[k]) if np.isfinite(a[k]) and np.isfinite(b[k]) else np.inf)
        res[s] = {"n_mine": len(mine), "n_stream": len(theirs), "equal": bool(ok)}
        del st, d
    return {"coins": res, "all_equal": all(v["equal"] for v in res.values()), "max_abs_diff_R": float(worst)}


def _tstopx_rb1() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.edge20 import book as B
    from ai_trader.research.tstopx import run as TR

    pa = json.loads((TX_OUT / "premise_a.json").read_text(encoding="utf-8"))
    na = json.loads((TX_OUT / "premise_nulls_a.json").read_text(encoding="utf-8"))
    ref = json.loads((TX_OUT / "res.json").read_text(encoding="utf-8"))
    ref20 = json.loads((E20_OUT / "res.json").read_text(encoding="utf-8"))["tstop72"]
    st = B.stream()
    closed, opened = B.walk(st)
    costs = TS._costs()
    paths = {s: st["data"][s]["path"] for s in st["symbols"]}
    mc = TR.mec(closed, paths, costs, pa, na)
    cc = TR.cond(closed, opened, paths, costs, pa)
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    R = np.asarray([t["net_r"] for t in closed], float)
    out = {}
    for e in ("E1", "E2", "E3", "HO"):
        lo, hi = TX_ERAS[e]
        ix = np.flatnonzero((ent >= lo) & (ent < hi))
        d1200 = float(np.mean([B.time_stop_r(closed[i], paths[closed[i]["symbol"]], 1200.0, costs)[0] for i in ix]) - R[ix].mean())
        a, b = mc["cells"][e], ref["mec"]["cells"][e]
        c, d = cc["cells"][e], ref["cond"]["cells"][e]
        ad, bd = cc["arms"][e]["72h_R<-0.5"], ref["cond"]["arms"][e]["72h_R<-0.5"]
        out[e] = {"mec": {k: (a[k], b[k]) for k in ("lw", "l", "w", "n", "winners", "losers")},
                  "cond": {k: (c[k], d[k]) for k in ("D", "t", "n")}, "deep_arm": {k: (ad[k], bd[k]) for k in ("D", "t")},
                  "edge20_1200": (d1200, ref20["arms"][e]["1200"]["D"])}
        diffs = [abs(x - y) for x, y in [*out[e]["mec"].values(), *out[e]["cond"].values(), *out[e]["deep_arm"].values(), out[e]["edge20_1200"]]]
        out[e]["max_abs_diff"] = float(max(diffs))
    out["verdict_mec"] = (mc["verdict"], ref["mec"]["verdict"])
    return out


TX_ERAS = {"E1": (C.ms(2021, 1, 1), C.ms(2023, 1, 1)), "E2": (C.ms(2023, 1, 1), C.ms(2024, 7, 1)), "E3": (C.ms(2024, 7, 1), C.ms(2026, 7, 1)),
           "HO": (C.ms(2026, 7, 1), C.ms(2026, 12, 28))}


def part_a() -> dict:
    S, F = _stream()
    pr = json.loads((BS.OUT / "premise.json").read_text(encoding="utf-8"))
    # (i) D-BYSTREAM-P's stored counts
    rb_c = {}
    for seg in C.SEG_LIST:
        me = C.seg_mask(F, seg)
        held72 = me & ((np.nan_to_num(S["hold_h"].astype(float), nan=-1) > 72) | (np.nan_to_num(S["elapsed_h"].astype(float), nan=-1) > 72))
        mine = {"trades": int(me.sum()), "closed": int((me & F["closed"]).sum()), "open_at_end": int((me & ~F["closed"]).sum()),
                "open_72h_after_entry": int(held72.sum())}
        rb_c[seg] = {"mine": mine, "stored": {k: pr["counts"][seg][k] for k in mine}, "equal": mine == {k: pr["counts"][seg][k] for k in mine}}
    C.log("[a] RB-1 (i) D-BYSTREAM-P counts", rb_c)
    # (ii) TSTOP's stored by cells
    tc = _tstop_cells(S)
    rb_t = {seg: {"mine": tc[seg], "stored": RB1_TSTOP[seg], "stored_bystream": pr["rb1"]["cells"][seg],
                  "equal": all(tc[seg][k] == RB1_TSTOP[seg][k] == pr["rb1"]["cells"][seg][k] for k in RB1_TSTOP[seg])} for seg in C.SEG_LIST}
    C.log("[a] RB-1 (ii) TSTOP by cells", rb_t)
    # (iii) stored time-stop columns from frozen code
    cc = _coin_check(S)
    C.log("[a] RB-1 (iii) coin check", cc)
    # (iv) TSTOPX's universe-L cells
    tx = _tstopx_rb1()
    C.log("[a] RB-1 (iv) TSTOPX universe L", {e: tx[e]["max_abs_diff"] for e in ("E1", "E2", "E3", "HO")}, tx["verdict_mec"])
    # counts (no R, no sign at a mark)
    cnt = {}
    for seg in C.SEG_LIST:
        me = C.seg_mask(F, seg)
        ms_ = C.mec_sample(F, seg)
        lo, _ = C.SEGS[seg]
        cnt[seg] = {"trades": int(me.sum()), "closed": int((me & F["closed"]).sum()), "open_at_end": int((me & ~F["closed"]).sum()),
                    "open72_closed": int(len(ms_["ix"])), "open72_open_at_end": int((me & ~F["closed"] & F["f72"]).sum()),
                    "open72_winners": int(ms_["win"].sum()), "open72_losers": int((~ms_["win"]).sum()),
                    "closed_before_mark": int((me & F["closed"] & ~F["f72"]).sum()),
                    "held1200_closed": int((me & F["closed"] & F["f1200"]).sum()), "held1200_open_at_end": int((me & ~F["closed"] & F["f1200"]).sum()),
                    "entry_days_open72": int(len(np.unique(ms_["day"]))), "blocks": int(len(np.unique(C.block_ids(F["entry"][me], lo, C.BLOCK_D)))),
                    "r_sig_finite": bool(np.isfinite(F["R_sig"][me]).all()),
                    "r72_finite_when_fired": bool(np.isfinite(F["r72"][me & F["f72"]]).all()),
                    "r1200_finite_when_fired": bool(np.isfinite(F["r1200"][me & F["f1200"]]).all())}
    C.log("[a] counts", cnt)
    fam = {"DESKAUD": C.ledger_family("DESKAUD"), "TRISK": C.ledger_family("TRISK")}
    nt = {"FORECAST": C.n_trials("FORECAST"), "TREND_OVERLAY": C.n_trials("TREND_OVERLAY"), "PROGRAM": C.n_trials("PROGRAM")}
    C.log("[a] ledger", fam, nt)
    out = {"rb1_bystream_counts": rb_c, "rb1_tstop": rb_t, "rb1_coins": cc, "rb1_tstopx": tx, "counts": cnt, "ledger_family": fam, "n_trials": nt,
           "stream_sha256": pr["stream_sha256"]}
    C.save("premise_a.json", out)
    return out


# ============================================================================ b
def part_b() -> dict:
    from ai_trader.research.tstop import core as TK

    _, F = _stream()
    null, power, nulls = {}, {}, {}
    for k, seg in enumerate(C.SEG_LIST):
        ms_ = C.mec_sample(F, seg)
        y, day, r72, ent = ms_["win"], ms_["day"], ms_["r72"], ms_["entry"]

        def score_fn(rng, r72=r72):
            return TK.rank_scores(r72, rng)

        rng = np.random.default_rng(C.SEED + 100 + k)
        samples, meta = {}, {}
        for Bd in C.WORLD_B:
            for p in C.P_GRID:
                z = C.shift_null(y, score_fn, day, Bd, p, C.N_WORLD, rng)
                samples[f"shift|B{Bd}|p{p}"] = z["stats"]
                meta[f"shift|B{Bd}|p{p}"] = {"B_eff": z["B_eff"], "n_shifts": z["n_shifts"], "q05": float(np.percentile(z["stats"], 5)),
                                             "q95": float(np.percentile(z["stats"], 95)), "sd": float(np.std(z["stats"]))}
        thr_shift = {"hi": float(max(np.percentile(v, 95) for v in samples.values())), "lo": float(min(np.percentile(v, 5) for v in samples.values()))}
        perm = {}
        for p in C.P_GRID:
            z = C.perm_null(y, score_fn, ent, seg, p, C.N_PERM, rng)
            perm[f"perm|p{p}"] = z
            meta[f"perm|p{p}"] = {"q05": float(np.percentile(z, 5)), "q95": float(np.percentile(z, 95)), "sd": float(np.std(z))}
        shift_on_perm = {kk: {"false_pass": float(np.mean(v > thr_shift["hi"])), "false_contra": float(np.mean(v < thr_shift["lo"]))} for kk, v in perm.items()}
        allv = {**samples, **perm}
        thr = {"hi": float(max(np.percentile(v, 95) for v in allv.values())), "lo": float(min(np.percentile(v, 5) for v in allv.values()))}
        chk = C.shift_null(y, score_fn, day, C.WORLD_CHECK, 0.5, C.N_WORLD, rng)
        nL, nW = int((~y).sum()), int(y.sum())
        zden = np.sqrt(0.25 * (1 / nL + 1 / nW))
        naive = {kk: {"false_pass": float(np.mean(v / zden > 1.645)), "false_contra": float(np.mean(v / zden < -1.645))}
                 for kk, v in (("shift|B30|p0.5", samples["shift|B30|p0.5"]), ("perm|p0.5", perm["perm|p0.5"]))}
        null[seg] = {"worlds": meta, "thresholds_shift_only": thr_shift, "thresholds": thr, "n": len(y), "winners": nW, "losers": nL,
                     "shift_lines_on_perm_worlds": shift_on_perm,
                     "check_B60": {"B_eff": chk["B_eff"], "n_shifts": chk["n_shifts"], "false_pass": float(np.mean(chk["stats"] > thr["hi"])),
                                   "false_pass_with_floor": float(np.mean(chk["stats"] > max(C.LW_MIN, thr["hi"]))),
                                   "false_contra": float(np.mean(chk["stats"] < thr["lo"]))},
                     "naive_z_0.05": naive}
        nulls[seg] = {kk: np.asarray(v).tolist() for kk, v in allv.items()}
        pw = {}
        for alt, (pl_, pw_) in C.LW_ALTS.items():
            vals = []
            for Bd in C.WORLD_B:
                z = C.shift_null(y, score_fn, day, Bd, (pl_, pw_), 1000, rng)
                vals.append(float(np.mean(z["stats"] > max(C.LW_MIN, thr["hi"]))))
            pw[f"pass_at_{alt}"] = min(vals)
        power[seg] = pw
        C.log(f"[b] MEC {seg}: n {len(y)} (W {nW} / L {nL}); thr shift {thr_shift} widest {thr}; shift-on-perm {shift_on_perm}; "
              f"check {null[seg]['check_B60']}; naive {naive}; power {pw}")
    out = {"mec_null": null, "mec_power": power}
    C.save("premise_b.json", out)
    C.save("premise_nulls_b.json", nulls)
    return out


# ============================================================================ c
def part_c() -> dict:
    from ai_trader.research.edge20 import common as E20

    _, F = _stream()
    subs = C.proxy_subsets(F)
    use = C.OVL_PROXIES
    null, power, tnull = {}, {}, {}
    for k, seg in enumerate(C.SEG_LIST):
        rng = np.random.default_rng(C.SEED + 300 + k)
        worlds = {p: C.proxy_worlds(F, seg, subs[p], rng) for p in subs}
        ts = {f"{p}|{sk}": C.t_stat(*worlds[p][sk])[1] for p in subs for sk in ("left", "right")}
        Ds = {f"{p}|{sk}": C.t_stat(*worlds[p][sk])[0] for p in subs for sk in ("left", "right")}
        null[seg], power[seg], tnull[seg] = {}, {}, {}
        for ov, prox in use.items():
            keys = [f"{p}|{sk}" for p in prox for sk in ("left", "right")]
            thr = C.design_thresholds([ts[kk] for kk in keys])
            thr1 = C.design_thresholds([ts[f"p1_all|{sk}"] for sk in ("left", "right")])
            single_on_sparse = {kk: {"false_pass": float(np.mean(ts[kk] > thr1["hi"])), "false_contra": float(np.mean(ts[kk] < thr1["lo"]))} for kk in keys}
            fr = {kk: {"false_pass": float(np.mean(ts[kk] > thr["hi"])), "false_contra": float(np.mean(ts[kk] < thr["lo"]))} for kk in keys}
            row = {"design_t": {"hi": thr["hi"], "lo": thr["lo"]}, "design_t_p1_only": {"hi": thr1["hi"], "lo": thr1["lo"]},
                   "p1_lines_on_each_proxy": single_on_sparse, "false_rates_registered": fr, "blocks": int(worlds["p1_all"]["left"][0].shape[1])}
            pw = {}
            if ov == "deep":
                for kk in keys:
                    p, sk = kk.split("|")
                    W, Wn = worlds[p][sk]
                    pw[f"pass_at_+{C.DEEP_EFFECT}|{kk}"] = float(np.mean(C.t_stat(W + C.DEEP_EFFECT * Wn, Wn)[1] > thr["hi"]))
                    pw[f"contra_at_-{C.DEEP_EFFECT}|{kk}"] = float(np.mean(C.t_stat(W - C.DEEP_EFFECT * Wn, Wn)[1] < thr["lo"]))
                pw["pass"] = min(v for kk, v in pw.items() if kk.startswith("pass_at"))
                pw["contra"] = min(v for kk, v in pw.items() if kk.startswith("contra_at"))
                # companion: the ideation-era block label-swap test at 0.05 on p1 worlds (EDGE20 found it miscalibrated)
                Wl, Wln = worlds["p1_all"]["left"]
                Wr, Wrn = worlds["p1_all"]["right"]
                Pl = E20.calib_p(Wl[:300], Wln[:300], rng, "flip", 999)
                Pr = E20.calib_p(Wr[:300], Wrn[:300], rng, "flip", 999)
                row["flip_0.05_p1"] = {"left": E20.rates(Pl, 0.05), "right": E20.rates(Pr, 0.05)}
            else:
                m = -C.NI_MARGIN
                for kk in keys:
                    p, sk = kk.split("|")
                    W, Wn = worlds[p][sk]
                    for true_d in C.BS_EFFECTS:
                        D_, t_ = C.t_stat(W + (true_d + m) * Wn, Wn)
                        pw[f"ni_pass_at_{true_d}|{kk}"] = float(np.mean((D_ > 0) & (t_ > thr["hi"])))   # D - margin > 0 and t_NI > hi
                        D0, t0 = C.t_stat(W + true_d * Wn, Wn)
                        pw[f"contra_at_{true_d}|{kk}"] = float(np.mean((D0 < 0) & (t0 < thr["lo"])))
                pw["ni_pass_at_0.0"] = min(v for kk, v in pw.items() if kk.startswith("ni_pass_at_0.0|"))
                pw["contra_at_-0.1"] = min(v for kk, v in pw.items() if kk.startswith("contra_at_-0.1|"))
                pw["ni_false_pass_at_margin"] = max(float(np.mean(C.t_stat(*worlds[kk.split("|")[0]][kk.split("|")[1]])[1] > thr["hi"])) for kk in keys)
                # the ideation's D-scale rule: pass iff D - q95(D*; p1) > margin; false pass at a true D = margin on each proxy's worlds
                hiD = float(max(np.percentile(Ds[f"p1_all|{sk}"], 95) for sk in ("left", "right")))
                row["ideation_D_line"] = {"hi_D_p1": hiD, "false_pass_at_margin": {kk: float(np.mean(Ds[kk] > hiD)) for kk in keys}}
            null[seg][ov] = row
            power[seg][ov] = pw
            tnull[seg][ov] = {kk: ts[kk].tolist() for kk in keys}
            C.log(f"[c] {ov} {seg}: thr {row['design_t']} (p1 only {row['design_t_p1_only']}); p1 lines on proxies {single_on_sparse}; "
                  f"{'flip ' + str(row.get('flip_0.05_p1')) if ov == 'deep' else 'ideation D-line ' + str(row['ideation_D_line'])}; power "
                  f"{ {kk: v for kk, v in pw.items() if '|' not in kk} }")
    out = {"ovl_null": null, "ovl_power": power}
    C.save("premise_c.json", out)
    C.save("premise_nulls_c.json", tnull)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pa, pb, pc = C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    tx = pa["rb1_tstopx"]
    checks = {
        "rb1_bystream_counts_exact": all(pa["rb1_bystream_counts"][s]["equal"] for s in C.SEG_LIST),
        "rb1_tstop_by_cells_exact": all(pa["rb1_tstop"][s]["equal"] for s in C.SEG_LIST) and pa["rb1_tstop"]["IS"]["mine"]["winners"] == 2402
        and pa["rb1_tstop"]["HO"]["mine"]["winners"] == 669,
        "rb1_stream_columns_from_frozen_code": bool(pa["rb1_coins"]["all_equal"]) and pa["rb1_coins"]["max_abs_diff_R"] < 1e-9,
        "rb1_tstopx_universe_L_exact": all(tx[e]["max_abs_diff"] < 1e-9 for e in ("E1", "E2", "E3", "HO")) and tx["verdict_mec"][0] == tx["verdict_mec"][1],
        "ledger_labels": pa["ledger_family"] == {"DESKAUD": "FORECAST", "TRISK": "TREND_OVERLAY"},
        "inputs_finite": all(pa["counts"][s][k] for s in C.SEG_LIST for k in ("r_sig_finite", "r72_finite_when_fired", "r1200_finite_when_fired")),
        "mec_open72_ge_200_per_seg": all(pa["counts"][s]["open72_closed"] >= 200 and pa["counts"][s]["open72_winners"] >= 50 for s in C.SEG_LIST),
        "mec_shift_worlds_exist": all(min(v["n_shifts"] for k, v in pb["mec_null"][s]["worlds"].items() if k.startswith("shift")) >= 15 for s in C.SEG_LIST),
        "mec_null_verified_B60": all(pb["mec_null"][s]["check_B60"]["false_pass"] <= 0.06 and pb["mec_null"][s]["check_B60"]["false_contra"] <= 0.06
                                     for s in C.SEG_LIST),
        "ovl_lines_calibrated": all(max(v["false_pass"] for v in pc["ovl_null"][s][ov]["false_rates_registered"].values()) <= 0.05
                                    and max(v["false_contra"] for v in pc["ovl_null"][s][ov]["false_rates_registered"].values()) <= 0.05
                                    for s in C.SEG_LIST for ov in ("deep", "backstop")),
        "backstop_acts_on_trades": all(pa["counts"][s]["held1200_closed"] + pa["counts"][s]["held1200_open_at_end"] >= 20 for s in ("IS",)),
    }
    rel = ["data/research/bystream/stream.parquet", "data/research/bystream/premise.json", "data/research/tstopx/res.json",
           "data/research/tstopx/premise_a.json", "data/research/tstopx/premise_nulls_a.json", "data/research/edge20/res.json"]
    power = {"mec": pb["mec_power"], "deep": {s: pc["ovl_power"][s]["deep"] for s in C.SEG_LIST}, "backstop": {s: pc["ovl_power"][s]["backstop"] for s in C.SEG_LIST}}
    out = {"id": "D-TSTOPBY-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"mec": "l - w > max(0.20, hi) pass; < lo contra (premise_b.json mec_null[seg].thresholds: widest over shift and block-permutation families)",
                          "deep": "D > 0 and t > hi pass; D < 0 and t < lo contra (premise_c.json ovl_null[seg].deep.design_t: widest over p1 / p2, both skews)",
                          "backstop": "D > -0.05 and (D + 0.05) / se > hi pass; D < 0 and D / se < lo contra (premise_c.json ovl_null[seg].backstop.design_t: widest over p1 / p3)",
                          "population_overlays": "every trade entered in the segment; open at the data end marked at the last close (m2m_r)",
                          "population_mec": "closed trades still open at the 72 h mark", "block_days": C.BLOCK_D},
           "power": power, "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"MEC-TSTOP-R72SIGN-BY-L": pb["mec_power"]["HO"]["pass_at_0.30"] < 0.5,
                  "OVL-TSTOPDEEP-BY-L": pc["ovl_power"]["HO"]["deep"]["pass"] < 0.5,
                  "OVL-BACKSTOP50-BY-L": pc["ovl_power"]["HO"]["backstop"]["ni_pass_at_0.0"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["a", "b", "c", "assemble"]:
        {"a": part_a, "b": part_b, "c": part_c, "assemble": assemble}[part]()
