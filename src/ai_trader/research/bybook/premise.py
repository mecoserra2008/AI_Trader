"""D-BYBOOK-P (BYBOOK premise; descriptive): RB-1 against BYSTREAM's frozen stream and counts, PS-1(d) real-design nulls and
IP-1 power for MEC-CLUS-JOINTSTOP-BY and MEC-REFUSED-BY, committed alone before registration and before any BYBOOK statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bybook.premise a | b | assemble

a  MEC-CLUS-JOINTSTOP-BY. The statistic rho = P(J | same 'unlab' cluster) / pbar is NOT computed on the real clusters. J is
   computed on every pair (the nulls need it); its level (pbar) is stored, not printed. Placebo structures (1,000 worlds each):
   'persistent' (same-size random partitions of each origin's pool, one key per coin: CLUSRISK's first placebo), 'rename' (a
   random renaming of the coins applied to the whole frozen code table: the real sizes, persistence and concentration on coins
   that trade together are kept; CLUSRISK's amendment 1), 'monthly' (a fresh size-preserving permutation per origin:
   budget-matched random pairs, EDGE20's Classes.permuted). Registered lines = the widest q95 / q05 over the three. The
   ideation-era line (persistent alone) is checked on renamed worlds. IP-1: ratios 1.5 / 2.0 / 3.0 planted in DAY CLUSTERS
   (common.plant_days) and, for comparison, CLUSRISK's Bernoulli planting.
b  MEC-REFUSED-BY. The real D = mean R(F) - mean R(A) is NOT computed. Nulls of the studentized statistic t = D / se (CR1 over
   30-day entry blocks): N1 within-block label permutation of the real book's closed admitted / refused trades (true D = 0;
   real heavy tails; 1,000 worlds); N2 the within-day arrival replay (each trade's entry moved to a random 4h close of its own
   UTC day, exit moved with it, ties random; the book re-run; 500 worlds), centred at the replay mean (stored, not printed).
   Registered: hi_t / lo_t = the largest q95 / smallest q05 of t* over N1 and N2. The ideation's rule (contra iff D below the
   replay null's q05; non-inferiority line from the replay spread) is checked on N1 worlds. IP-1 power at true D = 0, -0.05,
   +0.10 on N1 worlds.
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C


def load() -> tuple[dict, dict, list]:
    from ai_trader.research.bystream import common as BS
    from ai_trader.research.clusx import frozen as FZ

    BS.gate()
    S = BS.read_stream()
    rows = FZ._rows("by1h")
    return S, BS.load("premise.json"), rows


def pair_day(S: dict, PF: dict) -> np.ndarray:
    xa, xb = S["exit_i"][PF["a"]], S["exit_i"][PF["b"]]
    x = np.minimum(xa, xb)
    return np.where(x < C.INF, x // C.DAY, PF["t"] // C.DAY)


# ============================================================================ a
def part_a() -> dict:
    from ai_trader.research.clusrisk import common as CR

    S, bp, rows = load()
    PF = C.pair_frame(S, rows)
    J = {h: CR.joint_stop(S["why"], S["exit_i"], PF["a"], PF["b"], h) for h in (C.WIN_H, *C.WIN_ARMS)}
    day = pair_day(S, PF)
    T = PF["T"][C.PART]
    null, power, nulls, census = {}, {}, {}, {}
    for k, seg in enumerate(C.SEGS):
        rng = np.random.default_rng(C.SEED + 100 + k)
        base = np.flatnonzero((PF["seg"] == seg) & PF["same"])
        el, s_real = C.same_in(T, PF, base)
        idx = base[el]                                          # real eligible same-direction pairs of the segment
        J0, d0 = J[C.WIN_H][idx], day[idx]
        census[seg] = {"eligible": int(len(idx)), "same_cluster": int(s_real[el].sum())}
        # comparator pbar: pooled over N_DEN persistent relabels
        dx = dn = 0.0
        for _ in range(C.N_DEN):
            _, s = C.same_in(C.placebo(T, rng, "persistent"), PF, idx)
            dx += float((J0 & s).sum())
            dn += float(s.sum())
        pbar = dx / dn
        out = {}
        for mode in ("persistent", "rename", "monthly"):
            rho = np.full(C.N_NULL, np.nan)
            nsame = np.zeros(C.N_NULL, np.int64)
            pl_d = {str(r): np.full(C.N_NULL, np.nan) for r in (C.R_EFFECT, *C.R_ARMS)}
            pl_b = {str(r): np.full(C.N_NULL, np.nan) for r in (C.R_EFFECT,)}
            for i in range(C.N_NULL):
                _, s = C.same_in(C.placebo(T, rng, mode), PF, idx)
                r_, n_, _ = CR.ratio(J0, s, pbar)
                rho[i] = np.nan if r_ is None else r_
                nsame[i] = n_
                if mode != "monthly":
                    for rr in (C.R_EFFECT, *C.R_ARMS):
                        x, _, _ = CR.ratio(C.plant_days(J0, s, d0, rr, pbar, rng), s, pbar)
                        pl_d[str(rr)][i] = np.nan if x is None else x
                    x, _, _ = CR.ratio(CR.plant(J0, s, C.R_EFFECT, pbar, rng), s, pbar)
                    pl_b[str(C.R_EFFECT)][i] = np.nan if x is None else x
            out[mode] = {"rho": rho, "n_same": nsame, "plant_days": pl_d, "plant_bern": pl_b}
        cell = CR.ratio_cell(1.0, 0, [out[m]["rho"] for m in out])
        hi, lo = cell["hi"], cell["lo"]
        first = CR.ratio_cell(1.0, 0, [out["persistent"]["rho"]])
        thr = max(C.RATIO_MIN, hi)

        def fp(x, t):
            return float(np.mean(np.nan_to_num(x, nan=0) > t))

        def fc(x, t):
            return float(np.mean(np.nan_to_num(x, nan=np.inf) < t))
        null[seg] = {"hi": hi, "lo": lo, "thr_pass": thr,
                     "per_structure": {m: {"q05": float(np.nanpercentile(v["rho"], 5)), "q95": float(np.nanpercentile(v["rho"], 95)),
                                           "median": float(np.nanmedian(v["rho"])), "n_same_median": float(np.median(v["n_same"])),
                                           "false_pass": fp(v["rho"], thr), "false_contra": fc(v["rho"], lo)} for m, v in out.items()},
                     "first_placebo_line": {"hi": first["hi"], "lo": first["lo"], "false_pass_on_renamed": fp(out["rename"]["rho"], max(C.RATIO_MIN, first["hi"])),
                                            "false_contra_on_renamed": fc(out["rename"]["rho"], first["lo"]),
                                            "false_pass_on_monthly": fp(out["monthly"]["rho"], max(C.RATIO_MIN, first["hi"]))}}
        power[seg] = {"day_clustered": {m: {str(r): fp(out[m]["plant_days"][str(r)], thr) for r in (C.R_EFFECT, *C.R_ARMS)} for m in ("persistent", "rename")},
                      "bernoulli": {m: {str(C.R_EFFECT): fp(out[m]["plant_bern"][str(C.R_EFFECT)], thr)} for m in ("persistent", "rename")}}
        power[seg]["main"] = min(power[seg]["day_clustered"]["persistent"][str(C.R_EFFECT)], power[seg]["day_clustered"]["rename"][str(C.R_EFFECT)])
        nulls[seg] = {"pbar": pbar, **{m: out[m]["rho"] for m in out}}
        C.log(f"[a] {seg}: eligible {len(idx)}; hi {hi:.3f} lo {lo:.3f} (persistent alone {first['hi']:.3f} / {first['lo']:.3f}); "
              f"false {[(m, v['false_pass'], v['false_contra']) for m, v in null[seg]['per_structure'].items()]}; "
              f"first line on renamed {null[seg]['first_placebo_line']}; power {power[seg]}")
    out = {"census": census, "null": null, "power": power, "n_pairs": int(len(PF["t"])),
           "rb1_same_cluster": {s: census[s]["same_cluster"] for s in C.SEGS},
           "rb1_same_cluster_stored": {s: bp["counts"][s]["unlab"]["same_cluster_same_dir"] for s in C.SEGS},
           "rb1_eligible_stored": {s: bp["counts"][s]["unlab"]["eligible_same_dir"] for s in C.SEGS}}
    C.save("premise_a.json", out)
    C.save("premise_nulls_a.json", nulls)
    return out


# ============================================================================ b
def part_b() -> dict:
    S, bp, _rows = load()
    cd = C.candidates(S)
    bk = C.run_book(cd, C.SLOTS)
    A, F = bk["admitted"], bk["why"] == 1
    R = cd["R"]
    rng = np.random.default_rng(C.SEED + 300)
    # N2: replay worlds (the book spans both segments; one replay per world)
    rep = {seg: {"D": np.full(C.N_REPLAY, np.nan), "se": np.full(C.N_REPLAY, np.nan)} for seg in C.SEGS}
    for i in range(C.N_REPLAY):
        cw = C.replay_world(S, rng)
        bw = C.run_book(cw, C.SLOTS)
        for seg in C.SEGS:
            mw = C.seg_mask(cw, S, seg)
            st = C.diff_stat(cw["R"], mw & (bw["why"] == 1), mw & bw["admitted"], C.blocks(S, cw, seg))
            if st["D"] is not None:
                rep[seg]["D"][i], rep[seg]["se"][i] = st["D"], st["se"]
        if i % 100 == 0:
            C.log(f"[b] replay {i}/{C.N_REPLAY}")
    null, power, nulls, census = {}, {}, {}, {}
    for k, seg in enumerate(C.SEGS):
        m = C.seg_mask(cd, S, seg)
        blk = C.blocks(S, cd, seg)
        fin = np.isfinite(R)
        census[seg] = {"candidates": int(m.sum()), "admitted": int((m & A).sum()), "refused": int((m & F).sum()), "admitted_closed": int((m & A & fin).sum()),
                       "refused_closed": int((m & F & fin).sum()), "blocks": int(len(np.unique(blk[m & (A | F) & fin])))}
        rg = np.random.default_rng(C.SEED + 400 + k)
        Dp, sep = np.full(C.N_PERM, np.nan), np.full(C.N_PERM, np.nan)
        for i in range(C.N_PERM):
            nf, na = C.perm_world(R, m & F, m & A, blk, rg)
            st = C.diff_stat(R, nf, na, blk)
            if st["D"] is not None:
                Dp[i], sep[i] = st["D"], st["se"]
        tp = Dp / sep
        Dr_c = rep[seg]["D"] - np.nanmean(rep[seg]["D"])           # centred replay D (its mean is stored in the nulls file only)
        tr = Dr_c / rep[seg]["se"]
        hi_t = float(max(np.nanpercentile(tp, 95), np.nanpercentile(tr, 95)))
        lo_t = float(min(np.nanpercentile(tp, 5), np.nanpercentile(tr, 5)))
        # ideation's rule, checked on N1 worlds (centred terms): contra iff D < q05 of the replay null; NI line = D - (q95 - q50) of the replay null
        q05r, q50r, q95r = (float(np.nanpercentile(Dr_c, q)) for q in (5, 50, 95))
        naive = {"false_contra_replay_q05": float(np.nanmean(Dp < q05r)), "false_pass_ni_at_margin": float(np.nanmean((Dp + C.NI_MARGIN) - (q95r - q50r) > C.NI_MARGIN)),
                 "replay_sd": float(np.nanstd(Dr_c, ddof=1)), "perm_sd": float(np.nanstd(Dp, ddof=1)), "ratio_perm_to_replay_sd": float(np.nanstd(Dp, ddof=1) / np.nanstd(Dr_c, ddof=1))}
        reg = {"perm": {"false_pass_at_margin": float(np.nanmean(tp > hi_t)), "false_contra": float(np.nanmean(tp < lo_t))},
               "replay": {"false_pass_at_margin": float(np.nanmean(tr > hi_t)), "false_contra": float(np.nanmean(tr < lo_t))}}
        pw = {}
        for dl in C.D_EFFECTS:
            Dd = Dp + dl
            pw[str(dl)] = float(np.nanmean((Dd > C.NI_MARGIN) & ((Dd - C.NI_MARGIN) / sep > hi_t)))
        null[seg] = {"hi_t": hi_t, "lo_t": lo_t, "per_structure": {"perm": {"t_q05": float(np.nanpercentile(tp, 5)), "t_q95": float(np.nanpercentile(tp, 95))},
                                                                     "replay": {"t_q05": float(np.nanpercentile(tr, 5)), "t_q95": float(np.nanpercentile(tr, 95))}},
                     "registered_rule_size": reg, "ideation_rule": naive, "se_median_perm": float(np.nanmedian(sep)), "se_median_replay": float(np.nanmedian(rep[seg]["se"]))}
        power[seg] = pw
        nulls[seg] = {"perm_D": Dp, "perm_se": sep, "replay_D": rep[seg]["D"], "replay_se": rep[seg]["se"]}
        C.log(f"[b] {seg}: census {census[seg]}; hi_t {hi_t:.3f} lo_t {lo_t:.3f}; size {reg}; ideation {naive}; power {pw}")
    # arms census (counts only)
    arms = {}
    for k in C.SLOT_ARMS:
        b2 = C.run_book(cd, k)
        arms[str(k)] = {seg: {"admitted_closed": int((C.seg_mask(cd, S, seg) & b2["admitted"] & np.isfinite(R)).sum()),
                              "refused_closed": int((C.seg_mask(cd, S, seg) & (b2["why"] == 1) & np.isfinite(R)).sum())} for seg in C.SEGS}
    out = {"census": census, "null": null, "power": power, "arms_census": arms,
           "rb1_book_stored": {seg: bp["book"]["3"][seg] for seg in C.SEGS}}
    C.save("premise_b.json", out)
    C.save("premise_nulls_b.json", nulls)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    from ai_trader.research.bystream import common as BS

    pa, pb = C.load("premise_a.json"), C.load("premise_b.json")
    bsp = BS.load("premise.json")
    checks = {
        "bystream_gate": True,                                    # load() ran BS.gate() in parts a and b
        "rb1_same_cluster_pairs_equal_bystream": pa["rb1_same_cluster"] == pa["rb1_same_cluster_stored"]
                                                  and all(pa["census"][s]["eligible"] == pa["rb1_eligible_stored"][s] for s in C.SEGS),
        "rb1_book_equal_bystream": all(pb["census"][s]["admitted"] == pb["rb1_book_stored"][s]["admitted"]
                                       and pb["census"][s]["refused"] == pb["rb1_book_stored"][s]["refused_slots"] for s in C.SEGS),
        "same_cluster_pairs_ge_20": all(pa["census"][s]["same_cluster"] >= 20 for s in C.SEGS),
        "persistent_null_centred_on_1": all(abs(pa["null"][s]["per_structure"]["persistent"]["median"] - 1) < 0.15 for s in C.SEGS),
        "mec_registered_lines_calibrated": all(max(v["false_pass"] for v in pa["null"][s]["per_structure"].values()) <= 0.06
                                               and max(v["false_contra"] for v in pa["null"][s]["per_structure"].values()) <= 0.06 for s in C.SEGS),
        "refused_admitted_closed_IS_ge_30": pb["census"]["IS"]["admitted_closed"] >= 30,
        "refused_registered_t_calibrated": all(max(pb["null"][s]["registered_rule_size"][k][x] for k in ("perm", "replay")
                                                   for x in ("false_pass_at_margin", "false_contra")) <= 0.06 for s in C.SEGS),
    }
    rel = ["data/research/bystream/stream.parquet", "data/research/bystream/premise.json", "data/research/clusx/clusters_by1h.json"]
    out = {"id": "D-BYBOOK-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"partition": C.PART, "win_h": C.WIN_H, "ratio_min": C.RATIO_MIN, "n_den": C.N_DEN,
                          "mec_lines": {s: {"hi": pa["null"][s]["hi"], "lo": pa["null"][s]["lo"], "thr_pass": pa["null"][s]["thr_pass"]} for s in C.SEGS},
                          "refused_t_lines": {s: {"hi_t": pb["null"][s]["hi_t"], "lo_t": pb["null"][s]["lo_t"]} for s in C.SEGS},
                          "slots": C.SLOTS, "ni_margin": C.NI_MARGIN, "block_d": C.BLOCK_D},
           "power": {"mec": pa["power"], "refused": pb["power"]}, "sha256": {r: C.sha_file(C.ROOT / r) for r in rel},
           "stream_sha256": bsp["stream_sha256"]}
    out["ip1"] = {"MEC-CLUS-JOINTSTOP-BY-L": pa["power"]["HO"]["main"] < 0.5, "MEC-REFUSED-BY-L": pb["power"]["HO"]["0.0"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["a", "b", "assemble"]:
        {"a": part_a, "b": part_b, "assemble": assemble}[part]()
