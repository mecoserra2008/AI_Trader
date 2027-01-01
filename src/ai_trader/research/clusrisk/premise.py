"""D-CLUSRISK-P (CLUSRISK premise; descriptive): RB-1 reproductions, the pair census, PS-1(d) real-noise nulls and IP-1 power for
both CLUSRISK ids, committed alone before registration and before any CLUSRISK statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusrisk.premise a | b | c | assemble

a  MEC-CLUS-JOINTSTOP. RB-1: EDGE20's stream (closed trades per era 560 / 469 / 790 / 131 and the stored n_closed), D-CLUSBLOCK's
   stored counts (edge20.premise.clusblock_counts, frozen, against data/research/edge20/premise_b.json) and the four books'
   admitted-set hashes (against res.json); this module's id table agrees with clusx.frozen.same_bet on every census pair.
   CENSUS (no outcome): per era (by the later entry) concurrent pairs of trades of different coins, same / opposite direction,
   eligible under 'lab' / 'all' (both coins in the partition at the pair's origin), same-cluster, same-label, distinct coin pairs.
   PS-1(d): the statistic rho = P(J | same cluster) / P(J | same placebo cluster) is never computed on the real clusters. Nulls =
   placebo worlds: the real clusters replaced by a size-preserving relabel of each origin's eligible pool, (i) persistent (one key
   per coin: the real clusters' month-to-month persistence kept; cluster structure), (ii) persistent on the sector-label structure,
   (iii) monthly re-drawn (EDGE20's Classes.permuted; companion, expected too narrow); the comparator pools N_DEN persistent
   draws. Checks: the null ratio is centred on 1 (placebo 1.0 by construction); the NOMINAL rule (30-day block bootstrap lower
   bound > 1 and rho > 1.5) is run on N_NOMCHK persistent placebo worlds and its false-pass rate reported. IP-1 power: planted
   ratios 1.5 / 2.0 / 3.0 on the persistent worlds against the registered thresholds. J is computed on every pair (the nulls
   need it); its level is not printed.
b  OSA-CLUSRISK-BOOK. EDGE20's 3-slot books with the sector clause and the 'lab' cluster clause; the share of era days on which
   the two books' open sets differ (outcome-free; the ideation's drop rule at 10 %); daily book net R marked to market (no ES5 of
   the real books is computed). PS-1(d): EDGE20's placebo pairs (cluster structure 500, sector structure 250, monthly ids) plus
   persistent-id cluster pairs (250): D* = ES5(book 1) - ES5(book 0) per era; the ideation's block label-swap companion checked on
   placebo pairs. IP-1 power: the placebo D shifted by +0.05 / +0.10 / +0.20 R per day.
c  RB-1: CLUSX's stored OSA-ALTBETA-CLAUSE E3 D (+0.0929) rebuilt from the frozen clusx.alt functions on CLUSTR's bn1h panel.
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import hashlib
import sys

import numpy as np

from . import common as C

RB1_TRADES = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}


# ============================================================================ shared loader
def load_all() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.clusx import frozen as FZ
    from ai_trader.research.edge20 import book as B
    from ai_trader.research.redata import sect as RS

    st = B.stream()
    closed, opened = B.walk(st)
    labels = RS.effective_labels()
    K = B.Classes(st["symbols"], labels)
    cd = B.candidates(closed, opened, list(TS.UNIVERSE_L))
    oidx = K.origin_index(cd["entry_ms"])
    syms = list(st["symbols"])
    six = {s: i for i, s in enumerate(syms)}
    tr = cd["trades"]
    sym_i = np.asarray([six[t["symbol"]] for t in tr], np.int64)
    side = np.asarray([int(t["side"]) for t in tr], np.int64)
    why = np.asarray([t.get("why") or "open" for t in tr])
    rows = FZ._rows("bn1h")
    C.log(f"[load] {len(syms)} symbols; closed {len(closed)}, open {len(opened)}; candidates {len(tr)}; origins {len(rows)}")
    return {"st": st, "closed": closed, "opened": opened, "labels": labels, "K": K, "cd": cd, "oidx": oidx, "syms": syms, "sym_i": sym_i,
            "side": side, "why": why, "rows": rows}


def pair_frame(L: dict) -> dict:
    """Pairs with their origin index, era, same-direction flag and the 'lab' / 'all' / label code tables."""
    cd = L["cd"]
    P = C.concurrent_pairs(L["sym_i"], L["side"], cd["entry_ms"], cd["exit_ms"])
    q = L["K"].origin_index(P["t"])
    assert (q >= 0).all()
    era = np.full(len(P["t"]), "", dtype=object)
    for e in C.SEGS:
        lo, hi = C.ERAS[e]
        era[(P["t"] >= lo) & (P["t"] < hi)] = e
    T = {p: C.id_table(L["rows"], L["syms"], p) for p in (C.PART, C.PART_ARM)}
    LB = C.label_table(T[C.PART], L["syms"], L["labels"])
    return {**P, "q": q, "era": era, "as": L["sym_i"][P["a"]], "bs": L["sym_i"][P["b"]], "T": T, "LAB": LB}


def den_pool(Cw: np.ndarray, PF: dict, J: np.ndarray, m: np.ndarray, rng, n: int, persistent: bool = True) -> tuple[float, np.ndarray, np.ndarray]:
    """The comparator: P(J | same placebo) pooled over n relabels (ratio of sums), and per-pair pooled J / n weights for the
    nominal bootstrap."""
    dx, dn = np.zeros(len(J)), np.zeros(len(J))
    for _ in range(n):
        Pl = C.relabel(Cw, rng, persistent)
        _, s = C.same_code(Pl, PF["q"], PF["as"], PF["bs"])
        s &= m
        dx += (J & s)
        dn += s
    return (float(dx.sum() / dn.sum()) if dn.sum() > 0 else float("nan")), dx, dn


def placebo(Cw: np.ndarray, rng, mode: str) -> np.ndarray:
    """'persistent' / 'monthly' relabels of each origin's pool (common.relabel); 'rename' a random renaming of the coins
    (common.rename; premise amendment 1)."""
    return C.rename(Cw, rng) if mode == "rename" else C.relabel(Cw, rng, mode == "persistent")


def null_ratios(Cw: np.ndarray, PF: dict, J: np.ndarray, m: np.ndarray, pbar: float, rng, n: int, mode: str = "persistent",
                r_plant: tuple = (), p_plant: float | None = None) -> dict:
    out = {"rho": np.full(n, np.nan), "n_same": np.zeros(n, np.int64), "plant": {str(r): np.full(n, np.nan) for r in r_plant}}
    for i in range(n):
        Pl = placebo(Cw, rng, mode)
        _, s = C.same_code(Pl, PF["q"], PF["as"], PF["bs"])
        s &= m
        r, ns, _ = C.ratio(J, s, pbar)
        out["rho"][i] = np.nan if r is None else r
        out["n_same"][i] = ns
        for rr in r_plant:
            Jp = C.plant(J, s, rr, p_plant if p_plant is not None else pbar, rng)
            x, _, _ = C.ratio(Jp, s, pbar)
            out["plant"][str(rr)][i] = np.nan if x is None else x
    return out


# ============================================================================ a
def part_a() -> dict:
    import json

    from ai_trader.research.clusx import frozen as FZ
    from ai_trader.research.edge20 import book as B
    from ai_trader.research.edge20 import premise as E20P

    L = load_all()
    cd, K, oidx = L["cd"], L["K"], L["oidx"]
    # ---- RB-1: EDGE20's trade counts, D-CLUSBLOCK counts and admitted hashes
    pb = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_b.json").read_text(encoding="utf-8"))
    pa = json.loads((C.ROOT / "data" / "research" / "edge20" / "premise_a.json").read_text(encoding="utf-8"))
    res = json.loads((C.ROOT / "data" / "research" / "edge20" / "res.json").read_text(encoding="utf-8"))
    closed_e = {e: sum(C.ERAS[e][0] <= t["entry_ms"] < C.ERAS[e][1] for t in L["closed"]) for e in C.SEGS}
    bk = E20P.books_for(cd, oidx, K, keep_open=True)
    cnt = E20P.clusblock_counts(cd, oidx, K, bk)
    hashes = {arm: hashlib.sha256(np.packbits(r["admitted"]).tobytes()).hexdigest()[:16] for arm, r in bk.items()}
    rb = {"closed_per_era": closed_e, "closed_per_era_ideation": RB1_TRADES, "n_closed": len(L["closed"]), "n_closed_stored": pa["n_closed"],
          "clusblock_equal": cnt == pb["counts_clusblock"], "admitted_hash": hashes, "admitted_hash_stored": res["cluscap"]["admitted_hash"],
          "n_candidates": len(cd["sym"]), "n_candidates_stored": pb["n_candidates"]}
    C.log("[a] RB-1", {k: v for k, v in rb.items() if k not in ("admitted_hash", "admitted_hash_stored")}, rb["admitted_hash"] == rb["admitted_hash_stored"])
    # ---- pairs and census (no outcome)
    PF = pair_frame(L)
    T, LB = PF["T"], PF["LAB"]
    # frozen reader agreement: same code <=> clusx.frozen.same_bet at the pair time (every same-direction pair, both partitions)
    agree, n_chk = True, 0
    for p in (C.PART, C.PART_ARM):
        _, s = C.same_code(T[p], PF["q"], PF["as"], PF["bs"])
        for k in np.flatnonzero(PF["same"]):
            a, b = L["syms"][PF["as"][k]], L["syms"][PF["bs"][k]]
            fz = FZ.same_bet("bn1h", p, a, b, int(PF["t"][k])) and a not in L["rows"][PF["q"][k]]["btc_beta"] and b not in L["rows"][PF["q"][k]]["btc_beta"]
            agree &= bool(fz == bool(s[k]))
            n_chk += 1
    census = {}
    for e in C.SEGS:
        m = PF["era"] == e
        row = {"trades": int(((cd["entry_ms"] >= C.ERAS[e][0]) & (cd["entry_ms"] < C.ERAS[e][1])).sum()), "pairs": int(m.sum()),
               "pairs_same_dir": int((m & PF["same"]).sum()), "pairs_opp_dir": int((m & ~PF["same"]).sum())}
        for p in (C.PART, C.PART_ARM):
            el, s = C.same_code(T[p], PF["q"], PF["as"], PF["bs"])
            mm = m & PF["same"]
            cp = {tuple(sorted((int(a), int(b)))) for a, b in zip(PF["as"][mm & s], PF["bs"][mm & s], strict=True)}
            row[p] = {"eligible_same_dir": int((mm & el).sum()), "same_cluster_same_dir": int((mm & s).sum()), "distinct_coin_pairs": len(cp),
                      "same_cluster_opp_dir": int((m & ~PF["same"] & s).sum())}
        el, s = C.same_code(LB, PF["q"], PF["as"], PF["bs"])
        row["same_label_same_dir"] = int((m & PF["same"] & s).sum())
        census[e] = row
    pool = {C.iso(int(r["origin_ms"]))[:7]: {p: int((T[p][q] >= 0).sum()) for p in T} for q, r in enumerate(L["rows"])}
    C.log("[a] census", census)
    # ---- J (needed by the nulls; its level is never printed)
    J = {h: C.joint_stop(L["why"], cd["exit_ms"], PF["a"], PF["b"], h) for h in (C.WIN_H, *C.WIN_ARMS)}
    J0 = J[C.WIN_H]
    null, power, nulls, nom = {}, {}, {}, {}
    for k, e in enumerate(C.SEGS):
        m = (PF["era"] == e) & PF["same"]
        rng = np.random.default_rng(C.SEED + 100 + k)
        el, _ = C.same_code(T[C.PART], PF["q"], PF["as"], PF["bs"])
        me = m & el
        pbar, dx, dn = den_pool(T[C.PART], PF, J0, me, rng, C.N_DEN)
        pbar_l, _, _ = den_pool(LB, PF, J0, me, rng, C.N_DEN)
        n1 = null_ratios(T[C.PART], PF, J0, me, pbar, rng, C.N_NULL, "persistent", (C.R_EFFECT, *C.R_ARMS))
        n2 = null_ratios(LB, PF, J0, me, pbar_l, rng, C.N_NULL, "persistent")
        n4 = null_ratios(T[C.PART], PF, J0, me, pbar, rng, C.N_NULL, "rename", (C.R_EFFECT, *C.R_ARMS))
        n3 = null_ratios(T[C.PART], PF, J0, me, pbar, rng, C.N_NULL, "monthly")
        reg = {"cluster_persistent": n1, "sector_persistent": n2, "cluster_renamed": n4}
        cell = C.ratio_cell(1.0, 0, [x["rho"] for x in reg.values()])
        hi, lo = cell["hi"], cell["lo"]
        first = C.ratio_cell(1.0, 0, [n1["rho"], n2["rho"]])          # the first premise run's thresholds (before amendment 1)
        mono = C.ratio_cell(1.0, 0, [n3["rho"]])
        thr = max(C.RATIO_MIN, hi)

        def fp(x, t):
            return float(np.mean(np.nan_to_num(x, nan=0) > t))

        def fc(x, t):
            return float(np.mean(np.nan_to_num(x, nan=np.inf) < t))
        null[e] = {"hi": hi, "lo": lo, "per_structure": {k: {"q05": float(np.nanpercentile(v["rho"], 5)), "q95": float(np.nanpercentile(v["rho"], 95)),
                                                              "median": float(np.nanmedian(v["rho"])), "mean": float(np.nanmean(v["rho"])),
                                                              "share_defined": float(np.isfinite(v["rho"]).mean()), "n_same_median": float(np.median(v["n_same"]))}
                                                          for k, v in {**reg, "monthly_companion": n3}.items()},
                   "median_null": float(np.nanmedian(n1["rho"])), "median_null_renamed": float(np.nanmedian(n4["rho"])),
                   "false_pass": {k: fp(v["rho"], thr) for k, v in reg.items()}, "false_contra": {k: fc(v["rho"], lo) for k, v in reg.items()},
                   "first_run_thresholds": {"hi": first["hi"], "lo": first["lo"], "false_pass_on_renamed": fp(n4["rho"], max(C.RATIO_MIN, first["hi"])),
                                            "false_contra_on_renamed": fc(n4["rho"], first["lo"])},
                   "monthly_thresholds": {"hi": mono["hi"], "lo": mono["lo"], "false_pass_on_renamed": fp(n4["rho"], max(C.RATIO_MIN, mono["hi"])),
                                          "false_pass_on_persistent": fp(n1["rho"], max(C.RATIO_MIN, mono["hi"]))}}
        power[e] = {"persistent": {str(r): fp(n1["plant"][str(r)], thr) for r in (C.R_EFFECT, *C.R_ARMS)},
                    "renamed": {str(r): fp(n4["plant"][str(r)], thr) for r in (C.R_EFFECT, *C.R_ARMS)}}
        power[e][str(C.R_EFFECT)] = power[e]["persistent"][str(C.R_EFFECT)]
        nulls[e] = {"cluster_persistent": n1["rho"], "sector_persistent": n2["rho"], "cluster_renamed": n4["rho"], "monthly": n3["rho"],
                    "pbar": pbar, "pbar_sector": pbar_l}
        # nominal rule (rho > 1.5 and 30-day block bootstrap LB > 1) on persistent and renamed placebo worlds
        blk = C.block_ids(PF["t"], C.ERAS[e][0])
        nom[e] = {}
        for mode in ("persistent", "rename"):
            k_fp, nn = 0, 0
            for _ in range(C.N_NOMCHK):
                _, s = C.same_code(placebo(T[C.PART], rng, mode), PF["q"], PF["as"], PF["bs"])
                s &= me
                r, ns, _ = C.ratio(J0, s, pbar)
                if r is None:
                    continue
                nn += 1
                lb = C.boot_lb(J0[me], s[me], blk[me], dx[me], dn[me], rng)
                k_fp += bool(r > C.RATIO_MIN and lb is not None and lb > 1)
            nom[e][mode] = {"false_pass": k_fp / C.N_NOMCHK, "defined": nn, "worlds": C.N_NOMCHK}
        C.log(f"[a] {e}: hi {hi:.3f} lo {lo:.3f} (first run {first['hi']:.3f}/{first['lo']:.3f}; monthly {mono['hi']:.3f}/{mono['lo']:.3f}); medians {null[e]['median_null']:.3f} / {null[e]['median_null_renamed']:.3f}; "
              f"false {null[e]['false_pass']} / {null[e]['false_contra']}; first-run on renamed {null[e]['first_run_thresholds']}; nominal {nom[e]}; power {power[e]}")
    power["joint_IS"] = float(np.prod([power[e][str(C.R_EFFECT)] for e in C.IS]))
    out = {"symbols": L["syms"], "rb1": rb, "frozen_reader_agree": bool(agree), "frozen_reader_checked": n_chk, "census": census, "pool_per_origin": pool,
           "null": null, "nominal_rule": nom, "power": power, "n_pairs": int(len(PF["t"]))}
    C.save("premise_a.json", out)
    C.save("premise_nulls_a.json", nulls)
    return out


# ============================================================================ b
def trade_days(L: dict) -> dict:
    """Per candidate the (day, R change) marks; stacked arrays for fast book sums."""
    from ai_trader.agent import trend_sleeves as TS

    costs = TS._costs()
    ti, di, vi = [], [], []
    for i, t in enumerate(L["cd"]["trades"]):
        p = L["st"]["data"][t["symbol"]]["path"]
        d, v = C.day_marks(p["ts"], p["c"], int(t["side"]), float(t["entry"]), float(t["stop"]), int(t["entry_ms"]), t.get("exit_ms"),
                           None if t.get("net_r") is None else float(t["net_r"]), costs)
        ti.append(np.full(len(d), i))
        di.append(d)
        vi.append(v)
    return {"t": np.concatenate(ti), "d": np.concatenate(di), "v": np.concatenate(vi)}


def book_series(TD: dict, adm: np.ndarray, d0: int, d1: int) -> np.ndarray:
    m = adm[TD["t"]] & (TD["d"] >= d0) & (TD["d"] < d1)
    return np.bincount(TD["d"][m] - d0, weights=TD["v"][m], minlength=d1 - d0)


def diff_days(TD: dict, a0: np.ndarray, a1: np.ndarray, d0: int, d1: int) -> float:
    """Share of the era's days on which some trade holds (or exits) in one book and not the other (open sets differ)."""
    x = a0 ^ a1
    m = x[TD["t"]] & (TD["d"] >= d0) & (TD["d"] < d1)
    return float(len(np.unique(TD["d"][m])) / max(d1 - d0, 1))


def persistent_ids(K, arm: str, rng) -> list[dict[str, str]]:
    """Persistent placebo ids for Classes.table: one key per coin for every origin (see common.relabel)."""
    key = {s: rng.random() for s in K.symbols}
    out = []
    for q in range(len(K.origin_ms)):
        m = K.labels if arm == "sector" else K.parts[arm][q]
        ks = [s for s in K.symbols if s in m]
        vs = [m[s] for s in ks]
        order = sorted(ks, key=lambda s: key[s])
        out.append({s: vs[i] for i, s in enumerate(order)})
    return out


def part_b() -> dict:
    from ai_trader.research.edge20 import book as B

    L = load_all()
    cd, K, oidx = L["cd"], L["K"], L["oidx"]
    TD = trade_days(L)
    # marks sum to each trade's net R (closed trades): a construction check
    tot = np.bincount(TD["t"], weights=TD["v"], minlength=len(cd["sym"]))
    fin = np.isfinite(cd["R"])
    marks_ok = float(np.max(np.abs(tot[fin] - cd["R"][fin])))
    a0 = B.run_book(cd, oidx, K.table("sector"))["admitted"]
    a1 = B.run_book(cd, oidx, K.table(C.PART))["admitted"]
    dd = {e: diff_days(TD, a0, a1, *C.era_days(e)) for e in C.SEGS}
    C.log("[b] days with different open sets", dd, "marks max |sum - net R|", marks_ok)
    # ---- PS-1(d): placebo pairs
    Dn = {}
    swap_chk = {e: {"pass": 0, "contra": 0, "n": 0} for e in C.SEGS}
    for name, arm, n_pair, off, pers in (("cluster_monthly", C.PART, C.N_PAIR, 0, False), ("sector_monthly", "sector", C.N_PAIR_SECTOR, 1, False),
                                          ("cluster_persistent", C.PART, C.N_PAIR_PERS, 2, True)):
        rng = np.random.default_rng(C.SEED + 300 + off)
        Dn[name] = {e: np.full(n_pair, np.nan) for e in C.SEGS}
        for i in range(n_pair):
            ids0 = persistent_ids(K, arm, rng) if pers else K.permuted(arm, rng)
            ids1 = persistent_ids(K, arm, rng) if pers else K.permuted(arm, rng)
            b0 = B.run_book(cd, oidx, K.table(arm, ids0))["admitted"]
            b1 = B.run_book(cd, oidx, K.table(arm, ids1))["admitted"]
            for e in C.SEGS:
                d0, d1 = C.era_days(e)
                s0, s1 = book_series(TD, b0, d0, d1), book_series(TD, b1, d0, d1)
                Dn[name][e][i] = C.es(s1) - C.es(s0)
                if name == "cluster_monthly" and i < C.N_SWAPCHK:
                    blk = (np.arange(d0, d1) - d0) // C.BLOCK_D
                    sw = C.swap_test(s0, s1, blk, rng, 999)
                    swap_chk[e]["n"] += 1
                    swap_chk[e]["pass"] += bool(sw["D"] > 0 and sw["p_hi"] < 0.05)
                    swap_chk[e]["contra"] += bool(sw["D"] < 0 and sw["p_lo"] < 0.05)
        C.log(f"[b] null {name}: sd " + ", ".join(f"{e} {np.nanstd(Dn[name][e], ddof=1):.4f}" for e in C.SEGS))
    null, power = {}, {}
    for e in C.SEGS:
        ns = [Dn[k][e] for k in Dn]
        cell = C.d_cell(0.0, ns)
        hi, lo = cell["hi"], cell["lo"]
        null[e] = {"hi": hi, "lo": lo, "per_structure": {k: {"q05": float(np.nanpercentile(Dn[k][e], 5)), "q95": float(np.nanpercentile(Dn[k][e], 95)),
                                                              "sd": float(np.nanstd(Dn[k][e], ddof=1)), "zero_share": float(np.mean(Dn[k][e] == 0))} for k in Dn},
                   "false_pass": {k: float(np.mean((Dn[k][e] > 0) & (Dn[k][e] > hi))) for k in Dn},
                   "false_contra": {k: float(np.mean((Dn[k][e] < 0) & (Dn[k][e] < lo))) for k in Dn},
                   "swap_companion_on_placebo": {"false_pass": swap_chk[e]["pass"] / max(swap_chk[e]["n"], 1),
                                                 "false_contra": swap_chk[e]["contra"] / max(swap_chk[e]["n"], 1), "n": swap_chk[e]["n"]}}
        x = Dn["cluster_monthly"][e]
        power[e] = {str(dl): float(np.mean(x + dl > max(hi, 0))) for dl in (C.ES_EFFECT, *C.ES_EFFECT_ARMS)}
        C.log(f"[b] {e}: hi {hi:.4f} lo {lo:.4f}; false {null[e]['false_pass']} / {null[e]['false_contra']}; swap {null[e]['swap_companion_on_placebo']}; power {power[e]}")
    power["joint_IS"] = float(np.mean(np.all([Dn["cluster_monthly"][e] + C.ES_EFFECT > max(null[e]["hi"], 0) for e in C.IS], axis=0)))
    drop = any(dd[e] < C.DIFF_DAYS_MIN for e in C.IS)
    out = {"diff_days_share": dd, "drop_osa": bool(drop), "marks_max_abs_diff": marks_ok, "null": null, "power": power,
           "n_admitted": {"sector": int(a0.sum()), "lab": int(a1.sum())}}
    C.save("premise_b.json", out)
    C.save("premise_nulls_b.json", Dn)
    return out


# ============================================================================ c
def part_c() -> dict:
    import json

    from ai_trader.research.clusx import alt as A
    from ai_trader.research.redata import sect as S

    P = S.load_panel()
    bl = A.era_blocks(P, "E3", None)
    st = A.era_stat(bl)
    ref = json.loads((C.ROOT / "data" / "research" / "clusx" / "res_alt.json").read_text(encoding="utf-8"))["segments"]["E3"]
    out = {"D": st.get("D"), "D_stored": ref["D"], "origins": st.get("origins"), "origins_stored": ref["origins"], "se": st.get("se"), "se_stored": ref["se"],
           "diff": abs((st.get("D") or 0) - ref["D"])}
    C.log("[c] RB-1 CLUSX E3", out)
    C.save("premise_c.json", out)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    pa, pb, pc = C.load("premise_a.json"), C.load("premise_b.json"), C.load("premise_c.json")
    rb = pa["rb1"]
    checks = {
        "stream_20": len(pa["symbols"]) == 20,
        "rb1_edge20_trades_per_era": all(rb["closed_per_era"][e] == RB1_TRADES[e] for e in C.SEGS) and rb["n_closed"] == rb["n_closed_stored"],
        "rb1_clusblock_counts_exact": bool(rb["clusblock_equal"]) and rb["n_candidates"] == rb["n_candidates_stored"],
        "rb1_admitted_hashes_exact": rb["admitted_hash"] == rb["admitted_hash_stored"],
        "rb1_clusx_E3_D_exact": pc["diff"] < 1e-9 and pc["origins"] == pc["origins_stored"],
        "frozen_reader_agrees": bool(pa["frozen_reader_agree"]) and pa["frozen_reader_checked"] > 0,
        "same_cluster_pairs_IS_ge_20": all(pa["census"][e][C.PART]["same_cluster_same_dir"] >= 20 for e in C.IS),
        # placebo 1.0 by construction: the persistent null's median within 0.15 of 1 where defined
        "null_centred_on_1": all(pa["null"][e]["median_null"] is not None and abs(pa["null"][e]["median_null"] - 1) < 0.15 for e in C.IS),
        # registered thresholds keep false pass / contra <= 6 % on every null structure (1,000 worlds: MC SE 0.7 pp)
        "mec_design_null_calibrated": all(max(v for v in pa["null"][e]["false_pass"].values() if v is not None) <= 0.06
                                          and max(pa["null"][e]["false_contra"].values()) <= 0.06 for e in C.IS),
        "book_marks_sum_to_net_r": pb["marks_max_abs_diff"] < 1e-9,
        "osa_design_null_calibrated": all(max(pb["null"][e]["false_pass"].values()) <= 0.06 and max(pb["null"][e]["false_contra"].values()) <= 0.06 for e in C.IS),
    }
    rel = ["data/research/edge20/premise_a.json", "data/research/edge20/premise_b.json", "data/research/edge20/res.json",
           "data/research/clusx/clusters_bn1h.json", "data/research/clusx/res_alt.json", "config/sectors.yaml"]
    rel += [f"data/research/casclong/bn1h/{s}.parquet" for s in pa["symbols"]]
    rel += [p.relative_to(C.ROOT).as_posix() for s in pa["symbols"] for p in [C.ROOT / "data" / "research" / "casclong" / "bn1h_refresh" / f"{s}.parquet"] if p.is_file()]
    out = {"id": "D-CLUSRISK-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"partition": C.PART, "partition_arm": C.PART_ARM, "win_h": C.WIN_H, "ratio_min": C.RATIO_MIN, "n_den": C.N_DEN,
                          "mec_thresholds": {e: {"hi": pa["null"][e]["hi"], "lo": pa["null"][e]["lo"]} for e in C.SEGS},
                          "osa_thresholds": {e: {"hi": pb["null"][e]["hi"], "lo": pb["null"][e]["lo"]} for e in C.SEGS},
                          "slots": C.SLOTS, "es_q": C.ES_Q, "book_start": C.iso(C.BOOK_START)},
           "drop_osa": pb["drop_osa"], "power": {"mec": pa["power"], "osa": pb["power"]}, "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}}
    out["ip1"] = {"MEC-CLUS-JOINTSTOP-L": pa["power"]["HO"][str(C.R_EFFECT)] < 0.5, "OSA-CLUSRISK-BOOK-L": pb["power"]["HO"][str(C.ES_EFFECT)] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["power"], out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["a", "b", "c", "assemble"]:
        {"a": part_a, "b": part_b, "c": part_c, "assemble": assemble}[part]()
