"""D-CLUSEXIT-P (CLUSEXIT premise; descriptive): RB-1 reproductions, the post-stop pair / state census, R72 from by1h paths, the
placebo comparator weights, PS-1(d) real-design nulls and IP-1 power for MEC-CLUS-POSTSTOP-BY and OVL-CLUSEXIT-BY, committed alone
before registration and before any CLUSEXIT statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.clusexit.premise rb1 | build | nulls | assemble

rb1       D-BYSTREAM-P's stored counts from the frozen stream; BYBOOK's 'unlab' same-direction pair census (768,129 / 201,355 eligible,
          14,222 / 3,032 same-cluster) from bybook.common.pair_frame / same_in (frozen); BYBOOK's joint-stop numbers (J among same
          pairs, pbar from the same seeded 400 persistent relabels, rho 1.99 / 1.27) against data/research/bybook/res.json (seen).
build     pairs (survivor o, stopped mate m, trigger close c = the first 4h close at or after m's stop print): same-direction with o
          open >= 24 h at c (MEC), opposite-direction (arm), same-direction with any age (OVL); the frozen 'unlab' / 'all' code tables;
          states (o, c); R72 and its x instant for every state (by1h paths, OIEXH's construction), hedged R72 (SPECLIQ's frozen
          basket), the survivor's own stop within 24 h (arm), the comparator weights (400 persistent relabels, BYBOOK's pbar
          construction), the 4h close grid for overlay exits -> states.npz; census.json (counts only; no group mean of R72 or R).
nulls     MEC: null t* per family (1,000 worlds each: persistent / renamed / monthly placebo structures with the real comparator,
          day-shifted (S, w) labels, whole-block bootstrap of both skews), the registered lines (widest q95 / q05), sizes, the
          ideation-style rules checked (bare CR1 t at +-1.645; the persistent placebo alone; the three structures without the
          bootstrap), IP-1 power at D = -0.10 / -0.20 / -0.30 R72. OVL: TSTOPBY's proxy worlds (all trades, affected trades; whole-block
          bootstrap, both skews; 1,000 each), placebo-structure overlays and trigger-age day-shift worlds (500 each, centred at their
          own mean: shape only), lines, sizes, power at +0.10 / +0.25 R per affected trade. The real D of either id is NOT computed.
assemble  checks, the registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C


def _stream():
    BS = C.BS
    BS.gate()
    return BS.read_stream(), BS.load("premise.json")


def _tables(S: dict):
    from ai_trader.research.clusrisk import common as CR
    from ai_trader.research.clusx import frozen as FZ

    rows = FZ._rows("by1h")
    syms = sorted(set(S["symbol"].tolist()))
    six = {s: i for i, s in enumerate(syms)}
    sym_i = np.asarray([six[s] for s in S["symbol"]], np.int64)
    T = {p: CR.id_table(rows, syms, p) for p in (C.PART, C.PART_ARM)}
    return rows, syms, sym_i, T


# ============================================================================ rb1
def rb1() -> dict:
    from ai_trader.research.bybook import common as BB
    from ai_trader.research.clusrisk import common as CR

    S, bp = _stream()
    closed = S["exit_i"] < C.INF
    seg = np.where(S["entry_ms"] < C.BS.CUT, "IS", "HO")
    bys = {sg: {"trades": int((seg == sg).sum()), "closed": int(((seg == sg) & closed).sum()), "open_at_end": int(((seg == sg) & ~closed).sum()),
                "coins_with_trades": int(len(set(S["symbol"][seg == sg].tolist())))} for sg in C.SEG_LIST}
    bys_ok = all(bys[s][k] == bp["counts"][s][k] for s in C.SEG_LIST for k in bys[s])
    from ai_trader.research.clusx import frozen as FZ

    rows = FZ._rows("by1h")
    PF = BB.pair_frame(S, rows)
    J = CR.joint_stop(S["why"], S["exit_i"], PF["a"], PF["b"], BB.WIN_H)
    T = PF["T"][BB.PART]
    ba = C.load_json(C.ROOT / "data" / "research" / "bybook" / "premise_a.json")
    res = C.load_json(C.ROOT / "data" / "research" / "bybook" / "res.json")["MEC-CLUS-JOINTSTOP-BY"]["cells"]
    out = {"bystream": bys, "bystream_ok": bys_ok, "bybook": {}}
    ok_pairs, ok_rho = True, True
    for k, sg in enumerate(C.SEG_LIST):
        rng = np.random.default_rng(BB.SEED + 100 + k)         # BYBOOK part_a's seed: the first N_DEN draws give its pbar
        base = np.flatnonzero((PF["seg"] == sg) & PF["same"])
        el, s_real = BB.same_in(T, PF, base)
        idx = base[el]
        s = s_real[el]
        J0 = J[idx]
        dx = dn = 0.0
        for _ in range(BB.N_DEN):
            _, s2 = BB.same_in(BB.placebo(T, rng, "persistent"), PF, idx)
            dx += float((J0 & s2).sum())
            dn += float(s2.sum())
        pbar = dx / dn
        rho, n, xj = CR.ratio(J0, s, pbar)
        ref = res[sg]
        cell = {"eligible": int(len(idx)), "same_cluster": int(s.sum()), "joint_stops_same": int(xj), "p_J_same": xj / n, "pbar": pbar, "rho": rho,
                "stored": {"eligible": ba["rb1_eligible_stored"][sg], "same_cluster": ba["rb1_same_cluster_stored"][sg], "pbar": ref["pbar"], "rho": ref["rho"],
                           "n_same": ref["n_same"]}}
        ok_pairs &= cell["eligible"] == cell["stored"]["eligible"] and cell["same_cluster"] == cell["stored"]["same_cluster"] == ref["n_same"]
        ok_rho &= abs(pbar - ref["pbar"]) < 1e-12 and abs(rho - ref["rho"]) < 1e-12
        out["bybook"][sg] = cell
    out.update({"pairs_ok": bool(ok_pairs), "rho_ok": bool(ok_rho)})
    C.save("premise_rb1.json", out)
    C.log("[rb1]", bys_ok, ok_pairs, ok_rho, {sg: (out["bybook"][sg]["same_cluster"], round(out["bybook"][sg]["p_J_same"], 4), round(out["bybook"][sg]["pbar"], 4)) for sg in C.SEG_LIST})
    return out


# ============================================================================ build
def build() -> dict:
    from ai_trader.agent.trend_sleeves import _costs, net_r

    S, _ = _stream()
    rows, syms, sym_i, T = _tables(S)
    costs = _costs()
    entry_ms, exit_i = S["entry_ms"].astype(np.int64), S["exit_i"]
    side = S["side"].astype(np.int64)
    ent, stp = np.asarray(S["entry"], float), np.asarray(S["stop"], float)
    P = {"same": C.stop_pairs(S["symbol"], side, entry_ms, exit_i, S["why"], C.MIN_AGE_H, True),
         "opp": C.stop_pairs(S["symbol"], side, entry_ms, exit_i, S["why"], C.MIN_AGE_H, False),
         "ovl": C.stop_pairs(S["symbol"], side, entry_ms, exit_i, S["why"], 0, True)}
    # point-in-time assertions: the trigger close is at or after the mate's stop print; survivors open at the close
    for name, p in P.items():
        assert np.all(p["c"] >= exit_i[p["m"]]) and np.all(p["c"] - exit_i[p["m"]] < C.H4)
        assert np.all(exit_i[p["o"]] > p["c"]) and np.all(entry_ms[p["o"]] < p["c"])
        if name != "ovl":
            assert np.all(entry_ms[p["o"]] <= p["c"] - C.MIN_AGE_H * C.H1)
    # states (same-direction and opposite-direction, MEC's age floor) and R72 for their union
    keys = []
    for name in ("same", "opp"):
        keys.append(P[name]["o"].astype(np.int64) * (1 << 24) + (P[name]["c"] // C.H4).astype(np.int64))
    uk = np.unique(np.concatenate(keys))
    so, sc = (uk >> 24).astype(np.int64), (uk & ((1 << 24) - 1)).astype(np.int64) * C.H4
    R72 = np.full(len(uk), np.nan)
    TX = np.full(len(uk), -1, np.int64)
    # 4h close grid for overlay exits
    c4_t0 = C.GRID_START
    n4 = int((C.BS.BY_END - c4_t0) // C.H4) + 2
    closes4 = np.full((len(syms), n4), np.nan, dtype=np.float32)
    grid = c4_t0 + C.H4 * np.arange(n4)
    missing = []
    for j, s in enumerate(syms):
        b = C.read_bars(s)
        if b is None:
            missing.append(s)
            continue
        closes4[j] = C.close_at(b, grid).astype(np.float32)
        kk = np.flatnonzero(sym_i[so] == j)
        if len(kk):
            r, tx = C.r72(b, side[so[kk]], ent[so[kk]], stp[so[kk]], sc[kk])
            R72[kk], TX[kk] = r, tx
        if j % 100 == 0:
            C.log(f"[build] {j}/{len(syms)}")
    f = np.load(C.SPECLIQ_FEAT, allow_pickle=False)
    cum = f["cum"]
    with np.errstate(invalid="ignore"):
        mv = np.where(TX > 0, C.basket_level(cum, TX) - C.basket_level(cum, sc), np.nan)
        hR72 = R72 - side[so] * mv / np.abs(np.log(stp[so] / ent[so]))
    own24 = (S["why"][so] == "stop") & (exit_i[so] > sc) & (exit_i[so] <= sc + 24 * C.H1)
    # comparator weights for the registered (unlab, same-direction) states
    Ps = P["same"]
    st_inv, st_o, st_c = C.states_of(Ps)
    pos = np.searchsorted(uk, st_o * (1 << 24) + st_c // C.H4)
    assert np.all(uk[pos] == st_o * (1 << 24) + st_c // C.H4)
    PC = C.pair_codes(Ps, entry_ms, sym_i, rows)
    el, same = C.same_el(T[C.PART], PC)
    ns = len(st_o)
    S_flag = C.any_by(st_inv, same, ns)
    E_flag = C.any_by(st_inv, el, ns)
    rng = np.random.default_rng(C.SEED)
    w = C.comparator_w(T[C.PART], PC, st_inv, ns, np.flatnonzero(el), rng, C.N_DEN)
    # net_r check
    i0 = np.flatnonzero(np.isfinite(S["R"]))[:50]
    nr_ok = bool(np.allclose(C.net_r_vec(side[i0], ent[i0], stp[i0], ent[i0] * 1.01, costs),
                             [net_r(int(side[i]), float(ent[i]), float(stp[i]), float(ent[i]) * 1.01, costs=costs) for i in i0]))
    C.guard(C.OUT / "states.npz")
    np.savez_compressed(C.OUT / "states.npz", uk=uk, so=so, sc=sc, R72=R72, TX=TX, hR72=hR72, own24=own24,
                        ps_o=Ps["o"], ps_m=Ps["m"], ps_c=Ps["c"], po_o=P["opp"]["o"], po_m=P["opp"]["m"], po_c=P["opp"]["c"],
                        pv_o=P["ovl"]["o"], pv_m=P["ovl"]["m"], pv_c=P["ovl"]["c"], st_pos=pos, S_flag=S_flag, E_flag=E_flag, w=w,
                        closes4=closes4, c4_t0=np.int64(c4_t0), syms=np.asarray(syms))
    # census (counts only)
    stseg = C.seg_of(st_c)
    Rst = R72[pos]
    cen = {}
    for sg in C.SEG_LIST:
        m = stseg == sg
        pm = C.seg_of(Ps["c"]) == sg
        mv_ = C.seg_of(P["ovl"]["c"]) == sg
        PCv = C.pair_codes(P["ovl"], entry_ms, sym_i, rows)
        elv, samev = C.same_el(T[C.PART], PCv)
        trig = C.first_trigger(P["ovl"]["o"], P["ovl"]["c"], samev, len(entry_ms))
        lo, hi = C.SEGS[sg]
        tm = (entry_ms >= lo) & (entry_ms < hi)
        stop_ev = (S["why"] == "stop") & (C.seg_of(C.ceil4(exit_i)) == sg)
        cen[sg] = {"stop_events": int(stop_ev.sum()), "pairs_same_dir_age24": int(pm.sum()), "pairs_eligible": int((pm & el).sum()),
                   "pairs_same_cluster": int((pm & same).sum()), "stop_events_with_same_cluster_survivor": int(len(np.unique(Ps["m"][pm & same]))),
                   "states": int(m.sum()), "states_eligible": int((m & E_flag).sum()), "states_S": int((m & S_flag).sum()),
                   "states_S_finite_R72": int((m & S_flag & np.isfinite(Rst)).sum()), "states_eligible_finite_R72": int((m & E_flag & np.isfinite(Rst)).sum()),
                   "comparator_sum_w": float(w[m & E_flag & np.isfinite(Rst)].sum()), "comparator_states_w_pos": int((m & (w > 0) & np.isfinite(Rst)).sum()),
                   "S_distinct_trades": int(len(np.unique(st_o[m & S_flag]))), "S_distinct_days": int(len(np.unique(st_c[m & S_flag] // C.DAY))),
                   "blocks": int(len(np.unique(C.blocks_of(st_c[m & E_flag], sg)))),
                   "opp_pairs": int((C.seg_of(P["opp"]["c"]) == sg).sum()),
                   "ovl_pairs": int(mv_.sum()), "ovl_pairs_same_cluster": int((mv_ & samev).sum()),
                   "ovl_trades": int(tm.sum()), "ovl_triggered_trades": int((tm & (trig < C.INF)).sum()),
                   "ovl_triggered_open_at_end": int((tm & (trig < C.INF) & (exit_i == C.INF)).sum())}
    out = {"census": cen, "missing_by1h": missing, "syms": len(syms), "states_total": int(ns), "union_states": int(len(uk)),
           "R72_nan_union": int(np.isnan(R72).sum()), "net_r_vec_ok": nr_ok, "n4": n4}
    C.save("census.json", out)
    C.log("[build]", cen, missing, nr_ok)
    return out


def _states() -> dict:
    f = np.load(C.OUT / "states.npz", allow_pickle=False)
    return {k: f[k] for k in f.files}


# ============================================================================ nulls
def _mec_design(S: dict, Z: dict, rows, sym_i, T, sg: str) -> dict:
    """Used states of the segment (state time c in the segment, >= 1 eligible pair, finite R72) and the pair-level arrays mapping
    the segment's eligible pairs to them."""
    Ps = {"o": Z["ps_o"], "m": Z["ps_m"], "c": Z["ps_c"]}
    st_inv, st_o, st_c = C.states_of(Ps)
    y_all = Z["R72"][Z["st_pos"]]
    used = (C.seg_of(st_c) == sg) & Z["E_flag"] & np.isfinite(y_all)
    ui = np.flatnonzero(used)
    posmap = np.full(len(st_o), -1, np.int64)
    posmap[ui] = np.arange(len(ui))
    PC = C.pair_codes(Ps, S["entry_ms"].astype(np.int64), sym_i, rows)
    el, _ = C.same_el(T[C.PART], PC)
    pk = np.flatnonzero(el & (posmap[st_inv] >= 0))
    sub = {k: v[pk] for k, v in PC.items()}
    lo, _ = C.SEGS[sg]
    d_abs = st_c[ui] // C.DAY
    return {"ui": ui, "y": y_all[ui], "S": Z["S_flag"][ui].astype(float), "w": Z["w"][ui], "blk": C.blocks_of(st_c[ui], sg),
            "day": d_abs - d_abs.min(), "nd": int(d_abs.max() - d_abs.min() + 1), "pst": posmap[st_inv[pk]], "sub": sub, "n": len(ui),
            "st_c": st_c[ui], "st_o": st_o[ui]}


def mec_worlds(fam: str, dz: dict, T: np.ndarray, rng, n_world: int) -> dict:
    y, S0, w, blk = dz["y"], dz["S"], dz["w"], dz["blk"]
    B = C.onehot(blk)
    Ds, ses, ts = [], [], []
    done = 0
    while done < n_world:
        k = min(50, n_world - done)
        if fam.startswith("blockboot"):
            D, se, t = C.blockboot_w(y, S0, w, blk, rng, k, 1.0 if fam.endswith("+") else -1.0)
        else:
            if fam in ("persistent", "rename", "monthly"):
                Fm = np.zeros((k, dz["n"]))
                for i in range(k):
                    _, s = C.same_el(C.relabel_table(T, rng, fam), dz["sub"])
                    Fm[i] = C.any_by(dz["pst"], s, dz["n"])
                Am = np.broadcast_to(w, (k, dz["n"]))
            elif fam == "dayshift":
                src = [C.shift_pick(dz["day"], dz["nd"], int(rng.integers(C.SHIFT_MIN_D, max(dz["nd"] - C.SHIFT_MIN_D, C.SHIFT_MIN_D + 1))), rng) for _ in range(k)]
                Fm = np.stack([S0[s] for s in src])
                Am = np.stack([w[s] for s in src])
            else:
                raise ValueError(fam)
            D, se, t = C.wdiff(y, Fm, Am, B)
        Ds.append(D)
        ses.append(se)
        ts.append(t)
        done += k
    return {"D": np.concatenate(Ds), "se": np.concatenate(ses), "t": np.concatenate(ts)}


def _size(T_: dict, thr: dict) -> dict:
    return {f: {"false_pass_neg": float(np.nanmean(v["t"] < thr["lo"])), "false_contra_pos": float(np.nanmean(v["t"] > thr["hi"])),
                "bare_t_false_neg": float(np.nanmean(v["t"] < -1.645)), "bare_t_false_pos": float(np.nanmean(v["t"] > 1.645)),
                "t_q05": float(np.nanpercentile(v["t"], 5)), "t_q95": float(np.nanpercentile(v["t"], 95)),
                "t_median": float(np.nanmedian(v["t"])), "se_median": float(np.nanmedian(v["se"]))} for f, v in T_.items()}


def _rule_checks(T_: dict, sub_fams: tuple, name: str) -> dict:
    """A narrower rule (lines from sub_fams only) read on every family's worlds: false rates below / above its lines."""
    thr = C.lines({f: T_[f]["t"] for f in sub_fams})
    return {"rule": name, "lines": thr, "false_neg": {f: float(np.nanmean(v["t"] < thr["lo"])) for f, v in T_.items()},
            "false_pos": {f: float(np.nanmean(v["t"] > thr["hi"])) for f, v in T_.items()}}


def nulls() -> dict:
    S, _ = _stream()
    Z = _states()
    rows, syms, sym_i, T = _tables(S)
    entry_ms, exit_i = S["entry_ms"].astype(np.int64), S["exit_i"]
    side = S["side"].astype(np.int64)
    ent, stp = np.asarray(S["entry"], float), np.asarray(S["stop"], float)
    from ai_trader.agent.trend_sleeves import _costs

    costs = _costs()
    closed = exit_i < C.INF
    R_sig = np.where(closed, S["R"], np.asarray(S["m2m_r"], float)).astype(float)
    closes4, c4_t0 = Z["closes4"].astype(float), int(Z["c4_t0"])
    Pv = {"o": Z["pv_o"], "m": Z["pv_m"], "c": Z["pv_c"]}
    PCv = C.pair_codes(Pv, entry_ms, sym_i, rows)
    elv, samev = C.same_el(T[C.PART], PCv)
    trig_real = C.first_trigger(Pv["o"], Pv["c"], samev, len(entry_ms))

    def exit_at(ix: np.ndarray, tc: np.ndarray) -> np.ndarray:
        j = ((tc - c4_t0) // C.H4).astype(np.int64)
        okj = (j >= 0) & (j < closes4.shape[1])
        px = np.where(okj, closes4[sym_i[ix], np.clip(j, 0, closes4.shape[1] - 1)], np.nan)
        return C.net_r_vec(side[ix], ent[ix], stp[ix], px, costs)

    out, store = {}, {}
    for kk, sg in enumerate(C.SEG_LIST):
        rng = np.random.default_rng(C.SEED + 10 * (kk + 1))
        # ---------------- MEC
        dz = _mec_design(S, Z, rows, sym_i, T, sg)
        TT = {fam: mec_worlds(fam, dz, T[C.PART], rng, C.N_WORLD) for fam in C.MEC_FAMS}
        thr = C.lines({f: v["t"] for f, v in TT.items()})
        pw = {str(e): {f: C.power_neg(v, thr["lo"], e) for f, v in TT.items()} for e in C.MEC_EFFECTS}
        for e in C.MEC_EFFECTS:
            pw[str(e)]["min"] = min(pw[str(e)][f] for f in C.MEC_FAMS)
            pw[str(e)]["block_min"] = min(pw[str(e)]["blockboot+"], pw[str(e)]["blockboot-"])
            pw[str(e)]["min_haircut"] = C.HAIRCUT * pw[str(e)]["min"]
        mec = {"n_states": dz["n"], "n_S": int(dz["S"].sum()), "sum_w": float(dz["w"].sum()), "G": int(len(np.unique(dz["blk"]))),
               "lines": thr, "size": _size(TT, thr), "power": pw,
               "rule_persistent_only": _rule_checks(TT, ("persistent",), "CLUSRISK's persistent placebo alone"),
               "rule_structures_only": _rule_checks(TT, ("persistent", "rename", "monthly"), "three placebo structures, no bootstrap / shift"),
               "rule_block_only": _rule_checks(TT, ("blockboot+", "blockboot-"), "whole-block bootstrap alone")}
        store[f"mec_{sg}"] = {f: v["t"] for f, v in TT.items()}
        # ---------------- OVL
        lo, hi = C.SEGS[sg]
        tm = np.flatnonzero((entry_ms >= lo) & (entry_ms < hi))
        blk = C.blocks_of(entry_ms[tm], sg)
        aff = trig_real[tm] < C.INF
        x = R_sig[tm]
        TO = {}
        for fam in ("all+", "all-", "affected+", "affected-"):
            sub = np.ones(len(tm), bool) if fam.startswith("all") else aff
            D, se, t = C.proxy_boot(x, sub, blk, rng, C.N_WORLD_T, 1.0 if fam.endswith("+") else -1.0)
            TO[fam] = {"D": D, "se": se, "t": t}
        pos_in = np.full(len(entry_ms), -1, np.int64)
        pos_in[tm] = np.arange(len(tm))
        pv_seg = pos_in[Pv["o"]] >= 0
        subv = {k: v[pv_seg & elv] for k, v in PCv.items()}
        o_sub, c_sub = Pv["o"][pv_seg & elv], Pv["c"][pv_seg & elv]
        hold = np.where(exit_i[tm] < C.INF, exit_i[tm] - entry_ms[tm], C.INF)
        age_real = np.where(aff, trig_real[tm] - entry_ms[tm], C.INF)
        d_ent = entry_ms[tm] // C.DAY
        day, nd = d_ent - d_ent.min(), int(d_ent.max() - d_ent.min() + 1)
        for fam in ("persistent", "rename", "monthly", "dayshift"):
            Dm = np.zeros((C.N_WORLD_OVL, len(tm)))
            for i in range(C.N_WORLD_OVL):
                if fam == "dayshift":
                    src = C.shift_pick(day, nd, int(rng.integers(C.SHIFT_MIN_D, max(nd - C.SHIFT_MIN_D, C.SHIFT_MIN_D + 1))), rng)
                    ag = age_real[src]
                    hit = ag < hold
                    tc = np.where(hit, entry_ms[tm] + np.where(hit, ag, 0), C.INF)
                else:
                    _, s = C.same_el(C.relabel_table(T[C.PART], rng, fam), subv)
                    tc_all = C.first_trigger(o_sub, c_sub, s, len(entry_ms))
                    tc = tc_all[tm]
                    hit = tc < C.INF
                rr = np.where(hit, exit_at(tm, np.where(hit, tc, c4_t0)), x)
                rr = np.where(np.isfinite(rr), rr, x)
                Dm[i] = rr - x
            D, se, t = C.ovl_t_rows(Dm, blk)
            Dc = D - np.nanmean(D)                          # centred: shape only (the placebo exit's own value is not a null of D = 0)
            TO[fam] = {"D": Dc, "se": se, "t": np.where(se > 0, Dc / se, np.nan), "D_centre_stored": float(np.nanmean(D))}
        thr_o = C.lines({f: v["t"] for f, v in TO.items()})
        frac = float(aff.mean())
        pwo = {str(e): {f: C.power_pos(v, thr_o["hi"], e * frac) for f, v in TO.items()} for e in C.OVL_EFFECTS}
        for e in C.OVL_EFFECTS:
            pwo[str(e)]["min"] = min(pwo[str(e)][f] for f in C.OVL_FAMS)
            pwo[str(e)]["min_haircut"] = C.HAIRCUT * pwo[str(e)]["min"]
        sz = {f: {"false_pass": float(np.nanmean(v["t"] > thr_o["hi"])), "false_contra": float(np.nanmean(v["t"] < thr_o["lo"])),
                  "bare_t_false_pass": float(np.nanmean(v["t"] > 1.645)), "bare_t_false_contra": float(np.nanmean(v["t"] < -1.645)),
                  "t_q05": float(np.nanpercentile(v["t"], 5)), "t_q95": float(np.nanpercentile(v["t"], 95))} for f, v in TO.items()}
        prox = C.lines({f: TO[f]["t"] for f in ("all+", "all-", "affected+", "affected-")})
        ovl = {"n_trades": int(len(tm)), "n_affected": int(aff.sum()), "frac_affected": frac, "G": int(len(np.unique(blk))), "lines": thr_o,
               "size": sz, "power": pwo,
               "rule_tstopby_proxies_only": {"lines": prox, "false_pass": {f: float(np.nanmean(v["t"] > prox["hi"])) for f, v in TO.items()},
                                             "false_contra": {f: float(np.nanmean(v["t"] < prox["lo"])) for f, v in TO.items()}}}
        store[f"ovl_{sg}"] = {f: v["t"] for f, v in TO.items()}
        out[sg] = {"mec": mec, "ovl": ovl}
        C.log(f"[nulls] {sg}: MEC n {dz['n']} S {int(dz['S'].sum())} lines {thr} power0.2 {pw['0.2']['min']:.2f}/{pw['0.2']['block_min']:.2f}; "
              f"OVL n {len(tm)} aff {int(aff.sum())} lines {thr_o} power0.25 {pwo['0.25']['min']:.2f}")
    C.save("premise_nulls.json", out)
    C.guard(C.OUT / "premise_nulls_t.npz")
    np.savez_compressed(C.OUT / "premise_nulls_t.npz", **{f"{k}__{f}": v for k, d in store.items() for f, v in d.items()})
    return out


# ============================================================================ assemble
def assemble() -> dict:
    rb = C.load("premise_rb1.json")
    cen = C.load("census.json")
    nu = C.load("premise_nulls.json")
    chk = {
        "bystream_gate": True,
        "rb1_bystream_counts": bool(rb["bystream_ok"]),
        "rb1_bybook_pair_census": bool(rb["pairs_ok"]),
        "rb1_bybook_joint_stop_rho_pbar": bool(rb["rho_ok"]),
        "no_by1h_missing": len(cen["missing_by1h"]) == 0,
        "net_r_vec_matches_trend_sleeves": bool(cen["net_r_vec_ok"]),
        "R72_finite_90pc_IS": cen["census"]["IS"]["states_eligible_finite_R72"] >= 0.9 * cen["census"]["IS"]["states_eligible"],
        "IS_S_states_ge_100": cen["census"]["IS"]["states_S_finite_R72"] >= 100,
        "mec_lines_calibrated": all(max(v["false_pass_neg"], v["false_contra_pos"]) <= 0.055 for sg in C.SEG_LIST for v in nu[sg]["mec"]["size"].values()),
        "ovl_lines_calibrated": all(max(v["false_pass"], v["false_contra"]) <= 0.055 for sg in C.SEG_LIST for v in nu[sg]["ovl"]["size"].values()),
        "ovl_IS_affected_ge_100": nu["IS"]["ovl"]["n_affected"] >= 100,
    }
    reg = {sg: {"MEC-CLUS-POSTSTOP-BY": nu[sg]["mec"]["lines"], "OVL-CLUSEXIT-BY": nu[sg]["ovl"]["lines"]} for sg in C.SEG_LIST}
    power = {sg: {"MEC": {e: {k: v for k, v in d.items() if k in ("min", "block_min", "min_haircut")} for e, d in nu[sg]["mec"]["power"].items()},
                  "OVL": {e: {k: v for k, v in d.items() if k in ("min", "min_haircut")} for e, d in nu[sg]["ovl"]["power"].items()}} for sg in C.SEG_LIST}
    later = {"MEC-CLUS-POSTSTOP-BY-L": nu["HO"]["mec"]["power"]["0.2"]["min"] < 0.5, "OVL-CLUSEXIT-BY-L": nu["HO"]["ovl"]["power"]["0.25"]["min"] < 0.5}
    rels = ("data/research/bystream/stream.parquet", "data/research/bystream/premise.json", "data/research/clusx/clusters_by1h.json",
            "data/research/specliq/features.npz", "data/research/bybook/res.json", "data/research/clusexit/states.npz",
            "data/research/clusexit/premise_nulls_t.npz")
    sha = {r: C.sha_file(C.ROOT / r) for r in rels}
    out = {"id": "D-CLUSEXIT-P", "checks": chk, "all_pass": all(chk.values()), "n_checks": len(chk), "n_pass": int(sum(chk.values())),
           "registered": reg, "power": power, "later_reads": later, "sha256": sha, "census": cen["census"], "rb1": rb}
    C.save("premise.json", out)
    C.log("[assemble]", chk, reg, power, later)
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["rb1", "build", "nulls", "assemble"]
    for p in parts:
        {"rb1": rb1, "build": build, "nulls": nulls, "assemble": assemble}[p]()
