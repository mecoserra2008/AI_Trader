"""D-LEADS-P (LEADS premise; descriptive): RB-1 reproductions of DRVEXT's and CLUSEXIT's stored numbers from their frozen code, the
driver replica on by1h BTCUSDT against the desk's frozen driver_block, the Bybit-only driver-state census and the Binance cascade
census (counts only), PS-1(d) real-design null families and IP-1 power for MEC-DRVHEDGE-BY and MEC-CASC2-BN, committed alone before
registration and before any LEADS statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.leads.premise rb1 | by | bn | nulls | assemble

rb1       (i) DRVEXT (frozen drvext.premise.rb1_replica, seed DRVEXT SEED): the 400-point bn replica check (400 / 400 stored) and, from
          drvext.common.panel / hedged on EDGE20's stream, the stored per-era net and BTC-hedged R72 contrasts (res.json; the hedged E2
          -0.201 is the seen lead); (ii) CLUSEXIT (frozen clusexit.premise / run pieces on its sha-gated states.npz): the stored MEC cells
          and the 'two or more same-cluster mates stopped' arm (IS -0.067, HO -0.26; the seen cascade lead) and its state counts; (iii) the
          driver replica on by1h bars: drvext.premise.rb1_replica on 40 random Bybit-only coins + by1h BTCUSDT (400 points) against the
          frozen challenge.driver_block; (iv) EDGE20's closed counts (560 / 469 / 790 / 131).
by        the DRVHEDGE panel (common.by_panel / by_btc_grid / by_label, rebuilt from the frozen inputs by by_build wherever it is
          needed: the panel is about 60 MB, over the 20 MB output budget, so only its fingerprint is stored); census (counts only: no
          mean of R72 or hR72 by point).
bn        the CASC2 states (common.bn_pairs / bn_states / bn_outcomes; same-bet classes from edge20.book.Classes) -> bn_states.npz;
          census (counts only: stop events, pairs, states, cascades, one-stops, by class, arms).
nulls     DRVHEDGE per segment (IS, HO) and outcome (hR72 registered; R72 and basket-hedged R72 arms): DRVEXT's A1 families (A: BTC's
          gap series shifted >= 90 days, 40 shifts x 250 whole-block resamples, both signs; B: circular re-pairing B 30 / 90, both signs;
          C: 200 raw placebo worlds, both signs and one-sided) plus CHMOM's random-walk worlds (real sigma, stop distance and labels);
          lines = widest q05 / q95; out-of-design raw check on 60 fresh shifts; bare t. CASC2 per cell (IS pooled, E1, E2, E3, HO) and
          outcome (R72 registered; basket-hedged R72 arm): CLUSEXIT's families (persistent / renamed / monthly placebo partitions with
          the real eligible pool, day-shifted labels, whole-block bootstrap of both skews) plus random-walk worlds; lines; sizes; the
          narrower rules read on the other families. Power at -0.10 / -0.20 / -0.30 R72 (exact shift; min over the families; x DCHK22
          0.5). No real D of either id is computed.
assemble  checks, registered lines, IP-1, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from . import common as C

RB1_E20 = {"E1": 560, "E2": 469, "E3": 790, "HO": 131}


def _bn_load():
    from ai_trader.research.edge20 import book as EB

    st = EB.stream()
    closed, opened = EB.walk(st)
    C.log(f"[bn] stream {len(st['symbols'])} symbols; closed {len(closed)}, open {len(opened)}")
    return st, closed, opened


# ============================================================================ rb1
def rb1() -> dict:
    from ai_trader.research.clusexit import premise as CP
    from ai_trader.research.clusexit import run as CR
    from ai_trader.research.drvext import common as DX
    from ai_trader.research.drvext import premise as DP

    out: dict = {}
    C.BS.gate()
    # ---- (i) DRVEXT on bn
    st, closed, opened = _bn_load()
    ent = np.asarray([t["entry_ms"] for t in closed], np.int64)
    out["edge20_closed"] = {e: int(((ent >= C.ERAS[e][0]) & (ent < C.ERAS[e][1])).sum()) for e in RB1_E20}
    bs = DX.btc_grid(st)
    rep = DP.rb1_replica(st, bs, np.random.default_rng(DX.SEED))
    ref = DX.load("premise_a.json")["rb1_replica"]
    out["drvext_replica_bn"] = {"mine": {k: v for k, v in rep.items() if k != "mismatch"}, "stored": {k: v for k, v in ref.items() if k != "mismatch"}}
    P = DX.panel(st, closed + opened, bs)
    hed = DX.hedged(P)
    era = DX.era_of(P["t"])
    res = DX.load("res.json")
    cells = {}
    for e in DX.SEGS:
        m = era == e
        blk, G = DX.era_blocks(P["t"][m], e)
        D, t = DX.contrast_t(*DX.contrast_blocks(blk, P["lab"][m], P["R72"][m], G, DX.ON, DX.OFF))
        Dh, th = DX.contrast_t(*DX.contrast_blocks(blk, P["lab"][m], hed[m], G, DX.ON, DX.OFF))
        sh = res["companions"][e]["hedged_R72"]
        cells[e] = {"net": [float(D[0]), float(t[0])], "net_stored": [res["mec"][e]["D"], res["mec"][e]["t"]],
                    "hedged": [float(Dh[0]), float(th[0])], "hedged_stored": [sh["D"], sh["t"]]}
    out["drvext_cells"] = cells
    out["drvext_ok"] = bool(all(abs(cells[e][a][i] - cells[e][a + "_stored"][i]) < 1e-9 for e in cells for a in ("net", "hedged") for i in (0, 1))
                            and all(rep[k] == ref[k] == 400 for k in ("n", "flag_equal", "beta_equal", "fav_equal", "gap_equal")))
    out["edge20_ok"] = out["edge20_closed"] == RB1_E20
    del st, closed, opened, P, hed, bs
    C.log("[rb1] DRVEXT", out["drvext_ok"], cells, out["edge20_closed"])
    # ---- (ii) CLUSEXIT on by
    S, _ = CP._stream()
    Z = CP._states()
    rows, syms, sym_i, T = CP._tables(S)
    cr = json.loads(
        (C.ROOT / "data" / "research" / "clusexit" / "res.json").read_text(encoding="utf-8"))
    cx = {}
    Ps = {"o": Z["ps_o"], "m": Z["ps_m"], "c": Z["ps_c"]}
    inv, st_o, _ = C.CX.states_of(Ps)
    PC = C.CX.pair_codes(Ps, S["entry_ms"].astype(np.int64), sym_i, rows)
    _, same = C.CX.same_el(T[C.CX.PART], PC)
    nsame_all = np.bincount(inv, weights=same.astype(float), minlength=len(st_o))
    for sg in ("IS", "HO"):
        dz = CP._mec_design(S, Z, rows, sym_i, T, sg)
        D, se, _t = C.CX.wdiff(dz["y"], dz["S"], dz["w"], C.CX.onehot(dz["blk"]))
        ns = nsame_all[dz["ui"]]
        two = CR._nom(dz["y"], (ns >= 2).astype(float), dz["w"], dz["blk"])
        one = CR._nom(dz["y"], (ns == 1).astype(float), dz["w"], dz["blk"])
        ref_c = cr["MEC-CLUS-POSTSTOP-BY"]["cells"][sg]
        ref_a = cr["MEC-CLUS-POSTSTOP-BY"]["arms"][sg]
        cx[sg] = {"mec": [float(D[0]), float(se[0])], "mec_stored": [ref_c["D"], ref_c["se"]],
                  "two_plus": [two["D"], two["t"], two["n_S"]], "two_plus_stored": [ref_a["two_plus_mates_stopped"]["D"], ref_a["two_plus_mates_stopped"]["t"],
                                                                     ref_a["two_plus_mates_stopped"]["n_S"]],
                  "one": [one["D"], one["t"], one["n_S"]], "one_stored": [ref_a["one_mate_stopped"]["D"], ref_a["one_mate_stopped"]["t"], ref_a["one_mate_stopped"]["n_S"]],
                  "states_used": dz["n"], "cascade_states": int((ns >= 2).sum()), "one_stop_states": int((ns == 1).sum()),
                  "cascade_closes": int(len(np.unique(dz["st_c"][ns >= 2])))}
    out["clusexit"] = cx
    out["clusexit_ok"] = bool(all(abs(cx[s][a][i] - cx[s][a + "_stored"][i]) < 1e-9 for s in cx for a, ii in (("mec", (0, 1)), ("two_plus", (0, 1, 2)), ("one", (0, 1, 2))) for i in ii))
    C.log("[rb1] CLUSEXIT", out["clusexit_ok"], cx)
    del Z
    # ---- (iii) the driver replica on by1h bars (40 random Bybit-only coins + BTCUSDT; 400 points)
    rng = np.random.default_rng(C.SEED + 1)
    bsyms = sorted(set(S["symbol"].tolist()))
    pick = [bsyms[i] for i in rng.choice(len(bsyms), size=40, replace=False)]
    data = {}
    for s in pick + [C.BTC]:
        b = C.CX.read_bars(s)
        if b is None:
            continue
        g0 = ((int(b["ts"][0]) + C.H1 + C.H4 - 1) // C.H4) * C.H4
        data[s] = {"path": b, "close_ms": np.arange(g0, int(b["ts"][-1]) + C.H1 + 1, C.H4, dtype=np.int64)}
    fake = {"symbols": [s for s in pick if s in data] + [C.BTC], "data": data}
    rep_by = DP.rb1_replica(fake, None, rng)
    out["by1h_replica"] = {k: v for k, v in rep_by.items() if k != "mismatch"}
    out["by1h_replica_mismatch"] = rep_by["mismatch"][:5]
    out["by1h_replica_ok"] = bool(all(rep_by[k] == rep_by["n"] == 400 for k in ("flag_equal", "beta_equal", "fav_equal", "gap_equal")))
    C.save("premise_rb1.json", out)
    C.log("[rb1] by1h replica", out["by1h_replica"], out["by1h_replica_mismatch"][:2])
    return out


# ============================================================================ by: the DRVHEDGE panel
def by_build() -> tuple[dict, dict, dict, dict]:
    """The DRVHEDGE panel from the frozen inputs (deterministic): (B, P, L, bs) with B the flat arrays the nulls and the run read."""
    C.BS.gate()
    S = C.BS.read_stream()
    btc = C.CX.read_bars(C.BTC)
    cum = np.load(C.CX.SPECLIQ_FEAT, allow_pickle=False)["cum"]
    P = C.by_panel(S, C.CX.read_bars, btc, C.BY_END, cum)
    bs = C.by_btc_grid(btc, C.BY_END)
    L = C.by_label(P, bs)
    B = {**{k: v for k, v in P.items() if k not in ("syms", "missing")}, **L,
         "g_gap_up": bs["gap_up"], "g_gap_dn": bs["gap_dn"], "g_grid": bs["grid"], "g_valid": bs["valid"]}
    return B, P, L, bs


def fingerprint(B: dict) -> str:
    import hashlib

    h = hashlib.sha256()
    for k in sorted(B):
        a = np.ascontiguousarray(np.asarray(B[k]))
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def part_by() -> dict:
    B, P, L, bs = by_build()
    btc = C.CX.read_bars(C.BTC)
    lab = L["lab"]
    cen = {}
    for sg in C.BY_SEG_LIST:
        m = C.by_seg(P["t"], sg)
        cen[sg] = {"states": int(m.sum()), "trades": int(len(np.unique(P["trade"][m]))), "coins": int(len(np.unique(P["sym"][m]))),
                   "by_point": {C.DX.LABELS[k]: int(((lab == k) & m).sum()) for k in C.DX.LABELS},
                   "R72_finite": {C.DX.LABELS[k]: int(((lab == k) & m & np.isfinite(P["R72"])).sum()) for k in (C.ON, C.OFF)},
                   "hR72_finite": {C.DX.LABELS[k]: int(((lab == k) & m & np.isfinite(L["hR72"])).sum()) for k in (C.ON, C.OFF)},
                   "hR72_bk_finite": {C.DX.LABELS[k]: int(((lab == k) & m & np.isfinite(L["hR72_bk"])).sum()) for k in (C.ON, C.OFF)},
                   "on_share_scored": float((lab[m] == C.ON).sum() / max(1, (lab[m] != C.NA).sum())),
                   "coverage": float((lab[m] != C.NA).mean()) if m.any() else None,
                   "beta_missing": int((~np.isfinite(P["beta"]) & m).sum()), "beta_negative": int((np.isfinite(P["beta"]) & (P["beta"] < 0) & m).sum()),
                   "beta_q05_q50_q95": [float(np.nanpercentile(P["beta"][m], q)) for q in (5, 50, 95)] if m.any() else None,
                   "on_longs_shorts": [int(((lab == C.ON) & m & (P["side"] > 0)).sum()), int(((lab == C.ON) & m & (P["side"] < 0)).sum())],
                   "off_longs_shorts": [int(((lab == C.OFF) & m & (P["side"] > 0)).sum()), int(((lab == C.OFF) & m & (P["side"] < 0)).sum())],
                   "trades_with_on": int(len(np.unique(P["trade"][m & (lab == C.ON)]))),
                   "distinct_on_closes": int(len(np.unique(P["t"][m & (lab == C.ON)]))),
                   "blocks": int(len(np.unique(C.by_block(P["t"][m], sg)))) if m.any() else 0,
                   "first_last_state": [C.iso(int(P["t"][m].min())), C.iso(int(P["t"][m].max()))] if m.any() else None}
    out = {"census": cen, "missing_by1h": P["missing"], "n_states": int(len(P["t"])), "grid_mapped": float((L["gi"] >= 0).mean()), "fingerprint": fingerprint(B),
           "btc_first_bar": C.iso(int(btc["ts"][0])), "btc_last_bar": C.iso(int(btc["ts"][-1]))}
    C.save("census_by.json", out)
    C.log("[by]", out)
    return out


# ============================================================================ bn: the CASC2 states
def part_bn() -> dict:
    from ai_trader.research.clusx import frozen as FZ

    st, closed, opened = _bn_load()
    S = C.trades_arrays(closed + opened)
    symbols = list(st["symbols"])
    six = {s: i for i, s in enumerate(symbols)}
    sym_i = np.asarray([six[s] for s in S["symbol"]], np.int64)
    rows = FZ._rows("bn1h")
    P = C.bn_pairs(S)
    assert np.all(P["c"] >= S["exit_i"][P["m"]]) and np.all(P["c"] - S["exit_i"][P["m"]] < C.H4)
    assert np.all(S["exit_i"][P["o"]] > P["c"]) and np.all(S["entry_ms"][P["o"]] <= P["c"] - C.MIN_AGE_H * C.H1)
    T = {a: C.class_table(symbols, rows, a) for a in (C.PART,) + C.ARM_PARTS}
    Z = {a: C.bn_states(S, P, T[a], rows, sym_i) for a in T}
    z = Z[C.PART]
    R, syms_r, first = C.bn_returns(st)
    paths = {s: st["data"][s]["path"] for s in symbols}
    O = C.bn_outcomes(S, z["so"], z["sc"], paths, R, syms_r, first)
    del R
    arr = {"so": z["so"], "sc": z["sc"], "inv": z["inv"], "p_o": P["o"], "p_m": P["m"], "p_c": P["c"], "sym_i": sym_i,
           "side": S["side"], "entry_ms": S["entry_ms"], "exit_i": S["exit_i"], "symbols": np.asarray(symbols)}
    for a in T:
        arr[f"T_{a}"] = T[a]
        arr[f"E_{a}"] = Z[a]["E"]
        arr[f"nsame_{a}"] = Z[a]["nsame"]
        arr[f"lab_{a}"] = Z[a]["lab"]
    arr.update({k: v for k, v in O.items()})
    arr["nstop"] = z["nstop"]
    C.save_npz("bn_states.npz", **arr)
    why = S["why"]
    cen = {}
    code_at = T[C.PART]
    for cell in C.BN_CELLS:
        mc = C.bn_cell(z["sc"], cell)
        pm = C.bn_cell(P["c"], cell)
        stop_ev = (why == "stop") & C.bn_cell(C.CX.ceil4(S["exit_i"]), cell)
        row = {"stop_events": int(stop_ev.sum()), "pairs_same_dir_age24": int(pm.sum())}
        for a in T:
            za = Z[a]
            el, same = C.CX.same_el(T[a], za["PC"])
            fin = np.isfinite(O["R72"])
            u = mc & za["E"] & fin
            row[a] = {"pairs_eligible": int((pm & el).sum()), "pairs_same": int((pm & same).sum()), "states": int(mc.sum()),
                      "states_universe": int(u.sum()), "cascade": int((u & (za["lab"] == C.CASC)).sum()), "one_stop": int((u & (za["lab"] == C.ONE)).sum()),
                      "none": int((u & (za["lab"] == C.NONE)).sum()),
                      "cascade_closes": int(len(np.unique(z["sc"][u & (za["lab"] == C.CASC)]))),
                      "one_stop_closes": int(len(np.unique(z["sc"][u & (za["lab"] == C.ONE)]))),
                      "cascade_trades": int(len(np.unique(z["so"][u & (za["lab"] == C.CASC)]))),
                      "blocks_cascade": int(len(np.unique(C.era_block(z["sc"][u & (za["lab"] == C.CASC)])))),
                      "blocks_universe": int(len(np.unique(C.era_block(z["sc"][u])))),
                      "hR72_finite_cascade_one": [int((u & (za["lab"] == C.CASC) & np.isfinite(O["hR72"])).sum()),
                                                  int((u & (za["lab"] == C.ONE) & np.isfinite(O["hR72"])).sum())]}
        # which class the survivor sits in at its cascades (registered table): btc_beta (code 0) vs a cluster
        u = mc & z["E"] & np.isfinite(O["R72"]) & (z["lab"] == C.CASC)
        q = np.searchsorted(np.asarray([int(r["origin_ms"]) for r in rows], np.int64), z["sc"][u], side="right") - 1
        cs = code_at[np.maximum(q, 0), sym_i[z["so"][u]]]
        row["cascade_survivor_class"] = {"btc_beta": int((cs == 0).sum()), "cluster": int((cs > 0).sum()), "other": int((cs < 0).sum())}
        cen[cell] = row
    btc_beta_share = {C.iso(int(r["origin_ms"]))[:7]: int((T[C.PART][q] == 0).sum()) for q, r in enumerate(rows) if q % 6 == 0}
    out = {"census": cen, "n_pairs": int(len(P["o"])), "n_states": int(z["n"]), "R72_nan": int(np.isnan(O["R72"]).sum()),
           "btc_beta_class_members_by_origin": btc_beta_share, "why_counts": {w: int((why == w).sum()) for w in sorted(set(why.tolist()))}}
    C.save("census_bn.json", out)
    C.log("[bn]", json.dumps(out, default=str)[:3000])
    return out


# ============================================================================ nulls
def _by_nulls(B: dict, rng) -> tuple[dict, dict]:
    """DRVHEDGE: families per segment and outcome; summaries and t arrays."""
    lab, t_all, gi, fav = B["lab"], B["t"], B["gi"], B["fav"]
    bs = {"gap_up": B["g_gap_up"], "gap_dn": B["g_gap_dn"], "valid": B["g_valid"]}
    vidx = np.flatnonzero(bs["valid"])
    span_d = int((vidx[-1] - vidx[0] + 1) // 6)
    shifts = [int(x) for x in rng.integers(C.PLACEBO_MIN_D, span_d - C.PLACEBO_MIN_D, size=C.N_RAW)]
    shifts_ood = [int(x) for x in rng.integers(C.PLACEBO_MIN_D, span_d - C.PLACEBO_MIN_D, size=C.N_OOD)]
    pl = []
    for k in shifts + shifts_ood:
        gu, gd = C.DX.placebo_gaps(bs, k)
        pl.append(C.DX.labels(gu, gd, gi, fav))
    C.log(f"[nulls/by] placebo labels {len(pl)}, BTC span {span_d} d")
    summ, tarr = {"span_d": span_d, "shifts": shifts, "shifts_ood": shifts_ood}, {}
    for sg in C.BY_SEG_LIST:
        m = C.by_seg(t_all, sg) & (lab != C.NA)
        blk, G = C.compress(C.by_block(t_all[m], sg))
        tm, labm = t_all[m], lab[m]
        sp = (tm.max() - tm.min()) / C.DAY
        summ[sg] = {}
        rwt_all = {yk: [] for yk in ("hR72", "R72", "hR72_bk")}
        for j in range(C.N_RW_BY):                  # random-walk worlds generated per segment (memory), evaluated on each outcome's states
            r = C.rw_r72(B["d_stop"][m], B["s1"][m], B["den"][m], np.random.default_rng(C.SEED + 9000 + 10 * j + len(summ) - 3))
            for yk in rwt_all:
                rr = np.where(np.isfinite(B[yk][m]), r, np.nan)
                rwt_all[yk].append([float(x[0]) for x in C.cstat(C.blocks_cb(blk, labm, rr, G, C.ON, C.OFF))])
        for yk in ("hR72", "R72", "hR72_bk"):
            y = B[yk][m]
            fam: dict = {}
            DSE: dict = {}
            tA, DA, sA = [], [], []
            for j in range(C.N_PLACEBO):
                cc = C.DX.centred(C.blocks_cb(blk, pl[j][m], y, G, C.ON, C.OFF))
                D, se, t = C.resample(cc, C.N_BOOT_PLACEBO, rng)
                tA.append(t)
                DA.append(D)
                sA.append(se)
            tA, DA, sA = np.concatenate(tA), np.concatenate(DA), np.concatenate(sA)
            fam["placebo"] = np.concatenate([tA, -tA])
            DSE["placebo"] = (np.concatenate([DA, -DA]), np.concatenate([sA, sA]))
            for Bd in C.REPAIR_B:
                Bc = min(Bd, sp / 4)
                tb, nk = C.DX.repair_worlds(tm, labm, y, blk, G, Bc)
                fam[f"repair_{Bd}"] = np.concatenate([tb, -tb])
                summ[sg].setdefault("repair_shifts", {})[f"{yk}_{Bd}"] = {"B_days": float(Bc), "admissible": nk}
            raw = np.asarray([C.cstat(C.blocks_cb(blk, pl[j][m], y, G, C.ON, C.OFF)) for j in range(C.N_RAW)])[:, :, 0]
            raw_ood = np.asarray([C.cstat(C.blocks_cb(blk, pl[j][m], y, G, C.ON, C.OFF)) for j in range(C.N_RAW, C.N_RAW + C.N_OOD)])[:, :, 0]
            fam["placebo_raw"] = np.concatenate([raw[:, 2], -raw[:, 2]])
            fam["placebo_raw_onesided"] = raw[:, 2].copy()
            DSE["placebo_raw_onesided"] = (raw[:, 0], raw[:, 1])
            rwt = np.asarray(rwt_all[yk])
            fam["rw"] = rwt[:, 2]
            DSE["rw"] = (rwt[:, 0], rwt[:, 1])
            thr = C.lines(fam)
            fin = {k: v[np.isfinite(v)] for k, v in fam.items()}
            pw = {}
            for eff in C.EFFECTS:
                d = {f: C.power_neg(D_, se_, thr["lo"], eff) for f, (D_, se_) in DSE.items()}
                for Bd in C.REPAIR_B:
                    tb, _ = C.DX.repair_worlds(tm, labm, y, blk, G, min(Bd, sp / 4), delta=-eff)
                    d[f"repair_{Bd}"] = float(np.mean(tb < thr["lo"])) if len(tb) else float("nan")
                d["min"] = float(np.nanmin(list(d.values())))
                d["min_haircut"] = C.HAIRCUT * d["min"]
                pw[str(eff)] = d
            summ[sg][yk] = {"G": G, "n_on": int((np.isfinite(y) & (labm == C.ON)).sum()), "n_off": int((np.isfinite(y) & (labm == C.OFF)).sum()),
                            "lines": thr, "family_q05_q95": {k: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for k, v in fin.items()},
                            "false_pass": {k: float(np.mean(v < thr["lo"])) for k, v in fin.items()},
                            "false_contra": {k: float(np.mean(v > thr["hi"])) for k, v in fin.items()},
                            "raw_ood": {"pass": float(np.mean((raw_ood[:, 0] < 0) & (raw_ood[:, 2] < thr["lo"]))),
                                        "contra": float(np.mean(raw_ood[:, 2] > thr["hi"])), "n": int(len(raw_ood))},
                            "raw_t_mean_sd": [float(np.mean(raw[:, 2])), float(np.std(raw[:, 2], ddof=1))],
                            "rw_t_mean_sd": [float(np.nanmean(rwt[:, 2])), float(np.nanstd(rwt[:, 2], ddof=1))],
                            "bare_t_on_raw": {"pass": float(np.mean(np.concatenate([raw[:, 2], raw_ood[:, 2]]) < -1.645)),
                                              "contra": float(np.mean(np.concatenate([raw[:, 2], raw_ood[:, 2]]) > 1.645))},
                            "rule_raw_symmetric_only": C.lines({k: fam[k] for k in ("placebo", "repair_30", "repair_90", "placebo_raw")}),
                            "power": pw}
            tarr[f"by_{sg}_{yk}"] = {k: np.round(v, 4) for k, v in fam.items()}
            C.log(f"[nulls/by] {sg} {yk}: G {G} lines {thr} q {summ[sg][yk]['family_q05_q95']} ood {summ[sg][yk]['raw_ood']} "
                  f"power0.2 {pw['0.2']['min']:.2f}")
    return summ, tarr


def _bn_nulls(Bn: dict, rng) -> tuple[dict, dict]:
    """CASC2: families per cell and outcome; summaries and t arrays."""
    T = Bn[f"T_{C.PART}"]
    rows = __import__("ai_trader.research.clusx.frozen", fromlist=["_rows"])._rows("bn1h")
    S = {"entry_ms": Bn["entry_ms"]}
    P = {"o": Bn["p_o"], "m": Bn["p_m"], "c": Bn["p_c"]}
    z = C.bn_states(S, P, T, rows, Bn["sym_i"])
    assert np.array_equal(z["lab"], Bn[f"lab_{C.PART}"])
    sc = Bn["sc"]
    E = z["E"]
    lab = z["lab"]
    ys = {"R72": Bn["R72"], "hR72": Bn["hR72"]}
    # worlds over every state: relabel families and random walks
    W = {f: [] for f in ("persistent", "rename", "monthly")}
    for f in W:
        for _ in range(C.N_WORLD):
            W[f].append(C.relabel_lab(T, z, rng, f))
    RW = [C.rw_r72(Bn["d_stop"], Bn["s1"], Bn["den"], np.random.default_rng(C.SEED + 7000 + j)) for j in range(C.N_RW_BN)]
    C.log("[nulls/bn] relabel and random-walk worlds built")
    summ, tarr = {}, {}
    for cell in C.BN_CELLS:
        summ[cell] = {}
        for yk, yall in ys.items():
            m = C.bn_cell(sc, cell) & E & np.isfinite(yall)
            blk, G = C.compress(C.era_block(sc[m]))
            y, lm = yall[m], lab[m]
            DSE: dict = {}
            for f in W:
                DSE[f] = C.cstat(np.stack([C.blocks_cb(blk, w[m], y, G, C.CASC, C.ONE) for w in W[f]]))
            d_abs = sc[m] // C.DAY
            day, nd = d_abs - d_abs.min(), int(d_abs.max() - d_abs.min() + 1)
            src = [C.CX.shift_pick(day, nd, int(rng.integers(C.SHIFT_MIN_D, max(nd - C.SHIFT_MIN_D, C.SHIFT_MIN_D + 1))), rng) for _ in range(C.N_WORLD)]
            DSE["dayshift"] = C.cstat(np.stack([C.blocks_cb(blk, lm[s], y, G, C.CASC, C.ONE) for s in src]))
            cc = C.DX.centred(C.blocks_cb(blk, lm, y, G, C.CASC, C.ONE))
            Dp, sp_, tp = C.resample(cc, C.N_WORLD, rng)
            DSE["blockboot+"] = (Dp, sp_, tp)
            Dm, sm, tm_ = C.resample(cc, C.N_WORLD, rng)
            DSE["blockboot-"] = (-Dm, sm, -tm_)
            DSE["rw"] = C.cstat(np.stack([C.blocks_cb(blk, lm, r[m], G, C.CASC, C.ONE) for r in RW]))
            fam = {f: v[2] for f, v in DSE.items()}
            thr = C.lines(fam)
            fin = {k: v[np.isfinite(v)] for k, v in fam.items()}
            pw = {}
            for eff in C.EFFECTS:
                d = {f: C.power_neg(v[0], v[1], thr["lo"], eff) for f, v in DSE.items()}
                d["min"] = float(np.nanmin(list(d.values())))
                d["block_min"] = min(d["blockboot+"], d["blockboot-"])
                d["min_haircut"] = C.HAIRCUT * d["min"]
                pw[str(eff)] = d

            def narrow(sub):
                th = C.lines({f: fam[f] for f in sub})
                return {"lines": th, "false_pass": {f: float(np.mean(v < th["lo"])) for f, v in fin.items()},
                        "false_contra": {f: float(np.mean(v > th["hi"])) for f, v in fin.items()}}

            summ[cell][yk] = {"G": G, "n_cascade": int((lm == C.CASC).sum()), "n_one": int((lm == C.ONE).sum()), "n_universe": int(m.sum()),
                              "lines": thr, "family_q05_q95": {k: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for k, v in fin.items()},
                              "family_median": {k: float(np.median(v)) for k, v in fin.items()},
                              "false_pass": {k: float(np.mean(v < thr["lo"])) for k, v in fin.items()},
                              "false_contra": {k: float(np.mean(v > thr["hi"])) for k, v in fin.items()},
                              "bare_t": {k: [float(np.mean(v < -1.645)), float(np.mean(v > 1.645))] for k, v in fin.items()},
                              "rule_persistent_only": narrow(("persistent",)), "rule_block_only": narrow(("blockboot+", "blockboot-")),
                              "rule_structures_only": narrow(("persistent", "rename", "monthly")), "power": pw}
            tarr[f"bn_{cell}_{yk}"] = {k: np.round(v, 4) for k, v in fam.items()}
            C.log(f"[nulls/bn] {cell} {yk}: G {G} casc {summ[cell][yk]['n_cascade']} one {summ[cell][yk]['n_one']} lines {thr} "
                  f"med {summ[cell][yk]['family_median']} power0.2 {pw['0.2']['min']:.2f}/{pw['0.2']['block_min']:.2f}")
    return summ, tarr


def nulls(which: str = "both") -> dict:
    out = C.load("premise_nulls.json") if (C.OUT / "premise_nulls.json").is_file() else {}
    store = C.load_npz("premise_nulls_t.npz") if (C.OUT / "premise_nulls_t.npz").is_file() else {}
    if which in ("both", "by"):
        B = by_build()[0]
        assert fingerprint(B) == C.load("census_by.json")["fingerprint"]
        s, t = _by_nulls(B, np.random.default_rng(C.SEED + 100))
        out["by"] = s
        store = {k: v for k, v in store.items() if not k.startswith("by_")}
        store.update({f"{k}__{f}": v for k, d in t.items() for f, v in d.items()})
        del B
    if which in ("both", "bn"):
        Bn = C.load_npz("bn_states.npz")
        s, t = _bn_nulls(Bn, np.random.default_rng(C.SEED + 200))
        out["bn"] = s
        store = {k: v for k, v in store.items() if not k.startswith("bn_")}
        store.update({f"{k}__{f}": v for k, d in t.items() for f, v in d.items()})
    C.save("premise_nulls.json", out)
    C.save_npz("premise_nulls_t.npz", **store)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    rb, cby, cbn, nu = C.load("premise_rb1.json"), C.load("census_by.json"), C.load("census_bn.json"), C.load("premise_nulls.json")

    def calibrated(d: dict) -> bool:
        return all(max(d["false_pass"][f], d["false_contra"][f]) <= 0.055 for f in d["false_pass"])

    checks = {
        "bystream_gate": True,
        "rb1_edge20_closed_exact": bool(rb["edge20_ok"]),
        "rb1_drvext_replica_and_cells_exact": bool(rb["drvext_ok"]),
        "rb1_clusexit_cells_and_cascade_arm_exact": bool(rb["clusexit_ok"]),
        "rb1_driver_replica_on_by1h_400": bool(rb["by1h_replica_ok"]),
        "no_by1h_missing": len(cby["missing_by1h"]) == 0,
        "by_grid_mapped_every_state": cby["grid_mapped"] == 1.0,
        "by_coverage_ge_0.95_IS": (cby["census"]["IS"]["coverage"] or 0) >= 0.95,
        "by_on_off_hR72_ge_300_IS": min(cby["census"]["IS"]["hR72_finite"].values()) >= 300,
        "bn_cascade_and_one_ge_100_IS": cbn["census"]["IS"][C.PART]["cascade"] >= 100 and cbn["census"]["IS"][C.PART]["one_stop"] >= 100,
        "by_lines_calibrated_hR72": all(calibrated(nu["by"][sg]["hR72"]) for sg in C.BY_SEG_LIST),
        "bn_lines_calibrated_R72": all(calibrated(nu["bn"][c]["R72"]) for c in C.BN_CELLS),
        "by_raw_ood_le_0.10": all(max(nu["by"][sg]["hR72"]["raw_ood"]["pass"], nu["by"][sg]["hR72"]["raw_ood"]["contra"]) <= 0.10 for sg in C.BY_SEG_LIST),
    }
    reg = {"MEC-DRVHEDGE-BY": {sg: nu["by"][sg]["hR72"]["lines"] for sg in C.BY_SEG_LIST},
           "MEC-CASC2-BN": {c: nu["bn"][c]["R72"]["lines"] for c in C.BN_CELLS}}
    power = {"MEC-DRVHEDGE-BY": {sg: {e: {k: v for k, v in d.items() if k in ("min", "min_haircut")} for e, d in nu["by"][sg]["hR72"]["power"].items()} for sg in C.BY_SEG_LIST},
             "MEC-CASC2-BN": {c: {e: {k: v for k, v in d.items() if k in ("min", "block_min", "min_haircut")} for e, d in nu["bn"][c]["R72"]["power"].items()} for c in C.BN_CELLS}}
    ip1 = {"MEC-DRVHEDGE-BY-L": nu["by"]["HO"]["hR72"]["power"][str(C.EFFECT)]["min"] < 0.5,
           "MEC-CASC2-BN-L": nu["bn"]["HO"]["R72"]["power"][str(C.EFFECT)]["min"] < 0.5}
    rels = ["data/research/bystream/stream.parquet", "data/research/bystream/premise.json", "data/research/clusx/clusters_bn1h.json",
            "data/research/specliq/features.npz", "data/research/casclong/by1h/BTCUSDT.parquet", "data/research/drvext/premise_a.json",
            "data/research/drvext/res.json", "data/research/clusexit/res.json", "data/research/clusexit/states.npz",
            "data/research/leads/census_by.json", "data/research/leads/bn_states.npz", "data/research/leads/premise_nulls_t.npz",
            "src/ai_trader/desk/challenge.py"]
    out = {"id": "D-LEADS-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": int(sum(checks.values())),
           "registered": reg, "power": power, "ip1": ip1, "sha256": {r: C.sha_file(C.ROOT / r) for r in rels}}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, reg, ip1)
    return out


if __name__ == "__main__":
    parts = sys.argv[1:] or ["rb1", "by", "bn", "nulls", "assemble"]
    for p in parts:
        if p.startswith("nulls"):
            nulls(p.split(":")[1] if ":" in p else "both")
        else:
            {"rb1": rb1, "by": part_by, "bn": part_bn, "assemble": assemble}[p]()
