"""D-SPECLIQ-P (SPECLIQ premise; descriptive): features, RB-1 reproductions, tercile x side x age census, PS-1(d) real-design nulls
and IP-1 power for MEC-SPECA-LIQ-BY, MEC-SPECA-SIDE-BY and OVL-SPECA-LIQBOOK-BY, committed alone before registration and before
any SPECLIQ statistic.

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.specliq.premise features | rb1 | nulls | book | assemble

features  per-trade conditioners from casclong/by1h (read only): the trailing 30-day quote-volume tercile known before the entry
          day among the stream's coins (registered) and among CAPTRUE's 595 coins (the pilot-reproduction variant), the quote volume
          of the hour before entry (arm), the listing-age flag (first by1h bar < 180 days before entry), the equal-weight basket's
          log move over each trade's holding window, basket-hedged R and gross R (computed, NOT summarised by group here) ->
          features.npz and features.json (counts only).
rb1       D-BYSTREAM-P's stored counts from the frozen stream; BYBOOK's admitted / refused means (bybook.common.candidates /
          run_book / diff_stat, frozen) against data/research/bybook/res.json (seen, printed in BYBOOK's report); D-SPECA-NOTIONAL's
          by numbers (dchk22.notional.by_rows / summarise, frozen) against data/research/dchk22/d_speca_notional.json.
nulls     LIQ and SIDE: null t* per family (1,000 worlds each), the registered lines (widest q95 / q05), each family's size under
          the lines, the ideation's rules and the bare CR1 t checked on the other families, IP-1 power at the planted effects. The
          real D of either id is NOT computed (the bootstrap families centre each group internally; the means are not stored).
book      OVL: placebo-floor books (labels permuted within 30-day blocks, day-shifted, renamed coins; 500 worlds each) and the
          within-day arrival replay (both books re-run; centred at the replay mean, not printed); t* lines; power; admitted counts
          per slot arm (counts only). The real floor-book D is NOT computed.
assemble  checks, registered choices, sha256 of the inputs -> premise.json.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C


def _stream():
    from ai_trader.research.bystream import common as BS

    BS.gate()
    return BS.read_stream(), BS.load("premise.json")


# ============================================================================ features
def features() -> dict:
    from ai_trader.agent.trend_sleeves import _costs
    from ai_trader.research.tstop import data as TD

    S, bp = _stream()
    syms_stream = sorted(set(S["symbol"].tolist()))
    syms_cap = sorted(set(TD.by_universe()) | set(syms_stream))
    d0 = C.GRID_START // C.DAY
    nd = int((C.BS.BY_END - C.GRID_START) // C.DAY) + 1
    t0 = C.GRID_START
    nh = int((C.BS.BY_END - C.GRID_START) // C.H1) + 24
    Q = np.zeros((len(syms_cap), nd))
    first = np.full(len(syms_cap), 10**9, np.int64)
    last = np.full(len(syms_cap), -1, np.int64)
    first_ms = {}
    qv_prev = np.full(len(S["entry_ms"]), np.nan)
    Rm = np.full((nh, len(syms_stream)), np.nan, dtype=np.float32)
    six = {s: i for i, s in enumerate(syms_stream)}
    missing = []
    for k, s in enumerate(syms_cap):
        b = C.read_bars(s)
        if b is None:
            missing.append(s)
            continue
        Q[k], first[k], last[k] = C.qv_days(b, d0, nd)
        first_ms[s] = b["first_ms"]
        if s in six:
            Rm[:, six[s]] = C.coin_returns(b, t0, nh).astype(np.float32)
            ii = np.flatnonzero(S["symbol"] == s)
            j = np.searchsorted(b["ts"], S["entry_ms"][ii] - C.H1)
            ok = (j < len(b["ts"])) & (b["ts"][np.minimum(j, len(b["ts"]) - 1)] == S["entry_ms"][ii] - C.H1)
            qv_prev[ii[ok]] = b["qv"][j[ok]]
        if k % 100 == 0:
            C.log(f"[features] {k}/{len(syms_cap)}")
    cap_rows = np.asarray([syms_cap.index(s) for s in syms_stream])
    lab_s, T_s = C.tercile_table(Q[cap_rows], first[cap_rows], last[cap_rows])
    lab_c, _ = C.tercile_table(Q, first, last)
    cum = C.basket_cum(Rm.astype(float))
    del Rm
    row = np.asarray([six[s] for s in S["symbol"]], np.int64)
    dg = (S["entry_ms"] // C.DAY - d0).astype(np.int64)
    lab = lab_s[row, dg]
    lab_cap = lab_c[cap_rows[row], dg]
    T30 = T_s[row, dg]
    closed = S["exit_i"] < C.INF
    xt = np.where(closed, S["exit_i"], S["entry_ms"])
    move = np.where(closed, C.level_at(cum, t0, xt) - C.level_at(cum, t0, S["entry_ms"]), np.nan)
    side = S["side"].astype(float)
    entry, stop = np.asarray(S["entry"], float), np.asarray(S["stop"], float)
    hR = C.hedged_r(S["R"], side, entry, stop, move)
    gR = C.gross_r(S["R"], side, entry, stop, _costs())
    fm = np.asarray([first_ms.get(s, C.INF) for s in S["symbol"]], np.int64)
    young = (S["entry_ms"] // C.DAY - fm // C.DAY) < C.YOUNG_D      # day granularity (reproduces the pilot's 2,794 / 86)
    C.guard(C.OUT / "features.npz")
    np.savez_compressed(C.OUT / "features.npz", lab=lab, lab_cap=lab_cap, T30=T30, qv_prev=qv_prev, move=move, hR=hR, gR=gR, young=young,
                        row=row, dg=dg, lab_table=lab_s, cum=cum, syms=np.asarray(syms_stream))
    seg = np.where(S["entry_ms"] < C.BS.CUT, "IS", "HO")
    cen = {}
    for sg in C.SEG_LIST:
        m = seg == sg
        cen[sg] = {"trades": int(m.sum()), "closed": int((m & closed).sum()),
                   "tercile": {str(t): int((m & (lab == t)).sum()) for t in (-1, 0, 1, 2)},
                   "tercile_cap595": {str(t): int((m & (lab_cap == t)).sum()) for t in (-1, 0, 1, 2)},
                   "tercile_x_side": {f"{t}_{'short' if sd < 0 else 'long'}": int((m & (lab == t) & (S["side"] == sd)).sum()) for t in (0, 1, 2) for sd in (-1, 1)},
                   "tercile_x_side_x_young": {f"{t}_{'short' if sd < 0 else 'long'}_{'young' if y else 'old'}": int((m & (lab == t) & (S["side"] == sd) & (young == y)).sum())
                                              for t in (0, 1, 2) for sd in (-1, 1) for y in (True, False)},
                   "closed_tercile": {str(t): int((m & closed & (lab == t)).sum()) for t in (0, 1, 2)},
                   "closed_side": {"short": int((m & closed & (S["side"] < 0)).sum()), "long": int((m & closed & (S["side"] > 0)).sum())},
                   "young": int((m & young).sum()), "qv_prev_found": int((m & np.isfinite(qv_prev)).sum()),
                   "hR_finite_closed": int((m & closed & np.isfinite(hR)).sum()), "coins": int(len(set(S["symbol"][m].tolist()))),
                   "T30_median_by_tercile": {str(t): float(np.nanmedian(T30[m & (lab == t)])) if (m & (lab == t)).any() else None for t in (0, 1, 2)}}
    # label persistence (conditioner only): the share of trades whose coin has the same tercile 30 / 90 days later
    pers = {}
    for L in (30, 90):
        dgL = np.minimum(dg + L, lab_s.shape[1] - 1)
        lL = lab_s[row, dgL]
        ok = (lab >= 0) & (lL >= 0)
        pers[str(L)] = float(np.mean(lab[ok] == lL[ok]))
    bsk = {"hours": int(len(cum)), "coins": len(syms_stream), "level_end": None}   # level not printed (a market move, not an outcome)
    out = {"census": cen, "persistence": pers, "syms_stream": len(syms_stream), "syms_cap": len(syms_cap), "missing_by1h": missing,
           "pilot": {"IS": [3096, 3185, 3090], "HO": [769, 804, 802], "young_IS": 2794, "young_HO": 86},
           "basket": bsk, "grid": {"d0": int(d0), "nd": nd, "t0": t0, "nh": nh}}
    C.save("features.json", out)
    C.log("[features]", {s: (cen[s]["tercile"], cen[s]["tercile_cap595"], cen[s]["young"]) for s in C.SEG_LIST}, pers)
    return out


def _feat() -> dict:
    f = np.load(C.OUT / "features.npz", allow_pickle=False)
    return {k: f[k] for k in f.files}


# ============================================================================ rb1
def rb1() -> dict:
    from ai_trader.research.bybook import common as BB
    from ai_trader.research.dchk22 import notional as NT

    S, bp = _stream()
    closed = S["exit_i"] < C.INF
    seg = np.where(S["entry_ms"] < C.BS.CUT, "IS", "HO")
    bys = {sg: {"trades": int((seg == sg).sum()), "closed": int(((seg == sg) & closed).sum()), "open_at_end": int(((seg == sg) & ~closed).sum()),
                "coins_with_trades": int(len(set(S["symbol"][seg == sg].tolist())))} for sg in C.SEG_LIST}
    bys_ok = all(bys[s][k] == bp["counts"][s][k] for s in C.SEG_LIST for k in bys[s])
    cd = BB.candidates(S)
    bk = BB.run_book(cd, 3)
    A, F = bk["admitted"], bk["why"] == 1
    res = C.jsonable(__import__("json").loads((C.ROOT / "data" / "research" / "bybook" / "res.json").read_text(encoding="utf-8")))
    bbk = {}
    for sg in C.SEG_LIST:
        m = BB.seg_mask(cd, S, sg)
        st = BB.diff_stat(cd["R"], m & F, m & A, BB.blocks(S, cd, sg))
        ref = res["MEC-REFUSED-BY"]["cells"][sg]
        bbk[sg] = {k: st[k] for k in ("D", "se", "nF", "nA", "mF", "mA")}
        bbk[sg]["max_abs_diff_vs_stored"] = float(max(abs(st[k] - ref[k]) for k in ("D", "se", "mF", "mA")))
        bbk[sg]["counts_equal"] = st["nF"] == ref["nF"] and st["nA"] == ref["nA"]
    bbk_ok = all(bbk[s]["max_abs_diff_vs_stored"] < 1e-12 and bbk[s]["counts_equal"] for s in C.SEG_LIST)
    rows, info = NT.by_rows()
    sm = NT.summarise(rows, NT.risk_pct())
    ref = __import__("json").loads((C.ROOT / "data" / "research" / "dchk22" / "d_speca_notional.json").read_text(encoding="utf-8"))["by"]
    keys = ("trades", "used", "excluded_no_qv")
    nt = {"mine": {k: sm[k] for k in keys}, "stored": {k: ref[k] for k in keys},
          "median_qv_all": [sm["by_era"]["all"]["qv_q"]["0.5"], ref["by_era"]["all"]["qv_q"]["0.5"]],
          "capacity_line": [sm["capacity_line"], ref["capacity_line"]],
          "risk_10000_gt_0.005": [sm["by_era"]["all"]["risk_10000_gt_0.005"], ref["by_era"]["all"]["risk_10000_gt_0.005"]]}
    nt_ok = (all(sm[k] == ref[k] for k in keys) and abs(nt["median_qv_all"][0] - nt["median_qv_all"][1]) < 1e-6
             and all(abs(sm["capacity_line"][k] - ref["capacity_line"][k]) < 1e-6 for k in ref["capacity_line"])
             and nt["risk_10000_gt_0.005"][0] == nt["risk_10000_gt_0.005"][1])
    out = {"bystream": bys, "bystream_ok": bys_ok, "bybook": bbk, "bybook_ok": bbk_ok, "notional": nt, "notional_ok": bool(nt_ok)}
    C.save("premise_rb1.json", out)
    C.log("[rb1]", bys_ok, bbk_ok, nt_ok, nt["median_qv_all"])
    return out


# ============================================================================ nulls (LIQ, SIDE)
def _design(S: dict, F: dict, sg: str) -> dict:
    lo, hi = C.SEGS[sg]
    e = S["entry_ms"].astype(np.int64)
    m = (e >= lo) & (e < hi)
    closed = S["exit_i"] < C.INF
    d_abs = e // C.DAY
    d_first = int(d_abs[m].min())
    return {"m": m, "closed": closed, "blk": (d_abs - lo // C.DAY) // C.BLOCK_D, "wk": (d_abs - lo // C.DAY) // C.WEEK_D,
            "day": d_abs - d_first, "nd": int(d_abs[m].max() - d_first + 1)}


def _liq_used(S, F, dz):
    return dz["m"] & dz["closed"] & np.isfinite(S["R"]) & (F["lab"] >= 0)


def _side_used(S, F, dz):
    return dz["m"] & dz["closed"] & np.isfinite(F["hR"])


def nulls() -> dict:
    S, _ = _stream()
    F = _feat()
    coin = np.unique(S["symbol"], return_inverse=True)[1]
    lab_fill = C.fill_labels(F["lab_table"])
    out, store = {}, {}
    for kk, sg in enumerate(C.SEG_LIST):
        rng = np.random.default_rng(C.SEED + 10 * kk)
        dz = _design(S, F, sg)
        # ---------------- LIQ
        u = _liq_used(S, F, dz)
        ix = np.flatnonzero(u)
        lab = F["lab"][ix].astype(np.int64)
        row, dg = F["row"][ix], F["dg"][ix]
        nrow = lab_fill.shape[0]

        def rename_fn(g, row=row, dg=dg):
            p = g.permutation(nrow)
            return lab_fill[p[row], dg].astype(np.int64)

        y = S["R"][ix]
        T = {}
        for fam in C.LIQ_FAMS:
            T[fam] = C.t_worlds(fam, y, lab, 2, 0, dz["blk"][ix], dz["wk"][ix], dz["day"][ix], coin[ix], dz["nd"], rng, C.N_WORLD, rename_fn)
        thr = C.lines({f: v["t"] for f, v in T.items()})
        size = {f: {"false_pass": float(np.nanmean(v["t"] > thr["hi"])), "false_contra": float(np.nanmean(v["t"] < thr["lo"])),
                    "bare_t_false_pass": float(np.nanmean(v["t"] > 1.645)), "bare_t_false_contra": float(np.nanmean(v["t"] < -1.645)),
                    "t_q05": float(np.nanpercentile(v["t"], 5)), "t_q95": float(np.nanpercentile(v["t"], 95)),
                    "D_sd": float(np.nanstd(v["D"], ddof=1)), "se_median": float(np.nanmedian(v["se"]))} for f, v in T.items()}
        # the ideation's rules: raw D above the label-swap (perm30) D* q95 / below its q05, read on the other families' raw D*
        q95p, q05p = float(np.nanpercentile(T["perm30"]["D_raw"], 95)), float(np.nanpercentile(T["perm30"]["D_raw"], 5))
        ide = {f: {"false_pass_vs_labelswap_q95": float(np.nanmean(v["D"] > q95p)), "false_contra_vs_labelswap_q05": float(np.nanmean(v["D"] < q05p))}
               for f, v in T.items() if f != "perm30"}
        # the literal 'coin's own tercile on a circularly shifted day' (conditioner only): agreement with the real labels
        agree = []
        for _ in range(200):
            k = int(rng.integers(C.SHIFT_MIN_D, max(dz["nd"] - C.SHIFT_MIN_D, C.SHIFT_MIN_D + 1)))
            d2 = F["dg"][ix] - dz["day"][ix] + (dz["day"][ix] + k) % dz["nd"]
            agree.append(float(np.mean(lab_fill[row, np.clip(d2, 0, lab_fill.shape[1] - 1)] == lab)))
        pw = {str(e): {f: C.power(v, thr["hi"], e) for f, v in T.items()} for e in C.LIQ_EFFECTS}
        for e in C.LIQ_EFFECTS:
            pw[str(e)]["min"] = min(pw[str(e)][f] for f in C.LIQ_FAMS)
            pw[str(e)]["min_haircut"] = C.HAIRCUT * pw[str(e)]["min"]
        liq = {"n_used": int(len(ix)), "n_top": int((lab == 2).sum()), "n_bottom": int((lab == 0).sum()), "G": int(len(np.unique(dz["blk"][ix]))),
               "coins": int(len(np.unique(coin[ix]))), "lines": thr, "size": size, "ideation_rule": ide,
               "literal_shift_label_agreement": {"mean": float(np.mean(agree)), "q05": float(np.percentile(agree, 5))}, "power": pw}
        # ---------------- SIDE
        u2 = _side_used(S, F, dz)
        ix2 = np.flatnonzero(u2)
        sd = S["side"][ix2].astype(np.int64)
        y2 = F["hR"][ix2]
        T2 = {}
        for fam in C.SIDE_FAMS:
            T2[fam] = C.t_worlds(fam, y2, sd, -1, 1, dz["blk"][ix2], dz["wk"][ix2], dz["day"][ix2], coin[ix2], dz["nd"], rng, C.N_WORLD)
        thr2 = C.lines({f: v["t"] for f, v in T2.items()})
        size2 = {f: {"false_pass": float(np.nanmean(v["t"] > thr2["hi"])), "false_contra": float(np.nanmean(v["t"] < thr2["lo"])),
                     "bare_t_false_pass": float(np.nanmean(v["t"] > 1.645)), "bare_t_false_contra": float(np.nanmean(v["t"] < -1.645)),
                     "t_q05": float(np.nanpercentile(v["t"], 5)), "t_q95": float(np.nanpercentile(v["t"], 95)),
                     "D_sd": float(np.nanstd(v["D"], ddof=1)), "se_median": float(np.nanmedian(v["se"]))} for f, v in T2.items()}
        q95w, q05w = float(np.nanpercentile(T2["permweek"]["D_raw"], 95)), float(np.nanpercentile(T2["permweek"]["D_raw"], 5))
        ide2 = {f: {"false_pass_vs_weekswap_q95": float(np.nanmean(v["D"] > q95w)), "false_contra_vs_weekswap_q05": float(np.nanmean(v["D"] < q05w))}
                for f, v in T2.items() if f != "permweek"}
        pw2 = {str(e): {f: C.power(v, thr2["hi"], e) for f, v in T2.items()} for e in C.SIDE_EFFECTS}
        for e in C.SIDE_EFFECTS:
            pw2[str(e)]["min"] = min(pw2[str(e)][f] for f in C.SIDE_FAMS)
            pw2[str(e)]["min_haircut"] = C.HAIRCUT * pw2[str(e)]["min"]
        side = {"n_used": int(len(ix2)), "n_short": int((sd == -1).sum()), "n_long": int((sd == 1).sum()), "G": int(len(np.unique(dz["blk"][ix2]))),
                "lines": thr2, "size": size2, "ideation_rule": ide2, "power": pw2}
        out[sg] = {"LIQ": liq, "SIDE": side}
        store[sg] = {"LIQ": {f: v["t"] for f, v in T.items()}, "SIDE": {f: v["t"] for f, v in T2.items()}}
        C.log(f"[nulls] {sg}: LIQ n {liq['n_used']} lines {thr} power {pw}; ideation {ide}; SIDE n {side['n_used']} lines {thr2} power {pw2}; ideation {ide2}")
    C.save("premise_nulls.json", out)
    C.save("premise_nulls_t.json", store)
    return out


# ============================================================================ book (OVL)
def _rsig(S: dict) -> np.ndarray:
    closed = S["exit_i"] < C.INF
    return np.where(closed, S["R"], np.asarray([np.nan if v is None else float(v) for v in S["m2m_r"]], float))


def book_worlds(S: dict, F: dict, slots: int, fams, n_world: int, rng) -> tuple[dict, dict]:
    """Null t* per family and segment for the floor book: (restricted placebo-'top' book) - (unrestricted book), daily R."""
    from ai_trader.research.bybook import common as BB

    C.book_setup(S)
    rs = np.nan_to_num(_rsig(S))
    cd = BB.candidates(S)
    base = BB.run_book(cd, slots)["admitted"]
    grid = {sg: C.seg_days(S, sg) for sg in C.SEG_LIST}
    base_days = {sg: C.book_days(cd, base, rs, *grid[sg]) for sg in C.SEG_LIST}
    lab = F["lab"].astype(np.int64)
    e = S["entry_ms"].astype(np.int64)
    blk = (e // C.DAY - C.BS.BY_START // C.DAY) // C.BLOCK_D
    d_abs = e // C.DAY
    day = d_abs - d_abs.min()
    nd = int(day.max() + 1)
    lab_fill = C.fill_labels(F["lab_table"])
    nrow = lab_fill.shape[0]
    res = {f: {sg: {"D": [], "se": [], "t": []} for sg in C.SEG_LIST} for f in fams}
    for f in fams:
        if f.startswith("blockboot"):
            # whole-block bootstrap of the real daily difference, centred (computed here, never stored or printed uncentred)
            sc0 = C.sub_cd(cd, lab[cd["idx"]] == 2)
            b10 = BB.run_book(sc0, slots)["admitted"]
            for sg in C.SEG_LIST:
                dd0 = C.book_days(sc0, b10, rs, *grid[sg]) - base_days[sg]
                w = C.book_blockboot(dd0, rng, n_world, 1.0 if f.endswith("+") else -1.0)
                for k in ("D", "se", "t"):
                    res[f][sg][k] = list(w[k])
            continue
        for _ in range(n_world):
            if f == "replay":
                cw = BB.replay_world(S, rng)
                b0 = BB.run_book(cw, slots)["admitted"]
                keep = lab[cw["idx"]] == 2
                sc = C.sub_cd(cw, keep)
                b1 = BB.run_book(sc, slots)["admitted"]
                for sg in C.SEG_LIST:
                    dd = C.book_days(sc, b1, rs, *grid[sg]) - C.book_days(cw, b0, rs, *grid[sg])
                    st = C.book_t(dd)
                    for k in ("D", "se", "t"):
                        res[f][sg][k].append(st[k])
                continue
            if f == "perm30":
                L = C.perm_within(lab, blk, rng)
            elif f == "dayshift":
                L = C.shift_labels(lab, day, nd, int(rng.integers(C.SHIFT_MIN_D, nd - C.SHIFT_MIN_D)), rng)
            elif f == "rename":
                L = lab_fill[rng.permutation(nrow)[F["row"]], F["dg"]].astype(np.int64)
            else:
                raise ValueError(f)
            keep = L[cd["idx"]] == 2
            sc = C.sub_cd(cd, keep)
            b1 = BB.run_book(sc, slots)["admitted"]
            for sg in C.SEG_LIST:
                dd = C.book_days(sc, b1, rs, *grid[sg]) - base_days[sg]
                st = C.book_t(dd)
                for k in ("D", "se", "t"):
                    res[f][sg][k].append(st[k])
    for f in fams:
        for sg in C.SEG_LIST:
            for k in ("D", "se", "t"):
                res[f][sg][k] = np.asarray(res[f][sg][k], float)
        if f == "replay":                                         # centred at the replay mean (stored in the t file only as centred values)
            for sg in C.SEG_LIST:
                mu = np.nanmean(res[f][sg]["D"])
                res[f][sg]["D"] = res[f][sg]["D"] - mu
                res[f][sg]["t"] = res[f][sg]["D"] / res[f][sg]["se"]
    real_counts = {}
    keep = lab[cd["idx"]] == 2
    sc = C.sub_cd(cd, keep)
    b1 = BB.run_book(sc, slots)["admitted"]
    for sg in C.SEG_LIST:
        m0 = BB.seg_mask(cd, S, sg)
        lo, hi = C.SEGS[sg]
        e1 = C.BOOK_E0[sc["idx"]]
        real_counts[sg] = {"unrestricted_admitted": int((m0 & base).sum()), "floor_candidates": int(((e1 >= lo) & (e1 < hi)).sum()),
                           "floor_admitted": int(((e1 >= lo) & (e1 < hi) & b1).sum()), "days": grid[sg][1]}
    return res, real_counts


def book() -> dict:
    S, _ = _stream()
    F = _feat()
    rng = np.random.default_rng(C.SEED + 500)
    res, cnt = book_worlds(S, F, C.SLOTS, C.BOOK_FAMS, C.N_WORLD_BOOK, rng)
    out, store = {"slots": C.SLOTS, "counts": cnt}, {}
    for sg in C.SEG_LIST:
        tn = {f: res[f][sg]["t"] for f in C.BOOK_FAMS}
        thr = C.lines(tn)
        size = {f: {"false_pass": float(np.nanmean(res[f][sg]["t"] > thr["hi"])), "false_contra": float(np.nanmean(res[f][sg]["t"] < thr["lo"])),
                    "bare_t_false_pass": float(np.nanmean(res[f][sg]["t"] > 1.645)), "t_q05": float(np.nanpercentile(res[f][sg]["t"], 5)),
                    "t_q95": float(np.nanpercentile(res[f][sg]["t"], 95)), "se_median": float(np.nanmedian(res[f][sg]["se"]))} for f in C.BOOK_FAMS}
        # the ideation's rule (admission-order null alone): D above the replay's raw D q95, read on the placebo-floor families
        rq = float(np.nanpercentile(res["replay"][sg]["D"], 95))
        ide = {f: float(np.nanmean(res[f][sg]["D"] > rq)) for f in C.BOOK_FAMS if f != "replay"}
        per_day = cnt[sg]["floor_admitted"] / max(cnt[sg]["days"], 1)
        pw = {str(e): {f: C.power(res[f][sg], thr["hi"], e * per_day) for f in C.BOOK_FAMS} for e in C.BOOK_EFFECTS}
        for e in C.BOOK_EFFECTS:
            pw[str(e)]["min"] = min(pw[str(e)][f] for f in C.BOOK_FAMS)
            pw[str(e)]["min_haircut"] = C.HAIRCUT * pw[str(e)]["min"]
        out[sg] = {"lines": thr, "size": size, "ideation_rule_false_pass_vs_replay_q95": ide, "power": pw}
        store[sg] = tn
        C.log(f"[book] {sg}: counts {cnt[sg]} lines {thr} ideation {ide} power {pw}")
    arms = {}
    for k in C.SLOT_ARMS:
        r2, c2 = book_worlds(S, F, k, ("perm30", "rename"), 200, rng)
        arms[str(k)] = {"counts": c2, "lines": {sg: C.lines({f: r2[f][sg]["t"] for f in ("perm30", "rename")}) for sg in C.SEG_LIST}}
        C.log(f"[book] arm {k} slots: {arms[str(k)]}")
    out["arms"] = arms
    C.save("premise_book.json", out)
    C.save("premise_book_t.json", store)
    return out


# ============================================================================ assemble
def assemble() -> dict:
    from ai_trader.research.bystream import common as BS

    ft, rb, nl, bk = C.load("features.json"), C.load("premise_rb1.json"), C.load("premise_nulls.json"), C.load("premise_book.json")
    checks = {
        "bystream_gate": True,
        "rb1_bystream_counts": rb["bystream_ok"],
        "rb1_bybook_admitted_refused": rb["bybook_ok"],
        "rb1_dchk22_notional_by": rb["notional_ok"],
        "every_trade_has_a_tercile": all(ft["census"][s]["tercile"]["-1"] == 0 for s in C.SEG_LIST),
        "every_closed_trade_has_hedged_r": all(ft["census"][s]["hR_finite_closed"] == ft["census"][s]["closed"] for s in C.SEG_LIST),
        "no_by1h_file_missing": len(ft["missing_by1h"]) == 0,
        "liq_groups_ge_100_IS": nl["IS"]["LIQ"]["n_top"] >= 100 and nl["IS"]["LIQ"]["n_bottom"] >= 100,
        "liq_lines_calibrated": all(max(max(v["false_pass"], v["false_contra"]) for v in nl[s]["LIQ"]["size"].values()) <= 0.055 for s in C.SEG_LIST),
        "side_lines_calibrated": all(max(max(v["false_pass"], v["false_contra"]) for v in nl[s]["SIDE"]["size"].values()) <= 0.055 for s in C.SEG_LIST),
        "book_lines_calibrated": all(max(max(v["false_pass"], v["false_contra"]) for v in bk[s]["size"].values()) <= 0.055 for s in C.SEG_LIST),
        "floor_book_admits_ge_30_IS": bk["counts"]["IS"]["floor_admitted"] >= 30,
    }
    rel = ["data/research/bystream/stream.parquet", "data/research/bystream/premise.json", "data/research/specliq/features.npz",
           "data/research/bybook/res.json", "data/research/dchk22/d_speca_notional.json"]
    out = {"id": "D-SPECLIQ-P", "checks": checks, "all_pass": all(checks.values()), "n_checks": len(checks), "n_pass": sum(checks.values()),
           "registered": {"liq_lines": {s: nl[s]["LIQ"]["lines"] for s in C.SEG_LIST}, "side_lines": {s: nl[s]["SIDE"]["lines"] for s in C.SEG_LIST},
                          "book_lines": {s: bk[s]["lines"] for s in C.SEG_LIST}, "liq_fams": C.LIQ_FAMS, "side_fams": C.SIDE_FAMS, "book_fams": C.BOOK_FAMS,
                          "block_d": C.BLOCK_D, "slots": C.SLOTS, "liq_win_d": C.LIQ_WIN_D},
           "power": {"LIQ": {s: nl[s]["LIQ"]["power"] for s in C.SEG_LIST}, "SIDE": {s: nl[s]["SIDE"]["power"] for s in C.SEG_LIST},
                     "BOOK": {s: bk[s]["power"] for s in C.SEG_LIST}},
           "sha256": {r: C.sha_file(C.ROOT / r) for r in rel}, "stream_sha256": BS.load("premise.json")["stream_sha256"]}
    out["ip1"] = {"MEC-SPECA-LIQ-BY-L": nl["HO"]["LIQ"]["power"]["0.4"]["min"] < 0.5, "MEC-SPECA-SIDE-BY-L": nl["HO"]["SIDE"]["power"]["0.2"]["min"] < 0.5,
                  "OVL-SPECA-LIQBOOK-BY-L": bk["HO"]["power"]["0.5"]["min"] < 0.5}
    C.save("premise.json", out)
    C.log("[assemble]", out["n_pass"], "/", out["n_checks"], {k: v for k, v in checks.items() if not v}, out["ip1"])
    return out


if __name__ == "__main__":
    for part in sys.argv[1:] or ["features", "rb1", "nulls", "book", "assemble"]:
        {"features": features, "rb1": rb1, "nulls": nulls, "book": book, "assemble": assemble}[part]()
