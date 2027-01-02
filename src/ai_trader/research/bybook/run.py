"""BYBOOK run (frozen at the premise commit): the registered statistics of MEC-CLUS-JOINTSTOP-BY and MEC-REFUSED-BY on BYSTREAM's
frozen stream, read against the premise's stored nulls, plus the arms (no verdict weight).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bybook.run

Refuses to start unless bystream.common.gate() and the BYBOOK premise gate pass (RB-1). Writes data/research/bybook/res.json.
"""

from __future__ import annotations

import numpy as np

from . import common as C


def _pbar(Cw: np.ndarray, PF: dict, idx: np.ndarray, J0: np.ndarray, rng, n: int) -> float:
    dx = dn = 0.0
    for _ in range(n):
        _, s = C.same_in(C.placebo(Cw, rng, "persistent"), PF, idx)
        dx += float((J0 & s).sum())
        dn += float(s.sum())
    return dx / dn if dn > 0 else float("nan")


def mec(S: dict, rows: list, pr: dict) -> dict:
    from ai_trader.research.clusrisk import common as CR

    PF = C.pair_frame(S, rows)
    J = {h: CR.joint_stop(S["why"], S["exit_i"], PF["a"], PF["b"], h) for h in (C.WIN_H, *C.WIN_ARMS)}
    nl = C.load("premise_nulls_a.json")
    tags = __import__("json").loads((C.ROOT / "data" / "research" / "clusx" / "clusters_by1h.json").read_text(encoding="utf-8"))["meta"]["tags"]
    lab = np.asarray([tags.get(s) == "lab" for s in PF["syms"]])
    T = PF["T"][C.PART]
    cells, arms = {}, {}
    rng = np.random.default_rng(C.SEED + 700)
    for seg in C.SEGS:
        base = np.flatnonzero((PF["seg"] == seg) & PF["same"])
        el, s_real = C.same_in(T, PF, base)
        idx = base[el]
        s = s_real[el]
        J0 = J[C.WIN_H][idx]
        pbar = float(nl[seg]["pbar"])
        rho, n, x = CR.ratio(J0, s, pbar)
        ns = [np.asarray(nl[seg][m], float) for m in ("persistent", "rename", "monthly")]
        cell = CR.ratio_cell(rho, n, ns)
        cell.update({"joint_stops_same": x, "p_same": (x / n) if n else None, "pbar": pbar, "eligible": int(len(idx))})
        cells[seg] = cell
        # ---- arms (nominal; own comparators from 100 persistent relabels; no verdict weight)
        a = {}
        for h in C.WIN_ARMS:
            Jh = J[h][idx]
            pb = _pbar(T, PF, idx, Jh, rng, 100)
            r_, n_, x_ = CR.ratio(Jh, s, pb)
            a[f"win_{int(h)}h"] = {"rho": r_, "n": n_, "x": x_, "pbar": pb}
        Ta = PF["T"][C.PART_ARM]
        ela, sa = C.same_in(Ta, PF, base)
        ia = base[ela]
        Ja = J[C.WIN_H][ia]
        pba = _pbar(Ta, PF, ia, Ja, rng, 100)
        r_, n_, x_ = CR.ratio(Ja, sa[ela], pba)
        a["all_partition"] = {"rho": r_, "n": n_, "x": x_, "pbar": pba}
        wl = (lab[PF["as"][ia]] | lab[PF["bs"][ia]])
        r_, n_, x_ = CR.ratio(Ja, sa[ela] & wl, pba)
        a["all_with_labelled_coin"] = {"rho": r_, "n": n_, "x": x_, "pbar_all": pba}
        ob = np.flatnonzero((PF["seg"] == seg) & ~PF["same"])
        elo, so = C.same_in(T, PF, ob)
        Jo = J[C.WIN_H][ob[elo]]
        a["opposite_direction"] = {"same_cluster_pairs": int(so[elo].sum()), "joint_stops": int((Jo & so[elo]).sum()),
                                   "p": float((Jo & so[elo]).sum() / max(int(so[elo].sum()), 1)), "ratio_to_pbar": float((Jo & so[elo]).sum() / max(int(so[elo].sum()), 1) / pbar)}
        q = PF["qq"][base]
        bbp = PF["ok"][base] & PF["BB"][q, PF["as"][base]] & PF["BB"][q, PF["bs"][base]]
        Jb = J[C.WIN_H][base][bbp]
        a["btc_beta_pairs"] = {"n": int(bbp.sum()), "joint_stops": int(Jb.sum()), "p": float(Jb.mean()) if len(Jb) else None,
                               "ratio_to_pbar": float(Jb.mean() / pbar) if len(Jb) else None,
                               "p_eligible_all": float(J0.mean()) if len(J0) else None}
        days = C.pair_day_arr(S, PF)[idx]
        top = np.unique(days[J0 & s], return_counts=True)
        o = np.argsort(-top[1])[:5]
        a["top_joint_stop_days"] = [[C.iso(int(top[0][i]) * C.DAY)[:10], int(top[1][i])] for i in o]
        a["share_joint_stops_top5_days"] = float(top[1][o].sum() / max(int((J0 & s).sum()), 1))
        arms[seg] = a
        C.log(f"[mec] {seg}: rho {rho} n {n} x {x} pbar {pbar:.4f} hi {cell['hi']:.3f} lo {cell['lo']:.3f} pass {cell['pass']} contra {cell['contra']}")
    v = C.seg_verdicts(cells)
    return {"cells": cells, "verdicts": v, "arms": arms, "decisive_p": cells["IS"].get("p_hi"), "p_contra": cells["IS"].get("p_lo")}


def _book_full_since(cd: dict, slots: int) -> tuple[np.ndarray, np.ndarray]:
    """edge20.book.run_book's rule (no class cap) re-traced to record, for each slot-refused candidate, how long the book had been
    full (hours since the open count last reached `slots`)."""
    n = len(cd["sym"])
    adm = np.zeros(n, bool)
    full_h = np.full(n, np.nan)
    op: list[tuple[int, str]] = []
    since = None
    for i in range(n):
        t = int(cd["entry_ms"][i])
        op = [x for x in op if x[0] > t]
        if len(op) < slots:
            since = None
        else:
            full_h[i] = (t - since) / C.H1
            continue
        adm[i] = True
        op.append((int(cd["exit_ms"][i]), cd["sym"][i]))
        if len(op) >= slots:
            since = t
    return adm, full_h


def _class_table(rows: list, syms: list[str]) -> list[dict]:
    """Arm: a same-bet cap on CLUSX's frozen by1h 'all' clusters, btc_beta fail-closed (coins not in the partition count as
    btc_beta), as edge20.book.Classes does for bn1h."""
    out = []
    for r in rows:
        bb = set(r["btc_beta"])
        m = (r["parts"].get(C.PART_ARM) or {}).get("members", {})
        size: dict[str, int] = {}
        for g in m.values():
            size[g] = size.get(g, 0) + 1
        row = {}
        for s in syms:
            if s in bb or s not in m:
                row[s] = frozenset({"btc_beta"})
            elif size[m[s]] > 1:
                row[s] = frozenset({f"clus:{m[s]}"})
            else:
                row[s] = frozenset()
        out.append(row)
    return out


def refused(S: dict, rows: list, pr: dict) -> dict:
    cd = C.candidates(S)
    bk = C.run_book(cd, C.SLOTS)
    A, F = bk["admitted"], bk["why"] == 1
    R = cd["R"]
    nl = C.load("premise_nulls_b.json")
    cells, arms = {}, {}
    for seg in C.SEGS:
        m = C.seg_mask(cd, S, seg)
        blk = C.blocks(S, cd, seg)
        st = C.diff_stat(R, m & F, m & A, blk)
        tp = np.asarray(nl[seg]["perm_D"], float) / np.asarray(nl[seg]["perm_se"], float)
        rD = np.asarray(nl[seg]["replay_D"], float)
        tr = (rD - np.nanmean(rD)) / np.asarray(nl[seg]["replay_se"], float)
        lines = pr["registered"]["refused_t_lines"][seg]
        cells[seg] = C.ni_cell(st, lines["hi_t"], lines["lo_t"], [tp, tr])
        fin = np.isfinite(R)
        cells[seg].update({"median_R_F": float(np.median(R[m & F & fin])), "median_R_A": float(np.median(R[m & A & fin])),
                           "share_pos_F": float(np.mean(R[m & F & fin] > 0)), "share_pos_A": float(np.mean(R[m & A & fin] > 0)),
                           "replay_mean_D": float(np.nanmean(rD)), "replay_q05_q95_D": [float(np.nanpercentile(rD, 5)), float(np.nanpercentile(rD, 95))]})
        C.log(f"[refused] {seg}: {cells[seg]}")
    # ---- arms (nominal; no verdict weight)
    for k in C.SLOT_ARMS:
        b2 = C.run_book(cd, k)
        arms[f"slots_{k}"] = {seg: {kk: vv for kk, vv in C.diff_stat(R, C.seg_mask(cd, S, seg) & (b2["why"] == 1), C.seg_mask(cd, S, seg) & b2["admitted"],
                                                                       C.blocks(S, cd, seg)).items()} for seg in C.SEGS}
    adm2, full_h = _book_full_since(cd, C.SLOTS)
    arms["retrace_equals_run_book"] = bool(np.array_equal(adm2, A))
    for seg in C.SEGS:
        m = C.seg_mask(cd, S, seg)
        fin = np.isfinite(R)
        early = m & F & fin & (full_h < C.FULL_SPLIT_H)
        late = m & F & fin & (full_h >= C.FULL_SPLIT_H)
        arms.setdefault("full_split", {})[seg] = {"refused_full_lt_24h": {"n": int(early.sum()), "mean": float(R[early].mean()) if early.any() else None},
                                                  "refused_full_ge_24h": {"n": int(late.sum()), "mean": float(R[late].mean()) if late.any() else None},
                                                  "admitted": {"n": int((m & A & fin).sum()), "mean": float(R[m & A & fin].mean())}}
    from ai_trader.research.clusx import frozen as FZ  # noqa: F401  (rows already loaded; kept explicit for the reader)

    syms = sorted(set(S["symbol"].tolist()))
    org = np.asarray([int(r["origin_ms"]) for r in rows], np.int64)
    oidx = np.searchsorted(org, cd["entry_ms"], side="right") - 1
    tab = _class_table(rows, syms)
    pre = oidx < 0
    oidx = np.maximum(oidx, 0)
    b3 = C.run_book(cd, C.SLOTS, tab, oidx)
    arms["cluster_cap_book"] = {seg: {**C.diff_stat(R, C.seg_mask(cd, S, seg) & (b3["why"] == 1), C.seg_mask(cd, S, seg) & b3["admitted"], C.blocks(S, cd, seg)),
                                      "refused_by_clause": int((C.seg_mask(cd, S, seg) & (b3["why"] == 2)).sum())} for seg in C.SEGS}
    arms["cluster_cap_entries_before_first_origin"] = int(pre.sum())
    v = C.seg_verdicts(cells)
    return {"cells": cells, "verdicts": v, "arms": arms, "decisive_p": cells["IS"].get("p_ni"), "p_contra": cells["IS"].get("p_contra")}


def main() -> dict:
    from ai_trader.research.bystream import common as BS
    from ai_trader.research.clusx import frozen as FZ

    pr = C.gate()
    S = BS.read_stream()
    rows = FZ._rows("by1h")
    out = {"MEC-CLUS-JOINTSTOP-BY": mec(S, rows, pr), "MEC-REFUSED-BY": refused(S, rows, pr), "stream_sha256": pr["stream_sha256"]}
    C.save("res.json", out)
    C.log({k: v["verdicts"] for k, v in out.items() if isinstance(v, dict) and "verdicts" in v})
    return out


if __name__ == "__main__":
    main()
