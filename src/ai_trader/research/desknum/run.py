"""DESKNUM tests (block DESKNUM in research/hypotheses.yaml; frozen at the premise commit). RB-1: refuses to start unless
data/research/desknum/premise.json exists with every check passed.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.run [band fund]

band  AUD-XSREL-4H: printed band rows (fresh lines) against the realised relative 4h return over [W0, W0 + 4 h] with the
      printed line's basket; the registered two-part rule; arms (no verdict weight)
fund  AUD-FPRED-SNAP: printed predicted vs last settled rate against the next settlement on informative rows; the
      registered two-part rule; arms (no verdict weight)
"""

from __future__ import annotations

import json
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import premise as PR


# ======================================================================================================= AUD-XSREL-4H
def _miss(rel: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(rel), ((rel < lo) | (rel > hi)).astype(float), np.nan)


def _parts(y, part, day, seed: int, parts=("A", "B"), n_boot: int = C.N_BOOT) -> dict:
    out = {}
    for j, p in enumerate(parts):
        sel = part == p
        out[p] = C.share_interval(y[sel], day[sel], n_boot=n_boot, seed=seed + j)
    return out


def widen_factor(rel, lo, hi) -> float | None:
    """k such that the band c +- k h (c = centre, h = half-width) misses 20 % of the rows (descriptive)."""
    ok = np.isfinite(rel)
    if not ok.any():
        return None
    c, h = 0.5 * (lo + hi), 0.5 * (hi - lo)
    return float(np.quantile(np.abs(rel[ok] - c[ok]) / h[ok], 0.80))


def band() -> dict:
    C.gate()
    D0 = PR.band_design().filter(pl.col("part").is_not_null())
    L = pl.read_parquet(C.OUT / "lines.parquet")
    D0 = D0.join(L.select("v3_id", "v3_line_as_of", "sym", "S", "raw_lo", "raw_hi"), on=["v3_id", "v3_line_as_of", "sym"], how="left")
    R = pl.read_parquet(C.OUT / "snap_rows.parquet")
    desk_crypto = sorted(R.filter(pl.col("basket") == "crypto_ew")["sym"].unique().to_list())
    syms = sorted(set(L["sym"].unique().to_list()) | set(D0["sym"].unique().to_list()) | set(desk_crypto))
    Cm, syms, T0 = DA.lake_close_matrix(syms, C.SNAP_LO - 8 * C.H1, C.SNAP_CUT + 5 * C.H1)
    ix = {s: j for j, s in enumerate(syms)}
    M = PR.members(D0, L, syms)
    sidx = np.array([ix[s] for s in D0["sym"].to_list()])
    W0, S = D0["W0"].to_numpy().astype(np.int64), D0["S"].to_numpy().astype(np.int64)
    lo, hi = D0["lo"].to_numpy(), D0["hi"].to_numpy()
    part, day, stale = D0["part"].to_numpy(), D0["day"].to_numpy(), D0["stale"].to_numpy()
    rel = DA.rel4(Cm, T0, W0, sidx, M)
    rel_own = DA.rel4(Cm, T0, S, sidx, M)
    y = _miss(rel, lo, hi)
    fresh = ~stale
    prim = _parts(np.where(fresh, y, np.nan), part, day, C.SEED + 10)
    rules = {p: C.band_part_rule(prim[p]) for p in "AB"}
    verdict = C.two_part_verdict(rules["A"], rules["B"])
    out = {"primary": {p: prim[p] | {"pass": rules[p][0], "fail": rules[p][1]} for p in "AB"}, "verdict": verdict,
           "part_labels": {p: ("supports" if rules[p][0] else "contradicts" if rules[p][1] else "inconclusive") for p in "AB"}}
    arms: dict = {}
    # lower / upper tails
    arms["lower_tail_miss"] = {p: float(np.nanmean(np.where(fresh & (part == p) & np.isfinite(rel), (rel < lo).astype(float), np.nan))) for p in "AB"}
    arms["upper_tail_miss"] = {p: float(np.nanmean(np.where(fresh & (part == p) & np.isfinite(rel), (rel > hi).astype(float), np.nan))) for p in "AB"}
    # own window [S, S + 4h]; unique (line, token); 4h origins only (SIGAUD's arms)
    y_own = _miss(rel_own, lo, hi)
    arms["own_window"] = _parts(np.where(fresh, y_own, np.nan), part, day, C.SEED + 20)
    key = D0.select("v3_id", "sym").with_row_index("k")
    first = key.group_by("v3_id", "sym").agg(pl.col("k").min())["k"].to_numpy()
    uniq = np.zeros(D0.height, bool)
    uniq[first] = True
    arms["own_window_unique_lines"] = _parts(np.where(fresh & uniq, y_own, np.nan), part, day, C.SEED + 30)
    orig4 = (S // C.H1) % 4 == 0
    arms["own_window_unique_4h_origins"] = _parts(np.where(fresh & uniq & orig4, y_own, np.nan), part, day, C.SEED + 40)
    # stale rows as printed (bands were printed for stale lines before DESKFIX-8, 2026-12-29 20:43)
    arms["stale_as_printed"] = _parts(np.where(stale, y, np.nan), part, day, C.SEED + 50)
    # raw q10-q90 band of the same line
    arms["raw_q10_q90"] = _parts(np.where(fresh, _miss(rel, D0["raw_lo"].to_numpy(), D0["raw_hi"].to_numpy()), np.nan), part, day, C.SEED + 60)
    # desk basket: the slot's crypto_ew tokens (xs.json rs_bp convention) with lake closes
    slot_m: dict[str, list[int]] = {}
    for sl, s, b in R.select("slot", "sym", "basket").iter_rows():
        if b == "crypto_ew" and s in ix:
            slot_m.setdefault(sl, []).append(ix[s])
    Md = np.zeros_like(M)
    for k, sl in enumerate(D0["slot"].to_list()):
        Md[k, slot_m.get(sl, [])] = True
    rel_d = DA.rel4(Cm, T0, W0, sidx, Md)
    arms["desk_basket"] = _parts(np.where(fresh, _miss(rel_d, lo, hi), np.nan), part, day, C.SEED + 70)
    arms["desk_basket_tokens_with_closes"] = PR._q(Md.sum(1), (0.1, 0.5, 0.9))
    arms["desk_crypto_tokens_in_lake"] = int(sum(s in ix and np.isfinite(Cm[:, ix[s]]).any() for s in desk_crypto))
    arms["desk_crypto_tokens"] = len(desk_crypto)
    # line age buckets (fresh rows)
    age = D0["v3_age_min"].to_numpy()
    arms["by_line_age"] = {}
    for nm, (a, b) in {"le35": (0, 35), "35_65": (35, 65), "65_120": (65, 120.0001)}.items():
        m = fresh & (age > a) & (age <= b) if a else fresh & (age <= b)
        arms["by_line_age"][nm] = {p: {"n": int(np.isfinite(y[m & (part == p)]).sum()), "m": float(np.nanmean(y[m & (part == p)])) if np.isfinite(y[m & (part == p)]).any() else None}
                                   for p in "AB"}
    # ideation parts (A = 3 snapshot days)
    ipart = D0["ipart"].to_numpy()
    arms["ideation_parts"] = _parts(np.where(fresh, y, np.nan), ipart, day, C.SEED + 80)
    # pooled, per coin, widening factor
    arms["pooled"] = C.share_interval(np.where(fresh, y, np.nan), day, seed=C.SEED + 90)
    arms["per_coin"] = {}
    for s in sorted(set(D0["sym"].to_list())):
        m = fresh & (D0["sym"] == s).to_numpy()
        if np.isfinite(y[m]).sum() >= 50:
            arms["per_coin"][s] = {"n": int(np.isfinite(y[m]).sum()), "m": float(np.nanmean(y[m]))}
    arms["widening_factor"] = {p: widen_factor(rel[fresh & (part == p)], lo[fresh & (part == p)], hi[fresh & (part == p)]) for p in "AB"}
    arms["widening_factor"]["pooled"] = widen_factor(rel[fresh], lo[fresh], hi[fresh])
    arms["widening_factor_desk_basket"] = widen_factor(rel_d[fresh], lo[fresh], hi[fresh])
    arms["scored_rows_fresh"] = {p: int(np.isfinite(y[fresh & (part == p)]).sum()) for p in "AB"}
    out["arms"] = arms
    pl.DataFrame({"slot": D0["slot"], "sym": D0["sym"], "part": D0["part"], "W0": W0, "S": S, "lo": lo, "hi": hi, "rel": rel, "rel_own": rel_own,
                  "rel_desk": rel_d, "stale": stale}).write_parquet(C.guard(C.OUT / "band_rows.parquet"))
    C.save("res_band.json", out)
    return out


# ======================================================================================================= AUD-FPRED-SNAP
def fund() -> dict:
    C.gate()
    R = PR.fund_design()
    fs = DA.funding_series(sorted(R["sym"].unique().to_list()))
    J = DA.funding_join(R, fs)
    J = J.filter((pl.col("f_status") == "ok") & pl.col("f_pred").is_not_null() & pl.col("f_last").is_not_null() & pl.col("part").is_not_null())
    use = J.filter(pl.col("last_adjacent") & pl.col("f_next").is_not_null())
    pred, last, nxt = use["f_pred"].to_numpy(), use["f_last"].to_numpy(), use["f_next"].to_numpy()
    sym, part = use["sym"].to_numpy(), use["part"].to_numpy()
    ep, el = np.abs(pred - nxt), np.abs(last - nxt)
    inf = PR.informative(pred, last, nxt)
    out = {"rows": int(len(pred)), "informative": int(inf.sum()), "triple_ties": int((~inf).sum()), "primary": {}}
    rules = {}
    for j, p in enumerate("AB"):
        sel = inf & (part == p)
        r = C.fund_interval(ep[sel], el[sel], sym[sel], seed=C.SEED + 20 + j)
        rules[p] = C.fund_part_rule(r)
        out["primary"][p] = r | {"pass": rules[p][0], "fail": rules[p][1], "rows_all": int((part == p).sum())}
    out["verdict"] = C.two_part_verdict(rules["A"], rules["B"])
    out["part_labels"] = {p: ("supports" if rules[p][0] else "contradicts" if rules[p][1] else "inconclusive") for p in "AB"}
    out["decisive_p"] = max(out["primary"][p].get("p_ge1", 1.0) for p in "AB")      # bootstrap share of R* >= 1, worse part
    arms: dict = {}

    def arm(mask, seed, n_boot=500):
        res = {}
        for j, p in enumerate("AB"):
            sel = mask & (part == p)
            res[p] = {k: v for k, v in C.fund_interval(ep[sel], el[sel], sym[sel], n_boot=n_boot, seed=seed + j).items()
                      if k in ("n", "symbols", "R", "lb90", "ub90", "mae_ratio", "win_share", "median_e_pred_bp", "median_e_last_bp", "share_e_last_zero")}
        return res

    arms["all_rows_incl_triple_ties"] = arm(np.ones(len(pred), bool), C.SEED + 100)
    htn = (use["f_next_ts"] - use["as_of"]).to_numpy() / C.H1
    arms["hours_to_next"] = {nm: arm(inf & (htn > a) & (htn <= b), C.SEED + 110 + 2 * k)
                             for k, (nm, (a, b)) in enumerate({"le1": (0, 1), "1_4": (1, 4), "gt4": (4, 99)}.items())}
    ivh = use["f_ivh"].to_numpy()
    arms["interval"] = {f"{int(v)}h": arm(inf & (ivh == v), C.SEED + 130 + int(v)) for v in (1.0, 4.0, 8.0)}
    # the last slot before each settlement / the first slot of each interval (one row per symbol-settlement)
    U = use.with_row_index("k").with_columns(pl.Series("inf", inf))
    lastk = U.group_by("sym", "f_next_ts").agg(pl.col("k").sort_by("as_of").last())["k"].to_numpy()
    firstk = U.group_by("sym", "f_next_ts").agg(pl.col("k").sort_by("as_of").first())["k"].to_numpy()
    ml, mf = np.zeros(len(pred), bool), np.zeros(len(pred), bool)
    ml[lastk], mf[firstk] = True, True
    arms["last_slot_before_settlement"] = arm(inf & ml, C.SEED + 150)
    arms["first_slot_of_interval"] = arm(inf & mf, C.SEED + 160)
    arms["share_pred_closer_strict_all_rows"] = {p: float(np.mean(ep[(part == p) & (ep != el)] < el[(part == p) & (ep != el)])) for p in "AB"}
    arms["share_rows_last_eq_next"] = {p: float(np.mean(el[part == p] <= 1e-12)) for p in "AB"}
    arms["share_rows_pred_eq_next"] = {p: float(np.mean(ep[part == p] <= 1e-12)) for p in "AB"}
    out["arms"] = arms
    C.save("res_fund.json", out)
    return out


STEPS = {"band": band, "fund": fund}

if __name__ == "__main__":
    for s in sys.argv[1:] or list(STEPS):
        C.log("run", s)
        r = STEPS[s]()
        C.log(s, json.dumps({k: r[k] for k in ("verdict", "part_labels") if k in r}))
