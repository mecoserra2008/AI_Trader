"""DESKNUM premise D-DESKNUM-P (frozen at its commit; run before the registration). Counts, mechanics, reproductions and
null simulations only: no printed band is compared with a realised relative return in the snapshot period, and no
printed predicted or last funding rate is compared with a realised next settlement in the snapshot period.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.desknum.premise [a b c d e f]

a  extract: every slot's xs.json (one at a time) -> slots.parquet / snap_rows.parquet; the printed v3 lines -> lines.parquet
b  D-XSREL-FIELD: slots, coins and rows carrying rel_4h_aci80_bp per part, line ages, printed band = journal band, window
   alignment (slot hour vs the line's forecast hour), overlap of consecutive 4h windows, lake coverage of the basket, the
   ACI update rule (xs_v3 / nn.OnlineACI / spec.aci)
c  funding field: slots carrying ann_pct_predicted, intervals, printed last = allperp's rate at last_ts, last adjacent to
   next, next settlement available per part (presence only), pred == last ties; the pre-snapshot tie structure of
   consecutive settlements (2026-10-01 .. 11-14)
d  RB-1: AUDIT3's 24h relative q10-q90 miss (0.297 / 0.240) from the frozen audit3 code on its own windows
e  PS-1(d) band null: the real AUD-XSREL-4H design (slots, tokens, baskets, days) shifted back 7 .. 46 weeks (windows
   before the snapshots), a band calibrated on average (+- k x trailing 168 h sd of the 1h relative return x 2) and
   deliberately narrow / wide bands; the registered rule's support / contradict rates and the design effect
f  PS-1(d) funding null: pre-snapshot settlement pairs with the real slot weighting; copy (pred = last), uninformative
   (pred = last + the real pred - last noise), partially informative and oracle predictors; the registered rule's rates
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import polars as pl

from . import common as C
from . import data as DA

WEEKS = tuple(range(7, 47))          # placebo shifts (weeks back): every shifted window ends before 2026-11-14
NULL_LO = C.ms(2025, 12, 1)


def _q(x, qs=(0.1, 0.5, 0.9)) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {}
    return {f"q{int(100 * q)}": float(np.quantile(x, q)) for q in qs} | {"min": float(x.min()), "max": float(x.max()), "n": int(len(x))}


# ======================================================================================================== a
def step_a() -> dict:
    ex = DA.extract()
    S = pl.read_parquet(C.OUT / "slots.parquet")
    keys = {(i, a) for i, a in S.select("v3_id", "v3_line_as_of").iter_rows() if i and a}
    L = DA.v3_lines(keys)
    L.write_parquet(C.guard(C.OUT / "lines.parquet"))
    out = ex | {"line_rows": L.height, "lines": int(L["v3_id"].n_unique()) if L.height else 0, "line_keys_wanted": len(keys),
                "line_keys_found": int(L.select("v3_id", "v3_line_as_of").unique().height) if L.height else 0}
    out["checks"] = {"slots_read": ex["slots"] > 800, "no_unreadable": not ex["unreadable"],
                     "every_printed_line_found": out["line_keys_found"] == len(keys)}
    C.save("premise_a.json", out)
    return out


# ======================================================================================================== design
def band_design() -> pl.DataFrame:
    """Registered AUD-XSREL-4H rows: slot in a part, the slot's v3 line not stale (age <= 120 min), the token printing a
    two-sided band; W0 = the slot's as_of floored to the hour; basket = the printed line's present tokens."""
    S = pl.read_parquet(C.OUT / "slots.parquet")
    R = pl.read_parquet(C.OUT / "snap_rows.parquet")
    R = R.join(S.select("slot", "v3_id", "v3_line_as_of", "v3_age_min", "v3_stale"), on="slot", how="left")
    R = R.filter(pl.col("lo").is_not_null() & pl.col("hi").is_not_null() & (pl.col("as_of") >= C.SNAP_LO) & (pl.col("as_of") < C.SNAP_CUT))
    R = R.with_columns(pl.Series("part", [C.part_of(t) for t in R["as_of"].to_list()], dtype=pl.Utf8),
                       pl.Series("ipart", [C.part_of(t, C.IDEATION_PARTS) for t in R["as_of"].to_list()], dtype=pl.Utf8),
                       (pl.col("as_of") - pl.col("as_of") % C.H1).alias("W0"), (pl.col("as_of") // C.DAY).alias("day"),
                       (pl.col("v3_age_min") > C.STALE_MIN).alias("stale"))
    return R


def members(R: pl.DataFrame, L: pl.DataFrame, syms: list[str]) -> np.ndarray:
    """rows x syms bool: the printed line's present tokens."""
    ix = {s: j for j, s in enumerate(syms)}
    pres: dict[tuple, list[int]] = {}
    for i, a, s in L.filter(pl.col("present")).select("v3_id", "v3_line_as_of", "sym").iter_rows():
        if s in ix:
            pres.setdefault((i, a), []).append(ix[s])
    M = np.zeros((R.height, len(syms)), bool)
    for k, (i, a) in enumerate(R.select("v3_id", "v3_line_as_of").iter_rows()):
        M[k, pres.get((i, a), [])] = True
    return M


# ======================================================================================================== b
def step_b() -> dict:
    S = pl.read_parquet(C.OUT / "slots.parquet")
    R = pl.read_parquet(C.OUT / "snap_rows.parquet")
    L = pl.read_parquet(C.OUT / "lines.parquet")
    out: dict = {}
    Su = S.filter((pl.col("as_of") >= C.SNAP_LO) & (pl.col("as_of") < C.SNAP_CUT))
    out["slots_total_on_disk"] = S.height
    out["slots_after_cut"] = int((S["as_of"] >= C.SNAP_CUT).sum())
    out["slots_used_window"] = Su.height
    days = sorted({int(t // C.DAY) for t in Su["as_of"].to_list()})
    out["snapshot_days"] = [C.iso(d * C.DAY)[:10] for d in days]
    out["slots_per_day"] = {C.iso(d * C.DAY)[:10]: int((Su["as_of"] // C.DAY == d).sum()) for d in days}
    for nm, parts in (("ideation_parts", C.IDEATION_PARTS), ("registered_parts", C.PARTS)):
        out[nm] = {}
        for p, (a, b) in parts.items():
            g = Su.filter((pl.col("as_of") >= a) & (pl.col("as_of") < b))
            out[nm][p] = {"from": C.iso(a), "to": C.iso(b), "slots": g.height, "days": int((g["as_of"] // C.DAY).n_unique()) if g.height else 0,
                          "slots_with_v3": int(g["v3_id"].is_not_null().sum()), "stale_slots": int((g["v3_age_min"] > C.STALE_MIN).sum()),
                          "line_age_min": _q(g["v3_age_min"].to_numpy(), (0.1, 0.5, 0.9, 0.99))}
    D = band_design()
    for p in ("A", "B"):
        g = D.filter(pl.col("part") == p)
        out["registered_parts"][p] |= {"band_rows_all": g.height, "band_rows_fresh": int((~g["stale"]).sum()), "band_rows_stale": int(g["stale"].sum()),
                                       "coins_with_band": int(g["sym"].n_unique()), "slots_with_band": int(g["slot"].n_unique()),
                                       "distinct_4h_windows_fresh": int(g.filter(~pl.col("stale")).select("sym", "W0").unique().height),
                                       "distinct_lines_fresh": int(g.filter(~pl.col("stale"))["v3_id"].n_unique())}
    out["band_coins"] = sorted(D["sym"].unique().to_list())
    out["rows_band_by_tok_stale_flag"] = {str(k): int(v) for k, v in D.group_by("tok_stale").len().iter_rows()}
    # printed band = journal band (aci_bp rounded to 0 dp, as desk.xs.v3_context prints it)
    J = D.join(L.select("v3_id", "v3_line_as_of", "sym", "j_lo", "j_hi", "S", "present"), on=["v3_id", "v3_line_as_of", "sym"], how="left")
    eq = (J["j_lo"].round(0) == J["lo"]) & (J["j_hi"].round(0) == J["hi"])
    out["printed_equals_journal"] = {"rows": J.height, "equal": int(eq.fill_null(False).sum()), "journal_missing": int(J["j_lo"].is_null().sum()),
                                     "token_absent_on_line": int((~J["present"].fill_null(False)).sum())}
    # age printed = as_of - line as_of
    Sa = S.filter(pl.col("v3_line_as_of").is_not_null())
    dif = (Sa["as_of"] - Sa["v3_line_as_of"]) / C.MIN - Sa["v3_age_min"]
    out["age_consistent"] = {"slots": Sa.height, "abs_diff_le_5_min": int((dif.abs() <= 5).sum()), "diff_min": _q(dif.to_numpy(), (0.01, 0.5, 0.99)),
                             "note": "the desk measures the line's age to its lake time t_lake, a few minutes before xs.json's as_of; the "
                                     "printed age (and stale flag) is used as printed"}
    # window alignment: W0 (slot hour) - S (line's forecast hour)
    Jf = J.filter(~pl.col("stale"))
    sh = ((Jf["W0"] - Jf["S"]) // C.H1).to_numpy()
    out["W0_minus_S_hours_fresh"] = {str(int(k)): int(v) for k, v in zip(*np.unique(sh, return_counts=True), strict=True)}
    out["band_width_bp"] = _q((Jf["hi"] - Jf["lo"]).to_numpy())
    out["band_center_bp"] = _q((0.5 * (Jf["hi"] + Jf["lo"])).to_numpy())
    # overlap of consecutive 4h windows: rows per distinct (sym, W0), and per realised hour
    per_win = Jf.group_by("sym", "W0").len()["len"].to_numpy()
    out["overlap"] = {"rows_per_distinct_window": _q(per_win, (0.5, 0.9)), "mean_rows_per_window": float(per_win.mean()),
                      "windows_sharing_hours": "each 4h window overlaps the windows starting 1, 2 and 3 h later by 3, 2 and 1 hours; two slots "
                                               "per hour usually print the same line, so one realised hour enters up to 8 rows of a token",
                      "rows_per_token_day": _q(Jf.group_by("sym", "day").len()["len"].to_numpy(), (0.5, 0.9))}
    # lake coverage of baskets (presence of both closes only; no band compared)
    syms = sorted(set(L["sym"].unique().to_list()) | set(D["sym"].unique().to_list()))
    Cm, syms, T0 = DA.lake_close_matrix(syms, C.SNAP_LO - 4 * C.H1, C.SNAP_CUT + 5 * C.H1)
    ix = {s: j for j, s in enumerate(syms)}
    out["lake_symbols_with_closes"] = int(np.isfinite(Cm).any(0).sum())
    out["lake_symbols_missing"] = [s for s in syms if not np.isfinite(Cm[:, ix[s]]).any()]
    M = members(Jf, L, syms)
    k0 = ((Jf["W0"].to_numpy() - T0) // C.H1).astype(int)
    both = np.isfinite(Cm[k0]) & np.isfinite(Cm[np.minimum(k0 + 4, Cm.shape[0] - 1)])
    sidx = np.array([ix[s] for s in Jf["sym"].to_list()])
    out["basket_tokens_with_both_closes"] = _q((both & M).sum(1), (0.1, 0.5))
    out["rows_scorable_fresh"] = {p: int((((both & M).sum(1) >= C.MIN_BASKET) & both[np.arange(len(sidx)), sidx]
                                          & (Jf["part"] == p).to_numpy()).sum()) for p in ("A", "B")}
    out["band_coin_outside_line_basket"] = int((~M[np.arange(len(sidx)), sidx]).sum())
    spec = json.loads((C.ROOT / "data" / "models" / "xs_v3" / "frozen" / "spec.json").read_text(encoding="utf-8"))
    out["aci_rule"] = {"level": spec["aci"]["level"], "gamma": spec["aci"]["gamma"], "window": spec["aci"]["window"],
                       "update": "nn.OnlineACI (Gibbs-Candes): band = [q10 - Q, q90 + Q] in standardised units (x scale_bp = sqrt(4) x the "
                                 "line's 1h sigma x 1e4), Q = the ceil((m + 1)(1 - alpha_t))-th smallest of the last <= 500 conformity scores "
                                 "max(q10 - y, y - q90); after a resolved origin alpha_t += 0.005 (0.20 - miss); updated only at the "
                                 "non-overlapping 4h origins (00, 04, .. UTC) once their window closed (xs_v3.aci_update), so a line issued "
                                 "between origins reuses the last state; basket = equal-weight mean of the line's present tokens with both "
                                 "closes (xs_v3.relative_realised, min 5)"}
    out["checks"] = {"printed_equals_journal_all": out["printed_equals_journal"]["equal"] == out["printed_equals_journal"]["rows"],
                     "age_consistent_within_5_min_99pct": out["age_consistent"]["abs_diff_le_5_min"] >= 0.99 * out["age_consistent"]["slots"],
                     "registered_parts_have_min_days": all(out["registered_parts"][p]["days"] >= C.MIN_DAYS for p in "AB"),
                     "band_coins_in_lake": not [s for s in out["band_coins"] if s in out["lake_symbols_missing"]],
                     "scorable_rows_each_part": all(v > 1000 for v in out["rows_scorable_fresh"].values())}
    C.save("premise_b.json", out)
    return out


# ======================================================================================================== c
def fund_design() -> pl.DataFrame:
    R = pl.read_parquet(C.OUT / "snap_rows.parquet")
    R = R.filter((pl.col("as_of") >= C.SNAP_LO) & (pl.col("as_of") < C.SNAP_CUT))
    return R.with_columns(pl.Series("part", [C.part_of(t) for t in R["as_of"].to_list()], dtype=pl.Utf8), (pl.col("as_of") // C.DAY).alias("day"))


def step_c() -> dict:
    R = fund_design()
    syms = sorted(R["sym"].unique().to_list())
    fs = DA.funding_series(syms)
    J = DA.funding_join(R, fs)
    out = {"rows": J.height, "symbols": len(syms), "symbols_in_allperp": len(fs),
           "slots_with_any_predicted": int(J.filter(pl.col("f_ann_pred").is_not_null())["slot"].n_unique()),
           "slots": int(J["slot"].n_unique()), "status": {str(k): int(v) for k, v in J.group_by("f_status").len().iter_rows()},
           "interval_h": {str(k): int(v) for k, v in J.group_by("f_ivh").len().sort("f_ivh").iter_rows()}}
    ok = J.filter((pl.col("f_status") == "ok") & pl.col("f_pred").is_not_null() & pl.col("f_last").is_not_null())
    out["rows_ok"] = ok.height
    out["printed_last_equals_allperp"] = {"rows_with_file_last": int(ok["f_file_last"].is_not_null().sum()),
                                          "equal_1e-12": int(((ok["f_file_last"] - ok["f_last"]).abs() <= 1e-12).sum())}
    out["last_adjacent"] = int(ok["last_adjacent"].sum())
    out["next_after_fund_end"] = int((ok["f_next_ts"] > C.FUND_END).sum())
    out["pred_equals_last"] = int(((ok["f_pred"] - ok["f_last"]).abs() <= 1e-12).sum())
    out["pred_minus_last_bp"] = _q(((ok["f_pred"] - ok["f_last"]) * 1e4).to_numpy(), (0.05, 0.25, 0.5, 0.75, 0.95))
    out["hours_to_next"] = _q(((ok["f_next_ts"] - ok["as_of"]) / C.H1).to_numpy(), (0.1, 0.5, 0.9))
    use = ok.filter(pl.col("last_adjacent") & pl.col("f_next").is_not_null())
    out["parts"] = {}
    for p in ("A", "B"):
        g = use.filter(pl.col("part") == p)
        out["parts"][p] = {"rows_registered": g.height, "symbols": int(g["sym"].n_unique()), "settlements": int(g.select("sym", "f_next_ts").unique().height),
                           "slots": int(g["slot"].n_unique()), "pred_equals_last": int(((g["f_pred"] - g["f_last"]).abs() <= 1e-12).sum())}
    # pre-snapshot settlements: consecutive pairs (tie structure; no snapshot-period value used)
    pairs = pre_pairs(fs, syms)
    out["pre_pairs"] = {"pairs": len(pairs["sym"]), "symbols": int(len(set(pairs["sym"]))),
                        "share_last_eq_next": float(np.mean(np.abs(pairs["next"] - pairs["last"]) <= 1e-12)),
                        "interval_h": {str(k): int(v) for k, v in zip(*np.unique(pairs["ivh"], return_counts=True), strict=True)}}
    out["checks"] = {"predicted_in_most_slots": out["slots_with_any_predicted"] >= 0.95 * out["slots"],
                     "printed_last_equals_allperp_99pct": out["printed_last_equals_allperp"]["equal_1e-12"] >= 0.99 * out["printed_last_equals_allperp"]["rows_with_file_last"],
                     "symbols_each_part": all(out["parts"][p]["symbols"] >= C.MIN_SYMS for p in "AB")}
    C.save("premise_c.json", out)
    np.savez_compressed(C.guard(C.OUT / "pre_pairs.npz"), **{k: np.asarray(v) for k, v in pairs.items()})
    # real pred - last noise per symbol (known at the slot; no outcome) for the funding null
    dl = ok.select("sym", ((pl.col("f_pred") - pl.col("f_last"))).alias("d"))
    dl.write_parquet(C.guard(C.OUT / "pred_minus_last.parquet"))
    return out


def pre_pairs(fs: dict[str, dict[int, float]], syms: list[str]) -> dict:
    out = {"sym": [], "ts": [], "last": [], "next": [], "ivh": []}
    for s in syms:
        d = fs.get(s)
        if not d:
            continue
        ks = np.array(sorted(k for k in d if C.PRE[0] - 2 * C.DAY <= k < C.PRE[1]), np.int64)
        for a, b in zip(ks[:-1], ks[1:], strict=True):
            if b < C.PRE[0]:
                continue
            out["sym"].append(s)
            out["ts"].append(int(b))
            out["last"].append(d[int(a)])
            out["next"].append(d[int(b)])
            out["ivh"].append(float((b - a) / C.H1))
    return {k: np.asarray(v) for k, v in out.items()}


# ======================================================================================================== d
def step_d() -> dict:
    """RB-1: AUDIT3's 24h relative miss from its frozen code and inputs, against its stored output and its report."""
    import polars as pl  # noqa: F811

    from ai_trader.research.audit3 import common as AC
    from ai_trader.research.audit3 import stats as AST
    from ai_trader.research.audit3 import xsv4 as XV

    lines = XV.first_lines()
    toks = XV.tokens_of(lines)
    cc = XV.cache_closes(toks, AC.XS_A[0], AC.XS_END)
    T = XV.panel(lines, cc)
    T = T.with_columns(pl.Series("part", XV.part_of(T["S"].to_numpy())))
    stored = json.loads((AC.OUT / "res_xsv4.json").read_text(encoding="utf-8"))
    old_panel = pl.read_parquet(AC.OUT / "xs_token_lines.parquet")      # AUDIT3's own scored panel (its windows)
    its = old_panel.filter(pl.col("rel24_miss").is_not_null()).select("id", "sym")
    published = {"A": (0.297, 0.235, 0.355), "B": (0.240, 0.195, 0.287)}
    out = {"parts": {}}
    ok = True
    for k, part in enumerate(("A", "B")):
        s0 = AC.SEED + 100 * k
        P_all = T.filter((pl.col("part") == part) & pl.col("pinned") & pl.col("origin24") & pl.col("rel24_miss").is_not_null())
        P = P_all.join(its, on=["id", "sym"], how="semi")
        extra = P_all.join(its, on=["id", "sym"], how="anti")
        r_all = AST.share_arm(P_all["rel24_miss"].to_numpy(), P_all["day"].to_numpy(), 0.20, seed=s0 + 5)
        r = AST.share_arm(P["rel24_miss"].to_numpy(), P["day"].to_numpy(), 0.20, seed=s0 + 5)
        st = stored["parts"][part]["rel24_q10_q90_miss_origins"]
        eq_st = all(abs(r[x] - st[x]) <= 1e-9 for x in ("e", "lb95", "ub95"))
        pub = published[part]
        eq_pub = abs(round(r["e"], 3) - pub[0]) < 1e-9 and abs(round(r["lb95"], 3) - pub[1]) < 1e-9 and abs(round(r["ub95"], 3) - pub[2]) < 1e-9
        ok &= eq_st and eq_pub
        out["parts"][part] = {"e": r["e"], "lb95": r["lb95"], "ub95": r["ub95"], "n": r["n"], "days": r["days"], "origins": int(P["id"].n_unique()),
                              "today_all_windows": {"e": r_all["e"], "lb95": r_all["lb95"], "ub95": r_all["ub95"], "n": r_all["n"]},
                              "windows_not_in_audit3": [list(x) for x in extra.select("id", "sym", "rel24_miss").rows()],
                              "note": "AUDIT3's windows = token-windows its stored panel scored; extra windows today come from 1h closes the "
                                      "shadow loop's kline cache gained after AUDIT3 ran (catch-up), not from code",
                              "stored": {x: st[x] for x in ("e", "lb95", "ub95")}, "equal_stored_1e-9": eq_st, "equal_published_3dp": eq_pub}
    out["checks"] = {"rb1_audit3_rel24": bool(ok)}
    C.save("premise_d.json", out)
    return out


# ======================================================================================================== e
def rel1_sd(Cm: np.ndarray, win: int = 168) -> np.ndarray:
    """Trailing sd (bp) of each token's 1h log return minus the all-token mean, over the `win` hours ending at close k
    (rows k - win + 1 .. k); NaN with fewer than win / 2 finite values."""
    with np.errstate(invalid="ignore", divide="ignore"):
        L1 = np.log(Cm[1:] / Cm[:-1])
    mu = np.nanmean(np.where(np.isfinite(L1), L1, np.nan), axis=1, keepdims=True)
    R1 = 1e4 * (L1 - mu)
    R1 = np.vstack([np.full((1, Cm.shape[1]), np.nan), R1])
    f = np.isfinite(R1)
    x = np.where(f, R1, 0.0)
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, 0)])
    cs2 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x * x, 0)])
    cn = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(f, 0)])
    K = Cm.shape[0]
    out = np.full(Cm.shape, np.nan)
    for k in range(win, K):
        n = cn[k + 1] - cn[k + 1 - win]
        s = cs[k + 1] - cs[k + 1 - win]
        s2 = cs2[k + 1] - cs2[k + 1 - win]
        with np.errstate(invalid="ignore", divide="ignore"):
            v = (s2 - s * s / n) / (n - 1)
        out[k] = np.where(n >= win / 2, np.sqrt(np.maximum(v, 0)), np.nan)
    return out


def step_e() -> dict:
    D = band_design().filter(~pl.col("stale") & pl.col("part").is_not_null())
    L = pl.read_parquet(C.OUT / "lines.parquet")
    syms = sorted(set(L["sym"].unique().to_list()) | set(D["sym"].unique().to_list()))
    Cm, syms, T0 = DA.lake_close_matrix(syms, NULL_LO, C.PRE[1])
    ix = {s: j for j, s in enumerate(syms)}
    M = members(D, L, syms)
    sidx = np.array([ix[s] for s in D["sym"].to_list()])
    W0 = D["W0"].to_numpy().astype(np.int64)
    part = D["part"].to_numpy()
    day = D["day"].to_numpy()
    SD = rel1_sd(Cm)
    Z = {}
    for w in WEEKS:
        st = W0 - w * 7 * C.DAY
        r = DA.rel4(Cm, T0, st, sidx, M)
        k0 = (st - T0) // C.H1
        ok = (k0 >= 0) & (k0 < SD.shape[0])
        sd = np.full(len(st), np.nan)
        sd[ok] = SD[k0[ok], sidx[ok]]
        Z[w] = r / (2.0 * sd)                     # sqrt(4) x the 1h sd
    allz = np.abs(np.concatenate([z[np.isfinite(z)] for z in Z.values()]))
    k_cal = float(np.quantile(allz, 0.80))
    f_true = {"0.15": float(np.quantile(allz, 0.85)) / k_cal, "0.18": float(np.quantile(allz, 0.82)) / k_cal, "0.20": 1.0,
              "0.22": float(np.quantile(allz, 0.78)) / k_cal, "0.25": float(np.quantile(allz, 0.75)) / k_cal,
              "x0.8": 0.8, "x1.25": 1.25}
    res: dict = {}
    deffs = {p: [] for p in "AB"}
    for name, f in f_true.items():
        agg = {"supports": 0, "contradicts": 0, "inconclusive": 0, "A_pass": 0, "B_pass": 0, "A_fail": 0, "B_fail": 0, "m": {"A": [], "B": []},
               "width": {"A": [], "B": []}}
        for w, z in Z.items():
            y = np.where(np.isfinite(z), (np.abs(z) > k_cal * f).astype(float), np.nan)
            pr = {}
            for j, p in enumerate("AB"):
                sel = part == p
                r = C.share_interval(y[sel], day[sel], n_boot=C.N_BOOT_SIM, seed=C.SEED + 1000 + 10 * w + j)
                pr[p] = C.band_part_rule(r)
                agg[f"{p}_pass"] += pr[p][0]
                agg[f"{p}_fail"] += pr[p][1]
                agg["m"][p].append(r["m"])
                agg["width"][p].append(r["ub90"] - r["lb90"])
                if name == "0.20" and r.get("deff"):
                    deffs[p].append(r["deff"])
            agg[C.two_part_verdict(pr["A"], pr["B"])] += 1
        n = len(Z)
        res[name] = {"factor": f, "rate_supports": agg["supports"] / n, "rate_contradicts": agg["contradicts"] / n,
                     "rate_inconclusive": agg["inconclusive"] / n, "A_pass": agg["A_pass"] / n, "B_pass": agg["B_pass"] / n,
                     "A_fail": agg["A_fail"] / n, "B_fail": agg["B_fail"] / n,
                     "mean_miss": {p: float(np.mean(agg["m"][p])) for p in "AB"}, "sd_miss": {p: float(np.std(agg["m"][p])) for p in "AB"},
                     "mean_ci_width": {p: float(np.mean(agg["width"][p])) for p in "AB"}}
    # IP-1 later-read proxy: a part of 44 snapshot days = 4 placebo shifts concatenated (distinct day labels), 200 draws
    rng = np.random.default_rng(C.SEED + 2000)
    later = {}
    for name in ("0.15", "0.18", "0.20", "0.22", "0.25", "x0.8"):
        f = f_true[name]
        cnt = {"supports": 0, "contradicts": 0, "inconclusive": 0}
        widths = []
        for dr in range(200):
            pr = {}
            for j, p in enumerate("AB"):
                ws = rng.choice(list(Z), size=4, replace=False)
                sel = part == p
                ys, ds = [], []
                for w in ws:
                    z = Z[w][sel]
                    ys.append(np.where(np.isfinite(z), (np.abs(z) > k_cal * f).astype(float), np.nan))
                    ds.append(day[sel] - int(w) * 7)
                r = C.share_interval(np.concatenate(ys), np.concatenate(ds), n_boot=C.N_BOOT_SIM, seed=C.SEED + 5000 + 2 * dr + j)
                widths.append(r["ub90"] - r["lb90"])
                pr[p] = C.band_part_rule(r)
            cnt[C.two_part_verdict(pr["A"], pr["B"])] += 1
        later[name] = {k: v / 200 for k, v in cnt.items()} | {"mean_ci_width": float(np.mean(widths))}
    out = {"weeks": list(WEEKS), "k_cal": k_cal, "rows": {p: int((part == p).sum()) for p in "AB"}, "later_proxy_44_days_per_part": later,
           "finite_rows_per_shift": {p: float(np.mean([np.isfinite(z[part == p]).sum() for z in Z.values()])) for p in "AB"},
           "deff_calibrated": {p: _q(deffs[p], (0.5,)) for p in "AB"}, "by_true_miss": res,
           "power_at_0.18": res["0.18"]["rate_supports"], "power_at_0.20": res["0.20"]["rate_supports"],
           "false_contradict_calibrated": res["0.20"]["rate_contradicts"], "detect_x0.8": res["x0.8"]["rate_contradicts"]}
    out["checks"] = {"false_contradict_calibrated_le_0.10": out["false_contradict_calibrated"] <= 0.10,
                     "narrow_detected_more_than_calibrated": res["x0.8"]["rate_contradicts"] > out["false_contradict_calibrated"],
                     "calibrated_mean_miss_near_0.20": all(abs(res["0.20"]["mean_miss"][p] - 0.20) < 0.03 for p in "AB")}
    C.save("premise_e.json", out)
    return out


# ======================================================================================================== f
def sim_fund_rows(pairs: dict, dl: dict[str, np.ndarray], dpool: np.ndarray, rng, kind: str, w: float = 0.0, per_interval: int = 4) -> dict:
    """One simulated design: each pre-snapshot pair (last -> next) enters min(per_interval, 2 x interval_h) rows (slots);
    each row's predictor by kind: copy (last), noise (last + d; the null: independent of next), partial (last + w (next - last)
    + (1 - w) d on rows whose settlement moved, last elsewhere; the mechanistic alternative), oracle (next);
    d drawn from the real printed pred - last of the symbol (pooled if the symbol has < 20 rows)."""
    sym, last, nxt, ivh = pairs["sym"], pairs["last"], pairs["next"], pairs["ivh"]
    reps = np.minimum(per_interval, np.maximum(1, (2 * ivh).astype(int)))
    ii = np.repeat(np.arange(len(sym)), reps)
    s, la, nx = sym[ii], last[ii], nxt[ii]
    d = np.empty(len(ii))
    for u in np.unique(s):
        m = s == u
        src = dl.get(u)
        src = src if src is not None and len(src) >= 20 else dpool
        d[m] = rng.choice(src, size=int(m.sum()))
    if kind == "copy":
        pred = la.copy()
    elif kind == "noise":
        pred = la + d
    elif kind == "partial":
        # mechanistic alternative: the predicted rate is the running premium average, so it sits on the last print when the
        # settlement does not move (baseline / clamp) and moves a share w toward the next settlement with noise otherwise
        pred = la + (np.abs(nx - la) > 1e-12) * (w * (nx - la) + (1 - w) * d)
    else:
        pred = nx.copy()
    return {"sym": s, "ts": pairs["ts"][ii], "pred": pred, "last": la, "next": nx}


def informative(pred, last, nxt) -> np.ndarray:
    return ~((np.abs(pred - last) <= 1e-12) & (np.abs(last - nxt) <= 1e-12))


def step_f(n_sim: int = 40) -> dict:
    z = np.load(C.OUT / "pre_pairs.npz", allow_pickle=False)
    pairs = {k: z[k] for k in z.files}
    dlf = pl.read_parquet(C.OUT / "pred_minus_last.parquet")
    dl = {s: g["d"].to_numpy() for (s,), g in dlf.group_by("sym")}
    dpool = dlf["d"].to_numpy()
    mid = int(np.median(pairs["ts"]))
    kinds = [("copy", 0.0), ("noise", 0.0), ("partial", 0.3), ("partial", 0.5), ("partial", 0.7), ("oracle", 0.0)]
    res = {}
    for kind, w in kinds:
        agg = {"supports": 0, "contradicts": 0, "inconclusive": 0, "R": {"A": [], "B": []}}
        for i in range(n_sim):
            rng = np.random.default_rng(C.SEED + 3000 + 97 * i + int(10 * w))
            X = sim_fund_rows(pairs, dl, dpool, rng, kind, w)
            pr = {}
            for j, (p, sel) in enumerate((("A", X["ts"] < mid), ("B", X["ts"] >= mid))):
                inf = sel & informative(X["pred"], X["last"], X["next"])
                r = C.fund_interval(np.abs(X["pred"][inf] - X["next"][inf]), np.abs(X["last"][inf] - X["next"][inf]), X["sym"][inf],
                                    n_boot=200, seed=C.SEED + 4000 + i + j)
                pr[p] = C.fund_part_rule(r)
                agg["R"][p].append(r["R"])
            agg[C.two_part_verdict(pr["A"], pr["B"])] += 1
        res[f"{kind}" + (f"_w{w}" if kind == "partial" else "")] = {
            "rate_supports": agg["supports"] / n_sim, "rate_contradicts": agg["contradicts"] / n_sim, "rate_inconclusive": agg["inconclusive"] / n_sim,
            "median_R": {p: float(np.median([x for x in agg["R"][p] if x is not None])) for p in "AB"}}
    out = {"n_sim": n_sim, "pairs": int(len(pairs["sym"])), "split_ts": C.iso(mid), "by_predictor": res,
           "false_support_copy": res["copy"]["rate_supports"], "false_support_noise": res["noise"]["rate_supports"],
           "power_partial_w0.5": res["partial_w0.5"]["rate_supports"], "power_oracle": res["oracle"]["rate_supports"]}
    out["checks"] = {"false_support_copy_le_0.05": out["false_support_copy"] <= 0.05, "false_support_noise_le_0.05": out["false_support_noise"] <= 0.05,
                     "oracle_supports": out["power_oracle"] >= 0.95}
    C.save("premise_f.json", out)
    return out


# ======================================================================================================== all
def summarise() -> dict:
    checks, have = {}, []
    for k in "abcdef":
        if C.exists(f"premise_{k}.json"):
            have.append(k)
            for n, v in C.load(f"premise_{k}.json").get("checks", {}).items():
                checks[f"{k}.{n}"] = bool(v)
    out = {"steps": have, "checks": checks, "all_pass": len(have) == 6 and all(checks.values())}
    C.save("premise.json", out)
    return out


STEPS = {"a": step_a, "b": step_b, "c": step_c, "d": step_d, "e": step_e, "f": step_f}

if __name__ == "__main__":
    for s in sys.argv[1:] or list("abcdef"):
        C.log("premise step", s)
        r = STEPS[s]()
        C.log(s, json.dumps(r.get("checks", {})))
    C.log("summary", json.dumps(summarise()))
    _ = math
