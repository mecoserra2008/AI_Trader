"""TFTRAIT tests (block TFTRAIT in research/hypotheses.yaml; code frozen at the premise commit). RB-1: every test refuses to
start unless data/research/tftrait/premise.json exists with all_pass true.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name tftrait -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.tftrait.run [tailx vov sweep gap]

Every sample is after the knowledge cutoff (the premise counts no eligible llm_in_sample unit), so each id is one clean_holdout
row with an internal Part A / Part B split taken from the premise's counts.
"""

from __future__ import annotations

import sys

import numpy as np
import polars as pl

from ai_trader.research.tftrait import common as C
from ai_trader.research.tftrait import data as D
from ai_trader.research.tftrait import model as M


# ============================================================================ half tables (also used by the premise counts)
def vov_half(Dd: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """SIGAUD's half_table on the TradFi daily table (+ the session-sigma arm b_sess)."""
    g = Dd.filter(pl.col("full") & pl.col("age_d").is_not_null() & (pl.col("t") >= lo) & (pl.col("t") + C.DAY <= hi))
    g = g.with_columns((24 * pl.col("s1") ** 2).alias("s2"), (pl.col("s1") ** 2 * pl.col("fs")).alias("s2s"))
    return g.group_by("sym").agg(
        pl.len().alias("n"),
        (pl.col("rv") / pl.col("s2") + C.FLOOR).log().mean().alias("b"),
        (pl.col("rv").sum() / pl.col("s2").sum()).log().alias("b_level"),
        (pl.col("rv") / pl.col("s2s") + C.FLOOR).log().mean().alias("b_sess"),
        pl.col("qv").mean().alias("qv"),
        (0.5 * pl.col("s2").log()).mean().alias("lsig"),
        pl.col("age_d").mean().alias("age"))


def cash_table(B: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """Per symbol: us_cash valid bars in [lo, hi) and L_cash = ln(sum r^2 / sum sigma^2) (TRT-TFSESS's quantity)."""
    g = B.filter((pl.col("ev") >= lo) & (pl.col("ev") < hi) & (pl.col("sess") == 0))
    return (g.group_by("sym").agg(pl.len().alias("n_cash"), (pl.col("r2").cast(pl.Float64).sum() / pl.col("s2").cast(pl.Float64).sum()).log().alias("L_cash"))
            .with_columns(pl.col("sym").cast(pl.Utf8)))


def gap_half(B: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """Per symbol: US-open bars in [lo, hi): n_open, g = mean |z|, g_mon / n_mon (Monday opens), g_oth; L_cash, n_cash;
    lsig = mean ln sigma over the half's valid bars."""
    h = B.filter((pl.col("ev") >= lo) & (pl.col("ev") < hi)).with_columns(pl.col("sym").cast(pl.Utf8))
    h = h.with_columns(((pl.col("ev") // C.DAY + 3) % 7 == 0).alias("mon"))
    op = h.filter(pl.col("open")).group_by("sym").agg(
        pl.len().alias("n_open"), pl.col("z").abs().cast(pl.Float64).mean().alias("g"),
        pl.col("z").filter(pl.col("mon")).abs().cast(pl.Float64).mean().alias("g_mon"), pl.col("mon").sum().alias("n_mon"),
        pl.col("z").filter(~pl.col("mon")).abs().cast(pl.Float64).mean().alias("g_oth"))
    lv = h.group_by("sym").agg((0.5 * pl.col("s2").cast(pl.Float64).log()).mean().alias("lsig"))
    return op.join(cash_table(B, lo, hi), on="sym", how="left").join(lv, on="sym", how="left").with_columns(pl.col("n_cash").fill_null(0))


def _types() -> dict:
    info = pl.read_csv(C.INFO, columns=["symbol", "symbolType"], infer_schema_length=10000)
    return dict(info.iter_rows())


# ============================================================================ REP-TAILX-TF
def _zs_from_bars(B: pl.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    """data.z_sample's rule (every k-th valid bar per symbol, at most Z_CAP) on the bars table for column col."""
    ev, zz = [], []
    for (_s,), g in B.sort("sym", "ev").group_by("sym", maintain_order=True):
        n = g.height
        k = max(1, int(np.ceil(n / C.Z_CAP)))
        ev.append(g["ev"].to_numpy()[::k])
        zz.append(g[col].to_numpy().astype(float)[::k])
    return np.concatenate(ev), np.concatenate(zz)


def _tailx_eval(tab: pl.DataFrame, zev: np.ndarray, zz: np.ndarray, split: int, own: str, tgt: str, k: float, seed: int, with_rows: bool = False) -> dict:
    w = M.walk(tab, zev, zz, own=own, tgt=tgt, k=k)
    r = w["rows"]
    out = {"refits": [{kk: v for kk, v in x.items() if kk not in ("base", "full")} | ({"b": x["full"]["b"], "a_full": x["full"]["a"], "a_base": x["base"]["a"]} if x.get("scored") else {})
                      for x in w["refits"]]}
    if len(r["t"]) == 0:
        return out | {"parts": {}}
    parts = {}
    allm = np.ones(len(r["t"]), bool)
    out["pooled"] = M.part_test(r["t"], r["sym"], r["d"], seed=seed + 2) | M.describe(r, allm)
    out["pooled"]["quintile_ratio"] = M.quintile_ratio(r, allm)
    for p, m in (("A", r["t"] < split), ("B", r["t"] >= split)):
        parts[p] = M.part_test(r["t"][m], r["sym"][m], r["d"][m], seed=seed + (0 if p == "A" else 1)) | M.describe(r, m)
        parts[p]["quintile_ratio"] = M.quintile_ratio(r, m)
    out["parts"] = parts
    if with_rows:
        out["_rows"] = r
    return out


def _verdict_parts(res: dict) -> dict:
    """REP-TAILX-TF's rule: the pooled clean_holdout test passes (mean d > 0, decisive p = max(DM, cluster) < 0.05) and the
    mean d is positive in Part A and in Part B (sign condition, no test); contradicts iff the pooled one-sided 95 % upper
    bound (larger SE) is below 0; else inconclusive. Decisive p = the pooled decisive p."""
    parts, po = res.get("parts", {}), res.get("pooled")
    if not po or po.get("mean") is None or any(p not in parts or parts[p].get("mean") is None for p in ("A", "B")):
        return {"verdict": "inconclusive", "pass_": False, "contra": False, "decisive_p": None, "decisive_p_boot": None}
    signs = bool(parts["A"]["mean"] > 0 and parts["B"]["mean"] > 0)
    ok = bool(po["pass"] and signs)
    contra = bool(po["contra"])
    return {"verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "pass_": ok, "contra": contra, "sign_both_parts": signs,
            "decisive_p": po["decisive_p"], "decisive_p_boot": po["decisive_p_boot"],
            "part_verdicts": {p: ("pass" if parts[p]["pass"] else "contra" if parts[p]["contra"] else "neither") for p in ("A", "B")}}


def tailx() -> dict:
    pr = C.gate()
    split = int(pr["tailx_split_ms"])
    tab = pl.read_parquet(C.OUT / "tab_screen.parquet").filter(pl.col("removed_own") <= C.DEAD_SHARE * C.OWN_D * 24)
    z = np.load(C.OUT / "zs_screen.npz", allow_pickle=False)
    prim = _tailx_eval(tab, z["ev"], z["z"], split, "O", "N", C.K, C.SEED + 11, with_rows=True)
    rows = prim.pop("_rows")
    v = _verdict_parts(prim)
    res = {"primary": prim, "split": C.iso(split)} | v
    # the analytic and bootstrap decisive p (the registered decisive p is analytic: max of DM and cluster p in both parts)
    res["decisive_p_analytic"] = v["decisive_p"]
    arms = {}
    B = pl.read_parquet(C.OUT / "bars_screen.parquet")
    fac = D.factors_stock_etf()
    B = B.with_columns((pl.col("z").cast(pl.Float64) / pl.Series(np.sqrt(fac[B["sess"].to_numpy().astype(int)]))).alias("zs"))
    zev_s, zz_s = _zs_from_bars(B, "zs")
    a = _tailx_eval(tab, zev_s, zz_s, split, "Os", "Ns", C.K, C.SEED + 13)
    arms["session_sigma"] = a | _verdict_parts(a)
    tk = pl.read_parquet(C.OUT / "tab_kept.parquet")
    zk = np.load(C.OUT / "zs_kept.npz", allow_pickle=False)
    a = _tailx_eval(tk, zk["ev"], zk["z"], split, "O", "N", C.K, C.SEED + 15)
    arms["filler_kept"] = a | _verdict_parts(a)
    t4 = pl.read_parquet(C.OUT / "tab_4h.parquet").filter(pl.col("removed_own") <= C.DEAD_SHARE * C.OWN_D * 24)
    z4 = np.load(C.OUT / "zs_4h.npz", allow_pickle=False)
    a = _tailx_eval(t4, z4["ev"], z4["z"], split, "O", "N", C.K, C.SEED + 17)
    arms["unit_4h"] = a | _verdict_parts(a)
    a = _tailx_eval(tab, z["ev"], z["z"], split, "O3", "N3", 3.0, C.SEED + 19)
    arms["k3"] = a | _verdict_parts(a)
    ty = _types()
    st = np.array([ty.get(s) for s in rows["sym"]])
    arms["by_type"] = {}
    for typ in C.TYPES:
        arms["by_type"][typ] = {}
        for p, m in (("A", rows["t"] < split), ("B", rows["t"] >= split)):
            mm = m & (st == typ)
            arms["by_type"][typ][p] = M.part_test(rows["t"][mm], rows["sym"][mm], rows["d"][mm], seed=C.SEED + 21) if mm.sum() >= 5 else {"rows": int(mm.sum())}
    # up share of target exceedances (descriptive; H-TAILX-4 expects no asymmetry trait)
    up = {}
    for p, m in (("A", tab["t"] < split), ("B", tab["t"] >= split)):
        g = tab.filter(m)
        up[p] = {"exceed": int(g["N"].sum()), "up": int(g["Nup"].sum()), "up_share": float(g["Nup"].sum() / max(g["N"].sum(), 1))}
    arms["up_share"] = up
    res["arms"] = arms
    C.save("res_tailx.json", res)
    return res


# ============================================================================ REP-VOV-TF
def _units_check(got: list[str], frozen: list[str], name: str) -> None:
    if sorted(got) != sorted(frozen):
        raise SystemExit(f"TFTRAIT {name}: eligible symbols differ from the premise's frozen list (RB-1)")


def _trait_rule_vov(t: dict) -> dict:
    if t.get("rho") is None or not np.isfinite(t["rho"]):
        return {"verdict": "inconclusive", "pass_": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None}
    dec = max(t["p_perm"], t["boot"]["p_le_0"])
    ok = bool(t["rho"] >= C.VOV_TARGET and dec < C.LEVEL["REP-VOV-TF"])
    contra = bool(t["fisher_contra"]["ub95"] is not None and t["fisher_contra"]["ub95"] < C.CONTRA_BAR and t["boot"]["p95"] < C.CONTRA_BAR)
    return {"verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "pass_": ok, "contra": contra, "decisive_p": dec,
            "decisive_p_analytic": t["fisher"]["p_pos"]}


def vov() -> dict:
    pr = C.gate()
    sp = int(pr["vov_gap_split_ms"])
    from ai_trader.research.tftrait.premise import vov_units

    Dd = pl.read_parquet(C.OUT / "daily_screen.parquet")
    B = pl.read_parquet(C.OUT / "bars_screen.parquet")
    days = pl.read_parquet(C.OUT / "days_screen.parquet")
    j = vov_units(Dd, B, days, (C.HO_LO, sp), (sp, C.HO_HI)).sort("sym")
    _units_check(j["sym"].to_list(), pr["vov_symbols"], "REP-VOV-TF")

    def X(sfx: str, cols=("lqv", "lsig", "lage", "L_cash")) -> np.ndarray:
        m = {"lqv": np.log(j[f"qv{sfx}"].to_numpy()), "lsig": j[f"lsig{sfx}"].to_numpy(), "lage": np.log(j[f"age{sfx}"].to_numpy()), "L_cash": j[f"L_cash{sfx}"].to_numpy()}
        return np.column_stack([m[c] for c in cols])

    prim = C.halves_trait(j["b"].to_numpy(), X(""), j["b_2"].to_numpy(), X("_2"), C.VOV_TARGET, C.CONTRA_BAR, seed=C.SEED + 31)
    res = {"primary": prim, "split": C.iso(sp), "units": j["sym"].to_list()} | _trait_rule_vov(prim)
    arms = {}
    arms["level"] = C.halves_trait(j["b_level"].to_numpy(), X(""), j["b_level_2"].to_numpy(), X("_2"), C.VOV_TARGET, C.CONTRA_BAR, seed=C.SEED + 33)
    arms["session_sigma"] = C.halves_trait(j["b_sess"].to_numpy(), X(""), j["b_sess_2"].to_numpy(), X("_2"), C.VOV_TARGET, C.CONTRA_BAR, seed=C.SEED + 35)
    arms["sigaud_controls_only"] = C.halves_trait(j["b"].to_numpy(), X("", ("lqv", "lsig", "lage")), j["b_2"].to_numpy(), X("_2", ("lqv", "lsig", "lage")),
                                                  C.VOV_TARGET, C.CONTRA_BAR, seed=C.SEED + 37)
    for k in arms:
        arms[k] |= {"rule": _trait_rule_vov(arms[k])}
    ty = _types()
    st = np.array([ty.get(s) for s in j["sym"].to_list()])
    arms["by_type"] = {}
    for typ in C.TYPES:
        m = st == typ
        arms["by_type"][typ] = {"n": int(m.sum()), "partial": C.partial_halves(j["b"].to_numpy()[m], X("")[m], j["b_2"].to_numpy()[m], X("_2")[m]) if m.sum() >= 10 else None,
                                "raw": C.spearman(j["b"].to_numpy()[m], j["b_2"].to_numpy()[m]) if m.sum() >= 5 else None}
    arms["pooled"] = {"mean_b_h1": float(j["b"].mean()), "mean_b_h2": float(j["b_2"].mean()), "sd_b_h1": float(j["b"].std()), "sd_b_h2": float(j["b_2"].std()),
                      "origins_median_h1": float(j["n"].median()), "origins_median_h2": float(j["n_2"].median())}
    # cost break-even read: top-quintile half-2 b minus the pooled half-2 mean, in sigma terms (exp(b / 2) scale)
    q = np.quantile(j["b"].to_numpy(), 0.8)
    top = j["b"].to_numpy() >= q
    arms["breakeven"] = {"top_quintile_h1_by_b": int(top.sum()), "h2_mean_b_top": float(j["b_2"].to_numpy()[top].mean()), "h2_mean_b_rest": float(j["b_2"].to_numpy()[~top].mean()),
                         "sigma_scale_top_vs_rest": float(np.exp((j["b_2"].to_numpy()[top].mean() - j["b_2"].to_numpy()[~top].mean()) / 2))}
    res["arms"] = arms
    C.save("res_vov.json", res)
    return res


# ============================================================================ TRT-TFGAP
def _trait_rule_gap(t: dict) -> dict:
    if t.get("rho") is None or not np.isfinite(t["rho"]):
        return {"verdict": "inconclusive", "pass_": False, "contra": False, "decisive_p": None, "decisive_p_analytic": None}
    dec = t["boot"]["p_le_bar"]
    ok = bool(t["rho"] >= C.GAP_TARGET and dec < C.LEVEL["TRT-TFGAP"])
    contra = bool(t["fisher_contra"]["ub95"] is not None and t["fisher_contra"]["ub95"] < C.CONTRA_BAR and t["boot"]["p95"] < C.CONTRA_BAR)
    return {"verdict": "supports" if ok else "contradicts" if contra else "inconclusive", "pass_": ok, "contra": contra, "decisive_p": dec,
            "decisive_p_analytic": t["fisher_lb"]["p_le_bar"]}


def gap() -> dict:
    pr = C.gate()
    sp = int(pr["vov_gap_split_ms"])
    from ai_trader.research.tftrait.premise import gap_units

    B = pl.read_parquet(C.OUT / "bars_screen.parquet")
    days = pl.read_parquet(C.OUT / "days_screen.parquet")
    j = gap_units(B, days, (C.HO_LO, sp), (sp, C.HO_HI)).sort("sym")
    _units_check(j["sym"].to_list(), pr["gap_symbols"], "TRT-TFGAP")
    X1 = np.column_stack([j["L_cash"].to_numpy(), j["lsig"].to_numpy()])
    X2 = np.column_stack([j["L_cash_2"].to_numpy(), j["lsig_2"].to_numpy()])
    prim = C.halves_trait(j["g"].to_numpy(), X1, j["g_2"].to_numpy(), X2, C.GAP_TARGET, C.CONTRA_BAR, lb_bar=C.GAP_LB, seed=C.SEED + 41)
    res = {"primary": prim, "split": C.iso(sp), "units": j["sym"].to_list()} | _trait_rule_gap(prim)
    arms = {}
    jm = j.filter(pl.col("g_mon").is_not_null() & pl.col("g_mon_2").is_not_null() & (pl.col("n_mon") >= 5) & (pl.col("n_mon_2") >= 5))
    if jm.height >= 10:
        arms["monday_opens"] = C.halves_trait(jm["g_mon"].to_numpy(), np.column_stack([jm["L_cash"].to_numpy(), jm["lsig"].to_numpy()]), jm["g_mon_2"].to_numpy(),
                                              np.column_stack([jm["L_cash_2"].to_numpy(), jm["lsig_2"].to_numpy()]), C.GAP_TARGET, C.CONTRA_BAR, lb_bar=C.GAP_LB, seed=C.SEED + 43)
    jo = j.filter(pl.col("g_oth").is_not_null() & pl.col("g_oth_2").is_not_null())
    arms["other_opens"] = C.halves_trait(jo["g_oth"].to_numpy(), np.column_stack([jo["L_cash"].to_numpy(), jo["lsig"].to_numpy()]), jo["g_oth_2"].to_numpy(),
                                         np.column_stack([jo["L_cash_2"].to_numpy(), jo["lsig_2"].to_numpy()]), C.GAP_TARGET, C.CONTRA_BAR, lb_bar=C.GAP_LB, seed=C.SEED + 45)
    for k in list(arms):
        arms[k] |= {"rule": _trait_rule_gap(arms[k])}
    ty = _types()
    st = np.array([ty.get(s) for s in j["sym"].to_list()])
    arms["by_type"] = {typ: {"n": int((st == typ).sum()), "partial": C.partial_halves(j["g"].to_numpy()[st == typ], X1[st == typ], j["g_2"].to_numpy()[st == typ], X2[st == typ])
                             if (st == typ).sum() >= 10 else None} for typ in C.TYPES}
    # cost break-even: top quintile's half-2 open |z| against its own half-2 cash-hour mean |z| proxy (sqrt(exp(L_cash)) x sqrt(2/pi))
    q = np.quantile(j["g"].to_numpy(), 0.8)
    top = j["g"].to_numpy() >= q
    cash_abs = np.sqrt(np.exp(j["L_cash_2"].to_numpy())) * np.sqrt(2 / np.pi)
    arms["breakeven"] = {"top_quintile_h2_open_abs_z": float(j["g_2"].to_numpy()[top].mean()), "top_quintile_h2_cash_abs_z_proxy": float(cash_abs[top].mean()),
                         "excess_sigma": float(j["g_2"].to_numpy()[top].mean() - cash_abs[top].mean()), "pooled_h2_open_abs_z": float(j["g_2"].mean())}
    res["arms"] = arms
    C.save("res_gap.json", res)
    return res


# ============================================================================ REP-SWEEP-TF
def _mats(g: pl.DataFrame, units: list[str], val: pl.Expr, cnt: pl.Expr):
    ds = sorted(g["day"].unique().to_list())
    ui, di = {u: k for k, u in enumerate(units)}, {d: k for k, d in enumerate(ds)}
    agg = g.filter(pl.col("symbol").is_in(units)).group_by("symbol", "day").agg(val.cast(pl.Float64).sum().alias("s"), cnt.cast(pl.Float64).sum().alias("n"))
    S, N = np.zeros((len(units), len(ds))), np.zeros((len(units), len(ds)))
    r = np.array([ui[u] for u in agg["symbol"].to_list()], np.int64)
    c = np.array([di[d] for d in agg["day"].to_list()], np.int64)
    np.add.at(S, (r, c), agg["s"].to_numpy())
    np.add.at(N, (r, c), agg["n"].to_numpy())
    return S, N


def sweep_trait(shA, shB, Z, mats: dict, reps: int = C.N_BOOT, seed: int = C.SEED) -> dict:
    """TRT-SWEEP-SHARE's statistic with continuous controls Z (Part A mean peg cost, Part A cash-hour fill share): rho and the
    rank partial; unit and day bootstraps (Part A and Part B days resampled; shares and controls recomputed); decisive p per
    statistic = max(p_unit, p_day) of draws <= its bar (rho 0.3, partial 0); Fisher companions; permutation p of rho."""
    shA, shB, Z = np.asarray(shA, float), np.asarray(shB, float), np.asarray(Z, float)
    U = len(shA)
    rho, par = C.spearman(shA, shB), C.partial_ranks(shA, shB, Z)
    rng = np.random.default_rng(seed)
    ru, pu, rd, pd = (np.empty(reps) for _ in range(4))
    for b in range(reps):
        k = rng.integers(0, U, U)
        ru[b], pu[b] = C.spearman(shA[k], shB[k]), C.partial_ranks(shA[k], shB[k], Z[k])
    SA, NA, SB, NB, CsA, CnA, KA = mats["SA"], mats["NA"], mats["SB"], mats["NB"], mats["CsA"], mats["CnA"], mats["KA"]
    DA, DB = SA.shape[1], SB.shape[1]
    for b in range(reps):
        mA = np.bincount(rng.integers(DA, size=DA), minlength=DA).astype(float)
        mB = np.bincount(rng.integers(DB, size=DB), minlength=DB).astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            a, bb, c, ks = (SA @ mA) / (NA @ mA), (SB @ mB) / (NB @ mB), (CsA @ mA) / (CnA @ mA), (KA @ mA) / (NA @ mA)
        rd[b], pd[b] = C.spearman(a, bb), C.partial_ranks(a, bb, np.column_stack([c, ks]))
    ra, rb = C.rank(shA), C.rank(shB)
    ea, eb = (ra - ra.mean()) / ra.std(), (rb - rb.mean()) / rb.std()
    perm = np.array([float(np.mean(ea * eb[rng.permutation(U)])) for _ in range(reps)])
    out = {"n": U, "rho": rho, "partial": par, "rho_unit": C.boot_summary(ru, C.LOW_BAR), "rho_day": C.boot_summary(rd, C.LOW_BAR),
           "partial_unit": C.boot_summary(pu, 0.0), "partial_day": C.boot_summary(pd, 0.0),
           "p_perm": float((1 + np.sum(perm >= rho)) / (1 + reps)) if np.isfinite(rho) else None,
           "rho_fisher": C.fisher(rho, U, 0, C.LOW_BAR), "partial_fisher": C.fisher(par, U, Z.shape[1], 0.0)}
    out["rho_p_decisive"] = max(out["rho_unit"]["p_le_bar"], out["rho_day"]["p_le_bar"]) if out["rho_unit"]["p_le_bar"] is not None and out["rho_day"]["p_le_bar"] is not None else None
    out["partial_p_decisive"] = max(out["partial_unit"]["p_le_bar"], out["partial_day"]["p_le_bar"]) if out["partial_unit"]["p_le_bar"] is not None and out["partial_day"]["p_le_bar"] is not None else None
    pp_hi = [float(np.percentile(x[np.isfinite(x)], 95)) if np.isfinite(x).any() else np.nan for x in (pu, pd)]
    out["partial_unit"]["p95"], out["partial_day"]["p95"] = pp_hi
    out["rho_contra"] = all(out[f"rho_{w}"]["p95"] is not None and out[f"rho_{w}"]["p95"] < C.LOW_BAR for w in ("unit", "day"))
    out["partial_contra"] = all(np.isfinite(h) and h < C.PARTIAL_BAR for h in pp_hi)
    return out


def sweep_rule(t: dict) -> dict:
    h = C.holm({"rho": t["rho_p_decisive"], "partial": t["partial_p_decisive"]})
    ok_r = t["rho"] is not None and np.isfinite(t["rho"]) and t["rho"] >= C.RHO_BAR and h["rho"] is not None and h["rho"] < C.LEVEL_TRAIT
    ok_p = t["partial"] is not None and np.isfinite(t["partial"]) and t["partial"] >= C.PARTIAL_BAR and h["partial"] is not None and h["partial"] < C.LEVEL_TRAIT
    contra = bool(t["rho_contra"] or t["partial_contra"])
    fa = [t["rho_fisher"]["p_le_bar"], t["partial_fisher"]["p_le_bar"]]
    return {"verdict": "supports" if (ok_r and ok_p) else "contradicts" if contra else "inconclusive", "holm": h, "rho_ok": bool(ok_r), "partial_ok": bool(ok_p),
            "pass_": bool(ok_r and ok_p), "contra": contra, "decisive_p": max(h.values()) if all(x is not None for x in h.values()) else None,
            "decisive_p_analytic": max(fa) if all(x is not None for x in fa) else None}


def sweep() -> dict:
    pr = C.gate()
    from ai_trader.research.sweep import common as WC
    from ai_trader.research.sweep import run as WR

    T = D.peg_frame()
    if pr["sweep_split"].startswith("2026-12-03"):
        T = T.with_columns(pl.col("part").alias("p2"))
    else:
        raise SystemExit("TFTRAIT REP-SWEEP-TF: fallback split not implemented (premise used H-AS1's split)")
    units = sorted(pr["sweep_symbols"])
    fl = T.filter(pl.col("filled"))
    per = fl.group_by("symbol", "p2").agg(pl.len().alias("n"), pl.col("sw").sum().alias("s"), pl.col("cash").sum().alias("k"))
    wide = per.pivot(on="p2", index="symbol", values=["n", "s", "k"]).fill_null(0)
    got = sorted(wide.filter((pl.col("n_A") >= C.MIN_FILLS) & (pl.col("n_B") >= C.MIN_FILLS))["symbol"].to_list())
    _units_check(got, units, "REP-SWEEP-TF")
    W = wide.filter(pl.col("symbol").is_in(units)).sort("symbol")
    shA, shB = (W["s_A"] / W["n_A"]).to_numpy(), (W["s_B"] / W["n_B"]).to_numpy()
    cashA = (W["k_A"] / W["n_A"]).to_numpy()
    ca = T.filter((pl.col("p2") == "A") & pl.col("cost").is_finite() & pl.col("symbol").is_in(units)).group_by("symbol").agg(pl.col("cost").mean().alias("c")).sort("symbol")
    assert ca["symbol"].to_list() == units
    costA = ca["c"].to_numpy()
    fA, fB = fl.filter(pl.col("p2") == "A"), fl.filter(pl.col("p2") == "B")
    SA, NA = _mats(fA, units, pl.col("sw"), pl.lit(1))
    KA, _ = _mats(fA, units, pl.col("cash"), pl.lit(1))
    SB, NB = _mats(fB, units, pl.col("sw"), pl.lit(1))
    cA = T.filter((pl.col("p2") == "A") & pl.col("cost").is_finite())
    CsA, CnA = _mats(cA, units, pl.col("cost"), pl.lit(1))
    mats = {"SA": SA, "NA": NA, "SB": SB, "NB": NB, "CsA": CsA, "CnA": CnA, "KA": KA}
    # the day matrices of the cost control use their own day set; align by recomputing with the fills' Part A days
    if CsA.shape[1] != SA.shape[1]:
        dsA = sorted(fA["day"].unique().to_list())
        cA = cA.filter(pl.col("day").is_in(dsA))
        CsA, CnA = _mats(cA, units, pl.col("cost"), pl.lit(1))
        mats["CsA"], mats["CnA"] = CsA, CnA
    t = sweep_trait(shA, shB, np.column_stack([costA, cashA]), mats, seed=C.SEED + 51)
    res = {"primary": t, "units": units, "shares": {"A": shA.tolist(), "B": shB.tolist()}, "costA": costA.tolist(), "cashA": cashA.tolist()} | sweep_rule(t)
    arms = {}
    # sessions: per-symbol cash-hour and off-hour sweep shares, A vs B (>= 10 fills in the session in each part)
    for nm, cond in (("cash", pl.col("cash")), ("off", ~pl.col("cash"))):
        g = fl.filter(cond).group_by("symbol", "p2").agg(pl.len().alias("n"), pl.col("sw").mean().alias("sh"))
        w = g.filter(pl.col("n") >= 10).pivot(on="p2", index="symbol", values="sh").drop_nulls()
        arms[f"session_{nm}"] = {"n": w.height, "rho": C.spearman(w["A"].to_numpy(), w["B"].to_numpy()) if w.height >= 5 and "A" in w.columns and "B" in w.columns else None}
        k_ = {p: fl.filter(cond & (pl.col("p2") == p)) for p in ("A", "B")}
        arms[f"session_{nm}"]["pooled_share"] = {p: (float(k_[p]["sw"].mean()) if k_[p].height else None) for p in ("A", "B")}
    ty = _types()
    st = np.array([ty.get(s) for s in units])
    arms["by_type"] = {typ: {"n": int((st == typ).sum()), "rho": C.spearman(shA[st == typ], shB[st == typ]) if (st == typ).sum() >= 5 else None} for typ in C.TYPES}
    # per-symbol sweep penalty persistence (expected null, as crypto's 0.13)
    m = fl.filter(pl.col("mark60").is_finite())
    Ds = {}
    for p in ("A", "B"):
        dct = {}
        for (sym,), g in m.filter(pl.col("p2") == p).group_by(["symbol"]):
            s, h, na, no = WC.within_parts(g["mark60"].to_numpy(), g["sw"].to_numpy(), g["sd"].to_numpy())
            if na.sum() >= 10 and no.sum() >= 10 and h.sum() > 0:
                dct[str(sym)] = float(s.sum() / h.sum())
        Ds[p] = dct
    pu = sorted(set(Ds["A"]) & set(Ds["B"]))
    arms["penalty_persistence"] = {"units": len(pu), "rho": C.spearman([Ds["A"][u] for u in pu], [Ds["B"][u] for u in pu]) if len(pu) >= 5 else None}
    # OSA-SWEEP-OWN on TradFi: trailing 3-day own share vs the Part A class (stock / ETF) share
    T2 = T.with_columns(pl.when(pl.col("stype") == "ETF").then(1).otherwise(0).alias("tier")).with_columns(pl.col("p2").alias("part"))
    try:
        Ts = {p: WR.osa_table(T2, p, WC.TRAIL) for p in ("A", "B")}
        arms["osa_own3d_vs_class"] = WR._mae_parts(Ts, "own", "tier_ref", "y", C.SEED + 53)
    except Exception as e:  # noqa: BLE001  (an arm; recorded, never the verdict)
        arms["osa_own3d_vs_class"] = {"error": repr(e)}
    # cost break-even: top vs bottom tercile Part B share gap x the TradFi sweep penalty x 0.656
    q1, q2 = np.quantile(shA, [1 / 3, 2 / 3])
    arms["breakeven"] = {"B_share_top_tercile": float(shB[shA >= q2].mean()), "B_share_bottom_tercile": float(shB[shA <= q1].mean()),
                         "gap": float(shB[shA >= q2].mean() - shB[shA <= q1].mean())}
    res["arms"] = arms
    C.save("res_sweep.json", res)
    return res


TESTS = {"tailx": tailx, "vov": vov, "sweep": sweep, "gap": gap}

if __name__ == "__main__":
    for nm in (sys.argv[1:] or list(TESTS)):
        C.log("run", nm)
        r = TESTS[nm]()
        C.log(nm, r.get("verdict"), r.get("decisive_p"))
