"""D-V11SIG-P (V11SIG premise; descriptive; committed alone before registration and before any outcome of the two ids: no response
per unit of the real forecast in any IS / HO cell, no D, no shape fit and no ML score on the real forecast-target pairing).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name v11sig --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.v11sig.premise build nulls ml assemble

build: RB-1 (V11U's OFFICIAL IS Sharpe 0.566; the official stream's sha256[:16]; V11 net Sharpe 0.379 and realised vol 12.6 % on
  2010-26H1; V11HRP's and V11VT's stored V11 streams equal; V11VT's VR5 0.966 from its frozen code), the feature checks (SIGNAL
  rebuilt from the engine's TS part and this module's xsn; TS_trend's normalisation rebuilt from the three speed components), the
  weekly panel (data/research/v11sig/panel.npz), its point-in-time checks, and D-V11SIG-P's counts (market-weeks per |SIGNAL| bin,
  class and cell; the capped share; forecasts only, no target is aggregated); VIF among the speed components (features only).
nulls: MEC-V11-RESPCURVE's premise families on the real panel's forecasts and targets with the pairing destroyed or planted:
  shifted-signal worlds (each market's forecast circularly shifted >= 52 own valid weeks), common-shift worlds (all markets
  shifted by one lag >= 52 weeks: keeps the forecasts' cross-market alignment; premise fix), forecast-shuffle-within-market worlds,
  sign-randomised worlds (one sign per 13-week block for all markets), planted-linear worlds (a common-shift world plus B0 x S');
  raw and centred on each family's median; lines = widest q05 / q95; held-out false rates of the registered rule; a week-block
  bootstrap-only rule's false rate (the naive single family); planted saturating worlds (tanh10, cap10, sign at B0, 2 B0, 4 B0)
  for power (with the fixed lines and with a per-world week-block bootstrap line on a subsample).
ml: OSA-V11-RESPML's whole-pipeline nulls (family choice included) on shifted-signal worlds (features shifted jointly) and
  planted-linear worlds (a common-shift world plus B0 x S'); lines = widest q05 / q95 of dMSE per cell.
assemble: premise.json (checks, lines, rates, power; all_pass).
"""

from __future__ import annotations

import hashlib
import sys
import time

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F

from . import common as C

N_W = 1000
N_PLANT = 300
N_BOOT_SUB = 200
N_SUB = 60
N_ML = 16
KINDS = ("tanh10", "cap10", "sign")
MULTS = (1.0, 2.0, 4.0)


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    pre, M, SIG = C.base()
    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    o = F.simulate(pre, M, SIGNAL=SIG)
    off = o["net"]
    from ai_trader.research.v11u import common as VC
    from ai_trader.research.v11vt import common as VT

    st = VC.stats(off)
    x10 = off.loc[C.IS0:C.IS1]
    res["rb1"] = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "official_sha16": sha16(off),
                  "v11_IS2010_sharpe": float(x10.mean() / x10.std(ddof=1) * C.SQ), "v11_IS2010_vol": float(x10.std(ddof=1) * np.sqrt(252)),
                  "v11vt_VR5_IS": VT.vr_series(x10), "panel_end": str(pre.dates[-1].date())}
    ck["rb1_v11u_is_0.566"] = abs(st["IS"]["sharpe"] - C.RB1_IS_SHARPE) < 0.0005
    ck["rb1_sha16"] = res["rb1"]["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(res["rb1"]["v11_IS2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.6"] = abs(res["rb1"]["v11_IS2010_vol"] - C.RB1_V11_VOL) < 0.0005
    ck["rb1_v11vt_vr5_0.966"] = abs(res["rb1"]["v11vt_VR5_IS"] - C.RB1_VR5) < 0.0005
    for prog in ("v11hrp", "v11vt"):
        hp = C.ROOT / "data" / "research" / prog / "streams.parquet"
        if hp.is_file():
            df = pd.read_parquet(hp)
            col = "v11" if "v11" in df.columns else df.columns[0]
            j = pd.concat([off, df[col]], axis=1, join="inner")
            res["rb1"][f"{prog}_stream_col"] = str(col)
            res["rb1"][f"{prog}_stream_max_abs_diff"] = float((j.iloc[:, 0] - j.iloc[:, 1]).abs().max())
            ck[f"rb1_{prog}_stream_equal"] = res["rb1"][f"{prog}_stream_max_abs_diff"] < 1e-12 and len(j) == len(df)
    # ---------------------------------------------------------------- feature checks
    E = F.E
    xs = C.xs_component(pre, M)
    mx = 0.0
    for k in range(len(pre.names)):
        r = pre.rows[k]
        trend = np.clip(0.5 * pre.tsn[k] + 0.5 * xs[k], -E.SIGNAL_CAP, E.SIGNAL_CAP)
        sm = np.clip(E.ewm_alpha_noadjust_nan(E.normalise_signal(trend), 0.5), -E.SIGNAL_CAP, E.SIGNAL_CAP)
        a, b = sm, SIG[r, k]
        both = np.isfinite(a) & np.isfinite(b)
        mx = max(mx, float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0)
        if (np.isfinite(a) != np.isfinite(b)).any():
            mx = max(mx, 1e9)
    res["features"] = {"signal_rebuild_max_abs_diff": mx}
    ck["signal_rebuilt_from_tsn_xsn"] = mx < 1e-9
    mt = 0.0
    for k in range(0, len(pre.names), 9):
        p = pre.contc[pre.rows[k], k]
        ds = [E.ewm_mean_noadjust(p, 2.0 / (a + 1)) - E.ewm_mean_noadjust(p, 2.0 / (b + 1)) for a, b in E.EWMAC_PAIRS]
        t = E.normalise_signal(sum(ds) / 3.0, cap=None)
        both = np.isfinite(t) & np.isfinite(pre.tsn[k])
        mt = max(mt, float(np.abs(t[both] - pre.tsn[k][both]).max()))
    res["features"]["tsn_rebuild_max_abs_diff"] = mt
    ck["tsn_rebuilt_from_speeds"] = mt < 1e-9
    # ---------------------------------------------------------------- the weekly panel
    P = C.build_panel(pre, M, SIG)
    # point in time: forecasts read at rows <= t_w; the target's first bar after t_w (recomputed here independently)
    viol = 0
    rw = P["rw"]
    for k in range(len(pre.names)):
        r = pre.rows[k]
        w = np.flatnonzero(np.isfinite(P["Z"][:, k]))
        if not len(w):
            continue
        first = np.searchsorted(r, rw[w], side="right")
        viol += int((r[np.minimum(first, len(r) - 1)] <= rw[w]).sum())
    ck["targets_start_after_forecast"] = viol == 0
    # features read at rows <= t_w: the vol percentile uses strictly earlier weeks (construction); SIGNAL is the engine's
    C.save_panel(P)
    cells = C.week_cells(P["d"], P["e"])
    res["panel"] = {"weeks": int(len(P["d"])), "first_week": str(P["d"][0].date()), "last_week": str(P["d"][-1].date()),
                    "weeks_per_cell": {c: int(m.sum()) for c, m in cells.items()}}
    # ---------------------------------------------------------------- D-V11SIG-P counts (forecasts only)
    A = np.abs(P["S"])
    okz = np.isfinite(P["S"]) & np.isfinite(P["Z"])
    classes = sorted(set(P["cls"]))
    cnt = {}
    for c in (*C.CELLS, "PRE"):
        m = okz & cells[c][:, None]
        row = {"n": int(m.sum()), "bins": {}, "capped": int((m & (A >= 20.0 - 1e-9)).sum()), "by_class": {}}
        for b in range(4):
            sel = m & (A >= C.EDGES[b]) & (A < C.EDGES[b + 1])
            row["bins"][C.BIN_NAMES[b]] = {"n": int(sel.sum()), "mean_abs_S": float(A[sel].mean()) if sel.any() else None,
                                           "weeks_with_any": int(sel.any(axis=1).sum())}
        row["capped_share"] = row["capped"] / max(row["n"], 1)
        for cl in classes:
            kc = P["cls"] == cl
            mk = m & kc[None, :]
            row["by_class"][str(cl)] = {C.BIN_NAMES[b]: int((mk & (A >= C.EDGES[b]) & (A < C.EDGES[b + 1])).sum()) for b in range(4)}
        cnt[c] = row
    res["counts"] = cnt
    top = okz & (A >= 15.0)
    yrs = pd.Series(top[cells["IS"]].sum(axis=1), index=P["d"][cells["IS"]]).groupby(lambda d: d.year).sum()
    res["top_bin_by_year_IS"] = {int(k): int(v) for k, v in yrs.items()}
    nn = P["N"][okz & cells["IS"][:, None]]
    res["target_sessions_IS"] = {str(k): int(v) for k, v in zip(*np.unique(nn, return_counts=True))}
    res["z4_rows_IS"] = int((np.isfinite(P["S"]) & np.isfinite(P["Z4"]) & cells["IS"][:, None]).sum())
    # ---------------------------------------------------------------- VIF among the speed components (features only)
    ok = okz & cells["IS"][:, None] & np.isfinite(P["SP"]).all(axis=2)
    X = P["SP"][ok]
    Cm = np.corrcoef(X.T)
    vif = np.diag(np.linalg.inv(Cm))
    res["vif_speeds_IS"] = {"corr": Cm, "vif": vif, "with_xsn_vif": np.diag(np.linalg.inv(np.corrcoef(np.column_stack([X, P["XSN"][ok]]).T)))}
    res["elapsed_s"] = round(time.time() - t0)
    C.save("premise_build.json", res)
    C.log("build", res["checks"], res["elapsed_s"])
    C.log("rb1", res["rb1"])
    C.log("counts IS", cnt["IS"]["bins"], "capped", cnt["IS"]["capped_share"])
    return res


# ============================================================================ nulls (MEC-V11-RESPCURVE)
def _dc(S, Z, cells):
    return np.array([C.d_stat(S, Z, cells[c]) for c in C.CELLS])


def nulls() -> dict:
    t0 = time.time()
    P = C.load_panel()
    S, Z = P["S"], P["Z"]
    cells = C.week_cells(P["d"], P["e"])
    vix = C.valid_idx(S, Z)
    rng = np.random.default_rng(C.SEED)
    fam = {"shift": [], "shift_common": [], "shuffle": [], "sign": [], "plant_lin": []}
    for i in range(N_W):
        Ss = C.shift_world(S, vix, rng)
        fam["shift"].append(_dc(Ss, Z, cells))
        fam["shift_common"].append(_dc(C.shift_common(S, rng), Z, cells))
        fam["shuffle"].append(_dc(C.shuffle_world(S, vix, rng), Z, cells))
        fam["sign"].append(_dc(S, C.sign_world(Z, rng), cells))
        Sp = C.shift_common(S, rng)
        fam["plant_lin"].append(_dc(Sp, Z + C.g_plant(Sp, "linear", C.B0), cells))
    fam = {k: np.array(v) for k, v in fam.items()}
    sets = {}
    for k, v in fam.items():
        sets[f"{k}_raw"] = v
        sets[f"{k}_cen"] = v - np.nanmedian(v, axis=0)
    lines = {c: {"lo": min(C.q(v[:, j], 0.05) for v in sets.values()), "hi": max(C.q(v[:, j], 0.95) for v in sets.values()),
                 "per_set": {s: {"q05": C.q(v[:, j], 0.05), "q50": C.q(v[:, j], 0.5), "q95": C.q(v[:, j], 0.95)} for s, v in sets.items()}}
             for j, c in enumerate(C.CELLS)}
    # held-out false rates of the registered rule (lines from the other families, raw and centred)
    rates = {}
    for k, v in fam.items():
        oth = {s: a for s, a in sets.items() if not s.startswith(k)}
        ln = {c: {"lo": min(C.q(a[:, j], 0.05) for a in oth.values()), "hi": max(C.q(a[:, j], 0.95) for a in oth.values())} for j, c in enumerate(C.CELLS)}
        vs = [C.verdict_curve(dict(zip(C.CELLS, row)), ln) for row in v]
        rates[k] = {"IS_supports": float(np.mean([x["llm_in_sample"] == "supports" for x in vs])),
                    "IS_contradicts": float(np.mean([x["llm_in_sample"] == "contradicts" for x in vs])),
                    "HO_contradicts": float(np.mean([x["clean_holdout"] == "contradicts" for x in vs])),
                    "pooled_only_below_lo": float(np.mean(v[:, 0] < ln["IS"]["lo"]))}
    # the naive single family: a week-block bootstrap-only line (centred) on planted-linear worlds
    naive = []
    for i in range(N_SUB):
        Sp = C.shift_common(S, rng)
        Zp = Z + C.g_plant(Sp, "linear", C.B0)
        d0 = C.d_stat(Sp, Zp, cells["IS"])
        bt = C.boot_weeks(Sp, Zp, cells["IS"], N_BOOT_SUB, rng)
        naive.append(d0 < 0 and d0 < C.q(bt, 0.05))
    reg = {}
    for k, v in fam.items():
        vs = [C.verdict_curve(dict(zip(C.CELLS, row)), lines) for row in v]
        reg[k] = {"IS_supports": float(np.mean([x["llm_in_sample"] == "supports" for x in vs])),
                  "IS_contradicts": float(np.mean([x["llm_in_sample"] == "contradicts" for x in vs]))}
    rates["registered"] = reg
    rates["naive_week_boot_only_IS_fires"] = float(np.mean(naive))
    # power: planted saturating worlds (fixed lines; and fixed lines widened by each world's own week-block bootstrap on a subsample)
    power = {}
    for kind in KINDS:
        for mlt in MULTS:
            b = C.B0 * mlt
            sup, sup_ho, sup_full, dmed, contra = [], [], [], [], []
            for i in range(N_PLANT):
                Sp = C.shift_common(S, rng)
                Zp = Z + C.g_plant(Sp, kind, b)
                D = dict(zip(C.CELLS, _dc(Sp, Zp, cells)))
                v = C.verdict_curve(D, lines)
                sup.append(v["llm_in_sample"] == "supports")
                contra.append(v["llm_in_sample"] == "contradicts")
                sup_ho.append(D["HO"] < 0 and D["HO"] < lines["HO"]["lo"])
                dmed.append(D["IS"])
                if i < N_SUB // 2:
                    bt = C.boot_weeks(Sp, Zp, cells["IS"], N_BOOT_SUB, rng)
                    ln2 = {**lines, "IS": {"lo": min(lines["IS"]["lo"], C.q(bt, 0.05)), "hi": lines["IS"]["hi"]}}
                    sup_full.append(C.verdict_curve(D, ln2)["llm_in_sample"] == "supports")
            power[f"{kind}_x{mlt:g}"] = {"b": b, "IS_supports": float(np.mean(sup)), "IS_supports_with_boot": float(np.mean(sup_full)),
                                         "IS_contradicts": float(np.mean(contra)), "HO_below_lo": float(np.mean(sup_ho)),
                                         "D_IS_median": float(np.median(dmed)),
                                         "planted_D_theory": float(theory_d(kind, b))}
    out = {"families": {k: {"median": np.nanmedian(v, axis=0)} for k, v in fam.items()}, "lines": lines, "rates": rates, "power": power,
           "n_worlds": N_W, "n_plant": N_PLANT, "elapsed_s": round(time.time() - t0)}
    C.save("premise_nulls.json", out)
    np.savez_compressed(C.guard(C.OUT / "premise_worlds.npz"), **fam)
    C.log("nulls lines", {c: (round(v["lo"], 5), round(v["hi"], 5)) for c, v in lines.items()})
    C.log("rates", rates)
    C.log("power", {k: (v["IS_supports"], v["IS_supports_with_boot"]) for k, v in power.items()})
    return out


def theory_d(kind: str, b: float) -> float:
    """Planted D at the bins' centres (7.5 and 17.5) per unit."""
    g = lambda s: float(C.g_plant(np.array([s]), kind, b)[0])  # noqa: E731
    return g(17.5) / 17.5 - g(7.5) / 7.5


# ============================================================================ ml (OSA-V11-RESPML)
def ml() -> dict:
    t0 = time.time()
    P = C.load_panel()
    n_cls = len(set(P["cls"]))
    S, Z = P["S"], P["Z"]
    okf = np.isfinite(P["XSN"]) & np.isfinite(P["SP"]).all(axis=2)
    vix = C.valid_idx(np.where(okf, S, np.nan), Z)
    rng = np.random.default_rng(C.SEED + 7)
    fam = {"shift": [], "plant_lin": []}
    choices = {"shift": [], "plant_lin": []}
    tm = []
    for i in range(N_ML):
        for name in fam:
            if name == "shift":
                Ss, (SPs, XSs, VPs) = C.shift_world(S, vix, rng, extra=[P["SP"], P["XSN"], P["VP"]])
                Zw = Z
            else:
                Ss, (SPs, XSs, VPs) = C.shift_common(S, rng, extra=[P["SP"], P["XSN"], P["VP"]])
                Zw = Z + C.g_plant(Ss, "linear", C.B0)
            df = C.tag_cells(C.long_rows(P, S=Ss, Z=Zw, SP=SPs, XSN=XSs, VP=VPs), P)
            t1 = time.time()
            r = C.pipeline(df, n_cls, seed=i)
            tm.append(time.time() - t1)
            fam[name].append([r["dmse"][c] for c in C.CELLS])
            choices[name].append({k: v.get("best", "skipped") for k, v in r["choice"].items()})
        C.log("ml world", i, {k: np.round(v[-1], 5).tolist() for k, v in fam.items()}, f"{np.mean(tm):.0f}s/pipeline")
    fam = {k: np.array(v) for k, v in fam.items()}
    lines = {c: {"lo": min(C.q(v[:, j], 0.05) for v in fam.values()), "hi": max(C.q(v[:, j], 0.95) for v in fam.values()),
                 "per_family": {k: {"q05": C.q(v[:, j], 0.05), "q50": C.q(v[:, j], 0.5), "q95": C.q(v[:, j], 0.95)} for k, v in fam.items()}}
             for j, c in enumerate(C.CELLS)}
    rates = {}
    for k, v in fam.items():
        oth = [a for kk, a in fam.items() if kk != k]
        ln = {c: {"lo": min(C.q(a[:, j], 0.05) for a in oth), "hi": max(C.q(a[:, j], 0.95) for a in oth)} for j, c in enumerate(C.CELLS)}
        vs = [C.verdict_ml(dict(zip(C.CELLS, row)), ln) for row in v]
        rates[k] = {"IS_supports": float(np.mean([x["llm_in_sample"] == "supports" for x in vs])),
                    "IS_contradicts": float(np.mean([x["llm_in_sample"] == "contradicts" for x in vs])),
                    "bare_dmse_below_0": float(np.mean(v[:, 0] < 0))}
    fc = {}
    for k, ch in choices.items():
        allc = [b for d in ch for b in d.values()]
        fc[k] = {f: allc.count(f) / max(len(allc), 1) for f in C.FLEX}
    out = {"lines": lines, "rates": rates, "family_choice_share": fc, "n_worlds": N_ML, "sec_per_pipeline": float(np.mean(tm)),
           "elapsed_s": round(time.time() - t0)}
    C.save("premise_ml.json", out)
    np.savez_compressed(C.guard(C.OUT / "premise_ml_worlds.npz"), **fam)
    C.log("ml lines", {c: (round(v["lo"], 5), round(v["hi"], 5)) for c, v in lines.items()}, rates, fc)
    return out


def bench() -> None:
    """Timing of one whole pipeline on one shifted world (no outcome of the real pairing)."""
    P = C.load_panel()
    S, Z = P["S"], P["Z"]
    okf = np.isfinite(P["XSN"]) & np.isfinite(P["SP"]).all(axis=2)
    vix = C.valid_idx(np.where(okf, S, np.nan), Z)
    rng = np.random.default_rng(1)
    Ss, (SPs, XSs, VPs) = C.shift_world(S, vix, rng, extra=[P["SP"], P["XSN"], P["VP"]])
    df = C.tag_cells(C.long_rows(P, S=Ss, Z=Z, SP=SPs, XSN=XSs, VP=VPs), P)
    t1 = time.time()
    r = C.pipeline(df, len(set(P["cls"])), seed=0)
    C.log("bench", round(time.time() - t1, 1), "s", len(df), r["dmse"], {k: v.get("best", "skipped") for k, v in r["choice"].items()})


# ============================================================================ assemble
def assemble() -> dict:
    b = C.load("premise_build.json")
    n = C.load("premise_nulls.json")
    m = C.load("premise_ml.json")
    checks = dict(b["checks"])
    fams_ = [k for k in n["rates"] if k not in ("registered", "naive_week_boot_only_IS_fires")]
    checks["curve_rule_registered_false_support_le_0.10"] = max(n["rates"]["registered"][k]["IS_supports"] for k in fams_) <= 0.10
    checks["curve_rule_registered_false_contra_le_0.10"] = max(n["rates"]["registered"][k]["IS_contradicts"] for k in fams_) <= 0.10
    checks["curve_rule_heldout_false_support_le_0.10"] = max(n["rates"][k]["IS_supports"] for k in fams_) <= 0.10
    checks["planted_linear_called_correctly_ge_0.90"] = (1 - n["rates"]["plant_lin"]["IS_supports"] - n["rates"]["plant_lin"]["IS_contradicts"]) >= 0.90
    # the registered ML rule (lines from both whole-pipeline families) on each family's worlds; the held-out rates are a finding
    wz = np.load(C.OUT / "premise_ml_worlds.npz")
    mlines = {c: {"lo": v["lo"], "hi": v["hi"]} for c, v in m["lines"].items()}
    ml_reg = {}
    for k in wz.files:
        vs = [C.verdict_ml(dict(zip(C.CELLS, row)), mlines) for row in wz[k]]
        ml_reg[k] = {"IS_supports": float(np.mean([x["llm_in_sample"] == "supports" for x in vs])),
                     "IS_contradicts": float(np.mean([x["llm_in_sample"] == "contradicts" for x in vs]))}
    checks["ml_rule_registered_false_support_le_0.10"] = max(v["IS_supports"] for v in ml_reg.values()) <= 0.10
    checks["top_bin_IS_ge_500"] = b["counts"]["IS"]["bins"]["[15,20]"]["n"] >= 500
    sat = {k: v["IS_supports_with_boot"] for k, v in n["power"].items()}
    best90 = [k for k, v in sat.items() if v >= 0.90]
    # OSA-V11-RESPML power reference (no outcome): the MSE gain of the true planted response over its best linear fit b S on the IS
    # forecasts (an oracle flexible model with no estimation error); a gain inside the null lines means power near zero
    Pn = C.load_panel()
    cl = C.week_cells(Pn["d"], Pn["e"])
    s_is = Pn["S"][np.isfinite(Pn["S"]) & np.isfinite(Pn["Z"]) & cl["IS"][:, None]]
    oracle = {}
    for kind in KINDS:
        for mlt in MULTS:
            g = C.g_plant(s_is, kind, C.B0 * mlt)
            bb = float(s_is @ g / (s_is @ s_is))
            oracle[f"{kind}_x{mlt:g}"] = -float(np.mean((g - bb * s_is) ** 2))
    panel_sha16 = hashlib.sha256((C.OUT / "panel.npz").read_bytes()).hexdigest()[:16]
    out = {"version": C.VERSION, "checks": checks, "n_pass": int(sum(bool(v) for v in checks.values())), "n_checks": len(checks),
           "all_pass": all(bool(v) for v in checks.values()), "panel_sha16": panel_sha16, "build": b, "nulls": n, "ml": m, "ml_oracle_dmse": oracle, "ml_rates_registered": ml_reg,
           "planted_saturating_ge_0.90": best90,
           "power_haircut": {k: {"raw": v["IS_supports_with_boot"], "haircut": C.HAIRCUT * v["IS_supports_with_boot"],
                                 "HO_raw": v["HO_below_lo"]} for k, v in n["power"].items()}}
    C.save("premise.json", out)
    C.log("assemble", out["n_pass"], "/", out["n_checks"], "all_pass", out["all_pass"], [k for k, v in checks.items() if not v])
    return out


if __name__ == "__main__":
    for step in (sys.argv[1:] or ["build", "nulls", "ml", "assemble"]):
        {"build": build, "nulls": nulls, "ml": ml, "bench": bench, "assemble": assemble}[step]()
