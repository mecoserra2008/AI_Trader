"""D-VIXCAL-P (VIXST premise; descriptive; committed alone before registration and before any outcome of the two ids: no delta of
z across VIX terciles of the real alignment in any IS / HO / period cell, no expanding delta, no scaled stream).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name vixst --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.vixst.premise all

build: RB-1 (V11U's OFFICIAL IS Sharpe 0.566; the official stream's sha16 1392e4c88ee00ff1; V11 net Sharpe 0.379 and vol 12.55 % on
  2010-26H1; AUD-V11-VOLCAL's recorded VR5 0.966; V11VT's engine copy equals fastv11.simulate), the weekly table (target, realised,
  z, VIX states, ES-EWM-vol state, per-class and two-week arms) cached to weeks.parquet, VIX effective_ts gaps, weeks per tercile per
  period (state only), VIX3M / VIX9D / IDX_VIX files on disk (dates only), the engine's run time.
nulls: PS-1(d) null simulation of the registered rule with the real design: false support / contradiction on three null world
  types (real z with the VIX labels shifted >= 104 weeks; planted calibrated Student-t worlds; real z in 52-week blocks reordered)
  for the widest line and for each single family; power on planted-effect worlds; HO power (IP-1); the overlay's noise proxy.
"""

from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.v11u import fastv11 as F
from ai_trader.research.v11vt import common as VT

from . import common as C

N_WORLD = 500
N_POW = 300
B_IN = 500                  # families inside each null world (the run uses 2,000)
DELTAS = (0.10, 0.133, 0.20, 0.30)


def sha16(s: pd.Series) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy(float)).tobytes()).hexdigest()[:16]


def ewm_var_prev(x: np.ndarray, span: int = 35) -> np.ndarray:
    """EWM variance of x through t - 1 (NaN-skipping), adjust=False, seeded by the first 20 squares."""
    a = 2.0 / (span + 1.0)
    out = np.full(len(x), np.nan)
    v = np.nan
    seen = []
    for t in range(len(x)):
        out[t] = v
        xt = x[t]
        if not np.isfinite(xt):
            continue
        if not np.isfinite(v):
            seen.append(xt * xt)
            if len(seen) >= 20:
                v = float(np.mean(seen))
            continue
        v = (1 - a) * v + a * xt * xt
    return out


# ============================================================================ build
def build() -> dict:
    t0 = time.time()
    pre, M, SIG = VT.base()
    res = {"version": C.VERSION, "checks": {}}
    ck = res["checks"]
    ts = time.time()
    o = F.simulate(pre, M, SIGNAL=SIG, keep_inst=True)
    res["engine_secs"] = time.time() - ts
    off, inst = o["net"], o["inst"]
    from ai_trader.research.v11u import common as VC

    st = VC.stats(off)
    x10 = off.loc[C.OV0:C.IS1]
    vr5 = VT.vr_series(off[VT.cell_mask(off.index, "IS")])
    res["rb1"] = {"official_IS_sharpe_2005": st["IS"]["sharpe"], "official_sha16": sha16(off),
                  "v11_2010_sharpe": C.sharpe(x10.to_numpy()), "v11_2010_vol": float(x10.std(ddof=1) * C.SQ), "vr5_IS_2010": vr5,
                  "panel_end": str(pre.dates[-1].date()), "n_sessions": int(len(off))}
    ck["rb1_v11u_is_0.566"] = abs(st["IS"]["sharpe"] - C.RB1_IS_SHARPE) < 0.0005
    ck["rb1_sha16"] = res["rb1"]["official_sha16"] == C.RB1_SHA16
    ck["rb1_v11_2010_0.379"] = abs(res["rb1"]["v11_2010_sharpe"] - C.RB1_V11_2010) < 0.0005
    ck["rb1_v11_vol_12.55"] = abs(res["rb1"]["v11_2010_vol"] - C.RB1_V11_VOL) < 0.00051
    ck["rb1_vr5_0.966"] = abs(vr5 - C.RB1_VR5) < 1e-9
    sx = VT.simulate_x(pre, M, SIG)
    ck["engine_copy_equal"] = float((sx["net"] - off).abs().max()) < 1e-12 and len(sx["net"]) == len(off)
    ck["inst_sums_to_book"] = float((inst.sum(axis=1) - off).abs().max()) < 1e-12
    # ---------------------------------------------------------------- weekly table
    dates = pre.dates
    T, K = len(dates), len(pre.names)
    rows = VT.week_end_rows(dates)
    r_full = pd.Series(np.nan, index=dates)
    r_full.loc[off.index] = off.to_numpy()
    lr = np.log1p(r_full.to_numpy())
    cls = np.asarray(pre.cls)
    classes = sorted(set(cls.tolist()))
    inst_full = inst.reindex(dates)
    lr_cls = {c: inst_full[[n for n in inst.columns if cls[pre.names.index(n)] == c]].sum(axis=1, min_count=1).to_numpy() for c in classes}
    nxt = np.r_[rows[1:], -1]
    wk = []
    u_all = []
    for i, t in enumerate(rows):
        t = int(t)
        if i + 1 >= len(rows):
            break
        a, b = t + 1, int(rows[i + 1])                       # week w + 1's sessions (a .. b)
        a2, b2 = a, (int(rows[i + 2]) if i + 2 < len(rows) else -1)
        R = VT.mat_from_pairs(K, pre.iu, pre.ju, pre.corr[t])
        x = sx["N"][t] * pre.sigma[t] / sx["nav"][t]
        act = np.isfinite(x) & (x != 0)
        h = float(x[act] @ R[np.ix_(act, act)] @ x[act] / pre.cfg.ppy) if act.any() else np.nan
        seg = lr[a: b + 1]
        rv = float((seg ** 2).sum()) if np.isfinite(seg).all() and len(seg) else np.nan
        rv2 = float((lr[a2: b2 + 1] ** 2).sum()) if b2 > 0 and np.isfinite(lr[a2: b2 + 1]).all() else np.nan
        row = {"row": t, "t": dates[t], "t_end_next": dates[b], "n_next": b - a + 1, "n_next2": (b2 - a2 + 1) if b2 > 0 else 0,
               "h": h, "rv": rv, "rv2": rv2, "wret": float(seg.sum()) if np.isfinite(seg).all() and len(seg) else np.nan}
        if np.isfinite(h) and h > 0 and np.isfinite(seg).all() and C.IS0 <= dates[t] and dates[b] <= C.IS1:
            u_all.append(seg / np.sqrt(h))
        for c in classes:
            xc = np.where(act & (cls == c), x, 0.0)
            ac = xc != 0
            row[f"h_{c}"] = float(xc[ac] @ R[np.ix_(ac, ac)] @ xc[ac] / pre.cfg.ppy) if ac.any() else np.nan
            sc = lr_cls[c][a: b + 1]
            row[f"rv_{c}"] = float((sc ** 2).sum()) if np.isfinite(sc).all() and len(sc) else np.nan
        wk.append(row)
    W = pd.DataFrame(wk)
    u = np.concatenate(u_all)
    res["nu"] = C.nu_from_kurt(u)
    uc = u - u.mean()
    res["u_excess_kurt"] = float((uc ** 4).mean() / (uc ** 2).mean() ** 2 - 3.0)
    res["u_n"] = int(len(u))
    W["target"] = W["h"] * W["n_next"]
    W["z"] = np.log(W["rv"] / W["target"])
    W["z2"] = np.log(W["rv2"] / (W["h"] * W["n_next2"]))
    for c in classes:
        W[f"z_{c}"] = np.log(W[f"rv_{c}"] / (W[f"h_{c}"] * W["n_next"]))
    # ---------------------------------------------------------------- VIX states (calendar W-FRI weeks from 1996)
    d = C.vix_frame()
    per_eng = pd.PeriodIndex(W["t"], freq="W-FRI")
    cal = pd.period_range(min(pd.Timestamp("1996-01-05"), dates[0]), dates[-1], freq="W-FRI")
    anchor = pd.Series(cal.end_time.normalize(), index=cal)            # the Friday (calendar) ...
    anchor.loc[per_eng] = W["t"].to_numpy()                            # ... or the engine's week-end session
    anc = pd.DatetimeIndex(anchor.to_numpy())
    v_thu, o_thu = C.asof_with_obs(d, anc)
    v_fri, o_fri = C.asof_with_obs(d, anc + pd.Timedelta(days=1))
    age_thu = (anc.to_numpy() - o_thu) / np.timedelta64(1, "D")
    age_fri = (anc.to_numpy() + np.timedelta64(1, "D") - o_fri) / np.timedelta64(1, "D")
    v_thu = np.where(age_thu <= C.STALE_D, v_thu, np.nan)
    v_fri = np.where(age_fri <= C.STALE_D, v_fri, np.nan)
    lab_thu, lab_fri = C.tercile_labels(v_thu), C.tercile_labels(v_fri)
    pos = cal.get_indexer(per_eng)
    W["vix"], W["vix_obs"], W["lab"] = v_thu[pos], pd.DatetimeIndex(o_thu[pos]), lab_thu[pos]
    W["vix_fri"], W["lab_fri"] = v_fri[pos], lab_fri[pos]
    # ES EWM vol (span 35 sessions, ES's own daily returns through t - 1) as a second conditioner (arm)
    es = pre.names.index("ES")
    esv = np.sqrt(ewm_var_prev(pre.ret[:, es]))
    W["es_vol"] = esv[W["row"].to_numpy()]
    W["lab_es"] = C.tercile_labels(W["es_vol"].to_numpy())
    # ---------------------------------------------------------------- cells
    t_ = pd.DatetimeIndex(W["t"])
    te = pd.DatetimeIndex(W["t_end_next"])
    ok = np.isfinite(W["z"].to_numpy()) & np.isfinite(W["lab"].to_numpy())
    W["cell_IS"] = ok & (t_ >= C.IS0) & (te <= C.IS1)
    for p, (a, b) in C.PERIODS.items():
        W[f"cell_{p}"] = W["cell_IS"] & (t_ >= a) & (t_ <= b)
    W["cell_HO"] = ok & (t_ >= C.CUT)
    W.to_parquet(C.guard(C.OUT / "weeks.parquet"))
    res["weeks_sha16"] = hashlib.sha256(pd.util.hash_pandas_object(W[["row", "z", "lab"]], index=False).to_numpy().tobytes()).hexdigest()[:16]
    # ---------------------------------------------------------------- counts (state only; no z by state)
    cnt = {}
    for c in C.CELLS:
        m = W[f"cell_{c}"].to_numpy()
        lab = W.loc[m, "lab"]
        cnt[c] = {"weeks": int(m.sum()), "top": int((lab == 1).sum()), "mid": int((lab == 0).sum()), "bottom": int((lab == -1).sum()),
                  "first": str(t_[m].min().date()) if m.any() else None, "last": str(t_[m].max().date()) if m.any() else None,
                  "vix_median": float(W.loc[m, "vix"].median()) if m.any() else None,
                  "lab_fri_agree": float((W.loc[m, "lab"] == W.loc[m, "lab_fri"]).mean()) if m.any() else None,
                  "lab_es_agree": float((W.loc[m, "lab"] == W.loc[m, "lab_es"]).mean()) if m.any() else None,
                  "lab_es_nan": int(W.loc[m, "lab_es"].isna().sum())}
    res["counts"] = cnt
    res["drops"] = {"weeks_total": int(len(W)), "z_nan_after_2005": int((~np.isfinite(W["z"]) & (t_ >= C.IS0)).sum()),
                    "lab_nan_after_2005": int((~np.isfinite(W["lab"]) & (t_ >= C.IS0)).sum())}
    ho = W[(t_ >= C.CUT)]
    res["ho_state"] = {"weeks_after_cut": int(len(ho)), "fresh_vix": int(np.isfinite(ho["vix"]).sum()),
                       "last_fresh_week_end": str(pd.DatetimeIndex(ho.loc[np.isfinite(ho["vix"]), "t"]).max().date()) if np.isfinite(ho["vix"]).any() else None}
    vd = d.drop_duplicates("obs", keep="last")
    gaps = (vd["eff"] - vd["obs"]).dt.days
    res["vix_feed"] = {"first_obs": str(vd["obs"].min().date()), "last_obs": str(vd["obs"].max().date()), "last_eff": str(vd["eff"].max()),
                       "eff_minus_obs_days": {str(k): int(v) for k, v in gaps.value_counts().sort_index().items()},
                       "age_thu_weeks_gt_3d_IS": int(((age_thu[pos] > 3) & W["cell_IS"].to_numpy()).sum()),
                       "stale_dropped_after_2005": int((age_thu[pos] > C.STALE_D).sum())}
    # VIX3M / VIX9D / IDX_VIX on disk (dates only)
    ext = {}
    for nm in ("IDX_VIX_1d", "IDX_VIX3M_1d", "IDX_VIX9D_1d", "IDX_VIX6M_1d"):
        p = C.ROOT / "data" / "raw" / "ext" / f"{nm}.parquet"
        if p.is_file():
            x = pd.read_parquet(p)
            col = next((c for c in x.columns if "time" in c.lower() or "date" in c.lower() or c.lower() in ("ts", "ts_ms", "open_time")), None)
            ix = pd.to_datetime(x[col], unit="ms" if pd.api.types.is_integer_dtype(x[col]) else None) if col else pd.to_datetime(x.index)
            ext[nm] = {"rows": int(len(x)), "first": str(ix.min()), "last": str(ix.max()), "columns": list(map(str, x.columns))[:8]}
    res["ext_vix_files"] = ext
    res["secs"] = time.time() - t0
    res["classes"] = classes
    C.log("[build]", {k: v for k, v in ck.items()}, res["counts"]["IS"], res["ho_state"])
    return res


# ============================================================================ PS-1(d) null simulation of the rule
def _cells(W: pd.DataFrame):
    m = W["cell_IS"].to_numpy()
    Wi = W[m].reset_index(drop=True)
    per = {p: Wi[f"cell_{p}"].to_numpy() for p in C.PERIODS}
    return Wi, per


def rule_in_world(z, lab, nw, per, plant_is, rng, B=B_IN):
    """Delta per cell and the IS verdict under the widest line and under each single family."""
    fams = {"shift": C.centred(C.fam_shift(z, lab, rng, B)), "plant": plant_is, "boot": C.fam_boot(z, lab, rng, B),
            "blockz": C.centred(C.fam_blockz(z, lab, rng, B))}
    ln = C.lines(fams)
    d = C.delta(z, lab)
    dp = {p: C.delta(z[mk], lab[mk]) for p, mk in per.items()}
    out = {"widest": C.verdict_is(d, dp, ln)}
    f3 = {k: v for k, v in fams.items() if k != "blockz"}
    out["widest3_q05"] = C.verdict_is(d, dp, {"lo": min(C.q(v, 0.05) for v in f3.values()), "hi": max(C.q(v, 0.95) for v in f3.values())})
    out["widest4_q05"] = C.verdict_is(d, dp, {"lo": min(C.q(v, 0.05) for v in fams.values()), "hi": max(C.q(v, 0.95) for v in fams.values())})
    for k, v in fams.items():
        out[k] = C.verdict_is(d, dp, {"lo": C.q(v, 0.05), "hi": C.q(v, 0.95)})
    # naive rule (HAC-free bare t of the difference > 1.645) for the census
    t_, b_ = z[lab == 1], z[lab == -1]
    se = np.sqrt(t_.var(ddof=1) / len(t_) + b_.var(ddof=1) / len(b_))
    out["bare_t"] = "supports" if d / se > 1.645 else ("contradicts" if d / se < -1.645 else "inconclusive")
    return out, d, ln


def rates(vs: list[dict]) -> dict:
    keys = vs[0].keys()
    return {k: {"supports": float(np.mean([v[k] == "supports" for v in vs])), "contradicts": float(np.mean([v[k] == "contradicts" for v in vs]))}
            for k in keys}


def nulls(build_res: dict | None = None) -> dict:
    rng = np.random.default_rng(C.SEED)
    W = pd.read_parquet(C.OUT / "weeks.parquet")
    Wi, per = _cells(W)
    z = Wi["z"].to_numpy()
    lab = Wi["lab"].to_numpy()
    nw = Wi["n_next"].to_numpy().astype(int)
    n = len(z)
    # Student-t nu from the excess kurtosis of the IS daily returns standardised by the week's forecast (build)
    nu = float(build_res["nu"])
    res = {"nu": nu, "n_IS": n, "B_in": B_IN, "n_world": N_WORLD}
    acf = [float(pd.Series(z).autocorr(k)) for k in (1, 2, 4, 8, 13, 26, 52)]
    res["z_acf"] = dict(zip(("1", "2", "4", "8", "13", "26", "52"), acf))
    res["z_sd"] = float(z.std(ddof=1))
    from statsmodels.tsa.stattools import adfuller, kpss

    vv = W.loc[W["cell_IS"], "vix"].to_numpy()
    res["stationarity"] = {"z_adf_p": float(adfuller(z, autolag="AIC")[1]), "z_kpss_p": float(kpss(z, nlags="auto")[1]),
                           "vix_adf_p": float(adfuller(vv, autolag="AIC")[1]), "vix_kpss_p": float(kpss(vv, nlags="auto")[1])}
    plant_is = C.centred(C.fam_plant(nw, lab, nu, rng, C.N_PLANT))
    # the family widths on the real z (shift and plant only; the bootstrap is centred on the real delta and is left to the run)
    sh = C.centred(C.fam_shift(z, lab, rng, C.N_SHIFT_MAX))
    bz = C.centred(C.fam_blockz(z, lab, rng, C.N_BOOT))
    res["family_widths_IS"] = {"shift": {"q025": C.q(sh, 0.025), "q975": C.q(sh, 0.975), "n": int(len(sh))},
                               "plant": {"q025": C.q(plant_is, 0.025), "q975": C.q(plant_is, 0.975)},
                               "blockz": {"q025": C.q(bz, 0.025), "q975": C.q(bz, 0.975)}}
    for p, mk in per.items():
        shp = C.centred(C.fam_shift(z[mk], lab[mk], rng, C.N_SHIFT_MAX))
        res["family_widths_IS"][f"shift_{p}"] = {"q025": C.q(shp, 0.025), "q975": C.q(shp, 0.975), "n": int(len(shp))}
    sc = np.sqrt((nu - 2) / nu)

    def world(kind, delta_true=0.0):
        if kind == "shiftvix":
            s = int(rng.integers(C.MIN_SHIFT, n - C.MIN_SHIFT))
            lw = np.roll(lab, s)
            zw = z.copy()
        elif kind == "plant":
            lw = lab
            ee = rng.standard_t(nu, int(nw.sum())) * sc
            zw = np.log(np.add.reduceat(ee * ee, np.r_[0, np.cumsum(nw)[:-1]]) / nw) + z.mean()
        else:                                             # blockz: real z in 52-week blocks, block order shuffled, random phase
            L = 52
            ph = int(rng.integers(0, L))
            zr = np.roll(z, -ph)
            bl = [zr[i: i + L] for i in range(0, n, L)]
            order = rng.permutation(len(bl))
            zw = np.concatenate([bl[k] for k in order])[:n]
            lw = lab
        zw = zw + delta_true / 2.0 * np.where(np.isfinite(lw), lw, 0.0)
        return zw, lw

    fr = {}
    for kind in ("shiftvix", "plant", "blockz"):
        vs = []
        for _ in range(N_WORLD):
            zw, lw = world(kind)
            v, _, _ = rule_in_world(zw, lw, nw, per, plant_is, rng)
            vs.append(v)
        fr[kind] = rates(vs)
        C.log("[nulls]", kind, fr[kind]["widest"], fr[kind]["boot"], fr[kind]["bare_t"])
    res["false_rates"] = fr
    pw = {}
    for kind in ("shiftvix", "blockz"):
        pw[kind] = {}
        for dt in DELTAS:
            vs = [rule_in_world(*world(kind, dt), nw, per, plant_is, rng)[0]["widest"] for _ in range(N_POW)]
            pw[kind][str(dt)] = {"supports": float(np.mean([v == "supports" for v in vs])), "contradicts": float(np.mean([v == "contradicts" for v in vs]))}
        C.log("[power]", kind, pw[kind])
    res["power"] = pw
    res["power_haircut"] = {k: {d_: v["supports"] * C.HAIRCUT for d_, v in pk.items()} for k, pk in pw.items()}
    # ---------------------------------------------------------------- HO power (IP-1): windows of HO length from IS worlds
    nho = int(W["cell_HO"].sum())
    hp = {}
    for dt in (0.0, *DELTAS):
        hits = 0
        cont = 0
        for _ in range(N_POW):
            zw, lw = world("shiftvix", dt)
            a = int(rng.integers(0, n - nho))
            zh, lh, nh = zw[a: a + nho], lw[a: a + nho], nw[a: a + nho]
            if (lh == 1).sum() == 0 or (lh == -1).sum() == 0:
                continue
            fams = C.cell_families(zh, lh, nh, nu, rng, B=B_IN, nshift=B_IN)
            ln = C.lines(fams)
            dh = C.delta(zh, lh)
            hits += int(dh > ln["hi"])
            cont += int(dh < ln["lo"])
        hp[str(dt)] = {"p_gt_hi": hits / N_POW, "p_lt_lo": cont / N_POW}
    res["ho_power"] = {"n_HO": nho, "rates": hp}
    return res


def nulls_overlay() -> dict:
    """Return-level proxy of OVL-V11-VIXSCALE's noise: V11's weekly log returns (2010-26H1) reweighted by exp(-/+ 0.10) on random
    state labels (the real labels shifted >= 104 weeks), Sharpe(weighted) - Sharpe(V11); multiplier size 0.10 = half the ideation's
    0.20. Outcome-free: the real labels are never aligned with the returns. The run's lines come from engine re-runs."""
    rng = np.random.default_rng(C.SEED + 7)
    W = pd.read_parquet(C.OUT / "weeks.parquet")
    m = W["cell_IS"].to_numpy() & (pd.DatetimeIndex(W["t"]) >= C.OV0)
    Wm = W[m].reset_index(drop=True)
    x = Wm["wret"].to_numpy()
    lab = Wm["lab"].to_numpy()
    n = len(x)
    s0 = x.mean() / x.std(ddof=1) * np.sqrt(52)
    ds = []
    for _ in range(1000):
        s = int(rng.integers(C.MIN_SHIFT, n - C.MIN_SHIFT))
        lw = np.roll(lab, s)
        mw = np.where(lw == 1, np.exp(-0.10), np.where(lw == -1, np.exp(0.10), 1.0))
        y = x * mw
        ds.append(y.mean() / y.std(ddof=1) * np.sqrt(52) - s0)
    ds = np.array(ds)
    lo, hi = C.q(ds - np.median(ds), 0.05), C.q(ds - np.median(ds), 0.95)
    sd = float(ds.std(ddof=1))
    from scipy.stats import norm

    pw = {str(g): float(1 - norm.cdf((hi - g) / sd)) for g in (0.03, 0.06, 0.10)}
    return {"n_weeks": n, "random_label_dSR_sd": sd, "lo": lo, "hi": hi, "power_at_gain": pw,
            "power_haircut": {k: v * C.HAIRCUT for k, v in pw.items()}}


def assemble(b: dict, nl: dict, ov: dict) -> dict:
    checks = dict(b["checks"])
    fr = nl["false_rates"]
    checks["widest_false_support_le_5pct"] = all(fr[k]["widest"]["supports"] <= 0.05 for k in fr)
    checks["widest_false_contra_le_5pct"] = all(fr[k]["widest"]["contradicts"] <= 0.05 for k in fr)
    out = {"version": C.VERSION, "build": b, "nulls": nl, "overlay_proxy": ov, "checks": checks,
           "n_pass": int(sum(bool(v) for v in checks.values())), "n_checks": len(checks), "all_pass": all(bool(v) for v in checks.values())}
    return out


def main(steps) -> None:
    if "all" in steps:
        b = build()
        C.save("premise_build.json", b)
        nl = nulls(b)
        C.save("premise_nulls.json", nl)
        ov = nulls_overlay()
        C.save("premise_overlay.json", ov)
        pr = assemble(b, nl, ov)
        C.save("premise.json", pr)
        C.log("[premise]", pr["n_pass"], "/", pr["n_checks"], pr["all_pass"])


if __name__ == "__main__":
    main(sys.argv[1:] or ["all"])
