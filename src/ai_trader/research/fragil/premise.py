"""D-FRAGIL-P: the FRAGIL premise (run before registration; no statistic of B_f or AR against the target on the real alignment).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fragil.premise

a  panel: coverage (funding prints per coin, coins per stamp, basket constituents, AR columns), point-in-time checks, rows per era,
   tail-event counts from the HAR walk, ADF + KPSS of B_f / AR1 (regressor only), VIF of HAR terms + regressor (no target).
b  RB-1: MACROPC's stored HAR losses re-computed from frozen macropc code; BTCNQ2's roll rows from frozen btcnq2.data; the card's
   funding thresholds; the ledger family of the registry label.
c  PS-1(d): the DM t on no-signal regressors (circular shifts >= 1 year, AAFT, i.i.d. shuffles), equal-accuracy pairs and, for
   AR, Forbes-Rigobon constant-correlation worlds; the bare +-1.645 rule's false rates; the registered lines (widest q95 / q05).
d  IP-1: planted worlds (partial correlation 0.05 / 0.10 / 0.20) -> IS, HO and 2027 (1-year block) power; DCHK22 haircut.
"""

from __future__ import annotations

import sys

import numpy as np

from . import common as C
from . import data as D
from . import models as M


def _tq(c: dict) -> dict:
    return {s: {"n": v["n"], "q05": M.q(v["t"], 0.05), "q50": M.q(v["t"], 0.5), "q95": M.q(v["t"], 0.95),
                "mean_t": float(np.nanmean(v["t"])), "sd_t": float(np.nanstd(v["t"]))} for s, v in c.items()}


def block_t(Dm: np.ndarray, mask: np.ndarray, L: int) -> np.ndarray:
    """t over disjoint consecutive blocks of L rows inside mask, every world (flattened)."""
    V = Dm[mask]
    out = []
    for j in range(0, V.shape[0] - L + 1, L):
        out.append(M.nw_t_mat(V[j:j + L])[1])
    return np.concatenate(out) if out else np.array([])


def part_a(built: dict) -> dict:
    P, F = built["panel"], D.to_frame(built["panel"])
    C.guard(C.OUT / "panel.parquet")
    F.write_parquet(C.OUT / "panel.parquet")
    np.savez_compressed(C.guard(C.OUT / "daily.npz"), Rd=built["Rd"], syms=np.array(built["dsyms"]))
    t = F["t"].to_numpy()
    mask = D.rows_mask(F)
    era = np.array([C.era_of(int(x)) or "" for x in t])
    out = {"coins": built["info"], "funding_symbols": built["fsyms"], "xasset_cols": built["xcols"], "n_xasset": len(built["xcols"]),
           "rows_total": int(len(t)), "rows_common": int(mask.sum()), "first_common": C.iso(t[mask][0]), "last_common": C.iso(t[mask][-1])}
    for k in ("bf", "ar1", "xar1", "y", "nclus", "bf_bn"):
        v = F[k].to_numpy().astype(float)
        f = np.isfinite(v)
        out[f"first_{k}"] = C.iso(t[f][0]) if f.any() else None
    out["rows_by_era"] = {e: int((mask & (era == e)).sum()) for e in ("E1", "E2", "E3", "HO")}
    fin = mask & (t >= C.OOS_FROM)
    out["nfund"] = {"min": float(np.nanmin(F["nfund"].to_numpy()[fin])), "median": float(np.nanmedian(F["nfund"].to_numpy()[fin])),
                    "max": float(np.nanmax(F["nfund"].to_numpy()[fin]))}
    out["ncol_ar"] = {"min": float(np.nanmin(F["ncol"].to_numpy()[fin])), "max": float(np.nanmax(F["ncol"].to_numpy()[fin]))}
    out["xncol"] = {"min": float(np.nanmin(F["xncol"].to_numpy()[fin])), "max": float(np.nanmax(F["xncol"].to_numpy()[fin]))}
    out["nbasket"] = {"min": float(np.nanmin(F["nbasket"].to_numpy()[fin])), "max": float(np.nanmax(F["nbasket"].to_numpy()[fin]))}
    # regressor-only descriptives (no target)
    from statsmodels.tsa.stattools import adfuller, kpss

    isr = mask & (t < C.CUT)
    st = {}
    for k in ("bf", "ar1", "bf10", "ar3", "xar1", "nclus"):
        v = F[k].to_numpy().astype(float)[isr]
        v = v[np.isfinite(v)]
        if len(v) < 100 or np.std(v) == 0:
            st[k] = {"n": int(len(v)), "constant": bool(len(v) and np.std(v) == 0), "value": float(v[0]) if len(v) else None}
            continue
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            st[k] = {"mean": float(v.mean()), "sd": float(v.std()), "q10": float(np.quantile(v, 0.1)), "q90": float(np.quantile(v, 0.9)),
                     "adf_p": float(adfuller(v[::3], autolag="AIC")[1]), "kpss_p": float(kpss(v[::3], regression="c", nlags="auto")[1]),
                     "acf1_daily": float(np.corrcoef(v[3:], v[:-3])[0, 1])}
    out["regressors"] = st
    Xv = np.column_stack([F[c].to_numpy().astype(float)[isr] for c in (*D.HAR_COLS, "bf", "ar1")])
    from ai_trader.research.macropc import models as MM

    out["vif"] = dict(zip((*D.HAR_COLS, "bf", "ar1"), MM.vif(Xv).tolist(), strict=True))
    out["corr_bf_ar1"] = float(np.corrcoef(Xv[:, 4], Xv[:, 5])[0, 1])
    # point in time: funding prints known strictly before each stamp; AR window ends before the stamp's day
    from ai_trader.research.fcrowd import common as FC  # noqa: F401

    out["pit_note"] = "fcrowd.pct_at uses prints with known_ts <= t (known_ts = settlement + seconds); ar_by_day window [D-60, D)"
    # HAR-only walk: tail-event counts and HAR losses (the baseline, no candidate regressor)
    tt, y, rv, Xh = M.design(F, mask)
    w = M.walk(tt, y, Xh, None)
    oos = np.isfinite(w["yb"])
    sm = M.seg_masks(tt, oos)
    lb = M.qlike(rv, w["yb"], w["sb"])
    ret = F["ret_next"].to_numpy().astype(float)[mask]
    sig = np.sqrt(2 * np.exp(w["yb"] + 0.5 * w["sb"]))
    tail = oos & (ret < -2 * sig)
    out["har"] = {s: {"n": int(m.sum()), "qlike": float(np.nanmean(lb[m])), "tail_events": int((tail & m).sum()),
                      "tail_rate": float((tail & m).sum() / max(m.sum(), 1))} for s, m in sm.items()}
    out["origins"] = [C.iso(o) for o in w["origins"][:1]] + [C.iso(w["origins"][-1]), len(w["origins"])]
    return out


def part_b() -> dict:
    from ai_trader.desk import challenge as CH
    from ai_trader.research.btcnq2 import data as BD
    from ai_trader.research.macropc import common as MC
    from ai_trader.research.macropc import data as MD
    from ai_trader.research.macropc import models as MM

    rows = MD.monthly_rows(MD.daily_sq(MD.btc_daily()))
    oos = MM.oos_index(rows)
    base = MM.forecasts(rows, oos, "har")
    y = rows.y.to_numpy(float)
    lb = MM.qlike(np.exp(y), base["yhat"], base["s2"])
    sm = MM.seg_masks(rows, oos)
    stored = MC.load("res.json")
    stc = stored.get("cells", {})
    st_pool = stc.get("pooled", {})
    mine = {s: {"n": int(m.sum()), "loss_har": float(np.nanmean(lb[m]))} for s, m in sm.items()}
    diffs = {s: abs(float(stc[s]["loss_har"]) - mine[s]["loss_har"]) for s in mine if s in stc and stc[s].get("loss_har") is not None}
    dd = BD.daily()
    out = {"macropc_har": mine, "macropc_stored": {s: {"n": v.get("n"), "loss_har": v.get("loss_har")} for s, v in stc.items()},
           "macropc_max_abs_diff": max(diffs.values()) if diffs else None,
           "macropc_match": abs(mine["pooled"]["loss_har"] - C.RB1_MACROPC["loss_har_pooled"]) < 0.0005 and mine["pooled"]["n"] == C.RB1_MACROPC["n_pooled"]
           and bool(diffs) and max(diffs.values()) < 1e-9 and bool(st_pool),
           "btcnq2_qa": dd["qa"],
           "btcnq2_match": dd["qa"]["roll_rows_a"] == C.RB1_BTCNQ2["roll_rows_a"] and dd["qa"]["roll_rows_b"] == C.RB1_BTCNQ2["roll_rows_b"],
           "card_thresholds": {"FUND_PCT_HI": CH.FUND_PCT_HI, "FUND_PCT_LO": CH.FUND_PCT_LO},
           "card_match": CH.FUND_PCT_HI == C.FUND_HI and CH.FUND_PCT_LO == C.FUND_LO}
    fam = C.ledger_family("macro_models")
    out["ledger_family"] = fam
    out["n_trials_forecast"] = C.n_trials(fam)
    out["n_trials_program"] = C.n_trials("PROGRAM")
    out["family_ok"] = fam == "FORECAST"
    return out


def null_families(F, mask: np.ndarray, xcol: str, rng: np.random.Generator, fr: bool = False) -> tuple[dict, dict, np.ndarray]:
    """Per family: cells (t per segment per world) and the raw d matrices of IS-pooled rows (for later-block lines)."""
    tt, y, rv, Xh = M.design(F, mask)
    x = F[xcol].to_numpy().astype(float)[mask]
    fams = {}
    Ds = {}
    worlds = {"shift": M.shift_worlds(x, M.shifts(len(x))), "aaft": M.aaft_worlds(x, C.N_AAFT, rng), "shuffle": M.shuffle_worlds(x, C.N_SHUF, rng)}
    if fr:
        worlds["fr"] = fr_regressors(F, mask, rng)
    sm = None
    for f, X in worlds.items():
        w = M.walk(tt, y, Xh, X)
        Dm = M.loss_diff(rv, w)
        oos = np.isfinite(w["yb"])
        sm = M.seg_masks(tt, oos)
        fams[f] = M.cells(Dm, sm)
        Ds[f] = Dm
        C.log(xcol, f, X.shape[1], "worlds")
    E = np.concatenate([M.eq_pairs(Ds["aaft"]), M.eq_pairs(Ds["shift"])], axis=1)
    fams["eqacc"] = M.cells(E, sm)
    Ds["eqacc"] = E
    return fams, Ds, sm["pooled"]


def fr_regressors(F, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """AR1 from Forbes-Rigobon worlds: real EWMA vols, constant IS correlation, Student-t(4) shocks; mapped to the panel rows."""
    z = np.load(C.OUT / "daily.npz")
    Rd = z["Rd"]
    nd = Rd.shape[0]
    is_days = (C.GRID0 + np.arange(nd) * C.DAY) < C.CUT
    Cm = D.psd_corr(Rd[is_days])
    S = D.ewma_sigma(Rd)
    t = F["t"].to_numpy()[mask]
    dk = ((t - C.GRID0) // C.DAY).astype(np.int64)
    out = []
    for _ in range(C.N_FR):
        Rw = D.fr_world(Rd, S, Cm, rng)
        a = D.ar_by_day(Rw, clus=False)["ar1"]
        out.append(a[dk])
    X = np.column_stack(out)
    X = np.where(np.isfinite(X), X, np.nanmean(X))
    return X


def part_cd(F) -> dict:
    rng = np.random.default_rng(C.SEED)
    mask = D.rows_mask(F)
    tt, y, rv, Xh = M.design(F, mask)
    out = {"rows": int(mask.sum())}
    ful = np.linalg.lstsq(Xh, y, rcond=None)[0]
    u = y - Xh @ ful
    L1 = 3 * 365
    for hid, xcol in C.XCOL.items():
        fams, Ds, pm = null_families(F, mask, xcol, rng, fr=(xcol == "ar1"))
        L = M.lines(fams)
        rates = {f: M.rule_rates(c, L) for f, c in fams.items()}
        blocks = {f: block_t(Dm, pm, L1) for f, Dm in Ds.items()}
        later = {"pass": max(M.q(b, 0.95) for b in blocks.values()), "contra": min(M.q(b, 0.05) for b in blocks.values()),
                 "by_family": {f: (M.q(b, 0.95), M.q(b, 0.05), len(b)) for f, b in blocks.items()}}
        # power (planted)
        x = F[xcol].to_numpy().astype(float)[mask]
        pw = {}
        for rho in C.RHOS:
            Xn = M.aaft_worlds(x, C.N_POWER, rng)
            Xp = M.planted(Xn, u, rho)
            w = M.walk(tt, y, Xh, Xp)
            Dm = M.loss_diff(rv, w)
            sm = M.seg_masks(tt, np.isfinite(w["yb"]))
            c = M.cells(Dm, sm)
            iv = [M.is_verdict(M.world_cell(c, j), L) for j in range(C.N_POWER)]
            hv = [c["HO"]["d"][j] > 0 and c["HO"]["t"][j] > L["ho_pass"] for j in range(C.N_POWER)]
            bl = block_t(Dm, sm["pooled"], L1)
            pw[str(rho)] = {"is": iv.count("supports") / C.N_POWER, "is_contra": iv.count("contradicts") / C.N_POWER,
                            "ho_alone": float(np.mean(hv)), "later_block": float(np.mean(bl > later["pass"])),
                            "mean_t_pooled": float(np.nanmean(c["pooled"]["t"])), "mean_t_ho": float(np.nanmean(c["HO"]["t"])),
                            "mean_rel_gain": float(np.nanmean(c["pooled"]["d"]))}
            C.log(hid, "power", rho, pw[str(rho)])
        out[hid] = {"families": {f: _tq(c) for f, c in fams.items()}, "lines": {k: v for k, v in L.items() if k != "by_family"},
                    "lines_by_family": L["by_family"], "rule_rates": rates, "later_lines": later, "power": pw,
                    "power_haircut": {r: {k: (v * C.HAIRCUT if k in ("is", "ho_alone", "later_block") else v) for k, v in p.items()} for r, p in pw.items()}}
    return out


def main(parts: str = "abcd") -> dict:
    C.OUT.mkdir(parents=True, exist_ok=True)
    res = {"version": C.VERSION, "pins": C.pins()}
    C.log("building panel")
    built = D.build("bn")
    res["a"] = part_a(built)
    C.log("a done", res["a"]["rows_common"], res["a"]["rows_by_era"])
    res["b"] = part_b()
    C.log("b done", res["b"]["macropc_match"], res["b"]["btcnq2_match"], res["b"]["ledger_family"])
    import polars as pl

    F = pl.read_parquet(C.OUT / "panel.parquet")
    res["panel_sha"] = C.sha_file(C.OUT / "panel.parquet")
    res["cd"] = part_cd(F)
    # e: the later read's data path (lake Bybit bars and funding) exercised on 2026 data, counts only
    try:
        from datetime import UTC, datetime

        bl = D.build("lake", as_of=datetime(2026, 12, 28, tzinfo=UTC), end_ms=C.BN_END, fund_bn_arm=False)
        Fl = D.to_frame(bl["panel"])
        ml = D.rows_mask(Fl)
        res["e"] = {"coins": bl["info"], "rows_common": int(ml.sum()), "first_common": C.iso(Fl["t"].to_numpy()[ml][0]),
                    "rows_2026H2": int((ml & (Fl["t"].to_numpy() >= C.CUT)).sum()), "ok": bool(ml.sum() > 3000)}
    except Exception as ex:  # noqa: BLE001
        res["e"] = {"ok": False, "error": repr(ex)}
    C.log("e", res["e"].get("ok"), res["e"].get("rows_common"))
    a, b, cd = res["a"], res["b"], res["cd"]
    checks = {
        "rows_pooled_ok": a["har"]["pooled"]["n"] >= C.MIN_N["pooled"],
        "rows_ho_ok": a["har"]["HO"]["n"] >= C.MIN_N["HO"],
        "eras_ok": all(a["har"][e]["n"] >= C.MIN_N["era"] for e in C.IS_ERAS),
        "fund_coins_ok": a["nfund"]["min"] >= C.MIN_FUND_COINS,
        "ar_cols_ok": a["ncol_ar"]["min"] >= C.AR_MIN_COINS,
        "xasset_cols_ok": a["xncol"]["min"] >= C.XA_MIN_COLS and (a["regressors"]["xar1"].get("sd") or 0) > 0,
        "basket_ok": a["nbasket"]["min"] >= C.MIN_BASKET,
        "rb1_macropc": bool(b["macropc_match"]),
        "rb1_btcnq2": bool(b["btcnq2_match"]),
        "card_thresholds": bool(b["card_match"]),
        "ledger_family": bool(b["family_ok"]),
        "later_path_ok": bool(res["e"].get("ok")),
        "lines_size_ok": all(max(r["is_sup"] for r in cd[h]["rule_rates"].values()) <= 0.06 for h in C.XCOL),
    }
    res["checks"] = checks
    res["all_pass"] = all(checks.values())
    C.save("premise.json", res)
    C.log("premise", res["all_pass"], checks)
    return res


if __name__ == "__main__":
    main(*(sys.argv[1:2] or []))
