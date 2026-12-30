"""FUTCARRY premise D-FUTCARRY-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), with the exact check D-CME-ROLL, before registration.

No statistic of a MEC-CMEPERP-CARRY target is computed here: no mean of ln(F / P) changes, of the carry c or of the basis. The
premise reads the CME rows' QA flags, the dispersion of dx = d ln(F / P) (to find the settle minute and the roll row), the
interval design (dates, elapsed days, months), funding alone (a parent quantity), and simulated carry series.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 \
        --name futcarry -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.futcarry.premise [a b c d assemble | all]

a  Data inventory (every CME BTC file on disk), QA of BTC=F, D-CME-ROLL (settle minute over 61 CT minutes on Bybit 5m closes;
   the 1h / 5m identity at 15:00 CT; the roll row by contract month), and counts per era (valid rows, intervals, months, funding
   prints; Deribit coverage).
b  RB-1: the ideation pilot's counts (2,268 rows, zero-volume 3 / 6, funding prints); XFUND D-XFUND-4 (the CME-PERP-BTC row's
   basis vs perp and realised funding, IS / HO) by re-running xfund.cme; V1CCOST AUD-ER-FUND's mean funding paid per trade (IS /
   HO); DBTFUND's Deribit BTC 8h grid (FUNDDECAY's premise count); D-BOOKX-FAM's eigen numbers and ONC count; TRENDSR's V0
   per-instrument P&L summing to V0.
c  PS-1(d) and IP-1 for MEC-CMEPERP-CARRY: (1) a basis that converges exactly to the realised funding, put through the registered
   metric code on the real dates and funding, gives 0 (and a constant wedge delta gives delta); (2) simulated carry on the real
   interval design (month clusters, elapsed days) with AR(1) tracking noise at D-CME-ROLL's dispersion and a month-level wedge
   at the era's monthly funding dispersion: false-pass / false-contradiction rates and power at delta 0 / 2 / 4 / 6 %/yr per era,
   jointly and in HO; the 2027 later read's power on a one-year design.
d  D-FUT-NEFF design: units per era (instrument P&L streams, vol-scaled instrument returns, class P&Ls), weeks, VIX term-structure
   state counts, and the iid ceiling of each effective-number measure at the real (units, weeks) shape.
"""

from __future__ import annotations

import sys
from datetime import date

import numpy as np
import polars as pl

from . import common as C
from . import data as D
from . import roll as R

SEGS = ("E1", "E2", "GAP", "HO")


# ============================================================================ shared design
def design(p: pl.DataFrame, ft: np.ndarray, fr: np.ndarray) -> dict:
    """Interval design of the registered metric (no x used): valid consecutive rows on the same contract."""
    t = p["t"].to_numpy()
    con = D.contract_id(p["E"].to_list())
    v = p["valid"].to_numpy()
    zero = np.zeros(len(t))
    iv = C.carry_intervals(t, zero, con, v, ft, fr)        # x = 0: only the design and funding are used here
    ds = p["ds"].to_numpy()
    seg = np.array([C.era_of(ds[i]) for i in iv["i"]], dtype=object)
    return {"t0": iv["t0"], "t1": iv["t1"], "e": iv["e"], "fund": iv["fund"], "n_fund": iv["n_fund"], "seg": seg,
            "con": con[iv["i"]], "i": iv["i"]}


def base_panel():
    c = D.cme()
    b1 = D.perp_bars("1h")
    return c, b1, D.panel((15, 0), bars=b1, cme_df=c)


# ============================================================================ a
def inventory() -> dict:
    files = []
    for rel in ("data/research/cotx/raw/BTC_F.parquet", "data/research/trendsr/forward/raw/BTC_F.parquet",
                "data/research/trendsr/raw/BTC_F.parquet", "data/research/trendsr/forward/raw/ETH_F.parquet",
                "data/research/trendsr/raw/ETH_F.parquet", "data/research/xfund/cme_obs_BTC.parquet",
                "data/research/xfund/cme_obs_ETH.parquet"):
        p = C.ROOT / rel
        if p.is_file():
            d = pl.read_parquet(p)
            dc = "date" if "date" in d.columns else d.columns[0]
            files.append({"path": rel, "rows": d.height, "columns": d.columns, "first": str(d[dc].min()), "last": str(d[dc].max()),
                          "sha256": C.sha_file(p)})
        else:
            files.append({"path": rel, "missing": True})
    return {"files": files,
            "absent": ["CME BTC settlements by contract month (no expiry column anywhere; only the yfinance continuous BTC=F)",
                       "CME BTC open interest and volume by contract", "CME BTC intraday bars", "CME micro (MBT) series",
                       "CF Benchmarks BRR fixings"],
            "note": "STRANGE1 (D-STRANGE1-DATA) and XFUND (section 7) recorded the same gap: contract-level CME data is a paid, user-led download"}


def part_a() -> dict:
    c, b1, p = base_panel()
    b5 = D.perp_bars("5m")
    ms = R.minute_search(c, b5)
    p5 = D.panel((15, 0), bars=b5, cme_df=c)
    P1, P5 = p["P"].to_numpy(), p5["P"].to_numpy()
    both = np.isfinite(P1) & np.isfinite(P5)
    neq = both & (P1 != P5)
    rs = R.roll_scan(D.panel((15, 0), bars=b1, cme_df=c, drop_ltd=False))
    ft, fr = D.funding_bybit()
    dg = design(p, ft, fr)
    counts = {}
    for s in SEGS:
        m = dg["seg"] == s
        rows = p.filter(pl.Series([C.era_of(z) == s for z in p["ds"].to_list()]))
        counts[s] = {"rows": rows.height, "valid_rows": int(rows["valid"].sum()), "intervals": int(m.sum()),
                     "days": float(dg["e"][m].sum()), "months": int(len(np.unique(C.month_key(dg["t1"][m])))),
                     "contracts": int(len(np.unique(dg["con"][m]))), "funding_prints": int(dg["n_fund"][m].sum()),
                     "intervals_without_funding": int((dg["n_fund"][m] == 0).sum())}
    excl = {"ltd_rows": int(p["q_ltd"].sum()), "last_row": p.filter(pl.col("q_last"))["ds"].to_list(),
            "zero_volume": int(p["q_zero_vol"].sum()), "no_perp_bar": int((~np.isfinite(P1)).sum()),
            "no_perp_bar_from_2020-03-26": int(((~np.isfinite(P1)) & (p["ds"].to_numpy() >= "2020-03-26")).sum()),
            "bad_print": int((np.abs(np.nan_to_num(p["x"].to_numpy(), nan=0.0)) > C.BAD).sum()),
            "close_outside_kept": int((p["q_close_outside"].to_numpy() & p["valid"].to_numpy()).sum())}
    dt, dv = D.funding_deribit()
    out = {"inventory": inventory(), "qa": R.qa(c), "minute": ms, "identity_1h_5m": {"overlap": int(both.sum()), "equal": int((both & ~neq).sum()),
           "differ_dates": p.filter(pl.Series(neq))["ds"].to_list()}, "roll": rs, "counts": counts, "exclusions": excl,
           "funding": {"bybit_prints": int(len(ft)), "bybit_first": int(ft[0]), "bybit_last": int(ft[-1]),
                       "deribit_prints": int(len(dt)), "deribit_first": int(dt[0]), "deribit_last": int(dt[-1])}}
    C.save("premise_a.json", out)
    return out


# ============================================================================ b
def part_b() -> dict:
    out = {}
    c = D.cme()
    zv = c.filter(pl.col("q_zero_vol")).group_by(pl.col("date").dt.year()).len()
    out["pilot"] = {"rows": c.height, "first": str(c["date"].min()), "last": str(c["date"].max()),
                    "zero_vol_by_year": {str(a): int(b) for a, b in zv.sort("date").iter_rows()},
                    "funding_rows_raw": D.funding_bybit_raw_rows(), "funding_rows_dedup": int(len(D.funding_bybit()[0]))}
    # XFUND D-XFUND-4 (frozen code at its own as-of)
    import json

    from ai_trader.research.xfund import cme as XC

    o, excl = XC.observations("BTC")
    row = XC.perp_row("BTC", o)
    tab = json.loads((C.ROOT / "data/research/xfund/table.json").read_text(encoding="utf-8"))["rows"]["CME-PERP-BTC"]["extra"]
    stored = pl.read_parquet(C.ROOT / "data/research/xfund/cme_obs_BTC.parquet")
    same_obs = bool(stored.height == o.height and all(
        np.allclose(stored[col].to_numpy().astype(float), o[col].to_numpy().astype(float), equal_nan=True, rtol=0, atol=1e-12)
        for col in ("tau", "F", "P", "basis_perp_ann", "fund_to_expiry")))
    out["xfund"] = {"rebuilt": row.extra, "stored": tab, "obs_rows": o.height, "stored_obs_rows": stored.height, "obs_equal": same_obs,
                    "max_abs_diff_pct": max(abs(row.extra[s][k] - tab[s][k]) for s in ("IS", "HO") for k in tab[s])}
    # V1CCOST AUD-ER-FUND
    er = pl.read_parquet(C.ROOT / "data/research/v1ccost/er_fund.parquet")
    g = er.group_by("seg").agg(pl.col("F_R").mean().alias("mean"), pl.len().alias("n")).sort("seg")
    out["v1ccost"] = {r[0]: {"mean_F_R": r[1], "n": r[2]} for r in g.iter_rows()}
    btc = er.filter(pl.col("symbol") == "BTCUSDT")
    out["v1ccost"]["btc_trades"] = {"n": btc.height, "median_hold_days": float(btc["hold_h"].median() / 24),
                                     "mean_hold_days": float(btc["hold_h"].mean() / 24)}
    out["v1ccost"]["all_median_hold_days"] = float(er["hold_h"].median() / 24)
    # DBTFUND / FUNDDECAY Deribit 8h grid
    from ai_trader.research.dbtfund import common as DC
    from ai_trader.research.dbtfund import data as DD

    t1, v1 = DD.funding_1h("BTC")
    T, F8, info = DC.build_f8(t1, v1, DC.T_END)
    out["dbtfund_f8"] = {"grid_points": int(len(T)), "last": DC.iso(int(T[-1])) if hasattr(DC, "iso") else int(T[-1])}
    # D-BOOKX-FAM eigen numbers (ideation14.book helpers; the stored output is not touched)
    from ai_trader.research.bookx import book as B
    from ai_trader.research.bookx import streams as ST
    from ai_trader.research.ideation14 import book as IB

    W, meta = ST.load()
    W = W.loc[:B.END]
    rho, nz = IB._pair_rho(IB._weekly(W, meta))
    e1 = IB._eig_neff(rho)
    e2 = C.eig_neff(rho)
    onc = IB._onc_matrix(rho, 60)
    out["bookx_fam"] = {"n_streams": int(W.shape[1]), "pairs_set_to_zero": nz, "eig_ideation14": e1, "eig_futcarry": e2, "onc_n_eff": onc["n_eff"]}
    del W, rho
    # TRENDSR: V0 per-instrument P&L / prior NAV sums to V0
    import pandas as pd

    inst = pd.read_parquet(C.ROOT / "data/research/trendsr/inst_net_V0.parquet")
    nav = pd.read_parquet(C.ROOT / "data/research/trendsr/nav_V0.parquet")["nav"].shift(1)
    fut = pd.read_parquet(C.ROOT / "data/research/trendsr/daily_futures.parquet")
    s = (inst.sum(axis=1) / nav).reindex(fut.index)
    d = (s - fut["V0"]).abs()
    out["trendsr_v0"] = {"rows": int(fut["V0"].notna().sum()), "max_abs_diff": float(d[fut["V0"].notna()].max())}
    C.save("premise_b.json", out)
    return out


# ============================================================================ c
def sim_carry(dg_seg: dict, delta: float, s_w: float, rsd_dx: float, phi: float, rng) -> np.ndarray:
    """Simulated c on a segment's real interval design: (delta + w_month) x e / 365 - (eps_i - eps_{i-1}), eps AR(1) within each
    contract with sd(d eps) = rsd_dx, w_month ~ N(0, s_w^2) per calendar month (a basis that tracks funding up to a monthly wedge)."""
    e, mk, con = dg_seg["e"], dg_seg["mk"], dg_seg["con"]
    um, inv = np.unique(mk, return_inverse=True)
    w = rng.normal(0.0, s_w, len(um))[inv] if s_w > 0 else 0.0
    sig = rsd_dx / np.sqrt(2.0 * (1.0 - phi))
    n = len(e)
    eps_end = np.empty(n)
    eps_start = np.empty(n)
    prev_con, prev = None, 0.0
    for i in range(n):
        if con[i] != prev_con:                               # first interval of a contract: draw its start state
            prev = rng.normal(0.0, sig)
            prev_con = con[i]
        eps_start[i] = prev
        prev = phi * prev + rng.normal(0.0, sig * np.sqrt(1 - phi ** 2))
        eps_end[i] = prev
    return (delta + w) * e / 365.0 - (eps_end - eps_start)


def _rule(c, e, t1, seed, B=1000) -> tuple[bool, bool]:
    r = C.cell(c, e, t1, seed, B=B)
    return r["pass"], r["contra"]


def part_c(n_sim: int = 400) -> dict:
    c, b1, p = base_panel()
    ft, fr = D.funding_bybit()
    dg = design(p, ft, fr)
    pa = C.load("premise_a.json")
    rsd_dx = pa["roll"]["rsd_bp_away"] / 1e4
    out = {"rsd_dx": rsd_dx}
    # (1) exact convergence through the registered metric code (real dates, real contracts, real funding)
    t = p["t"].to_numpy()
    con = D.contract_id(p["E"].to_list())
    v = p["valid"].to_numpy()
    tau = p["tau"].to_numpy()
    from datetime import datetime, time
    te = np.array([int(datetime.combine(e_, time(16), C.LON).timestamp() * 1000) for e_ in p["E"].to_list()], dtype=np.int64)
    fut_f, _ = C.interval_funding(ft, fr, t, te)               # realised funding from t to the contract's final settlement
    conv = {}
    for delta in (0.0, 0.04):
        x = fut_f + delta * tau / 365.0
        iv = C.carry_intervals(t, x, con, v, ft, fr)
        segm = np.array([C.era_of(z) for z in p["ds"].to_numpy()[iv["i"]]], dtype=object)
        conv[str(delta)] = {s: C.ann_rate(iv["c"][segm == s], iv["e"][segm == s]) for s in SEGS}
    out["exact_convergence"] = conv
    # funding dispersion per segment (monthly annualised funding paid by a long; a parent quantity)
    s_w = {}
    for s in SEGS:
        m = dg["seg"] == s
        mk = C.month_key(dg["t1"][m])
        um, inv = np.unique(mk, return_inverse=True)
        f_m = 365.0 * np.bincount(inv, weights=dg["fund"][m]) / np.bincount(inv, weights=dg["e"][m])
        s_w[s] = float(np.std(f_m, ddof=1))
    out["monthly_funding_sd"] = s_w
    rng = np.random.default_rng(C.SEED + 3)
    power = {}
    for phi in (0.0, 0.8):
        for sw_case in ("zero", "funding_sd"):
            tab = {}
            for s in SEGS:
                m = dg["seg"] == s
                seg = {"e": dg["e"][m], "mk": C.month_key(dg["t1"][m]), "con": dg["con"][m]}
                t1s = dg["t1"][m]
                sw = 0.0 if sw_case == "zero" else s_w[s]
                row = {}
                for delta in (0.0, 0.02, 0.04, 0.06):
                    ps, cs = 0, 0
                    for k in range(n_sim):
                        cc = sim_carry(seg, delta, sw, rsd_dx, phi, rng)
                        a, b = _rule(cc, seg["e"], t1s, int(rng.integers(1 << 30)))
                        ps += a
                        cs += b
                    row[str(delta)] = {"pass": ps / n_sim, "contra": cs / n_sim}
                tab[s] = row
            for delta in ("0.0", "0.02", "0.04", "0.06"):
                tab.setdefault("joint_IS", {})[delta] = {"pass": tab["E1"][delta]["pass"] * tab["E2"][delta]["pass"],
                                                         "contra_any": 1 - (1 - tab["E1"][delta]["contra"]) * (1 - tab["E2"][delta]["contra"])}
            power[f"phi{phi}_{sw_case}"] = tab
    out["power"] = power
    # the later read (one year): E2's last 12 months of design re-used as a 2027 stand-in
    m = (dg["seg"] == "E2") & (dg["t1"] >= C.settle_ms(date(2024, 7, 1), (15, 0)))
    seg = {"e": dg["e"][m], "mk": C.month_key(dg["t1"][m]), "con": dg["con"][m]}
    later = {}
    for sw_case, sw in (("zero", 0.0), ("funding_sd_HO", s_w["HO"]), ("funding_sd_E2", s_w["E2"])):
        row = {}
        for delta in (0.0, 0.02, 0.04, 0.06):
            ps, cs = 0, 0
            for k in range(n_sim):
                cc = sim_carry(seg, delta, sw, rsd_dx, 0.8, rng)
                a, b = _rule(cc, seg["e"], dg["t1"][m], int(rng.integers(1 << 30)))
                ps += a
                cs += b
            row[str(delta)] = {"pass": ps / n_sim, "contra": cs / n_sim}
        later[sw_case] = row
    out["later_power"] = {"design": {"intervals": int(m.sum()), "months": int(len(np.unique(seg["mk"])))}, **later}
    C.save("premise_c.json", out)
    return out


# ============================================================================ d
def part_d(n_sim: int = 100) -> dict:
    from . import neff as N

    U = N.units()
    out = {"cells": {}}
    rng = np.random.default_rng(C.SEED + 4)
    for kind, X in U.items():
        for era in C.NEFF_ERAS:
            Wk = N.era_weekly(X, era)
            k, T = Wk.shape
            if k < 3:
                out["cells"][f"{kind}|{era}"] = {"units": int(k), "weeks": int(T)}
                continue
            ceil = []
            for _ in range(n_sim):
                Z = rng.standard_t(4, size=(T, k))
                rho = np.corrcoef(Z, rowvar=False)
                ceil.append(C.eig_neff(rho)["participation_ratio"])
            out["cells"][f"{kind}|{era}"] = {"units": int(k), "weeks": int(T), "iid_pr_ceiling_mean": float(np.mean(ceil)),
                                             "iid_pr_ceiling_p05": float(np.percentile(ceil, 5))}
    out["vix_state_days"] = N.vix_state_counts()
    C.save("premise_d.json", out)
    return out


# ============================================================================ assemble
FILES = ["data/research/cotx/raw/BTC_F.parquet", "data/research/trendsr/inst_net_V0.parquet", "data/research/trendsr/nav_V0.parquet",
         "data/research/trendsr/daily_futures.parquet", "data/raw/ext/IDX_VIX_1d.parquet", "data/raw/ext/IDX_VIX3M_1d.parquet",
         "data/research/v1ccost/er_fund.parquet", "data/research/xfund/cme_obs_BTC.parquet"]


def assemble() -> dict:
    from . import data as D_
    from . import later as L
    from . import neff as N
    from . import roll as R_
    from . import run as RUN

    a, b, c, d = (C.load(f"premise_{k}.json") for k in "abcd")
    x = b["xfund"]
    checks = {
        "a_minute_is_15_00_CT": a["minute"]["best"]["ct"] == "15:00",
        "a_minute_margin_gt_1.3": a["minute"]["ratio_second_to_best"] > 1.3,
        "a_1h_equals_5m_99pct": a["identity_1h_5m"]["equal"] / a["identity_1h_5m"]["overlap"] > 0.99,
        "a_roll_jumps_at_k0_k1_only": sum(a["roll"]["big_argmax_k_dist"][k] for k in ("0", "1")) >= 0.9 * a["roll"]["n_big"],
        "a_eras_have_intervals": all(a["counts"][s]["intervals"] >= 60 for s in ("E1", "E2", "HO")),
        "b_pilot_rows_2268": b["pilot"]["rows"] == 2268,
        "b_pilot_zero_vol_3_6": b["pilot"]["zero_vol_by_year"] == {"2018": 3, "2025": 6},
        "b_xfund_obs_equal": bool(x["obs_equal"]),
        "b_xfund_numbers_exact": x["max_abs_diff_pct"] < 1e-9,
        "b_v1ccost_is": abs(b["v1ccost"]["IS"]["mean_F_R"] - 0.0504) < 5e-5 and b["v1ccost"]["IS"]["n"] == 4597,
        "b_v1ccost_ho": abs(b["v1ccost"]["HO"]["mean_F_R"] - 0.0185) < 5e-5 and b["v1ccost"]["HO"]["n"] == 344,
        "b_dbtfund_f8_8305": b["dbtfund_f8"]["grid_points"] == 8305,
        "b_bookx_pr_51.52": abs(b["bookx_fam"]["eig_ideation14"]["participation_ratio"] - 51.52408380504495) < 1e-6,
        "b_bookx_entropy_99.23": abs(b["bookx_fam"]["eig_ideation14"]["entropy_neff"] - 99.23321063497988) < 1e-6,
        "b_bookx_onc_56": b["bookx_fam"]["onc_n_eff"] == 56,
        "b_eig_neff_copy_equal": abs(b["bookx_fam"]["eig_futcarry"]["participation_ratio"] - b["bookx_fam"]["eig_ideation14"]["participation_ratio"]) < 1e-9,
        "b_trendsr_v0_sum": b["trendsr_v0"]["max_abs_diff"] < 1e-12,
        "c_exact_convergence_zero": all(abs(v) < 1e-12 for v in c["exact_convergence"]["0.0"].values() if v is not None),
        "c_constant_wedge_recovered": all(abs(v - 0.04) < 1e-12 for v in c["exact_convergence"]["0.04"].values() if v is not None),
        "c_false_pass_le_5pct": all(c["power"][k][s]["0.0"]["pass"] <= 0.05 for k in c["power"] for s in ("E1", "E2", "HO")),
        "d_units_present": all(d["cells"].get(f"inst|{e}", {}).get("units", 0) >= 30 for e in ("N1", "N2")),
    }
    pins = {f"{m.__name__}.{f}": C.src_sha(getattr(m, f)) for m, fs in (
        (C, ("cme_ltd", "front_expiry", "settle_ms", "era_of", "interval_funding", "carry_intervals", "ann_rate", "month_key", "cluster_boot",
             "nw_se_ratio", "cell", "verdicts", "eig_neff")),
        (D_, ("cme", "perp_bars", "at_times", "funding_bybit", "funding_deribit", "panel", "contract_id")),
        (R_, ("rsd", "offsets", "minute_search", "roll_scan")),
        (RUN, ("carry", "arms", "main")), (N, ("units", "era_weekly", "cell", "run", "vix_state_counts")), (L, ("read",))) for f in fs}
    out = {"checks": checks, "all_pass": all(checks.values()), "sha256": {f: C.sha_file(C.ROOT / f) for f in FILES}, "pins": pins,
           "version": C.VERSION}
    C.save("premise.json", out)
    return out


def main(argv: list[str]) -> int:
    parts = argv or ["all"]
    if "all" in parts:
        parts = ["a", "b", "c", "d", "assemble"]
    for k in parts:
        C.log("part", k)
        r = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "assemble": assemble}[k]()
        if k == "assemble":
            C.log("all_pass", r["all_pass"], [n for n, v in r["checks"].items() if not v])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
