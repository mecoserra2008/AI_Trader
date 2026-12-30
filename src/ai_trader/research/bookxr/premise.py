"""BOOKXR premise D-BOOKXR-P (charter v4 PS-1 / PS-1(d) / RB-1 / IP-1), committed alone before the registration.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name bookxr --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookxr.premise [a b c d e f g]

Parts (each writes data/research/bookxr/premise_<part>.json; `run` with no part runs all and writes premise.json):
  a  RB-1: book_daily_v1c (v1c, v1cP) rebuilt with bookv1.v1c.books; D-V1CP-STRESS's IS daily all-days r rebuilt with its code;
     V11's IS Sharpe (D-V11-PARAM official 0.5663) rebuilt from trendsr daily_futures; the BOOKX streams V11_trendonly and
     WS16|spec_a|ETHUSDT equal this module's readers; D-DDMETH's thresholds (A / B / B5 / B10 / B40 / C / BPW, and E on the first
     pair) rebuilt for the first stream's pairs with killfut.ddmeth's code and seeds.
  b  PS-1 (b) proxy: spec A on Binance ETHUSDT spot against the Bybit ETHUSDT perp on 4h bars 2021-04-01 .. 12-31 (stated
     tolerance: entry-state agreement >= 0.90 and signal Pearson >= 0.90).
  c  D-V11-PRE05-QA (the REP-V11-PRE05 gate): V11 / inst_net_V0 activity per year 2000-2005, the engine warm-up, the selection
     windows of TRENDSR, D-V11-PARAM, V11U and BOOKV1.
  d  counts (no outcome): REP-V1CP-CORR17 days (IS, HO, VIX > 30, bridge), AUD-V1CP-VOLX days and months per era, D-DDMETH-LONG
     origins and pairs per series, D-FUTCOST-AR markets and rows per era.
  e  PS-1(d) null simulations: two independent trend streams on the real calendars (GARCH(1,1)-t, BOOK_V1 vol scaling) give rho 0
     with the HAC / bootstrap intervals at nominal width; planted rho 0.05 / 0.10 / 0.15 / 0.20; the vol ratio on a constant-vol
     null is 1 (and the lagged-scaler null); power for every registered cell.
  f  IP-1 decisions and the later read's pins.
No REP-V1CP-CORR17 or AUD-V1CP-VOLX statistic is computed on the real outcome here.
"""

from __future__ import annotations

import gc
import math
import sys

import numpy as np
import pandas as pd

from . import common as C
from . import data as D


# ================================================================================================ a: RB-1
def part_a() -> dict:
    from ai_trader.research.bookv1 import v1c as VC
    from ai_trader.research.ideation13 import v11param as VP
    from ai_trader.research.ideation14 import book as IB

    out = {}
    bd = D.book_daily()
    for col, vb in (("v1cP", "v1bP"), ("v1c", "v1b")):
        bk = VC.books(vb)
        x = bk["v1c"].reindex(bd.index)
        out[f"book_daily_{col}"] = {"max_abs": float((x - bd[col]).abs().max()), "days": int(len(bd)), "first": str(bd.index[0].date()), "last": str(bd.index[-1].date())}
        if col == "v1cP":
            d = pd.DataFrame({"c": bk["contrib_CRYPTO"], "f": bk["contrib_FUT"]}).loc[IB.IS_B[0]:IB.IS_B[1]].fillna(0.0)
            st = IB._stats(d["c"].to_numpy(float), d["f"].to_numpy(float), np.ones(len(d), bool))
            ref = C.load_ref_stress()
            out["d_v1cp_stress_is_all"] = {"r": st["r"], "ref": ref, "n": st["n"], "abs_diff": abs(st["r"] - ref)}
        del bk
        gc.collect()
    f = pd.read_parquet(C.R / "trendsr" / "daily_futures.parquet")["V11_trendonly"]
    sh = VP.sharpe(VP.seg(f, "IS"))
    ref = C.load_ref_v11()
    out["v11_is_sharpe"] = {"sharpe": sh, "ref": ref, "abs_diff": abs(sh - ref)}
    # BOOKX streams equal this module's readers
    st = pd.read_parquet(C.R / "bookx" / "streams.parquet", filters=[("sid", "in", ["TRENDSR|FUT|V11_trendonly", "WS16|spec_a|ETHUSDT"])])
    for sid, s_mine in (("TRENDSR|FUT|V11_trendonly", D.v11()), ("WS16|spec_a|ETHUSDT", D.eth_perp_daily())):
        g = st[st.sid == sid].set_index("date")["r"].sort_index()
        g.index = pd.DatetimeIndex(g.index)
        j = pd.concat([g.rename("bx"), s_mine.rename("me")], axis=1).dropna()
        out[f"bookx_{sid}"] = {"rows_bookx": int(len(g)), "rows_joined": int(len(j)), "max_abs": float((j.bx - j.me).abs().max()) if len(j) else None,
                               "bookx_first": str(g.index.min().date()), "bookx_last": str(g.index.max().date())}
    out["ddmeth"] = rb_ddmeth()
    ok = (out["book_daily_v1cP"]["max_abs"] < 1e-12 and out["book_daily_v1c"]["max_abs"] < 1e-12 and out["d_v1cp_stress_is_all"]["abs_diff"] < 1e-12
          and out["v11_is_sharpe"]["abs_diff"] < 1e-12 and all(out[f"bookx_{s}"]["max_abs"] is not None and out[f"bookx_{s}"]["max_abs"] < 1e-12
                                                                for s in ("TRENDSR|FUT|V11_trendonly", "WS16|spec_a|ETHUSDT")) and out["ddmeth"]["ok"])
    out["ok"] = bool(ok)
    C.save("premise_a.json", out)
    return out


def rb_ddmeth() -> dict:
    """D-DDMETH's per-pair thresholds rebuilt for the first stream's pairs (killfut.ddmeth.pairs' loop body, same seeds)."""
    from numpy.lib.stride_tricks import sliding_window_view

    from ai_trader.research.bookx import book as B
    from ai_trader.research.bookx import streams as ST
    from ai_trader.research.ideation14 import book as IB
    from ai_trader.research.killfut import ddmeth as DM

    P = pd.read_parquet(C.R / "killfut" / "ddmeth_pairs.parquet")
    sid0 = P["sid"].iloc[0]
    ref = P[P.sid == sid0]
    W, meta = ST.load()
    W = W.loc[:B.END]
    V = B.vol_scale(W[[sid0]], B.kind_of(meta.loc[[sid0]]))
    first, last = pd.Timestamp(meta.loc[sid0, "first"]), pd.Timestamp(meta.loc[sid0, "last"])
    idx = W.index
    span = (idx >= first) & (idx <= last)
    x_all = V[sid0].fillna(0.0).where(span).to_numpy(float)
    del W, V
    gc.collect()
    pos = {d: i for i, d in enumerate(idx)}
    cache = {b: DM._idx(b) for b in (20.0, 5.0, 10.0, 40.0, 1.0)}
    rng_e = np.random.default_rng(DM.C.SEED + 32)
    diffs, n, e_first = [], 0, None
    for k, o in enumerate(ref["origin"]):
        lo, hi = o - pd.Timedelta(days=DM.TRAIL), o + pd.Timedelta(days=181)
        i0, io, ih = pos[lo], pos[o], pos[hi]
        tr = np.nan_to_num(x_all[i0:io])
        fw = np.nan_to_num(x_all[io:ih + 1])
        wA = IB._wdd(sliding_window_view(tr, DM.H))
        dists = {"A": wA, "B": IB._wdd(tr[cache[20.0]]), "B5": IB._wdd(tr[cache[5.0]]), "B10": IB._wdd(tr[cache[10.0]]), "B40": IB._wdd(tr[cache[40.0]]),
                 "C": IB._wdd(tr[cache[1.0]])}
        pb = DM.pw_block(tr)
        if float(pb) not in cache:
            cache[float(pb)] = DM._idx(float(pb))
        dists["BPW"] = IB._wdd(tr[cache[float(pb)]])
        row = ref.iloc[k]
        real = float(IB._wdd(fw))
        diffs.append(abs(real - row["real"]))
        for m, dv in dists.items():
            for lv in DM.LEVELS:
                diffs.append(abs(float(np.quantile(dv, lv)) - row[f"q{round(lv * 100)}_{m}"]))
            diffs.append(abs(float(np.mean(dv < real)) - row[f"pit_{m}"]))
        if k == 0:     # E draws from a generator shared across pairs: only the very first pair is reproducible alone
            mu, sd = float(tr.mean()), float(tr.std(ddof=1))
            _ = DM.garch_sim  # method D is not reproduced (its generator state depends on every earlier fit)
            dE = IB._wdd(mu + sd * rng_e.standard_normal((DM.NSIM, DM.H)))
            e_first = abs(float(np.quantile(dE, 0.95)) - row["q95_E"])
        n += 1
    mx = float(max(diffs)) if diffs else None
    return {"sid": sid0, "pairs": n, "max_abs_diff": mx, "E_first_pair_abs_diff": e_first, "methods": ["A", "B", "B5", "B10", "B40", "C", "BPW", "E(first pair)"],
            "ok": bool(n > 0 and mx is not None and mx < 1e-12 and e_first is not None and e_first < 1e-12)}


# ================================================================================================ b: spot proxy
def entry_state(s: np.ndarray, theta: float = 0.3) -> np.ndarray:
    return np.where(s > theta, 1, np.where(s < -theta, -1, 0))


def part_b() -> dict:
    sp = D.eth_spot()
    ps = D.eth_perp_sig()
    a = sp["sig"].set_index("close_ts")["sig"]
    b = ps.set_index("close_ts")["sig"]
    j = pd.concat([a.rename("spot"), b.rename("perp")], axis=1).dropna()
    w = j.loc[C.OVERLAP[0]:C.OVERLAP[1] + pd.Timedelta(days=1)]
    w0 = j.loc[C.OVERLAP_STATED[0]:C.OVERLAP_STATED[1] + pd.Timedelta(days=1)]
    full = j.loc[:pd.Timestamp("2026-07-31")]
    mon = j.loc[:"2021-12-31"].assign(a=lambda x: entry_state(x.spot.to_numpy()) == entry_state(x.perp.to_numpy()))
    by_month = {str(k.date())[:7]: {"bars": int(len(g)), "state_agree": float(g["a"].mean()),
                                    "pearson": float(np.corrcoef(g.spot, g.perp)[0, 1]) if g.spot.std() > 0 and g.perp.std() > 0 else None}
                for k, g in mon.groupby(pd.Grouper(freq="MS")) if len(g)}
    def stats(x):
        return {"bars": int(len(x)), "state_agree": float(np.mean(entry_state(x.spot.to_numpy()) == entry_state(x.perp.to_numpy()))),
                "pearson": float(np.corrcoef(x.spot, x.perp)[0, 1]), "sign_agree": float(np.mean(np.sign(x.spot) == np.sign(x.perp)))}
    out = {"window": [str(C.OVERLAP[0].date()), str(C.OVERLAP[1].date())], "overlap": stats(w), "arm_full_overlap": stats(full),
           "first_form": {"window": [str(C.OVERLAP_STATED[0].date()), str(C.OVERLAP_STATED[1].date())], **stats(w0),
                          "pass": bool(stats(w0)["state_agree"] >= C.TOL_SIGN and stats(w0)["pearson"] >= C.TOL_CORR)},
           "by_month_2021": by_month, "warmup_days": C.WARMUP_D,
           "tolerance": {"state_agree": C.TOL_SIGN, "pearson": C.TOL_CORR}, "spot_meta": {k: v for k, v in sp.items() if k not in ("daily", "sig", "mean_r")},
           "perp_sig_first": str(b.index.min()), "perp_sig_last": str(b.index.max())}
    out["ok"] = bool(out["overlap"]["state_agree"] >= C.TOL_SIGN and out["overlap"]["pearson"] >= C.TOL_CORR)
    C.save("premise_b.json", out)
    return out


# ================================================================================================ c: D-V11-PRE05-QA
def part_c() -> dict:
    from ai_trader.research.ideation13 import v11param as VP
    from ai_trader.research.trendsr import data as TD
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as TR
    from ai_trader.research.v11u import common as UC

    inst = pd.read_parquet(C.R / "trendsr" / "inst_net_V0.parquet")
    nz = inst.abs() > 0
    per_year = {int(y): int(g.any().sum()) for y, g in nz.loc[:"2005-12-31"].groupby(nz.loc[:"2005-12-31"].index.year)}
    f = pd.read_parquet(C.R / "trendsr" / "daily_futures.parquet")
    v = f["V11_trendonly"]
    nzv = v[v.fillna(0).abs() > 0]
    first_trade = {c: str(nz.index[nz[c].to_numpy()].min().date()) for c in inst.columns if nz[c].any()}
    # first session at which each tier-F/S market has MIN_SESSIONS sessions on or after trendsr.run.START (2000-01-01)
    elig = {}
    for code, (tk, _cls, tier, *_r) in TD.UNIVERSE.items():
        if tk is None or tier not in "FS":
            continue
        px = TD.load_px(tk)
        if px is None:
            continue
        ix = px.index[px.index >= TR.START]
        elig[code] = {"data_first": str(px.index.min().date()), "first_used": str(ix.min().date()) if len(ix) else None,
                      "session_1280": str(ix[E.MIN_SESSIONS - 1].date()) if len(ix) >= E.MIN_SESSIONS else None}
    eligible_pre05 = sorted(k for k, x in elig.items() if x["session_1280"] and x["session_1280"] < "2005-01-01")
    out = {"inst_net_V0_rows_first": str(inst.index.min().date()), "instruments_trading_per_year": per_year,
           "daily_futures_first_row": str(f.index.min().date()), "v11_first_valid": str(v.first_valid_index().date()), "v11_first_nonzero": str(nzv.index.min().date()),
           "v11_nonzero_days_before_2005": int((nzv.index < pd.Timestamp("2005-01-01")).sum()), "first_trade_by_instrument": first_trade,
           "engine_min_sessions": int(E.MIN_SESSIONS), "frames_start": str(TR.START.date()), "markets_eligible_before_2005": eligible_pre05, "eligibility": elig,
           "selection_windows": {"D-V11-PARAM": [str(VP.IS0.date()), str(VP.IS1.date())], "V11U": [str(UC.IS0.date()), str(UC.IS1.date())],
                                 "TRENDSR_cut": str(TD.CUTOFF.date()), "BOOKV1_IS": ["2021-01-01", "2026-06-30"],
                                 "BOOK_V1_doc": "V11 row starts 2005-01 (docs/BOOK_V1.md section 3)"}}
    used = out["v11_nonzero_days_before_2005"] > 0 or any(per_year.get(y, 0) > 0 for y in range(2000, 2005))
    out["years_2000_2004_used_by_selection"] = bool(used and any(w[0] < "2005-01-01" for w in (out["selection_windows"]["D-V11-PARAM"], out["selection_windows"]["V11U"])))
    out["v11_return_exists_2000_2004"] = bool(used)
    out["rep_v11_pre05"] = ("void: no V11 return exists in 2000-01 .. 2005-02 with frozen parameters (the engine needs 1,280 sessions "
                            "and every frame starts 2000-01-01, so the first trade is 2005-01-04); a test needs either a V11 parameter change "
                            "(min_sessions) or pre-2000 futures data (a download): both are outside this block") if not used else "testable"
    out["ok"] = True          # a QA count; its outcome gates REP-V11-PRE05, it does not fail the premise
    C.save("premise_c.json", out)
    return out


# ================================================================================================ d: counts
def corr17_frame() -> pd.DataFrame:
    """Vol-scaled daily streams on the calendar grid: crypto = spec A on Binance ETHUSDT spot (from 2017-08-31), FUT = V11; the HO
    crypto stream is WS16|spec_a|ETHUSDT (Bybit perp, CMP cache); BTC EWMAC arm; VIX close (ffilled)."""
    cs = D.eth_spot()["daily"]
    cs.index = pd.DatetimeIndex(cs.index)
    cp = D.eth_perp_daily()
    cp.index = pd.DatetimeIndex(cp.index)
    fu = D.v11()
    bt = D.btc_ewmac_daily()
    df = pd.DataFrame({"spot_raw": cs, "perp_raw": cp, "fut_raw": fu, "btc_raw": bt})
    for k in ("spot", "perp", "fut", "btc"):
        s = df[f"{k}_raw"].dropna()
        df[k] = D.vol_scaled(s).reindex(df.index)
    df["vix"] = D.vix().reindex(df.index)
    return df


def part_d() -> dict:
    df = corr17_frame()
    is_ = df.loc[C.IS17[0]:C.IS17[1]]
    ho = df.loc[C.HO17[0]:C.HO17[1]]
    br = df.loc[C.BRIDGE[0]:C.BRIDGE[1]]
    both = lambda x, a, b: x[[a, b]].dropna()  # noqa: E731
    out = {"corr17": {"is_days_calendar": int(len(is_)), "is_days_both": int(len(both(is_, "spot", "fut"))), "is_first_both": str(both(is_, "spot", "fut").index.min().date()),
                      "is_vix30_days": int((is_.loc[both(is_, "spot", "fut").index, "vix"] > C.VIX_BAR).sum()),
                      "is_vix30_by_year": {int(y): int(v) for y, v in (is_["vix"] > C.VIX_BAR).groupby(is_.index.year).sum().items()},
                      "is_btc_arm_days": int(len(both(is_, "btc", "fut"))), "ho_days_both": int(len(both(ho, "perp", "fut"))),
                      "ho_last": str(both(ho, "perp", "fut").index.max().date()), "bridge_days_perp": int(len(both(br, "perp", "fut"))),
                      "bridge_days_spot": int(len(both(br, "spot", "fut"))), "fut_zero_share_is": float((is_["fut_raw"] == 0).mean()),
                      "spot_zero_share_is": float((is_["spot_raw"] == 0).mean())}}
    bd = D.book_daily()
    from ai_trader.research.ideation14 import book as IB

    an, _ = IB.analog_parts(0.0)
    an = an.copy()
    an.index = pd.DatetimeIndex(an.index)
    first_an = an[an.abs() > 0].index.min()
    v = {}
    for name, s in (("v1cP", bd["v1cP"]), ("analog", an)):
        for e, (a, b) in (("A", C.ERA_A), ("B", C.ERA_B), ("HO", C.HO_V)):
            x = s.loc[a:b].dropna()
            v[f"{name}_{e}"] = {"days": int(len(x)), "months": int(len(np.unique(C.month_blocks(x.index)))), "first": str(x.index.min().date()) if len(x) else None,
                                "last": str(x.index.max().date()) if len(x) else None, "zero_days": int((x == 0).sum())}
    out["volx"] = {"cells": v, "analog_first_nonzero": str(first_an.date()), "analog_last": str(an.index.max().date())}
    from . import run as RN

    out["ddmeth_long"] = RN.ddl_counts()
    out["futcost"] = RN.futcost_counts()
    out["ok"] = bool(out["corr17"]["is_days_both"] >= 1000 and out["corr17"]["ho_days_both"] >= 120 and all(v[k]["days"] >= 120 for k in v))
    C.save("premise_d.json", out)
    return out


# ================================================================================================ e: PS-1(d)
def garch_t(n: int, rng: np.random.Generator, sd: float = 1.0, alpha: float = 0.10, beta: float = 0.85, nu: float = 5.0) -> np.ndarray:
    """GARCH(1,1) with standardised Student-t(nu) shocks and unconditional sd `sd` (burn-in 250)."""
    om = (1 - alpha - beta) * sd**2
    s2 = sd**2
    tsc = math.sqrt((nu - 2) / nu)
    out = np.empty(n + 250)
    for t in range(n + 250):
        e = math.sqrt(s2) * rng.standard_t(nu) * tsc
        out[t] = e
        s2 = om + alpha * e * e + beta * s2
    return out[250:]


def _stream(n: int, mask_trading: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    x = garch_t(n, rng, sd=0.01)
    if mask_trading is not None:
        x = np.where(mask_trading, x, 0.0)
    return x


def corr_world(idx: pd.DatetimeIndex, fut_mask: np.ndarray, rho: float, rng: np.random.Generator, reps: int, warm: int = 400) -> dict:
    """Two trend streams on the real calendar: crypto every day, FUT only on its trading days (zeros elsewhere, as V11 on the
    calendar grid), shocks correlated rho on FUT trading days; both BOOK_V1 vol-scaled over a warm-up; corr_equiv on the window."""
    n = len(idx) + warm
    fm = np.r_[np.arange(warm) % 7 < 5, fut_mask]
    rs = min(rho / math.sqrt(max(fut_mask.mean(), 1e-9)), 0.99)     # shock correlation on FUT days giving calendar correlation rho
    a = garch_t(n, rng, sd=0.01)
    z = garch_t(n, rng, sd=0.01)
    b = np.where(fm, rs * a + math.sqrt(1 - rs**2) * z, 0.0)
    full = pd.date_range(end=idx[-1], periods=n, freq="D")
    va = D.vol_scaled(pd.Series(a, index=full)).to_numpy()[warm:]
    vb = D.vol_scaled(pd.Series(b, index=full)).to_numpy()[warm:]
    ok = np.isfinite(va) & np.isfinite(vb)
    return C.corr_equiv(va[ok], vb[ok], reps=reps, seed=int(rng.integers(1 << 30)))


def corr_sims(idx: pd.DatetimeIndex, fut_mask: np.ndarray, seed: int, sims: int = 200, reps: int = 300) -> dict:
    out = {}
    for rho in (0.0, 0.05, 0.10, 0.15, 0.20):
        rng = np.random.default_rng(seed + int(rho * 100))
        res = [corr_world(idx, fut_mask, rho, rng, reps) for _ in range(sims)]
        r = np.array([x["r"] for x in res])
        se = np.array([x["hac_se"] for x in res])
        bsd = np.array([x["boot_sd"] for x in res])
        cov_h = np.mean([x["ci90_hac"][0] <= rho <= x["ci90_hac"][1] for x in res])
        cov_b = np.mean([x["ci90_boot"][0] <= rho <= x["ci90_boot"][1] for x in res])
        out[f"rho_{rho:.2f}"] = {"sims": sims, "mean_r": float(r.mean()), "sd_r": float(r.std()), "mean_hac_se": float(se.mean()), "mean_boot_sd": float(bsd.mean()),
                                 "width_ratio_hac": float(se.mean() / r.std()), "width_ratio_boot": float(bsd.mean() / r.std()),
                                 "coverage90_hac": float(cov_h), "coverage90_boot": float(cov_b),
                                 "pass_rate": float(np.mean([x["pass"] for x in res])), "contra_rate": float(np.mean([x["contra"] for x in res]))}
    return out


def vol_world(n: int, k: float, rng: np.random.Generator, reps: int, lagged: bool = False) -> dict:
    sd = C.TGT / C.ANN * k
    if lagged:     # the book's rule on a GARCH stream: position = TGT / sd_60 lagged one day (cap 4), applied to a unit-vol stream
        x = garch_t(n + 300, rng, sd=0.02, alpha=0.08, beta=0.90)
        s = pd.Series(x).rolling(60, min_periods=20).std().shift(1)
        lev = (C.TGT / C.ANN / s).clip(upper=4.0)
        y = (lev * pd.Series(x)).to_numpy()[300:] * k
    else:
        y = garch_t(n, rng, sd=sd)
    idx = pd.date_range("2021-01-01", periods=n, freq="D")
    return C.vol_ratio_test(y, idx, reps=reps, seed=int(rng.integers(1 << 30)))


WORLDS = ("const_1.00", "const_1.10", "const_0.90", "const_1.30", "lagged_scaler", "lagged_scaler_1.30", "lagged_scaler_0.80")


def vol_sims(lengths: dict, seed: int, sims: int = 200, reps: int = 300) -> dict:
    out = {}
    for world, k, lag in (("const_1.00", 1.0, False), ("const_1.10", 1.10, False), ("const_0.90", 0.90, False), ("const_1.30", 1.30, False),
                          ("lagged_scaler", 1.0, True), ("lagged_scaler_1.30", 1.30, True), ("lagged_scaler_0.80", 0.80, True)):
        o = {}
        for name, n in lengths.items():
            rng = np.random.default_rng(seed + 100 * WORLDS.index(world) + list(lengths).index(name))
            res = [vol_world(n, k, rng, reps, lag) for _ in range(sims)]
            o[name] = {"mean_ratio": float(np.mean([x["ratio"] for x in res])), "sd_ratio": float(np.std([x["ratio"] for x in res])),
                       "mean_boot_width": float(np.mean([x["ci90_boot"][1] - x["ci90_boot"][0] for x in res])),
                       "coverage90_boot": float(np.mean([x["ci90_boot"][0] <= k <= x["ci90_boot"][1] for x in res])) if not lag else None,
                       "pass_rate": float(np.mean([x["pass"] for x in res])), "contra_rate": float(np.mean([x["contra"] for x in res])),
                       "pass_vec": [bool(x["pass"]) for x in res]}
        if {"A", "B"} <= set(o):
            o["IS_joint_pass"] = float(np.mean(np.array(o["A"]["pass_vec"]) & np.array(o["B"]["pass_vec"])))
        for name in lengths:
            o[name].pop("pass_vec")
        out[world] = o
    return out


def part_e() -> dict:
    d = C.load("premise_d.json")
    df = corr17_frame()
    is_ = df.loc[C.IS17[0]:C.IS17[1]][["spot", "fut", "fut_raw"]].dropna()
    ho = df.loc[C.HO17[0]:C.HO17[1]][["perp", "fut", "fut_raw"]].dropna()
    # the FUT calendar mask (non-zero V11 days) is the design, not an outcome; no crypto value enters the simulation
    out = {"corr17_IS": corr_sims(is_.index, (is_["fut_raw"] != 0).to_numpy(), C.SEED + 100),
           "corr17_HO": corr_sims(ho.index, (ho["fut_raw"] != 0).to_numpy(), C.SEED + 200)}
    C.log("[premise e] corr sims done")
    cells = d["volx"]["cells"]
    lengths = {"A": cells["v1cP_A"]["days"], "B": cells["v1cP_B"]["days"], "HO": cells["v1cP_HO"]["days"],
               "A_analog": cells["analog_A"]["days"]}
    out["volx"] = vol_sims(lengths, C.SEED + 300)
    out["checks"] = {
        "corr_null_mean_abs_lt_0.01": bool(abs(out["corr17_IS"]["rho_0.00"]["mean_r"]) < 0.01 and abs(out["corr17_HO"]["rho_0.00"]["mean_r"]) < 0.02),
        "corr_hac_width_nominal": bool(0.8 <= out["corr17_IS"]["rho_0.00"]["width_ratio_hac"] <= 1.25 and 0.8 <= out["corr17_HO"]["rho_0.00"]["width_ratio_hac"] <= 1.25),
        "corr_boot_width_nominal": bool(0.8 <= out["corr17_IS"]["rho_0.00"]["width_ratio_boot"] <= 1.25),
        "corr_size_at_band_le_0.10": bool(out["corr17_IS"]["rho_0.15"]["pass_rate"] <= 0.10 and out["corr17_HO"]["rho_0.15"]["pass_rate"] <= 0.10),
        "vol_null_ratio_1": bool(abs(out["volx"]["const_1.00"]["A"]["mean_ratio"] - 1) < 0.03 and abs(out["volx"]["const_1.00"]["B"]["mean_ratio"] - 1) < 0.03),
        "vol_false_pass_at_1.30_le_0.10": bool(max(out["volx"]["lagged_scaler_1.30"][k]["pass_rate"] for k in ("A", "B", "HO")) <= 0.10),
        "vol_false_pass_at_1.30_garch_t5_joint_le_0.10": bool(out["volx"]["const_1.30"]["IS_joint_pass"] <= 0.10),
    }
    out["power"] = {"REP-V1CP-CORR17": {"IS": out["corr17_IS"]["rho_0.00"]["pass_rate"], "HO": out["corr17_HO"]["rho_0.00"]["pass_rate"],
                                        "IS_at_0.05": out["corr17_IS"]["rho_0.05"]["pass_rate"], "HO_at_0.05": out["corr17_HO"]["rho_0.05"]["pass_rate"]},
                    "AUD-V1CP-VOLX": {"IS_joint_lagged_scaler": out["volx"]["lagged_scaler"].get("IS_joint_pass"), "HO_lagged_scaler": out["volx"]["lagged_scaler"]["HO"]["pass_rate"],
                                      "IS_joint_garch_t5_1.00": out["volx"]["const_1.00"].get("IS_joint_pass"), "HO_garch_t5_1.00": out["volx"]["const_1.00"]["HO"]["pass_rate"]}}
    out["ok"] = bool(all(out["checks"].values()))
    C.save("premise_e.json", out)
    return out


# ================================================================================================ f: IP-1 and pins
def part_f() -> dict:
    from . import later as L

    e = C.load("premise_e.json")
    pw = e["power"]
    out = {"ip1": {"REP-V1CP-CORR17": {"ho_power": pw["REP-V1CP-CORR17"]["HO"], "later_read": "REP-V1CP-CORR17-L" if pw["REP-V1CP-CORR17"]["HO"] < 0.5 else None},
                   "AUD-V1CP-VOLX": {"ho_power": pw["AUD-V1CP-VOLX"]["HO_lagged_scaler"],
                                     "later_read": ("AUD-V1CP-VOL-L (BOOKFWD, registered; the same ratio and band on v1c' 2027 H1) covers IP-1; no duplicate"
                                                    if pw["AUD-V1CP-VOLX"]["HO_lagged_scaler"] < 0.5 else None)}},
           "pins": L.pins()}
    out["ok"] = bool(out["pins"])
    C.save("premise_f.json", out)
    return out


def run(parts: list[str] | None = None) -> dict:
    fns = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e, "f": part_f}
    for p in parts or list(fns):
        C.log(f"[premise] part {p}")
        r = fns[p]()
        C.log(f"[premise] part {p} ok={r.get('ok')}")
    res = {}
    for p in fns:
        try:
            res[p] = C.load(f"premise_{p}.json")
        except FileNotFoundError:
            res[p] = {}
    checks = {
        "a_rb1_book_daily_v1c": bool(res["a"].get("book_daily_v1cP", {}).get("max_abs", 1) < 1e-12 and res["a"].get("book_daily_v1c", {}).get("max_abs", 1) < 1e-12),
        "a_rb1_d_v1cp_stress": bool(res["a"].get("d_v1cp_stress_is_all", {}).get("abs_diff", 1) < 1e-12),
        "a_rb1_v11_sharpe": bool(res["a"].get("v11_is_sharpe", {}).get("abs_diff", 1) < 1e-12),
        "a_rb1_bookx_streams": bool(all(res["a"].get(f"bookx_{s}", {}).get("max_abs") is not None and res["a"][f"bookx_{s}"]["max_abs"] < 1e-12
                                        for s in ("TRENDSR|FUT|V11_trendonly", "WS16|spec_a|ETHUSDT"))),
        "a_rb1_ddmeth": bool(res["a"].get("ddmeth", {}).get("ok")),
        "b_spot_proxy_tolerance": bool(res["b"].get("ok")),
        "c_v11_pre05_qa_done": bool(res["c"].get("ok")),
        "d_counts": bool(res["d"].get("ok")),
        **{f"e_{k}": v for k, v in res["e"].get("checks", {}).items()},
        "f_pins": bool(res["f"].get("ok")),
    }
    pr = {"ts": C.jsonable(pd.Timestamp.now(tz="UTC")), "checks": checks, "all_pass": bool(all(checks.values()) and len(checks) >= 15),
          "pins": res["f"].get("pins"), "inputs": inputs()}
    C.save("premise.json", pr)
    C.log(f"[premise] all_pass={pr['all_pass']} ({sum(checks.values())} / {len(checks)})")
    return pr


def inputs() -> dict:
    """sha256 of the frozen inputs the run reads (the run refuses when one changed)."""
    fs = ["data/research/bookv1/book_daily_v1c.parquet", "data/research/trendsr/daily_futures.parquet", "data/research/trendsr/inst_net_V0.parquet",
          "data/research/compare_cache/specs/ETHUSDT.parquet", "data/research/bookxr/eth_spot_daily.parquet", "data/research/bookxr/eth_spot_sig.parquet",
          "data/research/cotx/raw/BTC-USD.parquet", "data/raw/ext/IDX_VIX_1d.parquet", "data/raw/ext/IDX_SPX_1d.parquet", "data/raw/ext/IDX_NDX_1d.parquet",
          "data/research/cotx/raw/DX-Y.NYB.parquet", "data/research/killfut/ddmeth_pairs.parquet", "data/research/v11u/streams.parquet"]
    return {f: C.file_sha(C.ROOT / f) for f in fs if (C.ROOT / f).exists()}


if __name__ == "__main__":
    run(sys.argv[1:] or None)
