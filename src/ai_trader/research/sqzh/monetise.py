"""SQZH Stage 1 (block SQZH): the six candidates C1-C6, each MEASURED (pays in v1c's bad weeks?) and MONETISED (section 3a
walk-forward gate, the TRADE-OFF RULE on Sharpe and ES5 with the mean-matched size-cut test), joint paired stationary
bootstrap per segment, BH over the 12 ids, DSR at the ledger N.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name sqzh_s1 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.sqzh.monetise      # after options build and stage0
      -> data/research/sqzh/stage1.json, books.parquet, c5_stream.parquet

Every book goes through the frozen bookv1.spec.compose (imported, never edited); v1c is reconciled first (common.load_base).
"""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from ai_trader.research.sqzh import common as C

BUD = 2e-4
COST_SIDE = (5.5 + 2.0) / 1e4          # C5 taker + slip per side
WS16 = tuple(f"WS16|spec_a|{c}" for c in C.COINS6)


# ====================================================================== C1-C3 option streams
def opt_tables():
    import polars as pl

    return pl.read_parquet(C.OUT / "opt_BTC_tr.parquet"), pl.read_parquet(C.OUT / "opt_BTC_dl.parquet")


def net_side_at_friday(entries: list[date], trades: pd.DataFrame) -> dict:
    from ai_trader.research.optw3 import common as CM

    t = np.array([CM.ms_of(d, 8) for d in entries], np.int64)
    order = np.argsort(t)
    sd = C.sides_at(t[order], trades)
    ns = sd.sum(axis=1).to_numpy()
    return {entries[i]: int(ns[k]) for k, i in enumerate(order)}


def opt_stream(tr, dl, struct: str, T: int, bud: float, index: pd.DatetimeIndex, mode: str = "hier", only_net_short: dict | None = None) -> tuple[pd.Series, date | None, int]:
    import polars as pl

    from ai_trader.research.optw3 import sim as SM

    g = tr.filter((pl.col("struct") == struct) & (pl.col("T") == T))
    if only_net_short is not None:
        keep = [d for d, ns in only_net_short.items() if ns < 0]
        g = g.filter(pl.col("entry").is_in(keep))
    norm = {r[0]: bud / (r[1] + r[2]) for r in g.select("sid", "debit_mid", f"cost_{mode}").iter_rows() if r[1] is not None and (r[1] + r[2]) > 0}
    dm = SM.series(tr, dl, list(norm), mode, norm) if norm else {}
    s = pd.Series({pd.Timestamp(k): v for k, v in dm.items()}, dtype=float).reindex(index).fillna(0.0)
    first = g["entry"].min() if g.height else None
    return s, first, int(len(norm))


# ====================================================================== C5 squeeze-candidate sleeve
def c5_stream(index: pd.DatetimeIndex, k: int = 3) -> tuple[pd.Series, pd.DataFrame]:
    syms = C.l20()
    closes = C.daily_closes(syms)
    sig, f24, first = {}, {}, {}
    for s in syms:
        f = C.frames(s)
        first[s] = int(f.index.min())
        f = f[f.index % C.DAY_MS == 0]
        sig[s] = pd.Series(f["sigma4"].to_numpy(float), index=pd.to_datetime(f.index, unit="ms"))
        ft = C.feat(s)["f24"]
        ft = ft[ft.index % C.DAY_MS == 0]
        f24[s] = pd.Series(ft.to_numpy(float), index=pd.to_datetime(ft.index, unit="ms"))
    sig, f24 = pd.DataFrame(sig), pd.DataFrame(f24)
    ret = closes.shift(-1, freq="D").reindex(closes.index) / closes - 1     # return over day d (close d+1 / close d)
    fund = {s: C.funding(s) for s in syms}
    pnl = pd.Series(0.0, index=index)
    w_old: dict[str, float] = {}
    rows = []
    mondays = [d for d in index if d.weekday() == 0]
    for t in mondays:
        tm = C.ms(t)
        cand = []
        for s in syms:
            if tm < first[s] + 90 * C.DAY_MS:
                continue
            fv = f24[s].get(t, np.nan)
            sv = sig[s].get(t, np.nan)
            if np.isfinite(fv) and fv < 0 and np.isfinite(sv) and sv > 0 and np.isfinite(closes[s].get(t, np.nan)):
                cand.append((fv, s, sv))
        cand.sort()
        pick = cand[:k]
        w_new = {s: 1.0 / (sv * math.sqrt(6.0)) / k for _, s, sv in pick}
        # turnover cost on the Monday
        cost = sum(abs(w_new.get(s, 0.0) - w_old.get(s, 0.0)) for s in set(w_new) | set(w_old)) * COST_SIDE
        if t in pnl.index:
            pnl.loc[t] -= cost
        days = pd.date_range(t, t + pd.Timedelta(days=6), freq="D")
        for s, w in w_new.items():
            r = ret[s].reindex(days).fillna(0.0)
            for d, x in r.items():
                if d in pnl.index:
                    pnl.loc[d] += w * x
            fd = fund[s]
            sel = fd[(fd["ev"] > tm) & (fd["ev"] <= tm + 7 * C.DAY_MS)]
            for ev, rate in sel[["ev", "rate"]].itertuples(index=False):
                d = pd.Timestamp((int(ev) - 1) // C.DAY_MS * C.DAY_MS, unit="ms")
                if d in pnl.index:
                    pnl.loc[d] -= w * float(rate)
        rows.append({"monday": t, "n": len(pick), "coins": ",".join(s for _, s, _ in pick), "f24": [float(f) for f, _, _ in pick], "cost": cost})
        w_old = w_new
    return pnl, pd.DataFrame(rows)


# ====================================================================== C4 overlay multipliers
def c4_g(V: pd.DataFrame, st: pd.DataFrame, g: float = 0.5, state: str = "btc", years_on: dict | None = None) -> pd.DataFrame:
    G = pd.DataFrame(1.0, index=V.index, columns=list(WS16))
    s = st.reindex(V.index)
    if state == "btc":
        S = (s["net_side"] <= -2) & (s["btc_f24"] < 0)
    elif state == "med6":
        S = (s["net_side"] <= -2) & (s["med6_f24"] < 0)
    elif state == "btc_oi":
        S = (s["net_side"] <= -2) & (s["btc_f24"] < 0) & (s["btc_dloi24"] > 0)
    else:
        raise ValueError(state)
    S = S.fillna(False)
    if years_on is not None:
        S = S & pd.Series([bool(years_on.get(d.year, False)) for d in V.index], index=V.index)
    for c, sid in zip(C.COINS6, WS16, strict=True):
        cut = S & (s[f"side_{c}"] < 0)
        G.loc[cut.to_numpy(), sid] = g
    return G


def compose_ov(V, W, G) -> pd.Series:
    from ai_trader.research.bookv1 import spec as SP

    bk = SP.compose(V, SP.clusters("v1"), crypto_cap=SP.CRYPTO_CAP, g=G, notional=("CARRY",), raw=W)
    return bk["book_ov"] - bk["contrib_CARRY_ov"]


# ====================================================================== post hoc diagnostics of the MEASURE rule (information)
def placebo_measure(inc_fn, wk: pd.DataFrame, n_days: int, reps: int = 2000, seed: int = C.SEED, lo: pd.Timestamp | None = None) -> dict:
    """Circular-shift placebo: inc_fn(shift) -> daily increment with the trigger shifted by `shift` days; returns the share
    of shifts whose IS MEASURE t is >= the actual t (the actual is shift 0)."""
    rng = np.random.default_rng(seed)
    def t_of(sh: int) -> float:
        m = measure(inc_fn(sh), wk, lo=lo)
        return m["IS"].get("t", float("nan"))
    t0 = t_of(0)
    ts = np.array([t_of(int(s)) for s in rng.integers(28, n_days - 28, size=reps)])
    ts = ts[np.isfinite(ts)]
    return {"t_actual": t0, "placebo_p": float(np.mean(ts >= t0)), "placebo_mean_t": float(ts.mean()), "share_placebo_t_gt_1645": float(np.mean(ts > 1.645)), "reps": int(len(ts))}


# ====================================================================== helpers
def seg_slices():
    return {"llm_in_sample": (C.IS0, C.CUT - pd.Timedelta(days=1)), "clean_holdout": (C.CUT, C.END)}


def measure(inc_daily: pd.Series, wk: pd.DataFrame, lo: pd.Timestamp | None = None) -> dict:
    x = C.weekly(inc_daily.loc[C.IS0:C.END]).reindex(wk.index)
    out = {}
    for seg in ("IS", "HO"):
        m = (wk["seg"] == seg)
        if lo is not None:
            m &= wk.index >= lo
        out[seg] = C.nw_ols_dummy(x[m].to_numpy(), wk.loc[m, "bad"].astype(float).to_numpy(), lag=4)
        if seg == "IS":
            out["corr_weekly_v1c_IS"] = float(np.corrcoef(x[m].fillna(0), wk.loc[m, "v1c"])[0, 1]) if x[m].std() > 0 else None
    out["verdict"] = C.measure_verdict(out["IS"], out["HO"])
    return out


def run() -> dict:
    from ai_trader.research.bookv1 import spec as SP
    from ai_trader.research.bookx import book as B
    from ai_trader.research.intake1.common import dsr
    from ai_trader.research.ledger import n_trials
    from ai_trader.research.metals import book as MB
    from ai_trader.research.metals import common as MC

    W, V, meta, comp = C.load_base()
    idx = V.index
    base = comp["v1c"]
    wk = pd.read_parquet(C.OUT / "weeks.parquet")
    st = pd.read_parquet(C.OUT / "daily_state.parquet")
    trades = C.a0_trades()
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "reconcile_base": comp.attrs["reconcile"], "candidates": {}}
    books = {"BASE": base}
    inc = {}            # MEASURE increments (daily)
    gates = {}

    # ---------------- C1-C3
    tr, dl = opt_tables()
    entries = sorted(set(tr["entry"].to_list()))
    ns = net_side_at_friday(entries, trades)
    res["fridays_net_short"] = {"n": int(sum(1 for v in ns.values() if v < 0)), "of": len(ns)}
    spec = {"C1": ("CS25_10", 35, None), "C2": ("CS25_10", 35, ns), "C3": ("STR", 35, ns)}
    hs = {}
    for name, (struct, T, cond) in spec.items():
        h, first, ntr = opt_stream(tr, dl, struct, T, BUD, idx, only_net_short=cond)
        hm, _, _ = opt_stream(tr, dl, struct, T, BUD, idx, mode="model", only_net_short=cond)
        hs[name] = h
        first = pd.Timestamp(first)
        static = base + h
        g = C.wf_gate(static, base, first)
        m = C.gate_mask(idx, g)
        gates[name] = {str(k): v for k, v in g.items()}
        books[f"{name}|WF"] = base + h * m
        books[f"{name}|ST"] = static
        books[f"{name}|ST_model"] = base + hm
        inc[name] = h
        res["candidates"][name] = {"tranches": ntr, "first": str(first.date()), "hedge_mean_ann_IS": float(h.loc[C.IS0:C.CUT - pd.Timedelta(days=1)].mean() * 365),
                                   "hedge_mean_ann_HO": float(h.loc[C.CUT:C.END].mean() * 365), "payout_days_IS": int((h.loc[:C.CUT - pd.Timedelta(days=1)] > 0).sum()),
                                   "corr_daily_v1c_IS": float(np.corrcoef(h.loc[first:C.CUT - pd.Timedelta(days=1)], base.loc[first:C.CUT - pd.Timedelta(days=1)])[0, 1])}

    # ---------------- C4
    G1 = pd.DataFrame(1.0, index=idx, columns=list(WS16))
    chk = float((compose_ov(V, W, G1) - base).abs().max())
    res["c4_identity_check"] = chk
    static4 = compose_ov(V, W, c4_g(V, st))
    first4 = pd.Timestamp("2021-01-01")
    g4 = C.wf_gate(static4, base, first4)
    gates["C4"] = {str(k): v for k, v in g4.items()}
    books["C4|WF"] = compose_ov(V, W, c4_g(V, st, years_on=g4))
    books["C4|ST"] = static4
    books["C4|ST_g0"] = compose_ov(V, W, c4_g(V, st, g=0.0))
    books["C4|ST_med6"] = compose_ov(V, W, c4_g(V, st, state="med6"))
    books["C4|ST_btc_oi"] = compose_ov(V, W, c4_g(V, st, state="btc_oi"))
    inc["C4"] = static4 - base
    s4 = st.reindex(idx)
    S = ((s4["net_side"] <= -2) & (s4["btc_f24"] < 0)).fillna(False)
    win = {}
    for c, sid in zip(C.COINS6, WS16, strict=True):
        short = (s4[f"side_{c}"] < 0)
        r = W[sid].reindex(idx)
        d = pd.DataFrame({"r": r[short], "cut": S[short]}).dropna()
        if len(d) > 20:
            q = d["r"].quantile(0.80)
            win[c] = {"short_days": int(len(d)), "cut_share_all": float(d["cut"].mean()), "cut_share_top_quintile": float(d.loc[d["r"] >= q, "cut"].mean()),
                      "sum_r_cut_days": float(d.loc[d["cut"], "r"].sum())}
    res["candidates"]["C4"] = {"state_days_IS": int(S.loc[:C.CUT - pd.Timedelta(days=1)].sum()), "state_days_HO": int(S.loc[C.CUT:C.END].sum()), "winners": win}

    # ---------------- C5
    raw5, picks = c5_stream(idx)
    v5 = B.vol_scale(raw5.to_frame("x"), pd.Series("daily", index=["x"]))["x"]
    base_cl = SP.clusters("v1")

    def with_c5(mask: pd.Series) -> pd.Series:
        V2, W2 = V.copy(), W.copy()
        V2["SQ"], W2["SQ"] = v5 * mask, raw5 * mask
        return MB.compose_book(V2, W2, {**base_cl, "SQ": {"SQ": 1.0}})["v1c"]

    ones = pd.Series(1.0, index=idx)
    static5 = with_c5(ones)
    first5 = raw5.ne(0).idxmax()
    g5 = C.wf_gate(static5, base, first5)
    gates["C5"] = {str(k): v for k, v in g5.items()}
    books["C5|WF"] = with_c5(C.gate_mask(idx, g5))
    books["C5|ST"] = static5
    gm = MC.gate(raw5.loc[first5:], range(2021, 2027), min_rows=180)
    gates["C5_metals_gate"] = {str(k): v for k, v in gm.items()}
    books["C5|WF_metalsgate"] = with_c5(MC.gate_mask(idx, gm))
    inc["C5"] = v5.fillna(0.0)
    sa = {}
    for sname, (lo, hi) in seg_slices().items():
        x = raw5.loc[max(lo, first5):hi]
        t, p = MC.nw_t_lag(x.to_numpy(), 10)
        sa[sname] = {"days": int(len(x)), "mean": float(x.mean()), "sharpe": MC.sharpe(x.to_numpy(), 365), "nw_t": t, "p_pos": p}
    sa["per_year"] = {int(y): MC.sharpe(g.to_numpy(), 365) for y, g in raw5.loc[first5:C.END].groupby(raw5.loc[first5:C.END].index.year)}
    sa["weeks_with_legs"] = int((picks["n"] > 0).sum())
    sa["weeks"] = int(len(picks))
    sa["mean_legs"] = float(picks["n"].mean())
    res["candidates"]["C5"] = {"first": str(first5.date()), "stand_alone": sa}
    pd.DataFrame({"raw": raw5, "v": v5}).to_parquet(C.guard(C.OUT / "c5_stream.parquet"))
    picks.assign(f24=picks["f24"].astype(str)).to_parquet(C.guard(C.OUT / "c5_picks.parquet"))

    # ---------------- C6
    fl = pd.read_parquet(C.OUT / "c6_flags.parquet")
    mult = pd.Series(1.0, index=idx)
    for wsd, r in fl.iterrows():
        if r["flag"]:
            days = pd.date_range(wsd, wsd + pd.Timedelta(days=6), freq="D")
            mult.loc[mult.index.isin(days)] = 0.5
    books["C6|WF"] = base * mult
    inc["C6"] = books["C6|WF"] - base
    res["candidates"]["C6"] = {"flag_days_IS": int((mult.loc[:C.CUT - pd.Timedelta(days=1)] < 1).sum()), "flag_days_HO": int((mult.loc[C.CUT:C.END] < 1).sum())}

    # ---------------- C1 neighbourhood (static, information, BH)
    nb_names = []
    for bud in (1e-4, 2e-4, 4e-4, 8e-4):
        for struct in ("CS25_10", "CS20_05", "C25"):
            for T in (35, 63):
                h, _, _ = opt_stream(tr, dl, struct, T, bud, idx)
                nm = f"NB|b{int(bud * 1e4)}_{struct}_T{T}"
                books[nm] = base + h
                nb_names.append(nm)

    # ---------------- compare (one joint index matrix per segment)
    pairs = [(k, "BASE") for k in books if k != "BASE"]
    cmp_ = MB.compare({k: v.reindex(idx).fillna(0.0) for k, v in books.items()}, pairs, seg_slices())
    res["compare"] = {s: {p: {"alt_sharpe": d["alt"].get("sharpe"), "base_sharpe": d["base"].get("sharpe"), "dSR": d["diff"], "dES5": d["es5_diff"], "dMDD": d["dd_diff"],
                              "corr": d["corr"], "worst_week": d["worst_week"], "alt_maxdd": d["alt"].get("max_dd"), "base_maxdd": d["base"].get("max_dd"),
                              "alt_es5": d["alt"].get("es5"), "base_es5": d["base"].get("es5")} for p, d in v.items()} for s, v in cmp_.items()}
    res["gates"] = gates

    # ---------------- verdicts
    n_opt = n_trials("OPTIONS", "2026-12-27") + 6 + 24
    n_to = n_trials("TREND_OVERLAY", "2026-12-27") + 6
    res["N"] = {"OPTIONS": n_opt, "TREND_OVERLAY": n_to, "PROGRAM": n_trials("PROGRAM", "2026-12-27")}
    verdicts, pbh = {}, {}
    lo_is, hi_is = seg_slices()["llm_in_sample"]
    for name in ("C1", "C2", "C3", "C4", "C5", "C6"):
        key = f"{name}|WF|BASE"
        ci, ch = cmp_["llm_in_sample"][key], cmp_["clean_holdout"][key]
        x = books[f"{name}|WF"].loc[lo_is:hi_is].fillna(0.0).to_numpy()
        y = base.loc[lo_is:hi_is].fillna(0.0).to_numpy()
        cut = C.size_cut_check(x, y)
        v = C.tradeoff_verdict(ci, ch, cut)
        d_inc = (books[f"{name}|WF"] - base).loc[C.IS0:C.END]
        nn = n_opt if name in ("C1", "C2", "C3") else n_to
        v["dsr"] = dsr(d_inc, nn, 365) if d_inc.std() > 0 else {"dsr": None, "note": "increment identically 0 (gate closed)"}
        v["size_cut_IS"] = cut
        m = measure(inc[name], wk, lo=pd.Timestamp("2023-01-02") if name == "C6" else None)
        verdicts[name] = {"MONETISE": v, "MEASURE": m}
        pbh[f"H-SQZH-{name[1]}"] = v["p_for_bh"]
        pbh[f"H-SQZH-{name[1]}M"] = m["IS"].get("p_pos", 1.0) if "p_pos" in m["IS"] else 1.0
    res["bh"] = MC.bh(pbh, 0.10)

    # ---------------- placebo diagnostics of the MEASURE rule for the overlays C4 and C6 (post hoc, information)
    isd = idx[(idx >= C.IS0) & (idx < C.CUT)]
    wcr = 1.0 / len(SP.clusters("v1")[SP.CRYPTO])
    unit = {sid: (comp["e_CRYPTO"] * comp["L_CRYPTO"] * wcr * V[sid].fillna(0.0)).reindex(idx).fillna(0.0) for sid in WS16}
    S_is = S.reindex(isd).to_numpy()
    sides = {c: (s4[f"side_{c}"].reindex(isd) < 0).to_numpy() for c in C.COINS6}

    def inc4(sh: int) -> pd.Series:
        Ssh = np.roll(S_is, sh)
        out = pd.Series(0.0, index=idx)
        for c, sid in zip(C.COINS6, WS16, strict=True):
            cut = Ssh & sides[c]
            out.loc[isd] += -0.5 * unit[sid].reindex(isd).to_numpy() * cut
        return out

    lin = inc4(0).loc[isd]
    res["c4_linear_check"] = float((lin - (static4 - base).loc[isd]).abs().max())
    res["placebo_C4"] = placebo_measure(inc4, wk, len(isd), reps=1000)
    fl_is = fl[fl["fold"] != "HO"].sort_index()
    f_arr = fl_is["flag"].to_numpy()

    def inc6(sh: int) -> pd.Series:
        ff = np.roll(f_arr, sh)
        mm = pd.Series(1.0, index=idx)
        for wsd, f in zip(fl_is.index, ff, strict=True):
            if f:
                mm.loc[(idx >= wsd) & (idx <= wsd + pd.Timedelta(days=6))] = 0.5
        return base * mm - base

    res["placebo_C6"] = placebo_measure(lambda sh: inc6(sh // 7), wk, 7 * len(f_arr), reps=1000, lo=pd.Timestamp("2023-01-02"))
    res["verdicts"] = verdicts
    res["neighbourhood_bh"] = MC.bh({k: cmp_["llm_in_sample"][f"{k}|BASE"]["diff"]["p_le0"] for k in nb_names}, 0.10)
    pd.DataFrame({k: v.reindex(idx) for k, v in books.items()}).to_parquet(C.guard(C.OUT / "books.parquet"))
    C.guard(C.OUT / "stage1.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps({k: {"M": v["MEASURE"]["verdict"], "B": {kk: v["MONETISE"][kk] for kk in ("verdict", "tier3a", "sharpe_route", "tail_route")}}
                      for k, v in r["verdicts"].items()}, indent=1, default=str))
