"""RGM study runner: regime frequency / persistence, regime-gated strategies, BTC, walk-forward selector.

    uv run python scripts/ops/governor.py run --mb 1500 --name RGM -- uv run python -m ai_trader.research.rgm_study run
    uv run python -m ai_trader.research.rgm_study record     # append verdicts for H-RGM-1..14 (once)

Spec: research/hypotheses_pending/RGM.yaml. Output: data/research/rgm/results.json (+ daily P&L / regime parquet).
Signals are computed on the full history, then P&L is split at research.knowledge_cutoff (2026-07-01).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from ai_trader.research import rgm_core as C
from ai_trader.research import rgm_data as D

OUT = D.BASE
CUT = pd.Timestamp("2026-07-01")
LAST = pd.Timestamp("2026-12-16")        # last complete US close at run time (2026-12-17 ~11:00 UTC)
ETF_BLOCS = {"EQ": ["QQQ", "IWM"], "MET": ["GLD", "SLV", "CPER"], "OIL": ["USO", "BNO"]}
FUT_BLOCS = {"EQ": ["NQ=F", "ES=F"], "MET": ["GC=F", "SI=F", "HG=F"], "OIL": ["CL=F", "BZ=F"]}
COST_BP = {"QQQ": 5, "IWM": 5, "GLD": 5, "SLV": 8, "CPER": 20, "USO": 8, "BNO": 15, "BTC-USD": 15}
STRATS = ("S1", "S2", "S3", "S4", "S5")
SEGS = {"llm_in_sample": (None, CUT - pd.Timedelta(days=1)), "clean_holdout": (CUT, LAST)}
WF_PURGE = 63


def _seg(x: pd.Series | pd.DataFrame, seg: str):
    a, b = SEGS[seg]
    return x.loc[a:b]


def p1(t: float) -> float:
    """One-sided p for H1: mean > 0."""
    return float(1 - stats.norm.cdf(t)) if np.isfinite(t) else np.nan


class Tier:
    def __init__(self, px: pd.DataFrame, blocs: dict[str, list[str]]):
        self.px = px.loc[:LAST]
        self.blocs = blocs
        self.r = C.returns(self.px)
        self.sig = C.ewma_sigma(self.r)
        self.live = C.live_mask(self.r)
        self.u = C.std_returns(self.r, self.sig, self.live)
        self.z = {h: C.zscore(self.r, self.sig, h, self.live) for h in (21, 63, 126)}
        self.Z = {h: C.bloc_scores(self.z[h], blocs) for h in self.z}

    def regimes(self, with_cd: bool = True) -> pd.DataFrame:
        out = {"A": C.regime_A(self.Z[63]), "B": C.regime_B(self.Z[21], self.Z[63], self.Z[126])}
        if with_cd:
            out["C"] = C.regime_C(self.u, self.blocs, self.Z[63])
            out["D"], self.loadings = C.regime_D(self.u, self.blocs, self.Z[63])
        return pd.DataFrame(out)


def persistence_null(tier: Tier, n_boot: int = 500, h: int = 63, seed: int = 7) -> dict:
    """iid day-bootstrap null for P(A_{t+h} | A_t): resample whole days (rows where all assets are present, in-sample),
    keep each date's availability mask, recompute sigma / z / A."""
    r = tier.r.loc[: CUT - pd.Timedelta(days=1)]
    full = r.dropna(how="any")
    src = full.to_numpy(float)
    mask = r.notna().to_numpy()
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        draw = src[rng.integers(0, len(src), size=len(r))]
        draw = np.where(mask, draw, np.nan)
        rb = pd.DataFrame(draw, index=r.index, columns=r.columns)
        sig = C.ewma_sigma(rb)
        live = C.live_mask(rb)
        Z = C.bloc_scores(C.zscore(rb, sig, h, live), tier.blocs)
        A = C.regime_A(Z)
        vals.append(C.transition(A, h).get("p_on_given_on", np.nan))
    v = np.array(vals, float)
    return {"n_boot": n_boot, "null_median": float(np.nanmedian(v)), "null_p95": float(np.nanpercentile(v, 95)),
            "null_mean": float(np.nanmean(v)), "null_frac_on_note": "same machinery, iid whole days"}


def strategy_book(tier: Tier, regimes: pd.DataFrame) -> dict:
    """Raw weights, ungated + gated (A..D) vol-targeted weekly signals, daily P&L."""
    dates = C.week_end_dates(tier.r.index)
    dates = dates[dates <= LAST]
    out = {}
    for s in STRATS:
        W = C.strategy_weights(s, tier.px, tier.sig, tier.live, tier.z[126], tier.blocs)
        base = C.vol_target(W, tier.r, dates)
        out[(s, "U")] = (base, C.backtest(base, tier.r, COST_BP))
        for g in regimes:
            on = regimes[g].reindex(dates).fillna(False).astype(bool)
            Wg = W.reindex(dates).mul(on.astype(float), axis=0)
            vg = C.vol_target(Wg, tier.r, dates)
            out[(s, g)] = (vg, C.backtest(vg, tier.r, COST_BP))
    return out


def segment_metrics(book: dict, regimes: pd.DataFrame, idx: pd.DatetimeIndex) -> dict:
    dates = C.week_end_dates(idx)
    res = {}
    for (s, g), (_, bt) in book.items():
        net = bt["net"]
        for seg in SEGS:
            x = _seg(net, seg)
            key = f"{s}|{g}|{seg}"
            if g == "U":
                m = C.perf(x)
                on = C.propagate(regimes["A"].reindex(dates).fillna(False), idx)
                d = C.nw_diff(x, _seg(on, seg))
                m.update({"onoff_b": d["b"], "onoff_t": d["t"], "n_on": d.get("n_on")})
                for gg in regimes:
                    ong = C.propagate(regimes[gg].reindex(dates).fillna(False), idx)
                    xo = x[_seg(ong, seg) == 1]
                    m[f"ondays_{gg}"] = C.perf(xo)
            else:
                on = C.propagate(regimes[g].reindex(dates).fillna(False), idx)
                xo = x[_seg(on, seg) == 1]
                m = {"all": C.perf(x), "on": C.perf(xo), "on_nw": C.nw_mean(xo)}
            res[key] = m
    return res


def walk_forward(book: dict, idx: pd.DatetimeIndex, regimes: pd.DataFrame) -> dict:
    """H-RGM-13: yearly selection of the A-gated strategy by ON-day Sharpe up to Y minus a 63-day purge."""
    dates = C.week_end_dates(idx)
    on = C.propagate(regimes["A"].reindex(dates).fillna(False), idx)
    nets = pd.DataFrame({s: book[(s, "A")][1]["net"] for s in STRATS})
    oos, picks = [], {}
    for Y in range(2010, int(LAST.year) + 1):
        end_train = pd.Timestamp(f"{Y - 1}-12-31")
        tr_idx = nets.loc[:end_train].index
        if len(tr_idx) <= WF_PURGE:
            continue
        tr = nets.loc[: tr_idx[-WF_PURGE - 1]]
        tr_on = tr[on.reindex(tr.index) == 1]
        sh = (tr_on.mean() / tr_on.std()).replace([np.inf, -np.inf], np.nan)
        if sh.dropna().empty:
            continue
        pick = sh.idxmax()
        picks[Y] = {"pick": pick, "train_on_sharpe": float(sh[pick] * np.sqrt(252))}
        oos.append(nets.loc[f"{Y}-01-01": f"{Y}-12-31", pick])
    oo = pd.concat(oos).loc[:LAST]
    blend = nets.mean(axis=1).loc[oo.index]
    out = {"picks": picks}
    for seg in SEGS:
        out[seg] = {"selector": C.perf(_seg(oo, seg)), "blend": C.perf(_seg(blend, seg))}
    out["_oos"] = oo
    return out


def btc_test(tier: Tier, regimes: pd.DataFrame, h_cal: int = 30) -> dict:
    """H-RGM-12: BTC forward ~21-trading-day (30 calendar day) vol-standardised log return, ON vs OFF (regime A)."""
    b = D.load_raw("BTC-USD").loc[:LAST]
    r = np.log(b).diff()
    sig = np.sqrt((r ** 2).ewm(com=C.COM, min_periods=20).mean())
    out = {}
    for g in regimes:
        rows = []
        for t, on in regimes[g].dropna().items():
            d0 = t + pd.Timedelta(days=1)
            d1 = d0 + pd.Timedelta(days=h_cal)
            if d0 not in b.index or d1 not in b.index or d0 < b.index[0] + pd.Timedelta(days=252):
                continue
            s0 = sig.get(t, np.nan)
            rows.append((t, float(on), float(np.log(b[d1] / b[d0]) / (s0 * np.sqrt(h_cal)))))
        df = pd.DataFrame(rows, columns=["t", "on", "y"]).set_index("t")
        res = {}
        for seg in SEGS:
            x = _seg(df, seg)
            dd = C.nw_diff(x.y, x.on, lags=21)
            res[seg] = {**dd, "mean_on": float(x.y[x.on == 1].mean()) if (x.on == 1).any() else np.nan,
                        "mean_off": float(x.y[x.on == 0].mean()) if (x.on == 0).any() else np.nan}
        out[g] = res
    return out


def forward_bloc_returns(tier: Tier, regimes: pd.DataFrame, h: int = 63) -> dict:
    """Descriptive: forward h-day vol-standardised bloc returns (t+1 .. t+1+h) by regime A state."""
    fz = {}
    for c in tier.r:
        rr = tier.r[c].fillna(0.0)
        fwd = rr[::-1].rolling(h, min_periods=h).sum()[::-1].shift(-2)   # sum r_{t+2..t+h+1}
        fz[c] = fwd / (tier.sig[c] * np.sqrt(h))
    fz = pd.DataFrame(fz).where(tier.live)
    FB = C.bloc_scores(fz, tier.blocs)
    out = {}
    for seg in SEGS:
        a = _seg(regimes["A"], seg)
        res = {}
        for b in FB:
            y = _seg(FB[b], seg)
            d = C.nw_diff(y, a.astype(float), lags=h)
            res[b] = {"mean_on": float(y[a == True].mean()), "mean_off": float(y[a == False].mean()),  # noqa: E712
                      "diff_t": d["t"]}
        out[seg] = res
    return out


def run() -> dict:
    etf = Tier(D.panel("etf"), ETF_BLOCS)
    reg = etf.regimes()
    fut = Tier(D.panel("fut").loc[:LAST], FUT_BLOCS)
    reg_f = fut.regimes(with_cd=False)
    # FRED partial (EQ up and oil down, no metals), 1986+
    fr = pd.concat([D.load_fred("NASDAQCOM"), D.load_fred("DCOILWTICO")], axis=1).loc[:LAST]
    fr_t = Tier(fr, {"EQ": ["NASDAQCOM"], "OIL": ["DCOILWTICO"]})
    Zf = fr_t.Z[63]
    reg_fred = ((Zf["EQ"] > 0) & (Zf["OIL"] < 0)).where(Zf.notna().all(axis=1))

    res: dict = {"asof": str(LAST.date()), "cutoff": str(CUT.date())}
    res["inventory"] = D.inventory()
    first = reg["A"].first_valid_index()
    res["etf_first_label"] = str(first.date())
    # ---- frequency / persistence
    pers = {}
    for name, ser in (("etf_" + g, reg[g]) for g in reg):
        pers[name] = {seg: C.regime_stats(_seg(ser, seg)) for seg in SEGS}
        pers[name]["full"] = C.regime_stats(ser)
    for g in reg_f:
        pers["fut_" + g] = {"full": C.regime_stats(reg_f[g]), "llm_in_sample": C.regime_stats(_seg(reg_f[g], "llm_in_sample"))}
    pers["fred_EQup_OILdown"] = {"full": C.regime_stats(reg_fred)}
    res["persistence"] = pers
    res["persistence_null_A"] = persistence_null(etf)
    res["spells_etf_A"] = [{"start": str(a.date()), "end": str(b.date()), "days": int(d)}
                           for a, b, d in C.spells(reg["A"]).itertuples(index=False) if d >= 21]
    res["spells_fut_A"] = [{"start": str(a.date()), "end": str(b.date()), "days": int(d)}
                           for a, b, d in C.spells(reg_f["A"]).itertuples(index=False) if d >= 42]
    # by-year ON fraction (descriptive)
    res["on_by_year_etf_A"] = {int(k): float(v) for k, v in reg["A"].dropna().astype(float).groupby(reg["A"].dropna().index.year).mean().items()}
    res["on_by_year_fut_A"] = {int(k): float(v) for k, v in reg_f["A"].dropna().astype(float).groupby(reg_f["A"].dropna().index.year).mean().items()}
    # ---- current state
    cur = {}
    for h in (21, 63, 126):
        cur[f"Z{h}"] = {k: float(v) for k, v in etf.Z[h].loc[LAST].items()}
        cur[f"Z{h}_fut"] = {k: float(v) for k, v in fut.Z[h].loc[:LAST].iloc[-1].items()}
        cur[f"z{h}_assets"] = {k: float(v) for k, v in etf.z[h].loc[LAST].items()}
    cur["regime"] = {g: (None if pd.isna(reg[g].loc[LAST]) else bool(reg[g].loc[LAST])) for g in reg}
    cur["regime_fut"] = {g: (None if pd.isna(reg_f[g].iloc[-1]) else bool(reg_f[g].iloc[-1])) for g in reg_f}
    sp = C.spells(reg["A"])
    cur["A_current_spell"] = ({"start": str(sp.iloc[-1].start.date()), "days": int(sp.iloc[-1].days)}
                              if len(sp) and sp.iloc[-1].end == reg["A"].dropna().index[-1] else None)
    cur["recent_A"] = {str(k.date()): (None if pd.isna(v) else bool(v)) for k, v in reg["A"].iloc[-30:].items()}
    cur["recent_B"] = {str(k.date()): (None if pd.isna(v) else bool(v)) for k, v in reg["B"].iloc[-30:].items()}
    cur["pc1_loadings"] = {k: float(v) for k, v in etf.loadings.loc[LAST].items()}
    res["current"] = cur
    # ---- strategies
    book = strategy_book(etf, reg)
    res["strategies"] = segment_metrics(book, reg, etf.r.index)
    last_w = {s: {k: float(v) for k, v in book[(s, "U")][0].iloc[-1].items() if abs(v) > 1e-9} for s in STRATS}
    res["current_weights_ungated"] = last_w
    res["walk_forward"] = {k: v for k, v in walk_forward(book, etf.r.index, reg).items() if k != "_oos"}
    res["btc"] = btc_test(etf, reg)
    res["forward_blocs_A"] = forward_bloc_returns(etf, reg)
    # ---- tests
    res["tests"] = tests(res)
    # ---- persist
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat({**{f"reg_{g}": reg[g].astype(float) for g in reg},
               **{f"Z63_{b}": etf.Z[63][b] for b in etf.Z[63]}}, axis=1).to_parquet(OUT / "regimes_etf.parquet")
    reg_f.astype(float).to_parquet(OUT / "regimes_fut.parquet")
    pd.DataFrame({f"{s}|{g}": bt["net"] for (s, g), (_, bt) in book.items()}).to_parquet(OUT / "pnl_daily.parquet")
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=_js), encoding="utf-8")
    return res


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return str(o)


def tests(res: dict) -> dict:
    S = res["strategies"]
    out = {}
    for seg in SEGS:
        fam_s = {f"H-RGM-{i + 1}": p1(S[f"{s}|A|{seg}"]["on_nw"]["t"]) for i, s in enumerate(STRATS)}
        fam_d = {f"H-RGM-{i + 6}": p1(S[f"{s}|U|{seg}"]["onoff_t"]) for i, s in enumerate(STRATS)}
        hs, hd = C.holm(fam_s), C.holm(fam_d)
        grid = {f"{s}|{g}": p1(S[f"{s}|{g}|{seg}"]["on_nw"]["t"]) for s in STRATS for g in ("A", "B", "C", "D")}
        out[seg] = {"RGM_S": {k: {"p": fam_s[k], "p_holm": hs[k], "t": S[f"{STRATS[i]}|A|{seg}"]["on_nw"]["t"],
                                  "mean_bp": 1e4 * S[f"{STRATS[i]}|A|{seg}"]["on_nw"]["mean"]}
                              for i, k in enumerate(fam_s)},
                    "RGM_D": {k: {"p": fam_d[k], "p_holm": hd[k], "t": S[f"{STRATS[i]}|U|{seg}"]["onoff_t"],
                                  "diff_bp": 1e4 * S[f"{STRATS[i]}|U|{seg}"]["onoff_b"]}
                              for i, k in enumerate(fam_d)},
                    "grid_bh": {k: {"p": grid[k], "q": v} for k, v in C.bh(grid).items()},
                    "H-RGM-12": {"t": res["btc"]["A"][seg]["t"], "p": p1(res["btc"]["A"][seg]["t"]),
                                 "diff": res["btc"]["A"][seg]["b"]},
                    "H-RGM-13": {"t": res["walk_forward"][seg]["selector"]["t"],
                                 "p": p1(res["walk_forward"][seg]["selector"]["t"]),
                                 "sharpe": res["walk_forward"][seg]["selector"]["sharpe"]}}
    obs = res["persistence"]["etf_A"]["llm_in_sample"]["T63"]["p_on_given_on"]
    nl = res["persistence_null_A"]
    out["H-RGM-11"] = {"observed": obs, "null_p95": nl["null_p95"], "null_median": nl["null_median"]}
    return out


def verdicts(res: dict) -> dict[str, dict]:
    T = res["tests"]
    IS, HO = T["llm_in_sample"], T["clean_holdout"]

    def seg_v(p_is_adj: float, t: float, holdout: bool) -> str:
        if not np.isfinite(t):
            return "inconclusive"
        if t < 0:
            return "contradicts"
        if holdout:
            return "supports" if p1(t) < 0.05 else "inconclusive"
        return "supports" if p_is_adj < 0.05 else "inconclusive"

    out = {}
    for fam, key in (("RGM_S", "p_holm"), ("RGM_D", "p_holm")):
        for h, v in IS[fam].items():
            vi = seg_v(v[key], v["t"], False)
            vh = seg_v(np.nan, HO[fam][h]["t"], True)
            out[h] = {"llm_in_sample": vi, "clean_holdout": vh,
                      "pooled": "supports" if vi == vh == "supports" else ("contradicts" if vi == "contradicts" else "inconclusive"),
                      "metrics": {"is": v, "ho": HO[fam][h]}}
    for h in ("H-RGM-12", "H-RGM-13"):
        vi = seg_v(IS[h]["p"], IS[h]["t"], False)
        vh = seg_v(np.nan, HO[h]["t"], True)
        out[h] = {"llm_in_sample": vi, "clean_holdout": vh,
                  "pooled": "supports" if vi == vh == "supports" else ("contradicts" if vi == "contradicts" else "inconclusive"),
                  "metrics": {"is": IS[h], "ho": HO[h]}}
    p = T["H-RGM-11"]
    v11 = "supports" if p["observed"] > p["null_p95"] else ("contradicts" if p["observed"] < p["null_median"] else "inconclusive")
    out["H-RGM-11"] = {"llm_in_sample": v11, "pooled": v11, "metrics": p}
    # H-RGM-14: winners of RGM_S in-sample must pass BH under >= 2 of B, C, D
    winners = [STRATS[int(h.split("-")[-1]) - 1] for h, v in out.items()
               if h in IS["RGM_S"] and v["llm_in_sample"] == "supports"]
    g = IS["grid_bh"]
    if not winners:
        v14 = "inconclusive"
        det = {}
    else:
        det = {s: sum(g[f"{s}|{d}"]["q"] < 0.10 for d in ("B", "C", "D")) for s in winners}
        v14 = "supports" if all(n >= 2 for n in det.values()) else ("contradicts" if all(n == 0 for n in det.values()) else "inconclusive")
    out["H-RGM-14"] = {"llm_in_sample": v14, "pooled": v14, "metrics": {"winners": winners, "n_pass_BCD": det}}
    return out


def record() -> None:
    from ai_trader.research.hypotheses import record as rec, results

    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    done = {r["id"] for r in results() if r["id"].startswith("H-RGM-")}
    if done:
        raise SystemExit(f"already recorded: {sorted(done)}")
    note = ("RGM regime study (research/reports/rgm_2026-12-17.md); Holm within RGM_S (H-1..5) and RGM_D (H-6..10) per "
            "segment; 33 trials; holdout 2026-07-01..2026-12-16 read once")
    for h, v in verdicts(res).items():
        for seg in ("llm_in_sample", "clean_holdout", "pooled"):
            if seg in v:
                rec(h, seg, v[seg], v["metrics"] if seg == "pooled" else {"verdict": v[seg]}, note=note,
                    data="data/research/rgm/results.json")
    print("recorded")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "run"
    if cmd == "run":
        res = run()
        print(json.dumps({"tests": res["tests"], "current": res["current"]["regime"]}, indent=1, default=_js))
    elif cmd == "verdicts":
        res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "metrics"} for k, v in verdicts(res).items()}, indent=1))
    elif cmd == "record":
        record()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
