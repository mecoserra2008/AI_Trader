"""WKMM_c: weekend range / gap multiple per TradFi perp (H-WKMM-13, H-WKMM-14).

For each symbol-weekend: R = ln(max high / min low) over [Friday close, reopen), G = |ln(p_open / p_ref)|,
M = R / max(G, 0.1 R). Per-symbol score = median M by segment. H-13: segment rank persistence. H-14: in-sample score
terciles vs clean_holdout replay P&L (frozen WKMM books D and B1).

    python -m ai_trader.research.wkmm_gap
"""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from ai_trader.research.wkmm_study import OUT, load_k1m, weekend_times

CAP_FRAC = 0.1


def multiple(r: float, g: float) -> float:
    if not (np.isfinite(r) and np.isfinite(g)) or r <= 0:
        return np.nan
    return r / max(g, CAP_FRAC * r)


def build() -> pd.DataFrame:
    panel = pd.read_parquet(OUT / "panel.parquet")
    uni = pd.read_csv(OUT / "universe.csv")
    region = dict(zip(uni.symbol, uni.get("region", pd.Series([""] * len(uni)))))
    rows = []
    for sym, g in panel[panel.complete].groupby("symbol"):
        bars = load_k1m(sym)
        if not len(bars):
            continue
        by_fri = dict(tuple(bars.groupby("fri")))
        for r in g.itertuples():
            fri = r.fri if isinstance(r.fri, date) else date.fromisoformat(str(r.fri))
            b = by_fri.get(fri.isoformat())
            if b is None or not np.isfinite(r.p_ref) or not np.isfinite(r.p_t_open):
                continue
            reg = region.get(sym, "")
            tt = weekend_times(fri, r.aclass, reg if isinstance(reg, str) else "")
            w = b[(b.t >= tt["t_c"]) & (b.t < tt["t_open"])]
            if len(w) < 60:
                continue
            rng = float(np.log(w.h.max() / w.l.min()))
            gap = float(abs(np.log(r.p_t_open / r.p_ref)))
            rows.append({"symbol": sym, "fri": fri.isoformat(), "aclass": r.aclass, "segment": r.segment,
                         "R": rng, "G": gap, "M": multiple(rng, gap), "maxabs_ref": float(r.maxabs_d),
                         "R_sig": rng / (r.sig_f * np.sqrt(len(w))) if r.sig_f and r.sig_f > 0 else np.nan})
    return pd.DataFrame(rows)


def perm_spearman(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    ra, rb = pd.Series(a).rank().values, pd.Series(b).rank().values
    rho = float(np.corrcoef(ra, rb)[0, 1])
    rng = np.random.default_rng(seed)
    perms = np.argsort(rng.random((n, len(rb))), axis=1)
    rbp = rb[perms]
    za = (ra - ra.mean()) / ra.std()
    zb = (rbp - rbp.mean(1, keepdims=True)) / rbp.std(1, keepdims=True)
    null = (zb * za).mean(1)
    return rho, float((null >= rho).mean())


def tercile_test(score: pd.Series, rep: pd.DataFrame, strat: str, n_boot: int = 5000, seed: int = 0) -> dict:
    h = rep[(rep.strat == strat) & (rep.segment == "clean_holdout") & rep.symbol.isin(score.index)].copy()
    q = score.rank(pct=True)
    h["terc"] = h.symbol.map(lambda s: 2 if q[s] > 2 / 3 else (0 if q[s] <= 1 / 3 else 1))
    top, bot = h[h.terc == 2], h[h.terc == 0]
    diff = top.net.mean() - bot.net.mean()
    per_w = h[h.terc != 1].groupby(["fri", "terc"]).net.agg(["sum", "count"]).unstack("terc").fillna(0)
    st, ct = per_w[("sum", 2)].values, per_w[("count", 2)].values
    sb, cb = per_w[("sum", 0)].values, per_w[("count", 0)].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_w), size=(n_boot, len(per_w)))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = st[idx].sum(1) / ct[idx].sum(1) - sb[idx].sum(1) / cb[idx].sum(1)
    per_sym = h.groupby("symbol").net.mean()
    rho = float(pd.Series(score[per_sym.index]).rank().corr(per_sym.rank()))
    return {"strat": strat, "n_top": int(len(top)), "n_bot": int(len(bot)), "top_mean": float(top.net.mean()),
            "mid_mean": float(h[h.terc == 1].net.mean()), "bot_mean": float(bot.net.mean()), "diff": float(diff),
            "p_one": float((bs <= 0).mean()), "ci90": [float(np.nanpercentile(bs, 5)), float(np.nanpercentile(bs, 95))],
            "rho_score_net": rho, "top_mk15": float(top.mk15.mean()), "bot_mk15": float(bot.mk15.mean())}


def main() -> int:
    cache = OUT / "gap_panel.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
    else:
        df = build()
        df.to_parquet(cache)
    agg = df.groupby(["symbol", "segment"]).agg(n=("M", "size"), M_med=("M", "median"), R_med=("R", "median"),
                                                G_med=("G", "median"), maxref_med=("maxabs_ref", "median")).reset_index()
    wide = agg.pivot(index="symbol", columns="segment")
    ok = (wide[("n", "llm_in_sample")] >= 4) & (wide[("n", "clean_holdout")] >= 4)
    w = wide[ok]
    rho, p = perm_spearman(w[("M_med", "llm_in_sample")].values, w[("M_med", "clean_holdout")].values)
    rep = pd.read_parquet(OUT / "replay.parquet")
    score = w[("M_med", "llm_in_sample")]
    t_d = tercile_test(score, rep, "D")
    t_b1 = tercile_test(score, rep, "B1")
    aclass = df.groupby("symbol").aclass.first()
    allseg = df.groupby("symbol").agg(n=("M", "size"), M_med=("M", "median"), M_mean_log=("M", lambda x: float(np.exp(np.log(x).mean()))),
                                      R_med_bp=("R", lambda x: 1e4 * x.median()), G_med_bp=("G", lambda x: 1e4 * x.median()),
                                      maxref_med_bp=("maxabs_ref", lambda x: 1e4 * x.median()))
    allseg["aclass"] = aclass
    hold_net = rep[(rep.strat == "D") & (rep.segment == "clean_holdout")].groupby("symbol").net.mean()
    allseg["D_holdout_net"] = hold_net
    allseg = allseg[allseg.n >= 8].sort_values("M_med", ascending=False)
    by_class = df.groupby("aclass").agg(n=("M", "size"), M_med=("M", "median"), R_med_bp=("R", lambda x: 1e4 * x.median()),
                                        G_med_bp=("G", lambda x: 1e4 * x.median())).sort_values("M_med", ascending=False)
    out = {"n_symbol_weekends": int(len(df)), "n_symbols_both": int(ok.sum()),
           "H13": {"rho": rho, "p_one": p, "n": int(ok.sum())}, "H14_D": t_d, "H14_B1": t_b1,
           "by_class": by_class.round(3).reset_index().to_dict("records"),
           "top": allseg.head(25).round(3).reset_index().to_dict("records"),
           "bottom": allseg.tail(10).round(3).reset_index().to_dict("records")}
    (OUT / "gap.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_symbol_weekends", "n_symbols_both", "H13", "H14_D", "H14_B1")}, indent=1))
    print(by_class.round(2).to_string())
    print(allseg.head(25).round(2).to_string())
    print(allseg.tail(10).round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
