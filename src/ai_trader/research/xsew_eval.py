"""XSEW evaluation: registered tests H-XSEW-1..22, descriptive tables, robustness over time, verdicts (block XSEW).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsew_eval evaluate   -> data/research/xsew/eval.json (+ configs.parquet)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsew_eval record     -> research/hypotheses_results.jsonl (under the registry lock)

Daily streams are book P&L per unit of capital (simple returns, not compounded) net of fees and funding unless labelled.
Segments by P&L day: llm_in_sample < 2026-07-01 <= clean_holdout. Selection only on llm_in_sample; the holdout is read in the
same run, once, for the registered quantities.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import UTC, date, datetime

import numpy as np
import polars as pl
from scipy.stats import norm, spearmanr

from ai_trader.research import xsew_book as XB
from ai_trader.research import xsew_data as XD
from ai_trader.research import xsew_features as XF
from ai_trader.research.econ_gate import deflated_sharpe, pbo_cscv
from ai_trader.research.voltf_eval import cpcv, holm, nw_t, purged_kfold, spa_rc

EVAL = XD.OUT / "eval.json"
CUT_DAY = XD.CUT_MS // XD.DAY_MS
SEED = 20261214
N_BOOT, BLOCK, NW_LAG, EMB = 2000, 20.0, 5, 5
N_TRIALS = 3015
SQ = math.sqrt(365)
SEGS = ("llm_in_sample", "clean_holdout")


def dstr(d: int) -> str:
    return str(date.fromordinal(date(1970, 1, 1).toordinal() + int(d)))


# ====================================================================== generic statistics
def sharpe(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan")
    sd = x.std(ddof=1)
    return float(x.mean() / sd * SQ) if sd > 0 else float("nan")


def p_gt(t: float) -> float:
    return float(1 - norm.cdf(t)) if np.isfinite(t) else float("nan")


def p_lt(t: float) -> float:
    return float(norm.cdf(t)) if np.isfinite(t) else float("nan")


def mstat(x: np.ndarray) -> dict:
    m, t, n = nw_t(np.asarray(x, float), NW_LAG)
    return {"mean": m, "t": t, "n": n, "p_gt0": p_gt(t), "p_lt0": p_lt(t), "sharpe": sharpe(x), "ann_mean": m * 365 if np.isfinite(m) else m}


def boot_idx(n: int, seed: int = SEED) -> np.ndarray:
    from ai_trader.research.stress import stationary_boot_idx

    return stationary_boot_idx(n, N_BOOT, BLOCK, np.random.default_rng(seed + n))


def sr_diff(xa: np.ndarray, xb: np.ndarray) -> dict:
    """Paired stationary-bootstrap difference of annualised Sharpe (a - b), one-sided p for > 0 (bootstrap distribution)."""
    ok = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[ok], xb[ok]
    n = len(xa)
    if n < 30:
        return {"n": n, "diff": float("nan"), "p_gt0": float("nan")}
    idx = boot_idx(n)
    d0 = sharpe(xa) - sharpe(xb)
    B = np.array([sharpe(xa[i]) - sharpe(xb[i]) for i in idx])
    B = B[np.isfinite(B)]
    se = float(B.std(ddof=1)) if len(B) > 10 else float("nan")
    t = d0 / se if se and se > 0 else float("nan")
    return {"n": n, "sr_a": sharpe(xa), "sr_b": sharpe(xb), "diff": float(d0), "se": se, "t": float(t), "p_gt0": p_gt(t),
            "p_boot": float(((B - B.mean()) >= d0).mean()) if len(B) else float("nan")}


def const_vol(x: np.ndarray, win: int = 60, min_n: int = 30) -> np.ndarray:
    """z_t = x_t / s_{t-1}; s = sd of x over the prior `win` days (>= min_n), floored at 0.25 x its expanding median."""
    import pandas as pd

    s = pd.Series(x).rolling(win, min_periods=min_n).std().shift(1)
    med = s.expanding(min_periods=1).median()
    s = np.maximum(s.to_numpy(), 0.25 * med.to_numpy())
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(np.isfinite(s) & (s > 0), x / s, np.nan)
    return z


def const_vol_mat(X: np.ndarray) -> np.ndarray:
    return np.column_stack([const_vol(X[:, j]) for j in range(X.shape[1])]) if X.size else X


def seg_verdict(point_ok: bool | None, p_adj: float) -> str:
    if point_ok is None or not np.isfinite(p_adj):
        return "inconclusive"
    if not point_ok:
        return "contradicts"
    return "supports" if p_adj < 0.05 else "inconclusive"


def pooled(a: str, b: str) -> str:
    if a == "supports" and b == "supports":
        return "supports"
    if "contradicts" in (a, b):
        return "contradicts"
    return "inconclusive"


# ====================================================================== streams
class Grid:
    """One replayed grid with its day axis restricted to the active span of a universe."""

    def __init__(self, name: str):
        self.b = XB.Books(name)
        self.name = name
        self.days = self.b.days
        self.arr = None

    def start_day(self, univ: str) -> int:
        cid = XB.cfg_id(XB._c(univ, "H2e", "EW", None, 1, "EW", "DN", "taker"))
        if cid not in self.b.index:
            cid = [c for c in self.b.ids if c.split("|")[2] == "EW"][0]
        g = np.abs(self.b.col(cid, "lo_g"))
        nz = np.flatnonzero(g > 0)
        return int(self.days[nz[0]]) if len(nz) else int(self.days[0])

    def matrix(self, ids: list[str], book: str = "ls", net: str = "fund") -> np.ndarray:
        return np.column_stack([self.b.stream(c, book, net) for c in ids])


def span(days: np.ndarray, start: int) -> np.ndarray:
    return days >= start


def segmask(days: np.ndarray) -> dict[str, np.ndarray]:
    return {"llm_in_sample": days < CUT_DAY, "clean_holdout": days >= CUT_DAY}


def ew_id(univ: str, cost: str = "taker") -> str:
    return XB.cfg_id(XB._c(univ, "H2e", "EW", None, 1, "EW", "DN", cost))


def pid(**kw) -> str:
    c = dict(XB.PRIMARY)
    c.update(kw)
    return XB.cfg_id(c)


def btc_daily_ret(grid: str = "lake_1d") -> tuple[np.ndarray, np.ndarray]:
    d = XF.read_grid(grid)
    j = d["meta"]["syms"].index("BTCUSDT")
    return d["i64"]["day"], d["f64"]["ret"][:, j]


def regime_cells() -> dict[int, str]:
    """BTC v0 cell at each 00:00 UTC (4h market frame, research.regimes.label)."""
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label

    XD._cap_duckdb()
    f = label(market_frame("BTCUSDT", "4h", XD.AS_OF, oi=False))
    f = f.filter(pl.col("close_ts") <= XD.AS_OF).select(pl.col("close_ts").dt.epoch("ms").alias("ms"), "cell")
    ms, cell = f["ms"].to_numpy(), f["cell"].to_list()
    return {int(m // XD.DAY_MS): c for m, c in zip(ms, cell, strict=True) if m % XD.DAY_MS == 0 and c is not None}


def yearly_sharpe(days: np.ndarray, x: np.ndarray) -> dict:
    yrs = np.array([int(dstr(d)[:4]) for d in days])
    out = {}
    for y in sorted(set(yrs)):
        m = yrs == y
        out[str(y)] = {"sharpe": sharpe(x[m]), "mean_ann": float(np.nanmean(x[m]) * 365), "days": int(m.sum())}
    return out


def rolling_sharpe(x: np.ndarray, w: int = 180) -> np.ndarray:
    import pandas as pd

    s = pd.Series(x)
    return (s.rolling(w, min_periods=w // 2).mean() / s.rolling(w, min_periods=w // 2).std() * SQ).to_numpy()


# ====================================================================== the configuration table
def config_table(g: Grid, start: dict[str, int]) -> pl.DataFrame:
    rows = []
    seg = segmask(g.days)
    sm = g.b.sums
    for i, cid in enumerate(g.b.ids):
        c = XB.parse_id(cid)
        act = span(g.days, start[c["univ"]])
        r = {"grid": g.name, "id": cid, **{k: (v if v is not None else "B0") for k, v in c.items()}}
        for book in ("ls", "lo", "so"):
            if book != "lo" and c["mode"] == "EW":
                continue
            for net in ("gross", "fee", "fund"):
                x = g.b.stream(i, book, net)
                for s, m in seg.items():
                    xs = x[m & act]
                    r[f"{book}_{net}_sr_{s[:3]}"] = sharpe(xs)
                    r[f"{book}_{net}_ann_{s[:3]}"] = float(np.mean(xs) * 365) if len(xs) else float("nan")
        fund = g.b.col(i, "ls_fund")
        r["ls_fund_ann_all"] = float(np.mean(fund[act]) * 365)
        r["ls_fee_ann_all"] = float(np.mean(g.b.col(i, "ls_fee")[act]) * 365)
        r["ls_expo_mean"] = float(np.mean(g.b.col(i, "ls_expo")[act]) / max(1, 24 // (4 if "4h" in g.name else 24)))
        iv = max(sm[i, 0], 1)
        r["ls_active_share"] = float(sm[i, 1] / iv)
        r["n_long_mean"] = float(sm[i, 2] / iv)
        r["n_short_mean"] = float(sm[i, 3] / iv)
        r["ls_turnover_per_day"] = float(sm[i, 4] / max(act.sum(), 1))
        rows.append(r)
    return pl.DataFrame(rows)


# ====================================================================== registered tests
def t_book(g: Grid, cid: str, start: int) -> dict:
    act = span(g.days, start)
    out = {"id": cid, "start": dstr(start)}
    x = g.b.stream(cid, "ls", "fund")
    for s, m in segmask(g.days).items():
        mm = m & act
        out[s] = {"net_fund": mstat(x[mm]), "net_fee": mstat(g.b.stream(cid, "ls", "fee")[mm]), "gross": mstat(g.b.stream(cid, "ls", "gross")[mm]),
                  "fund_ann": float(np.mean(g.b.col(cid, "ls_fund")[mm]) * 365), "fee_ann": float(np.mean(g.b.col(cid, "ls_fee")[mm]) * 365),
                  "gross_long_ann": float(np.mean(g.b.col(cid, "ls_gl")[mm]) * 365), "gross_short_ann": float(np.mean(g.b.col(cid, "ls_gs")[mm]) * 365),
                  "active_days": int((np.abs(g.b.col(cid, "ls_expo")[mm]) > 0).sum())}
    out["yearly"] = yearly_sharpe(g.days[act], x[act])
    return out


def evaluate() -> dict:
    ev: dict = {"as_of": str(XD.AS_OF), "n_trials": N_TRIALS, "cutoff_day": dstr(CUT_DAY)}
    G1, G4 = Grid("lake_1d"), Grid("lake_4h")
    start = {u: max(G1.start_day(u), G4.start_day(u)) for u in ("pit", "l")}
    ev["start"] = {u: dstr(d) for u, d in start.items()}
    seg1, seg4 = segmask(G1.days), segmask(G4.days)
    act1 = {u: span(G1.days, start[u]) for u in start}
    act4 = {u: span(G4.days, start[u]) for u in start}

    # ---------------------------------------------------------------- configuration tables
    tab = pl.concat([config_table(G1, start), config_table(G4, start)], how="diagonal_relaxed")
    tab.write_parquet(XD.OUT / "configs.parquet")
    ev["n_configs_table"] = tab.height

    # ---------------------------------------------------------------- book family {1, 2, 3}
    P = pid()
    ev["H1"] = t_book(G1, P, start["pit"])
    ev["H2"] = t_book(G4, P, start["pit"])
    ev["H3"] = t_book(G1, pid(univ="l"), start["l"])
    ev["fam_book"] = {}
    for s in SEGS:
        ps = [ev[h][s]["net_fund"]["p_gt0"] for h in ("H1", "H2", "H3")]
        ev["fam_book"][s] = dict(zip(("H1", "H2", "H3"), holm(ps), strict=True))

    # ---------------------------------------------------------------- legs {4, 5, 6}
    lo = G1.b.stream(P, "lo", "fund")
    so = G1.b.stream(P, "so", "fund")
    ew = G1.b.stream(ew_id("pit"), "lo", "fund")
    bd, br = btc_daily_ret("lake_1d")
    btc = np.full(len(G1.days), np.nan)
    pos = np.searchsorted(G1.days, bd)
    okp = (pos < len(G1.days)) & (G1.days[np.minimum(pos, len(G1.days) - 1)] == bd)
    btc[pos[okp]] = br[okp]
    ev["H4"], ev["H5"], ev["H6"] = {}, {}, {}
    for s, m in seg1.items():
        mm = m & act1["pit"]
        ev["H4"][s] = {"excess": mstat((lo - ew)[mm]), "lo": mstat(lo[mm]), "ew": mstat(ew[mm]), "lo_gross": mstat(G1.b.stream(P, "lo", "gross")[mm])}
        ev["H5"][s] = {"excess": mstat((so + ew)[mm]), "so": mstat(so[mm]), "so_gross": mstat(G1.b.stream(P, "so", "gross")[mm])}
        ev["H6"][s] = ols_alpha(lo[mm], btc[mm])
        ev["H6"][s]["ew_alpha"] = ols_alpha(ew[mm], btc[mm])
    ev["fam_legs"] = {}
    for s in SEGS:
        ps = [ev["H4"][s]["excess"]["p_gt0"], ev["H5"][s]["excess"]["p_gt0"], ev["H6"][s]["p_gt0"]]
        ev["fam_legs"][s] = dict(zip(("H4", "H5", "H6"), holm(ps), strict=True))

    # ---------------------------------------------------------------- comparisons {7, 8, 9 cells, 10, 11}
    x_p = G1.b.stream(P, "ls", "fund")
    isa = seg1["llm_in_sample"] & act1["pit"]
    cand = {b: pid(ranker=b, mode="X") for b in ("XSMOM7", "XSMOM30")}
    best_mom = max(cand, key=lambda b: sharpe(G1.b.stream(cand[b])[isa]))
    ev["H7"] = {"xsmom_star": best_mom, "is_sharpes": {b: sharpe(G1.b.stream(c)[isa]) for b, c in cand.items()}}
    multi = [pid(ranker=a) for a in ("H1", "H2e", "H2h", "H3e", "H3h", "H4")]
    x_multi = G1.matrix(multi).mean(axis=1)
    x_h0 = G1.b.stream(pid(ranker="H0"))
    ev["H8"], ev["H10"], ev["H11"] = {}, {}, {}
    for s, m in seg1.items():
        mm = m & act1["pit"]
        ev["H7"][s] = sr_diff(x_p[mm], G1.b.stream(cand[best_mom])[mm])
        ev["H7"][s]["vs_xsmom_S"] = {b: sr_diff(x_p[mm], G1.b.stream(pid(ranker=b))[mm]) for b in ("XSMOM7", "XSMOM30")}
        ev["H7"][s]["vs_tsmom30"] = sr_diff(x_p[mm], G1.b.stream(pid(ranker="TSMOM30"))[mm])
        ev["H8"][s] = sr_diff(x_multi[mm], x_h0[mm])
        ev["H8"][s]["per_agg"] = {a: sharpe(G1.b.stream(pid(ranker=a))[mm]) for a in XF.AGGS}
        ev["H10"][s] = sr_diff(x_p[mm], G1.b.stream(pid(mode="X"))[mm])
        ev["H11"][s] = sr_diff(x_p[mm], G1.b.stream(pid(ranker="ZOO_EW"))[mm])
    ev["H9"] = breakout_cells(G1, G4, start["pit"])
    ev["fam_cmp"] = {}
    for s in SEGS:
        keys = ["H7", "H8", "H10", "H11"] + [f"H9:{c}" for c in ev["H9"]["cells"]]
        ps = [ev[k][s]["p_gt0"] for k in ("H7", "H8", "H10", "H11")] + [ev["H9"]["cells"][c][s]["p_gt0"] for c in ev["H9"]["cells"]]
        ev["fam_cmp"][s] = dict(zip(keys, holm(ps), strict=True))

    # ---------------------------------------------------------------- validation {12..18} on S_1d (and S_4h reported)
    ev["validation"] = {}
    for gname, G, seg, act in (("1d", G1, seg1, act1["pit"]), ("4h", G4, seg4, act4["pit"])):
        ids = [XB.cfg_id(c) for c in XB.universe_grid("pit") if c["mode"] == "S" and c["ranker"] in XF.AGGS]
        ev["validation"][gname] = validation(G, ids, seg, act, gname)

    # ---------------------------------------------------------------- diagnostics {19, 20}
    cells = regime_cells()
    ev["H19"], ev["H20"] = {}, {}
    cell_arr = np.array([cells.get(int(d), None) for d in G1.days], dtype=object)
    trend = np.isin(cell_arr, ["R1", "R2", "R3", "R7", "R8", "R9"]).astype(float)
    rng_ = np.isin(cell_arr, ["R4", "R5", "R6"])
    fund_p = G1.b.col(P, "ls_fund")
    for s, m in seg1.items():
        mm = m & act1["pit"] & (trend.astype(bool) | rng_)
        ev["H19"][s] = dummy_reg(x_p[mm], trend[mm])
        ev["H19"][s]["per_cell"] = per_cell(x_p, cell_arr, m & act1["pit"])
        ev["H19"][s]["per_cell_lo"] = per_cell(lo - ew, cell_arr, m & act1["pit"])
        mm2 = m & act1["pit"]
        ev["H20"][s] = mstat(fund_p[mm2])
        ev["H20"][s]["fund_share_of_abs_gross"] = float(np.sum(fund_p[mm2]) / max(np.sum(np.abs(G1.b.col(P, "ls_g")[mm2])), 1e-12))
    ev["fam_diag"] = {}
    for s in SEGS:
        ev["fam_diag"][s] = dict(zip(("H19", "H20"), holm([ev["H19"][s]["p_gt0"], ev["H20"][s]["p_lt0"]]), strict=True))

    # ---------------------------------------------------------------- descriptive: TradFi {21}, IX {22}, sensitivities
    ev["H21"] = descriptive_grid("tradfi_1d", "t", XB.cfg_id(XB._c("t", "H2e", "S", None, 3, "EW", "DN")))
    ev["H21"]["all_books"] = {}
    for gn in ("tradfi_1d", "tradfi_4h"):
        Gt = Grid(gn)
        st = Gt.start_day("t")
        for cid in Gt.b.ids:
            x = Gt.b.stream(cid, "lo" if "|EW|" in cid else "ls")
            mm = span(Gt.days, st)
            ev["H21"]["all_books"][f"{gn}:{cid}"] = {s: mstat(x[mm & m]) for s, m in segmask(Gt.days).items()}
    ev["H22"] = descriptive_grid("ix_1d", "ix", XB.cfg_id(XB._c("ix", "H0", "S", None, 5, "EW", "DN")))
    Gi = Grid("ix_1d")
    sti = Gi.start_day("ix")
    ev["H22"]["others"] = {cid: {s: mstat(Gi.b.stream(cid, "lo" if "|EW|" in cid else "ls")[span(Gi.days, sti) & m]) for s, m in segmask(Gi.days).items()}
                           for cid in Gi.b.ids}
    ev["sens"] = {}
    for gn in ("lake_1d_d0", "lake_1d_hl24", "lake_1d_maker"):
        Gs = Grid(gn)
        cid = [c for c in Gs.b.ids if "|S|" in c][0]
        ev["sens"][gn] = {s: mstat(Gs.b.stream(cid)[span(Gs.days, start["pit"]) & m]) for s, m in segmask(Gs.days).items()}
        ev["sens"][gn]["id"] = cid

    # ---------------------------------------------------------------- descriptive extras
    ev["legs_table"] = legs_table(G1, G4, start)
    ev["beta"] = {k: {s: ols_alpha(v[m & act1["pit"]], btc[m & act1["pit"]]) for s, m in seg1.items()}
                  for k, v in {"ls_primary": x_p, "lo_primary": lo, "so_primary": so, "ew_universe": ew}.items()}
    ev["beta_vs_ew"] = {k: {s: ols_alpha(v[m & act1["pit"]], ew[m & act1["pit"]]) for s, m in seg1.items()} for k, v in {"ls_primary": x_p, "lo_primary": lo}.items()}
    ev["capacity"] = capacity()
    ev["robust"] = {"days": [dstr(d) for d in G1.days[act1["pit"]]], "primary_roll180": nan2none(rolling_sharpe(x_p[act1["pit"]])),
                    "lo_excess_roll180": nan2none(rolling_sharpe((lo - ew)[act1["pit"]])),
                    "cum_primary": nan2none(np.cumsum(x_p[act1["pit"]])), "cum_lo": nan2none(np.cumsum(lo[act1["pit"]])),
                    "cum_ew": nan2none(np.cumsum(ew[act1["pit"]])), "cum_so": nan2none(np.cumsum(so[act1["pit"]])),
                    "cum_xsmom": nan2none(np.cumsum(G1.b.stream(cand[best_mom])[act1["pit"]])),
                    "yearly": {k: yearly_sharpe(G1.days[act1["pit"]], v[act1["pit"]]) for k, v in
                               {"primary": x_p, "lo_excess": lo - ew, "xsmom_star": G1.b.stream(cand[best_mom]), "ew": ew}.items()}}
    EVAL.write_text(json.dumps(ev, default=_js, indent=1), encoding="utf-8")
    return ev


def nan2none(x: np.ndarray) -> list:
    return [None if not np.isfinite(v) else round(float(v), 6) for v in x]


def _js(o):  # noqa: ANN001
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return str(o)


def ols_alpha(y: np.ndarray, x: np.ndarray) -> dict:
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    if len(y) < 30:
        return {"n": int(len(y)), "alpha": float("nan"), "t": float("nan"), "p_gt0": float("nan")}
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    n = len(y)
    # Newey-West sandwich
    S = (X * e[:, None]).T @ (X * e[:, None]) / n
    for L_ in range(1, NW_LAG + 1):
        w = 1 - L_ / (NW_LAG + 1)
        G_ = (X[L_:] * e[L_:, None]).T @ (X[:-L_] * e[:-L_, None]) / n
        S += w * (G_ + G_.T)
    Q = np.linalg.inv(X.T @ X / n)
    V = Q @ S @ Q / n
    se = np.sqrt(np.diag(V))
    t = b / se
    return {"n": int(n), "alpha": float(b[0]), "alpha_ann": float(b[0] * 365), "beta": float(b[1]), "t": float(t[0]), "t_beta": float(t[1]),
            "p_gt0": p_gt(float(t[0])), "r2": float(1 - e.var() / y.var()) if y.var() > 0 else float("nan")}


def dummy_reg(y: np.ndarray, d: np.ndarray) -> dict:
    r = ols_alpha(y, d)
    # slope on the dummy = trend minus range
    ok = np.isfinite(y)
    return {"diff": r.get("beta"), "t": r.get("t_beta"), "p_gt0": p_gt(r.get("t_beta", float("nan"))), "n": r["n"],
            "mean_trend": float(np.mean(y[ok & (d > 0.5)])) if (ok & (d > 0.5)).any() else float("nan"),
            "mean_range": float(np.mean(y[ok & (d < 0.5)])) if (ok & (d < 0.5)).any() else float("nan"),
            "days_trend": int((d > 0.5).sum()), "days_range": int((d < 0.5).sum())}


def per_cell(x: np.ndarray, cells: np.ndarray, m: np.ndarray) -> dict:
    out = {}
    pool = float(np.nanmean(x[m])) if m.any() else float("nan")
    for c in [f"R{i}" for i in range(1, 10)]:
        mm = m & (cells == c)
        n = int(mm.sum())
        if n == 0:
            continue
        mu = float(np.mean(x[mm]))
        w = n / (n + 30)
        out[c] = {"days": n, "mean_ann": mu * 365, "shrunk_ann": (w * mu + (1 - w) * pool) * 365, "sharpe": sharpe(x[mm])}
    return out


def breakout_cells(G1: Grid, G4: Grid, start: int) -> dict:
    out = {"cells": {}}
    types = {"B1": ("B1_20", "B1_55"), "B2": ("B2_1", "B2_2"), "B3": ("B3_1.5", "B3_2"), "B4": ("B4_1", "B4_1.5"), "B5": ("B5_TTM", "B5_QW")}
    for rn, G in (("1d", G1), ("4h", G4)):
        act = span(G.days, start)
        base = [c for c in XB.universe_grid("pit") if c["mode"] == "S" and c["ranker"] in XF.AGGS and c["brk"] is None]
        Zb = const_vol_mat(G.matrix([XB.cfg_id(c) for c in base])[act])
        days = G.days[act]
        seg = segmask(days)
        for t, ps in types.items():
            diffs = []
            for p_ in ps:
                Z = const_vol_mat(G.matrix([XB.cfg_id(dict(c, brk=p_)) for c in base])[act])
                diffs.append(Z - Zb)
            d = np.nanmean(np.concatenate(diffs, axis=1), axis=1)
            cell = {}
            for s, m in seg.items():
                cell[s] = mstat(d[m])
                # descriptive: mean Sharpe of the configs with the breakout vs B0
                cell[s]["sr_brk_mean"] = float(np.nanmean([sharpe(G.b.stream(XB.cfg_id(dict(c, brk=p_)))[act][m]) for c in base for p_ in ps]))
                cell[s]["sr_b0_mean"] = float(np.nanmean([sharpe(G.b.stream(XB.cfg_id(c))[act][m]) for c in base]))
            out["cells"][f"{t}_{rn}"] = cell
    return out


def validation(G: Grid, ids: list[str], seg: dict, act: np.ndarray, gname: str) -> dict:
    X = G.matrix(ids)
    isx = X[seg["llm_in_sample"] & act]
    hox = X[seg["clean_holdout"] & act]
    days_is = G.days[seg["llm_in_sample"] & act]
    out: dict = {"K": len(ids)}
    sr_is = np.array([sharpe(isx[:, k]) for k in range(isx.shape[1])])
    best = int(np.nanargmax(sr_is))
    out["is_best"] = {"id": ids[best], "sr_is": float(sr_is[best]), "holdout": mstat(hox[:, best])}
    out["sr_is_quantiles"] = {q: float(np.nanquantile(sr_is, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)}
    out["ew_grid"] = {"llm_in_sample": mstat(isx.mean(1)), "clean_holdout": mstat(hox.mean(1))}
    # CPCV and purged k-fold (in-sample)
    out["cpcv"] = cpcv(isx, EMB, 10, 2)
    out["cpcv"]["picks"] = [ids[i] for i in out["cpcv"]["picks"]]
    out["pkf"] = purged_kfold(isx, EMB, 10)
    out["pkf"]["picks"] = [ids[i] for i in out["pkf"]["picks"]]
    # PBO
    out["pbo"] = pbo_cscv(isx, 16)
    # DSR
    sr_d = sr_is / SQ
    var_sr = float(np.nanvar(sr_d, ddof=1))
    out["dsr"] = {"N3015": deflated_sharpe(isx[:, best], N_TRIALS, var_sr), f"N{len(ids)}": deflated_sharpe(isx[:, best], len(ids), var_sr)}
    # SPA / RC vs XSMOM30 X-mode (same q, W, neutrality)
    D, bench = [], []
    for cid in ids:
        c = XB.parse_id(cid)
        b = XB.cfg_id(XB._c("pit", "XSMOM30", "X", None, c["q"], c["wt"], c["neut"]))
        bench.append(b)
    BM = {b: G.b.stream(b) for b in set(bench)}
    Dfull = np.column_stack([X[:, k] - BM[bench[k]] for k in range(len(ids))])
    D_is = Dfull[seg["llm_in_sample"] & act]
    spa = spa_rc(D_is, BLOCK)
    kb = spa["best_k"]
    spa["best_id"] = ids[kb]
    spa["p_rw_top"] = {ids[int(k)]: v for k, v in spa["p_rw_top"].items()}
    spa["holdout_best_d"] = mstat(Dfull[seg["clean_holdout"] & act][:, kb])
    out["spa"] = spa
    # anchored walk-forward
    out["wf"] = anchored_wf(G, X, ids, seg, act)
    # meta-filter
    out["meta"] = meta_filter(G.days[act], X[act])
    # stability
    out["stability"] = stability(days_is, isx, ids)
    return out


def anchored_wf(G: Grid, X: np.ndarray, ids: list[str], seg: dict, act: np.ndarray) -> dict:
    days = G.days
    yrs = np.array([int(dstr(d)[:4]) for d in days])
    mon = np.array([int(dstr(d)[5:7]) for d in days])
    tests = [("2023", yrs == 2023), ("2024", yrs == 2024), ("2025", yrs == 2025), ("2026H1", (yrs == 2026) & (mon <= 6))]
    oos, oos_ew, picks = [], [], []
    for name, m in tests:
        y0 = int(name[:4])
        tr = act & (yrs < y0) & seg["llm_in_sample"]
        te = act & m & seg["llm_in_sample"]
        if tr.sum() < 180 or te.sum() == 0:
            continue
        sr = np.array([sharpe(X[tr, k]) for k in range(X.shape[1])])
        b = int(np.nanargmax(sr))
        picks.append({"test": name, "id": ids[b], "train_sr": float(sr[b])})
        oos.append(X[te, b])
        oos_ew.append(X[te].mean(1))
    o, e = np.concatenate(oos), np.concatenate(oos_ew)
    tr = act & seg["llm_in_sample"]
    sr = np.array([sharpe(X[tr, k]) for k in range(X.shape[1])])
    b = int(np.nanargmax(sr))
    ho = act & seg["clean_holdout"]
    return {"picks": picks, "oos": mstat(o), "oos_ew": mstat(e), "diff_is": sr_diff(o, e),
            "holdout_pick": ids[b], "holdout": mstat(X[ho, b]), "holdout_ew": mstat(X[ho].mean(1)), "diff_ho": sr_diff(X[ho, b], X[ho].mean(1))}


def meta_filter(days: np.ndarray, X: np.ndarray, n_rand: int = 1000) -> dict:
    ym = np.array([int(dstr(d)[:4]) * 12 + int(dstr(d)[5:7]) - 1 for d in days])
    months = sorted(set(ym))
    msum = {m: X[ym == m].sum(0) for m in months}
    rng = np.random.default_rng(SEED)
    filt = np.full(len(days), np.nan)
    allx = X.mean(1)
    rand = np.full((n_rand, len(days)), np.nan)
    sizes = []
    for i, m in enumerate(months):
        if i < 12:
            continue
        prev = months[i - 12: i]
        trail = (ym >= prev[0]) & (ym < m)
        sr = np.array([sharpe(X[trail, k]) for k in range(X.shape[1])])
        pos = np.sum([msum[p] > 0 for p in prev], axis=0)
        el = np.flatnonzero((sr > 0) & (pos >= 7))
        cur = ym == m
        sizes.append(len(el))
        filt[cur] = X[cur][:, el].mean(1) if len(el) else 0.0
        for r in range(n_rand):
            pick = rng.choice(X.shape[1], size=len(el), replace=False) if len(el) else []
            rand[r, cur] = X[cur][:, pick].mean(1) if len(el) else 0.0
    out = {"mean_eligible": float(np.mean(sizes)) if sizes else float("nan"), "share": float(np.mean(sizes) / X.shape[1]) if sizes else float("nan")}
    cutm = 2026 * 12 + 6
    for s, mm in (("llm_in_sample", ym < cutm), ("clean_holdout", ym >= cutm)):
        ok = mm & np.isfinite(filt)
        f_sr = sharpe(filt[ok])
        r_sr = np.array([sharpe(rand[r, ok]) for r in range(n_rand)])
        out[s] = {"filtered": mstat(filt[ok]), "all": mstat(allx[ok]), "diff": sr_diff(filt[ok], allx[ok]),
                  "p_random": float(np.mean(r_sr >= f_sr)) if np.isfinite(f_sr) else float("nan")}
    return out


def stability(days: np.ndarray, X: np.ndarray, ids: list[str]) -> dict:
    yrs = np.array([int(dstr(d)[:4]) for d in days])
    years = [y for y in (2022, 2023, 2024, 2025) if (yrs == y).sum() >= 200]
    S = np.array([[sharpe(X[yrs == y, k]) for k in range(X.shape[1])] for y in years])
    bests = [ids[int(np.nanargmax(S[i]))] for i in range(len(years))]
    aggs = [XB.parse_id(b)["ranker"] for b in bests]
    brks = [XB.parse_id(b)["brk"] or "B0" for b in bests]
    modal, cnt = Counter(aggs).most_common(1)[0] if aggs else (None, 0)
    rhos = [spearmanr(S[i], S[i + 1], nan_policy="omit")[0] for i in range(len(years) - 1)]
    rho = float(np.nanmean(rhos)) if rhos else float("nan")
    rng = np.random.default_rng(SEED)
    perm = []
    for _ in range(1000):
        rr = [spearmanr(S[i], rng.permutation(S[i + 1]), nan_policy="omit")[0] for i in range(len(years) - 1)]
        perm.append(np.nanmean(rr))
    return {"years": years, "best": bests, "best_agg": aggs, "best_brk": brks, "modal_agg": modal, "modal_count": cnt,
            "spearman": [float(r) for r in rhos], "mean_spearman": rho, "perm_p": float(np.mean(np.array(perm) >= rho)),
            "agg_mean_sr_by_year": {str(y): {a: float(np.nanmean([S[i, k] for k, c in enumerate(ids) if XB.parse_id(c)["ranker"] == a]))
                                             for a in XF.AGGS} for i, y in enumerate(years)}}


def descriptive_grid(gname: str, univ: str, cid: str) -> dict:
    G = Grid(gname)
    st = G.start_day(univ)
    out = t_book(G, cid, st)
    out["is_days"] = int((span(G.days, st) & segmask(G.days)["llm_in_sample"]).sum())
    return out


def legs_table(G1: Grid, G4: Grid, start: dict) -> dict:
    out = {}
    for gn, G in (("1d", G1), ("4h", G4)):
        act = span(G.days, start["pit"])
        for name, cid in {"primary": pid(), "H2e_X": pid(mode="X"), "XSMOM7_X": pid(ranker="XSMOM7", mode="X"), "XSMOM30_X": pid(ranker="XSMOM30", mode="X"),
                          "XSMOM30_S": pid(ranker="XSMOM30"), "TSMOM30_S": pid(ranker="TSMOM30"), "ZOO_EW_S": pid(ranker="ZOO_EW"),
                          "LV30_X": pid(ranker="LV30", mode="X"), "H4_S": pid(ranker="H4"), "H0_S": pid(ranker="H0"),
                          "primary_BN": pid(neut="BN"), "primary_IV": pid(wt="IV"), "primary_q3": pid(q=3)}.items():
            row = {}
            for s, m in segmask(G.days).items():
                mm = m & act
                row[s] = {f"{b}_{n}": sharpe(G.b.stream(cid, b, n)[mm]) for b in ("ls", "lo", "so") for n in ("gross", "fee", "fund")}
                row[s].update({f"{b}_{n}_ann": float(np.mean(G.b.stream(cid, b, n)[mm]) * 365) for b in ("ls", "lo", "so") for n in ("gross", "fund")})
                row[s].update({f"{b}_fee_ann": float(np.mean(G.b.col(cid, f"{b}_fee")[mm]) * 365) for b in ("ls", "lo", "so")})
                row[s].update({f"{b}_funding_ann": float(np.mean(G.b.col(cid, f"{b}_fund")[mm]) * 365) for b in ("ls", "lo", "so")})
            out[f"{gn}:{name}"] = row
        ewc = ew_id("pit")
        out[f"{gn}:EW_universe"] = {s: {"lo_fund": sharpe(G.b.stream(ewc, "lo", "fund")[m & act]), "lo_gross": sharpe(G.b.stream(ewc, "lo", "gross")[m & act]),
                                        "lo_fund_ann": float(np.mean(G.b.stream(ewc, "lo", "fund")[m & act]) * 365)} for s, m in segmask(G.days).items()}
    return out


def capacity() -> dict:
    """Gross capital at which a full-turnover trade of one primary-book name (0.5/q of gross) is <= 1% of the least liquid
    eligible name's trailing-30-day median daily turnover, per rebalance."""
    d = XF.read_grid("lake_1d")
    el = d["f64"]["elig_pit"] > 0.5
    med = np.where(el, d["f64"]["medto"], np.nan)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mn = np.nanmin(med, axis=1)
    cap = 0.01 * mn / (0.5 / 5)
    day = d["i64"]["day"]
    out = {}
    for s, m in segmask(day).items():
        c = cap[m & np.isfinite(cap) & (el.sum(1) >= XB.MIN_NAMES)]
        out[s] = {"median_usd": float(np.median(c)), "p05_usd": float(np.quantile(c, 0.05)), "min_name_turnover_median": float(np.median(mn[m & np.isfinite(mn)]))}
    return out


# ====================================================================== verdicts and recording
def verdicts(ev: dict) -> dict[str, dict]:
    V: dict[str, dict] = {}

    def two(hid: str, stat_is: dict, stat_ho: dict, key_is: str, key_ho: str, fam: str, famkey: str, direction: str = "gt", m: dict | None = None):
        sgn = (lambda v: v > 0) if direction == "gt" else (lambda v: v < 0)
        pis = ev[fam]["llm_in_sample"][famkey]
        pho = ev[fam]["clean_holdout"][famkey]
        vi = seg_verdict(sgn(stat_is[key_is]) if np.isfinite(stat_is[key_is] if stat_is[key_is] is not None else np.nan) else None, pis)
        vh = seg_verdict(sgn(stat_ho[key_ho]) if np.isfinite(stat_ho[key_ho] if stat_ho[key_ho] is not None else np.nan) else None, pho)
        V[hid] = {"llm_in_sample": vi, "clean_holdout": vh, "pooled": pooled(vi, vh), "p_holm": {"llm_in_sample": pis, "clean_holdout": pho},
                  "m": m or {"llm_in_sample": stat_is, "clean_holdout": stat_ho}}

    for h in ("H1", "H2", "H3"):
        two(f"H-XSEW-{h[1:]}", ev[h]["llm_in_sample"]["net_fund"], ev[h]["clean_holdout"]["net_fund"], "mean", "mean", "fam_book", h,
            m={s: ev[h][s] for s in SEGS} | {"yearly": ev[h]["yearly"]})
    two("H-XSEW-4", ev["H4"]["llm_in_sample"]["excess"], ev["H4"]["clean_holdout"]["excess"], "mean", "mean", "fam_legs", "H4", m=ev["H4"])
    two("H-XSEW-5", ev["H5"]["llm_in_sample"]["excess"], ev["H5"]["clean_holdout"]["excess"], "mean", "mean", "fam_legs", "H5", m=ev["H5"])
    two("H-XSEW-6", ev["H6"]["llm_in_sample"], ev["H6"]["clean_holdout"], "alpha", "alpha", "fam_legs", "H6", m=ev["H6"])
    for h in ("H7", "H8", "H10", "H11"):
        two(f"H-XSEW-{h[1:]}", ev[h]["llm_in_sample"], ev[h]["clean_holdout"], "diff", "diff", "fam_cmp", h, m=ev[h])
    # H9: block over 10 cells
    cells = ev["H9"]["cells"]
    cv = {}
    for c, d in cells.items():
        k = f"H9:{c}"
        vi = seg_verdict(d["llm_in_sample"]["mean"] > 0, ev["fam_cmp"]["llm_in_sample"][k])
        vh = seg_verdict(d["clean_holdout"]["mean"] > 0, ev["fam_cmp"]["clean_holdout"][k])
        cv[c] = (vi, vh)
    any_sup = any(a == "supports" and b == "supports" for a, b in cv.values())
    all_neg = all(d["llm_in_sample"]["mean"] <= 0 for d in cells.values())
    vi = "supports" if any(a == "supports" for a, _ in cv.values()) else ("contradicts" if all_neg else "inconclusive")
    vh = "supports" if any_sup else ("contradicts" if all(d["clean_holdout"]["mean"] <= 0 for d in cells.values()) else "inconclusive")
    V["H-XSEW-9"] = {"llm_in_sample": vi, "clean_holdout": vh, "pooled": "supports" if any_sup else ("contradicts" if all_neg else "inconclusive"),
                     "m": {"cells": cells, "cell_verdicts": cv}}
    # validation (S_1d decides)
    v = ev["validation"]["1d"]
    c = v["cpcv"]
    ok_is = c["median"] > 0 and c["n_pos"] >= 7
    vi = "supports" if ok_is else ("contradicts" if c["median"] <= 0 else "inconclusive")
    hb = v["is_best"]["holdout"]
    vh = seg_verdict(hb["mean"] > 0 if np.isfinite(hb["mean"]) else None, hb["p_gt0"])
    V["H-XSEW-12"] = {"llm_in_sample": vi, "clean_holdout": vh, "pooled": pooled(vi, vh), "m": {"1d": {"cpcv": c, "pkf": v["pkf"], "is_best": v["is_best"]},
                                                                                                "4h": {"cpcv": ev["validation"]["4h"]["cpcv"], "is_best": ev["validation"]["4h"]["is_best"]}}}
    pb = v["pbo"]["pbo"]
    vi = "supports" if pb < 0.5 else "contradicts"
    V["H-XSEW-13"] = {"llm_in_sample": vi, "pooled": vi, "m": {"1d": v["pbo"], "4h": ev["validation"]["4h"]["pbo"]}}
    ds = v["dsr"]["N3015"]["dsr"]
    vi = "supports" if ds >= 0.95 else ("contradicts" if ds < 0.5 else "inconclusive")
    vh = seg_verdict(hb["mean"] > 0 if np.isfinite(hb["mean"]) else None, hb["p_gt0"]) if vi == "supports" else ("contradicts" if hb["mean"] <= 0 else "inconclusive")
    V["H-XSEW-14"] = {"llm_in_sample": vi, "clean_holdout": vh, "pooled": pooled(vi, vh), "m": {"dsr": v["dsr"], "is_best": v["is_best"], "4h_dsr": ev["validation"]["4h"]["dsr"]}}
    sp = v["spa"]
    vi = "supports" if sp["p_spa"] < 0.05 else ("contradicts" if sp["best_dbar"] <= 0 else "inconclusive")
    hd = sp["holdout_best_d"]
    vh = seg_verdict(hd["mean"] > 0, hd["p_gt0"])
    V["H-XSEW-15"] = {"llm_in_sample": vi, "clean_holdout": vh, "pooled": pooled(vi, vh), "m": {"1d": sp, "4h": ev["validation"]["4h"]["spa"]}}
    wf = v["wf"]
    di, dh = wf["diff_is"], wf["diff_ho"]
    vi = "supports" if (wf["oos"]["sharpe"] > 0 and di["diff"] > 0 and di["p_gt0"] < 0.05) else ("contradicts" if di["diff"] <= 0 else "inconclusive")
    vh = seg_verdict(dh["diff"] > 0 if np.isfinite(dh["diff"]) else None, dh["p_gt0"])
    V["H-XSEW-16"] = {"llm_in_sample": vi, "clean_holdout": vh, "pooled": pooled(vi, vh), "m": {"1d": wf, "4h": ev["validation"]["4h"]["wf"]}}
    mf = v["meta"]
    a, b = mf["llm_in_sample"], mf["clean_holdout"]
    vi = "supports" if (a["diff"]["diff"] > 0 and a["diff"]["p_gt0"] < 0.05 and a["p_random"] < 0.05) else ("contradicts" if a["diff"]["diff"] <= 0 else "inconclusive")
    vh = "supports" if (b["diff"]["diff"] > 0 and b["diff"]["p_gt0"] < 0.05 and b["p_random"] < 0.05) else ("contradicts" if not (b["diff"]["diff"] > 0) else "inconclusive")
    V["H-XSEW-17"] = {"llm_in_sample": vi, "clean_holdout": vh, "pooled": pooled(vi, vh), "m": {"1d": mf, "4h": ev["validation"]["4h"]["meta"]}}
    st = v["stability"]
    vi = "supports" if (st["modal_count"] >= 3 and st["mean_spearman"] > 0.3 and st["perm_p"] < 0.05) else ("contradicts" if st["mean_spearman"] <= 0 else "inconclusive")
    V["H-XSEW-18"] = {"llm_in_sample": vi, "pooled": vi, "m": {"1d": st, "4h": ev["validation"]["4h"]["stability"]}}
    two("H-XSEW-19", ev["H19"]["llm_in_sample"], ev["H19"]["clean_holdout"], "diff", "diff", "fam_diag", "H19", m=ev["H19"])
    two("H-XSEW-20", ev["H20"]["llm_in_sample"], ev["H20"]["clean_holdout"], "mean", "mean", "fam_diag", "H20", direction="lt", m=ev["H20"])
    h21 = ev["H21"]
    if h21["is_days"] < 120:
        V["H-XSEW-21"] = {"llm_in_sample": "inconclusive", "clean_holdout": "inconclusive", "pooled": "inconclusive",
                          "m": {k: h21[k] for k in ("llm_in_sample", "clean_holdout", "is_days", "start")}}
    else:
        a, b = h21["llm_in_sample"]["net_fund"], h21["clean_holdout"]["net_fund"]
        vi, vh = seg_verdict(a["mean"] > 0, a["p_gt0"]), seg_verdict(b["mean"] > 0, b["p_gt0"])
        V["H-XSEW-21"] = {"llm_in_sample": vi, "clean_holdout": vh, "pooled": pooled(vi, vh), "m": {k: h21[k] for k in ("llm_in_sample", "clean_holdout", "is_days", "start")}}
    h22 = ev["H22"]
    a, b = h22["llm_in_sample"]["net_fund"], h22["clean_holdout"]["net_fund"]
    cap = lambda v_: "inconclusive" if v_ == "supports" else v_  # noqa: E731
    vi, vh = cap(seg_verdict(a["mean"] > 0, a["p_gt0"])), cap(seg_verdict(b["mean"] > 0, b["p_gt0"]))
    V["H-XSEW-22"] = {"llm_in_sample": vi, "clean_holdout": vh, "pooled": pooled(vi, vh), "m": {k: h22[k] for k in ("llm_in_sample", "clean_holdout", "is_days", "start", "others")}}
    return V


NOTES = {
    "H-XSEW-9": ("supports ONLY via the 4h Keltner cell (B2_4h) and mostly mechanically: against B0 the Keltner filter LOWERS in-sample "
                 "gross Sharpe (-0.47 mean over configs) and raises net Sharpe by cutting turnover ~70% in a cost-dominated grid; every B2 "
                 "book still loses net (mean SR -0.97 IS, -2.66 HO). Post-hoc anti-Keltner control (explore.json, exploratory) thins as "
                 "much and does worse (gross dSR -0.91 vs -0.40), so the state carries some relative information. The frozen constant-vol "
                 "z blows up for sparse books (dz ~1e4 in several cells): those cells are uninformative (diary mistake)."),
    "H-XSEW-19": "holdout support = the book loses less on trend days (+0.02%/day) than on range days (-0.15%/day); no cell is profitable net",
    "H-XSEW-13": "single in-sample statistic (CSCV on S_1d); S_4h reported in metrics",
    "H-XSEW-18": "single in-sample statistic (yearly ranks within S_1d)",
    "H-XSEW-21": "TradFi perps, descriptive only; inconclusive by construction if < 120 in-sample book days",
    "H-XSEW-22": "IX daily cache: survivors, membership snapshot 2026-12-05, daily bars, execution at the signal close; capped at inconclusive",
}


def record_all(ev: dict) -> list[dict]:
    from ai_trader.research.hypotheses import record

    V = verdicts(ev)
    rows = []
    for hid, d in V.items():
        note = "XSEW (block verdict rule; Holm within the registered family per segment). " + NOTES.get(hid, "")
        m = json.loads(json.dumps(d["m"], default=_js))
        for seg in ("llm_in_sample", "clean_holdout"):
            if seg in d:
                rows.append(record(hid, seg, d[seg], {"segment_metrics": m.get(seg, m) if isinstance(m, dict) else m, "p_holm": d.get("p_holm")},
                                   note=note.strip(), data="data/research/xsew/eval.json"))
        rows.append(record(hid, "pooled", d["pooled"], {"llm_in_sample": d.get("llm_in_sample"), "clean_holdout": d.get("clean_holdout")},
                           note="pooled = supports iff both support; contradicts iff either contradicts", data="data/research/xsew/eval.json"))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evaluate", "verdicts", "record", "legs"])
    a = ap.parse_args(argv)
    if a.cmd == "evaluate":
        ev = evaluate()
        print(json.dumps({k: v for k, v in verdicts(ev).items()}, default=_js)[:3000])
    elif a.cmd == "legs":  # descriptive table only (fixed key collision 2026-12-14); no registered quantity changes
        ev = json.loads(EVAL.read_text(encoding="utf-8"))
        G1, G4 = Grid("lake_1d"), Grid("lake_4h")
        start = {u: max(G1.start_day(u), G4.start_day(u)) for u in ("pit", "l")}
        ev["legs_table"] = legs_table(G1, G4, start)
        EVAL.write_text(json.dumps(ev, default=_js, indent=1), encoding="utf-8")
    elif a.cmd == "verdicts":
        ev = json.loads(EVAL.read_text(encoding="utf-8"))
        for k, v in verdicts(ev).items():
            print(k, v.get("llm_in_sample"), v.get("clean_holdout"), v["pooled"])
    else:
        ev = json.loads(EVAL.read_text(encoding="utf-8"))
        rows = record_all(ev)
        print(f"recorded {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
