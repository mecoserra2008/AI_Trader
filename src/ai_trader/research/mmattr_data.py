"""MMATTR data: one-off P&L attribution of the weekend close-anchored market maker R* F0 (D 32 sigma, L 1, m 1, E1).

    uv run python -m ai_trader.research.mmattr_data build   -> data/research/mmattr/{sw,fills,wk}.parquet

Reuses existing outputs only (no replay is re-run):
- primary P&L: WKMMT's per-symbol queue engine Q_250_1m (data/research/wkmmt/rows_T.parquet + runs/<fri>/<sym>/fills.csv.gz);
- robustness: WKMMT's single-symbol bars B (rows_B.parquet) and WKMMR's U97 capped bar book (wkmmr/rep.parquet, R* F0);
- weekend panel, P_ref, sigma_W, W_q minute grids: data/research/wkmm/ (panel.parquet, gap_panel.parquet, grid/<fri>.npz);
- BTC 1 m klines: data/research/wkmmx/k1m/BTCUSDT.parquet; GDELT: wkmmr_news (point in time, a day is known from d+1 00:00 UTC).

Per symbol-weekend decomposition (USD, as-traded prices, divided by the WKMMT price scale k; exact identity):
    net = edge_ref + drift + exit
    edge_ref = sum_i s_i q_i (P_ref - p_i)        >= 0 by construction (sell above P_ref, buy below)
    drift    = x_Te (M_Te - P_ref)                 inventory left at T_e marked from the anchor to the T_e mid
    exit     = net - edge_ref - drift              crossing the book at T_e + all fees (taker, gold-token maker)
Level units: L = 32 sigma_W (sigma_W = the 1 m weekend sigma of the previous <= 4 weekends, the one R* used); one fill at
the level earns ~1 L of edge.

Feature timing (see FEATURES): 'pre' = known at the Friday close or at W_q start (Fri 20:00 ET, before the first quote);
'con' = contemporaneous (inside the weekend): explains P&L, cannot be traded.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research import wkmm_study as ws

ROOT = Path(__file__).resolve().parents[3]
WT = ROOT / "data" / "research" / "wkmmt"
WR = ROOT / "data" / "research" / "wkmmr"
WK = ROOT / "data" / "research" / "wkmm"
WX = ROOT / "data" / "research" / "wkmmx"
OUT = ROOT / "data" / "research" / "mmattr"
ENGINE = "Q_250_1m"
D_LEVEL = 32.0
WQ_MIN = 2700           # Fri 20:00 ET .. Sun 17:00 ET
LATE_MIN = 360          # "late" = the last 6 h before T_e
FWD_FRI = date(2026, 12, 11)
CUTOFF = ws.CUTOFF      # llm_in_sample < 2026-07-01 <= clean_holdout

# name: (timing, description)
FEATURES = {
    # contemporaneous, symbol-weekend
    "reach": ("con", "max |log(P/P_ref)| over W_q (1 m highs/lows) in level units L"),
    "two_way": ("con", "both S1 and B1 reached (bar highs/lows)"),
    "end_lv": ("con", "|log(P_Te/P_ref)| in L"),
    "rev_share": ("con", "1 - d_Te / d_max: share of the largest deviation returned by T_e (1 = back at P_ref)"),
    "late_rev": ("con", "(d(T_e - 6 h) - d_Te) / d_max: share of the max deviation returned in the last 6 h"),
    "rv_ratio": ("con", "weekend realised 1 m sd / sigma_W (log)"),
    "vr2": ("con", "variance ratio VR(2) of weekend 1 m returns (< 1 = mean reverting)"),
    "hurst": ("con", "aggregated-variance Hurst exponent of weekend 1 m returns, scales 1..64 min"),
    "beta_qqq": ("con", "5 m beta of the symbol to the QQQ perp inside W_q"),
    "beta_btc": ("con", "5 m beta of the symbol to BTCUSDT inside W_q"),
    "log_turn": ("con", "log weekend turnover (USD, W_q)"),
    "log_dep10": ("con", "log USD depth within 10 bp at T_e (both sides)"),
    "qqq_move": ("con", "|QQQ perp log move Fri close -> T_e| (weekend level)"),
    "btc_move": ("con", "|BTC log move US Fri close -> T_e| (weekend level)"),
    "gri_sat": ("con", "GDELT gri_GLOBAL, Saturday (known Sun 00:00 UTC)"),
    "reopen_giveback": ("con", "1 - d_open / d_Te: share of the T_e deviation given back at the reopen"),
    # predetermined
    "ws_lv": ("pre", "|log(P_ws/P_ref)| in L: move between the close and the first quote (known at W_q start)"),
    "fri_ret": ("pre", "|last 6.5 h return into the close| / (sigma_F sqrt 390)"),
    "sigf_ratio": ("pre", "log(Friday-session 1 m sd / sigma_W)"),
    "vr_prev": ("pre", "mean VR(2) of the symbol's previous <= 4 weekends"),
    "hurst_prev": ("pre", "mean Hurst of the previous <= 4 weekends"),
    "beta_qqq_prev": ("pre", "mean |beta to QQQ| of the previous <= 4 weekends"),
    "reach_prev": ("pre", "mean reach of the previous <= 4 weekends"),
    "turn_prev": ("pre", "log mean weekend turnover of the previous <= 4 weekends"),
    "mm_prev": ("pre", "the symbol's expanding mean R* P&L (Q, in L) over all previous weekends (track record)"),
    "weeks_listed": ("pre", "log(1 + weeks since the perp listed)"),
    "half_spread": ("pre*", "snapshot half spread in bp (universe snapshot 2026-12-12; static, NOT point in time)"),
    "gri_ws": ("pre", "GDELT gri_GLOBAL max(Thu, Fri) (known at W_q start)"),
    "news_n_ws": ("pre", "GDELT log article count max(Thu, Fri)"),
    "qqq_fri": ("pre", "QQQ perp last 6.5 h return into the close (weekend level)"),
    "mkt_sigf": ("pre", "cross-sectional median Friday sigma_F / sigma_W (weekend level, log)"),
    "book_prev": ("pre", "previous weekend's R* book P&L per symbol-weekend (Q, in L; weekend level)"),
}
CLASSES = ("us_stock", "etf", "asia_equity", "fx", "metal", "metal_token", "oil")


def segment(fri: date) -> str:
    if fri >= FWD_FRI:
        return "forward"
    return ws.segment(fri)


def _d(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fri"] = pd.to_datetime(df.fri).dt.date
    return df


# ---------------------------------------------------------------- run-level decomposition

def decompose(spec: dict, fills: pd.DataFrame, net: float, m_te: float, variant: str = ENGINE) -> dict:
    """Exact split of one symbol-weekend's net (USD at B's notional) into edge_ref + drift + exit.
    `fills` = the run's fills.csv rows (all variants); m_te = the as-traded L2 mid at T_e (te_book)."""
    k = float(spec.get("_meta", {}).get("p_scale", 1.0))
    p_ref = float(spec["p_ref"])
    lot = float(spec["lot_qty"])
    f = fills[fills.variant == variant]
    tr = f[f.kind != "exit"]
    ex = f[f.kind == "exit"]
    s, q, p = tr.side.to_numpy(float), tr.qty.to_numpy(float), tr.price.to_numpy(float)
    inv = float(np.sum(s * q))
    if len(ex) and np.isfinite(ex.mid0.iloc[0]):
        m_te = float(ex.mid0.iloc[0])
    edge_ref = float(np.sum(s * q * (p_ref - p))) / k
    edge_mid = float(np.sum(s * q * (tr.mid0.to_numpy(float) - p))) / k if len(tr) else 0.0
    drift = inv * (m_te - p_ref) / k if abs(inv) > 1e-12 else 0.0
    if not np.isfinite(drift):
        drift = 0.0
    buys = float(q[s > 0].sum()) / lot
    sells = float(q[s < 0].sum()) / lot
    return {"edge_ref": edge_ref, "edge_mid": edge_mid, "drift": drift, "exit": net - edge_ref - drift,
            "buys_lots": buys, "sells_lots": sells,
            "inv_lots": inv / lot, "m_te": m_te, "p_ref_tr": p_ref, "lot_qty": lot, "k": k,
            "first_fill_h": float((tr.ts.min() - spec["start_ms"]) / 3.6e6) if len(tr) else np.nan,
            "fills_clamped_n": float((tr.clamped > 0).sum()) if len(tr) else 0.0}


def runs_decomposition(rows: pd.DataFrame, te: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk runs/<fri>/<sym>/ for the Q rows; returns (per symbol-weekend decomposition, per fill table)."""
    tem = te.assign(mid=(te.bid + te.ask) / 2).set_index(["fri", "symbol"]).mid
    out, fl = [], []
    for r in rows.itertuples(index=False):
        d = WT / "runs" / r.fri.isoformat() / r.symbol
        spec = json.loads((d / "spec.json").read_text(encoding="utf-8"))
        fz = pd.read_csv(d / "fills.csv.gz")
        m_te = float(tem.get((r.fri, r.symbol), np.nan))
        hs_te = np.nan
        if (d / "l1m.csv.gz").is_file():       # the T_e touch (te_book's definition; also covers the forward weekend)
            l1 = pd.read_csv(d / "l1m.csv.gz", usecols=["ts", "bid", "ask"])
            l1 = l1[l1.ts <= spec["end_ms"]].tail(1)
            if len(l1) and l1.bid.iloc[0] > 0 and l1.ask.iloc[0] > 0:
                m_te = float((l1.bid.iloc[0] + l1.ask.iloc[0]) / 2) if not np.isfinite(m_te) else m_te
                hs_te = float((l1.ask.iloc[0] - l1.bid.iloc[0]) / 2)
        dec = decompose(spec, fz, float(r.net), m_te)
        m_te = dec["m_te"]
        k_, lq = dec["k"], dec["lot_qty"]
        # cost of crossing one lot at T_e at the touch (half spread + taker), USD at B's notional
        dec["cost_lot_te"] = lq * (hs_te + float(spec["taker_fee"]) * m_te) / k_ if np.isfinite(hs_te) else np.nan
        out.append({"fri": r.fri, "symbol": r.symbol, **dec, "sigma": float(spec["sigma"])})
        f = fz[(fz.variant == ENGINE) & (fz.kind != "exit")]
        if len(f):
            k, p_ref, lv = dec["k"], dec["p_ref_tr"], D_LEVEL * float(spec["sigma"])
            g = pd.DataFrame({"fri": r.fri, "symbol": r.symbol, "ts": f.ts.values, "side": f.side.values,
                              "price": f.price.values, "w": f.qty.values / dec["lot_qty"], "kind": f.kind.values,
                              "clamped": f.clamped.values,
                              "h_in": (f.ts.values - spec["start_ms"]) / 3.6e6,
                              "edge_ref_bp": f.side.values * (p_ref / f.price.values - 1) * 1e4,
                              "edge_ref_lv": f.side.values * np.log(p_ref / f.price.values) / lv,
                              "edge_mid_bp": f.side.values * (f.mid0.values / f.price.values - 1) * 1e4,
                              "to_te_bp": f.side.values * (m_te / f.price.values - 1) * 1e4 if np.isfinite(m_te) else np.nan,
                              **{f"mk{h}": f.side.values * (f[f"mid_{hs}"].values / f.price.values - 1) * 1e4
                                 for h, hs in zip((1, 5, 15, 60), (60, 300, 900, 3600))},
                              "usd_per_lot": dec["lot_qty"] * p_ref / k,
                              # this fill held to T_e and marked at the T_e mid (sums to edge_ref + drift per book)
                              "usd_te": f.side.values * f.qty.values * (m_te - f.price.values) / k,
                              "signed_lots": f.side.values * f.qty.values / dec["lot_qty"]})
            fl.append(g)
    return pd.DataFrame(out), (pd.concat(fl, ignore_index=True) if fl else pd.DataFrame())


# ---------------------------------------------------------------- path statistics (pure functions, unit tested)

def vr2(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if len(r) < 60 or np.var(r) <= 0:
        return np.nan
    r = r - r.mean()
    r2 = r[1:] + r[:-1]
    return float(np.var(r2) / (2 * np.var(r)))


def hurst_aggvar(r: np.ndarray, scales=(1, 2, 4, 8, 16, 32, 64)) -> float:
    """Var(sum of m returns) ~ m^{2H}; slope of log var on log m, over non-overlapping blocks."""
    r = r[np.isfinite(r)]
    xs, ys = [], []
    for m in scales:
        n = len(r) // m
        if n < 10:
            break
        v = np.var(r[: n * m].reshape(n, m).sum(1))
        if v > 0:
            xs.append(np.log(m))
            ys.append(np.log(v))
    if len(xs) < 3:
        return np.nan
    return float(np.polyfit(xs, ys, 1)[0] / 2)


def path_stats(c: np.ndarray, h: np.ndarray, lo: np.ndarray, p_ref: float, lv: float) -> dict:
    """Deviation path statistics on a W_q minute grid (closes c, highs h, lows lo; prices on P_ref's scale)."""
    d = np.log(c / p_ref)
    up = float(np.nanmax(np.log(h / p_ref)))
    dn = float(np.nanmax(-np.log(lo / p_ref)))
    i = int(np.nanargmax(np.abs(d)))
    d_max, d_end = float(d[i]), float(d[-1])
    d_late = float(d[-LATE_MIN - 1]) if len(d) > LATE_MIN else np.nan
    rev = 1 - d_end / d_max if abs(d_max) > 0 else np.nan
    late = (d_late - d_end) / d_max if abs(d_max) > 0 else np.nan
    r1 = np.diff(np.log(c))
    return {"reach": max(up, dn) / lv, "up_lv": up / lv, "dn_lv": dn / lv, "two_way": float(up >= lv and dn >= lv),
            "dmax_lv": d_max / lv, "dend_lv": d_end / lv, "end_lv": abs(d_end) / lv, "t_max_h": i / 60.0,
            "rev_share": rev, "late_rev": late, "vr2": vr2(r1), "hurst": hurst_aggvar(r1), "rv1": float(np.std(r1))}


def beta(y: np.ndarray, x: np.ndarray) -> float:
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 50 or np.var(x[ok]) <= 0:
        return np.nan
    return float(np.cov(y[ok], x[ok])[0, 1] / np.var(x[ok], ddof=1))


def gini_signed(x) -> float:
    """Gini with negative values allowed (Raffinetti-Siletti-Vernizzi normalisation): sum|xi-xj| / (2 n sum|x|), in [0, 1]."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 or np.sum(np.abs(x)) == 0:
        return np.nan
    xs = np.sort(x)
    # sum_{i,j} |xi - xj| = 2 sum_i (2i - n - 1) x_(i), i = 1..n
    s = 2 * np.sum((2 * np.arange(1, n + 1) - n - 1) * xs)
    return float(s / (2 * n * np.sum(np.abs(x))))


def gini_pos(x) -> float:
    """Classic Gini on non-negative values."""
    x = np.sort(np.asarray(x, float))
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 or x.sum() <= 0 or (x < 0).any():
        return np.nan
    return float(np.sum((2 * np.arange(1, n + 1) - n - 1) * x) / (n * x.sum()))


def classify(buys: float, sells: float, edge_ref: float, drift: float) -> str:
    if buys + sells <= 0:
        return "no_fill"
    if buys > 0 and sells > 0:
        return "two_way"
    return "one_way_reverted" if edge_ref + drift > 0 else "one_way_ran"


# ---------------------------------------------------------------- weekend features

def _grid_features(panel: pd.DataFrame, sig: pd.Series, btc: pd.DataFrame | None) -> pd.DataFrame:
    out = []
    pk = panel.set_index(["fri", "symbol"])
    for fri in sorted(panel.fri.unique()):
        g = ws.load_grid(fri)
        if g is None:
            continue
        syms = g["syms"]
        C, H, Lo = g["C"], g["H"], g["L"]
        q5 = None
        if "QQQUSDT" in syms:
            qc = C[:, syms.index("QQQUSDT")]
            q5 = np.diff(np.log(qc[::5]))
        b5 = None
        if btc is not None:
            tt = ws.weekend_times(fri, "us_stock")
            bb = btc[btc.fri == fri.isoformat()]
            if len(bb):
                bc = ws.grid_close(bb, tt["ws"], tt["te"]).values
                if np.isfinite(bc).all() and len(bc) == C.shape[0]:
                    b5 = np.diff(np.log(bc[::5]))
        for j, s in enumerate(syms):
            if (fri, s) not in pk.index:
                continue
            p_ref = float(pk.loc[(fri, s), "p_ref"])
            sg = float(sig.get((fri, s), np.nan))
            if not (np.isfinite(p_ref) and np.isfinite(sg) and sg > 0):
                continue
            st = path_stats(C[:, j], H[:, j], Lo[:, j], p_ref, D_LEVEL * sg)
            r5 = np.diff(np.log(C[::5, j]))
            st["beta_qqq"] = beta(r5, q5) if q5 is not None else np.nan
            st["beta_btc"] = beta(r5, b5) if b5 is not None else np.nan
            out.append({"fri": fri, "symbol": s, **st})
        del g, C, H, Lo
    return pd.DataFrame(out)


def _friday_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Last 6.5 h return into the underlying's close, per symbol-weekend (k1m, one symbol file at a time)."""
    u = ws.universe().set_index("symbol")
    out = []
    for sym, g in panel.groupby("symbol"):
        bars = ws.load_k1m(sym)
        if not len(bars):
            continue
        tc = (bars.t.values.astype("datetime64[ns]").astype("int64"), bars.c.values)
        reg = u.region.get(sym, "")
        reg = reg if isinstance(reg, str) else ""
        for r in g.itertuples(index=False):
            tt = ws.weekend_times(r.fri, r.aclass, reg)
            p0 = ws.price_at(tc, tt["t_c"] - pd.Timedelta(minutes=390), 30)
            p1 = ws.price_at(tc, tt["t_c"] - pd.Timedelta(minutes=60), 30)
            out.append({"fri": r.fri, "symbol": sym, "fri_ret_raw": np.log(r.p_ref / p0) if p0 > 0 else np.nan,
                        "fri_last_h": np.log(r.p_ref / p1) if p1 > 0 else np.nan})
        del bars, tc
    return pd.DataFrame(out)


def _btc_weekend(fris) -> pd.DataFrame:
    f = WX / "k1m" / "BTCUSDT.parquet"
    if not f.is_file():
        return pd.DataFrame(columns=["fri"])
    b = pd.read_parquet(f, columns=["t", "c", "h", "l", "fri"])
    b["t"] = pd.to_datetime(b.t, utc=True)
    out = []
    for fri in fris:
        bb = b[b.fri == fri.isoformat()]
        if not len(bb):
            continue
        tt = ws.weekend_times(fri, "us_stock")
        tc = (bb.t.values.astype("datetime64[ns]").astype("int64"), bb.c.values)
        p_c, p_ws, p_te = (ws.price_at(tc, tt[k], 30) for k in ("t_c", "ws", "te"))
        w = bb[(bb.t >= tt["ws"]) & (bb.t < tt["te"])]
        r1 = np.diff(np.log(w.c.values)) if len(w) > 60 else np.array([np.nan])
        out.append({"fri": fri, "btc_d_te": np.log(p_te / p_c), "btc_d_ws": np.log(p_ws / p_c),
                    "btc_maxabs": float(max(np.log(w.h.max() / p_c), -np.log(w.l.min() / p_c))) if len(w) else np.nan,
                    "btc_rv1": float(np.nanstd(r1))})
    return _d(pd.DataFrame(out)) if out else pd.DataFrame(columns=["fri"])


def _news(fris) -> pd.DataFrame:
    from ai_trader.research import wkmmr_news as wn
    s = wn._load("market").set_index("date")
    out = []
    for fri in fris:
        thu, sat = fri - timedelta(days=1), fri + timedelta(days=1)

        def g(col, days):
            v = [s[col].get(d) for d in days]
            v = [x for x in v if x is not None and np.isfinite(x)]
            return float(max(v)) if v else np.nan
        out.append({"fri": fri, "gri_ws": g("gri_GLOBAL", [thu, fri]), "gri_sat": g("gri_GLOBAL", [sat]),
                    "news_n_ws": g("total_log_n", [thu, fri]), "news_n_sat": g("total_log_n", [sat]),
                    "gri_sun": g("gri_GLOBAL", [fri + timedelta(days=2)])})
    return pd.DataFrame(out)


def _prev_mean(df: pd.DataFrame, col: str, n: int = 4, expanding: bool = False) -> pd.Series:
    """Mean of the symbol's previous (strictly earlier) values; df sorted by symbol, fri."""
    g = df.groupby("symbol")[col]
    if expanding:
        return g.transform(lambda x: x.shift(1).expanding().mean())
    return g.transform(lambda x: x.shift(1).rolling(n, min_periods=1).mean())


# ---------------------------------------------------------------- build

def build() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = _d(pd.read_parquet(WT / "rows_T.parquet"))
    rows = rows[rows.variant == ENGINE].reset_index(drop=True)
    fw = _d(pd.read_parquet(WT / "fwd" / FWD_FRI.isoformat() / "rows.parquet"))
    fw = fw[fw.variant == ENGINE]
    te = _d(pd.concat([pd.read_parquet(WT / "te_book.parquet"),
                       pd.read_parquet(WT / "fwd_te_book.parquet")] if (WT / "fwd_te_book.parquet").is_file()
                      else [pd.read_parquet(WT / "te_book.parquet")], ignore_index=True))
    q = pd.concat([rows, fw.assign(segment="forward")], ignore_index=True)
    have = q[["fri", "symbol"]].apply(lambda r: (WT / "runs" / r.fri.isoformat() / r.symbol / "spec.json").is_file(), axis=1)
    q = q[have].reset_index(drop=True)
    dec, fills = runs_decomposition(q, te)
    sw = q.merge(dec, on=["fri", "symbol"], how="left")
    sw["segment"] = sw.fri.map(segment)

    # robustness engines
    rb = _d(pd.read_parquet(WT / "rows_B.parquet"))
    fb = _d(pd.read_parquet(WT / "fwd_rows_B.parquet"))
    rb = pd.concat([rb, fb], ignore_index=True)[["fri", "symbol", "net", "fills", "sigma", "half_spread", "p_ref"]]
    rb = rb.rename(columns={"net": "net_B", "fills": "fills_B", "sigma": "sigma_B", "p_ref": "p_ref_kl"})
    rep = _d(pd.read_parquet(WR / "rep.parquet"))
    rep = rep[(rep.strat == "R_D32_L1_m1") & (rep.cell == "F0")][["fri", "symbol", "net", "fills"]]
    rep = rep.rename(columns={"net": "net_cap", "fills": "fills_cap"})
    sw = sw.merge(rb, on=["fri", "symbol"], how="left").merge(rep, on=["fri", "symbol"], how="left")
    sw["L"] = D_LEVEL * sw.sigma
    sw["y_lv"] = sw.net / (sw.lot_usd * sw.L)                 # P&L in level units (one level fill = ~1)
    sw["y_bp"] = sw.net / sw.lot_usd * 1e4                     # P&L in bp of one lot
    for c in ("edge_ref", "drift", "exit", "edge_mid"):
        sw[f"{c}_lv"] = sw[c] / (sw.lot_usd * sw.L)
    sw["pattern"] = [classify(b, s, e, d) for b, s, e, d in zip(sw.buys_lots, sw.sells_lots, sw.edge_ref, sw.drift)]

    # weekend panel + path features (historical + forward where the panel has it)
    panel = _d(pd.read_parquet(WK / "panel.parquet"))
    panel = panel[panel.symbol.isin(set(sw.symbol))]
    sig = sw.set_index(["fri", "symbol"]).sigma
    btc = None
    if (WX / "k1m" / "BTCUSDT.parquet").is_file():
        btc = pd.read_parquet(WX / "k1m" / "BTCUSDT.parquet", columns=["t", "c", "fri"])
        btc["t"] = pd.to_datetime(btc.t, utc=True)
    gf = _grid_features(panel[panel.fri.isin(set(sw.fri))], sig, btc)
    del btc
    fr = _friday_returns(panel[panel.fri.isin(set(sw.fri))])
    gp = _d(pd.read_parquet(WK / "gap_panel.parquet"))[["fri", "symbol", "R", "G", "M"]].rename(columns={"R": "gap_R", "G": "gap_G", "M": "gap_M"})
    pc = panel[["fri", "symbol", "sig_f", "vr", "vr_z", "sig_wq_own", "sig_wq_sd", "turn_wq", "d_ws", "d_te", "d_t_open",
                "r_open", "maxabs_d", "sig_w", "active", "min_te", "min_t_open"]]
    sw = sw.merge(pc, on=["fri", "symbol"], how="left").merge(gf, on=["fri", "symbol"], how="left")
    sw = sw.merge(fr, on=["fri", "symbol"], how="left").merge(gp, on=["fri", "symbol"], how="left")
    sw = sw.merge(te[["fri", "symbol", "dep10_bid", "dep10_ask", "win_usd_median_min"]], on=["fri", "symbol"], how="left")
    u = ws.universe().set_index("symbol")
    sw["sector"] = sw.symbol.map(u.sector)
    sw["launch"] = pd.to_datetime(sw.symbol.map(u.launch_ms), unit="ms").dt.date

    # symbol-weekend features
    sw["ws_lv"] = (sw.d_ws.abs() / sw.L)
    sw["fri_ret"] = sw.fri_ret_raw.abs() / (sw.sig_f * np.sqrt(390))
    sw["sigf_ratio"] = np.log(sw.sig_f / sw.sigma)
    sw["rv_ratio"] = np.log(sw.rv1 / sw.sigma)
    sw["log_turn"] = np.log1p(sw.turn_wq)
    sw["log_dep10"] = np.log1p(sw.dep10_bid + sw.dep10_ask)
    sw["reopen_giveback"] = 1 - sw.d_t_open / sw.d_te
    sw.loc[sw.d_te.abs() < 1e-4, "reopen_giveback"] = np.nan
    sw["weeks_listed"] = np.log1p([max((f - l).days / 7, 0) if isinstance(l, date) else np.nan for f, l in zip(sw.fri, sw.launch)])
    sw["half_spread"] = sw.half_spread * 1e4
    sw = sw.sort_values(["symbol", "fri"]).reset_index(drop=True)
    sw["abs_beta_qqq"] = sw.beta_qqq.abs()
    for c, n in (("vr2", "vr_prev"), ("hurst", "hurst_prev"), ("abs_beta_qqq", "beta_qqq_prev"), ("reach", "reach_prev")):
        sw[n] = _prev_mean(sw, c)
    sw["turn_prev"] = np.log1p(_prev_mean(sw, "turn_wq"))
    sw["mm_prev"] = _prev_mean(sw, "y_lv", expanding=True)

    # weekend-level
    fris = sorted(sw.fri.unique())
    news = _d(_news(fris))
    bt = _btc_weekend(fris)
    qq = sw[sw.symbol == "QQQUSDT"][["fri", "d_te", "maxabs_d", "d_t_open", "r_open", "fri_ret_raw", "d_ws"]]
    qq = qq.rename(columns={"d_te": "qqq_d_te", "maxabs_d": "qqq_maxabs", "d_t_open": "qqq_d_open", "r_open": "qqq_r_open",
                            "fri_ret_raw": "qqq_fri", "d_ws": "qqq_d_ws"})
    sw = sw.merge(news, on="fri", how="left").merge(bt, on="fri", how="left").merge(qq, on="fri", how="left")
    sw["qqq_move"] = sw.qqq_d_te.abs()
    sw["btc_move"] = sw.btc_d_te.abs()
    mk = sw.groupby("fri").sigf_ratio.median().rename("mkt_sigf")
    bk = sw[sw.segment != "forward"].groupby("fri").y_lv.mean().sort_index().shift(1).rename("book_prev")
    sw = sw.merge(mk, on="fri", how="left").merge(bk, on="fri", how="left")
    sw = sw.sort_values(["fri", "symbol"]).reset_index(drop=True)

    sw.to_parquet(OUT / "sw.parquet", index=False)
    fills = fills.merge(sw[["fri", "symbol", "aclass", "segment", "L", "pattern"]], on=["fri", "symbol"], how="left")
    fills.to_parquet(OUT / "fills.parquet", index=False)
    return {"sw": len(sw), "fills": len(fills), "hist": int((sw.segment != "forward").sum()),
            "net_Q_hist": float(sw[sw.segment != "forward"].net.sum()),
            "max_identity_err": float((sw.net - sw.edge_ref - sw.drift - sw.exit).abs().max())}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    return _d(pd.read_parquet(OUT / "sw.parquet")), _d(pd.read_parquet(OUT / "fills.parquet"))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    a = ap.parse_args(argv)
    if a.cmd == "build":
        print(json.dumps(build(), indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
