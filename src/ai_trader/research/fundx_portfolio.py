"""FUNDX-P: scenario-conditional portfolios of Bybit-tradable US stock / ETF perp underlyings (research only).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_portfolio extract   # prices (scanner, read-only)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.fundx_portfolio run       # walk-forward + current books

Registered: H-FUNDX-P1 / P2 (research/hypotheses_pending/FUNDX.yaml, scenario definition amended by FUNDX-A1 before any
outcome was viewed). mu_i(s) = B_i lambda(s): B_i = trailing-60-month (min 36) betas of the asset's monthly excess return on
Ken French [Mkt-RF, SMB, HML, RMW, CMA, UMD, own FF12 industry - Mkt]; lambda(s) = next-month premia averaged over the
months whose quadrant was s, shrunk to the unconditional mean with w = n_s / (n_s + 60). Only French months <= D - 1 month
are used (publication lag). Covariance: Ledoit-Wolf on the trailing 252 daily log returns. No orders, no venue calls;
never SPY / SPYUSDT; no leveraged or inverse ETFs.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import date, timedelta

import numpy as np
import polars as pl
from scipy import optimize
from sklearn.covariance import LedoitWolf

from ai_trader.research.fundx_data import OUT, RAW, con, copy, src
from ai_trader.research.fundx_macro import FF_FACT, QSTATES, french, month_end
from ai_trader.research.fundx_signals import nw_t

ROOT_D = OUT.parent
ETFS = {"QQQ": "BusEq", "IWM": None, "SMH": "BusEq", "SOXX": "BusEq", "XLE": "Enrgy", "XLF": "Money", "XLI": "Manuf", "XLK": "BusEq",
        "XLP": "NoDur", "XLU": "Utils", "XLV": "Hlth", "XBI": "Hlth", "IGV": "BusEq", "TLT": None, "GDX": "Other", "ARKK": "BusEq"}
SECTOR_FF = {"TECH": "BusEq", "HLTH": "Hlth", "FINS": "Money", "ENRG": "Enrgy", "UTIL": "Utils", "INDU": "Manuf", "CDIS": "Shops",
             "CSTA": "NoDur", "MATR": "Chems", "COMM": "Telcm", "REAL": "Other"}
FEE_BP = 2.75                     # Bybit TradFi taker per side (config/fees.yaml); maker 0 not assumed
CAP_LS, GROSS, NET, VOL_TGT = 0.05, 2.0, 0.10, 0.10
CAP_LO, GAMMA = 0.08, 4.0
KAPPA = 60
HOLDOUT_D = date(2026, 6, 30)
WF_START = date(2001, 1, 31)


def refuse_spy(names) -> None:
    bad = [n for n in names if "SPY" in str(n).upper()]
    if bad:
        raise ValueError(f"SPY is never used: {bad}")


def assets() -> pl.DataFrame:
    """Bybit US stock perps + registered unlevered ETF perps -> scanner security ids (US primary listing)."""
    u = json.loads((ROOT_D / "dcxt" / "universe.json").read_text(encoding="utf-8"))["symbols"]
    secs = pl.read_parquet(RAW / "secs.parquet").with_columns(pl.col("ticker").str.to_uppercase().str.replace_all(r"[.\-/]", ""))
    secs = secs.sort("is_active", descending=True).unique("ticker", keep="first")
    rows = []
    for s, r in u.items():
        if r["region"] != "US" or r["type"] not in ("stock", "etf"):
            continue
        t = r["underlying"].upper().replace(".", "").replace("-", "")
        if r["type"] == "etf" and r["underlying"].upper() not in ETFS:
            continue
        rows.append({"symbol": s, "type": r["type"], "tkey": t, "underlying": r["underlying"]})
    a = pl.DataFrame(rows).join(secs.select(pl.col("ticker").alias("tkey"), "security_id", "issuer_id", "security_type", "sector_id", "name"),
                                on="tkey", how="left")
    refuse_spy(a["symbol"].to_list() + a["underlying"].to_list())
    a = a.with_columns(pl.when(pl.col("type") == "etf").then(pl.col("underlying").replace_strict(ETFS, default=None))
                       .otherwise(pl.col("sector_id").replace_strict(SECTOR_FF, default=None)).alias("ff_ind"))
    return a


def extract() -> None:
    a = assets().filter(pl.col("security_id").is_not_null())
    ids = ",".join(f"'{s}'" for s in a["security_id"].to_list())
    c = con("800MB")
    copy(c, f"""SELECT security_id, date, CAST(close AS DOUBLE) AS close, CAST(close AS DOUBLE) * adj_factor AS adj_close, split_factor AS sf
                FROM {src('normalized/prices_daily/region=US')} WHERE security_id IN ({ids}) AND date >= DATE '1994-01-01' AND close > 0""",
         "port_daily")
    c.close()
    a.write_parquet(OUT / "port_assets.parquet")


# ------------------------------------------------------------------ optimisers


def _ls_obj(w, mu, S, rho=200.0):
    g = np.sqrt(w * w + 1e-10)
    gross, net = g.sum(), w.sum()
    pen = rho * max(0.0, gross - GROSS) ** 2 + rho * max(0.0, abs(net) - NET) ** 2
    f = -(mu @ w - 0.5 * GAMMA * w @ S @ w) + pen
    grad = -(mu - GAMMA * S @ w) + 2 * rho * max(0.0, gross - GROSS) * (w / g) + 2 * rho * max(0.0, abs(net) - NET) * np.sign(net)
    return f, grad


def long_short(mu: np.ndarray, S: np.ndarray) -> np.ndarray:
    n = len(mu)
    r = optimize.minimize(_ls_obj, np.zeros(n), args=(mu, S), jac=True, method="L-BFGS-B", bounds=[(-CAP_LS, CAP_LS)] * n,
                          options={"maxiter": 500})
    w = r.x
    w -= np.sign(w.sum()) * max(0.0, abs(w.sum()) - NET) / n         # enforce the net band exactly
    vol = math.sqrt(max(w @ S @ w, 1e-12) * 12)
    if vol > 0:
        k = VOL_TGT / vol
        k = min(k, GROSS / max(np.abs(w).sum(), 1e-12), CAP_LS / max(np.abs(w).max(), 1e-12))
        w = w * k
    return w


def _lo_obj(w, mu, S, rho=500.0):
    s = w.sum() - 1
    f = -(mu @ w - 0.5 * GAMMA * w @ S @ w) + rho * s * s
    return f, -(mu - GAMMA * S @ w) + 2 * rho * s


def long_only(mu: np.ndarray, S: np.ndarray) -> np.ndarray:
    n = len(mu)
    r = optimize.minimize(_lo_obj, np.full(n, 1 / n), args=(mu, S), jac=True, method="L-BFGS-B", bounds=[(0, CAP_LO)] * n,
                          options={"maxiter": 500})
    w = np.clip(r.x, 0, CAP_LO)
    for _ in range(50):                                             # renormalise to sum 1 under the cap
        w = w / w.sum()
        if w.max() <= CAP_LO + 1e-9:
            break
        w = np.minimum(w, CAP_LO)
    return w


def inv_vol(S: np.ndarray) -> np.ndarray:
    v = 1 / np.sqrt(np.diag(S))
    w = v / v.sum()
    for _ in range(50):
        if w.max() <= CAP_LO + 1e-9:
            break
        w = np.minimum(w, CAP_LO)
        w = w / w.sum()
    return w


# ------------------------------------------------------------------ inputs


def monthly_panel() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    a = pl.read_parquet(OUT / "port_assets.parquet")
    d = pl.read_parquet(RAW / "port_daily.parquet").sort("security_id", "date")
    d = d.with_columns(pl.col("adj_close").log().alias("la"), (pl.col("close") * pl.col("sf")).log().alias("lp"))
    d = d.with_columns(pl.col("date").dt.month_end().alias("M"))
    m = d.group_by("security_id", "M").agg(pl.col("la").last(), pl.col("lp").last(), pl.col("date").last().alias("last_day")).sort("security_id", "M")
    m = m.with_columns((pl.col("la").shift(-1).over("security_id") - pl.col("la")).alias("r_tot_next"),
                       (pl.col("lp").shift(-1).over("security_id") - pl.col("lp")).alias("r_px_next"),
                       (pl.col("la") - pl.col("la").shift(1).over("security_id")).alias("r_tot"),
                       (pl.col("M").shift(-1).over("security_id")).alias("M_next"))
    # keep only consecutive months
    m = m.with_columns(pl.when(pl.col("M_next") == (pl.col("M") + pl.duration(days=1)).dt.month_end()).then(pl.col("r_tot_next")).alias("r_tot_next"),
                       pl.when(pl.col("M_next") == (pl.col("M") + pl.duration(days=1)).dt.month_end()).then(pl.col("r_px_next")).alias("r_px_next"))
    d = d.with_columns((pl.col("la") - pl.col("la").shift(1).over("security_id")).alias("r1"))
    return a, m, d.select("security_id", "date", "r1")


def costs_inputs(a: pl.DataFrame) -> dict[str, tuple[float, float]]:
    """Per symbol: (half-spread bp from the DCXT spread model at the 2026-12-18 turnover, monthly funding paid by longs)."""
    sm = json.loads((ROOT_D / "dcxt" / "spread_model.json").read_text(encoding="utf-8"))
    snap = json.loads((ROOT_D / "altwk" / "tickers_20261218T2107.json").read_text(encoding="utf-8"))
    tv = {t["symbol"]: float(t.get("turnover24h") or 0) for t in snap["list"]}
    out = {}
    fdir = ROOT_D / "dcxt" / "raw" / "funding"
    for s in a["symbol"].to_list():
        hs = 0.5 * math.exp(sm["a"] + sm["b"] * math.log(max(tv.get(s, 3e5), 3e5)))
        f = 0.0
        p = fdir / f"{s}.parquet"
        if p.exists():
            fr = pl.read_parquet(p)
            if fr.height:
                f = float(fr["rate"].mean()) * 3 * 30.4
        out[s] = (hs, f)
    return out


def scenario_premia(sc: pl.DataFrame, ff: pl.DataFrame, D: date, label: str = "Q") -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, int]]:
    """lambda(s) per state from French months M(t+1) <= D - 1 month, shrunk to the unconditional mean."""
    cols = FF_FACT + [f"a_{i}" for i in ("NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm", "Utils", "Shops", "Hlth", "Money", "Other")]
    lim = month_end(D.year, D.month) - timedelta(days=0)
    lim = (date(lim.year, lim.month, 1) - timedelta(days=1))           # previous month-end
    ffm = {r["M"]: np.array([r[c] for c in cols]) for r in ff.select("M", *cols).to_dicts()}
    X, lab = [], []
    for t, s in zip(sc["D"].to_list(), sc[label].to_list(), strict=True):
        nm = month_end(t.year + (t.month == 12), t.month % 12 + 1)
        if s is None or nm > lim or nm not in ffm:
            continue
        X.append(ffm[nm])
        lab.append(s)
    X = np.array(X)
    lab = np.array(lab, dtype=object)
    allm = X.mean(0)
    out, ns = {}, {}
    for s in QSTATES:
        sel = lab == s
        n = int(sel.sum())
        ns[s] = n
        w = n / (n + KAPPA)
        out[s] = w * (X[sel].mean(0) if n else allm) + (1 - w) * allm
    return out, allm, ns


IND_ORDER = ["NoDur", "Durbl", "Manuf", "Enrgy", "Chems", "BusEq", "Telcm", "Utils", "Shops", "Hlth", "Money", "Other"]


def betas(m: pl.DataFrame, ff: pl.DataFrame, a: pl.DataFrame, D: date) -> dict[str, np.ndarray]:
    """Per asset: OLS betas on [6 factors, own industry - Mkt] over the trailing 60 months <= D - 1 month (min 36)."""
    lim = date(D.year, D.month, 1) - timedelta(days=1)
    f = ff.filter((pl.col("M") <= lim) & (pl.col("M") > lim - timedelta(days=61 * 31)))
    fm = {r["M"]: r for r in f.to_dicts()}
    ind_of = dict(zip(a["security_id"].to_list(), a["ff_ind"].to_list(), strict=True))
    out = {}
    sub = m.filter((pl.col("M") <= lim) & (pl.col("M") > lim - timedelta(days=61 * 31)) & pl.col("r_tot").is_not_null())
    for (sid,), g in sub.group_by(["security_id"]):
        rows = [(r["r_tot"], fm.get(r["M"])) for r in g.select("M", "r_tot").to_dicts()]
        rows = [(y, x) for y, x in rows if x is not None]
        if len(rows) < 36:
            continue
        ind = ind_of.get(sid)
        X = np.array([[x[c] for c in FF_FACT] + [x[f"a_{ind}"] if ind else 0.0] for _, x in rows])
        y = np.array([math.exp(yv) - 1 - x["RF"] for yv, x in rows])
        if not ind:
            X = X[:, :6]
        Xc = np.c_[np.ones(len(y)), X]
        b, *_ = np.linalg.lstsq(Xc, y, rcond=None)
        bb = np.zeros(7)
        bb[: X.shape[1]] = b[1:]
        out[sid] = bb
    return out


def mu_vec(ids: list[str], B: dict[str, np.ndarray], lam: np.ndarray, ind_of: dict[str, str | None]) -> np.ndarray:
    mu = []
    for sid in ids:
        b = B[sid]
        ind = ind_of.get(sid)
        li = lam[6 + IND_ORDER.index(ind)] if ind else 0.0
        mu.append(float(b[:6] @ lam[:6] + b[6] * li))
    return np.array(mu)


def cov_at(d: pl.DataFrame, ids: list[str], D: date) -> tuple[list[str], np.ndarray]:
    sub = d.filter((pl.col("date") <= D) & (pl.col("date") > D - timedelta(days=380)) & pl.col("security_id").is_in(ids))
    wide = sub.pivot(on="security_id", index="date", values="r1").sort("date").tail(252)
    keep = [c for c in ids if c in wide.columns and wide[c].is_not_null().sum() >= 200]
    X = wide.select(keep).to_numpy()
    X = np.where(np.isfinite(X), X, 0.0)
    S = LedoitWolf().fit(X).covariance_ * 21                     # monthly
    return keep, S


# ------------------------------------------------------------------ walk-forward


def max_dd(r: np.ndarray) -> float:
    if len(r) == 0:
        return float("nan")
    c = np.cumsum(np.log1p(r))
    return float(np.max(np.maximum.accumulate(c) - c))


def stats_block(r: np.ndarray) -> dict:
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return {"months": len(r)}
    m, t, n = nw_t(r, 3)
    return {"months": n, "mean_m": m, "t": t, "vol_ann": float(r.std(ddof=1) * math.sqrt(12)),
            "sharpe_ann": float(m / r.std(ddof=1) * math.sqrt(12)) if r.std() > 0 else float("nan"), "max_dd": max_dd(r)}


def run() -> dict:
    a, m, d = monthly_panel()
    ff = french()
    sc = pl.read_parquet(OUT / "scenarios.parquet")
    qmap = dict(zip(sc["D"].to_list(), sc["Q"].to_list(), strict=True))
    ci = costs_inputs(a)
    sym_of = dict(zip(a["security_id"].to_list(), a["symbol"].to_list(), strict=True))
    ind_of = dict(zip(a["security_id"].to_list(), a["ff_ind"].to_list(), strict=True))
    rf_m = {r["M"]: r["RF"] for r in ff.select("M", "RF").to_dicts()}
    Ms = sorted(m["M"].unique().to_list())
    Ms = [x for x in Ms if WF_START <= x <= date(2026, 11, 30)]
    nxt = {r["security_id"]: {} for r in a.to_dicts()}
    mrows = m.select("security_id", "M", "r_tot_next", "r_px_next").to_dicts()
    for r in mrows:
        nxt.setdefault(r["security_id"], {})[r["M"]] = (r["r_tot_next"], r["r_px_next"])
    prev = {k: {} for k in ("ls", "lo", "iv", "ew")}
    rows = []
    for D in Ms:
        s = qmap.get(D)
        if s is None:
            continue
        lam, _, _ = scenario_premia(sc, ff, D)
        B = betas(m, ff, a, D)
        alive = [sid for sid in B if D in nxt.get(sid, {}) and nxt[sid][D][1] is not None]
        if len(alive) < 15:
            continue
        ids, S = cov_at(d, alive, D)
        if len(ids) < 15:
            continue
        mu = mu_vec(ids, B, lam[s], ind_of)
        books = {"ls": long_short(mu, S), "lo": long_only(mu, S), "iv": inv_vol(S), "ew": np.full(len(ids), 1 / len(ids))}
        rt = np.array([math.exp(nxt[i][D][0]) - 1 if nxt[i][D][0] is not None else 0.0 for i in ids])
        rp = np.array([math.exp(nxt[i][D][1]) - 1 for i in ids])
        hs = np.array([ci.get(sym_of[i], (5.0, 0.0))[0] for i in ids])
        fu = np.array([ci.get(sym_of[i], (5.0, 0.0))[1] for i in ids])
        nm = month_end(D.year + (D.month == 12), D.month % 12 + 1)
        rf = rf_m.get(nm, rf_m.get(max(rf_m), 0.003))
        row = {"D": D, "Q": s, "n_assets": len(ids)}
        for k, w in books.items():
            wp = prev[k]
            w_old = np.array([wp.get(i, 0.0) for i in ids])
            turn = float(np.abs(w - w_old).sum() + sum(abs(v) for i, v in wp.items() if i not in set(ids)))
            cost = float(np.sum(np.abs(w - w_old) * (FEE_BP + hs)) / 1e4)
            gross_tot = float(w @ rt) - (rf if k != "ls" else rf * float(w.sum()))       # stock-equivalent excess return
            net_perp = float(w @ rp) - float(np.sum(np.where(w > 0, w * fu, w * fu))) - cost - (rf if k != "ls" else 0.0)
            row[f"{k}_gross"] = gross_tot
            row[f"{k}_net"] = net_perp
            row[f"{k}_turn"] = turn
            row[f"{k}_exante_mu"] = float(mu @ w)
            # drift the weights with realised returns for next month's turnover
            g = w * (1 + rp)
            denom = 1 + float(w @ rp) if k != "ls" else 1.0
            prev[k] = {i: float(v / denom) for i, v in zip(ids, g, strict=True)}
        rows.append(row)
    wf = pl.DataFrame(rows)
    wf.write_parquet(OUT / "portfolio_wf.parquet")
    res: dict = {"walk_forward": {}, "by_scenario": {}}
    ins = wf.filter(pl.col("D") < HOLDOUT_D)
    hol = wf.filter(pl.col("D") >= HOLDOUT_D)
    for k in ("ls", "lo", "iv", "ew"):
        res["walk_forward"][k] = {"llm_in_sample": {"gross": stats_block(ins[f"{k}_gross"].to_numpy()), "net": stats_block(ins[f"{k}_net"].to_numpy()),
                                                    "turnover_m": float(ins[f"{k}_turn"].mean())},
                                  "clean_holdout": {"gross": stats_block(hol[f"{k}_gross"].to_numpy()), "net": stats_block(hol[f"{k}_net"].to_numpy())}}
    for s in QSTATES:
        sub = ins.filter(pl.col("Q") == s)
        res["by_scenario"][s] = {k: {"net": stats_block(sub[f"{k}_net"].to_numpy()), "gross": stats_block(sub[f"{k}_gross"].to_numpy())} for k in ("ls", "lo", "iv", "ew")}
    rel = (ins["lo_net"] - ins["ew_net"]).to_numpy()
    relh = (hol["lo_net"] - hol["ew_net"]).to_numpy()
    res["P2_rel"] = {"llm_in_sample": stats_block(rel), "clean_holdout": stats_block(relh)}
    res["current"] = current_books(a, m, d, ff, sc, ci, ind_of, sym_of)
    (OUT / "portfolio.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


def current_books(a, m, d, ff, sc, ci, ind_of, sym_of) -> dict:
    D = d["date"].max()
    lam, allm, ns = scenario_premia(sc, ff, date(2026, 12, 18))
    B = betas(m, ff, a, date(2026, 12, 18))
    alive = [sid for sid in B if d.filter((pl.col("security_id") == sid) & (pl.col("date") >= D - timedelta(days=10))).height > 0]
    ids, S = cov_at(d, alive, D)
    try:
        cur = json.loads((OUT / "current_read.json").read_text(encoding="utf-8"))
        p = cur["p_quadrant"]
    except FileNotFoundError:
        p = {s: 0.25 for s in QSTATES}
    name = dict(zip(a["security_id"].to_list(), a["name"].to_list(), strict=True))
    sector = dict(zip(a["security_id"].to_list(), a["sector_id"].fill_null("ETF").to_list(), strict=True))
    out = {"as_of_prices": str(D), "n_assets": len(ids), "lambda_months": ns, "p_quadrant": p, "books": {}}
    lam_blend = sum(p[s] * lam[s] for s in QSTATES)
    for s, lv in list(lam.items()) + [("blend_current_probs", lam_blend)]:
        mu = mu_vec(ids, B, lv, ind_of)
        books = {"ls": long_short(mu, S), "lo": long_only(mu, S)}
        bo = {}
        for k, w in books.items():
            er = float(mu @ w) * 12
            vol = math.sqrt(max(w @ S @ w, 0) * 12)
            hs = np.array([ci.get(sym_of[i], (5.0, 0.0))[0] for i in ids])
            order = np.argsort(-w)
            top_long = [{"symbol": sym_of[ids[j]], "name": name.get(ids[j]), "w": round(float(w[j]), 4), "mu_ann": round(float(mu[j] * 12), 4)} for j in order[:12] if w[j] > 1e-4]
            top_short = [{"symbol": sym_of[ids[j]], "name": name.get(ids[j]), "w": round(float(w[j]), 4), "mu_ann": round(float(mu[j] * 12), 4)} for j in order[::-1][:12] if w[j] < -1e-4]
            sec = {}
            for j, i in enumerate(ids):
                sec[sector.get(i, "?")] = sec.get(sector.get(i, "?"), 0.0) + float(w[j])
            bo[k] = {"exante_ret_ann": er, "exante_vol_ann": vol, "exante_sharpe": er / vol if vol > 0 else float("nan"),
                     "gross": float(np.abs(w).sum()), "net": float(w.sum()), "n_positions": int((np.abs(w) > 1e-4).sum()),
                     "entry_cost_bp_of_nav": float(np.sum(np.abs(w) * (FEE_BP + hs)) / 1e4 * 1e4), "top_long": top_long, "top_short": top_short,
                     "sector_net": {k2: round(v, 4) for k2, v in sorted(sec.items(), key=lambda x: -abs(x[1]))}}
        out["books"][s] = bo
    return out


def main(argv: list[str] | None = None) -> int:
    a = (argv or sys.argv[1:]) or ["run"]
    if a[0] == "extract":
        extract()
    elif a[0] == "run":
        run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
