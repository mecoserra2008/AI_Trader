"""ACFR part 4: gated applications. H-ACFR-11 vol targeting of the TRB EW 4h trend book (rvx_risk construction) with
sigma_hat from the H-ACFR-8 forecasts; H-ACFR-12 VRP timing of the OPTX weekly ATM straddle with 168h forecasts.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.p4 voltarget   -> res/p4_voltarget.json
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.acfr.p4 vrp         -> res/p4_vrp.json
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from ai_trader.research.acfr import data as D

RES = D.OUT / "res"
P3 = D.OUT / "p3"
HOUR = 3_600_000
BOOK_SIGMAS = ("M0", "HAR_log", "RFSV", "V2_g2", "M2")


def gate(h: int) -> dict:
    r = json.loads((RES / "p3vol.json").read_text(encoding="utf-8"))[str(h)]["llm_in_sample"]["qlike"]
    return {"V2_g2": r["V2_g2"], "HAR_log": r["HAR_log"], "open": bool(r["V2_g2"] <= r["HAR_log"])}


def sigma_map(s: str) -> dict | None:
    """{book: (origins, sigma)} for one symbol: ACFR h=4 forecasts (level of the 4h RV sum) and RVX M0 / M2."""
    import pyarrow.parquet as pq

    p = P3 / f"{s}.npz"
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=False)
    org = z["origin"]
    mp = {nm: (org, np.sqrt(np.exp(z[f"h4_{nm}"].astype(float)))) for nm in ("HAR_log", "RFSV", "V2_g2")}
    z.close()
    t = pq.read_table(D.ROOT / "data" / "research" / "rvx" / "pred_4.parquet", columns=["origin", "m_M0", "s2_M0", "m_M2", "s2_M2"],
                      filters=[("sym", "=", s)])
    if t.num_rows:
        o = t.column("origin").to_numpy().astype(np.int64)
        oi = np.argsort(o)
        for nm in ("M0", "M2"):
            v = np.sqrt(np.exp(t.column(f"m_{nm}").to_numpy().astype(float) + t.column(f"s2_{nm}").to_numpy().astype(float) / 2))
            mp[nm] = (o[oi], v[oi])
    return mp


def sigma_maps() -> list[str]:
    return [s for s in D.A20 if (P3 / f"{s}.npz").exists()]


def build_books(maps: dict) -> dict:
    import pyarrow.parquet as pq

    from ai_trader.research import trx_data as TD
    from ai_trader.research import trx_rules as RU
    from ai_trader.research.rvx_risk import at_origin

    grid = np.unique(pq.read_table(TD.BARS / "C_4h.parquet", columns=["ts"]).column("ts").to_numpy())
    grid = grid[grid >= TD.START_MS]
    T = len(grid)
    keys = ("ret", "fund", "cost", "A", "mae") + tuple(f"lev_{b}" for b in BOOK_SIGMAS) + tuple(f"sig_{b}" for b in BOOK_SIGMAS)
    cols = {k: [] for k in keys}
    syms = []
    import polars as pl

    for sym in maps:
        TD.refuse_spy([sym])
        b = pl.from_arrow(pq.read_table(TD.BARS / "C_4h.parquet", filters=[("sym", "=", sym)]))
        mp = sigma_map(sym)
        if b.height == 0 or mp is None:
            continue
        b = b.sort("ts")
        if b.height < RU.WARM + 20:
            continue
        a = RU.sym_arrays(b)
        s = RU.signals(a["o"], a["h"], a["lo"], a["c"])["ew"]
        ts = a["ts"]
        keep = ts >= TD.START_MS
        idx = np.searchsorted(grid, ts[keep])
        r_trx = RU.run_book(a, s)
        sig = {nm: at_origin(*mp[nm], ts) if nm in mp else np.full(len(ts), np.nan) for nm in BOOK_SIGMAS}
        fc = np.all([np.isfinite(v) for v in sig.values()], axis=0)
        A = r_trx["active"] & fc
        row = {"ret": a["ret"], "fund": np.nan_to_num(a["fund"]), "cost": np.nan_to_num(a["cost"]), "A": A}
        sg = None
        for nm in BOOK_SIGMAS:
            aa = dict(a)
            aa["sig"] = np.r_[sig[nm][1:], np.nan]
            lev = RU.run_book(aa, s)["lev"]
            row[f"lev_{nm}"] = np.where(A, lev, 0.0)
            row[f"sig_{nm}"] = sig[nm]
            if nm == "M0":
                sg = np.sign(lev)
        o, h, lo = a["o"], a["h"], a["lo"]
        with np.errstate(divide="ignore", invalid="ignore"):
            row["mae"] = np.where(sg > 0, np.log(o / lo), np.where(sg < 0, np.log(h / o), np.nan))
        for k, v in row.items():
            full = np.zeros(T, dtype=bool) if v.dtype == bool else np.full(T, np.nan if k.startswith("sig_") or k == "mae" else 0.0)
            full[idx] = v[keep]
            cols[k].append(full)
        syms.append(sym)
    out = {k: np.column_stack(v) for k, v in cols.items()}
    out["ts"], out["syms"] = grid, np.array(syms)
    return out


def tail_stats(x: np.ndarray, ts: np.ndarray) -> dict:
    wk = (ts // (7 * 86_400_000))
    u, inv = np.unique(wk, return_inverse=True)
    w = np.bincount(inv, x)
    q = np.quantile(x, 0.05)
    return {"cvar5_bar": float(x[x <= q].mean()), "worst_week": float(w.min()), "worst_bar": float(x.min())}


def voltarget() -> dict:
    from ai_trader.research import rvx_core as K
    from ai_trader.research import trb_core as TK
    from ai_trader.research import trx_data as TD
    from ai_trader.research.rvx_risk import ANN, coverage_cells, ew_book

    g = gate(4)
    res = {"gate": g}
    if not g["open"]:
        res["note"] = "gate closed: V2_g2 IS 4h QLIKE > HAR_log; not run (registered)"
        (RES / "p4_voltarget.json").write_text(json.dumps(res, default=float), encoding="utf-8")
        return res
    P = build_books(sigma_maps())
    ts = P["ts"]
    seg = TD.segment(ts)
    books, nact = {}, None
    for nm in BOOK_SIGMAS:
        books[nm], nact = ew_book(P[f"lev_{nm}"], P["A"], P["ret"], P["fund"], P["cost"])
    live = nact > 0
    Pc = {"A": P["A"], "mae": P["mae"], "sign": np.sign(P["lev_M0"]), "sig_M0": P["sig_M0"], "sig_W": P["sig_V2_g2"], "ts": ts}
    cov, _ = coverage_cells(Pc)
    res.update({"pairs": int(P["A"].any(0).sum()), "syms": P["syms"].tolist(), "coverage": cov})
    for i, sg in ((0, "IS"), (1, "HO")):
        m = live & (seg == i)
        res.setdefault("sharpe", {})[sg] = {
            "bars": int(m.sum()), "mean_active": float(nact[m].mean()),
            "sharpe_ann": {nm: TK.sharpe(books[nm][m]) * ANN for nm in BOOK_SIGMAS},
            "ann_vol": {nm: float(np.std(books[nm][m], ddof=1) * ANN) for nm in BOOK_SIGMAS},
            "V2_vs_M0": K.sharpe_noninf(books["V2_g2"][m], books["M0"][m], ANN, seed=20261222 + i),
            "V2_vs_HAR": K.sharpe_noninf(books["V2_g2"][m], books["HAR_log"][m], ANN, reps=1000, seed=20261232 + i),
            "tails": {nm: tail_stats(books[nm][m], ts[m]) for nm in BOOK_SIGMAS},
            "turnover_mean_abs_dlev": float(np.mean(np.abs(np.diff(P["lev_V2_g2"][m], axis=0))))}
    for sg in ("IS", "HO"):
        c = cov[sg]["coverage_error_test"]
        ni = res["sharpe"][sg]["V2_vs_M0"]["noninferior"]
        inferior = res["sharpe"][sg]["V2_vs_M0"]["ci90"][1] < -0.05
        res.setdefault("verdict", {})[sg] = ("supports" if (c["p"] < 0.05 and ni) else "contradicts" if inferior else "inconclusive")
    (RES / "p4_voltarget.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    return res


def vrp() -> dict:
    import polars as pl

    from ai_trader.research import trb_core as TK

    g = gate(24)
    res = {"gate": g}
    if not g["open"]:
        res["note"] = "gate closed: V2_g2 IS 24h QLIKE > HAR_log; not run (registered)"
        (RES / "p4_vrp.json").write_text(json.dumps(res, default=float), encoding="utf-8")
        return res
    T = pl.read_parquet(D.ROOT / "data" / "research" / "optx" / "short_trades.parquet").filter(
        (pl.col("kind") == "straddle") & (pl.col("cost") == "base") & (pl.col("status") == "ok"))
    rows = {}
    for coin, sym in (("BTC", "BTCUSDT"), ("ETH", "ETHUSDT")):
        z = np.load(P3 / f"{sym}.npz", allow_pickle=False)
        org = z["origin"]
        F = {nm: np.exp(z[f"h168_{nm}"].astype(float)) for nm in ("HAR_log", "RFSV", "V2_g2")}
        ly = z["h168_ly"].astype(float)
        z.close()
        t = T.filter(pl.col("coin") == coin).sort("entry")
        ent = (t["entry"].cast(pl.Datetime("ms")).cast(pl.Int64).to_numpy() + 8 * HOUR).astype(np.int64)
        j = np.searchsorted(org, ent)
        ok = (j < len(org)) & (org[np.minimum(j, len(org) - 1)] == ent)
        iv = 0.5 * (t["iv_C"].to_numpy() + t["iv_P"].to_numpy())
        imp = iv ** 2 * 7 / 365
        r = {"entry": ent, "net": t["net_pct"].to_numpy(), "imp": imp, "ok": ok,
             "rv_real": np.where(ok, np.exp(ly[np.minimum(j, len(org) - 1)]), np.nan)}
        for nm, f in F.items():
            r[f"vrp_{nm}"] = np.where(ok, imp - f[np.minimum(j, len(org) - 1)], np.nan)
        rows[coin] = r
    # weekly book: mean over the 2 coins of net_pct x position
    weeks = np.unique(np.r_[rows["BTC"]["entry"], rows["ETH"]["entry"]])
    seg = np.where(weeks >= D.CUTOFF_MS, 1, 0)

    def book(pos_fn):
        out = np.zeros(len(weeks))
        n = np.zeros(len(weeks))
        for coin, r in rows.items():
            jj = np.searchsorted(weeks, r["entry"])
            pos = pos_fn(r)
            out[jj] += np.where(r["ok"], r["net"] * pos, 0.0)
            n[jj] += r["ok"]
        return np.where(n > 0, out / np.maximum(n, 1), np.nan)

    alw = book(lambda r: np.ones(len(r["net"])))
    books = {"always": alw}
    for nm in ("HAR_log", "RFSV", "V2_g2"):
        books[f"{nm}_a"] = book(lambda r, nm=nm: (r[f"vrp_{nm}"] > 0).astype(float))
        med = np.nanmedian(np.r_[[v for c in rows.values() for v in c[f"vrp_{nm}"][(c["entry"] < D.CUTOFF_MS) & c["ok"]]]])
        books[f"{nm}_b"] = book(lambda r, nm=nm, med=med: (r[f"vrp_{nm}"] > med).astype(float))
    ok_w = np.isfinite(alw)
    rng = np.random.default_rng(20261222)

    def sh(x):
        return TK.sharpe(x) * math.sqrt(52)

    def boot_diff(a, b, m, reps=2000):
        a, b = a[m], b[m]
        n = len(a)
        obs = sh(a) - sh(b)
        ds = np.empty(reps)
        for i in range(reps):
            ix = TK.stat_boot_idx(n, 4.0, rng)
            ds[i] = sh(a[ix]) - sh(b[ix])
        return {"diff": float(obs), "p_le0": float(np.mean(ds <= 0)), "n": int(n)}

    for i, sg in ((0, "IS"), (1, "HO")):
        m = ok_w & (seg == i)
        r = {"weeks": int(m.sum()), "sharpe": {k: sh(v[m]) for k, v in books.items()},
             "mean_pct": {k: float(np.mean(v[m])) for k, v in books.items()},
             "worst_week": {k: float(np.min(v[m])) for k, v in books.items()},
             "share_on": {k: float(np.mean(v[m] != 0)) for k, v in books.items()}}
        for rule in ("a", "b"):
            r[f"V2_{rule}_vs_always"] = boot_diff(books[f"V2_g2_{rule}"], alw, m)
            r[f"V2_{rule}_vs_HAR"] = boot_diff(books[f"V2_g2_{rule}"], books[f"HAR_log_{rule}"], m)
        # forecast quality at entries: corr(VRP_hat, net)
        for nm in ("HAR_log", "RFSV", "V2_g2"):
            xs, ys = [], []
            for c in rows.values():
                mm = c["ok"] & ((c["entry"] >= D.CUTOFF_MS) == bool(i))
                xs += list(c[f"vrp_{nm}"][mm])
                ys += list(c["net"][mm])
            xs, ys = np.array(xs), np.array(ys)
            f_ = np.isfinite(xs) & np.isfinite(ys)
            r.setdefault("corr_vrp_net", {})[nm] = float(np.corrcoef(xs[f_], ys[f_])[0, 1]) if f_.sum() > 10 else None
            r.setdefault("mean_vrp_hat", {})[nm] = float(np.mean(xs[f_])) if f_.sum() else None
        im, rr = [], []
        for c in rows.values():
            mm = c["ok"] & ((c["entry"] >= D.CUTOFF_MS) == bool(i)) & np.isfinite(c["rv_real"])
            im += list(c["imp"][mm])
            rr += list(c["rv_real"][mm])
        r["mean_implied_var"] = float(np.mean(im)) if im else None
        r["mean_realised_rv168"] = float(np.mean(rr)) if rr else None
        res[sg] = r
    for sg in ("IS", "HO"):
        r = res[sg]
        sup = any(r[f"V2_{u}_vs_always"]["diff"] > 0 and r[f"V2_{u}_vs_always"]["p_le0"] < 0.05 and
                  r[f"V2_{u}_vs_HAR"]["diff"] > 0 and r[f"V2_{u}_vs_HAR"]["p_le0"] < 0.05 for u in ("a", "b"))
        con = all(r[f"V2_{u}_vs_always"]["diff"] < 0 for u in ("a", "b"))
        res.setdefault("verdict", {})[sg] = "supports" if sup else ("contradicts" if con else "inconclusive")
    (RES / "p4_vrp.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "voltarget":
        voltarget()
    elif a and a[0] == "vrp":
        vrp()
