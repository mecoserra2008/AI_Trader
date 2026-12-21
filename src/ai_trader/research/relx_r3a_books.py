"""RELX-R3a 4h books: H-RELX-R3a-1 (crowding gate on the TRB EW 4h trend book), H-RELX-R3a-2 (crowding timing on BTC / ETH),
H-RELX-R3a-3 (left-tail sizing from the H-RELX-16 quantile regression). Registered 3942952.

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r3a_books signal      -> data/research/relx_r3a/ls_mkt_4h.npz
    ... r1 | r2 | r3                                                                        -> data/research/relx_r3a/res/<id>.json

Inputs: TRB panel_4h.npz (lev, ret, fund, cost, active), RELX-R2a ls_lake / feat_4h / funding series. Definitions follow the
RELX-R3a operational-clarification block in research/hypotheses.yaml.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from ai_trader.research import relx_r2a_data as R
from ai_trader.research import relx_r2a_stats as S
from ai_trader.research import relx_r3a_core as C
from ai_trader.research import trb_data as TD
from ai_trader.research.relx_r2a_oi import feat4, per_sym_targets
from ai_trader.research.trb_run import _f

RES = C.OUT / "res"
H4 = 4 * C.HOUR
Z0S = (0.5, 1.0, 1.5)
BANDS = ((0.0, 1.0), (0.5, 1.5))
Q_FLOOR = 0.25


def save(name: str, obj: dict) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"{name}.json").write_text(json.dumps(_f(obj), indent=1), encoding="utf-8")


def load(name: str) -> dict:
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ inputs


def signal() -> dict:
    """LS_mkt and the per-major ls_z at every 4h bar open of the TRB grid."""
    p = TD.load_panel("4h")
    ts = p["ts"]
    names, Z = C.major_ls_z(ts)
    lsm = C.ls_mkt_from(Z)
    C.OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.OUT / "ls_mkt_4h.npz", ts=ts, lsm=lsm, Z=Z, names=np.array(names))
    ok = np.isfinite(lsm)
    first = int(ts[ok][0])
    info = {"bars": len(ts), "defined": int(ok.sum()), "first_defined_ms": first,
            "n_majors_median": float(np.median(np.isfinite(Z).sum(1)[ok]))}
    print(json.dumps(info))
    return info


def load_signal() -> dict:
    z = np.load(C.OUT / "ls_mkt_4h.npz")
    return {k: z[k] for k in z.files}


def ew_positions(p: dict) -> np.ndarray:
    """TRB EW 4h positions: W = active / n_active per bar, pos = W lev (trb_run.books, construction 'ew')."""
    A = p["active"]
    n = A.sum(1, keepdims=True)
    W = np.where(n > 0, A / np.where(n > 0, n, 1), 0.0)
    return W * p["lev"]


def ew_pnl(p: dict, pos: np.ndarray) -> dict:
    A = p["active"]
    return C.book_pnl(pos, np.where(A, p["ret"], 0.0), np.where(A, p["fund"], 0.0), p["cost"])


def reconcile(p: dict) -> dict:
    b = np.load(TD.OUT / "books_4h.npz")
    mine = ew_pnl(p, ew_positions(p))["net"]
    d = np.abs(mine - b["ew"])
    return {"max_abs_diff": float(d.max()), "corr": float(np.corrcoef(mine, b["ew"])[0, 1])}


# ------------------------------------------------------------------ R3a-1


def r1() -> dict:
    p = TD.load_panel("4h")
    sg = load_signal()
    ts, lsm = p["ts"], sg["lsm"]
    assert np.array_equal(ts, sg["ts"])
    pos = ew_positions(p)
    base = ew_pnl(p, pos)
    mask = np.isfinite(lsm) & (p["active"].sum(1) > 0)
    first = int(ts[np.isfinite(lsm)][0])
    mask &= ts >= first
    comps = {}
    for z0 in Z0S:
        g = C.gate(lsm, z0)
        pg = np.where(pos > 0, g[:, None] * pos, pos)
        comps[f"z{z0}"] = ew_pnl(p, pg)
        comps[f"z{z0}"]["mean_g"] = float(g[mask].mean())
        comps[f"z{z0}"]["share_g_lt1"] = float((g[mask] < 1).mean())
    out = {"id": "H-RELX-R3a-1", "reconcile_trb": reconcile(p), "first_bar_ms": first}
    res = {}
    for mult, tag in ((1.0, "x1"), (1.5, "x1.5")):
        bnet = C.net_at(base, mult)
        diffs = {k: C.net_at(c, mult) - bnet for k, c in comps.items()}
        days, M, names = C.frame_daily(ts, diffs, mask)
        _, bday = C.to_daily(ts, bnet, mask)
        gated_bar = {k: C.net_at(c, mult)[mask] for k, c in comps.items()}
        bars = {"days": ts[mask] // C.DAY, "x": gated_bar, "base": bnet[mask], "block": 20}
        e = C.std_eval(days, M, names, base=np.zeros(len(days)), block=20, bars=bars)
        # daily CVaR95 (gated vs ungated), stationary bootstrap on days (mean block 5)
        seg = C.day_seg(days)
        j = names.index(e["pick_is"])
        gday = bday + M[:, j]
        e["cvar_daily"] = {s: C.boot_diff(gday[seg == i], bday[seg == i], 5, seed=C.SEED + 7 + i) for i, s in enumerate(C.SEGS)}
        e["books"] = {"ungated": {s: C.summary(bday[seg == i]) for i, s in enumerate(C.SEGS)},
                      **{k: {s: C.summary((bday + M[:, names.index(k)])[seg == i]) for i, s in enumerate(C.SEGS)} for k in names}}
        res[tag] = e
    out["res"] = res
    out["decomp"] = {"ungated": C.decomp_table(base, ts, mask), **{k: C.decomp_table(c, ts, mask) for k, c in comps.items()}}
    out["gate_stats"] = {k: {"mean_g": c["mean_g"], "share_g_lt1": c["share_g_lt1"]} for k, c in comps.items()}
    out["ls_mkt_share"] = {f"ge_{z}": float((lsm[mask] >= z).mean()) for z in (0.0, 0.5, 1.0, 1.5)}
    save("H-RELX-R3a-1", out)
    return out


# ------------------------------------------------------------------ R3a-2


def r2() -> dict:
    p = TD.load_panel("4h")
    sg = load_signal()
    ts, lsm = p["ts"], sg["lsm"]
    syms = list(p["syms"])
    jj = [syms.index("BTCUSDT"), syms.index("ETHUSDT")]
    ret, fund, cost = (np.nan_to_num(p[k][:, jj]) for k in ("ret", "fund", "cost"))
    first = int(ts[np.isfinite(lsm)][0])
    mask = (ts >= first) & np.isfinite(lsm)
    comps = {}
    for a, b in BANDS:
        d = C.timing(lsm, a, b)
        d = np.where(mask, d, 0.0)
        pos = 0.5 * np.column_stack([d, d])
        comps[f"a{a}_b{b}"] = C.book_pnl(pos, ret, fund, cost)
        comps[f"a{a}_b{b}"]["share"] = {"long": float((d[mask] > 0).mean()), "flat": float((d[mask] == 0).mean()),
                                        "short": float((d[mask] < 0).mean())}
    bh_pos = 0.5 * np.column_stack([mask.astype(float)] * 2)
    bh = C.book_pnl(bh_pos, ret, fund, cost)
    out = {"id": "H-RELX-R3a-2", "first_bar_ms": first}
    res = {}
    for mult, tag in ((1.0, "x1"), (1.5, "x1.5")):
        series = {k: C.net_at(c, mult) for k, c in comps.items()}
        days, M, names = C.frame_daily(ts, series, mask)
        _, bday = C.to_daily(ts, C.net_at(bh, mult), mask)
        bars = {"days": ts[mask] // C.DAY, "x": {k: v[mask] for k, v in series.items()}, "base": C.net_at(bh, mult)[mask], "block": 20}
        e = C.std_eval(days, M, names, base=bday, block=20, bars=bars)
        res[tag] = e
    out["res"] = res
    out["decomp"] = {"buy_hold": C.decomp_table(bh, ts, mask), **{k: C.decomp_table(c, ts, mask) for k, c in comps.items()}}
    out["position_shares"] = {k: c["share"] for k, c in comps.items()}
    save("H-RELX-R3a-2", out)
    return out


# ------------------------------------------------------------------ R3a-3


QUARTERS = [C.ms(y, m, 1) for y in range(2022, 2027) for m in (1, 4, 7, 10)]
QUARTERS = [q for q in QUARTERS if C.WF_START_MS <= q <= R.AS_OF_MS]


def qr_sample() -> pl.DataFrame:
    """R2a H16 rows (member majors) with y6 (next 24h z-return), ls_z, fpct and the time the target is known."""
    F = per_sym_targets(feat4()).filter(pl.col("member") & pl.col("sym").is_in(R.D.MAJORS))
    F = F.select("sym", "ts", "y6", "ls_z", "fpct").with_columns((pl.col("ts") + H4 + 6 * H4).alias("known"))
    return F.filter(pl.col("y6").is_finite() & pl.col("ls_z").is_finite() & pl.col("fpct").is_finite())


def qr_fits(F: pl.DataFrame) -> list[dict]:
    """Quarterly expanding QR (tau 0.05) fits; each fit uses rows whose target is known <= quarter start - 24h."""
    fits = []
    y_all, X_all = F["y6"].to_numpy(), np.column_stack([np.ones(F.height), F["ls_z"].to_numpy(), F["fpct"].to_numpy()])
    kn = F["known"].to_numpy()
    is_btc = (F["sym"] == "BTCUSDT").to_numpy()
    for q in QUARTERS:
        m = kn <= q - 6 * H4
        b = S.qr_fit(y_all[m], X_all[m], 0.05)
        qh = X_all[m] @ b
        inv = 1.0 / np.maximum(np.abs(qh), Q_FLOOR)
        fits.append({"from_ms": q, "beta": b.tolist(), "rows": int(m.sum()), "M_pooled": float(inv.mean()),
                     "M_btc": float(inv[is_btc[m]].mean()), "floor_share": float((np.abs(qh) < Q_FLOOR).mean()),
                     "qhat_q": [float(np.quantile(qh, x)) for x in (0.01, 0.5, 0.99)]})
    return fits


def fit_index(ts: np.ndarray, fits: list[dict]) -> np.ndarray:
    starts = np.array([f["from_ms"] for f in fits])
    return np.searchsorted(starts, ts, side="right") - 1


def funding_pct_at(sym: str, t: np.ndarray) -> np.ndarray:
    _, fp = R.funding_pct(sym, t)
    return fp


def r3() -> dict:
    p = TD.load_panel("4h")
    sg = load_signal()
    ts, lsm = p["ts"], sg["lsm"]
    syms = list(p["syms"])
    F = qr_sample()
    fits = qr_fits(F)
    fi = fit_index(ts, fits)
    live = fi >= 0
    B = np.array([f["beta"] for f in fits])
    # predictors at the bar open t
    zn = list(sg["names"])
    X1 = np.repeat(lsm[:, None], len(syms), axis=1)
    for k, s in enumerate(syms):
        if s in zn:
            own = sg["Z"][:, zn.index(s)]
            X1[:, k] = np.where(np.isfinite(own), own, X1[:, k])
    FP = np.full((len(ts), len(syms)), np.nan)
    for k, s in enumerate(syms):
        if p["active"][:, k].any():
            FP[:, k] = funding_pct_at(s, ts)
    FP = np.where(np.isfinite(FP), FP, 0.5)
    b_t = np.where(live[:, None], B[np.maximum(fi, 0)], np.nan)                                  # T x 3
    qh = b_t[:, [0]] + b_t[:, [1]] * X1 + b_t[:, [2]] * FP
    inv = 1.0 / np.maximum(np.abs(qh), Q_FLOOR)
    Mp = np.array([f["M_pooled"] for f in fits])[np.maximum(fi, 0)]
    Mb = np.array([f["M_btc"] for f in fits])[np.maximum(fi, 0)]
    mult_trb = np.where(np.isfinite(inv), inv / Mp[:, None], 1.0)
    # TRB book
    pos = ew_positions(p)
    mask = live & (p["active"].sum(1) > 0)
    const = ew_pnl(p, pos)                                   # full history; multiplier = 1 before the first fit
    sized = ew_pnl(p, pos * mult_trb)
    # BTC long-only book: 0.01 / sigma_hat known at t (R2a 4h sigma of the bar that closes at t)
    jb = syms.index("BTCUSDT")
    f4 = feat4().filter(pl.col("sym") == "BTCUSDT").select("ts", "sig")
    sig_at = dict(zip((f4["ts"].to_numpy() + H4).tolist(), f4["sig"].to_numpy().tolist(), strict=True))
    sig = np.array([sig_at.get(int(t), np.nan) for t in ts])
    bpos = np.where(np.isfinite(sig) & (sig > 0), 0.01 / np.where(sig > 0, sig, 1.0), 0.0)
    mult_b = np.where(np.isfinite(inv[:, jb]), inv[:, jb] / Mb, 1.0)
    one = (lambda a: a[:, None])
    bret, bfund, bcost = (one(np.nan_to_num(p[k][:, jb])) for k in ("ret", "fund", "cost"))
    bconst = C.book_pnl(one(bpos), bret, bfund, bcost)
    bsized = C.book_pnl(one(bpos * mult_b), bret, bfund, bcost)
    bmask = live & (bpos > 0)
    out = {"id": "H-RELX-R3a-3", "fits": fits, "first_bar_ms": int(ts[live][0]),
           "mult_stats": {"trb_mean_on_active": float(mult_trb[mask][:, :][p["active"][mask]].mean()),
                          "trb_q": [float(np.quantile(mult_trb[mask][p["active"][mask]], x)) for x in (0.05, 0.5, 0.95)],
                          "btc_mean": float(mult_b[bmask].mean()), "btc_q": [float(np.quantile(mult_b[bmask], x)) for x in (0.05, 0.5, 0.95)]}}
    res = {}
    for mult, tag in ((1.0, "x1"), (1.5, "x1.5")):
        rr = {}
        for book, (cst, sz, m) in {"trb_4h": (const, sized, mask), "btc_long": (bconst, bsized, bmask)}.items():
            a, b = C.net_at(sz, mult)[m], C.net_at(cst, mult)[m]
            seg = (ts[m] >= C.CUTOFF_MS).astype(np.int8)
            days, D2, _ = C.frame_daily(ts, {"sized": C.net_at(sz, mult), "const": C.net_at(cst, mult)}, m)
            dseg = C.day_seg(days)
            rr[book] = {"bars": {s: C.boot_diff(a[seg == i], b[seg == i], 20, seed=C.SEED + 30 + i) for i, s in enumerate(C.SEGS)},
                        "daily_mdd": {s: C.boot_diff(D2[dseg == i, 0], D2[dseg == i, 1], 5, seed=C.SEED + 40 + i) for i, s in enumerate(C.SEGS)},
                        "sized": {s: C.summary(D2[dseg == i, 0]) for i, s in enumerate(C.SEGS)},
                        "const": {s: C.summary(D2[dseg == i, 1]) for i, s in enumerate(C.SEGS)}}
        res[tag] = rr
    out["res"] = res
    out["decomp"] = {"trb_const": C.decomp_table(const, ts, mask), "trb_sized": C.decomp_table(sized, ts, mask),
                     "btc_const": C.decomp_table(bconst, ts, bmask), "btc_sized": C.decomp_table(bsized, ts, bmask)}
    out["verdict"] = r3_verdict(res["x1"])
    save("H-RELX-R3a-3", out)
    return out


def r3_verdict(rr: dict) -> dict:
    """Supports iff, for both books, IS Sharpe diff > 0 with p < 0.05 and IS MDD not worse; HO diff > 0 (both) for the HO
    reading, with the D7a one-sided p < 0.05 for a recorded HO 'supports'. Contradicts iff either book is worse, p < 0.05."""
    IS, HO = C.SEGS
    ok_is = all(rr[b]["bars"][IS]["sharpe"]["diff"] > 0 and rr[b]["bars"][IS]["sharpe"]["p_gt"] < 0.05
                and rr[b]["daily_mdd"][IS]["mdd"]["diff"] <= 0 for b in rr)
    con_is = any(rr[b]["bars"][IS]["sharpe"]["diff"] < 0 and rr[b]["bars"][IS]["sharpe"]["p_lt"] < 0.05 for b in rr)
    v_is = "supports" if ok_is else ("contradicts" if con_is else "inconclusive")
    ho_sign = all(rr[b]["bars"][HO]["sharpe"]["diff"] > 0 for b in rr)
    ho_test = all(rr[b]["bars"][HO]["sharpe"]["p_gt"] < 0.05 for b in rr)
    con_ho = any(rr[b]["bars"][HO]["sharpe"]["diff"] < 0 and rr[b]["bars"][HO]["sharpe"]["p_lt"] < 0.05 for b in rr)
    v_ho = "supports" if (v_is == "supports" and ho_sign and ho_test) else ("contradicts" if (v_is == "contradicts" and con_ho) else "inconclusive")
    return {C.SEGS[0]: v_is, C.SEGS[1]: v_ho, "ho_sign_both": ho_sign, "ho_test_both": ho_test,
            "registered_sign_reading_ho": "supports" if (v_is == "supports" and ho_sign) else "inconclusive"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["signal", "r1", "r2", "r3"])
    a = ap.parse_args()
    if a.cmd == "signal":
        signal()
        return
    r = {"r1": r1, "r2": r2, "r3": r3}[a.cmd]()
    print(json.dumps({k: v for k, v in _f(r).items() if k in ("id", "reconcile_trb", "first_bar_ms", "verdict", "mult_stats")}))


if __name__ == "__main__":
    main()
