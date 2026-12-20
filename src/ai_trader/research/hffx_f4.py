"""HFFX F4: return x vol Markov state machine (H-HFFX-9, -10, -11).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.hffx_f4 run     -> data/research/hffx/p2/f4.json, f4_trades.parquet

States at P in {1h, 4h, 1d}: return quintile x range ((high - low) / open) tertile = 15 states, edges per instrument on the
TRAINING rows only (never a full-sample qcut). Pooled 15 x 15 counts per class x P; p(j | i) = (C_ij + kappa pi_j) /
(C_i. + kappa) with pi = the training marginal (+0.5 per state); kappa from {1, 3, 10, 30, 100, 300, 1000} by an inner split (last 20 % of
the training rows by time). IS predictions from an expanding 5-block purged walk-forward, holdout from the all-IS fit.
Comparators: the marginal; AR(1) + HAR ordered logits (return quintile on z_r, HAR log-range 1 / 5 / 22; range tertile on the
HAR terms and |z_r|; joint = product; <= 50k training rows, fixed seed); the v0 regime cell (9 cells, regimes.py rules)
-> next-state frequencies with the same shrinkage; challenger: gradient boosting (sklearn HistGradientBoosting, 15 classes),
holdout and last IS fold only. DM on per-day log-score differentials (NW 5), Holm over P x class.
H-HFFX-10 (P = 1d): day-of-week matrices (same prior and kappa) vs pooled: LR test on all-IS counts + DM on log score.
  Hour-of-day at 1h / 4h: descriptive.
H-HFFX-11 (P2, cells where the chain does not lose to BOTH the ordered logit and v0 in-sample): the paper's three rules on
  the OOS chain probabilities, theta {0.25, 0.35}, mirrored shorts; enter at the next bar's open (taker), exit at its close
  (taker); R = net / per-bar EWMA sigma at the signal. Baselines: (i) random bars with the same side, instrument, segment and
  hour-of-day; (ii) the state condition without the probability gate; (iii) the state condition + VOLTF proxy.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import polars as pl

from ai_trader.research import hffx_data as HD
from ai_trader.research import hffx_eval as E
from ai_trader.research import hffx_p2 as Q
from ai_trader.research import hffx_study as S

DAY = E.DAY
KAPPAS = (1, 3, 10, 30, 100, 300, 1000)
NS = 15
MAX_GAP = {"1h": 3 * 3_600_000, "4h": 3 * 14_400_000, "1d": 4 * DAY}
RNG = np.random.default_rng(20261220)


# ------------------------------------------------------------------ frames


def _v0_cells(c: np.ndarray, sig: np.ndarray, bar_h: float) -> np.ndarray:
    ks = sorted({max(1, round(h / bar_h)) for h in (24, 72, 240)})
    w = max(20, round(4320 / bar_h))
    lc = np.log(c)
    n = len(c)
    zs = []
    for k in ks:
        z = np.full(n, np.nan)
        z[k:] = (lc[k:] - lc[:-k]) / (sig[k:] * math.sqrt(k))
        zs.append(np.clip(z, -3, 3))
    D = np.nanmean(np.vstack(zs), 0) if zs else np.full(n, np.nan)
    s = pl.Series(sig)
    lo = s.rolling_quantile(0.33, window_size=w, min_samples=w // 2).to_numpy()
    hi = s.rolling_quantile(0.67, window_size=w, min_samples=w // 2).to_numpy()
    d_raw = np.where(np.isnan(D), -1, np.where(D > 0.5, 0, np.where(D < -0.5, 2, 1)))
    v_raw = np.where(np.isnan(lo), -1, np.where(sig < lo, 0, np.where(sig > hi, 2, 1)))

    def hyst(raw):
        out = np.full(len(raw), -1)
        state, cand, run = -1, -1, 0
        for t, r in enumerate(raw):
            if r < 0:
                out[t] = state
                continue
            if state < 0:
                state = r
            elif r != state:
                run = run + 1 if r == cand else 1
                cand = r
                if run >= 3:
                    state, run, cand = r, 0, -1
            else:
                run, cand = 0, -1
            out[t] = state
        return out
    dd, vv = hyst(d_raw), hyst(v_raw)
    return np.where((dd >= 0) & (vv >= 0), dd * 3 + vv, -1)


def frames(tf: str, cls: str | None = None) -> pl.DataFrame:
    """All dumped instruments at one period: per-row features and the next row's targets."""
    meta = {int(k): v for k, v in json.loads((S.RUNS / "A_battery_meta.json").read_text(encoding="utf-8")).items()}
    ins = HD.instruments()
    out = []
    bar_h = HD.TF_MS[tf] / 3.6e6
    for i, m in meta.items():
        if m["tf"] != tf or (cls is not None and m["cls"] != cls):
            continue
        p = S.RUNS / f"A_battery_{i}.dump.bin"
        if not p.exists():
            continue
        d = S.load_dump(S.RUNS / "A_battery", i)
        if d.height < 100:
            continue
        c, o, h, lo = d["c"].to_numpy(), d["o"].to_numpy(), d["h"].to_numpy(), d["l"].to_numpy()
        ts = d["ts"].to_numpy()
        r = np.r_[np.nan, np.diff(np.log(c))]
        rng = (h - lo) / o
        lr = np.log(np.maximum(rng, 1e-6))
        sig = np.full(len(c), np.nan)
        v = np.nan
        for t in range(1, len(c)):
            v = r[t] ** 2 if np.isnan(v) else 0.97 * v + 0.03 * r[t] ** 2
            sig[t] = math.sqrt(max(v, 1e-12))
        cs = np.r_[0.0, np.cumsum(np.nan_to_num(r) ** 2)]
        vt = np.zeros(len(c), bool)
        idx = np.arange(len(c))
        ok = idx >= 100
        vt[ok] = (cs[idx[ok] + 1] - cs[idx[ok] - 19]) / 20 > (cs[idx[ok] + 1] - cs[idx[ok] - 99]) / 100
        har = {k: pl.Series(lr).rolling_mean(k, min_samples=k).to_numpy() for k in (1, 5, 22)}
        nxt_ok = np.r_[(np.diff(ts) <= MAX_GAP[tf]), False]
        f = pl.DataFrame({"item": i, "name": m["name"], "cls": m["cls"], "ts": ts, "r": r, "rng": rng, "z": r / np.r_[np.nan, sig[:-1]],
                          "h1": har[1], "h5": har[5], "h22": har[22], "sig": sig, "vt": vt, "v0": _v0_cells(c, sig, bar_h),
                          "tier": d["tier"].to_numpy(), "nxt_ok": nxt_ok,
                          "o1": np.r_[o[1:], np.nan], "c1": np.r_[c[1:], np.nan], "fill1": np.r_[d["fill"].to_numpy()[1:], np.nan],
                          "cost1": np.r_[d["cost"].to_numpy()[1:], np.nan], "ts1": np.r_[ts[1:], -1]})
        f = f.with_columns(pl.col("r").shift(-1).alias("r_n"), pl.col("rng").shift(-1).alias("rng_n"))
        st = ins[m["name"]]["start_ms"]
        f = f.filter((pl.col("ts") >= st) & pl.col("nxt_ok") & (pl.col("tier") > 0) & pl.col("r").is_finite() & pl.col("r_n").is_finite()
                     & pl.col("z").is_finite() & pl.col("h22").is_finite())
        out.append(f)
    if not out:
        return pl.DataFrame()
    d = pl.concat(out).with_columns((pl.col("ts") // DAY).alias("day"), (pl.col("ts") >= HD.CUTOFF_MS).alias("ho"),
                                    ((pl.col("ts") // DAY + 3) % 7).alias("dow"), ((pl.col("ts") % DAY) // 3_600_000).alias("hod"))
    return d


# ------------------------------------------------------------------ states and estimators


def add_states(tr: pl.DataFrame, te: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Edges per instrument from the training rows; applied to both. Instruments without >= 50 training rows are dropped."""
    e = tr.group_by("item").agg(*[pl.col("r").quantile(q).alias(f"rq{k}") for k, q in enumerate((0.2, 0.4, 0.6, 0.8))],
                                *[pl.col("rng").quantile(q).alias(f"vq{k}") for k, q in enumerate((1 / 3, 2 / 3))], pl.len().alias("ntr"))
    e = e.filter(pl.col("ntr") >= 50)

    def lab(d):
        d = d.join(e, on="item", how="inner")
        def q(col, pre, k):
            return sum((pl.col(col) > pl.col(f"{pre}{j}")).cast(pl.Int64) for j in range(k))
        d = d.with_columns((q("r", "rq", 4) * 3 + q("rng", "vq", 2)).alias("s"), (q("r_n", "rq", 4) * 3 + q("rng_n", "vq", 2)).alias("s_n"))
        return d.drop([c for c in e.columns if c != "item"])
    return lab(tr), lab(te)


def counts(d: pl.DataFrame, key: str | None = None, nk: int = 1) -> np.ndarray:
    C = np.zeros((nk, NS, NS))
    k = d[key].to_numpy() if key else np.zeros(d.height, int)
    np.add.at(C, (k, d["s"].to_numpy(), d["s_n"].to_numpy()), 1)
    return C


def probs(C: np.ndarray, pi: np.ndarray, kappa: float) -> np.ndarray:
    return (C + kappa * pi) / (C.sum(-1, keepdims=True) + kappa)


def choose_kappa(tr: pl.DataFrame) -> int:
    tr = tr.sort("ts")
    cut = int(tr.height * 0.8)
    a, b = tr[:cut], tr[cut:]
    pi = (np.bincount(a["s_n"].to_numpy(), minlength=NS) + 0.5) / (a.height + 0.5 * NS)
    C = counts(a)[0]
    best, bk = -np.inf, KAPPAS[0]
    for k in KAPPAS:
        P = probs(C, pi, k)
        ls = np.mean(np.log(P[b["s"].to_numpy(), b["s_n"].to_numpy()]))
        if ls > best:
            best, bk = ls, k
    return bk


def _ordered_logit(tr: pl.DataFrame, te: pl.DataFrame) -> np.ndarray:
    """P(next state) from two ordered logits (return quintile, range tertile), joint = product."""
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    if tr.height > 50_000:
        tr = tr.sample(50_000, seed=7)
    out = np.ones((te.height, NS))
    specs = (("q", ["z", "h1", "h5", "h22"], 5), ("v", ["h1", "h5", "h22", "az"], 3))
    tr = tr.with_columns(pl.col("z").abs().alias("az"), (pl.col("s_n") // 3).alias("q"), (pl.col("s_n") % 3).alias("v"))
    te = te.with_columns(pl.col("z").abs().alias("az"))
    pq = pv = None
    for tgt, cols, k in specs:
        X = tr.select(cols).to_numpy()
        mu, sd = X.mean(0), X.std(0) + 1e-12
        y = tr[tgt].to_numpy()
        try:
            res = OrderedModel(y, (X - mu) / sd, distr="logit").fit(method="bfgs", disp=False, maxiter=200)
            P = np.asarray(res.predict((te.select(cols).to_numpy() - mu) / sd))
        except Exception:  # noqa: BLE001 - degenerate fit -> marginal of the target
            P = np.tile(np.bincount(y, minlength=k) / len(y), (te.height, 1))
        if tgt == "q":
            pq = P
        else:
            pv = P
    for qq in range(5):
        for vv in range(3):
            out[:, qq * 3 + vv] = pq[:, qq] * pv[:, vv]
    return out


def _gb(tr: pl.DataFrame, te: pl.DataFrame) -> np.ndarray:
    from sklearn.ensemble import HistGradientBoostingClassifier
    if tr.height > 50_000:
        tr = tr.sample(50_000, seed=7)
    cols = ["s", "z", "h1", "h5", "h22"]
    m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, categorical_features=[0], random_state=0)
    m.fit(tr.select(cols).to_numpy(), tr["s_n"].to_numpy())
    P = np.full((te.height, NS), 1e-6)
    P[:, m.classes_] = m.predict_proba(te.select(cols).to_numpy())
    return P / P.sum(1, keepdims=True)


def fold_predict(tr: pl.DataFrame, te: pl.DataFrame, with_gb: bool, dow_key: str | None) -> pl.DataFrame:
    tr, te = add_states(tr, te)
    if tr.height < 200 or te.height < 20:
        return pl.DataFrame()
    k = choose_kappa(tr)
    pi = (np.bincount(tr["s_n"].to_numpy(), minlength=NS) + 0.5) / (tr.height + 0.5 * NS)
    P = probs(counts(tr)[0], pi, k)
    s, sn = te["s"].to_numpy(), te["s_n"].to_numpy()
    Pt = P[s]
    v0tr = tr.filter(pl.col("v0") >= 0)
    Cv = np.zeros((9, NS))
    np.add.at(Cv, (v0tr["v0"].to_numpy(), v0tr["s_n"].to_numpy()), 1)
    Pv = probs(Cv, pi, k)
    v0 = te["v0"].to_numpy()
    p_v0 = np.where(v0 >= 0, Pv[np.maximum(v0, 0), sn], pi[sn])
    pol = _ordered_logit(tr, te)
    cols = {"ll_chain": -np.log(Pt[np.arange(len(sn)), sn]), "ll_marg": -np.log(pi[sn]), "ll_v0": -np.log(p_v0),
            "ll_ol": -np.log(np.clip(pol[np.arange(len(sn)), sn], 1e-9, 1)), "kappa": np.full(len(sn), k, float)}
    if with_gb:
        pg = _gb(tr, te)
        cols["ll_gb"] = -np.log(np.clip(pg[np.arange(len(sn)), sn], 1e-9, 1))
    if dow_key:
        nk = 7 if dow_key == "dow" else 24
        Cd = counts(tr, dow_key, nk)
        Pd = probs(Cd, pi, k)
        cols["ll_dow"] = -np.log(Pd[te[dow_key].to_numpy(), s, sn])
    for q in range(5):
        cols[f"pq{q}"] = Pt[:, q * 3:(q + 1) * 3].sum(1)
    return te.with_columns([pl.Series(c, v) for c, v in cols.items()])


def run_cell(d: pl.DataFrame, tf: str) -> tuple[pl.DataFrame, dict]:
    d = d.sort("ts")
    ins, ho = d.filter(~pl.col("ho")), d.filter(pl.col("ho"))
    dow_key = "dow" if tf == "1d" else "hod"
    edges = np.quantile(ins["ts"].to_numpy(), np.linspace(0, 1, 6))
    emb = HD.TF_MS[tf] + DAY
    parts = []
    lr = {}
    for f in range(1, 5):
        a, b = edges[f], edges[f + 1]
        te = ins.filter((pl.col("ts") >= a) & ((pl.col("ts") < b) if f < 4 else (pl.col("ts") <= b)))
        tr = ins.filter(pl.col("ts") < a - emb)
        p = fold_predict(tr, te, with_gb=(f == 4), dow_key=dow_key)
        if p.height:
            parts.append(p.with_columns(pl.lit(f).alias("fold")))
    if ho.height >= 50:
        p = fold_predict(ins, ho, with_gb=True, dow_key=dow_key)
        if p.height:
            parts.append(p.with_columns(pl.lit(9).alias("fold")))
    # LR test of DOW (or HOD) pooling on all-IS counts (MLE)
    a, _ = add_states(ins, ins.head(1))
    nk = 7 if dow_key == "dow" else 24
    Cd = counts(a, dow_key, nk)
    C = Cd.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        Pd = Cd / Cd.sum(-1, keepdims=True)
        P = C / C.sum(-1, keepdims=True)
        term = np.where(Cd > 0, Cd * np.log(Pd / P[None]), 0.0)
    LR = float(2 * np.nansum(term))
    D = int((Cd.sum((1, 2)) > 0).sum())
    df = (D - 1) * NS * (NS - 1)
    from scipy.stats import chi2
    lr = {"LR": LR, "df": df, "p": float(chi2.sf(LR, df)) if df > 0 else float("nan"), "groups": D, "transitions": int(C.sum()),
          "per_cell": float(C.sum() / (D * NS * NS)) if D else float("nan"), "sparse_share": float((Cd == 0).mean())}
    return (pl.concat(parts, how="diagonal") if parts else pl.DataFrame()), lr


def score(p: pl.DataFrame) -> dict:
    out = {}
    day = p["day"].to_numpy()
    for ref in ("marg", "ol", "v0", "gb", "dow"):
        col = f"ll_{ref}"
        if col not in p.columns:
            continue
        q = p.filter(pl.col(col).is_finite())
        if ref == "dow":
            out["dow_vs_chain"] = E.dm(q[col].to_numpy(), q["ll_chain"].to_numpy(), q["day"].to_numpy())
        else:
            out[f"chain_vs_{ref}"] = E.dm(q["ll_chain"].to_numpy(), q[col].to_numpy(), q["day"].to_numpy())
    out["mean_ll"] = {c: float(p[c].mean()) for c in p.columns if c.startswith("ll_")}
    out["n"] = p.height
    _ = day
    return out


# ------------------------------------------------------------------ H-HFFX-11 rules


def funding_cost(lg: dict, side: np.ndarray, t0: np.ndarray, t1: np.ndarray, sign: float = 1.0) -> np.ndarray:
    p = lg["funding"]
    try:
        f = pl.read_parquet(p).sort("ts")
    except Exception:  # noqa: BLE001
        return np.zeros(len(side))
    ts, rt = f["ts"].to_numpy(), f["rate"].to_numpy()
    cs = np.r_[0.0, np.cumsum(np.abs(rt) if lg["cost"].get("swap_abs") else rt)]
    a = np.searchsorted(ts, t0, side="right")
    b = np.searchsorted(ts, t1, side="right")
    s = cs[b] - cs[a]
    return s if lg["cost"].get("swap_abs") else side * sign * s


RULES = ("MR", "MOM", "VB")
THETAS = (0.25, 0.35)


def rule_sides(p: pl.DataFrame, rule: str, theta: float | None, mode: str) -> np.ndarray:
    """mode: 'chain' (paper gate), 'state' (state condition only), 'voltf' (state condition + VOLTF proxy)."""
    s = p["s"].to_numpy()
    q, v = s // 3, s % 3
    pq = np.column_stack([p[f"pq{k}"].to_numpy() for k in range(5)])
    if rule == "MR":
        cl, cs = q == 0, q == 4
        gl, gs = pq[:, 4], pq[:, 0]
    elif rule == "MOM":
        cl, cs = q == 3, q == 1
        gl, gs = pq[:, 3] + pq[:, 4], pq[:, 0] + pq[:, 1]
    else:
        cl = cs = v == 2
        gl, gs = pq[:, 4], pq[:, 0]
    if mode == "chain":
        L, Sh = cl & (gl > theta), cs & (gs > theta)
    elif mode == "state":
        L, Sh = cl, cs
        if rule == "VB":     # no direction without the chain: long if the bar was up, short if down (state-only proxy)
            L, Sh = cl & (q >= 2), cs & (q <= 2)
    else:
        vt = p["vt"].to_numpy()
        L, Sh = cl & vt, cs & vt
        if rule == "VB":
            L, Sh = cl & vt & (q >= 2), cs & vt & (q <= 2)
    side = np.where(L & ~Sh, 1, np.where(Sh & ~L, -1, 0))
    return side


def trades_from(p: pl.DataFrame, side: np.ndarray, legs: dict, inst: dict) -> pl.DataFrame:
    k = side != 0
    q = p.filter(pl.Series(k))
    sd = side[k].astype(float)
    gross = sd * np.log(q["c1"].to_numpy() / q["o1"].to_numpy())
    cost = q["fill1"].to_numpy() + q["cost1"].to_numpy()
    if not q.height:
        return pl.DataFrame()
    t0 = q["ts1"].to_numpy()
    t1 = t0 + HD.TF_MS[q["tf"][0]]
    fund = np.zeros(q.height)
    names = q["name"].to_numpy()
    for nm in np.unique(names):
        m = names == nm
        lgs = inst[nm]["legs"]
        for j, lg in enumerate(lgs):
            fund[m] += funding_cost(legs[lg], sd[m], t0[m], t1[m], 1.0 if j == 0 else -1.0)
    return q.select("item", "name", "cls", "tf", "ts", "sig", "hod", "fold").with_columns(
        pl.Series("side", sd), pl.Series("gross", gross), pl.Series("cost", cost), pl.Series("fund", fund),
        pl.Series("entry_ts", t0), pl.col("sig").alias("risk"))


def run() -> dict:
    legs = HD.legs()
    inst = HD.instruments()
    res = {"cells": {}}
    all_tr = []
    rnd: dict = {}
    for tf in ("1h", "4h", "1d"):
        for cls in ("crypto_T1", "crypto_T23", "tradfi_TT12", "cfd", "pair"):
            g = frames(tf, cls)
            if g.height < 500:
                continue
            g = g.with_columns(pl.lit(tf).alias("tf"))
            p, lr = run_cell(g, tf)
            if not p.height:
                continue
            p = p.with_columns(pl.lit(tf).alias("tf"))
            key = f"{cls}|{tf}"
            pi, ph = p.filter(pl.col("fold") < 9), p.filter(pl.col("fold") == 9)
            c = {"is": score(pi), "ho": score(ph) if ph.height else None, "lr": lr, "insample_only": False,
                 "kappa_median": float(pi["kappa"].median())}
            gb_is = pi.filter(pl.col("fold") == 4)
            if "ll_gb" in gb_is.columns and gb_is.height:
                c["gb_lastfold"] = {"chain": float(gb_is["ll_chain"].mean()), "ol": float(gb_is["ll_ol"].mean()),
                                    "gb": float(gb_is["ll_gb"].mean())}
            mi = c["is"]["mean_ll"]
            c["p2_gate"] = not (mi["ll_chain"] > mi["ll_ol"] and mi["ll_chain"] > mi["ll_v0"])
            res["cells"][key] = c
            print(key, json.dumps({"n": c["is"]["n"], "ll": {k: round(v, 4) for k, v in mi.items()},
                                   "dm_marg_t": round(c["is"]["chain_vs_marg"]["t"], 2), "gate": c["p2_gate"]}), flush=True)
            if c["p2_gate"]:
                for rule in RULES:
                    for ti, th in enumerate(THETAS):
                        var = RULES.index(rule) * 10 + ti
                        for mode in ("chain", "state", "voltf"):
                            if mode != "chain" and ti == 1:
                                continue          # the baselines do not depend on theta
                            sd = rule_sides(p, rule, th, mode)
                            t = trades_from(p, sd, legs, inst)
                            if not t.height:
                                continue
                            t = t.with_columns(pl.lit(var if mode == "chain" else RULES.index(rule) * 10).alias("var"),
                                               pl.lit(mode).alias("book"), pl.lit(key).alias("cell"))
                            all_tr.append(t)
                            if mode == "chain":
                                rnd[(key, var)] = random_baseline(g, E.with_r(t).filter(pl.col("seg") == 0))
            del g, p
    # Holm for H-HFFX-9 (chain vs marginal) over P x class
    ks = list(res["cells"])
    ph = E.holm([res["cells"][k]["is"]["chain_vs_marg"]["p"] for k in ks])
    for k, p in zip(ks, ph, strict=True):
        res["cells"][k]["is"]["p_holm_marg"] = float(p)
    n = len(ks)
    npass = sum(res["cells"][k]["is"]["p_holm_marg"] < 0.05 for k in ks)
    ho_same = [res["cells"][k]["ho"]["chain_vs_marg"]["mean_d"] > 0 for k in ks if res["cells"][k]["ho"]]
    ho_sig = [res["cells"][k]["ho"]["chain_vs_marg"]["p"] < 0.05 for k in ks if res["cells"][k]["ho"]]
    res["h9"] = {"n_cells": n, "n_pass_is": npass, "ho_cells": len(ho_same), "ho_same_sign": int(sum(ho_same)), "ho_p05": int(sum(ho_sig)),
                 "verdict_is": "supports" if npass >= n / 2 else "inconclusive",
                 "verdict_ho": ("supports" if npass >= n / 2 and ho_sig and sum(ho_sig) >= len(ho_sig) / 2 else
                                "inconclusive")}
    # H-HFFX-10 at 1d
    d1 = [k for k in ks if k.endswith("|1d")]
    better_is = [res["cells"][k]["is"]["dow_vs_chain"]["p"] < 0.05 for k in d1]
    better_ho = [res["cells"][k]["ho"]["dow_vs_chain"]["p"] < 0.05 for k in d1 if res["cells"][k]["ho"]]
    res["h10"] = {"cells": d1, "dow_better_is": int(sum(better_is)), "dow_better_ho": int(sum(better_ho)),
                  "lr": {k: res["cells"][k]["lr"] for k in d1},
                  "verdict_is": "supports" if not any(better_is) else "contradicts" if sum(better_is) >= len(d1) / 2 and sum(better_ho) >= len(d1) / 2 else "inconclusive",
                  "verdict_ho": ("supports" if better_ho and not any(better_ho) and not any(better_is) else
                                 "contradicts" if better_ho and sum(better_is) >= len(d1) / 2 and sum(better_ho) >= len(d1) / 2 else "inconclusive")}
    if all_tr:
        T = pl.concat(all_tr, how="diagonal")
        T = E.with_r(T).with_columns(pl.col("sig").alias("sig"))
        P2 = Q.P2
        P2.mkdir(parents=True, exist_ok=True)
        T.write_parquet(P2 / "f4_trades.parquet")
        res["h11"] = h11(T, rnd)
    (Q.P2 / "f4.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("h9", "h10")}, indent=1, default=float))
    if "h11" in res:
        print(json.dumps({k: v for k, v in res["h11"].items() if k != "cells"}, indent=1, default=float))
    return res


def h11(T: pl.DataFrame, rnd: dict) -> dict:
    chain = T.filter(pl.col("book") == "chain")
    state = T.filter(pl.col("book") == "state")
    voltf = T.filter(pl.col("book") == "voltf")

    def base(cell, v, ins):
        rv = (v // 10) * 10
        out = {}
        me = float(ins.filter(pl.col("var") == v)["R"].mean())
        for nm, b in (("ungated_state_only", state), ("voltf_proxy", voltf)):
            g = b.filter((pl.col("cell") == cell) & (pl.col("var") == rv) & (pl.col("seg") == 0))
            bm = float(g["R"].mean()) if g.height else float("nan")
            out[nm] = {"beats": bool(np.isfinite(bm) and me > bm), "R": bm, "n": g.height}
        rb = rnd.get((cell, v), float("nan"))
        out["random_entry"] = {"beats": bool(np.isfinite(rb) and me > rb), "R": rb}
        return out
    cells = Q.std_cells(chain, chain.select("cell", "var").unique().height, set(), base)
    pooled_is = E.trade_mean(chain.filter(pl.col("seg") == 0))
    ho = chain.filter(pl.col("seg") == 1)
    pooled_ho = E.trade_mean(ho) if ho.height else None
    is_v, ho_v = Q.verdicts(cells, pooled_is, pooled_ho)
    ins = chain.filter(pl.col("seg") == 0)
    agg = {"trades": ins.height, "gross_R": float(ins["gR"].mean()), "cost_R": float(ins["cR"].mean()), "net_R": float(ins["R"].mean()),
           "gross_bp": float(ins["gross"].mean() * 1e4), "cost_bp": float(ins["cost"].mean() * 1e4), "net_bp": float(ins["net"].mean() * 1e4)}
    return {"cells": cells, "n_cells": len(cells), "n_is_pass": sum(c["is_pass"] for c in cells.values()),
            "n_ho_pass": sum(c["ho_pass"] for c in cells.values()), "pooled_is": pooled_is, "pooled_ho": pooled_ho, "agg_is": agg,
            "verdict_is": is_v, "verdict_ho": ho_v}


def random_baseline(g: pl.DataFrame, tr: pl.DataFrame) -> float:
    """Mean R of random bars of the same cell frame: same instrument, side, segment and hour-of-day, one-period hold, the
    same cost model (taker in at the next open, taker out at its close; funding ignored in the baseline)."""
    if not tr.height:
        return float("nan")
    f = g.filter(~pl.col("ho")).with_columns((pl.col("c1") / pl.col("o1")).log().alias("lr1"),
                                                     (pl.col("fill1") + pl.col("cost1")).alias("c2"))
    grp = f.group_by(["item", "hod"]).agg(pl.col("lr1"), pl.col("c2"), pl.col("sig"))
    gd = {(r["item"], r["hod"]): r for r in grp.iter_rows(named=True)}
    rs = []
    for r in tr.select("item", "hod", "side").iter_rows(named=True):
        x = gd.get((r["item"], r["hod"]))
        if not x or not len(x["lr1"]):
            continue
        k = RNG.integers(0, len(x["lr1"]))
        if x["sig"][k] and x["sig"][k] > 0:
            rs.append((r["side"] * x["lr1"][k] - x["c2"][k]) / x["sig"][k])
    return float(np.mean(rs)) if rs else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.parse_args()
    run()


if __name__ == "__main__":
    main()
