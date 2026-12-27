"""TRENDX Q1 breadth on the survivorship-safe daily panel: H-TRENDX-1 (primary), -1b, -1c, -3, -4 and the descriptive
variants / placebos (registered 4f75458).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 900 --slots light --threads 1 --name trendx_q1 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendx.breadth     # -> data/research/trendx/q1_daily.json, books_daily.npz
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.trendx import common as C
from ai_trader.research.trendx import data as DT

FLOOR = 20e6
FLOORS = (5e6, 20e6, 50e6)
TOPN = (6, 12, 30, 60)
LB1 = 271
N_PLACEBO = 200


class Universe:
    """Daily cross-section: per-symbol arrays, day-index maps, rolling 30-day median turnover and warm flags."""

    def __init__(self, insts: dict):
        self.d = insts
        self.syms = list(insts)
        self.j = {s: i for i, s in enumerate(self.syms)}
        self.med = np.full((C.ND, len(self.syms)), np.nan)
        self.warm = np.zeros((C.ND, len(self.syms)), bool)
        for s, a in insts.items():
            di = a["bday"].astype(np.int64) - C.D0
            ok = (di >= 0) & (di < C.ND)
            m = pl.Series(a["turnover"].astype(float)).rolling_median(30, min_samples=20).to_numpy()
            self.med[di[ok], self.j[s]] = m[ok]
            self.warm[di[ok], self.j[s]] = (np.arange(len(di)) >= LB1)[ok]
            a["di"] = di
            a["inst"] = DT.inst(s, a)

    def eligible(self, floor: float) -> np.ndarray:
        return (np.nan_to_num(self.med, nan=0.0) >= floor) & self.warm

    def topn(self, n: int, floor: float = FLOOR) -> np.ndarray:
        el = self.eligible(floor)
        m = np.where(el, self.med, -np.inf)
        rk = (-m).argsort(axis=1).argsort(axis=1)
        return el & (rk < n)


def run_book(U: Universe, mask: np.ndarray, weight_n: np.ndarray, key: str = "s_a", syms=None, *, theta=C.THETA, stop_k=C.STOP_K,
             stress=False, cost_mult=1.0, funding=True, rows=None, tag="", sides=(1, -1), sig_override: dict | None = None,
             book: np.ndarray | None = None) -> np.ndarray:
    """Equal-risk sleeve: entries allowed where mask[day, sym]; each trade weighted 1 / weight_n[decision day]."""
    book = np.zeros(C.ND) if book is None else book
    syms = U.syms if syms is None else syms
    for s in syms:
        j = U.j.get(s)
        if j is None:
            continue
        a = U.d[s]
        di = a["di"]
        okd = (di >= 0) & (di < C.ND)
        allow = np.zeros(len(di), bool)
        allow[okd] = mask[di[okd], j]
        if not allow.any():
            continue
        sv = a[key] if sig_override is None else sig_override.get(s, a[key])
        forced = int(a["bday"][-1]) < C.END - 1
        trs = C.walk(a["o"], a["h"], a["l"], sv, a["sigma"], allow, theta=theta, stop_k=stop_k, forced_last=forced)
        trs = [t for t in trs if t.side in sides]
        if not trs:
            continue
        w = np.array([1.0 / max(weight_n[di[t.di]], 1.0) for t in trs])
        C.trade_pnl(a["inst"], trs, w, book, stress=stress, cost_mult=cost_mult, funding=funding, rows=rows, tag=tag)
    return book


def set_mask(U: Universe, syms) -> tuple[np.ndarray, np.ndarray]:
    m = np.zeros_like(U.warm)
    for s in syms:
        if s in U.j:
            m[:, U.j[s]] = True
    n = (U.warm & m).sum(axis=1).astype(float)
    return m, n


def wf_gate(U: Universe, rows_ball: list, el: np.ndarray) -> tuple[np.ndarray, dict]:
    """H-TRENDX-4: coin live in year Y iff >= 10 B-ALL trades closed before 1 Jan Y with one-sided t p < 0.15."""
    df = C.trades_df(rows_ball)
    live = np.zeros_like(el)
    info = {}
    for y in range(2021, 2027):
        y0 = int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000) // C.DAY
        y1 = int(datetime(y + 1, 1, 1, tzinfo=UTC).timestamp() * 1000) // C.DAY
        g = df.filter(pl.col("exit_day") < y0)
        gate = []
        for (s,), gg in g.group_by("sym"):
            r = gg["R"].to_numpy()
            if len(r) >= 10:
                _t, p = C.t_one_sided(r)
                if p < 0.15:
                    gate.append(s)
        info[str(y)] = sorted(gate)
        lo, hi = max(y0 - C.D0, 0), min(y1 - C.D0, C.ND)
        for s in gate:
            live[lo:hi, U.j[s]] = True
    return el & live, info


def shift_signals(U: Universe, syms, rng) -> dict:
    out = {}
    for s in syms:
        a = U.d[s]
        sv = a["s_a"].copy()
        w = sv[LB1:]
        if len(w) > 180:
            k = int(rng.integers(90, len(w) - 90))
            sv[LB1:] = np.roll(w, k)
        out[s] = sv
    return out


def per_coin(rows: list) -> dict:
    df = C.trades_df(rows)
    is_ = df.filter(pl.col("exit_day") < C.CUT)
    out, passing = {}, []
    n_elig = k_pass = k_pos = 0
    for (s,), g in is_.group_by("sym"):
        r = g["R"].to_numpy()
        if len(r) < 10:
            continue
        t, p = C.t_one_sided(r)
        n_elig += 1
        k_pass += int(p < 0.15)
        k_pos += int(r.mean() > 0)
        out[s] = {"n": len(r), "mean": float(r.mean()), "t": t, "p": p}
        if p < 0.15:
            passing.append(s)
    ho = df.filter((pl.col("entry_day") >= C.CUT) & pl.col("sym").is_in(passing))
    wk = ho.with_columns((pl.col("entry_day") // 7).alias("wk")).group_by("wk").agg(pl.col("R").mean())
    t_ho, p_ho = C.t_one_sided(wk["R"].to_numpy()) if wk.height >= 3 else (float("nan"), float("nan"))
    b = C.binom_sf(k_pass, n_elig, 0.15)
    b_neg = C.binom_sf(n_elig - k_pos, n_elig, 0.5)      # evidence that fewer than half are positive
    sup = b < 0.05 and ho.height > 0 and float(ho["R"].mean()) > 0 and p_ho < 0.15
    con = (k_pos / max(n_elig, 1) < 0.5) and b_neg < 0.05
    return {"coins": out, "n_coins": n_elig, "k_pass": k_pass, "share_pass": k_pass / max(n_elig, 1), "binom_p": b, "k_pos": k_pos,
            "ho_trades": ho.height, "ho_mean_R": float(ho["R"].mean()) if ho.height else float("nan"), "ho_weeks": wk.height, "ho_t": t_ho, "ho_p": p_ho,
            "passing": sorted(passing), "verdict": "supports" if sup else ("contradicts" if con else "inconclusive"),
            "seg_is": "supports" if b < 0.05 else ("contradicts" if con else "inconclusive"),
            "seg_ho": "supports" if (ho.height and float(ho["R"].mean()) > 0 and p_ho < 0.15) else "inconclusive"}


def trade_stats(rows: list, tag: str) -> dict:
    df = C.trades_df([r for r in rows if r[0] == tag])
    out = {}
    for nm, g in (("llm_in_sample", df.filter(pl.col("exit_day") < C.CUT)), ("clean_holdout", df.filter(pl.col("entry_day") >= C.CUT))):
        if g.height == 0:
            out[nm] = {"n": 0}
            continue
        out[nm] = {"n": g.height, "mean_R": float(g["R"].mean()), "mean_R_gross": float(g["R_gross"].mean()), "share_long": float((g["side"] > 0).mean()),
                   "share_stop": float((g["why"] == "stop").mean()), "n_delist": int((g["why"] == "delist").sum()), "coins": g["sym"].n_unique()}
    return out


def run() -> dict:
    meta = json.loads((C.OUT / "daily_meta.json").read_text())
    end = C.END if meta["holdout_end"] == "2026-12-17" else int(datetime(2026, 11, 25, tzinfo=UTC).timestamp() * 1000) // C.DAY
    U = Universe(DT.load_insts("daily"))
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "data": meta, "holdout_end_day": end}
    el = {f: U.eligible(f) for f in FLOORS}
    n_el = {f: el[f].sum(axis=1).astype(float) for f in FLOORS}
    res["universe"] = {f"floor_{int(f / 1e6)}m": {"ever_eligible": int(el[f].any(axis=0).sum()),
                                                   "median_N_IS": float(np.median(n_el[f][C.IS0 - C.D0: C.CUT - C.D0])),
                                                   "median_N_HO": float(np.median(n_el[f][C.CUT - C.D0: end - C.D0 + 1])),
                                                   "N_by_year": {str(y): float(np.mean(n_el[f][(int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000) // C.DAY) - C.D0:
                                                                                               min((int(datetime(y + 1, 1, 1, tzinfo=UTC).timestamp() * 1000) // C.DAY) - C.D0, C.ND)]))
                                                                 for y in range(2021, 2027)}} for f in FLOORS}
    forced = set(meta.get("forced", []))
    res["universe"]["delisted_ever_eligible_20m"] = int(sum(1 for s in U.syms if s in forced and el[FLOOR][:, U.j[s]].any()))
    rows: list = []
    books: dict[str, np.ndarray] = {}
    m6, n6 = set_mask(U, C.COINS6)
    m8, n8 = set_mask(U, C.SESSION8)
    ever = [s for s in U.syms if el[5e6][:, U.j[s]].any()]
    # incumbents and the primary
    books["COINS6"] = run_book(U, m6, n6, "s_a", C.COINS6, rows=rows, tag="COINS6")
    books["TSM8"] = run_book(U, m8, n8, "s_b", C.SESSION8, rows=rows, tag="TSM8")
    books["B-ALL"] = run_book(U, el[FLOOR], n_el[FLOOR], "s_a", ever, rows=rows, tag="B-ALL")
    books["B-ALL-B"] = run_book(U, el[FLOOR], n_el[FLOOR], "s_b", ever, rows=rows, tag="B-ALL-B")
    for f in (5e6, 50e6):
        books[f"FLOOR{int(f / 1e6)}"] = run_book(U, el[f], n_el[f], "s_a", ever, rows=rows, tag=f"FLOOR{int(f / 1e6)}")
    for n in TOPN:
        tm = U.topn(n)
        books[f"TOP{n}"] = run_book(U, tm, np.minimum(tm.sum(axis=1), n).astype(float), "s_a", ever, rows=rows, tag=f"TOP{n}")
    ball_rows = [r for r in rows if r[0] == "B-ALL"]
    wm, winfo = wf_gate(U, ball_rows, el[FLOOR])
    books["WF-GATE"] = run_book(U, wm, wm.sum(axis=1).astype(float), "s_a", ever, rows=rows, tag="WF-GATE")
    res["wf_gate_sets"] = winfo
    res["wf_gate_empty_share_IS"] = float(np.mean(wm[C.IS0 - C.D0: C.CUT - C.D0].sum(axis=1) == 0))
    # neighbourhood, costs, funding, decomposition
    for th, sk in ((0.25, C.STOP_K), (0.35, C.STOP_K), (C.THETA, 3.5), (C.THETA, 4.5)):
        tg = f"th{th}_k{sk}"
        books[f"B-ALL|{tg}"] = run_book(U, el[FLOOR], n_el[FLOOR], "s_a", ever, theta=th, stop_k=sk)
        books[f"COINS6|{tg}"] = run_book(U, m6, n6, "s_a", C.COINS6, theta=th, stop_k=sk)
    for nm, kw in (("stress", {"stress": True}), ("x1.5", {"cost_mult": 1.5}), ("nofund", {"funding": False})):
        books[f"B-ALL|{nm}"] = run_book(U, el[FLOOR], n_el[FLOOR], "s_a", ever, **kw)
        books[f"COINS6|{nm}"] = run_book(U, m6, n6, "s_a", C.COINS6, **kw)
    books["B-ALL|long"] = run_book(U, el[FLOOR], n_el[FLOOR], "s_a", ever, sides=(1,))
    books["B-ALL|short"] = run_book(U, el[FLOOR], n_el[FLOOR], "s_a", ever, sides=(-1,))
    books["COINS6|long"] = run_book(U, m6, n6, "s_a", C.COINS6, sides=(1,))
    books["COINS6|short"] = run_book(U, m6, n6, "s_a", C.COINS6, sides=(-1,))
    # cost break-even grid
    grid = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
    ce = {}
    for k in grid:
        a = run_book(U, el[FLOOR], n_el[FLOOR], "s_a", ever, cost_mult=k)
        b = run_book(U, m6, n6, "s_a", C.COINS6, cost_mult=k)
        ce[k] = {"B-ALL": C.sharpe_seg(a, C.IS0, C.CUT - 1), "COINS6": C.sharpe_seg(b, C.IS0, C.CUT - 1)}
    res["cost_grid_IS"] = {str(k): v for k, v in ce.items()}
    d = np.array([ce[k]["B-ALL"] - ce[k]["COINS6"] for k in grid])
    kstar = None
    for i in range(1, len(grid)):
        if np.sign(d[i]) != np.sign(d[i - 1]):
            kstar = float(grid[i - 1] + (grid[i] - grid[i - 1]) * d[i - 1] / (d[i - 1] - d[i]))
            break
    res["k_star"] = kstar
    res["k_star_sign_at_1"] = float(d[2])
    # comparisons
    cmp = lambda a, b: C.compare(books[a], books[b], end=end)
    res["H1"] = cmp("B-ALL", "COINS6")
    res["H1b"] = cmp("B-ALL", "TSM8")
    res["H1c"] = cmp("B-ALL-B", "TSM8")
    res["H4"] = cmp("WF-GATE", "B-ALL")
    res["variants_vs_COINS6"] = {k: {s: {"alt": v[s]["alt"].get("sharpe"), "base": v[s]["base"].get("sharpe"), "diff": v[s]["diff"]["diff"],
                                         "p_le0": v[s]["diff"]["p_le0"]} for s in ("llm_in_sample", "clean_holdout")}
                                 for k, v in ((k, cmp(k, "COINS6")) for k in ("FLOOR5", "FLOOR50", "TOP6", "TOP12", "TOP30", "TOP60", "WF-GATE", "B-ALL-B"))}
    nb = {}
    for tg in ("th0.25_k4.0", "th0.35_k4.0", "th0.3_k3.5", "th0.3_k4.5", "stress", "x1.5", "nofund", "long", "short"):
        c = cmp(f"B-ALL|{tg}", f"COINS6|{tg}")
        nb[tg] = {s: {"alt": c[s]["alt"].get("sharpe"), "base": c[s]["base"].get("sharpe"), "diff": c[s]["diff"]["diff"], "p_le0": c[s]["diff"]["p_le0"]}
                  for s in ("llm_in_sample", "clean_holdout")}
    res["neighbourhood"] = nb
    res["summaries"] = {k: C.summ(v, end=end) for k, v in books.items()}
    res["trades"] = {t: trade_stats(rows, t) for t in ("B-ALL", "COINS6", "TSM8", "B-ALL-B", "WF-GATE", "TOP30")}
    res["H3"] = per_coin(ball_rows)
    # placebos
    rng = np.random.default_rng(C.SEED)
    sh = []
    for i in range(N_PLACEBO):
        ov = shift_signals(U, ever, rng)
        b = run_book(U, el[FLOOR], n_el[FLOOR], "s_a", ever, sig_override=ov)
        sh.append(C.sharpe_seg(b, C.IS0, C.CUT - 1))
        if i % 25 == 0:
            print("shift", i, flush=True)
    real = C.sharpe_seg(books["B-ALL"], C.IS0, C.CUT - 1)
    res["P_SHIFT"] = {"real_IS": real, "mean": float(np.nanmean(sh)), "p95": float(np.nanquantile(sh, 0.95)), "p": float(np.mean(np.array(sh) >= real))}
    r6 = []
    years = list(range(2021, 2027))
    for i in range(N_PLACEBO):
        m = np.zeros_like(U.warm)
        for y in years:
            y0 = int(datetime(y, 1, 1, tzinfo=UTC).timestamp() * 1000) // C.DAY - C.D0
            y1 = min(int(datetime(y + 1, 1, 1, tzinfo=UTC).timestamp() * 1000) // C.DAY - C.D0, C.ND)
            pool = np.nonzero(el[FLOOR][max(y0, 0)])[0]
            if len(pool) == 0:
                continue
            pick = rng.choice(pool, size=min(6, len(pool)), replace=False)
            m[max(y0, 0):y1, pick] = True
        nn = (m & U.warm).sum(axis=1).astype(float)
        picks = [U.syms[j] for j in np.nonzero(m.any(axis=0))[0]]
        b = run_book(U, m, nn, "s_a", picks)
        r6.append((C.sharpe_seg(b, C.IS0, C.CUT - 1), C.sharpe_seg(b, C.CUT, end)))
    r6 = np.array(r6)
    c6 = C.sharpe_seg(books["COINS6"], C.IS0, C.CUT - 1)
    res["P_RAND6"] = {"mean_IS": float(np.nanmean(r6[:, 0])), "mean_HO": float(np.nanmean(r6[:, 1])), "p05_IS": float(np.nanquantile(r6[:, 0], 0.05)),
                      "p95_IS": float(np.nanquantile(r6[:, 0], 0.95)), "COINS6_pct_IS": float(np.mean(r6[:, 0] <= c6)),
                      "BALL_pct_IS": float(np.mean(r6[:, 0] <= real))}
    # DSR (cross-variant variance of the Q1 IS Sharpes)
    var_keys = ["B-ALL", "B-ALL-B", "FLOOR5", "FLOOR50", "TOP6", "TOP12", "TOP30", "TOP60", "WF-GATE", "COINS6", "TSM8"] + [k for k in books if k.startswith("B-ALL|th")]
    srs = np.array([C.sharpe_seg(books[k], C.IS0, C.CUT - 1) for k in var_keys])
    v = float(np.nanvar(srs, ddof=1))
    n_obs = C.CUT - C.IS0
    res["DSR"] = {k: {"N876": C.dsr(C.sharpe_seg(books[k], C.IS0, C.CUT - 1), n_obs, v, C.N_TRIALS), "N3868": C.dsr(C.sharpe_seg(books[k], C.IS0, C.CUT - 1), n_obs, v, C.N_TRIALS_WIDE)}
                  for k in ("B-ALL", "COINS6", "TSM8", "WF-GATE")}
    res["DSR_var_sr"] = v
    # verdict of the primary with its placebo gate
    h1 = res["H1"]
    v1 = dict(h1["verdict"])
    if v1["verdict"] == "supports" and not res["P_SHIFT"]["p"] < 0.15:
        v1["verdict"] = "inconclusive"
        v1["note"] = "placebo gate failed"
    res["H1_verdict"] = v1
    (C.OUT / "q1_daily.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    np.savez_compressed(C.OUT / "books_daily.npz", days=np.arange(C.D0, C.END + 1), **{k.replace("|", "__"): v for k, v in books.items()})
    C.trades_df(rows).write_parquet(C.OUT / "trades_daily.parquet")
    return res


if __name__ == "__main__":
    r = run()
    show = {k: r[k] for k in ("universe", "k_star", "P_SHIFT", "P_RAND6", "H1_verdict")}
    for h in ("H1", "H1b", "H1c", "H4"):
        show[h] = {s: (r[h][s]["alt"].get("sharpe"), r[h][s]["base"].get("sharpe"), r[h][s]["diff"]["diff"], r[h][s]["diff"]["p_le0"]) for s in ("llm_in_sample", "clean_holdout")}
        show[h + "_v"] = r[h]["verdict"]
    show["H3"] = {k: r["H3"][k] for k in ("n_coins", "k_pass", "binom_p", "ho_mean_R", "ho_p", "verdict")}
    print(json.dumps(show, indent=1, default=float))
