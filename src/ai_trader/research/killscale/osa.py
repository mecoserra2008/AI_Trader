"""MEC-HOLDR-XR and OSA-RSD-ROLL: the registered statistics (frozen at the premise commit; the run calls these functions).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name killscale --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.osa holdr
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.killscale.osa rsd

Data: data/research/v1ccost/er_fund.parquet (sha256[:16] 05ab664f841576d7; 4,941 WS16 trades, spec A trend_zoo_ew 2,196 and
spec B trend_tsmom30 2,745; R = net R with the engine's costs, as trend_sleeves.net_r; hold_h = hours from entry to exit).

MEC-HOLDR-XR. Per spec and era (entry time: 2021-22, 2023-24, 2025-26H1, HO 2026-07 ..): Spearman(hold_h, R); interval from a
week-cluster bootstrap (er_fund `week`, B 2,000, seed SEED + 10 + cell). Cell passes iff rho >= 0.40 and the
one-sided lb90 (10th percentile) > 0.30. Row llm_in_sample (6 IS cells): supports iff all pass; contradicts iff the two-sided 90 %
interval (5th / 95th) lies wholly below 0.40 in any cell; else inconclusive. Row clean_holdout: the same on the 2 HO cells.

OSA-RSD-ROLL. Per spec, calendar quarters 2022Q1 .. 2026Q4 by entry time (a quarter needs >= 10 trades and a forecast built on
>= 30 trades). Forecast f_q = sample variance (ddof 1) of R over the trades entered in [q - 365 d, q) and closed before q (as of
q). Realised: sum over the quarter's trades of (R - quarter mean)^2. Era statistic L = ln(sum_q SS_q / sum_q (n_q - 1) f_q) over
the era's quarters (2022-23, 2024-26H1, HO = 2026Q3-Q4). Interval: two-stage cluster bootstrap (quarters with replacement, then
entry days with replacement within each drawn quarter; forecasts fixed), B 2,000, 5th / 95th percentiles. Alternative: the
expanding forecast e_q (every trade closed before q). MSLE = mean over quarters of ln(v_q / f_q)^2, v_q = SS_q / (n_q - 1).
Row llm_in_sample: supports iff all 4 IS cells (2 eras x 2 specs) have L and both interval ends inside [ln 0.8, ln 1.25] and
MSLE(trailing) < MSLE(expanding) on the IS quarters of each spec; contradicts iff some IS cell's interval lies wholly outside
the band; else inconclusive. Row clean_holdout (PS-1(d) amendment: on two quarters the two-stage interval under-covers with heavy-tailed R, coverage
0.59-0.67, and the band rule would contradict a correct forecast about half the time): per spec, L is compared with the 2.5 /
97.5 % range of L simulated with both a pseudo forecast window and a pseudo quarter drawn from the real forecast window (null_range, N_SIM 2,000); a spec is consistent
iff L is inside the band and the range, contradicts iff outside both; the row supports iff both specs are consistent and
MSLE(trailing) < MSLE(expanding) pooled over both specs' HO quarters, contradicts iff either spec contradicts, else
inconclusive. The ideation's band rule on the HO cells is reported beside it (no verdict weight).
Arms (reported, no verdict weight): the trailing entry-rate forecast; the same-day design-effect forecast; a 180-day window;
R winsorised at the full sample's 1 / 99 % quantiles (look-ahead, disclosed); R_fund in place of R.
"""

from __future__ import annotations

import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl
from scipy import stats

from . import common as C

B_BOOT = 2000
MIN_Q_TRADES = 10
MIN_F_TRADES = 30
N_SIM = 2000
HOLD_RHO, HOLD_LB = 0.40, 0.30


# ============================================================================================== MEC-HOLDR-XR
def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return float(stats.spearmanr(x, y).statistic)


def _rank_corr_fast(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    d = math.sqrt(float(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / d) if d > 0 else float("nan")


def week_boot_rho(h: np.ndarray, r: np.ndarray, week: np.ndarray, B: int, seed) -> np.ndarray:
    """Spearman on B week-cluster bootstrap resamples (weeks drawn with replacement, all their trades kept)."""
    g = C.cluster_ids(week)
    G = int(g.max()) + 1
    order = np.argsort(g, kind="stable")
    cnt = np.bincount(g, minlength=G)
    start = np.r_[0, np.cumsum(cnt)[:-1]]
    rng = np.random.default_rng(seed)
    out = np.empty(B)
    for b in range(B):
        w = rng.integers(0, G, G)
        ix = np.concatenate([order[start[k]:start[k] + cnt[k]] for k in w])
        out[b] = _rank_corr_fast(h[ix], r[ix])
    return out


def holdr_cell(h: np.ndarray, r: np.ndarray, week: np.ndarray, seed, B: int = B_BOOT) -> dict:
    rho = spearman(h, r)
    bt = week_boot_rho(h, r, week, B, seed)
    lb90, lo, hi = float(np.quantile(bt, 0.10)), float(np.quantile(bt, 0.05)), float(np.quantile(bt, 0.95))
    return {"n": len(r), "weeks": int(len(np.unique(week))), "rho": rho, "lb90": lb90, "ci90": [lo, hi], "boot_sd": float(bt.std(ddof=1)),
            "passes": bool(rho >= HOLD_RHO and lb90 > HOLD_LB), "below": bool(hi < HOLD_RHO)}


def holdr_verdict(cells: list[dict]) -> str:
    if all(c["passes"] for c in cells):
        return "supports"
    if any(c["below"] for c in cells):
        return "contradicts"
    return "inconclusive"


def era_mask(t_ms: np.ndarray, lo: str, hi: str) -> np.ndarray:
    return (t_ms >= C.ms(lo)) & (t_ms < C.ms(hi))


def holdr(d: pl.DataFrame | None = None, B: int = B_BOOT, rcol: str = "R") -> dict:
    d = C.er_fund() if d is None else d
    out = {"id": "MEC-HOLDR-XR", "cells": {}, "rcol": rcol}
    for si, sp in enumerate(("A", "B")):
        x = d.filter(pl.col("spec") == sp)
        t = x["entry_ms"].to_numpy()
        for ei, (era, (lo, hi)) in enumerate(C.ERAS_HOLD.items()):
            m = era_mask(t, lo, hi)
            out["cells"][f"{sp}|{era}"] = holdr_cell(x["hold_h"].to_numpy()[m].astype(float), x[rcol].to_numpy()[m].astype(float),
                                                     x["week"].to_numpy()[m], [C.SEED, 10, si, ei], B)
    is_cells = [v for k, v in out["cells"].items() if not k.endswith("|HO")]
    ho_cells = [v for k, v in out["cells"].items() if k.endswith("|HO")]
    out["verdict"] = {"llm_in_sample": holdr_verdict(is_cells), "clean_holdout": holdr_verdict(ho_cells)}
    return out


def holdr_arms(d: pl.DataFrame | None = None, B: int = 1000) -> dict:
    d = C.er_fund() if d is None else d
    res = {"R_fund": holdr(d, B, "R_fund")["cells"]}
    kt = {}
    for sp in ("A", "B"):
        x = d.filter(pl.col("spec") == sp)
        t = x["entry_ms"].to_numpy()
        for era, (lo, hi) in C.ERAS_HOLD.items():
            m = era_mask(t, lo, hi)
            h, r = x["hold_h"].to_numpy()[m], x["R"].to_numpy()[m]
            why = np.array(x["why"].to_list())[m]
            kt[f"{sp}|{era}"] = {"kendall_tau": float(stats.kendalltau(h, r).statistic),
                                 "spearman_stop_exits": spearman(h[why == "stop"], r[why == "stop"]) if (why == "stop").sum() > 5 else None,
                                 "spearman_signal_exits": spearman(h[why != "stop"], r[why != "stop"]) if (why != "stop").sum() > 5 else None,
                                 "stop_share": float((why == "stop").mean())}
    res["other"] = kt
    return res


# ============================================================================================== OSA-RSD-ROLL
def quarter_starts(first: str = "2022-01-01", last: str = "2026-10-01") -> list[datetime]:
    out, y, m = [], int(first[:4]), int(first[5:7])
    while True:
        dt = datetime(y, m, 1, tzinfo=UTC)
        if dt > datetime.fromisoformat(last).replace(tzinfo=UTC):
            return out
        out.append(dt)
        m += 3
        if m > 12:
            m -= 12
            y += 1


def _next_q(dt: datetime) -> datetime:
    m, y = dt.month + 3, dt.year
    if m > 12:
        m, y = m - 12, y + 1
    return datetime(y, m, 1, tzinfo=UTC)


def deff(r: np.ndarray, day: np.ndarray) -> float:
    """Design effect of the mean under entry-day clusters: sum_g (sum_i (r - rbar))^2 / sum_i (r - rbar)^2."""
    e = r - r.mean()
    den = float(np.sum(e * e))
    if den <= 0:
        return float("nan")
    g = np.bincount(C.cluster_ids(day), weights=e)
    return float(np.sum(g * g) / den)


def quarter_table(ent: np.ndarray, ext: np.ndarray, r: np.ndarray, window_days: int = 365, qs: list[datetime] | None = None) -> list[dict]:
    """Per quarter: realised SS, n, the trailing and expanding forecasts (as of the quarter start), rate and deff arms."""
    qs = quarter_starts() if qs is None else qs
    day = ent // C.DAY_MS
    rows = []
    for q0 in qs:
        a, b = C.ms(q0), C.ms(_next_q(q0))
        cur = (ent >= a) & (ent < b)
        tr = (ent >= a - window_days * C.DAY_MS) & (ent < a) & (ext < a)
        ex = ext < a
        n = int(cur.sum())
        row = {"q": q0.date().isoformat(), "n": n, "n_f": int(tr.sum()), "n_e": int(ex.sum())}
        if n >= MIN_Q_TRADES and tr.sum() >= MIN_F_TRADES:
            rc = r[cur]
            row.update(SS=float(np.sum((rc - rc.mean()) ** 2)), v=float(rc.var(ddof=1)), f=float(r[tr].var(ddof=1)), e=float(r[ex].var(ddof=1)),
                       ok=True)
            # arms: entry rate (all entries known at q) and same-day design effect
            ent_tr = (ent >= a - window_days * C.DAY_MS) & (ent < a)
            row["rate_f"] = float(ent_tr.sum() / window_days)
            row["rate_v"] = float(n / ((b - a) / C.DAY_MS))
            row["deff_f"] = deff(r[tr], day[tr])
            row["deff_v"] = deff(rc, day[cur])
        else:
            row["ok"] = False
        rows.append(row)
    return rows


def era_L(rows: list[dict]) -> float:
    ss = sum(x["SS"] for x in rows)
    fv = sum((x["n"] - 1) * x["f"] for x in rows)
    return math.log(ss / fv) if ss > 0 and fv > 0 else float("nan")


def boot_L(ent: np.ndarray, r: np.ndarray, rows: list[dict], B: int, seed) -> np.ndarray:
    """Two-stage cluster bootstrap of L: quarters with replacement, then entry days within each drawn quarter."""
    rng = np.random.default_rng(seed)
    day = ent // C.DAY_MS
    per_q = []
    for x in rows:
        a = C.ms(datetime.fromisoformat(x["q"]).replace(tzinfo=UTC))
        b = C.ms(_next_q(datetime.fromisoformat(x["q"]).replace(tzinfo=UTC)))
        m = (ent >= a) & (ent < b)
        rq, dq = r[m], day[m]
        g = C.cluster_ids(dq)
        G = int(g.max()) + 1
        sums = np.bincount(g, weights=rq, minlength=G)
        sq = np.bincount(g, weights=rq * rq, minlength=G)
        cnt = np.bincount(g, minlength=G).astype(float)
        per_q.append((sums, sq, cnt, x["f"]))
    Q = len(per_q)
    out = np.empty(B)
    for bb in range(B):
        num = den = 0.0
        for k in rng.integers(0, Q, Q):
            sums, sq, cnt, f = per_q[k]
            G = len(cnt)
            w = rng.integers(0, G, G)
            n = float(cnt[w].sum())
            s1, s2 = float(sums[w].sum()), float(sq[w].sum())
            if n < 2:
                continue
            num += s2 - s1 * s1 / n
            den += (n - 1) * f
        out[bb] = math.log(num / den) if num > 0 and den > 0 else np.nan
    return out


def rsd_cell(ent: np.ndarray, r: np.ndarray, rows: list[dict], seed, B: int = B_BOOT) -> dict:
    ok = [x for x in rows if x.get("ok")]
    if not ok:
        return {"quarters": 0, "L": None, "ci90": None, "inside": False, "outside": False}
    L = era_L(ok)
    bt = boot_L(ent, r, ok, B, seed)
    bt = bt[np.isfinite(bt)]
    lo, hi = float(np.quantile(bt, 0.05)), float(np.quantile(bt, 0.95))
    inside = bool(C.BAND[0] < L < C.BAND[1] and C.BAND[0] < lo and hi < C.BAND[1])
    outside = bool(lo > C.BAND[1] or hi < C.BAND[0])
    return {"quarters": len(ok), "trades": int(sum(x["n"] for x in ok)), "L": L, "ratio": math.exp(L), "ci90": [lo, hi], "inside": inside, "outside": outside,
            "boot_sd": float(bt.std(ddof=1))}


def null_range(ent: np.ndarray, ext: np.ndarray, r: np.ndarray, rows: list[dict], n_sim: int, seed, window_days: int = 365) -> dict:
    """PS-1(d) calibration of a short (holdout) L: the distribution of L when the trailing window and the next quarter come from
    the same distribution. Per simulation and quarter, a pseudo trailing window and a pseudo quarter are both drawn from the
    real trailing window (entry-day clusters of the trades entered in [q - window, q) and closed before q, with replacement until
    n_f resp. n_q trades, truncated); L* = ln(sum SS* / sum (n_q - 1) f*). So the range carries the forecast's own sampling error
    as well as the quarter's. Returns the 2.5 / 97.5 % range."""
    rng = np.random.default_rng(seed)
    day = ent // C.DAY_MS
    pools = []
    for x in rows:
        a = C.ms(datetime.fromisoformat(x["q"]).replace(tzinfo=UTC))
        tr = (ent >= a - window_days * C.DAY_MS) & (ent < a) & (ext < a)
        rq, g = r[tr], C.cluster_ids(day[tr])
        order = np.argsort(g, kind="stable")
        cnt = np.bincount(g)
        start = np.r_[0, np.cumsum(cnt)[:-1]]
        pools.append((rq[order], start, cnt, x["n"], int(tr.sum())))

    def draw(rq, start, cnt, n):
        G = len(cnt)
        m = max(4, int(math.ceil(1.5 * n / max(cnt.mean(), 1.0))))
        pick = rng.integers(0, G, m)
        while cnt[pick].sum() < n:
            pick = np.r_[pick, rng.integers(0, G, m)]
        return np.concatenate([rq[start[j]:start[j] + cnt[j]] for j in pick])[:n]

    Ls = np.empty(n_sim)
    for k in range(n_sim):
        num = den = 0.0
        for rq, start, cnt, n, nf in pools:
            w = draw(rq, start, cnt, nf)
            x = draw(rq, start, cnt, n)
            num += float(np.sum((x - x.mean()) ** 2))
            den += (n - 1) * float(w.var(ddof=1))
        Ls[k] = math.log(num / den) if num > 0 and den > 0 else np.nan
    Ls = Ls[np.isfinite(Ls)]
    return {"q025": float(np.quantile(Ls, 0.025)), "q975": float(np.quantile(Ls, 0.975)), "median": float(np.median(Ls)), "n_sim": len(Ls)}


def sim_cell(ent: np.ndarray, ext: np.ndarray, r: np.ndarray, rows: list[dict], n_sim: int, seed, window_days: int = 365) -> dict:
    """Short-segment cell (holdout, later read): L with the simulation-calibrated range. consistent iff L lies inside both the
    band and the range; contradicts iff L lies outside both."""
    ok = [x for x in rows if x.get("ok")]
    if not ok:
        return {"quarters": 0, "L": None, "consistent": False, "contradicts": False, "in_band": False, "null_range95": [float("nan"), float("nan")]}
    L = era_L(ok)
    nr = null_range(ent, ext, r, ok, n_sim, seed, window_days)
    in_band = bool(C.BAND[0] < L < C.BAND[1])
    in_rng = bool(nr["q025"] <= L <= nr["q975"])
    return {"quarters": len(ok), "trades": int(sum(x["n"] for x in ok)), "L": L, "ratio": math.exp(L), "null_range95": [nr["q025"], nr["q975"]],
            "null_median": nr["median"], "in_band": in_band, "in_null_range": in_rng, "consistent": in_band and in_rng, "contradicts": (not in_band) and (not in_rng)}


def msle(rows: list[dict], key: str) -> float:
    ok = [x for x in rows if x.get("ok")]
    return float(np.mean([math.log(x["v"] / x[key]) ** 2 for x in ok])) if ok else float("nan")


def rows_in(rows: list[dict], lo: str, hi: str) -> list[dict]:
    return [x for x in rows if lo <= x["q"] < hi]


def rsd_from_arrays(data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], B: int = B_BOOT, window_days: int = 365, seed_base: int = 20,
                    n_sim: int = 2000) -> dict:
    """data: spec -> (entry_ms, exit_ms, R). The registered statistic (also used by the premise's null and power simulations)."""
    out = {"cells": {}, "ho_sim": {}, "quarters": {}, "msle": {}}
    for si, (sp, (ent, ext, r)) in enumerate(data.items()):
        rows = quarter_table(ent, ext, r, window_days)
        out["quarters"][sp] = rows
        for ei, (era, (lo, hi)) in enumerate(C.ERAS_RSD.items()):
            out["cells"][f"{sp}|{era}"] = rsd_cell(ent, r, rows_in(rows, lo, hi), [C.SEED, seed_base, si, ei], B)
        out["ho_sim"][sp] = sim_cell(ent, ext, r, rows_in(rows, "2026-07-01", "2027-01-01"), n_sim, [C.SEED, seed_base, si, 99], window_days)
        is_rows = rows_in(rows, "2022-01-01", "2026-07-01")
        ho_rows = rows_in(rows, "2026-07-01", "2027-01-01")
        out["msle"][sp] = {"IS_trailing": msle(is_rows, "f"), "IS_expanding": msle(is_rows, "e"), "HO_trailing": msle(ho_rows, "f"), "HO_expanding": msle(ho_rows, "e"),
                           "HO_quarters": [x for x in ho_rows if x.get("ok")]}
    specs = list(data)
    is_cells = [out["cells"][f"{sp}|{e}"] for sp in specs for e in ("2022-23", "2024-26H1")]
    ho_cells = [out["cells"][f"{sp}|HO"] for sp in specs]
    beats_is = all(out["msle"][sp]["IS_trailing"] < out["msle"][sp]["IS_expanding"] for sp in specs)
    hoq = [x for sp in specs for x in out["msle"][sp]["HO_quarters"]]
    m_t = float(np.mean([math.log(x["v"] / x["f"]) ** 2 for x in hoq])) if hoq else float("nan")
    m_e = float(np.mean([math.log(x["v"] / x["e"]) ** 2 for x in hoq])) if hoq else float("nan")
    beats_ho = bool(m_t < m_e)
    out["beats"] = {"IS_each_spec": beats_is, "HO_pooled": beats_ho, "HO_msle_trailing": m_t, "HO_msle_expanding": m_e}
    for sp in specs:
        out["msle"][sp].pop("HO_quarters")

    def verdict(cells, beats):
        if any(c["outside"] for c in cells):
            return "contradicts"
        if all(c["inside"] for c in cells) and beats:
            return "supports"
        return "inconclusive"

    hs = [out["ho_sim"][sp] for sp in specs]
    if any(c["contradicts"] for c in hs):
        v_ho = "contradicts"
    elif all(c["consistent"] for c in hs) and beats_ho:
        v_ho = "supports"
    else:
        v_ho = "inconclusive"
    out["verdict"] = {"llm_in_sample": verdict(is_cells, beats_is), "clean_holdout": v_ho,
                      "clean_holdout_ideation_band_rule_reported": verdict(ho_cells, beats_ho)}
    return out


def rsd_data(d: pl.DataFrame, rcol: str = "R") -> dict:
    out = {}
    for sp in ("A", "B"):
        x = d.filter(pl.col("spec") == sp).sort("entry_ms")
        out[sp] = (x["entry_ms"].to_numpy().astype(np.int64), x["exit_ms"].to_numpy().astype(np.int64), x[rcol].to_numpy().astype(float))
    return out


def rsd(d: pl.DataFrame | None = None, B: int = B_BOOT) -> dict:
    d = C.er_fund() if d is None else d
    res = {"id": "OSA-RSD-ROLL", **rsd_from_arrays(rsd_data(d), B)}
    return res


def rsd_arms(d: pl.DataFrame | None = None, B: int = 1000) -> dict:
    d = C.er_fund() if d is None else d
    out = {}
    out["window_180d"] = {k: v for k, v in rsd_from_arrays(rsd_data(d), B, window_days=180, seed_base=21).items() if k in ("cells", "verdict", "msle", "beats")}
    lo, hi = np.quantile(d["R"].to_numpy(), [0.01, 0.99])
    dw = d.with_columns(pl.col("R").clip(lo, hi).alias("R_w"))
    out["winsor_1_99_full_sample"] = {"clip": [float(lo), float(hi)],
                                      **{k: v for k, v in rsd_from_arrays(rsd_data(dw, "R_w"), B, seed_base=22).items() if k in ("cells", "verdict", "msle", "beats")}}
    out["R_fund"] = {k: v for k, v in rsd_from_arrays(rsd_data(d, "R_fund"), B, seed_base=23).items() if k in ("cells", "verdict", "msle", "beats")}
    # entry-rate and design-effect forecasts (pooled log ratios per era)
    rd = {}
    for sp, (ent, ext, r) in rsd_data(d).items():
        rows = quarter_table(ent, ext, r)
        for era, (a, b) in C.ERAS_RSD.items():
            ok = [x for x in rows_in(rows, a, b) if x.get("ok")]
            if not ok:
                continue
            days = [(C.ms(_next_q(datetime.fromisoformat(x["q"]).replace(tzinfo=UTC))) - C.ms(x["q"])) / C.DAY_MS for x in ok]
            rate_L = math.log(sum(x["n"] for x in ok) / sum(x["rate_f"] * dd for x, dd in zip(ok, days, strict=True)))
            de = [(x["deff_v"], x["deff_f"]) for x in ok if np.isfinite(x["deff_v"]) and np.isfinite(x["deff_f"]) and x["deff_f"] > 0]
            deff_L = math.log(sum(a_ for a_, _ in de) / sum(b_ for _, b_ in de)) if de else None
            rd[f"{sp}|{era}"] = {"rate_logratio": rate_L, "deff_logratio": deff_L,
                                 "rate_msle": float(np.mean([math.log(x["rate_v"] / x["rate_f"]) ** 2 for x in ok])),
                                 "deff_msle": float(np.mean([math.log(a_ / b_) ** 2 for a_, b_ in de])) if de else None}
    out["rate_and_deff"] = rd
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "holdr":
        r = holdr()
        r["arms"] = holdr_arms()
        C.save("MEC-HOLDR-XR.json", r)
        C.log("MEC-HOLDR-XR", r["verdict"])
    elif cmd == "rsd":
        r = rsd()
        r["arms"] = rsd_arms()
        C.save("OSA-RSD-ROLL.json", r)
        C.log("OSA-RSD-ROLL", r["verdict"])
