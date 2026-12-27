"""TRENDX Q2: filling the K trend slots (H-TRENDX-5 primary, -5b, -5c, -9) on the desk candidate set DESK10 (4h spec A on 10
coins + spec B on the session eight), TRX C_4h lake bars (registered 4f75458).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 700 --slots light --threads 1 --name trendx_q2 -- \
        .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendx.slots      # -> data/research/trendx/q2.json, books_q2.npz

Simulation (registered): at each 4h close, held positions whose rule exit fires leave at the next open (their slots free,
the symbol stays blocked this close); candidates = (sleeve, symbol) with the symbol neither held nor pending, the
sleeve-symbol armed and |s| >= 0.30; free = K - (held - exiting) - pending entries; the rule picks greedily. Entries fill
at the symbol's next open (stop 4 x sigma from the fill); stops trigger on the 4h high / low (gap -> the open, never on the
fill bar) and free the slot for the next close. Weight 1 / K per trade.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import polars as pl

from ai_trader.research.trendx import common as C
from ai_trader.research.trendx import data as DT

LB6 = 414
SLEEVES = (("zoo", "s_a"), ("tsm", "s_b"))
L23 = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LINKUSDT", "LTCUSDT", "BCHUSDT", "AVAXUSDT", "DOTUSDT", "BNBUSDT", "TRXUSDT", "NEARUSDT", "ATOMUSDT", "ETCUSDT", "FILUSDT", "UNIUSDT", "AAVEUSDT", "XLMUSDT", "SUIUSDT", "ENAUSDT", "HYPEUSDT"]
N_RND = 200


@dataclass
class Market:
    syms: list
    tsm_syms: set
    a: dict                       # sym -> arrays (c4h panel)
    grid: np.ndarray              # sorted union of close times
    at: dict                      # sym -> {cts: bar index}
    dret: pd.DataFrame            # daily log returns (index = day number), columns = syms
    dturn: pd.DataFrame           # daily turnover
    corr_cache: dict = field(default_factory=dict)


def market(syms, tsm_syms) -> Market:
    a = DT.load_insts("c4h", syms)
    syms = [s for s in syms if s in a]
    grid = np.unique(np.concatenate([a[s]["cts"] for s in syms]))
    at = {s: {int(c): i for i, c in enumerate(a[s]["cts"])} for s in syms}
    dr, dt = {}, {}
    for s in syms:
        x = a[s]
        m = x["cts"] % C.DAY == 0
        d = x["cts"][m] // C.DAY - 1                       # the day that just completed at this 00:00 close
        cl = pd.Series(np.log(x["c"][m]), index=d)
        dr[s] = cl.diff()
        day = (x["cts"] - 1) // C.DAY
        dt[s] = pd.Series(x["turnover"]).groupby(day).sum()
    return Market(syms, set(tsm_syms), a, grid, at, pd.DataFrame(dr).sort_index(), pd.DataFrame(dt).sort_index())


def corr_at(M: Market, last_day: int, win: int) -> pd.DataFrame:
    k = (last_day, win)
    if k not in M.corr_cache:
        sl = M.dret.loc[last_day - win + 1: last_day]
        M.corr_cache[k] = sl.corr(min_periods=max(20, int(win * 0.66)))
    return M.corr_cache[k]


def liq_at(M: Market, sym: str, prev_day: int, win: int) -> float:
    s = M.dturn[sym].loc[prev_day - win + 1: prev_day]
    return float(s.median()) if s.notna().sum() >= max(3, win // 2) else -1.0


def order(rule: str, cands: list, M: Market, g: int, held: list, rng, win: int, free: int) -> list:
    """Greedy pick of up to `free` candidates (one per symbol). cands: (fc_rank, sleeve, sym, s, sigma)."""
    picks, used = [], set()
    pool = list(cands)
    if rule == "FC":
        seq = sorted(pool, key=lambda c: c[0])
    elif rule == "SIG":
        seq = sorted(pool, key=lambda c: (-abs(c[3]), c[0]))
    elif rule == "LIQ":
        pd_ = int(g // C.DAY) - 1
        seq = sorted(pool, key=lambda c: (-liq_at(M, c[2], pd_, win), c[0]))
    elif rule == "RND":
        seq = [pool[i] for i in rng.permutation(len(pool))]
    elif rule == "CORR":
        last = int(g // C.DAY) - 1
        cm = corr_at(M, last, win)
        h = list(held)
        while pool and len(picks) < free:
            if not h:
                pool.sort(key=lambda c: (-abs(c[3]), c[0]))
                best = pool[0]
            else:
                def score(c):
                    sc = 1 if c[3] > 0 else -1
                    vals = []
                    for hs, hside in h:
                        v = cm.at[c[2], hs] if (c[2] in cm.index and hs in cm.columns) else np.nan
                        vals.append(sc * hside * v if np.isfinite(v) else 0.0)
                    return (float(np.mean(vals)), c[0])
                best = min(pool, key=score)
            picks.append(best)
            h.append((best[2], 1 if best[3] > 0 else -1))
            pool = [c for c in pool if c[2] != best[2]]
        return picks
    else:
        raise ValueError(rule)
    for c in seq:
        if c[2] in used:
            continue
        picks.append(c)
        used.add(c[2])
        if len(picks) >= free:
            break
    return picks


def simulate(M: Market, K: int, rule: str, *, seed: int = C.SEED, win: int | None = None) -> dict:
    win = win or (60 if rule == "CORR" else 30)
    rng = np.random.default_rng(seed)
    a = M.a
    pos: dict = {}                       # sym -> dict(sleeve, key, side, ei, entry, stop, di)
    pend_exit: set = set()
    pend_ent: dict = {}                  # sym -> (sleeve, key, side, sigma, di)
    armed = {(sl, s): (True, 0) for s in M.syms for sl, _ in SLEEVES}
    trades = {s: [] for s in M.syms}
    keys = {s: {sl: k for sl, k in SLEEVES} for s in M.syms}
    fc_rank = {}
    for i, s in enumerate(M.syms):
        for j, (sl, _) in enumerate(SLEEVES):
            fc_rank[(sl, s)] = i * 2 + j
    idle_is = idle_ho = 0.0
    n_is = n_ho = 0
    cont = {"is": 0, "ho": 0, "closes_is": 0, "closes_ho": 0}
    entries = []
    for g in M.grid.tolist():
        bars = {s: M.at[s].get(g) for s in M.syms}
        # bar open / intrabar
        for s, t in bars.items():
            if t is None:
                continue
            x = a[s]
            if s in pend_exit and s in pos:
                p = pos.pop(s)
                trades[s].append(C.Trade(p["side"], p["ei"], t, p["entry"], p["stop"], float(x["o"][t]), "signal", p["di"]))
                pend_exit.discard(s)
            if s in pend_ent:
                sl, key, side, sg, di = pend_ent.pop(s)
                e = float(x["o"][t])
                pos[s] = {"sleeve": sl, "key": key, "side": side, "ei": t, "entry": e, "stop": e * math.exp(-side * C.STOP_K * sg), "di": di}
            if s in pos:
                p = pos[s]
                side, stp = p["side"], p["stop"]
                if (side > 0 and x["l"][t] <= stp) or (side < 0 and x["h"][t] >= stp):
                    gap = t > p["ei"] and ((side > 0 and x["o"][t] < stp) or (side < 0 and x["o"][t] > stp))
                    trades[s].append(C.Trade(side, p["ei"], t, p["entry"], stp, float(x["o"][t]) if gap else stp, "stop", p["di"]))
                    armed[(p["sleeve"], s)] = (False, side)
                    del pos[s]
        # close decisions
        for s, t in bars.items():
            if t is None:
                continue
            x = a[s]
            if s in pos and s not in pend_exit:
                p = pos[s]
                if x[p["key"]][t] * p["side"] <= 0:
                    pend_exit.add(s)
            for sl, key in SLEEVES:
                ok, ss = armed[(sl, s)]
                if not ok and x[key][t] * ss <= 0:
                    armed[(sl, s)] = (True, 0)
        cands = []
        for s, t in bars.items():
            if t is None or s in pos or s in pend_ent or t < LB6 or t >= len(a[s]["cts"]) - 1:
                continue
            x = a[s]
            sg = x["sigma"][t]
            if not (np.isfinite(sg) and sg > 0):
                continue
            for sl, key in SLEEVES:
                if sl == "tsm" and s not in M.tsm_syms:
                    continue
                v = x[key][t]
                if armed[(sl, s)][0] and abs(v) >= C.THETA:
                    cands.append((fc_rank[(sl, s)], sl, s, float(v), float(sg)))
        occupied = len(pos) - len(pend_exit) + len(pend_ent)
        free = K - occupied
        day = (g - 1) // C.DAY
        segk = "is" if C.IS0 <= day < C.CUT else ("ho" if C.CUT <= day <= C.END else None)
        if segk:
            cont[f"closes_{segk}"] += 1
            if len({c[2] for c in cands}) > max(free, 0):
                cont[segk] += 1
        if cands and free > 0:
            held = [(hs, p["side"]) for hs, p in pos.items() if hs not in pend_exit] + [(hs, v[2]) for hs, v in pend_ent.items()]
            for c in order(rule, cands, M, g, held, rng, win, free):
                side = 1 if c[3] > 0 else -1
                pend_ent[c[2]] = (c[1], keys[c[2]][c[1]], side, c[4], M.at[c[2]][g])
                entries.append((day, c[2], c[1]))
        occ = len(pos) - len(pend_exit) + len(pend_ent)
        if segk == "is":
            idle_is += (K - occ) / K
            n_is += 1
        elif segk == "ho":
            idle_ho += (K - occ) / K
            n_ho += 1
    for s, p in pos.items():
        trades[s].append(C.Trade(p["side"], p["ei"], len(a[s]["cts"]) - 1, p["entry"], p["stop"], float("nan"), "open", p["di"]))
    book = np.zeros(C.ND)
    rows: list = []
    for s in M.syms:
        if trades[s]:
            C.trade_pnl(DT.inst(s, a[s]), trades[s], 1.0 / K, book, rows=rows, tag=f"{rule}{K}")
    df = C.trades_df(rows)
    out = {"book": book, "rows": rows, "idle_IS": idle_is / max(n_is, 1), "idle_HO": idle_ho / max(n_ho, 1),
           "contention_IS": cont["is"] / max(cont["closes_is"], 1), "contention_HO": cont["ho"] / max(cont["closes_ho"], 1)}
    yrs_is = (C.CUT - C.IS0) / 365.25
    yrs_ho = (C.END - C.CUT + 1) / 365.25
    e = np.array([x[0] for x in entries]) if entries else np.zeros(0)
    out["entries_per_year_IS"] = float(((e >= C.IS0) & (e < C.CUT)).sum() / yrs_is)
    out["entries_per_year_HO"] = float(((e >= C.CUT) & (e <= C.END)).sum() / yrs_ho)
    di = df.filter((pl.col("exit_day") < C.CUT) & (pl.col("entry_day") >= C.IS0)) if df.height else df
    dh = df.filter(pl.col("entry_day") >= C.CUT) if df.height else df
    out["mean_R_IS"] = float(di["R"].mean()) if di.height else float("nan")
    out["mean_R_HO"] = float(dh["R"].mean()) if dh.height else float("nan")
    out["n_IS"], out["n_HO"] = di.height, dh.height
    out["R_per_slot_year_IS"] = float(di["R"].sum() / (K * yrs_is)) if di.height else 0.0
    out["R_per_slot_year_HO"] = float(dh["R"].sum() / (K * yrs_ho)) if dh.height else 0.0
    out["share_tsm_IS"] = float(np.mean([x[2] == "tsm" for x in entries if C.IS0 <= x[0] < C.CUT])) if entries else float("nan")
    return out


def stats_of(sim: dict) -> dict:
    return {k: v for k, v in sim.items() if k not in ("book", "rows")} | {"summary": C.summ(sim["book"])}


def unconstrained_coin_streams(M: Market) -> dict[str, np.ndarray]:
    """Per-coin spec A, no slots (weight 1): the reconciliation streams vs BOOKX XTA|C / WS16."""
    out = {}
    for s in M.syms:
        x = M.a[s]
        trs = C.walk(x["o"], x["h"], x["l"], x["s_a"], x["sigma"], np.arange(len(x["cts"])) >= LB6)
        b = np.zeros(C.ND)
        C.trade_pnl(DT.inst(s, x), trs, 1.0, b)
        out[s] = b
    return out


def run() -> dict:
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    M = market(list(C.DESK10), C.SESSION8)
    sims = {}
    for K in (1, 2, 3):
        for rule in ("FC", "SIG"):
            sims[f"{rule}{K}"] = simulate(M, K, rule)
    for rule in ("CORR", "LIQ"):
        sims[f"{rule}3"] = simulate(M, 3, rule)
    sims["CORR3_w30"] = simulate(M, 3, "CORR", win=30)
    sims["CORR3_w120"] = simulate(M, 3, "CORR", win=120)
    sims["LIQ3_w7"] = simulate(M, 3, "LIQ", win=7)
    sims["LIQ3_w90"] = simulate(M, 3, "LIQ", win=90)
    sims["UNC10"] = simulate(M, 10, "FC")
    rnd_is, rnd_ho, _rnd_books = [], [], []
    for i in range(N_RND):
        r = simulate(M, 3, "RND", seed=C.SEED + i)
        rnd_is.append(C.sharpe_seg(r["book"], C.IS0, C.CUT - 1))
        rnd_ho.append(C.sharpe_seg(r["book"], C.CUT, C.END))
        if i % 25 == 0:
            print("rnd", i, flush=True)
    rnd_is, rnd_ho = np.array(rnd_is), np.array(rnd_ho)
    res["RND3"] = {"mean_IS": float(rnd_is.mean()), "p15_IS": float(np.quantile(rnd_is, 0.15)), "p85_IS": float(np.quantile(rnd_is, 0.85)),
                   "mean_HO": float(rnd_ho.mean()), "sd_IS": float(rnd_is.std(ddof=1))}
    pct = lambda k: float(np.mean(rnd_is <= C.sharpe_seg(sims[k]["book"], C.IS0, C.CUT - 1)))
    res["rnd_percentile_IS"] = {k: pct(k) for k in ("FC3", "SIG3", "CORR3", "LIQ3")}
    cmp = lambda x, y: C.compare(sims[x]["book"], sims[y]["book"])
    res["H5"] = cmp("SIG3", "FC3")
    res["H5b"] = cmp("CORR3", "FC3")
    res["H5c"] = cmp("LIQ3", "FC3")
    res["H9"] = cmp("FC3", "FC1")
    res["K_extra"] = {k: {s: {"alt": c[s]["alt"].get("sharpe"), "base": c[s]["base"].get("sharpe"), "diff": c[s]["diff"]["diff"], "p_le0": c[s]["diff"]["p_le0"]}
                          for s in ("llm_in_sample", "clean_holdout")}
                      for k, c in (("FC2_vs_FC1", cmp("FC2", "FC1")), ("FC3_vs_FC2", cmp("FC3", "FC2")), ("SIG3_vs_SIG1", cmp("SIG3", "SIG1")),
                                   ("SIG2_vs_SIG1", cmp("SIG2", "SIG1")), ("UNC10_vs_FC3", cmp("UNC10", "FC3")),
                                   ("CORR3_w30_vs_FC3", cmp("CORR3_w30", "FC3")), ("CORR3_w120_vs_FC3", cmp("CORR3_w120", "FC3")),
                                   ("LIQ3_w7_vs_FC3", cmp("LIQ3_w7", "FC3")), ("LIQ3_w90_vs_FC3", cmp("LIQ3_w90", "FC3")))}
    for hid, key, alt in (("H5", "H5", "SIG3"), ("H5b", "H5b", "CORR3"), ("H5c", "H5c", "LIQ3")):
        v = dict(res[key]["verdict"])
        if v["verdict"] == "supports" and not res["rnd_percentile_IS"][alt] > 0.85:
            v["verdict"] = "inconclusive"
            v["note"] = "RND gate failed"
        res[f"{hid}_verdict"] = v
    res["sims"] = {k: stats_of(v) for k, v in sims.items()}
    # DSR across the Q2 variants
    srs = np.array([C.sharpe_seg(v["book"], C.IS0, C.CUT - 1) for v in sims.values()])
    vv = float(np.nanvar(srs, ddof=1))
    res["DSR"] = {k: C.dsr(C.sharpe_seg(sims[k]["book"], C.IS0, C.CUT - 1), C.CUT - C.IS0, vv, C.N_TRIALS) for k in ("FC3", "SIG3", "CORR3", "LIQ3", "FC1")}
    # L23 information set
    ML = market(L23, C.SESSION8)
    l23 = {f"{r}3": simulate(ML, 3, r) for r in ("FC", "SIG", "CORR", "LIQ")}
    l23["FC1"] = simulate(ML, 1, "FC")
    lr = np.array([C.sharpe_seg(simulate(ML, 3, "RND", seed=C.SEED + i)["book"], C.IS0, C.CUT - 1) for i in range(50)])
    res["L23"] = {"sims": {k: stats_of(v) for k, v in l23.items()}, "SIG3_vs_FC3": C.compare(l23["SIG3"]["book"], l23["FC3"]["book"]),
                  "CORR3_vs_FC3": C.compare(l23["CORR3"]["book"], l23["FC3"]["book"]), "FC3_vs_FC1": C.compare(l23["FC3"]["book"], l23["FC1"]["book"]),
                  "RND3_mean_IS": float(lr.mean()), "RND3_p85_IS": float(np.quantile(lr, 0.85))}
    unc = unconstrained_coin_streams(M)
    np.savez_compressed(C.OUT / "books_q2.npz", days=np.arange(C.D0, C.END + 1), **{k: v["book"] for k, v in sims.items()},
                        **{f"unc_{s}": b for s, b in unc.items()})
    C.trades_df([r for v in sims.values() for r in v["rows"]]).write_parquet(C.OUT / "trades_q2.parquet")
    (C.OUT / "q2.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    show = {"RND3": r["RND3"], "pct": r["rnd_percentile_IS"]}
    for h in ("H5", "H5b", "H5c", "H9"):
        show[h] = {s: (r[h][s]["alt"].get("sharpe"), r[h][s]["base"].get("sharpe"), r[h][s]["diff"]["diff"], r[h][s]["diff"]["p_le0"]) for s in ("llm_in_sample", "clean_holdout")}
        show[h + "_v"] = r.get(h + "_verdict", r[h]["verdict"])
    show["sims"] = {k: (v["summary"]["llm_in_sample"].get("sharpe"), v["summary"]["clean_holdout"].get("sharpe"), v["idle_IS"], v["contention_IS"], v["entries_per_year_IS"],
                        v["mean_R_IS"]) for k, v in r["sims"].items()}
    print(json.dumps(show, indent=1, default=float))
