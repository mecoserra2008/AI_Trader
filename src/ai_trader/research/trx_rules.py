"""TRX rules and the bar P&L engine (block TRX, registered 2bddfde).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.trx_rules C 4h   -> data/research/trx/pnl/C_4h.parquet (+ trades)

10 enumerated rules (the draft's "12" is a counting slip, diary 2026-12-20): TSMOM_L (L 20 / 60 / 120), MA(f, s) SMA crossover
((10, 50), (20, 100), (50, 200)), Donchian N (20, 55) with the opposite floor(N/2) exit, ATR channel k (2, 3) = SMA20 +- k ATR20
(Wilder) fresh-close breaks with a 3 ATR20 trailing stop from the best close; EW = mean of the 10. Decisions on closes, executed at
the next open; per bar P&L = lev x ln(O_{j+1}/O_j) - cost |d lev| - lev x funding - |lev| x swap, lev = s / sigma_hat fixed at
entry, re-sized only on a flip, flat or |d s| > 0.2 (evaluate.strategy_pnl policy). Risk units; R = 3 bar sigmas.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import polars as pl

from ai_trader.research import trx_data as D
from ai_trader.research.frame import enrich_bars

RULES = ("tsmom20", "tsmom60", "tsmom120", "ma10_50", "ma20_100", "ma50_200", "don20", "don55", "atr2", "atr3")
CONFIGS = (*RULES, "ew")
WARM = 230
BAND = 0.2
R_SIGMA = 3.0
PNL = D.OUT / "pnl"
TRADE_SCHEMA = {"sym": pl.Utf8, "cfg": pl.Utf8, "entry": pl.Int64, "R": pl.Float64, "R15": pl.Float64, "Rc0": pl.Float64, "bars": pl.Int64}


# ------------------------------------------------------------------ indicators


def sma(x: np.ndarray, n: int) -> np.ndarray:
    c = np.r_[0.0, np.cumsum(x)]
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def roll_max(x: np.ndarray, n: int) -> np.ndarray:
    """max of x[t-n .. t-1] (prior n bars), NaN until available."""
    out = np.full(len(x), np.nan)
    if len(x) > n:
        w = np.lib.stride_tricks.sliding_window_view(x, n).max(axis=1)
        out[n:] = w[:-1]
    return out


def roll_min(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) > n:
        w = np.lib.stride_tricks.sliding_window_view(x, n).min(axis=1)
        out[n:] = w[:-1]
    return out


def wilder(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) < n:
        return out
    v = float(np.mean(x[:n]))
    out[n - 1] = v
    a = 1.0 / n
    for t in range(n, len(x)):
        v = v + a * (x[t] - v)
        out[t] = v
    return out


def true_range(h: np.ndarray, lo: np.ndarray, c: np.ndarray) -> np.ndarray:
    pc = np.r_[c[0], c[:-1]]
    return np.maximum.reduce([h - lo, np.abs(h - pc), np.abs(lo - pc)])


# ------------------------------------------------------------------ rules


def tsmom(c: np.ndarray, L: int) -> np.ndarray:
    lc = np.log(c)
    out = np.full(len(c), np.nan)
    out[L:] = np.sign(lc[L:] - lc[:-L])
    return out


def ma_cross(c: np.ndarray, f: int, s: int) -> np.ndarray:
    a, b = sma(c, f), sma(c, s)
    return np.where(np.isfinite(a) & np.isfinite(b), np.sign(a - b), np.nan)


def donchian(h: np.ndarray, lo: np.ndarray, c: np.ndarray, N: int) -> np.ndarray:
    M = N // 2
    hn, ln_ = roll_max(h, N), roll_min(lo, N)
    hm, lm = roll_max(h, M), roll_min(lo, M)
    out = np.full(len(c), np.nan)
    pos = 0.0
    for t in range(N, len(c)):
        ct = c[t]
        if pos == 0.0:
            if ct > hn[t]:
                pos = 1.0
            elif ct < ln_[t]:
                pos = -1.0
        elif pos > 0:
            if ct < ln_[t]:
                pos = -1.0
            elif ct < lm[t]:
                pos = 0.0
        else:
            if ct > hn[t]:
                pos = 1.0
            elif ct > hm[t]:
                pos = 0.0
        out[t] = pos
    return out


def atr_channel(h: np.ndarray, lo: np.ndarray, c: np.ndarray, k: float, n: int = 20, trail: float = 3.0) -> np.ndarray:
    atr = wilder(true_range(h, lo, c), n)
    m = sma(c, n)
    up, dn = m + k * atr, m - k * atr
    out = np.full(len(c), np.nan)
    pos, best = 0.0, 0.0
    for t in range(n, len(c)):
        if not np.isfinite(atr[t]) or not np.isfinite(up[t - 1]):
            continue
        ct = c[t]
        fresh_up = ct > up[t] and not (c[t - 1] > up[t - 1])
        fresh_dn = ct < dn[t] and not (c[t - 1] < dn[t - 1])
        if pos > 0:
            best = max(best, ct)
            if fresh_dn:
                pos, best = -1.0, ct
            elif ct < best - trail * atr[t]:
                pos = 0.0
        elif pos < 0:
            best = min(best, ct)
            if fresh_up:
                pos, best = 1.0, ct
            elif ct > best + trail * atr[t]:
                pos = 0.0
        else:
            if fresh_up:
                pos, best = 1.0, ct
            elif fresh_dn:
                pos, best = -1.0, ct
        out[t] = pos
    return out


def signals(o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray) -> dict[str, np.ndarray]:
    s = {"tsmom20": tsmom(c, 20), "tsmom60": tsmom(c, 60), "tsmom120": tsmom(c, 120),
         "ma10_50": ma_cross(c, 10, 50), "ma20_100": ma_cross(c, 20, 100), "ma50_200": ma_cross(c, 50, 200),
         "don20": donchian(h, lo, c, 20), "don55": donchian(h, lo, c, 55), "atr2": atr_channel(h, lo, c, 2.0), "atr3": atr_channel(h, lo, c, 3.0)}
    warm = np.arange(len(c)) >= WARM
    for k, v in list(s.items()):
        s[k] = np.where(warm, np.nan_to_num(v), np.nan)
    s["ew"] = np.mean(np.vstack([s[k] for k in RULES]), axis=0)
    return s


# ------------------------------------------------------------------ engine


def sigma_hat(ts: np.ndarray, o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray) -> np.ndarray:
    f = pl.DataFrame({"event_ts": pl.Series(ts).cast(pl.Datetime("ms")), "open": o, "high": h, "low": lo, "close": c})
    return enrich_bars(f)["sigma_next"].to_numpy()


def lev_path(u: np.ndarray, sig: np.ndarray, band: float = BAND) -> np.ndarray:
    """u[j]: target signal for bar j (decided at the close of j-1); sig[j]: sigma_hat known at that decision."""
    ul, sl = np.nan_to_num(u).tolist(), sig.tolist()
    out = [0.0] * len(ul)
    hs, hl = 0.0, 0.0
    for j, st in enumerate(ul):
        if st == 0.0:
            hs, hl = 0.0, 0.0
        elif hs == 0.0 or (st > 0) != (hs > 0) or abs(st - hs) > band:
            hs = st
            sj = sl[j]
            hl = st / sj if sj > 0 else 0.0          # NaN sigma -> flat
        out[j] = hl
    return np.asarray(out)


def sym_arrays(b: pl.DataFrame) -> dict:
    ts = b["ts"].to_numpy().astype(np.int64)
    o, h, lo, c = (b[k].to_numpy() for k in ("open", "high", "low", "close"))
    gap = b["gap"].to_numpy()
    ret = np.r_[np.log(o[1:] / o[:-1]), np.nan]
    valid = np.r_[~gap[1:], False] & np.isfinite(ret)
    sig = sigma_hat(ts, o, h, lo, c)
    return {"ts": ts, "cts": b["cts"].to_numpy().astype(np.int64), "o": o, "h": h, "lo": lo, "c": c, "ret": np.where(valid, ret, 0.0),
            "sig": sig, "member": b["member"].to_numpy(), "cost": b["cost"].to_numpy(), "cost_c0": b["cost_c0"].to_numpy(),
            "fund": b["fund"].to_numpy(), "swap": b["swap"].to_numpy()}


def run_book(a: dict, s: np.ndarray, gate_member: bool = True) -> dict:
    """Position for bar j = s[j-1] (x member[j]); returns lev and the P&L components per bar."""
    n = len(s)
    u = np.r_[0.0, np.nan_to_num(s[:-1])]
    warm = np.r_[False, np.isfinite(s[:-1])]
    if gate_member:
        u = u * a["member"]
    sig_prev = np.r_[np.nan, a["sig"][:-1]]
    lev = lev_path(u, sig_prev)
    dl = np.abs(np.diff(np.r_[0.0, lev]))
    gross = lev * a["ret"]
    tc = a["cost"] * dl
    tc0 = a["cost_c0"] * dl
    fund = lev * a["fund"]
    swap = np.abs(lev) * a["swap"]
    return {"lev": lev, "gross": gross, "tc": tc, "tc0": tc0, "fund": fund, "swap": swap, "warm": warm,
            "active": warm & (a["member"] if gate_member else np.ones(n, bool))}


def variants(r: dict) -> dict[str, np.ndarray]:
    return {"base": r["gross"] - r["tc"] - r["fund"] - r["swap"],
            "x15": r["gross"] - 1.5 * r["tc"] - r["fund"] - 1.5 * r["swap"],
            "c0": r["gross"] - r["tc0"] - r["fund"] - r["swap"]}


def trades(ts: np.ndarray, lev: np.ndarray, pnl_ex_tc: np.ndarray, cost: np.ndarray) -> list[tuple[int, float, int]]:
    """Maximal constant-sign runs of lev -> (entry bar open ts, net P&L in risk units incl. entry / resize / exit costs, bars).
    pnl_ex_tc = gross - carry per bar; cost = per-unit transaction cost per bar (execution at that bar's open)."""
    sg = np.sign(lev)
    out = []
    n = len(lev)
    i = 0
    while i < n:
        if sg[i] == 0:
            i += 1
            continue
        j = i
        while j + 1 < n and sg[j + 1] == sg[i]:
            j += 1
        prev = lev[i - 1] if i > 0 and sg[i - 1] == 0 else 0.0
        tot = float(pnl_ex_tc[i:j + 1].sum()) - cost[i] * abs(lev[i] - prev)
        if j > i:
            tot -= float(np.sum(cost[i + 1:j + 1] * np.abs(np.diff(lev[i:j + 1]))))
        exit_c = cost[j + 1] if j + 1 < n else cost[j]
        tot -= exit_c * abs(lev[j])
        out.append((int(ts[i]), tot, j - i + 1))
        i = j + 1
    return out


def run_class(cls: str, tf: str) -> dict:
    """Streams one symbol at a time to data/research/trx/pnl/<cls>_<tf>.parquet and <cls>_<tf>_trades.parquet (float32 P&L)."""
    import pyarrow.parquet as pq

    src = D.BARS / f"{cls}_{tf}.parquet"
    PNL.mkdir(parents=True, exist_ok=True)
    w = {"p": None, "t": None}
    n_rows = n_tr = n_sym = 0
    for sym, b in D.sym_frames(src):
        b = b.sort("ts")
        if b.height < WARM + 20:
            continue
        a = sym_arrays(b)
        sg = signals(a["o"], a["h"], a["lo"], a["c"])
        cols = {"sym": sym, "ts": a["ts"], "cts": a["cts"], "member": a["member"]}
        tr = {"cfg": [], "entry": [], "R": [], "R15": [], "Rc0": [], "bars": []}
        for name in CONFIGS:
            r = run_book(a, sg[name])
            v = variants(r)
            cols["active"] = r["active"]
            cols[f"{name}_lev"] = r["lev"].astype(np.float32)
            for k, x in v.items():
                if k == "c0" and cls != "F":
                    continue
                cols[f"{name}_{k}"] = np.where(r["active"], x, 0.0).astype(np.float32)
            carry = r["gross"] - r["fund"] - r["swap"]
            carry15 = r["gross"] - r["fund"] - 1.5 * r["swap"]
            t_base = trades(a["ts"], r["lev"], carry, a["cost"])
            t_15 = trades(a["ts"], r["lev"], carry15, 1.5 * a["cost"])
            t_c0 = trades(a["ts"], r["lev"], carry, a["cost_c0"]) if cls == "F" else t_base
            for (e, p_, nb), (_, p15, _), (_, p0, _) in zip(t_base, t_15, t_c0, strict=True):
                tr["cfg"].append(name)
                tr["entry"].append(e)
                tr["R"].append(p_ / R_SIGMA)
                tr["R15"].append(p15 / R_SIGMA)
                tr["Rc0"].append(p0 / R_SIGMA)
                tr["bars"].append(nb)
        # the symbol's always-on EW book (no membership gate): labels and the strategy-momentum feature
        r = run_book(a, sg["ew"], gate_member=False)
        cols["ewfree_base"] = np.where(r["warm"], variants(r)["base"], np.nan)
        cols["ew_sig"] = sg["ew"].astype(np.float32)          # EW signal at the close of this bar
        cols["sig"] = a["sig"]
        t1 = pl.DataFrame(cols).to_arrow()
        t2 = pl.DataFrame({"sym": [sym] * len(tr["cfg"]), **tr}, schema=TRADE_SCHEMA).to_arrow()
        if w["p"] is None:
            w["p"] = pq.ParquetWriter(PNL / f"{cls}_{tf}.parquet", t1.schema)
            w["t"] = pq.ParquetWriter(PNL / f"{cls}_{tf}_trades.parquet", t2.schema)
        w["p"].write_table(t1)
        if t2.num_rows:
            w["t"].write_table(t2.cast(w["t"].schema))
        n_rows += t1.num_rows
        n_tr += t2.num_rows
        n_sym += 1
    w["p"].close()
    w["t"].close()
    summ = {"cls": cls, "tf": tf, "rows": n_rows, "symbols": n_sym, "trades": n_tr}
    print(json.dumps(summ))
    return summ


def load_pnl(cls: str, tf: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    return pl.read_parquet(PNL / f"{cls}_{tf}.parquet"), pl.read_parquet(PNL / f"{cls}_{tf}_trades.parquet")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cls", choices=["C", "F", "P"])
    ap.add_argument("tf", choices=["4h", "1d"])
    a = ap.parse_args()
    run_class(a.cls, a.tf)


if __name__ == "__main__":
    main()

