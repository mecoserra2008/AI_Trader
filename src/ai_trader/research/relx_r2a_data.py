"""RELX-R2a data: per-bar-size panels of universe C (TRX / TRB) plus OI, funding, ls_ratio and flow_1m caches
(block RELX-R2a, registered c2fbbe6; operational clarifications in research/hypotheses.yaml).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.relx_r2a_data aux          -> oi / funding / ls caches
    ... bars 1h | 5m | 15m | 1m                                                         -> data/research/relx_r2a/bars_<tf>.parquet
    ... flow                                                                            -> flow_1m HO close / mid cache

Every bars_<tf> row: sym, ts (bar open, ms), open, high, low, close, turnover, member (universe C), tier (PIT DCX code on the
bar's UTC day, 0 = none), r (ln C_t / C_t-1, consecutive bars only, NaN otherwise), sig (sqrt EWMA(0.94) of r^2 over bars <= t,
30-bar warm-up). r and sig are computed on the full series of the symbol BEFORE the member filter (no warm-up restarts).
4h / 1d come from the TRX C bars as they are (same columns added). Never SPY / SPYUSDT.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.signal import lfilter

from ai_trader.research import altwk_data as A
from ai_trader.research import trx_data as D

ROOT = D.ROOT
OUT = ROOT / "data" / "research" / "relx_r2a"
AS_OF_MS = D.AS_OF_MS
CUTOFF_MS = D.CUTOFF_MS
PIT_MS = D.PIT_MS
START_MS = D.START_MS
HOUR, DAY = D.HOUR, D.DAY
TF_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": HOUR, "4h": 4 * HOUR, "1d": DAY}
LAM = 0.94
WARM = 30
VOLTF_BARS = ROOT / "data" / "research" / "voltf" / "bars"
DCX_RAW = ROOT / "data" / "research" / "dcx" / "raw"
V5_START = 1640995200000          # 2022-01-01: VOLTF 5m starts here (no 5m / 15m bars for 2021)
FLOW_LO = 1794009600000           # 2026-11-07 00:00 UTC


def refuse_spy(syms) -> list[str]:
    return D.refuse_spy(syms)


def segment(ts) -> np.ndarray:
    return D.segment(ts)


# ------------------------------------------------------------------ pure helpers (tested)


def log_ret(ts: np.ndarray, close: np.ndarray, step: int) -> np.ndarray:
    """r_t = ln(C_t / C_t-1) when bar t-1 is exactly one step earlier, else NaN."""
    r = np.full(len(close), np.nan)
    if len(close) > 1:
        ok = (np.diff(ts) == step) & (close[1:] > 0) & (close[:-1] > 0)
        r[1:] = np.where(ok, np.log(np.where(ok, close[1:], 1.0) / np.where(ok, close[:-1], 1.0)), np.nan)
    return r


def ewma_sig(r: np.ndarray, lam: float = LAM, warm: int = WARM) -> np.ndarray:
    """sigma_t = sqrt(EWMA of r^2 over bars <= t), started from the mean of the first `warm` finite r^2; NaN during warm-up.
    Missing r^2 are replaced by the current EWMA level (no update)."""
    x = r * r
    fin = np.flatnonzero(np.isfinite(x))
    out = np.full(len(r), np.nan)
    if len(fin) < warm + 1:
        return out
    v0 = float(np.mean(x[fin[:warm]]))
    start = fin[warm - 1] + 1
    seg = x[start:]
    if np.isnan(seg).any():                       # rare: hold the level through holes (sequential only where needed)
        v = np.empty(len(seg))
        s = v0
        for i, xi in enumerate(seg):
            if np.isfinite(xi):
                s = lam * s + (1 - lam) * xi
            v[i] = s
    else:
        v, _ = lfilter([1 - lam], [1, -lam], seg, zi=[lam * v0])
    out[start:] = np.sqrt(v)
    return out


def trailing_rank(x: np.ndarray, w: int, min_n: int = 10) -> np.ndarray:
    """rank_t = share of x[t-w+1 .. t] (finite) that are <= x_t, on a regular grid; NaN if fewer than min_n finite values."""
    n = len(x)
    out = np.full(n, np.nan)
    if n == 0:
        return out
    xp = np.r_[np.full(w - 1, np.nan), x]
    chunk = max(1, 4_000_000 // w)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        win = np.lib.stride_tricks.sliding_window_view(xp[a:b + w - 1], w)
        cur = x[a:b, None]
        fin = np.isfinite(win)
        cnt = fin.sum(1)
        le = (fin & (win <= cur)).sum(1)
        ok = (cnt >= min_n) & np.isfinite(x[a:b])
        out[a:b] = np.where(ok, le / np.maximum(cnt, 1), np.nan)
    return out


def asof(known: np.ndarray, vals: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Value of the last row with known <= t (known ascending); NaN if none."""
    j = np.searchsorted(known, t, side="right") - 1
    return np.where(j >= 0, vals[np.maximum(j, 0)], np.nan)


def tier_codes():
    z = np.load(ROOT / "data" / "research" / "dcx" / "tiers.npz")
    return [str(s) for s in z["symbols"]], z["codes"], int(z["day0_ms"])


def tier_of(sym: str, ts: np.ndarray, tiers=None) -> np.ndarray:
    names, codes, d0 = tiers or tier_codes()
    out = np.zeros(len(ts), dtype=np.int8)
    if sym in names:
        row = codes[names.index(sym)]
        day = (ts - d0) // DAY
        ok = (day >= 0) & (day < len(row))
        out[ok] = row[day[ok]]
    return out


def member_c(sym: str, ts: np.ndarray, tier: np.ndarray) -> np.ndarray:
    """Universe C: majors 2021-01-01 .. 2024-12-31; PIT code 1-3 from 2025-01-01 (trx_data.build_c)."""
    pit = (tier >= 1) & (tier <= 3)
    return np.where(ts < PIT_MS, (sym in D.MAJORS) & (ts >= START_MS), pit & (ts >= PIT_MS))


def add_rs(fr: pl.DataFrame, step: int) -> pl.DataFrame:
    ts = fr["ts"].to_numpy().astype(np.int64)
    r = log_ret(ts, fr["close"].to_numpy().astype(float), step)
    return fr.with_columns(pl.Series("r", r), pl.Series("sig", ewma_sig(r)))


# ------------------------------------------------------------------ aux caches (OI, funding, ls_ratio)


def _lake_q(sql: str) -> pl.DataFrame:
    return pl.from_arrow(D.con().sql(sql).arrow())


def build_aux() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    lake = (ROOT / "data" / "lake").as_posix()
    maj = ",".join(f"'{s}'" for s in D.MAJORS)
    oi = _lake_q(f"select symbol sym, epoch_ms(event_ts) ev, epoch_ms(known_ts) kn, open_interest oi from read_parquet("
                 f"'{lake}/open_interest/venue=bybit/interval=4h/*/*.parquet', hive_partitioning=1, union_by_name=1) where "
                 f"symbol in ({maj}) and epoch_ms(known_ts) <= {AS_OF_MS}")
    oi.unique(["sym", "ev"], keep="last").sort("sym", "ev").write_parquet(OUT / "oi_lake.parquet")
    ls = _lake_q(f"select symbol sym, epoch_ms(event_ts) ev, epoch_ms(known_ts) kn, buy_ratio from read_parquet("
                 f"'{lake}/ls_ratio/venue=bybit/period=4h/*/*.parquet', hive_partitioning=1, union_by_name=1) where "
                 f"symbol in ({maj}) and epoch_ms(known_ts) <= {AS_OF_MS}")
    ls.unique(["sym", "ev"], keep="last").sort("sym", "ev").write_parquet(OUT / "ls_lake.parquet")
    fu = _lake_q(f"select symbol sym, epoch_ms(event_ts) ev, epoch_ms(known_ts) kn, rate from read_parquet("
                 f"'{lake}/funding/**/*.parquet', hive_partitioning=1, union_by_name=1) where symbol in ({maj}) and "
                 f"epoch_ms(known_ts) <= {AS_OF_MS}")
    fu.unique(["sym", "ev"], keep="last").sort("sym", "ev").write_parquet(OUT / "funding_lake.parquet")
    info = {"oi_rows": oi.height, "ls_rows": ls.height, "fund_rows": fu.height}
    print(json.dumps(info))
    return info


_AUX: dict = {}


def _aux(name: str) -> pl.DataFrame:
    if name not in _AUX:
        _AUX[name] = pl.read_parquet(OUT / f"{name}.parquet")
    return _AUX[name]


def oi_series(sym: str) -> tuple[np.ndarray, np.ndarray]:
    """(known_ms, oi) ascending in known time: lake 4h OI for the majors, ALTWK raw/oi (known = ts + 4h) otherwise and after
    the lake's last row."""
    kn, v = np.zeros(0, np.int64), np.zeros(0)
    if sym in D.MAJORS:
        d = _aux("oi_lake").filter(pl.col("sym") == sym).sort("ev")
        kn, v = d["kn"].to_numpy().astype(np.int64), d["oi"].to_numpy().astype(float)
    p = A.RAW / "oi" / f"{sym}.parquet"
    if p.exists():
        a = pl.read_parquet(p).sort("ts")
        akn = a["ts"].to_numpy().astype(np.int64) + 4 * HOUR
        av = a["oi"].to_numpy().astype(float)
        keep = akn > (kn.max() if len(kn) else -1)
        kn, v = np.r_[kn, akn[keep]], np.r_[v, av[keep]]
    v = np.where(v > 0, v, np.nan)
    o = np.argsort(kn, kind="stable")
    return kn[o], v[o]


def funding_series(sym: str) -> tuple[np.ndarray, np.ndarray]:
    """(settlement / known ms, rate): lake for the majors, ALTWK raw/funding otherwise and after the lake's last row."""
    kn, v = np.zeros(0, np.int64), np.zeros(0)
    if sym in D.MAJORS:
        d = _aux("funding_lake").filter(pl.col("sym") == sym).sort("kn")
        kn, v = d["kn"].to_numpy().astype(np.int64), d["rate"].to_numpy().astype(float)
    p = A.RAW / "funding" / f"{sym}.parquet"
    if p.exists():
        a = pl.read_parquet(p).sort("ts")
        akn, av = a["ts"].to_numpy().astype(np.int64), a["rate"].to_numpy().astype(float)
        keep = akn > (kn.max() if len(kn) else -1)
        kn, v = np.r_[kn, akn[keep]], np.r_[v, av[keep]]
    o = np.argsort(kn, kind="stable")
    return kn[o], v[o]


def ls_series(sym: str) -> tuple[np.ndarray, np.ndarray]:
    d = _aux("ls_lake").filter(pl.col("sym") == sym).sort("kn")
    return d["kn"].to_numpy().astype(np.int64), d["buy_ratio"].to_numpy().astype(float)


def oi_features(sym: str, cts: np.ndarray) -> dict[str, np.ndarray]:
    """At bar closes cts: last known OI, dlogOI (last two known values), dlogOI_24h (six values back)."""
    kn, v = oi_series(sym)
    if len(kn) < 8:
        nan = np.full(len(cts), np.nan)
        return {"oi": nan, "dloi": nan, "dloi24": nan}
    lo = np.log(v)
    d1 = np.r_[np.nan, np.diff(lo)]
    d6 = np.r_[np.full(6, np.nan), lo[6:] - lo[:-6]]
    return {"oi": asof(kn, v, cts), "dloi": asof(kn, d1, cts), "dloi24": asof(kn, d6, cts)}


def funding_pct(sym: str, cts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(last settled rate, its rank among the settlements of the trailing 90 days incl. current) at cts."""
    kn, v = funding_series(sym)
    if len(kn) < 12:
        nan = np.full(len(cts), np.nan)
        return nan, nan
    rk = np.full(len(v), np.nan)
    lo = 0
    for i in range(len(v)):
        while kn[lo] <= kn[i] - 90 * DAY:
            lo += 1
        w = v[lo:i + 1]
        if len(w) >= 10:
            rk[i] = float((w <= v[i]).mean())
    return asof(kn, v, cts), asof(kn, rk, cts)


# ------------------------------------------------------------------ bars


def c_syms() -> list[str]:
    syms, _, _, _ = D.c_symbols()
    return syms


def _write_stream(path: Path, frames) -> dict:
    import pyarrow.parquet as pq

    w, n, nm, syms = None, 0, 0, 0
    for fr in frames:
        if fr is None or fr.height == 0:
            continue
        refuse_spy([fr["sym"][0]])
        t = fr.with_columns(pl.col("sym").cast(pl.Utf8)).to_arrow()
        if w is None:
            w = pq.ParquetWriter(path, t.schema, compression="zstd")
        w.write_table(t)
        n += fr.height
        nm += int(fr["member"].sum())
        syms += 1
    if w is not None:
        w.close()
    return {"rows": n, "member_rows": nm, "symbols": syms}


BAR_COLS = ["sym", "ts", "open", "high", "low", "close", "turnover", "member", "tier", "r", "sig"]


def _finish(sym: str, b: pl.DataFrame, step: int, tiers, keep_member_only: bool) -> pl.DataFrame | None:
    b = b.filter(pl.col("ts") + step <= AS_OF_MS).unique("ts", keep="last").sort("ts")
    if b.height < 50:
        return None
    ts = b["ts"].to_numpy().astype(np.int64)
    tier = tier_of(sym, ts, tiers)
    mem = member_c(sym, ts, tier)
    b = add_rs(b.with_columns(pl.Series("member", mem), pl.Series("tier", tier)), step)
    if keep_member_only:
        b = b.filter(pl.col("member"))
    return b.with_columns(pl.lit(sym).alias("sym")).select(BAR_COLS).with_columns(
        [pl.col(c).cast(pl.Float32) for c in ("r", "sig")])


def build_1h() -> dict:
    """trx_data.build_c logic at 1h: lake 1h for the majors, complete 1h aggregates of ALTWK 15m otherwise."""
    tiers = tier_codes()

    def frames():
        for s in c_syms():
            if s in D.MAJORS:
                q = (f"select epoch_ms(event_ts) ts, epoch_ms(close_ts) cts, open, high, low, close, turnover from read_parquet("
                     f"'{(ROOT / 'data/lake/bars/venue=bybit/price_type=last').as_posix()}/freq=1h/*/*.parquet', hive_partitioning=1, "
                     f"union_by_name=1) where symbol = '{s}' and epoch_ms(close_ts) <= {AS_OF_MS} and epoch_ms(known_ts) <= {AS_OF_MS}")
                b = pl.from_arrow(D.con().sql(q).arrow()).filter((pl.col("cts") - pl.col("ts")) == HOUR).drop("cts")
            else:
                p = A.RAW / "k15" / f"{s}.parquet"
                if not p.exists():
                    continue
                k = pl.read_parquet(p).select("ts", "open", "high", "low", "close", "turnover").filter(pl.col("ts") + 900_000 <= AS_OF_MS)
                b = D.agg_fixed(k, HOUR, 900_000)
            yield _finish(s, b.with_columns(pl.col("turnover").cast(pl.Float64)), HOUR, tiers, False)

    return _write_stream(OUT / "bars_1h.parquet", frames())


def _k5(sym: str) -> pl.DataFrame:
    """5m bars: VOLTF 5m (majors, 2022-01-01 .. 2024-12-31) then DCX k5 from 2025-01-01."""
    parts = []
    if sym in D.MAJORS:
        p = VOLTF_BARS / f"{sym}_5m.parquet"
        if p.exists():
            v = pl.read_parquet(p).select(pl.col("event_ts").dt.epoch("ms").alias("ts"), "open", "high", "low", "close",
                                          pl.lit(None, dtype=pl.Float64).alias("turnover"))      # VOLTF 5m has no turnover
            parts.append(v.filter((pl.col("ts") >= V5_START) & (pl.col("ts") < PIT_MS)))
    p = DCX_RAW / "k5" / f"{sym}.parquet"
    if p.exists():
        k = pl.read_parquet(p).select("ts", "open", "high", "low", "close", "turnover")
        parts.append(k.filter(pl.col("ts") >= (PIT_MS if parts else 0)))
    if not parts:
        return pl.DataFrame()
    return pl.concat([x.with_columns([pl.col(c).cast(pl.Float64) for c in ("open", "high", "low", "close", "turnover")])
                      for x in parts]).unique("ts", keep="last").sort("ts")


def build_5m_15m() -> dict:
    tiers = tier_codes()
    out = {}
    for tf in ("5m", "15m"):
        step = TF_MS[tf]

        def frames(step=step, tf=tf):
            for s in c_syms():
                k = _k5(s)
                if k.height == 0:
                    continue
                b = k if tf == "5m" else D.agg_fixed(k, step, 300_000)
                yield _finish(s, b, step, tiers, True)

        out[tf] = _write_stream(OUT / f"bars_{tf}.parquet", frames())
        print(tf, out[tf], flush=True)
    return out


def build_1m() -> dict:
    tiers = tier_codes()

    def frames():
        for s in ("BTCUSDT", "ETHUSDT"):
            k = pl.read_parquet(DCX_RAW / "k1" / f"{s}.parquet").select("ts", "open", "high", "low", "close", "turnover")
            yield _finish(s, k, 60_000, tiers, True)

    return _write_stream(OUT / "bars_1m.parquet", frames())


def build_flow() -> dict:
    """HO 1m close and mid from lake flow_1m (2026-11-07 .. AS_OF) for symbols that are PIT T1-T3 on the day."""
    names, codes, d0 = tier_codes()
    ever = [s for i, s in enumerate(names) if ((codes[i] >= 1) & (codes[i] <= 3)).any() and "SPY" not in s]
    tiers = (names, codes, d0)
    parts = []
    src = (ROOT / "data/lake/flow_1m").as_posix()
    present = set(_lake_q(f"select distinct symbol sym from read_parquet('{src}/venue=bybit/category=linear/*/*.parquet', "
                          f"hive_partitioning=1, union_by_name=1)")["sym"].to_list())
    ever = [s for s in ever if s in present]
    groups = []
    for c0 in range(0, len(ever), 15):
        lst = ",".join(f"'{s}'" for s in ever[c0:c0 + 15])
        q = (f"select symbol sym, epoch_ms(event_ts) ts, close, mid from read_parquet('{src}/venue=bybit/category=linear/*/*.parquet', "
             f"hive_partitioning=1, union_by_name=1) where symbol in ({lst}) and epoch_ms(event_ts) + 60000 <= {AS_OF_MS}")
        d = _lake_q(q).unique(["sym", "ts"], keep="last").sort("sym", "ts")
        groups.extend(d.group_by("sym", maintain_order=True))
    for (s,), g in groups:
        ts = g["ts"].to_numpy().astype(np.int64)
        tier = tier_of(s, ts, tiers)
        mem = (tier >= 1) & (tier <= 3)
        rc = log_ret(ts, g["close"].to_numpy().astype(float), 60_000)
        mid = g["mid"].to_numpy().astype(float)
        rm = log_ret(ts, np.nan_to_num(mid, nan=-1.0), 60_000)
        parts.append(pl.DataFrame({"sym": s, "ts": ts, "close": g["close"], "mid": g["mid"], "r": rc, "r_mid": rm, "tier": tier,
                                   "member": mem}))
    f = pl.concat(parts)
    f.write_parquet(OUT / "flow_1m.parquet", compression="zstd")
    info = {"rows": f.height, "symbols": f["sym"].n_unique(), "member_rows": int(f["member"].sum())}
    print(json.dumps(info))
    return info


def load(tf: str, columns: list[str] | None = None, member_only: bool = True) -> pl.DataFrame:
    """bars of one size; 4h / 1d from the TRX C bars with tier / r / sig added."""
    if tf in ("4h", "1d"):
        p = OUT / f"bars_{tf}.parquet"
        if not p.exists():
            tiers = tier_codes()
            parts = []
            for s, g in D.sym_frames(D.BARS / f"C_{tf}.parquet", ["sym", "ts", "open", "high", "low", "close", "turnover", "member"]):
                parts.append(_finish(s, g.drop("sym").with_columns(pl.col("turnover").cast(pl.Float64)), TF_MS[tf], tiers, False))
            pl.concat([x for x in parts if x is not None]).write_parquet(p, compression="zstd")
        d = pl.read_parquet(p, columns=columns)
    else:
        d = pl.read_parquet(OUT / f"bars_{tf}.parquet", columns=columns)
    if member_only and (columns is None or "member" in columns):
        d = d.filter(pl.col("member"))
    return d


def iter_syms(tf: str, columns: list[str] | None = None):
    """Yield (sym, frame) for one bar size, one symbol at a time (bounded memory)."""
    if tf in ("4h", "1d"):
        load(tf, ["sym"], member_only=False)
    yield from D.sym_frames(OUT / f"bars_{tf}.parquet", columns)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["aux", "bars", "flow"])
    ap.add_argument("tf", nargs="?")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "aux":
        build_aux()
    elif a.cmd == "flow":
        build_flow()
    elif a.tf == "1h":
        print(json.dumps(build_1h()))
    elif a.tf in ("5m", "15m"):
        print(json.dumps(build_5m_15m()))
    elif a.tf == "1m":
        print(json.dumps(build_1m()))
    elif a.tf in ("4h", "1d"):
        print(load(a.tf, ["sym", "member"], member_only=False).height)


if __name__ == "__main__":
    main()
