"""SPREADMM on the PAIRS shortlist (leveraged-ETF perp vs its underlying): does making the thin leg and taking the deep
leg turn the delayed convergence edge positive net of adverse selection? Exploratory (no SPREADMM id: the family's 8
ids are used; H-PAIRS-9 is the registered forward test of the maker upper bound).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.letf fetch     # archives -> 3 s candles
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.letf run       # the comparison

Data: the lake does not stream CONLUSDT, SOXXUSDT or NVDLUSDT, so BOTH legs of every pair come from Bybit's public
archives (one source, complete days 2026-11-07 .. 2026-12-07): ob200 -> part-book 1 s L1 (bid / ask / sizes at the end
of each second) and the trade tape -> 3 s candles in the flow_3s layout used by the engine (high / low / taker
notional inside [t, t + 3 s), touch and L1 queue at t + 3 s). The zips are deleted after reduction.
Spread: the PAIRS implied-index spread s = log I_A - log I_B with I_X(t) = I_X(c)(1 + (P_X/P_X(c) - 1)/k_X), c = the
last US close (pairs.spread.implied_log_index, on mids), and the geared hedge beta_t = k_eff,A / k_eff,B
(pairs.spread.gearing), so a unit is $25 of A against beta_t x $25 of B, re-geared at every US close.
Book (fixed in advance, the PAIRS primary book; no selection): rolling mean / sd over 24 h of candles, z_in 2.0,
z_out 0, z_stop 5.0, max hold 24 h. Variants: (a) taker-taker at 0 / 3 s / 5 min delay (5 min = the PAIRS "one bar"),
(b) make the thin leg / take the deep leg, (c) maker-maker with a 60 s legging timeout. Fees: config/fees.yaml (TradFi:
maker 0, taker 2.75 bp) and the PAIRS non-VIP assumption (maker 2, taker 5.5 bp) as a sensitivity.
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.spreadmm import data as D

LETF_PAIRS = {
    "CONL_COIN": {"A": "CONLUSDT", "B": "COINUSDT", "k_a": 2.0, "k_b": 1.0},
    "SOXL_SOXX": {"A": "SOXLUSDT", "B": "SOXXUSDT", "k_a": 3.0, "k_b": 1.0},
    "NVDL_NVDA": {"A": "NVDLUSDT", "B": "NVDAUSDT", "k_a": 2.0, "k_b": 1.0},
}
DAYS = [d.date().isoformat() for d in pd.date_range("2026-11-07", "2026-12-07", freq="D")]
RAWL = D.RAW / "letf"
C3 = D.OUT / "letf" / "c3"
CAL = ("2026-11-07", "2026-12-01")
EVAL = ("2026-12-01", "2026-12-08")


def _dl(url: str, dest: Path) -> Path | None:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["curl", "-s", "-f", "--retry", "4", "-A", D.UA["User-Agent"], "-o", str(dest), url], capture_output=True)
    return dest if r.returncode == 0 and dest.exists() and dest.stat().st_size > 0 else None


def reduce_day(sym: str, day: str) -> Path | None:
    """One symbol-day -> 3 s candles parquet (columns as the lake's flow_3s subset used by the engine)."""
    out = C3 / f"{sym}_{day}.parquet"
    if out.exists():
        return out
    z = _dl(D.OB_URL.format(s=sym, d=day), RAWL / day / f"{sym}_ob200.zip")
    tz = _dl(D.TR_URL.format(s=sym, d=day), RAWL / day / f"{sym}_trades.csv.gz")
    if z is None or tz is None:
        print(f"{sym} {day}: archive missing", flush=True)
        return None
    ob = D.reduce_ob(z)
    ob = ob[np.isfinite(ob.mid) & (ob.mid > 0)]
    ob["t_end"] = (ob.ts // 1000).astype(np.int64)  # state at the end of the second
    with gzip.open(tz, "rt") as fh:
        tr = pd.read_csv(fh, usecols=["timestamp", "side", "size", "price"])
    tr["c"] = (np.floor(tr.timestamp.to_numpy()) // 3 * 3).astype(np.int64)
    tr["notional"] = tr["size"] * tr.price
    g = tr.groupby("c")
    trc = pd.DataFrame({"high": g.price.max(), "low": g.price.min(),
                        "buy_notional": tr[tr.side == "Buy"].groupby("c").notional.sum(),
                        "sell_notional": tr[tr.side == "Sell"].groupby("c").notional.sum()}).fillna({"buy_notional": 0.0, "sell_notional": 0.0})
    d0 = int(pd.Timestamp(day, tz="UTC").timestamp())
    grid = pd.DataFrame({"t": np.arange(d0, d0 + 86400, 3, dtype=np.int64)})
    bk = ob.set_index("t_end")[["bid1", "ask1", "bid1_size", "ask1_size", "mid"]]
    bk = bk[~bk.index.duplicated(keep="last")].reindex(np.arange(d0, d0 + 86400 + 4)).ffill()
    st = bk.reindex(grid.t.to_numpy() + 3).reset_index(drop=True)  # state at the candle's close
    c = grid.join(st).merge(trc, left_on="t", right_index=True, how="left")
    c[["buy_notional", "sell_notional"]] = c[["buy_notional", "sell_notional"]].fillna(0.0)
    c = c.rename(columns={"bid1": "bid", "ask1": "ask"})
    c["spread_bps"] = (c.ask - c.bid) / c.mid * 1e4
    c["l1_bid"] = c.bid1_size * c.bid
    c["l1_ask"] = c.ask1_size * c.ask
    C3.mkdir(parents=True, exist_ok=True)
    c.drop(columns=["bid1_size", "ask1_size"]).astype({"t": np.int64}).to_parquet(out)
    z.unlink()
    tz.unlink()
    return out


def fetch(workers: int = 6) -> None:
    syms = sorted({p[k] for p in LETF_PAIRS.values() for k in ("A", "B")})
    jobs = [(s, d) for d in DAYS for s in syms]
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for (s, d), r in zip(jobs, ex.map(lambda j: reduce_day(*j), jobs), strict=True):
            print(f"{s} {d}: {'ok' if r else 'MISSING'} ({time.time() - t0:.0f}s)", flush=True)


def is_close_flags(t: np.ndarray) -> np.ndarray:
    """True on the last candle that ends at or before each US regular-session close (16:00 NY, 13:00 early close)."""
    from ai_trader.research.pairs.spread import EARLY, NY, is_trading_day

    end = pd.to_datetime(t + 3, unit="s", utc=True).tz_convert(NY)
    out = np.zeros(len(t), bool)
    days = pd.Series(end.date).unique()
    for d in days:
        if not is_trading_day(d):
            continue
        close = pd.Timestamp(d).tz_localize(NY) + pd.Timedelta(hours=13 if d in EARLY else 16)
        cs = int(close.tz_convert("UTC").timestamp())
        k = np.searchsorted(t + 3, cs, side="right") - 1
        if 0 <= k < len(t) and t[k] + 3 > cs - 3600:  # data within the last hour before the close
            out[k] = True
    return out


def load_pair(pair: str) -> pd.DataFrame:
    """Joint 3 s frame in the engine's layout + the implied-index spread (s_ext) and the geared hedge (beta_ext)."""
    from ai_trader.research.pairs.spread import gearing, implied_log_index

    p = LETF_PAIRS[pair]
    sp = D.specs([p["A"], p["B"]], D.utc("2026-12-08"))
    legs = []
    for sym, suf in ((p["A"], "_a"), (p["B"], "_b")):
        fs = [C3 / f"{sym}_{d}.parquet" for d in DAYS if (C3 / f"{sym}_{d}.parquet").exists()]
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        d = d[np.isfinite(d.mid) & (d.mid > 0)]
        d["depth_bid_25"] = d.l1_bid / 0.01  # only the IX depth-walk floor uses it; L1 / 1 % keeps that floor tiny
        d["depth_ask_25"] = d.l1_ask / 0.01
        legs.append(d.add_suffix(suf).rename(columns={"t" + suf: "t"}))
    df = legs[0].merge(legs[1], on="t", how="inner").sort_values("t").reset_index(drop=True)
    dt = np.diff(df.t.to_numpy(), prepend=df.t.iloc[0] - 3)
    df["gap"] = dt > D.GAP_S
    for suf in ("_a", "_b"):
        df["lmid" + suf] = np.log(df["mid" + suf])
        r = np.diff(df["lmid" + suf].to_numpy(), prepend=df["lmid" + suf].iloc[0])
        r[df.gap.to_numpy()] = 0.0
        df["sig1m_bp" + suf] = np.sqrt(pd.Series(r**2).ewm(halflife=600, min_periods=100).mean().to_numpy() * 20) * 1e4
        df["v1m" + suf] = pd.Series((df["buy_notional" + suf] + df["sell_notional" + suf]).to_numpy()).ewm(halflife=600, min_periods=100).mean().to_numpy() * 20
    ic = is_close_flags(df.t.to_numpy())
    df["s_ext"] = implied_log_index(df.mid_a.to_numpy(), ic, p["k_a"]) - implied_log_index(df.mid_b.to_numpy(), ic, p["k_b"])
    # geared hedge known at each candle: k_eff from the reference close strictly before it
    df["beta_ext"] = gearing(df.mid_a.to_numpy(), ic, p["k_a"]) / gearing(df.mid_b.to_numpy(), ic, p["k_b"])
    df.attrs.update(pair=pair, A=p["A"], B=p["B"], specs={k: vars(v) for k, v in sp.items()})
    return df


def funding(pair: str) -> pd.DataFrame:
    from ai_trader.research.pairs import data as PD

    rows = []
    for k in ("A", "B"):
        s = LETF_PAIRS[pair][k]
        f = PD.funding_rates(s)
        if not len(f):
            f = D.funding([s], "2026-11-01", "2026-12-08")
            rows.append(f)
            continue
        f = f.assign(symbol=s, t=D.epoch_s(f.event_ts))
        rows.append(f[["symbol", "t", "rate"]])
    return pd.concat(rows, ignore_index=True)


def run() -> dict:
    from ai_trader.research.spreadmm import study as S
    from ai_trader.research.spreadmm.engine import Engine, EngineCfg
    from ai_trader.research.spreadmm.strategies import MakeOne, MakerMaker, SigCfg, TakerTaker, signal

    c = SigCfg(H=28800, z_in=2.0, z_out=0.0, z_stop=5.0, max_hold=28800, roll=28800)
    res = []
    fills_all = []
    for pair in LETF_PAIRS:
        df = load_pair(pair)
        fu = funding(pair)
        va = float((df.buy_notional_a + df.sell_notional_a)[df.t < int(pd.Timestamp(CAL[1], tz="UTC").timestamp())].sum())
        vb = float((df.buy_notional_b + df.sell_notional_b)[df.t < int(pd.Timestamp(CAL[1], tz="UTC").timestamp())].sum())
        L = 0 if va < vb else 1  # the thin leg (CAL turnover)
        sig = signal(df, c)
        jobs = [("a", TakerTaker, {}, EngineCfg(), "delay_0"), ("a", TakerTaker, {}, EngineCfg(taker_delay=1), "delay_3s"),
                ("a", TakerTaker, {}, EngineCfg(taker_delay=100), "delay_5m"),
                ("b", MakeOne, {}, EngineCfg(), "make_thin"), ("b", MakeOne, {}, EngineCfg(taker_delay=1), "make_thin_delay_3s"),
                ("b", MakeOne, {}, EngineCfg(queue_factor=0.25), "make_thin_queue_0.25"),
                ("c", MakerMaker, {"leg_timeout": 20}, EngineCfg(), "maker_maker"),
                ("a", TakerTaker, {}, EngineCfg(fees=(2.0, 5.5)), "delay_0_fees_2_5.5"),
                ("b", MakeOne, {}, EngineCfg(fees=(2.0, 5.5)), "make_thin_fees_2_5.5")]
        for var, cls, kw, ec, lab in jobs:
            st = cls(sig, c, L, S.N_UNIT, **kw)
            e = Engine(df, fu, ec).run(st)
            for wname, w in (("cal", CAL), ("eval", EVAL)):
                m, hourly, _ = S.metrics(e, st, sig, w)
                res.append({"pair": pair, "variant": var, "label": lab, "window": wname, "maker_leg": [LETF_PAIRS[pair]["A"], LETF_PAIRS[pair]["B"]][L], **m})
            f = e.fills_frame()
            if len(f):
                fills_all.append(f.assign(pair=pair, label=lab))
            print(f"{pair} {lab}: full-sample net {e.eq[-1]:+.2f} USD, fills {len(e.fills)}", flush=True)
    od = D.OUT / "letf"
    pd.DataFrame(res).to_json(od / "metrics.json", orient="records", indent=1, default_handler=str)
    if fills_all:
        pd.concat(fills_all).to_parquet(od / "fills.parquet")
    return {"n": len(res)}


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    if argv[:1] == ["fetch"]:
        fetch()
    elif argv[:1] == ["run"]:
        run()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()

_ = json
