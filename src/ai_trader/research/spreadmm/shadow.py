"""SPREADMM forward recorder and shadow quoting runner. Public data only: no keys, no private endpoints, no orders.

    # recorder (long-running; public websocket, 1 s rows for the shadow pairs' legs)
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.shadow record [--seconds N]
    # scorer (periodic): replays the frozen shadow configuration on the recorded forward data with the SAME engine
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.shadow score
    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.spreadmm.shadow status

Recorder: wss://stream.bybit.com/v5/public/linear, topics orderbook.1.<sym> and publicTrade.<sym>. Every second and per
symbol it emits one row: t (UTC s, the second that just ended), bid, ask, bid_size, ask_size (base), mid at the second's
end, high / low of the prints inside the second, taker buy / sell notional and counts. Rows are flushed every minute to
data/research/spreadmm/forward/rec/<date>/<sym>_<HHMMSS>.parquet. App-level ping every 20 s, reconnect with backoff.

Scorer: 1 s rows -> 3 s candles (the backtest's grid: high = max, low = min, notional sums, touch and sizes at the
candle's last second, spread = mean), the L1 queue is the REAL best-level size (not the depth-ratio estimate), and the
signal warms up on the lake's flow_3s before the forward start (point in time: known_ts <= the score time). The frozen
configuration (shadow_config.json, written at registration) runs through study.metrics over [forward_from, now).
1 s markouts of maker fills (mid 1 s / 10 s / 60 s after the fill candle's close) are computed from the 1 s rows.
Writes forward/status.json (bias-ledger forward format: tests[] with hypothesis, criterion, n, need, est, se, t,
p_one_sided, status, verdict) and appends forward/status_history.jsonl.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ai_trader.research.spreadmm import data as D

FWD = D.OUT / "forward"
REC = FWD / "rec"
CFG = FWD / "shadow_config.json"
WS = "wss://stream.bybit.com/v5/public/linear"
SCHEMA = "spreadmm-shadow-v1"


def shadow_cfg() -> dict:
    return json.loads(CFG.read_text(encoding="utf-8"))


def symbols() -> list[str]:
    """The shadow pairs' legs plus `record_extra` (legs recorded for later execution studies only, e.g. the PAIRS
    shortlist legs the lake collector does not stream: CONLUSDT, SOXXUSDT, NVDLUSDT)."""
    cfg = shadow_cfg()
    return sorted({D.PAIRS[p][k] for p in cfg["pairs"] for k in ("A", "B")} | set(cfg.get("record_extra", [])))


# ====================================================================== recorder
class SymState:
    def __init__(self) -> None:
        self.bid = self.ask = math.nan
        self.bsz = self.asz = math.nan
        self.reset()

    def reset(self) -> None:
        self.hi, self.lo = -math.inf, math.inf
        self.bn = self.sn = 0.0
        self.nb = self.ns = 0

    def row(self, t: int, sym: str) -> dict:
        r = {"t": t, "symbol": sym, "bid": self.bid, "ask": self.ask, "bid_size": self.bsz, "ask_size": self.asz,
             "mid": 0.5 * (self.bid + self.ask) if self.bid == self.bid and self.ask == self.ask else math.nan,
             "high": self.hi if self.hi > -math.inf else math.nan, "low": self.lo if self.lo < math.inf else math.nan,
             "buy_notional": self.bn, "sell_notional": self.sn, "n_buy": self.nb, "n_sell": self.ns}
        self.reset()
        return r


async def _record(syms: list[str], seconds: int | None) -> None:
    import websockets

    st = {s: SymState() for s in syms}
    buf: list[dict] = []
    t_end = time.time() + seconds if seconds else math.inf
    last_flush = time.time()
    backoff = 1.0

    def flush() -> None:
        nonlocal buf
        if not buf:
            return
        df = pd.DataFrame(buf)
        t0 = datetime.fromtimestamp(int(df.t.min()), UTC)
        d = REC / t0.strftime("%Y-%m-%d")
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / f"rows_{t0:%H%M%S}.parquet")
        buf = []

    while time.time() < t_end:
        try:
            async with websockets.connect(WS, ping_interval=None, open_timeout=20, close_timeout=5, max_size=2**22) as ws:
                args = [f"orderbook.1.{s}" for s in syms] + [f"publicTrade.{s}" for s in syms]
                await ws.send(json.dumps({"op": "subscribe", "args": args}))
                backoff = 1.0
                sec = int(time.time())
                last_ping = time.time()
                while time.time() < t_end:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except TimeoutError:
                        msg = None
                    now = time.time()
                    while int(now) > sec:  # close every completed second (the state at its end)
                        for s in syms:
                            buf.append(st[s].row(sec, s))
                        sec += 1
                    if now - last_ping > 20:
                        await ws.send(json.dumps({"op": "ping"}))
                        last_ping = now
                    if now - last_flush > 60:
                        flush()
                        last_flush = now
                    if msg is None:
                        continue
                    m = json.loads(msg)
                    topic = m.get("topic", "")
                    if topic.startswith("orderbook.1."):
                        s = topic.split(".", 2)[2]
                        dd = m.get("data", {})
                        if dd.get("b"):
                            p, q = dd["b"][0]
                            st[s].bid, st[s].bsz = float(p), float(q)
                        if dd.get("a"):
                            p, q = dd["a"][0]
                            st[s].ask, st[s].asz = float(p), float(q)
                    elif topic.startswith("publicTrade."):
                        s = topic.split(".", 1)[1]
                        for tr in m.get("data", []):
                            px, q = float(tr["p"]), float(tr["v"])
                            x = st[s]
                            x.hi, x.lo = max(x.hi, px), min(x.lo, px)
                            if tr["S"] == "Buy":
                                x.bn += px * q
                                x.nb += 1
                            else:
                                x.sn += px * q
                                x.ns += 1
        except Exception as ex:  # noqa: BLE001
            print(f"{datetime.now(UTC):%FT%TZ} recorder error {type(ex).__name__}: {ex}; reconnect in {backoff:.0f}s", flush=True)
            flush()
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)
    flush()


def record(seconds: int | None = None) -> None:
    syms = symbols()
    print(f"{datetime.now(UTC):%FT%TZ} recording {syms} (public websocket, no orders)", flush=True)
    asyncio.run(_record(syms, seconds))


# ====================================================================== scorer
def rec_rows(syms: list[str], t0: int, t1: int) -> pd.DataFrame:
    files = sorted(REC.glob("*/rows_*.parquet"))
    if not files:
        return pd.DataFrame()
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    tables = []
    for f in files:
        try:
            tb = pq.read_table(f)
        except Exception as e:  # a file cut by a killed writer, or one still being flushed: skip it
            print(f"rec_rows: skipping unreadable {f.name}: {type(e).__name__}", flush=True)
            continue
        # filter per file in Arrow (no pandas copy of rows we drop)
        m = pc.and_(pc.is_in(tb["symbol"], value_set=pa.array(syms)),
                    pc.and_(pc.greater_equal(tb["t"], t0), pc.less(tb["t"], t1)))
        tb = tb.filter(m)
        # float32 halves the footprint (prices ~1e-7 relative, i.e. < 0.001 bp); t stays int64
        tb = tb.cast(pa.schema([pa.field(f.name, pa.float32()) if pa.types.is_floating(f.type) else f for f in tb.schema]))
        tables.append(tb)
    if not tables:
        return pd.DataFrame()
    tb = pa.concat_tables(tables, promote_options="default")
    del tables
    df = tb.to_pandas(self_destruct=True, split_blocks=True)   # frees Arrow buffers column by column
    del tb
    return df.sort_values(["symbol", "t"]).drop_duplicates(["symbol", "t"], keep="last")


def to_3s(r: pd.DataFrame, spec: dict, l1ratio: float) -> pd.DataFrame:
    """1 s rows of one symbol -> 3 s candles in the lake's flow_3s layout (event time = candle open)."""
    r = r.copy()
    r["c"] = r.t // 3 * 3
    g = r.groupby("c")
    out = pd.DataFrame({
        "t": g.c.first(), "high": g.high.max(), "low": g.low.min(), "mid": g.mid.last(),
        "buy_notional": g.buy_notional.sum(), "sell_notional": g.sell_notional.sum(),
        "bid": g.bid.last(), "ask": g.ask.last(), "bsz": g.bid_size.last(), "asz": g.ask_size.last(),
    }).reset_index(drop=True)
    out["spread_bps"] = (out.ask - out.bid) / out.mid * 1e4
    out["l1_bid"] = out.bsz * out.bid
    out["l1_ask"] = out.asz * out.ask
    out["depth_bid_25"] = out.l1_bid / l1ratio
    out["depth_ask_25"] = out.l1_ask / l1ratio
    return out[np.isfinite(out.mid) & (out.mid > 0)]


def forward_frame(pair: str, fwd_from: int, now: int) -> pd.DataFrame:
    """Lake flow_3s warm-up (2 days before forward_from, known at `now`) + recorder 3 s candles from forward_from."""
    p = D.PAIRS[pair]
    # the warm-up window ends at forward_from (fixed), so it is loaded from the lake once and cached:
    # the DuckDB read peaks at ~1.5 GB and was what broke the scorer's memory cap
    wc = FWD / "warm" / f"{pair}_{fwd_from}.pkl"
    if wc.exists():
        warm = pd.read_pickle(wc)
    else:
        warm = D.load_pair(pair, pd.Timestamp(fwd_from - 2 * 86400, unit="s", tz="UTC").isoformat(),
                           pd.Timestamp(fwd_from, unit="s", tz="UTC").isoformat(), as_of=pd.Timestamp(now, unit="s", tz="UTC").isoformat())
        if len(warm) and now > fwd_from + 3600:  # lake complete for the window
            wc.parent.mkdir(parents=True, exist_ok=True)
            warm.to_pickle(wc)
    sp = warm.attrs["specs"]
    l1c = D.load_l1cal()
    legs = []
    for sym, suf in ((p["A"], "_a"), (p["B"], "_b")):
        r = rec_rows([sym], fwd_from, now)
        if not len(r):
            return warm.iloc[:0]
        c = to_3s(r[r.symbol == sym], sp[sym], l1c.get(sym, {}).get("ratio", 0.01))
        legs.append(c.add_suffix(suf).rename(columns={"t" + suf: "t"}))
    fw = legs[0].merge(legs[1], on="t", how="inner")
    cols = [c for c in warm.columns if c in fw.columns]
    df = pd.concat([warm[cols], fw[cols]], ignore_index=True).sort_values("t").reset_index(drop=True)
    dt = np.diff(df.t.to_numpy(), prepend=df.t.iloc[0] - D.CANDLE_S)
    df["gap"] = dt > D.GAP_S
    for suf in ("_a", "_b"):
        df["lmid" + suf] = np.log(df["mid" + suf])
        r = np.diff(df["lmid" + suf].to_numpy(), prepend=df["lmid" + suf].iloc[0])
        r[df.gap.to_numpy()] = 0.0
        df["sig1m_bp" + suf] = np.sqrt(pd.Series(r**2).ewm(halflife=600, min_periods=100).mean().to_numpy() * 20) * 1e4
        df["v1m" + suf] = pd.Series((df["buy_notional" + suf] + df["sell_notional" + suf]).to_numpy()).ewm(halflife=600, min_periods=100).mean().to_numpy() * 20
    df.attrs.update(warm.attrs)
    return df


def _nw(x: np.ndarray, lag: int = 2) -> tuple[float, float]:
    n = len(x)
    m = float(x.mean())
    e = x - m
    v = e @ e / n
    for k in range(1, min(lag, n - 1) + 1):
        v += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return m, math.sqrt(max(v, 1e-300) / n)


def score(now: int | None = None) -> dict:
    from scipy import stats

    from ai_trader.research.spreadmm import study as S
    from ai_trader.research.spreadmm.engine import Engine, EngineCfg
    from ai_trader.research.spreadmm.strategies import SigCfg, signal

    cfg = shadow_cfg()
    now = int(now or time.time())
    fwd_from = int(pd.Timestamp(cfg["forward_from"]).timestamp())
    per_pair, daily = {}, {}
    for pair in cfg["pairs"]:
        df = forward_frame(pair, fwd_from, now)
        if not len(df) or df.t.max() < fwd_from:
            per_pair[pair] = {"status": "no forward data yet"}
            continue
        fu = D.funding([df.attrs["A"], df.attrs["B"]], pd.Timestamp(fwd_from - 2 * 86400, unit="s", tz="UTC").isoformat(),
                       pd.Timestamp(now, unit="s", tz="UTC").isoformat())
        c = SigCfg(**cfg["sig"][pair])
        sig = signal(df, c)
        L = cfg["maker_leg"][pair]
        strat = S.build(cfg["variant"], sig, c, L, dict(cfg["opts"][pair]), df)
        e = Engine(df, fu, EngineCfg()).run(strat)
        win = (pd.Timestamp(fwd_from, unit="s", tz="UTC").isoformat(), pd.Timestamp(now + 1, unit="s", tz="UTC").isoformat())
        m, hourly, _ = S.metrics(e, strat, sig, win)
        # 1 s markouts of maker fills from the recorder rows
        f = e.fills_frame()
        f = f[(f.kind == "maker") & (f.t >= fwd_from)] if len(f) else f
        mo1 = {}
        if len(f):
            for leg, sym in ((0, df.attrs["A"]), (1, df.attrs["B"])):
                r = rec_rows([sym], fwd_from, now + 1).set_index("t").mid
                ff = f[f.leg == leg]
                for h in (1, 10, 60):
                    mm = r.reindex(ff.t.to_numpy() + 3 + h).to_numpy()  # fill candle closes at t + 3
                    mo1.setdefault(f"as_{h}s_bp", []).extend(list(ff.side.to_numpy() * (mm - ff.ref_mid.to_numpy()) / ff.ref_mid.to_numpy() * 1e4))
            mo1 = {k: float(np.nanmean(v)) if np.isfinite(v).any() else None for k, v in mo1.items()}
        per_pair[pair] = {k: v for k, v in m.items() if not isinstance(v, (list, dict))} | {"markouts_1s": mo1}
        if not len(hourly):  # fewer than 100 forward candles so far
            continue
        # daily net (bp of one leg's unit) on UTC days with >= 20 h of joint coverage
        tt = e.t
        cov = pd.Series(1, index=pd.to_datetime(tt[tt >= fwd_from], unit="s", utc=True)).resample("1D").count() * D.CANDLE_S / 3600
        dd = hourly.resample("1D").sum() / S.N_UNIT * 1e4
        for d, v in dd.items():
            if cov.get(d, 0) >= 20 and d + pd.Timedelta("1D") <= pd.Timestamp(now, unit="s", tz="UTC"):
                daily.setdefault(d.date().isoformat(), []).append(float(v))
    days = sorted(daily)
    x = np.array([np.mean(daily[d]) for d in days])
    t8 = {"hypothesis": cfg["hypothesis"], "registered": cfg["registered"], "forward_from": cfg["forward_from"],
          "need": cfg["need_days"], "unit": "UTC days with >= 20 h of joint recorder coverage",
          "criterion": cfg["criterion"], "n": int(len(x)), "est": None, "se": None, "t": None, "p_one_sided": None}
    if len(x) >= 3:
        mu, se = _nw(x)
        t = mu / se if se > 0 else float("nan")
        t8.update(est=mu, se=se, t=t, p_one_sided=float(1 - stats.norm.cdf(t)) if np.isfinite(t) else None)
    done = t8["n"] >= cfg["need_days"]
    t8["status"] = "complete" if done else "collecting"
    t8["verdict"] = ("supports" if t8["est"] > 0 and t8["p_one_sided"] < 0.05 else "contradicts" if t8["est"] <= 0 else "inconclusive") if done and t8["p_one_sided"] is not None else "pending"
    t8["interim_sign"] = None if t8["est"] is None else int(np.sign(t8["est"]))
    t8["as_of"] = pd.Timestamp(now, unit="s", tz="UTC").isoformat()
    t8["source"] = "src/ai_trader/research/spreadmm/shadow.py"
    return {"schema": SCHEMA, "source": "spreadmm_shadow", "as_of": t8["as_of"], "variant": cfg["variant"],
            "pairs": per_pair, "daily_bp": {d: daily[d] for d in days}, "tests": [t8]}


def run_score() -> dict:
    FWD.mkdir(parents=True, exist_ok=True)
    st = score()
    (FWD / "status.json").write_text(json.dumps(st, indent=1, default=str), encoding="utf-8")
    with (FWD / "status_history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"as_of": st["as_of"], "source": st["source"], "tests": st["tests"]}, default=str) + "\n")
    print(json.dumps(st["tests"], indent=1, default=str))
    return st


def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    if argv[:1] == ["record"]:
        record(int(argv[argv.index("--seconds") + 1]) if "--seconds" in argv else None)
    elif argv[:1] == ["score"]:
        run_score()
    elif argv[:1] == ["status"]:
        print((FWD / "status.json").read_text(encoding="utf-8"))
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
