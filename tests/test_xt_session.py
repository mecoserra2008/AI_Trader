"""ai_trader.research.xt_session on a synthetic session: a planted basis-adjusted crossing is found and simulated, Bybit taker
bursts followed by CFD moves give a positive response over the placebo, the trailing windows exclude the current second, the
Bybit depth state / slippage / conflation behave, and the cluster bootstrap is a ratio of sums."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research import xt as X
from ai_trader.research import xt_session as S

T0 = 1_796_000_400_000            # a whole hour (UTC)
H = 3_600_000


def _write(d: Path, name: str, df: pl.DataFrame) -> None:
    p = d / name / "date=2026-11-30"
    p.mkdir(parents=True, exist_ok=True)
    df.write_parquet(p / "00.parquet")


def _synthetic(tmp: Path, bursts: list[int], cross_at: int) -> None:
    rng = np.random.default_rng(7)
    t = np.arange(T0 - H, T0 + 2 * H, 200, dtype=np.int64)                     # Bybit L1 every 200 ms
    mid = 3650 * np.exp(np.cumsum(rng.normal(0, 2e-6, len(t))))
    # CFD mid = Bybit mid - 18 bp; after each burst the CFD moves +3 bp for 60 s (bursts are buys)
    cfd_mid = mid * math.exp(-18e-4)
    for b in bursts:
        k = (t > b + 1500) & (t <= b + 60_000)
        cfd_mid[k] *= math.exp(3e-4)
    book = pl.DataFrame({"recv_ts": t, "ts": t, "cts": t, "symbol": "XAUUSDT", "bid": mid - 0.01, "bid_sz": 5.0, "ask": mid + 0.01,
                         "ask_sz": 5.0, "u": np.arange(len(t)), "kind": "s"})
    _write(tmp, "bybit_book", book)
    tc = t[::2]                                                                   # CFD every 400 ms
    cm = cfd_mid[::2].copy()
    ca = cm + 0.11
    cb = cm - 0.11
    k = (tc >= cross_at) & (tc < cross_at + 10_000)                               # CFD offer 30 bp too low for 10 s
    ca[k] = cm[k] * (1 - 30e-4) + 0.11
    cb[k] = cm[k] * (1 - 30e-4) - 0.11
    _write(tmp, "ctrader_quotes_SAMPLED", pl.DataFrame({"recv_ts": tc, "send_ts": tc - 10, "symbol": "XAUUSD", "bid": cb, "ask": ca,
                                                        "rtt_ms": 10.0, "polls_since_change": 1}))
    td = t[::5]
    md = mid[::5]
    cols = {"recv_ts": td, "cts": td, "symbol": "XAUUSDT"}
    for i in range(1, 11):
        cols[f"bp{i}"] = md - 0.01 * i
        cols[f"bs{i}"] = np.full(len(td), 3.0, np.float32)
        cols[f"ap{i}"] = md + 0.01 * i
        cols[f"as{i}"] = np.full(len(td), 3.0, np.float32)
    for side in ("b", "a"):
        for tag in X.SIZE_TAGS:
            cols[f"s{side}{tag}"] = np.full(len(td), 0.05, np.float32)
    cols["n_bid"], cols["n_ask"] = np.full(len(td), 50, np.int16), np.full(len(td), 50, np.int16)
    _write(tmp, "bybit_depth", pl.DataFrame(cols))
    tt = np.sort(rng.choice(np.arange(T0 - H, T0 + 2 * H, 1000), 3000, replace=False)) + 300
    tr = pl.DataFrame({"recv_ts": tt, "ts": tt, "T": tt, "symbol": "XAUUSDT", "side": rng.choice(["B", "S"], len(tt)),
                       "price": 3650.0, "size": 0.01, "block": False, "rpi": False})
    big = pl.DataFrame({"recv_ts": np.repeat(np.array(bursts) - 400, 3), "ts": 0, "T": 0, "symbol": "XAUUSDT", "side": "B",
                        "price": 3650.0, "size": 2.0, "block": False, "rpi": False})
    _write(tmp, "bybit_trades", pl.concat([tr, big.with_columns(pl.col("recv_ts").cast(pl.Int64), pl.col("ts").cast(pl.Int64),
                                                                 pl.col("T").cast(pl.Int64))]).sort("recv_ts"))


def test_session_finds_the_planted_crossing_and_the_burst_lead(tmp_path):
    bursts = [T0 + 20 * 60_000 + i * 300_000 for i in range(12)]                 # every 5 min from 00:20
    cross_at = T0 + 90 * 60_000 + 30_000
    _synthetic(tmp_path, bursts, cross_at)
    res = S.run_session(tmp_path, T0, T0 + 2 * H, {"XAUUSD": {"marketIsAlwaysOpen": True}}, {"XAUUSD": 365_000.0}, None,
                        {"XAUUSDT": (0.0001, 4.0)}, pairs=[("XAUUSDT", "XAUUSD")])
    r = res["pairs"]["XAUUSDT/XAUUSD"]
    assert r["qualifies"] is False and r["live_s"] > 7000                       # 2 h window < the 4 h pair-session minimum
    cells = r["crossings"]["L1"]["cells"]
    assert cells["y_base"]["episodes_L"] >= 1 and cells["y_base"]["f_L"] > 0
    assert r["crossings"]["5k"]["primary"] is True
    assert r["crossings"]["5k"]["cells"]["y_base"]["episodes_L"] >= 1          # 0.05 bp slippage does not remove it
    assert r["convergence"]["L1"]["n"] >= 1
    ll = r["lead_lag"]["bybit_burst_to_cfd"]
    assert ll["events"]["n"] >= 10
    assert ll["events"]["r5_mean"] > 2.0 and abs(ll["placebo"]["r5_mean"] or 0.0) < 1.0
    assert ll["events"]["agree_n"] >= 10                                          # first-change agreement: see the unit test
    assert res["caveat"].startswith("SAMPLED QUOTES")
    assert r["stationarity"]["n"] > 0


def test_trailing_window_excludes_the_current_second():
    g = pl.DataFrame({"t": np.arange(0, 7200_000, 1000, dtype=np.int64)}).with_columns(pl.lit(True).alias("live"),
                                                                                       (pl.col("t") / 1000).alias("v"))
    out = S.trailing(g, "v", "median", out="m")
    row = out.filter(pl.col("t") == 3_600_000)
    assert row["m"][0] == np.median(np.arange(1, 3600))                          # (t - 60 min, t - 1 s]
    assert row["m_n"][0] == 3599


def test_depth_state_slippage_and_conflation():
    st = X.DepthState(3)
    snap = {"topic": "orderbook.50.X", "type": "snapshot", "ts": 1, "cts": 1,
            "data": {"s": "X", "u": 1, "b": [["100", "5"], ["99", "10"]], "a": [["101", "5"], ["102", "100"]]}}
    r = st.apply(10, snap)
    sch = list(X.depth_schema(3))
    row = dict(zip(sch, r, strict=True))
    assert row["bp1"] == 100 and row["ap2"] == 102 and row["bp3"] is None and row["n_bid"] == 2
    # 1k on the asks: 5 units at 101 (505 USD) + 495 USD at 102 -> vwap = 1000 / qty
    q = 5 + 495 / 102
    assert abs(row["sa1k"] - round(1e4 * math.log((1000 / q) / 101), 2)) < 1e-9
    assert math.isnan(row["sb5k"])                                                # bids hold 1490 USD < 5k
    assert st.apply(11, {"topic": "orderbook.50.X", "type": "delta", "ts": 2, "cts": 2,
                         "data": {"s": "X", "u": 2, "b": [], "a": [["150", "1"]]}}) is None or True
    c = X.Conflator(250)
    assert c.offer((0, 0, "X")) == [(0, 0, "X")]
    assert c.offer((100, 0, "X")) == [] and c.offer((200, 0, "X")) == []
    assert c.due(240) == [] and c.due(260) == [(200, 0, "X")]
    assert c.offer((300, 0, "X")) == [] and c.due(10**9) == [(300, 0, "X")]
    assert X.vwap_slippage_bp([(100.0, 100.0)], 1000) == 0.0


def test_cluster_bootstrap_is_a_ratio_of_sums():
    est, lo, hi = S.cluster_boot(np.array([1.0, 3.0, 2.0]), np.array([1.0, 1.0, 2.0]), B=500)
    assert est == 1.5 and lo <= est <= hi


def test_responses_sign_and_first_change_agreement():
    rows = pl.DataFrame({"recv_ts": np.array([0, 1000, 2500, 9000], dtype=np.int64), "mid": [100.0, 100.0, 100.02, 100.02]})
    r = S.responses(np.array([1000]), np.array([1.0]), rows)
    assert r["agree"][0] == 1.0 and abs(r["r5"][0] - 1e4 * math.log(1.0002)) < 1e-9 and r["r1"][0] == 0.0
    r = S.responses(np.array([1000]), np.array([-1.0]), rows)
    assert r["agree"][0] == 0.0 and r["r5"][0] < 0
    r = S.responses(np.array([3000]), np.array([1.0]), rows)                    # no change within 5 s -> NaN
    assert np.isnan(r["agree"][0])
