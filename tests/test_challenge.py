"""72 h challenge card (ai_trader.desk.challenge): rule challenge3d.v1 scoring, feature helpers, point in time."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.desk import challenge as C

T0 = datetime(2026, 12, 11, 1, 0, tzinfo=UTC)


# ---------------------------------------------------------------- scoring rule (frozen in research/hypotheses.yaml)

def test_oi_class_cases():
    assert C.oi_class(1.0, 0.05)[0] == 0 and C.oi_class(1.0, 0.05)[1].startswith("fuelled")
    assert C.oi_class(1.0, -0.05) == (1, C.oi_class(1.0, -0.05)[1]) and "exhausting" in C.oi_class(1.0, -0.05)[1]
    assert "covering" in C.oi_class(-1.0, -0.05)[1] and C.oi_class(-1.0, -0.05)[0] == 1
    assert "building against" in C.oi_class(-1.0, 0.05)[1]
    assert C.oi_class(0.2, 0.05)[0] == 0 and C.oi_class(1.0, 0.005)[0] == 0      # below the move / OI thresholds
    assert C.oi_class(None, 0.1) == (0, "n/a")


def _pts(**f):
    return C.score_points({"side": -1, **f})


def test_score_and_verdict_thresholds():
    p = _pts(a=0.8, slope=0.1, stop_sig=4.0, fund_pct=0.5)
    assert C.verdict_of(p) == (0, "continuation intact")
    p = _pts(a=0.25, slope=-0.2)                       # M_level 1 + M_slope 1
    assert C.verdict_of(p) == (2, "at risk")
    p = _pts(a=0.10, slope=0.0, fund_pct=0.05)         # M_level 2 + P_funding 1 = 3 with M_level 2 -> warning
    assert C.verdict_of(p) == (3, "reversal warning")
    p = _pts(a=0.6, slope=-0.4, stop_sig=1.0, fund_pct=0.02, fav_sig_24h=-1.0, dln_oi_24h=0.05)   # 0+2+1+1+1 = 5
    assert C.verdict_of(p) == (5, "reversal warning")
    # CORE keeps only the bar-computable points
    p = _pts(a=0.8, slope=0.0, imb_24h=0.2, cvd_div=True, large_imb=0.5, liq_own_24h=10.0, liq_other_24h=1.0)
    assert C.verdict_of(p) == (4, "at risk") and C.verdict_of(p, C.CORE_KEYS) == (0, "continuation intact")


def test_side_conventions():
    # short: crowded = funding at a low percentile; a long is crowded at a high one
    assert C.score_points({"side": -1, "fund_pct": 0.05})["P_funding"]["pts"] == 1
    assert C.score_points({"side": 1, "fund_pct": 0.05})["P_funding"]["pts"] == 0
    assert C.score_points({"side": 1, "fund_pct": 0.95})["P_funding"]["pts"] == 1
    # taker imbalance against the position: buyers vs a short
    assert C.score_points({"side": -1, "imb_24h": 0.05})["F_imb"]["pts"] == 1
    assert C.score_points({"side": 1, "imb_24h": 0.05})["F_imb"]["pts"] == 0
    # news against: >= 3 tuples and net x side < -0.25
    assert C.score_points({"side": 1, "news_net_24h": -0.4, "news_n_24h": 3})["N_net"]["pts"] == 1
    assert C.score_points({"side": 1, "news_net_24h": -0.4, "news_n_24h": 2})["N_net"]["pts"] == 0
    assert C.score_points({"side": -1, "liq_own_24h": 300.0, "liq_other_24h": 100.0})["F_liq"]["pts"] == 1


def test_action_classes():
    p = _pts(a=0.1)
    assert C.action_of("reversal warning", "open", p) == "scale out"
    assert C.action_of("continuation intact", "open", {}) == "hold"
    assert C.action_of("at risk", "open", _pts(a=0.6, slope=-0.2, stop_sig=3.0)) == "no add; tighten stop"
    assert C.action_of("reversal warning", "candidate", p) == "no entry"
    assert C.action_of("continuation intact", "prospective", {}).startswith("entry supported")


# ---------------------------------------------------------------- feature helpers

def _minutes(prices, d=None, big=None, end=T0):
    n = len(prices)
    ts = [end - timedelta(minutes=n - i) for i in range(n)]
    d = d if d is not None else [0.0] * n
    return pl.DataFrame({"event_ts": ts, "close": prices, "b": [max(x, 0) + 100.0 for x in d], "s": [max(-x, 0) + 100.0 for x in d],
                         "big": big if big is not None else [1000.0] * n}, schema_overrides={"event_ts": pl.Datetime("us", "UTC")})


def test_flow_cvd_divergence_short():
    n = 72 * 60
    # price drifts down and makes its low in the last 24 h; taker delta is net buying in the last 24 h (CVD rises)
    px = list(np.linspace(100, 95, n))
    d = [-50.0] * (n - 1440) + [80.0] * 1440
    f = C.flow_features(_minutes(px, d), T0, side=-1)
    assert f["cvd"]["price_new_extreme_24h"] is True and f["cvd"]["cvd_new_extreme_24h"] is False and f["cvd_div"] is True
    assert f["windows"]["24h"]["imbalance"] > 0 and abs(f["windows"]["72h"]["coverage"] - 1.0) < 0.01
    # selling confirms the new low -> no divergence
    f2 = C.flow_features(_minutes(px, [-50.0] * n), T0, side=-1)
    assert f2["cvd_div"] is False


def test_flow_large_prints():
    n = 72 * 60
    big = [1000.0] * n
    d = [0.0] * n
    for i in range(n - 1440, n, 20):        # 72 large minutes in the last 24 h, all sells
        big[i], d[i] = 50_000.0, -5000.0
    f = C.flow_features(_minutes([100.0] * n, d, big), T0, side=1)
    assert f["large"]["imbalance_24h"] < -0.5 and f["large"]["minutes_24h"] >= 72
    assert C.score_points({"side": 1, "large_imb": f["large"]["imbalance_24h"]})["F_large"]["pts"] == 1


def test_funding_features_pct_and_pit():
    ts = [T0 - timedelta(hours=8 * k) for k in range(60, -1, -1)]
    rates = [0.0001] * 60 + [-0.0003]
    f = pl.DataFrame({"event_ts": ts, "rate": rates, "known_ts": ts}, schema_overrides={"event_ts": pl.Datetime("us", "UTC"), "known_ts": pl.Datetime("us", "UTC")})
    out = C.funding_features(f, T0)
    assert out["last_rate"] == -0.0003 and out["pct"] == pytest.approx(1 / 61, abs=1e-3)
    assert out["ann_pct"] == pytest.approx(100 * -0.0003 * 3 * 365, rel=1e-6) and out["interval_h"] == 8
    # a settlement known after as_of is not used
    out2 = C.funding_features(f, T0 - timedelta(minutes=1))
    assert out2["last_rate"] == 0.0001


def test_liq_features_own_other():
    ts = [T0 - timedelta(hours=h) for h in (1, 2, 30)]
    lq = pl.DataFrame({"event_ts": ts, "side": ["short", "long", "short"], "price": [10.0, 10.0, 10.0], "size": [100.0, 5.0, 1000.0], "known_ts": ts},
                      schema_overrides={"event_ts": pl.Datetime("us", "UTC"), "known_ts": pl.Datetime("us", "UTC")})
    out = C.liq_features(lq, T0, side=-1)
    assert out["own_24h"] == 1000.0 and out["other_24h"] == 50.0 and out["72h"]["short_usd"] == 11000


def test_oi_features_suspect_and_read():
    ts = [T0 - timedelta(hours=h) for h in range(80, -1, -1)]
    oi = pl.DataFrame({"event_ts": ts, "oi": [100.0] * 57 + [120.0] * 24, "known_ts": ts},
                      schema_overrides={"event_ts": pl.Datetime("us", "UTC"), "known_ts": pl.Datetime("us", "UTC")})
    b1 = pl.DataFrame({"event_ts": [t - timedelta(hours=1) for t in ts], "close_ts": ts, "close": [100.0] * 57 + [96.0] * 24},
                      schema_overrides={"event_ts": pl.Datetime("us", "UTC"), "close_ts": pl.Datetime("us", "UTC")})
    out = C.oi_features(oi, b1, T0, side=-1, sig24=0.03)
    assert out["dln_oi_24h"] == pytest.approx(math.log(1.2), abs=1e-4) and out["read_24h"].startswith("fuelled")
    bad = oi.with_columns(pl.when(pl.col("event_ts") == T0 - timedelta(hours=24)).then(1.0).otherwise(pl.col("oi")).alias("oi"))
    out2 = C.oi_features(bad, b1, T0, side=-1, sig24=0.03)
    assert "suspect" in out2 and "dln_oi_24h" not in out2


def test_lq_card_drops_swept_bins():
    t_map = T0 - timedelta(days=1)
    m = {"as_of": int(t_map.timestamp() * 1000), "lo": 90.0, "bin": 1.0, "nb": 20, "fit": {"status": "calibrated"},
         "nowL": [0] * 5 + [500] + [0] * 14, "nowS": [0] * 12 + [300, 0, 0, 900] + [0] * 4}
    # price 100; since the map price traded up to 103.5: the 102.5 short bin was swept, 105.5 is still resting
    b1 = pl.DataFrame({"event_ts": [T0 - timedelta(hours=5)], "high": [103.5], "low": [99.0]}, schema_overrides={"event_ts": pl.Datetime("us", "UTC")})
    out = C.lq_card(m, 100.0, b1, 0.03)
    assert out["short_liq_above"]["nearest"]["price"] == pytest.approx(105.5) and out["long_liq_below"]["nearest"]["price"] == pytest.approx(95.5)


def test_news_features_buckets_and_scope():
    rows = []
    for h, pol, scope, assets in ((2, -0.8, "issuer", ["SOLUSDT"]), (3, -0.6, "crypto_wide", []), (5, -0.5, "macro", []), (30, 0.9, "issuer", ["SOLUSDT"]),
                                  (4, 0.9, "issuer", ["NVDAUSDT"])):
        rows.append({"doc_id": f"d{h}", "k": 0, "title": "x", "knowledge_ts": T0 - timedelta(hours=h), "polarity": pol, "magnitude": 1.0, "novelty": 1.0,
                     "certainty": 1.0, "assets": assets, "scope": scope, "event_class": ""})
    t = pl.DataFrame(rows, schema_overrides={"knowledge_ts": pl.Datetime("us", "UTC")})
    out = C.news_features(t, "SOLUSDT", ["BTCUSDT"], "crypto", 1, T0)
    assert out["n_24h"] == 3 and out["net_24h"] == pytest.approx((-0.8 - 0.6 - 0.5) / 3, abs=1e-3) and out["24-48h"]["n"] == 1
    assert C.score_points({"side": 1, "news_net_24h": out["net_24h"], "news_n_24h": out["n_24h"]})["N_net"]["pts"] == 1


def test_tradfi_schedule_winter_times():
    wed = datetime(2026, 12, 16, 0, 0, tzinfo=UTC)
    ev = C.tradfi_schedule(wed, 24)
    eia = [e for e in ev if "EIA" in e["name"]]
    assert eia and eia[0]["ts"].startswith("2026-12-16T15:30")          # 10:30 ET in EST
    fri = C.tradfi_schedule(datetime(2026, 12, 18, 0, 0, tzinfo=UTC), 24)
    assert any("quad witching" in e["name"] for e in fri)               # third Friday of December
    assert any("NYMEX weekend close" in e["name"] and e["ts"].startswith("2026-12-18T22:00") for e in fri)


def test_base_bucket_lookup():
    assert C.base_bucket(0.75, -0.2) == ">=0.70|fading" and C.base_bucket(0.4, 0.2) == "0.30-0.50|strengthening"
    base = {"base": {"clean_holdout": {"0.50-0.70|flat": {"n": 30}}}, "built": "x"}
    assert C.base_lookup(base, 0.6, 0.0)["clean_holdout"] == {"n": 30}
    assert "below entry threshold" in C.base_lookup(base, 0.1, 0.0)["bucket"]


def test_history_states_and_bootstrap():
    rng = np.random.default_rng(1)
    n = 800
    r = rng.normal(0.002, 0.02, n)
    close = 100 * np.exp(np.cumsum(r))
    ms = np.array([int((T0 - timedelta(hours=4 * (n - i))).timestamp() * 1000) for i in range(n)], dtype=np.int64)
    s = np.tanh(np.convolve(r, np.ones(30) / 30, mode="same") / 0.004)
    sig = np.full(n, 0.02)
    hi, lo, op = close * 1.01, close * 0.99, close
    base, pos, durs = C.history_states("X", ms, close, s, sig, hi, lo, op, np.full(n, 0.5), np.full(n, np.nan))
    assert base and pos and durs
    assert all(math.isfinite(p["R"]) for p in pos) and {p["v"] for p in pos} <= {"continuation intact", "at risk", "reversal warning"}
    rows = [{"t": int(ms[i]), "R": -1.0 if i % 2 else 1.0, "v": "reversal warning" if i % 2 else "continuation intact"} for i in range(200)]
    b = C._boot_diff(rows, "reversal warning", "continuation intact", n_boot=200)
    assert b["diff"] == pytest.approx(-2.0) and b["p_one_sided"] == 0.0


# ---------------------------------------------------------------- files, point in time, guards

def test_parse_symbols_forbids_spy():
    p = C.parse_symbols(["QQQUSDT:long", "clusdt:short:open:85"])
    assert p[0]["side"] == "long" and p[1]["symbol"] == "CLUSDT" and p[1]["stop"] == 85.0 and p[1]["kind"] == "open"
    with pytest.raises(SystemExit):
        C.parse_symbols(["SPYUSDT:long"])


def test_open_positions_reads_only_open_recent(tmp_path):
    d = tmp_path / "data" / "live"
    d.mkdir(parents=True)
    ms = int((T0 - timedelta(hours=13)).timestamp() * 1000)
    trades = [{"symbol": "SOLUSDT", "side": "short", "avg_entry": 59.84, "stop": 64.86, "first_fill_ms": ms, "closed_ms": None, "intent_id": "desk-sol-zoo-s3"},
              {"symbol": "LINKUSDT", "side": "short", "avg_entry": 8.0, "stop": 8.1, "first_fill_ms": ms, "closed_ms": ms + 1, "intent_id": "desk-link-zoo"},
              {"symbol": "BTCUSDT", "side": "short", "stop": 65960, "submitted_ms": ms - 30 * 86_400_000, "closed_ms": None, "intent_id": "user-short"}]
    (d / "state.json").write_text(json.dumps({"trades": trades}), encoding="utf-8")
    out = C.open_positions(tmp_path, T0)
    assert [p["symbol"] for p in out] == ["SOLUSDT"] and out[0]["source"] == "live main: spec A" and out[0]["entry"] == 59.84


def test_tuples_point_in_time(tmp_path):
    day = tmp_path / "data" / "research" / "sent_llm" / "tuples" / T0.date().isoformat()
    day.mkdir(parents=True)
    rows = [{"doc_id": "a", "k": 0, "title": "past", "knowledge_ts": T0 - timedelta(hours=1), "polarity": 0.5, "magnitude": 1.0, "novelty": 1.0,
             "certainty": 1.0, "assets": ["SOLUSDT"], "scope": "issuer", "event_class": ""},
            {"doc_id": "b", "k": 0, "title": "future", "knowledge_ts": T0 + timedelta(minutes=5), "polarity": -0.5, "magnitude": 1.0, "novelty": 1.0,
             "certainty": 1.0, "assets": ["SOLUSDT"], "scope": "issuer", "event_class": ""}]
    pl.DataFrame(rows, schema_overrides={"knowledge_ts": pl.Datetime("us", "UTC")}).write_parquet(day / "part-0.parquet")
    t = C.Data(tmp_path).tuples(T0)
    assert t is not None and t["title"].to_list() == ["past"]


def test_compact_section_point_in_time(tmp_path):
    od = tmp_path / C.OUT_REL
    od.mkdir(parents=True)
    card = {"symbol": "SOLUSDT", "side": "short", "kind": "open", "verdict": "at risk", "score": 3, "action": "no add", "key_obs": ["F_cvd: absorption"]}
    for t in (T0 - timedelta(hours=2), T0 + timedelta(hours=1)):
        (od / f"{t:%Y%m%dT%H%MZ}.json").write_text(json.dumps({"as_of": t.isoformat(), "version": C.VERSION, "cards": [card]}), encoding="utf-8")
    L = C.compact_section(tmp_path, T0)
    assert "2026-12-10T23:00" in L[0] and "STALE" not in L[0] and "SOL short" in L[1]
    assert "no card set" in C.compact_section(tmp_path, T0 - timedelta(hours=3))[0]
