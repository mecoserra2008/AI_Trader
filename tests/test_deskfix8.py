"""DESKFIX-8 (TFRISK exact checks D-PLY-LIQ, D-PLY-2, D-XS3-PIN), offline: the tape card's players.v2 words (USD 5k floor,
'liquidations unknown (collector down)', 'price change unknown') and the xs card's stale v3 line. Display only: the
funding words (read by the desk's funding guard) and live.players.pattern are unchanged."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.desk import snapshot as SN
from ai_trader.desk import tape as T
from ai_trader.desk import xs as X
from ai_trader.live.players import pattern

AS_OF = datetime(2026, 12, 29, 12, 0, 5, tzinfo=UTC)
US = pl.Datetime("us", "UTC")
FULL = {"15m": 1.0, "1h": 1.0, "4h": 1.0, "24h": 1.0}


def P(l24=0.0, s24=0.0, l4=0.0, s4=0.0, *, rate=1e-4, r24=-2.0, oi24=None, oi72=None, status="ok"):
    reg = {"status": status, "ret_24h_pct": r24} if r24 is not None else {"status": "not in lake"}
    oi = {"status": "ok", "chg_24h_pct": oi24, "chg_72h_pct": oi72} if oi24 is not None else {"status": "none"}
    return {"regime": reg, "funding": {"status": "ok", "rate_pct": 100 * rate, "pct_90d": 0.5}, "oi": oi, "dvol": {"status": "no index"},
            "liq": {"long_24h_usd": l24, "short_24h_usd": s24, "long_4h_usd": l4, "short_4h_usd": s4}}


# ---------------------------------------------------------------- D-PLY-LIQ: floor

def test_floor_drops_small_liquidation_words():
    p = P(1500.0, 0.0, 1500.0, 0.0)
    assert pattern(p).startswith("long flush") and "long-liquidation burst (4h)" in pattern(p)
    w = T.players_pattern(p, FULL)
    assert w == "funding normal"
    big = P(20_000.0, 4_000.0, 6_000.0, 0.0)          # short side below the floor counts as zero; dominance on the rest
    assert T.players_pattern(big, FULL) == "long flush, funding normal, long-liquidation burst (4h)"
    two = P(6_000.0, 7_000.0)
    assert T.players_pattern(two, FULL).startswith("two-sided liquidations")


# ---------------------------------------------------------------- D-PLY-LIQ: collector downtime

def test_unknown_when_window_holds_downtime():
    p = P(50_000.0, 0.0, 50_000.0, 0.0, rate=-1e-4)
    w = T.players_pattern(p, {**FULL, "24h": 0.999, "4h": 0.996})
    assert w == "liquidations unknown (collector down), funding negative"
    w2 = T.players_pattern(p, {**FULL, "24h": 0.95})    # 4h fully covered: its burst word stays
    assert w2 == "liquidations unknown (collector down), funding negative, long-liquidation burst (4h)"
    w3 = T.players_pattern(P(rate=-1e-4), {**FULL, "24h": 0.0, "4h": 0.0})
    assert w3.startswith("liquidations unknown (collector down)")
    assert T.players_pattern(p, None) == pattern(p)      # coverage unknown: the old words (sums above the floor)


def test_player_read_coverage_from_alive_minutes():
    le = [AS_OF - timedelta(hours=1)] * 2
    liq = pl.DataFrame({"event_ts": le, "side": ["long", "long"], "price": [100.0, 100.0], "size": [100.0, 50.0], "known_ts": le}).with_columns(
        pl.col("event_ts", "known_ts").cast(US))
    reg = {"status": "ok", "cell": "R9", "ret_24h_pct": -3.0}
    now_m = int(AS_OF.timestamp()) // 60
    full = np.arange(now_m - 1500, now_m + 1, dtype=np.int64)
    a = T.player_read(AS_OF, reg, funding=None, oi=None, liq=liq, alive_min=full)
    assert a["pattern"] == "long flush, long-liquidation burst (4h)" and a["liq_coverage"] == {"4h": 1.0, "24h": 1.0}
    gap = full[(full < now_m - 600) | (full > now_m - 540)]      # 60 minutes down 9-10 h ago: 24h uncovered, 4h covered
    b = T.player_read(AS_OF, reg, funding=None, oi=None, liq=liq, alive_min=gap)
    assert b["pattern"] == "liquidations unknown (collector down), long-liquidation burst (4h)"
    assert b["pattern_v1"] == "long flush, long-liquidation burst (4h)" and b["liq_coverage"]["24h"] < 1
    c = T.player_read(AS_OF, reg, funding=None, oi=None, liq=liq)        # no alive minutes: coverage unknown
    assert c["pattern"] == a["pattern"] and c["liq_coverage"] is None and c["players_version"] == "players.v2"


# ---------------------------------------------------------------- D-PLY-2

def test_oi_words_without_return_claim_no_direction():
    up, dn = P(oi24=5.0, oi72=8.0, r24=None), P(oi24=-5.0, oi72=-8.0, r24=None)
    assert "into the drop" in pattern(up) and "into the rise" in pattern(dn)          # the bug, kept in v1
    assert T.players_pattern(up, FULL) == "funding normal, OI rising (price change unknown)"
    assert T.players_pattern(dn, FULL) == "funding normal, OI falling (price change unknown)"
    for r in (-1.0, 0.0, 1.0):                                                          # a known return: unchanged
        for q in (P(oi24=5.0, oi72=8.0, r24=r), P(oi24=-5.0, oi72=-8.0, r24=r)):
            assert T.players_pattern(q, FULL) == pattern(q)


# ---------------------------------------------------------------- invariants

def test_v2_equals_v1_off_the_fixes_and_funding_words_identical():
    rng = np.random.default_rng(8)
    for _ in range(3000):
        sums = [float(rng.choice([0.0, rng.uniform(0, 4999), rng.uniform(5000, 5e7)])) for _ in range(4)]
        r24 = None if rng.uniform() < 0.3 else float(rng.normal(0, 3))
        oi24 = None if rng.uniform() < 0.2 else float(rng.normal(0, 5))
        p = P(*sums, rate=float(rng.normal(0, 1e-4)), r24=r24, oi24=oi24, oi72=float(rng.normal(0, 5)))
        p["oi"].update({"low_72h_pct": float(rng.normal(-2, 2)), "from_low_pct": float(rng.normal(2, 2))} if oi24 is not None else {})
        cov = [None, FULL, {**FULL, "24h": 0.99}, {**FULL, "24h": 0.9, "4h": 0.5}][int(rng.integers(4))]
        v1, v2 = pattern(p), T.players_pattern(p, cov)
        for fw in ("funding negative", "funding rich", "funding normal"):
            assert (fw in v1) == (fw in v2)
        clean = all(s == 0 or s >= T.LIQ_WORD_FLOOR_USD for s in sums) and (cov is None or cov is FULL) and r24 is not None
        if clean:
            assert v1 == v2


def test_digest_tape_prints_v2_words():
    pr = {"pattern": "liquidations unknown (collector down), funding negative", "pattern_v1": "long flush, funding negative"}
    t = T.build_tape(AS_OF, {"AUSDT": {"ticker": {"lastPrice": "1.0"}, "liq": None, "players": pr}})
    row = [x for x in SN.digest_tape(t) if x.startswith("| A |")][0]
    assert "liquidations unknown (collector down), funding negative" in row and "long flush" not in row


# ---------------------------------------------------------------- D-XS3-PIN

def _v3_line(as_of: datetime) -> dict:
    return {"id": f"xs3-{as_of:%Y%m%dT%H%M}", "as_of": as_of.isoformat(), "note": "n",
            "tokens": [{"symbol": "AUSDT", "present": True, "sector": "l1", "rank_4h": 1, "rank_24h": 2, "rank_lowvol": 3,
                        "rel": {"4h": {"q_bp": [-10, 5, 20], "aci_bp": [-30, 40]}, "24h": {"q_bp": [-20, 7, 30]}},
                        "vol": {"1h": {"v3": [0, 0, 0, 0.4, 0, 0.9, 0]}, "4h": {"v3": [0, 0, 0, 0.8, 0, 1.6, 0]}}}]}


def _xs(v3):
    ev = [AS_OF - timedelta(hours=k) for k in range(300, 0, -1)]
    b = pl.DataFrame({"event_ts": ev, "open": 100.0, "high": 101.0, "low": 99.0, "close": np.linspace(100, 110, 300), "volume": 1.0,
                      "turnover": 1.0}).with_columns(pl.col("event_ts").cast(US))
    b = b.with_columns((pl.col("event_ts") + pl.duration(hours=1)).alias("close_ts"), (pl.col("event_ts") + pl.duration(hours=1)).alias("known_ts"))
    u = [{"symbol": "AUSDT", "turnover_24h_usd": 1e9, "ticker": {"lastPrice": "110"},
          "instrument": {"symbol": "AUSDT", "symbolType": "", "contractType": "LinearPerpetual", "status": "Trading", "quoteCoin": "USDT"}}]
    return X.build_xs(AS_OF, u, {"AUSDT": b}, {}, {}, v3=v3, yaml_sectors={})


def test_v3_line_stale_after_120_min():
    fresh = X.v3_context([_v3_line(AS_OF - timedelta(minutes=119))], AS_OF)
    old = X.v3_context([_v3_line(AS_OF - timedelta(minutes=121))], AS_OF)
    assert fresh["stale"] is False and old["stale"] is True and old["stale_after_min"] == 120
    xf, xo = _xs(fresh), _xs(old)
    assert xf["tokens"][0]["v3"]["rel_4h_q50_bp"] == 5 and xf["v3"]["stale"] is False
    assert xo["tokens"][0]["v3"] == {"sector": "l1", "stale": True}                     # bands suppressed
    assert xo["tokens"][0]["sector"] == xf["tokens"][0]["sector"]                        # the sector join is unchanged
    assert xo["v3"]["id"] == old["id"] and xo["v3"]["age_min"] == old["age_min"]          # id / age stay in the block
    df, do = SN.digest_xs(xf), SN.digest_xs(xo)
    assert any(x.startswith("## v3 context (xs3-") for x in df) and any(x.startswith("4h rel median top") for x in df)
    assert any(x.startswith("## v3 context: line stale (xs3-") and "bands suppressed" in x for x in do)
    assert not any(x.startswith("4h rel median top") for x in do)
    assert json.dumps(xo, default=str)                                                   # serialisable


def test_live_players_pattern_unchanged():
    """live.players.pattern is shared (hourly LATEST.md, frozen research replays): DESKFIX-8 leaves it as it was."""
    assert pattern(P(1500.0, 0.0, 1500.0, 0.0)) == "long flush, funding normal, long-liquidation burst (4h)"
    assert pattern(P(oi24=5.0, oi72=8.0, r24=None)) == "funding normal, OI rising into the drop (new shorts)"
