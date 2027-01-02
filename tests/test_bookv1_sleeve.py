"""Book v1b crypto sleeve as a decision-session candidate source (agent.bookv1_sleeve; user-approved 2026-12-26): side
from the spec A signal (long or short), the WS16 trade layer, no look-ahead, the same gates / engine / rule exits as the
WS16 sleeves, the scorecard's signal exit, and the prepare --dry-run path. Synthetic data only (no lake reads)."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from ai_trader.agent import bookv1_sleeve as bv1
from ai_trader.agent import decision as dm
from ai_trader.agent import session as se
from ai_trader.agent import trend_sleeves as ts
from tests.test_decision_session import SYM, T, env, needs_atx, pass_gate, take_all  # noqa: F401
from tests.test_trend_sleeves import fake_sg, fake_stream

H = 3_600_000
BASE = datetime(2026, 12, 1, tzinfo=UTC)


def cands(sym, s, **kw):
    a = {"weekend": False, "cap": 4.0, "min_sig": 0.5, "cell": "R2"} | kw
    return bv1.candidates(sym, 3000.0, fake_sg(sym, s, sigma4=0.02), **a)


# ---------------------------------------------------------------- candidates

def test_positive_signal_yields_a_long_candidate():
    cs = cands("ENAUSDT", [0.1, 0.2, 0.45])
    assert len(cs) == 1
    c = cs[0]
    assert c.sleeve == "bookv1_specA" and c.id == "bv1-ENAU" and c.side == "long" and c.blocked is None
    assert c.stop < c.entry and c.stop == pytest.approx(3000 * math.exp(-3.96 * 0.02)) and c.stop_sigma == pytest.approx(3.96)
    assert c.take_profit is None and c.p_quant is None and c.exit_rule == "signal_flat" and c.freq == "4h"
    assert c.sleeve_signal == pytest.approx(0.45) and c.expected_r == ts.PRIOR_NET_R and se.net_er(c) == pytest.approx(ts.PRIOR_NET_R)
    assert "Book v1b" in c.rationale and not any("same signal" in f for f in c.flags), "ENA is not a WS16 session symbol"


def test_negative_signal_short_threshold_universe_warmup_weekend_and_cap():
    sh = cands("SUIUSDT", [0.5, -0.31])
    assert [c.side for c in sh] == ["short"] and sh[0].stop > sh[0].entry
    assert cands("ENAUSDT", [0.6, 0.29]) == [] and cands("ENAUSDT", [-0.29]) == [], "|s| < 0.30: no entry"
    assert cands("ADAUSDT", [0.9]) == [] and cands("DOGEUSDT", [-0.9]) == [], "only the six frozen Book v1 coins"
    assert bv1.candidates("ENAUSDT", 3000.0, fake_sg("ENAUSDT", [0.9], warm=False), weekend=False, cap=4.0, min_sig=0.5, cell="R2") == []
    wk = cands("ENAUSDT", [0.9], weekend=True, cap=3.0)[0]
    # user 2027-01-02: bookv1_specA is in session.WEEKEND_ENTRY_OK, so the weekend no longer blocks it
    assert wk.blocked is None and wk.stop_sigma == pytest.approx(2.97) and any("stop_capped" in f for f in wk.flags)
    assert set(bv1.COINS) == {"BTCUSDT", "ETHUSDT", "AVAXUSDT", "SOLUSDT", "ENAUSDT", "SUIUSDT"}


def test_shared_coin_is_flagged_as_the_same_bet_and_matches_trend_zoo_ew():
    sg = fake_sg("BTCUSDT", [0.2, 0.7], [0.0, 0.1])
    b = bv1.candidates("BTCUSDT", 3000.0, sg, weekend=False, cap=4.0, min_sig=0.5, cell="R2")[0]
    z = se.trend_candidates("BTCUSDT", 3000.0, sg, weekend=False, cap=4.0, min_sig=0.5, cell="R2")[0]
    assert z.sleeve == "trend_zoo_ew" and (b.side, b.entry, b.stop, b.sleeve_signal) == (z.side, z.entry, z.stop, z.sleeve_signal)
    assert any("same signal and placement as trend_zoo_ew" in f for f in b.flags) and b.id != z.id


def test_reentry_and_exits_match_the_ws16_rules():
    stop_ts = int((BASE + timedelta(hours=2)).timestamp() * 1000)
    tr = [{"strategy": "bookv1_specA", "symbol": "ENAUSDT", "side": "long", "exit_reason": "stop", "closed_ts": stop_ts}]
    tz = [{**tr[0], "strategy": "trend_zoo_ew"}]
    for s in ([0.6, 0.5, 0.4], [0.6, -0.1, 0.4], [0.6, 0.5, -0.4]):
        for side in ("long", "short"):
            sg = fake_sg("ENAUSDT", s)
            assert (bv1.reentry_block("ENAUSDT", side, tr, sg) is None) == (ts.reentry_block("trend_zoo_ew", "ENAUSDT", side, tz, sg) is None), (s, side)
    assert bv1.reentry_block("ENAUSDT", "long", tz, fake_sg("ENAUSDT", [0.6, 0.5, 0.4])) is None, "per sleeve"
    opened = int(BASE.timestamp() * 1000)
    pos = [{"id": "p1", "symbol": "ENAUSDT", "strategy": "bookv1_specA", "family": "trend", "side": "long", "opened_ts": opened, "mark": 0.13},
           {"id": "p2", "symbol": "ENAUSDT", "strategy": "trend_zoo_ew", "family": "trend", "side": "long", "opened_ts": opened, "mark": 0.13}]
    sig = lambda sym, t: fake_sg(sym, [0.5, -0.1, 0.2])  # noqa: E731
    mine, ws = bv1.exits_due(pos, BASE + timedelta(hours=13), sig), ts.exits_due(pos, BASE + timedelta(hours=13), sig)
    assert [x["position_id"] for x in mine] == ["p1"] and [x["position_id"] for x in ws] == ["p2"]
    assert {k: v for k, v in mine[0].items() if k not in ("position_id", "strategy")} == {k: v for k, v in ws[0].items() if k not in ("position_id", "strategy")}
    assert mine[0]["late"] is True and mine[0]["s"] == pytest.approx(-0.1)


def test_registered_in_the_harness_and_the_scorecard():
    assert dm.SLEEVE_FAMILY["bookv1_specA"] == "trend" and dm.GATE_STRATEGY["bookv1_specA"] == "zoo_ensemble"
    assert bv1.signal_key("bookv1_specA") == "zoo_ew" and bv1.signal_key("trend_tsmom30") == "tsmom_30d" and bv1.signal_key("trend_4h") is None
    assert "bookv1_specA" not in ts.SLEEVES, "trend_sleeves (pinned by the Book v1 frozen spec) is not edited"


def test_own_exit_intent_for_a_long():
    meta = {"session_id": "S20261201-0805", "as_of": "2026-12-01T08:05:00Z", "model_id": "claude-opus-5-5", "prompt_version": "v0.1", "pipeline_test": False}
    c = cands("ETHUSDT", [0.5])[0]
    row = {**asdict(c), "entry_type": "pegged_limit", "net_er": se.net_er(c), "blocked": None, "fired": [], "signal": 0.5, "asset_class": "crypto",
           "gate": {"decision": "pass", "rules_applied": [], "reasons": [], "blocked_by": []}}
    errs, norm = dm.validate_decisions(take_all(meta["session_id"], [c.id]), meta, [row], {"positions": [], "pending_orders": []}, {})
    assert errs == []
    it = dm.build_intents(meta, [row], norm)[0]
    assert it["strategy"] == "bookv1_specA" and it["family"] == "trend" and it["side"] == "long" and it["stop"] < it["entry"]["price"]
    assert it["targets"] == [] and it["net_er_r"] == pytest.approx(ts.PRIOR_NET_R) and it["context"]["exit_rule"] == "signal_flat"


# ---------------------------------------------------------------- point in time

class FakeLake:
    """Lake.bars stand-in over synthetic 4h bars: returns only rows with known_ts <= as_of (Lake.read_asof's rule)."""

    def __init__(self, bars: pl.DataFrame):
        self.b, self.calls = bars, []

    def bars(self, symbol, freq, as_of, *, price_type="last", start=None, venue="bybit"):
        self.calls.append(as_of)
        b = self.b.filter(pl.col("known_ts") <= as_of)
        return b.filter(pl.col("event_ts") >= start) if start is not None else b


def bars_4h(n: int, seed: int = 3, start: datetime = datetime(2025, 6, 1, tzinfo=UTC)) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.standard_t(4, n) * 0.015 + 0.004                              # an up-drift: the latest signal is long
    c = 100 * np.exp(np.cumsum(r))
    o = np.r_[100.0, c[:-1]]
    ev = pl.datetime_range(start, start + timedelta(hours=4 * (n - 1)), "4h", eager=True, time_zone="UTC")
    return pl.DataFrame({"event_ts": ev, "open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c}).with_columns(
        (pl.col("event_ts") + timedelta(hours=4)).alias("close_ts"), pl.lit(1.0).alias("volume"), pl.lit(1.0).alias("turnover")).with_columns(
        (pl.col("close_ts") + timedelta(seconds=2)).alias("known_ts"))


def test_no_lookahead_future_bars_do_not_change_the_candidate(monkeypatch):
    from ai_trader.research.frame import market_frame

    full = bars_4h(6 * 300)
    t = utc_close = full["close_ts"][6 * 260] + timedelta(minutes=5)       # a session 5 min after a 4h close, 40 days of bars after it
    later = full.with_columns(pl.when(pl.col("close_ts") > utc_close).then(pl.col("close") * 0.5).otherwise(pl.col("close")).alias("close"),
                              pl.when(pl.col("close_ts") > utc_close).then(pl.col("low") * 0.5).otherwise(pl.col("low")).alias("low"))
    later = later.with_columns(pl.min_horizontal("open", "close", "low").alias("low"))   # a crash after as_of: must be invisible

    def at(lake: FakeLake):
        f4 = market_frame("ENAUSDT", "4h", t, funding=False, oi=False, lake=lake, burn_in=False)
        sg = ts.signals_from_frame("ENAUSDT", f4, t)
        return sg, bv1.candidates("ENAUSDT", float(sg.close[-1]), sg, weekend=False, cap=4.0, min_sig=0.5, cell="R2")

    sg_a, ca = at(FakeLake(full))
    sg_b, cb = at(FakeLake(later))
    sg_c, cc = at(FakeLake(full.filter(pl.col("known_ts") <= t)))
    assert sg_a.last_close() <= t and datetime.fromisoformat(sg_a.data_max_ts) <= t
    assert np.allclose(sg_a.s["zoo_ew"], sg_b.s["zoo_ew"]) and np.allclose(sg_a.s["zoo_ew"], sg_c.s["zoo_ew"])
    assert len(ca) == 1 and ca[0].side == "long", "the up-drift gives a long"
    assert [asdict(x) for x in ca] == [asdict(x) for x in cb] == [asdict(x) for x in cc]


@needs_atx
def test_prepare_refuses_lookahead_in_the_extra_symbols(env):
    p, bars = env

    def analyse(sym, t):
        sg = fake_sg(sym, [0.6], start=t - timedelta(hours=8))
        st = {"symbol": sym, "price": 3000.0, "cell": "R2", "label": "t", "weekend": False, "har_day": 0.03, "sigma_risk_h": 0.01, "sigma_rb_h": 0.01,
              "wk_m": 1.0, "sigma_risk_4h": 0.02, "zoo_ew": 0.6, "tsmom_30d": 0.0, "signal_close": None, "bar_ts": str(t),
              "data_max_ts": str(t - timedelta(minutes=4)), "data_max_ts_4h": str(t + timedelta(minutes=1)) if sym == "SUIUSDT" else None}
        return "card", bv1.candidates(sym, 3000.0, sg, weekend=False, cap=4.0, min_sig=0.5, cell="R2"), st

    from ai_trader.core.time import LookAheadError

    with pytest.raises(LookAheadError):
        dm.prepare(T, paths=p, analyse_fn=analyse, gate_fn=pass_gate, book=dm.Book(p, dm.BOOK_RUN, bars_dir=bars, journal=False),
                   wall=T + timedelta(minutes=1), monitor_fn=lambda t: ts.monitor(t, root=p.trend, write=False, stream_fn=fake_stream([])),
                   signals_fn=lambda s, t: fake_sg(s, [0.6]))


# ---------------------------------------------------------------- end to end on the Rust paper book

def world(s_by_close, sleeves_for=lambda sym: ("trend_zoo_ew", "bookv1_specA")):
    def signals(sym, t):
        last = t.replace(minute=0, second=0, microsecond=0)
        last = last - timedelta(hours=last.hour % 4)
        closes = [last - timedelta(hours=4 * k) for k in range(240)][::-1]
        z = np.array([s_by_close(x) for x in closes])
        return ts.SymbolSignals(sym, t, np.array([int(x.timestamp() * 1000) for x in closes], dtype=np.int64), np.full(len(closes), 3000.0),
                                np.full(len(closes), 0.02), {"zoo_ew": z, "tsmom_30d": np.zeros(len(closes))}, True)

    def analyse(sym, t):
        sg = signals(sym, t)
        ok = sleeves_for(sym)
        cs = [c for c in se.trend_candidates(sym, 3000.0, sg, weekend=False, cap=4.0, min_sig=0.5, cell="R2") if c.sleeve in ok]
        cs += bv1.candidates(sym, 3000.0, sg, weekend=False, cap=4.0, min_sig=0.5, cell="R2", with_ws16=bool(cs)) if "bookv1_specA" in ok else []
        st = {"symbol": sym, "price": 3000.0, "cell": "R2", "label": "test", "weekend": False, "har_day": 0.03, "sigma_risk_h": 0.01, "sigma_rb_h": 0.01,
              "wk_m": 1.0, "sigma_risk_4h": 0.02, "zoo_ew": sg.last("zoo_ew"), "tsmom_30d": 0.0, "signal_close": sg.last_close().isoformat(),
              "bar_ts": str(t - timedelta(hours=1)), "data_max_ts": str(t - timedelta(minutes=4)), "data_max_ts_4h": None}
        return f"{sym} card", cs, st
    return analyse, signals


def tprep(env, as_of, analyse, signals, **kw):
    p, bars = env
    book = dm.Book(p, dm.BOOK_RUN, bars_dir=bars, journal=False)
    out = dm.prepare(as_of, paths=p, analyse_fn=analyse, gate_fn=pass_gate, book=book, wall=as_of + timedelta(minutes=1),
                     monitor_fn=lambda t: ts.monitor(t, root=p.trend, write=False, stream_fn=fake_stream([])), signals_fn=signals, **({"symbols": [SYM]} | kw))
    return out, book


@needs_atx
def test_long_entry_accepted_by_the_engine_and_rule_exit_end_to_end(env):
    p, _ = env
    flip = T.replace(minute=0) + timedelta(hours=4)
    analyse, signals = world(lambda x: 0.6 if x < flip else -0.1, sleeves_for=lambda sym: ("bookv1_specA",))
    out, book = tprep(env, T, analyse, signals)
    rows = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    assert [(r["id"], r["sleeve"], r["side"], r["blocked"]) for r in rows] == [("bv1-ETHU", "bookv1_specA", "long", None)]
    meta = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert meta["tool_versions"]["bookv1_sleeve"] == bv1.VERSION and meta["harness"] == dm.HARNESS and meta["dry_run"] is False
    assert "bookv1_specA" in (out / "PACKET.md").read_text(encoding="utf-8")
    sub = dm.decide(out.name, take_all(out.name, ["bv1-ETHU"]), paths=p, wall=T + timedelta(minutes=10), book=book)
    assert sub["accepted"] == ["bv1-ETHU"], sub["rejected"]
    out2, book2 = tprep(env, T + timedelta(hours=4), analyse, signals)
    meta2 = json.loads((out2 / "session.json").read_text(encoding="utf-8"))
    assert [(x["strategy"], x["decision"]) for x in meta2["rule_exits"]["sent"]] == [("bookv1_specA", "accept")]
    book2.advance(T + timedelta(hours=6))
    tr = book2.trades()
    assert len(tr) == 1 and tr[0]["strategy"] == "bookv1_specA" and tr[0]["exit_reason"] == "exit_signal"


@needs_atx
def test_same_gates_kill_reentry_and_family_cap(env):
    p, _ = env
    analyse, signals = world(lambda x: 0.6)
    kill = {"trend_zoo_ew": {"at": (T - timedelta(days=1)).isoformat(), "rule": "mean -0.40 R < -0.3 over the first 100 closed trades", "n": 100}}
    p.trend.mkdir(parents=True, exist_ok=True)
    (p.trend / "monitor.json").write_text(json.dumps({"kills": kill}), encoding="utf-8")
    out, _ = tprep(env, T, analyse, signals)
    rows = {r["id"]: r for r in json.loads((out / "candidates.json").read_text(encoding="utf-8"))}
    assert set(rows) == {"zoo-ETHU", "bv1-ETHU"} and "spec A KILLED" in rows["bv1-ETHU"]["blocked"]


@needs_atx
def test_default_symbols_add_the_book_coins_for_bookv1_only(env):
    analyse, signals = world(lambda x: 0.6)
    out, _ = tprep(env, T, analyse, signals, symbols=None)
    meta = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert meta["bookv1_extra_symbols"] == ["ENAUSDT", "SUIUSDT"] and meta["symbols"][-2:] == ["ENAUSDT", "SUIUSDT"]
    rows = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    by = {}
    for r in rows:
        by.setdefault(r["symbol"], set()).add(r["sleeve"])
    assert by["ENAUSDT"] == {"bookv1_specA"} and by["SUIUSDT"] == {"bookv1_specA"}, "ENA / SUI give no WS16 candidates"
    assert by["ADAUSDT"] == {"trend_zoo_ew"} and by["BTCUSDT"] == {"trend_zoo_ew", "bookv1_specA"}


@needs_atx
def test_dry_run_writes_nothing_outside_its_paths_and_sends_no_exit(env, tmp_path):
    p, _ = env
    flip = T.replace(minute=0) + timedelta(hours=4)
    analyse, signals = world(lambda x: 0.6 if x < flip else -0.1, sleeves_for=lambda sym: ("bookv1_specA",))
    out, book = tprep(env, T, analyse, signals)
    dm.decide(out.name, take_all(out.name, ["bv1-ETHU"]), paths=p, wall=T + timedelta(minutes=10), book=book)
    n_trend = sorted(x.name for x in p.trend.glob("*")) if p.trend.exists() else []
    cap0 = p.stop_cap.read_bytes() if p.stop_cap.exists() else None
    out2, _ = tprep(env, T + timedelta(hours=4), analyse, signals, dry_run=True)
    meta = json.loads((out2 / "session.json").read_text(encoding="utf-8"))
    assert meta["dry_run"] is True and meta["rule_exits"]["sent"] == [] and meta["rule_exits"]["due"][0]["strategy"] == "bookv1_specA"
    pk = (out2 / "PACKET.md").read_text(encoding="utf-8")
    assert "DRY RUN" in pk and "due but not sent: ETHUSDT bookv1_specA" in pk
    assert (p.stop_cap.read_bytes() if p.stop_cap.exists() else None) == cap0 and (sorted(x.name for x in p.trend.glob("*")) if p.trend.exists() else []) == n_trend
    assert not (p.book / "intents" / f"{out2.name}-rule-exits.jsonl").exists(), "no rule exit was sent"
    with pytest.raises(dm.RefusedError, match="dry run"):
        dm.prepare(T + timedelta(hours=8), dry_run=True, wall=T + timedelta(hours=8, minutes=1))


# ---------------------------------------------------------------- scorecard: one bet per (session, symbol, side, signal family)

def test_scorecard_counts_one_bet_per_symbol_side_and_signal_family():
    from ai_trader.agent.scorecard import dedupe, signal_family, summary

    def row(session, cid, sym, sleeve, side, R, blocked=False, ai=False):
        return {"session": session, "day": "2026-12-28", "id": cid, "symbol": sym, "sleeve": sleeve, "side": side, "rr": None, "blocked": blocked, "ai": ai,
                "test": False, "phase4": True, "decided": True, "p_quant": None, "p_final": None, "R": R, "status": "stop", "closed": None}

    df = pl.DataFrame([
        row("S1", "zoo-BTCU", "BTCUSDT", "trend_zoo_ew", "short", -1.0),
        row("S1", "bv1-BTCU", "BTCUSDT", "bookv1_specA", "short", -1.0),        # same spec A bet: dropped
        row("S1", "tsm-BTCU", "BTCUSDT", "trend_tsmom30", "short", -1.0),       # spec B: its own family, kept
        row("S1", "bv1-ENAU", "ENAUSDT", "bookv1_specA", "long", 2.0),          # no duplicate: kept
        row("S1", "zoo-ETHU", "ETHUSDT", "trend_zoo_ew", "short", 0.5, blocked=True),
        row("S1", "bv1-ETHU", "ETHUSDT", "bookv1_specA", "short", 0.5),         # RULE keeps it (zoo blocked); ALL keeps zoo
        row("S2", "bv1-BTCU", "BTCUSDT", "bookv1_specA", "short", -1.0),        # another session: its own bet
        row("S2", "zoo-BTCU", "BTCUSDT", "trend_zoo_ew", "short", -1.0),
    ])
    assert signal_family("bookv1_specA") == signal_family("trend_zoo_ew") == "spec_a" and signal_family("trend_tsmom30") == "trend_tsmom30"
    d = dedupe(df)
    assert d["id"].to_list() == ["zoo-BTCU", "tsm-BTCU", "bv1-ENAU", "zoo-ETHU", "zoo-BTCU"], "trend_zoo_ew kept, order kept"
    assert d["session"].to_list()[-1] == "S2" and d.columns == df.columns
    assert dedupe(df.filter(~pl.col("blocked")))["id"].to_list() == ["zoo-BTCU", "tsm-BTCU", "bv1-ENAU", "bv1-ETHU", "zoo-BTCU"]
    on = {r["book"]: r for r in summary(df)}
    off = {r["book"]: r for r in summary(df, dedup=False)}
    assert (on["ALL (incl. blocked)"]["n"], on["RULE (feasible set given the AI book)"]["n"]) == (5, 5)
    assert on["ALL (incl. blocked)"]["total_R"] == pytest.approx(-1 - 1 + 2 + 0.5 - 1)
    assert on["RULE (feasible set given the AI book)"]["total_R"] == pytest.approx(-1 - 1 + 2 + 0.5 - 1)
    assert (off["ALL (incl. blocked)"]["n"], off["RULE (feasible set given the AI book)"]["n"]) == (8, 7), "--no-dedup: the per-candidate numbers"
    assert off["ALL (incl. blocked)"]["total_R"] == pytest.approx(-5 + 2 + 1.0)
    assert dedupe(df.head(0)).height == 0
