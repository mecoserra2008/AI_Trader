"""Tests for the PACKETV2 builder (packet compact-4). They run against a PATCHED COPY of the repo, never the live code:

    git worktree add --detach <scratch>/wt origin/main
    git -C <scratch>/wt apply research/proposals/packet_v2/packet_v2_items1-6.patch
    (optional) git -C <scratch>/wt apply research/proposals/packet_v2/packet_v2_item7_optional.patch
    cd <scratch>/wt && AI_TRADER_ROOT=$PWD AI_TRADER_ATX_EXE=<repo>/target/debug/atx.exe PYTHONPATH=src:. \
        python -m pytest <repo>/research/proposals/packet_v2/test_packet_v2.py -p no:cacheprovider

Against unpatched code every test is skipped (module-level guard), so the file can never fail the live suite (it is also
outside pytest's testpaths). Hermetic: rules come from the copy's research/rules.yaml, the lake is never read (market
frames are injected), the paper book is the real Rust engine on CSV bars in a temp dir (end-to-end test only, skipped
without atx). No LLM is called and no decision is evaluated (principle 1).
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from ai_trader.agent import decision as dm
from ai_trader.research import playbook as pb

pytestmark = pytest.mark.skipif(dm.PACKET_VERSION != "compact-4" or not hasattr(pb, "fixed_cells"),
                                reason="packet v2 patch not applied (these tests run only against the patched copy)")

RULE_ID = re.compile(r"^\[[ABC]\] (R-\S+) \(")


def ids(lines: list[str]) -> list[str]:
    return [m.group(1) for m in (RULE_ID.match(x) for x in lines) if m]


def v1_flags() -> dict:
    return {"parse_v2": False, "tf_aware": False, "round_robin": False, "per_asset": False}


def rules_by_id() -> dict:
    from ai_trader.research.rules import load_rules

    return {r["id"]: r for r in load_rules()}


# ---------------------------------------------------------------- item 2: cell parse

@pytest.mark.parametrize("text,want", [
    ("first 1h close beyond R1/S1 (P=(H+L+C)/3)", set()),
    ("beyond the prior UTC day's floor pivot R1 or S1", set()),
    ("S2 and R2 pivots", set()),
    ("v0 cell R1/R4/R7 of the last closed 4h bar", {"1", "4", "7"}),
    ("any v0 cell (R1-R9) on crypto universe L", set()),
    ("cells R2-R4", {"2", "3", "4"}),
    ("v0 cell R9 on 4h bars", {"9"}),
    ("R1 (quiet trend up), R2 (trend up), R4 (compression) or R7", {"1", "2", "4", "7"}),
])
def test_fixed_cells(text, want):
    assert pb.fixed_cells(text) == want


def test_defaults_keep_the_v1_parse_for_every_rule():
    """The gate (RuleBook.cell_rules), cards and audits call conditions / facets / select with defaults: unchanged."""
    for r in rules_by_id().values():
        w = str(r["rule"]).split(" THEN ", 1)[0] + " " + str(r["when"])
        old = set(re.findall(r"\bR([1-9])\b", w))
        c = pb.conditions(r)
        assert c.get("cell", set()) == {f"R{x}" for x in old}, r["id"]
        assert "cell_4h" not in c and "cell_1d" not in c


def test_parse_fix_changes_exactly_the_three_known_rules():
    changed = {rid for rid, r in rules_by_id().items()
               if pb.conditions(r).get("cell") != pb.conditions(r, parse_v2=True).get("cell")}
    assert changed == {"R-PX-10", "R-PX-13", "R-MAP-1"}


def test_r_px_10_leaves_the_r1_state():
    st = {"m": {"weekday": "Mon", "cell": "R1", "asset_class": "crypto"}}
    assert "R-PX-10" in ids(dm.packet_rules(st, [], **v1_flags()))
    assert "R-PX-10" not in ids(dm.packet_rules(st, [], **{**v1_flags(), "parse_v2": True}))
    assert "R-PX-10" not in ids(dm.packet_rules(st, []))


# ---------------------------------------------------------------- item 3: timeframe-aware cells

def test_label_tf_of_the_cell_rules():
    by = rules_by_id()
    want = {"R-RB-1": "4h", "R-RB-2": "4h", "R-RB-3": "4h", "R-RB-4": "4h", "R-RB-5": "4h", "R-BOS-3": "4h", "R-BOS-4": "4h",
            "R-PX-8": "1d", "R-STRESS-4": "1h", "R-MAP-3": "1h", "R-MAP-4": "1h", "R-MAP-6": "1h", "R-MAP-7": "1h"}
    assert {k: pb.label_tf(by[k]) for k in want if k in by} == {k: v for k, v in want.items() if k in by}


def test_4h_rules_never_match_the_1h_cell():
    """D-PK8-3: R-RB-3 / R-RB-5 ('4h R9') showed on every 1h-R9 state; with tf_aware they need the 4h cell to be R9."""
    base = {"weekday": "Tue", "cell": "R9", "asset_class": "crypto"}
    old = ids(dm.packet_rules({"x": base}, [], **v1_flags()))
    assert {"R-RB-3", "R-RB-5"} & set(old)
    tf = {**v1_flags(), "tf_aware": True}
    assert not {"R-RB-3", "R-RB-5"} & set(ids(dm.packet_rules({"x": {**base, "cell_4h": "R5", "cell_1d": "R5"}}, [], **tf)))
    s = pb.select("strategy_choice", {**base, "cell_4h": "R5"}, tf_aware=True)
    assert "R-RB-3" in s["dropped_by_state"] or "R-RB-3" not in [r["id"] for r in s["rules"]]
    s9 = pb.select("strategy_choice", {**base, "cell": "R5", "cell_4h": "R9"}, tf_aware=True)
    s9_old = pb.select("strategy_choice", {**base, "cell": "R5", "cell_4h": "R9"})
    assert set(r["id"] for r in s9["rules"]) != set(r["id"] for r in s9_old["rules"])   # a 4h-R9 / 1h-R5 state now sees 4h rules


def test_normalise_state_passes_higher_cells_only():
    ctx = pb.CONTEXTS["strategy_choice"]
    assert pb.normalise_state({"cell": "R1", "cell_4h": "R9", "cell_1d": "R6", "junk": 1}, ctx) == {"cell": "R1", "cell_4h": "R9", "cell_1d": "R6"}


def test_higher_cells_point_in_time_and_bar_hours(monkeypatch):
    import ai_trader.research.frame as F
    import ai_trader.research.regimes as RG

    as_of = datetime(2026, 12, 29, 12, 9, tzinfo=UTC)
    calls = []

    def frame(sym, freq, t, **kw):
        h = 4 if freq == "4h" else 24
        ev = [as_of - timedelta(hours=h * (k + 2)) for k in range(5)][::-1]
        calls.append((freq, t, kw))
        return pl.DataFrame({"event_ts": ev, "known_ts": [e + timedelta(hours=h, seconds=5) for e in ev], "close": [1.0] * 5})

    def label(f, bar_hours=None):
        calls.append(("label", bar_hours))
        return f.with_columns(pl.lit("R9" if bar_hours == 4.0 else "R2").alias("cell"))

    monkeypatch.setattr(F, "market_frame", frame)
    monkeypatch.setattr(RG, "label", label)
    out = dm.higher_cells("BTCUSDT", as_of)
    assert out["cell_4h"] == "R9" and out["cell_1d"] == "R2"
    assert ("label", 4.0) in calls and ("label", 24.0) in calls
    assert all(c[1] == as_of and c[2] == {"funding": False, "oi": False} for c in calls if c[0] in ("4h", "1d"))

    def future(sym, freq, t, **kw):
        return pl.DataFrame({"event_ts": [as_of], "known_ts": [as_of + timedelta(minutes=1)], "close": [1.0]})

    monkeypatch.setattr(F, "market_frame", future)
    with pytest.raises(dm.LookAheadError):
        dm.higher_cells("BTCUSDT", as_of)


# ---------------------------------------------------------------- item 4: round robin, machine rules out before the cut

def test_every_distinct_state_gets_a_cell_matched_rule():
    from ai_trader.execution.gate import MACHINE_RULES

    cells = ["R1", "R3", "R4", "R6", "R7", "R9"]
    states = {f"S{c}": {"weekday": "Tue", "cell": c, "asset_class": "crypto"} for c in cells}
    shown = ids(dm.packet_rules(states, []))
    assert len(shown) <= dm.MAX_PACKET_RULES and not set(shown) & set(MACHINE_RULES)
    for c in cells:
        s = pb.select("strategy_choice", states[f"S{c}"], [r for r in rules_by_id().values() if r["id"] not in MACHINE_RULES],
                      parse_v2=True, tf_aware=True)
        cm = [r["id"] for r in s["rules"] if "cell" in pb.state_ok(pb.facets(r, parse_v2=True, tf_aware=True), s["state"])[1]]
        if cm:
            assert set(cm) & set(shown), f"state {c}: cell-matched {cm} all cut from {shown}"


def test_fired_rules_stay_first_and_duplicate_states_count_once():
    st = {"weekday": "Tue", "cell": "R7", "asset_class": "crypto"}
    one = dm.packet_rules({"a": st}, ["R-PX-2"])
    two = dm.packet_rules({"a": st, "b": dict(st)}, ["R-PX-2"])
    assert one == two and "R-PX-2" in ids(one)


def test_all_switches_off_is_the_compact_3_selection():
    """Each switch is separable: with all off, packet_rules is the v1 function (crypto, top-8 by symbol order)."""
    st = {"a": {"weekday": "Sat", "cell": "R9", "asset_class": "tradfi", "cell_4h": "R1"}, "b": {"weekday": "Sat", "cell": "R1"}}
    off = dm.packet_rules(st, ["R-PX-9"], **v1_flags())
    from ai_trader.execution.gate import MACHINE_RULES
    from ai_trader.research.rules import for_prompt, load_rules

    rules = load_rules()
    by = {r["id"]: r for r in rules}
    want = ["R-PX-9"]
    for x in st.values():
        s = pb.select("strategy_choice", {"asset_class": "crypto", "weekday": x["weekday"], "cell": x["cell"]}, rules)
        want += [r["id"] for r in s["rules"] if r["id"] not in MACHINE_RULES and r["id"] not in want]
    assert off == [ln if len(ln) <= 230 else ln[:227] + "..." for ln in for_prompt([by[i] for i in want[:8]]).splitlines()]


# ---------------------------------------------------------------- item 5: asset class

def test_asset_class_follows_the_state():
    cr = {"x": {"weekday": "Mon", "cell": "R1", "asset_class": "crypto"}}
    tf = {"x": {"weekday": "Mon", "cell": "R1", "asset_class": "tradfi"}}
    assert dm.packet_rules(cr, []) != dm.packet_rules(tf, [])
    assert dm.packet_rules(tf, [], per_asset=False) == dm.packet_rules(cr, [], per_asset=False)
    assert dm.packet_rules({"x": {"weekday": "Mon", "cell": "R1"}}, []) == dm.packet_rules(cr, [])   # missing class = crypto


# ---------------------------------------------------------------- item 1: trend-cap text

def test_trend_cap_text_matches_risk_yaml():
    t3 = dm.trend_cap_text({"max_positions_per_cluster": 3, "cluster_count_pending": False, "cluster_risk_split": True, "risk_per_trade_pct": 0.5})
    assert "up to 3 trend positions" in t3 and "0.5% / 3 = 0.167%" in t3 and "filled only" in t3 and "one trend position" not in t3
    t1 = dm.trend_cap_text({"max_positions_per_cluster": 1, "risk_per_trade_pct": 0.5})
    assert "up to 1 trend position in the book" in t1 and "open or pending" in t1 and "cluster_risk_split" not in t1
    from ai_trader.core.config import load

    live = load().risk
    assert f"up to {live['max_positions_per_cluster']} trend position" in dm.trend_cap_text(live)


# ---------------------------------------------------------------- item 6: net unrealised R

POS = {"entry_fee": 0.1775843510328, "entry_price": 49328.986398, "fees": {"maker_bps": 2.0, "slippage_bps": 2.0, "taker_bps": 5.5}, "mark": 48259.2,
       "qty": 0.018, "risk_usd": 49.43704175999994, "side": "short", "symbol": "BTCUSDT", "unrealised": 19.256155164000067, "unrealised_r": 0.38950864530855556}


def test_net_unrealised_r():
    net = dm.net_unrealised_r(POS)
    want = (19.256155164000067 - 0.1775843510328 - 0.018 * 48259.2 * 7.5e-4) / 49.43704175999994
    assert net == pytest.approx(want) and POS["unrealised_r"] - net == pytest.approx(0.0168, abs=5e-4)   # DCHK6 D-EXE-21: 0.017 R
    assert dm._r_now(POS) == f"{want:+.2f}"
    bare = {k: v for k, v in POS.items() if k != "fees"}
    assert dm.net_unrealised_r(bare) is None and dm._r_now(bare) == "+0.39 (gross)"
    assert dm.net_unrealised_r({**POS, "risk_usd": 0.0}) is None


# ---------------------------------------------------------------- cards (parsers of PACKET.md keep working)

def test_card_suffix_and_existing_parsers():
    st = {"symbol": "ETHUSDT", "price": 3000.0, "cell": "R2", "label": "trend up", "bar_ts": "2026-12-29 11:00:00+00:00", "zoo_ew": 0.5, "tsmom_30d": 0.4,
          "sigma_risk_4h": 0.02, "sigma_risk_h": 0.01, "sigma_rb_h": 0.01, "wk_m": 1.0, "har_day": 0.03, "signal_close": "2026-12-29T12:00:00+00:00"}
    plain = dm.compact_card(st, None)[0]
    assert "4h cell" not in plain                                                   # no higher cells known: compact-3 line
    line = dm.compact_card({**st, "cell_4h": "R9", "cell_1d": "R5"}, None)[0]
    assert line.endswith("| cell R2 trend up | 4h cell R9 | daily cell R5")
    m = re.match(r"^- ([A-Z0-9]+) [^|]*\|[^|]*\| cell (R[1-9])\b", line)       # PKTAUD / RULELIVE card parser
    assert m and m.groups() == ("ETHUSDT", "R2")
    assert line.split("| cell ")[1].split()[0] == "R2"                            # MODELRISK premise parser
    assert "4h cell - | daily cell -" in dm.compact_card({**st, "higher_cells_error": "boom"}, None)[0]


# ---------------------------------------------------------------- item 7 (optional patch)

@pytest.mark.skipif(not hasattr(dm, "TREND_SLEEVE_RULES"), reason="item 7 patch not applied")
def test_trend_sleeve_block():
    by = rules_by_id()
    lines = dm.trend_sleeve_rules([])
    got = ids(lines)
    assert got and set(got) <= set(dm.TREND_SLEEVE_RULES)
    assert all(by[i]["confidence"] == "A" and by[i]["status"] == "active" for i in got)
    assert got[0] not in ids(dm.trend_sleeve_rules(lines[:1]))                     # never repeats a rule already shown


# ---------------------------------------------------------------- end to end: prepare -> PACKET.md on the Rust paper book

from tests.test_decision_session import SYM, T, env, needs_atx, pass_gate, take_all  # noqa: E402,F401


@needs_atx
def test_prepare_end_to_end(env):
    from tests.test_trend_sleeves import fake_stream, sleeve_world

    from ai_trader.agent import trend_sleeves as ts

    p, bars = env
    analyse, signals = sleeve_world(lambda x: 0.6)
    seen = []

    def cells(sym, t):
        seen.append((sym, t))
        return {"cell_4h": "R9", "cell_1d": "R5"}

    def prep(as_of):
        book = dm.Book(p, dm.BOOK_RUN, bars_dir=bars, journal=False)
        out = dm.prepare(as_of, paths=p, symbols=[SYM], analyse_fn=analyse, gate_fn=pass_gate, book=book, wall=as_of + timedelta(minutes=1),
                         monitor_fn=lambda t: ts.monitor(t, root=p.trend, write=False, stream_fn=fake_stream([])), signals_fn=signals, cells_fn=cells)
        return out, book

    out, book = prep(T)
    pk = (out / "PACKET.md").read_text(encoding="utf-8")
    meta = json.loads((out / "session.json").read_text(encoding="utf-8"))
    assert meta["packet_version"] == "compact-4" and meta["trend_cap"]["max_positions_per_cluster"] >= 1
    assert seen == [(SYM, T.replace(microsecond=0))]
    assert "| 4h cell R9 | daily cell R5" in pk and "one trend position" not in pk and "trend position" in pk
    rows = json.loads((out / "candidates.json").read_text(encoding="utf-8"))
    assert all(r["asset_class"] == "crypto" for r in rows)
    sub = dm.decide(out.name, take_all(out.name, [r["id"] for r in rows]), paths=p, wall=T + timedelta(minutes=10), book=book)
    assert sub["accepted"]
    out2, book2 = prep(T + timedelta(hours=4))
    pk2 = (out2 / "PACKET.md").read_text(encoding="utf-8")
    pos = book2.positions()["positions"]
    assert pos, "the taken entry should be an open position at the next session"
    assert "R now (net of fees)" in pk2 and all(f"| {dm._r_now(x)} |" in pk2 for x in pos)
    assert all(dm.net_unrealised_r(x) is not None and dm.net_unrealised_r(x) < x["unrealised_r"] for x in pos)
    assert len(pk2.splitlines()) <= 120
