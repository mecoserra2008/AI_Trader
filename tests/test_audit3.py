"""Offline tests for AUDIT3 (no lake, journal or COSTAUD files needed)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from ai_trader.research.audit3 import common as C
from ai_trader.research.audit3 import stats as ST
from ai_trader.research.audit3 import tfstop as TF
from ai_trader.research.audit3 import xsv4 as XV

H = C.H1


def _line(S: int, as_of_min: float = 2.5, ok: bool = True, toks=None) -> dict:
    toks = toks or {"BTCUSDT": 0.5, "ETHUSDT": 0.6}
    t = {}
    for s, q in toks.items():
        t[s] = {"s2": 1e-5, "vol1h_pct": [0.01, 0.02, 0.1, 0.2, 0.3, q, 0.8], "har1h_pct": [0.01, 0.02, 0.1, 0.15, 0.3, q * 0.8, 0.7],
                "vol4h_pct": [0.0] * 5 + [2 * q, 3.0], "har4h_pct": [0.0] * 5 + [1.5 * q, 3.0],
                "rel24_bp": {"q10": -100.0, "q50": 0.0, "q90": 100.0}, "rel4_bp": {"q10": -50.0, "q50": 0.0, "q90": 50.0},
                "rank24": 1, "rank4": 1, "rank_lowvol": 1}
    return {"id": "xs4-" + C.dt(S).strftime("%Y%m%dT%H"), "S": C.iso(S), "as_of": C.iso(S + int(as_of_min * 60_000)), "newest_close": C.iso(S),
            "model": {"code_sha256_ok": {"a.py": True, "src/ai_trader/ml/hourly.py": ok}}, "tokens": t}


def test_xs_rule_extremes_and_labels():
    d = np.repeat(np.arange(20), 50)
    assert ST.xs_rule(np.zeros(1000), d)["pass"]
    r = ST.xs_rule(np.ones(1000), d)
    assert r["fail"] and not r["pass"] and r["label"] == "under-covers"
    y = np.zeros(1000)
    y[::10] = 1.0                                   # e = 0.10 exactly, evenly spread
    r = ST.xs_rule(y, d)
    assert not r["pass"] and r["fail"] and r["label"] == "calibrated"
    assert ST.xs_rule(np.array([]), np.array([]))["e"] is None


def test_share_arm_p_directions():
    d = np.repeat(np.arange(30), 40)
    rng = np.random.default_rng(0)
    y = (rng.random(1200) < 0.03).astype(float)
    r = ST.share_arm(y, d, 0.10)
    assert r["p_lo"] < 0.05 and r["p_hi"] > 0.5 and r["p_lo_an"] < 0.05


def test_ratio_rule():
    r = ST.ratio_rule(np.full(20, math.log(2.0)))
    assert r["pass"] and abs(r["ratio"] - 2.0) < 1e-12 and r["p_an"] == pytest.approx(0.5 ** 20)
    r = ST.ratio_rule(np.zeros(30))
    assert r["fail"] and not r["pass"]
    assert ST.ratio_rule(np.array([0.1, 0.2, 0.3]))["ratio"] is None
    lr = np.r_[np.full(10, math.log(1.6)), np.full(9, math.log(1.4))]
    r = ST.ratio_rule(lr)
    assert r["ratio"] == pytest.approx(1.6) and r["sign_k"] == 19


def test_binom_and_both_parts():
    assert ST.binom_sf(0, 5) == 1.0
    assert ST.binom_sf(5, 5) == pytest.approx(1 / 32)
    assert ST.both_parts(True, False, True, False) == ("supports", "supports", "supports")
    assert ST.both_parts(True, False, False, True)[2] == "inconclusive"
    assert ST.both_parts(False, True, False, True)[2] == "contradicts"
    assert ST.both_parts(False, False, False, True)[2] == "inconclusive"


def test_power_monotone():
    assert ST.power_xs(0.04, 0.01) > ST.power_xs(0.06, 0.01) > ST.power_xs(0.07, 0.01)
    assert ST.power_ratio(2.0, 0.05) > ST.power_ratio(1.6, 0.05) > ST.power_ratio(1.5, 0.05) - 1e-12
    assert ST.power_ratio(1.5, 0.05) == pytest.approx(0.5)


def test_perp_table_zero_quantile_and_sessions():
    S = pl.DataFrame({"symbol": ["X"] * 120 + ["Y"] * 120, "sess4": (["us_cash"] * 60 + ["weekend"] * 60) * 2,
                      "slip": [0.0] * 120 + [5.0] * 60 + [2.5] * 60})
    t = TF.perp_table(S)
    assert t["symbol"].to_list() == ["Y"] and t["lr"][0] == pytest.approx(math.log(2.0))
    t = TF.perp_table(S, off=TF.TF_CLOSED)
    assert t.height == 1
    S2 = S.with_columns(pl.lit("extended").alias("sess4"))
    assert TF.perp_table(S2).height == 0


def test_dedup_keeps_first():
    S = pl.DataFrame({"symbol": ["A"] * 4, "side": [1, 1, 1, -1], "j": [10, 10, 11, 10], "i": [5, 3, 3, 3], "k": [1.0, 2.0, 1.0, 1.0],
                      "slip": [1.0, 2.0, 3.0, 4.0]})
    d = TF.dedup(S)
    assert d.height == 3 and d.filter((pl.col("side") == 1) & (pl.col("j") == 10))["slip"][0] == 2.0


def test_day_boot_constant_ratio():
    rows = []
    for day in range(10):
        for s in ("A", "B", "C"):
            rows += [{"symbol": s, "sess4": "us_cash", "slip": 2.0, "day": day}] * 10
            rows += [{"symbol": s, "sess4": "weekend", "slip": 1.0, "day": day}] * 10
    b = TF.day_boot_median(pl.DataFrame(rows), reps=20)
    assert np.allclose(b, math.log(2.0))


def test_lines_pinned_first_and_panel():
    S0 = C.ms(2026, 11, 16)
    rows = [_line(S0, 2.6), _line(S0, 2.4, toks={"BTCUSDT": 0.9, "ETHUSDT": 0.6}), _line(S0 + H, ok=False)]
    for r in rows:
        r["_file"] = "x"
    fl = XV.first_lines(rows)
    assert len(fl) == 2 and fl[0]["tokens"]["BTCUSDT"]["vol1h_pct"][5] == 0.9      # earliest as_of wins
    assert XV.pinned(fl[0]) and not XV.pinned(fl[1])
    closes = {"BTCUSDT": {S0: 100.0, S0 + H: 101.0, S0 + 2 * H: 100.0}, "ETHUSDT": {S0: 10.0, S0 + H: 10.01}}
    T = XV.panel(fl, closes, end_ms=S0 + 2 * H)
    b = T.filter((pl.col("sym") == "BTCUSDT") & (pl.col("S") == S0))
    assert b["r1"][0] == pytest.approx(100 * math.log(1.01)) and b["y1"][0] == 1.0
    e = T.filter((pl.col("sym") == "ETHUSDT") & (pl.col("S") == S0 + H))
    assert e["y1"][0] is None                                                       # missing close: unscored, not a hit
    assert T.filter(pl.col("S") == S0)["pinned"].all() and not T.filter(pl.col("S") == S0 + H)["pinned"].any()


def test_rel24_and_parts():
    S0 = C.ms(2026, 11, 17)
    L = [_line(S0)]
    closes = {"BTCUSDT": {S0: 100.0, S0 + 24 * H: 110.0}, "ETHUSDT": {S0: 10.0, S0 + 24 * H: 10.0}}
    T = XV.token_lines(L)
    r = XV.rel24(T, closes, end_ms=S0 + 24 * H)
    m = math.log(1.1) / 2
    assert sorted(np.round(r, 6)) == sorted(np.round([1e4 * (math.log(1.1) - m), -1e4 * m], 6))
    assert list(XV.part_of(np.array([C.XS_A[0], C.XS_B[0], C.XS_END]))) == ["A", "B", "-"]


def test_stale_rows_age():
    S0 = C.ms(2026, 11, 20)
    L = [_line(S0)]
    closes = {"BTCUSDT": {S0 + k * H: 100.0 for k in range(8)}, "ETHUSDT": {S0 + k * H: 10.0 for k in range(8)}}
    st = XV.stale_rows(L, closes, S0, S0 + 5 * H)
    ages = sorted(set(st["age_min"].to_list()))
    assert ages == [0.0, 60.0, 120.0, 180.0, 240.0]
    assert st.filter(pl.col("stale"))["age_min"].min() == 180.0 and st["y1"].sum() == 0


def test_parse_card_roundtrip():
    S0 = C.ms(2026, 11, 29, 22)
    L = _line(S0)
    t = L["tokens"]["BTCUSDT"]
    txt = (f"_x. Updated 2026-11-29T22:02 UTC, forecast hour S = {C.iso(S0)[:16]} UTC._\n\n"
           f"| BTCUSDT | btc | -100 / +0 / +100 | 1 | 1 | 1 | {t['vol1h_pct'][3]:.2f} / {t['vol1h_pct'][5]:.2f} | {t['har1h_pct'][3]:.2f} / {t['har1h_pct'][5]:.2f} |\n")
    S, rows = XV.parse_card(txt)
    assert S == "2026-11-29T22:00" and len(rows) == 1
    r = XV.card_vs_journal(txt, {L["id"]: [L]})
    assert r["equal"] == 1 and r["rows"] == 1


def test_guard_refuses_outside():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.parquet")
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "config" / "x.yaml")


def test_later_pins_cover_sources():
    from ai_trader.research.audit3 import later as LT

    p = LT.pins()
    assert "costaud.measure.stop_rows" in p and "audit3.later.tfstop_l" in p and all(len(v) == 64 for v in p.values())
    assert LT.PINS == p, "later.PINS must equal pins() (frozen at registration)"
    with pytest.raises(SystemExit):
        LT.tfstop_l(now=C.dt(C.ms(2027, 1, 15)))
