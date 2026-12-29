"""PKTAUD offline tests: cost primitives against the live functions, inference helpers, guards and parsers."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ai_trader.research.pktaud import common as C


def test_tier_from_boundaries():
    assert C.tier_from(10, 100e6) == "liquid"
    assert C.tier_from(11, 100e6) == "mid"
    assert C.tier_from(50, 20e6) == "mid"
    assert C.tier_from(51, 20e6) == "illiquid"
    assert C.tier_from(5, 2.9e6) is None
    assert C.tier_from(float("nan"), 1e9) is None
    assert C.tier_from(None, 1e9) is None


def test_r_engine_equals_live_net_r():
    from ai_trader.agent import trend_sleeves as TS

    rng = np.random.default_rng(0)
    for _ in range(200):
        side = int(rng.choice([-1, 1]))
        e = float(rng.uniform(0.1, 5e4))
        st = e * math.exp(-side * rng.uniform(0.01, 0.1))
        x = e * math.exp(rng.normal(0, 0.05))
        assert abs(C.r_engine(side, e, st, x) - TS.net_r(side, e, st, x, "peg")) < 1e-12


def test_r_measured_reduces_to_engine(monkeypatch):
    monkeypatch.setattr(C, "PEG_SLIP", {t: C.ENGINE["peg_slip"] for t in C.TIERS})
    monkeypatch.setattr(C, "TAKER_SLIP", {t: C.ENGINE["slip"] for t in C.TIERS})
    monkeypatch.setattr(C, "STOP_MEAN", {t: C.ENGINE["slip"] for t in C.TIERS})
    for why in ("stop", "signal"):
        assert abs(C.r_measured(1, 100.0, 95.0, 103.0, why, "mid") - C.r_engine(1, 100.0, 95.0, 103.0)) < 1e-15
        assert abs(C.r_measured(-1, 100.0, 105.0, 97.0, why, "liquid") - C.r_engine(-1, 100.0, 105.0, 97.0)) < 1e-15


def test_r_measured_direction():
    # dearer costs lower R; a stop exit pays the tape mean instead of the taker slip
    base = C.r_engine(1, 100.0, 94.0, 106.0)
    assert C.r_measured(1, 100.0, 94.0, 106.0, "signal", "illiquid") < base
    assert C.r_measured(1, 100.0, 94.0, 106.0, "signal", "illiquid", slip_override=10.0) < C.r_measured(1, 100.0, 94.0, 106.0, "signal", "illiquid")


def test_net_er_bracket_matches_session():
    from ai_trader.agent.session import net_er

    c = SimpleNamespace(take_profit=110.0, expected_r=None, entry_type="pegged_limit", entry=100.0, stop=96.0, p_quant=0.3)
    mine = C.net_er_bracket(0.3, 100.0, 96.0, 110.0, C.ENGINE["maker"] + C.ENGINE["peg_slip"], C.ENGINE["taker"] + C.ENGINE["slip"])
    assert abs(mine - net_er(c)) < 1e-12


def test_max_loss_matches_costaud_port():
    from ai_trader.research.costaud import common as CA

    a = C.max_loss_usd(2.0, 10.0, 9.5, 2.0, 1.3, 5.5, 25.0)
    b = CA.max_loss_usd(2.0, 10.0, 9.5, "crypto", 25.0)
    assert abs(a - b) < 1e-12


def test_tost_and_one_sided():
    rng = np.random.default_rng(3)
    g = np.repeat(np.arange(40), 25)
    assert C.tost(rng.normal(0, 0.002, 1000), g, 0.02)["pass"]
    f = C.tost(0.06 + rng.normal(0, 0.002, 1000), g, 0.02)
    assert f["fail"] and not f["pass"]
    o = C.one_sided_gt(np.full(50, 2.0), np.repeat(np.arange(5), 10), 0.5)
    assert abs(o["p_gt"] - 1 / 2001) < 1e-12
    assert C.tost(np.array([]), np.array([]), 0.02)["n"] == 0


def test_holm_sidak():
    h = C.holm({"a": 0.01, "b": 0.04, "c": None})
    assert abs(h["a"] - 0.02) < 1e-12 and abs(h["b"] - 0.04) < 1e-12 and h["c"] is None
    assert C.sidak(0.0, 100) == 0.0 and abs(C.sidak(0.01, 1) - 0.01) < 1e-12


def test_cluster_bootstrap_cr1():
    y = np.array([1.0, 1.0, 3.0, 3.0])
    g = np.array([0, 0, 1, 1])
    c = C.cr1_mean(y, g)
    assert c["G"] == 2 and abs(c["mean"] - 2.0) < 1e-12 and c["se"] > 0
    d = C.cluster_boot_means(y, g, reps=200)
    assert set(np.round(np.unique(d), 6)) <= {1.0, 2.0, 3.0}


def test_guard_refuses_protected_paths(tmp_path):
    for bad in ("data/lake/x.parquet", "config/risk.yaml", "data/live/state.json", "data/sessions/S1/x.json"):
        with pytest.raises(PermissionError):
            C.guard(C.ROOT / bad)
    assert C.guard(tmp_path / "ok" / "x.json").parent.exists()


def test_packet_line_parsers():
    from ai_trader.research.pktaud import packets as P

    m = P.CELL_LINE.match("- ADAUSDT 0.123 | bar 2026-12-29 11:00 | cell R7 grind down")
    assert m and m.group(1) == "ADAUSDT" and m.group(2) == "R7"
    r = P.RULE_LINE.match("[B] R-TREND-1 (avoid): WHEN a zoo_ensemble ...")
    assert r and r.group(2) == "R-TREND-1"
    assert P.rule_ids(["[C] R-BOS-4 (expect): x", "junk", "[A] R-PX-10 (prefer): y"]) == ["R-BOS-4", "R-PX-10"]


def test_entry_bps_and_stop_constants():
    from ai_trader.research.pktaud import checks as K

    assert K._entry_bps("pegged_limit", None) == 3.3 and K._entry_bps("pegged_limit", "mid") == 5.5
    assert K._entry_bps("market", "liquid") == 6.0 and K._entry_bps("limit", "mid") == 2.0
    assert 1.0 < C.STOP_MEAN["liquid"] < 1.3 and 4.5 < C.STOP_MEAN["mid"] < 4.7 and 5.5 < C.STOP_MEAN["illiquid"] < 5.7
    assert Path(C.__file__).name == "common.py"
