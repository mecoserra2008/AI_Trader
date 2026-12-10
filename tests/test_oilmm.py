"""OILMM (H-OILMM-1..6): recorder parsing, lead-lag estimator, one-leg rule, replay variants."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ai_trader.research.oilmm import basis as B
from ai_trader.research.oilmm import mmeval as M
from ai_trader.research.oilmm import recorder as R


def test_component_row_orders_pyth_by_contract_month():
    js = {"retCode": 0, "time": 2000, "result": {"lastPrice": "82.1", "updateTime": "1990", "components": [
        {"exchange": "Pyth", "spotPair": "Commodities.CLLG7/USD", "price": "81.75"},
        {"exchange": "Pyth", "spotPair": "Commodities.CLLF7/USD", "price": "82.58"},
        {"exchange": "Hyperliquid_Oracle", "spotPair": "CL/USD", "price": "82.08"},
        {"exchange": "Binance_Index", "spotPair": "clusdt", "price": "82.12"},
        {"exchange": "Binance_Futures", "spotPair": "clusdt", "price": "82.01"},
        {"exchange": "Bybit_Futures", "spotPair": "CLUSDT", "price": "82.01"}]}}
    r = R.component_row(js)
    assert r["pyth_f"] == 82.58 and r["pyth_g"] == 81.75
    assert r["hl"] == 82.08 and r["bn_idx"] == 82.12 and r["by_fut"] == 82.01
    assert r["update_ms"] == 1990 and r["server_ms"] == 2000 and r["index"] == 82.1
    # a year roll orders Z6 before F7
    assert R._month_key("Commodities.CLLZ6/USD") < R._month_key("Commodities.CLLF7/USD")


def test_hy_xcorr_finds_the_lead():
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.integers(50, 400, 6000)).astype(float)
    p = np.cumsum(rng.normal(0, 1e-4, len(t)))
    lead = 700.0
    # b follows a 700 ms later, observed on its own irregular clock
    tb = np.sort(rng.uniform(t[0] + lead, t[-1], 5000))
    pb = np.interp(tb - lead, t, p) + 0.0
    lags = np.arange(-2000, 2001, 100)
    hy = B.hy_xcorr(t, p, tb, pb, lags)
    assert abs(lags[int(np.argmax(hy))] - lead) <= 200


def test_half_life_and_nymex_hours():
    h = B.half_life(0.5, 0.01)
    assert abs(h["hl"] - 1.0) < 1e-12 and h["lo"] < 1.0 < h["hi"]
    assert math.isinf(B.half_life(1.01, 0.01)["hl"])
    ts = pd.to_datetime(["2026-12-10T14:00Z", "2026-12-10T22:30Z", "2026-12-12T12:00Z", "2026-12-13T23:30Z", "2026-12-11T22:10Z"], utc=True)
    ts = (ts - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1ms")
    assert B.nymex_open(np.asarray(ts)).tolist() == [True, False, False, True, False]


def test_one_leg_rule_pays_only_when_the_reference_leads():
    # the perp copies the reference 2 s later; the rule sees the reference instantly -> positive gross
    t = np.arange(0, 600_000, 100)
    ref = 80 * np.exp(np.cumsum(np.where(np.arange(len(t)) % 200 == 0, 0.001, 0.0)))
    perp_mid = np.interp(t - 2000, t, ref)
    bid, ask = perp_mid - 0.005, perp_mid + 0.005
    r = B.one_leg_rule(t, ref, t, perp_mid, t, bid, ask, t[t > 5000][::1], 4.0, 5000, lat_ms=150, fee_bp=0.0)
    assert r["n"] > 0 and r["mean_gross_bp"] > 0
    # no lead: nothing to trade
    r0 = B.one_leg_rule(t, ref, t, ref, t, ref - 0.005, ref + 0.005, t[t > 5000], 4.0, 5000)
    assert r0["n"] == 0


def test_replay_variants_reanchor_levels_and_keep_short_only():
    v = M.variants_json(86.1)["variants"]
    p = next(x for x in v if x["name"] == "P")
    b = p["overrides"]["bias"]["CLUSDT"]
    assert b["short_only"] is True and abs(b["stop_above"] - round(86.1 * 84.5 / 82, 2)) < 1e-9
    assert abs(b["off_below"] - round(86.1 * 77 / 82, 2)) < 1e-9
    sym = next(x for x in v if x["name"] == "SYM")
    assert not sym["overrides"]["bias"]["CLUSDT"].get("short_only", False)
    assert all(x["config"] == M.CFG for x in v)


def test_hour_block_bootstrap_and_inventory_path():
    x = np.r_[np.full(50, 1.0), np.full(50, 2.0)]
    blocks = np.r_[np.zeros(50), np.ones(50)]
    r = M.hour_block_boot(x, blocks, n=200)
    assert r["mean"] == 1.5 and r["p_le0"] == 0.0
    d0 = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp() * 1000)
    f = pd.DataFrame({"ts": [d0 + 43_200_000], "pos_after": [-0.5], "mid": [80.0]})
    bars = pd.DataFrame({"ts": [d0, d0 + 60_000], "close": [80.0, 80.0]})
    inv = M.inventory_path(f, bars, "2026-12-01")
    assert abs(inv["avg_qty"] + 0.5) < 1e-12 and inv["max_pos_qty"] == 0.0


def test_stage_controller_ladder_and_no_loosening():
    import importlib.util
    from pathlib import Path

    import yaml

    p = Path(__file__).resolve().parents[1] / "scripts" / "oilmm_stage.py"
    spec = importlib.util.spec_from_file_location("oilmm_stage", p)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    text = (p.parents[1] / "config" / "mm_oil_short.yaml").read_text(encoding="utf-8")
    base = yaml.safe_load(text)["bias"]
    assert S.stage_for("CLUSDT", 81.0)[0] == "S1" and S.stage_for("CLUSDT", 79.0)[0] == "S2"
    assert S.stage_for("CLUSDT", 77.5)[0] == "S3" and S.stage_for("CLUSDT", 77.0)[0] == "S4"
    assert S.stage_for("BZUSDT", 85.0)[0] == "S2"  # BZ = CL + 6
    t4, ch = S.plan(text, {"CLUSDT": 76.5, "BZUSDT": 82.0})
    y = yaml.safe_load(t4)["bias"]
    for sym in ("CLUSDT", "BZUSDT"):
        assert y[sym]["no_add"] is True and y[sym]["target_usd"] == 0 and y[sym]["max_short_usd"] == 90
        # hard levels and flags untouched
        for k in ("stop_above", "off_below", "short_only", "max_long_usd"):
            assert y[sym][k] == base[sym][k]
    # never loosens by itself; --allow-up does
    t_back, _ = S.plan(t4, {"CLUSDT": 83.0, "BZUSDT": 90.0})
    assert yaml.safe_load(t_back)["bias"]["CLUSDT"]["no_add"] is True
    t_up, _ = S.plan(t4, {"CLUSDT": 83.0, "BZUSDT": 90.0}, allow_up=True)
    assert yaml.safe_load(t_up)["bias"]["CLUSDT"]["no_add"] is False
    # the rest of the file is byte-identical outside the two bias entries
    assert t4.split("\nbias:")[0] == text.split("\nbias:")[0]
