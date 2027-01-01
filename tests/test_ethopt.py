"""Offline tests for ETHOPT (no data files read)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from ai_trader.research.ethopt import build as B
from ai_trader.research.ethopt import common as C
from ai_trader.research.ethopt import premise as P
from ai_trader.research.ethopt import stats as ST


def _cal(fomc=(), every=(), cpi=(), nfp=()):
    return {"fomc_all": sorted(fomc), "fomc": sorted(fomc), "every": set(every) | set(fomc) | set(cpi) | set(nfp),
            "cpi": sorted(cpi), "nfp": sorted(nfp)}


def _rows(D, w_e=2e-3, ks=(-2, -1, 1, 2), w=1e-3):
    rows = {D: {"w1": w_e, "rv1": 1e-3}}
    for k in ks:
        rows[D + timedelta(days=7 * k)] = {"w1": w, "rv1": 1e-3}
    return rows


def test_guard_refuses_option_files_and_lake():
    for p in ("data/research/options_eth/x.parquet", "data/research/options/x.parquet", "data/lake/x.parquet",
              "data/research/deribit_ticks/eth/x.parquet", "data/research/opx/raw/opt/x.parquet", "data/research/optrel/x.json"):
        with pytest.raises(PermissionError):
            C.guard(C.ROOT / p)


def test_segments_and_window():
    assert C.seg_of(date(2024, 11, 21)) == "IS"
    assert C.seg_of(date(2026, 6, 30)) == "IS"
    assert C.seg_of(date(2026, 7, 1)) == "HO"
    assert C.seg_of(date(2024, 11, 20)) is None


def test_events_fomc_kind_lev_and_relabel():
    D = date(2025, 3, 19)                             # a Wednesday FOMC
    cal = _cal(fomc=[D])
    ev = C.events("fomc", _rows(D), cal)["events"]
    assert len(ev) == 1 and ev[0]["seg"] == "IS"
    assert ev[0]["lev"] == pytest.approx(np.log(2.0))
    masked = C.events("fomc", _rows(D), cal, with_event=False)["events"][0]
    assert "lev" not in masked and "w_e" not in masked
    # outside the ETH window -> dropped
    D0 = date(2024, 11, 7)
    assert not C.events("fomc", _rows(D0), _cal(fomc=[D0]))["events"]


def test_rule_passes_large_bump_and_not_null():
    rng = np.random.default_rng(0)
    q_null, q_bump = [], []
    for i in range(18):
        D = date(2025, 1, 6) + timedelta(days=7 * i)
        wm = list(np.exp(rng.normal(-7, 0.3, 6)))
        q_null.append({"event": D, "wm": wm, "lev": float(rng.normal(0, 0.3))})
        q_bump.append({"event": D, "wm": wm, "lev": 0.8 + float(rng.normal(0, 0.1))})
    rb = ST.seg_rule(q_bump, "cpi", "IS", C.MIN_EV_IS, nb=500)
    assert rb["pass"] and not rb["fail"] and rb["p_cal"] < 0.01
    few = ST.seg_rule(q_bump[:4], "cpi", "IS", C.MIN_EV_IS, nb=500)
    assert not few["pass"]                             # fewer than 5 IS events cannot pass


def test_verdict_two_part():
    R = {"IS": {"pass": True, "fail": False, "p_cal": 0.01, "n": 18}, "HO": {"pass": False, "fail": False, "p_cal": 0.3, "n": 6}}
    v = ST.verdict(R)
    assert v["llm_in_sample"] == "supports" and v["clean_holdout"] == "inconclusive"
    R["HO"]["fail"] = True
    assert ST.verdict(R)["clean_holdout"] == "contradicts"
    R["HO"].update({"fail": False, "pass": True, "n": 1})
    assert ST.verdict(R)["clean_holdout"] == "inconclusive"   # fewer than 2 HO events


def test_placebo_sim_size_on_exchangeable_days():
    rng = np.random.default_rng(1)
    pools = []
    for _ in range(12):
        pool = []
        for j in range(40):
            wm = list(np.exp(rng.normal(-7, 0.3, 6)))
            pool.append({"event": date(2025, 1, 1) + timedelta(days=j), "wm": wm,
                         "lev": float(np.log(np.exp(rng.normal(-7, 0.3))) - np.mean(np.log(wm)))})
        pools.append(pool)
    r = P.placebo_sim(pools, seed=5, sims=200, reps=500)
    assert r["b0.0"]["pass_rate"] <= 0.12
    assert r["b0.4"]["pass_rate"] > r["b0.1"]["pass_rate"]


def test_source_label():
    keys = {(date(2025, 1, 1), 7)}
    assert B.source_label(date(2025, 1, 1), 7, keys) == "optw2<-options_eth"
    assert B.source_label(date(2026, 12, 24), 7, keys) == "svix_ext<-deribit_ticks_eth"
    assert B.source_label(None, None, keys) == "none"
