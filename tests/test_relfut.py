"""RELFUT offline tests (synthetic data; no file under data/ is read)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from ai_trader.research.relfut import common as C
from ai_trader.research.relfut import data as DA
from ai_trader.research.relfut import design as DE
from ai_trader.research.relfut import stats as ST


def _weekdays(start: str, n: int) -> list[str]:
    d, out = date.fromisoformat(start), []
    while len(out) < n:
        if d.weekday() <= 4:
            out.append(d.isoformat())
        d += timedelta(days=1)
    return out


def _wk(ds: str) -> bool:
    return date.fromisoformat(ds).weekday() <= 4


def _series(n=200, seed=1):
    rng = np.random.default_rng(seed)
    ds = _weekdays("2021-01-04", n)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = c * (1 + rng.normal(0, 0.001, n))
    h = np.maximum(o, c) * 1.002
    lo = np.minimum(o, c) * 0.998
    v = np.full(n, 1000.0)
    return ds, o, h, lo, c, v


def test_day_table_validity_and_point_in_time():
    ds, o, h, lo, c, v = _series()
    t = DA.day_table(ds, o, h, lo, c, v, nyse_day=_wk)
    assert ds[-1] not in t                                     # the file's last row is invalid
    assert len(t) == len(ds) - 1 - 1 - C.EWMA_WARM             # first row has no return, warm-up, last row dropped
    k = ds[100]
    r, s = t[k]
    assert r == pytest.approx(np.log(c[100] / c[99]))
    c2 = c.copy()
    c2[150:] *= 1.5                                            # a future shock cannot change sigma at t = 100
    assert DA.day_table(ds, o, h, lo, c2, v, nyse_day=_wk)[k][1] == pytest.approx(s)
    o3, h3, lo3, c3 = o.copy(), h.copy(), lo.copy(), c.copy()
    o3[120], h3[120], lo3[120], c3[120] = o[119], h[119], lo[119], c[119]   # repeat row -> invalid, and the next return spans it
    t3 = DA.day_table(ds, o3, h3, lo3, c3, v, nyse_day=_wk)
    assert ds[120] not in t3 and ds[121] not in t3
    v4 = v.copy()
    v4[130] = 0                                                # volume 0 is valid in the registered QA, invalid in 'strict'
    assert ds[130] in DA.day_table(ds, o, h, lo, c, v4, nyse_day=_wk)
    assert ds[130] not in DA.day_table(ds, o, h, lo, c, v4, nyse_day=_wk, strict=True)


def test_values_kinds():
    tab = {"2021-06-01": (0.02, 0.01), "2021-06-02": (-0.01, 0.01)}
    z = DA.values(tab, "z2")
    assert z["2021-06-01"] == pytest.approx(4.0)
    assert DA.values(tab, "raw")["2021-06-02"] == pytest.approx(1e-4)


def test_prev_same_weekday_and_eras():
    usable = lambda x: True  # noqa: E731
    b = C.prev_same_weekday("2024-03-08", usable, {"2024-03-01"}, n=3, max_back=16)
    assert b == ["2024-02-23", "2024-02-16", "2024-02-09"]
    assert C.era_of("2022-12-30", C.REL_ERAS) == "E1" and C.era_of("2023-01-02", C.REL_ERAS) == "E2"
    assert C.era_of("2025-07-01", C.REL_ERAS) == "GAP" and C.era_of("2026-07-01", C.REL_ERAS) == "HO"
    assert C.era_of(C.FILE_END, C.REL_ERAS) is None and C.era_of("2019-06-01", C.REL_ERAS) is None
    assert C.era_of("2019-06-01", C.FOMC_ERAS) == "F1"


def _pairs(m=40, nb=8, k=1.0, seed=2):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(m):
        ev = (date(2021, 1, 4) + timedelta(days=9 * i)).isoformat()
        b = list(rng.standard_t(4, nb) ** 2)
        out.append({"event": ev, "seg": "E1", "inst": "X", "S": float(rng.standard_t(4) ** 2 * k), "b": b,
                    "base": [(date.fromisoformat(ev) - timedelta(days=7 * (j + 1))).isoformat() for j in range(nb)]})
    return out


def test_ratio_rule_month_blocks():
    pp = _pairs()
    r = ST.ratio_rule(pp, 500, 1, with_glm=False)
    assert r["rr"] == pytest.approx(sum(p["S"] for p in pp) / sum(np.mean(p["b"]) for p in pp))
    A, B, ks = ST.blocks(pp)
    assert len(ks) == r["months"] and A.sum() == pytest.approx(sum(p["S"] for p in pp))


def test_calibrated_rule_null_and_injected():
    pp = _pairs(k=1.0)
    thr = ST.thresholds(pp, 5, reps=4000)
    o = ST.oc(pp, thr, (1.0, 6.0), 5, reps=4000)
    assert o["x1.0"]["pass"] <= 0.07 and o["x1.0"]["fail"] <= 0.07
    assert o["x6.0"]["pass"] > 0.9
    big = [dict(p, S=float(np.mean(p["b"]) * 8)) for p in pp]
    r = ST.calibrated(ST.ratio_rule(big, 300, 1, with_glm=False), big, 5, reps=4000)
    assert r["pass"] and not r["fail"]


def test_design_pairs_synthetic():
    ds = _weekdays("2021-01-04", 300)
    tab = {d: (0.01 if i % 2 else -0.01, 0.01) for i, d in enumerate(ds)}
    ev = ["2021-09-10", "2021-10-08"]
    cal = ({"cpi": [], "nfp": ev, "fomc": []}, set(ev) | {"2021-09-03"})
    r = DE.pairs(["X"], ("nfp",), C.REL_ERAS, tables={"X": tab}, cal=cal)
    assert len(r["pairs"]) == 2
    p = r["pairs"][0]
    assert p["event"] == "2021-09-10" and "2021-09-03" not in p["base"] and len(p["base"]) == C.N_BASE
    assert all(date.fromisoformat(x).weekday() == 4 for x in p["base"])


def test_guards():
    with pytest.raises(PermissionError):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    with pytest.raises(PermissionError):
        C.check_read(C.ROOT / "data" / "research" / "options" / "x.parquet")
    assert str(C.guard(C.OUT / "x.json")).replace("\\", "/").endswith("data/research/relfut/x.json")


def test_later_read_refuses_early():
    from ai_trader.research.relfut import later as LA

    with pytest.raises(SystemExit):
        LA.read(as_of="2027-07-05")


def test_holm_sidak():
    h = C.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"] == pytest.approx(0.03) and h["b"] == pytest.approx(0.08) and h["c"] == pytest.approx(0.5)
    assert C.sidak(0.001, 10) == pytest.approx(1 - 0.999 ** 10)
