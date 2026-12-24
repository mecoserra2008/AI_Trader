"""Book v1 (H-BOOKV1-F / H-BOOKV1-Fb): construction, overlays, kill-rule helpers and the idempotent forward cycle."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.bookv1 import forward as F
from ai_trader.research.bookv1 import spec as SP


def _v(cl, n=400, seed=0, start="2025-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="D")
    cols = SP.all_streams(cl)
    return pd.DataFrame(rng.standard_normal((n, len(cols))) * SP.TGT, index=idx, columns=cols)


def test_clusters_variants():
    assert len(SP.clusters("v1")[SP.CRYPTO]) == 7 and SP.TRB in SP.clusters("v1")[SP.CRYPTO]
    assert SP.TRB not in SP.clusters("v1P")[SP.CRYPTO] and len(SP.clusters("v1P")[SP.CRYPTO]) == 6
    assert all(s.startswith("XTA|C|") for s in SP.clusters("v1_xta")[SP.CRYPTO] if s != SP.TRB)
    assert "CARRY" not in SP.clusters("v1_nocarry")
    assert SP.base_variant("v1bP") == "v1P" and SP.base_variant("v1b_wfgate") == "v1" and SP.notional_of("v1b") == ("CARRY",)
    assert SP.notional_of("v1P") == ()
    for cl in (SP.clusters("v1"), SP.clusters("v1P")):
        assert abs(sum(cl[SP.CRYPTO].values()) - 1) < 1e-12


def test_compose_identities_and_caps():
    cl = SP.clusters("v1")
    bk = SP.compose(_v(cl), cl)
    s = sum(bk[f"contrib_{k}"] for k in cl)
    assert np.allclose(bk["book"], s)
    assert (bk["e_CRYPTO"] <= SP.CRYPTO_CAP + 1e-12).all()
    assert (bk[[f"L_{k}" for k in cl]] <= SP.LEV_CAP + 1e-12).all().all() and (bk["M"] <= SP.LEV_CAP + 1e-12).all()
    assert np.allclose(bk["e_FUT"], bk["M"] / 3)
    late = bk.iloc[200:]
    assert 0.05 < late["book"].std() * np.sqrt(365) < 0.2           # near the 10 % target with uncorrelated clusters


def test_multipliers_are_lagged():
    cl = SP.clusters("v1P")
    V = _v(cl)
    a = SP.compose(V, cl)
    V2 = V.copy()
    V2.iloc[-1] *= 50
    b = SP.compose(V2, cl)
    cols = ["M"] + [f"L_{k}" for k in cl] + [f"e_{k}" for k in cl]
    assert np.allclose(a[cols].iloc[-1], b[cols].iloc[-1])
    assert not np.isclose(a["book"].iloc[-1], b["book"].iloc[-1])


def test_overlay_only_cuts_crypto():
    cl = SP.clusters("v1P")
    V = _v(cl)
    one = SP.compose(V, cl, g=pd.DataFrame(1.0, index=V.index, columns=list(cl[SP.CRYPTO])))
    assert np.allclose(one["book_ov"], one["book"])
    half = SP.compose(V, cl, g=pd.DataFrame(0.5, index=V.index, columns=list(cl[SP.CRYPTO])))
    assert np.allclose(half["contrib_CRYPTO_ov"], 0.5 * half["contrib_CRYPTO"])
    assert np.allclose(half["contrib_FUT_ov"], half["contrib_FUT"]) and np.allclose(half["M"], one["M"])
    big = SP.compose(V, cl, g=pd.DataFrame(3.0, index=V.index, columns=list(cl[SP.CRYPTO])))   # clipped to 1
    assert np.allclose(big["book_ov"], big["book"])


def test_notional_carry_v1b():
    cl = SP.clusters("v1")
    V = _v(cl)
    raw = V * 0.01
    a = SP.compose(V, cl, notional=SP.NOTIONAL_B, raw=raw)
    assert np.allclose(a["contrib_CARRY"], raw[SP.CARRY] / 3) and (a["L_CARRY"] == 1).all()
    raw2 = raw.copy()
    raw2[SP.CARRY] *= 100
    b = SP.compose(V, cl, notional=SP.NOTIONAL_B, raw=raw2)
    assert np.allclose(a["M"], b["M"])                              # carry is outside the vol multipliers
    V3 = V.copy()
    V3[SP.CARRY] *= 100
    c = SP.compose(V3, cl, notional=SP.NOTIONAL_B, raw=raw)
    assert np.allclose(a["book"], c["book"])                         # its vol-scaled series is not used at all


def test_active_gate_switches_streams_off():
    cl = SP.clusters("v1")
    V = _v(cl)
    act = pd.DataFrame(False, index=V.index, columns=SP.all_streams(cl))
    bk = SP.compose(V, cl, active=act)
    assert np.allclose(bk["book"], 0.0)


def test_drawdown_helpers():
    r = pd.Series([0.1, -0.5, 0.2, 0.0], index=pd.date_range("2025-01-01", periods=4))
    assert SP.max_dd(r) == pytest.approx(-0.5)
    assert SP.max_dd([]) == 0.0
    x = pd.Series([0.0] * 10 + [-0.1] + [0.0] * 10, index=pd.date_range("2025-01-01", periods=21))
    w = SP.rolling_window_maxdd(x, 5)
    assert w.min() == pytest.approx(-0.1) and len(w) == 17
    assert SP.dd_p95(x, 5) == pytest.approx(0.1)


def test_first_n_mean():
    idx = pd.date_range("2025-01-01", periods=4)
    n = pd.Series([40, 0, 50, 30], index=idx)
    r = pd.Series([-4.0, 0.0, 10.0, 30.0], index=idx)
    cnt, mu = SP.first_n_mean(n, r, 100)
    assert cnt == 120 and mu == pytest.approx(36 / 120)             # the day crossing 100 is included whole
    assert SP.first_n_mean(n, r, 1000) == (120, pytest.approx(36 / 120))
    assert SP.first_n_mean(n * 0, r, 100) == (0, None)


def test_finalisable_and_side():
    d, today = pd.Timestamp("2026-12-24"), pd.Timestamp("2026-12-26")
    ok, miss = SP.finalisable(d, {"a": pd.Timestamp("2026-12-24"), "b": pd.Timestamp("2026-12-25")}, today)
    assert ok and miss == []
    ok, miss = SP.finalisable(d, {"a": pd.Timestamp("2026-12-23"), "b": None}, today)
    assert not ok and miss == ["a", "b"]
    ok, miss = SP.finalisable(d, {"a": None}, pd.Timestamp("2026-12-27"))
    assert ok and miss == ["a"]
    assert SP.infer_side(0.3, 0.01) == 1 and SP.infer_side(0.3, -0.01) == -1 and SP.infer_side(-0.2, -0.02) == 1
    assert SP.infer_side(0.0, 0.01) is None and SP.infer_side(0.1, float("nan")) is None


def test_shadow_overlay_selection():
    d = pd.Timestamp("2026-12-24")

    def row(as_of, ls, cls, sc):
        return {"as_of": as_of, "shadow": {"ls_mkt": ls, "scale_mult": sc, "f4": {"class": cls}}}

    rows = [row("2026-12-23T20:09:38+00:00", 2.0, "T1", 0.9), row("2026-12-23T20:09:38+00:00", 2.0, "T23", 0.7),
            row("2026-12-23T16:09:38+00:00", 0.0, "T1", 0.5), row("2026-12-24T00:09:00+00:00", 3.0, "T1", 0.1)]
    sh = F.shadow_overlay(d, rows)
    assert sh["run_as_of"].startswith("2026-12-23T20:09:38") and sh["ls_mkt"] == 2.0
    assert sh["scale"] == {"T1": 0.9, "T23": 0.7}
    assert sh["crowd_long"] == pytest.approx(1 - (2.0 - 1.0) / 1.5)
    assert F.shadow_overlay(d, [row("2026-12-23T08:00:00+00:00", 2.0, "T1", 0.9)]) is None     # older than 12 h
    assert F.shadow_overlay(d, [row("2026-12-24T00:00:01+00:00", 2.0, "T1", 0.9)]) is None     # not before the day


class _FakeBX:
    def __init__(self, tmp, marks):
        self._m = marks
        self.WORK = tmp / "work"
        self.PROD = tmp / "producible.json"
        self.CYCLES = tmp / "bx_cycles.jsonl"
        fams = {s: ("TRENDSR-FUT" if s == SP.FUT else "CARRY" if s == SP.CARRY else "WS16-SPEC") for s in SP.all_streams(SP.clusters("v1P"))}
        self.PROD.write_text(json.dumps({"streams": {s: {"family": f} for s, f in fams.items()}}), encoding="utf-8")
        runs = [{"family": f, "ok": True} for f in set(fams.values())]
        self.CYCLES.write_text("\n".join(json.dumps({"ts": f"2026-12-{d}T23:40:00+00:00", "runs": runs, "failed": []}) for d in (25, 26, 27)) + "\n",
                               encoding="utf-8")

    def read_marks(self):
        return self._m

    def pit_returns(self, m):
        days = pd.date_range("2026-12-23", "2026-12-27")
        rng = np.random.default_rng(1)
        return pd.DataFrame(rng.standard_normal((len(days), len(SP.all_streams(SP.clusters("v1P"))))) * 0.002, index=days,
                            columns=SP.all_streams(SP.clusters("v1P")))


def test_forward_cycle_idempotent(tmp_path, monkeypatch):
    sids = SP.all_streams(SP.clusters("v1P"))
    marks = pd.DataFrame([{"sid": s, "day": "2026-12-27"} for s in sids if s != SP.FUT] + [{"sid": SP.FUT, "day": "2026-12-25"}])
    bx = _FakeBX(tmp_path, marks)
    for name in ("BOOK_MARKS", "EXITS", "CYCLES", "STATUS", "LATEST_MD"):
        monkeypatch.setattr(F, name, tmp_path / getattr(F, name).name)
    monkeypatch.setattr(F, "FWD", tmp_path)
    monkeypatch.setattr(F, "_bx", lambda: bx)
    monkeypatch.setattr(F, "frozen", lambda: {"crypto_cap": SP.CRYPTO_CAP, "kill": {"K1_first_n": 100, "K1_mean_R": -0.3, "K2_dd_mult": 2.0, "K3_days": 3},
                                              "dd_p95_182d_IS_v1P": 0.5, "dd_p95_182d_IS_v1bP": 0.07})
    idx = pd.date_range("2024-01-01", "2026-12-22")
    rng = np.random.default_rng(2)
    W = pd.DataFrame(rng.standard_normal((len(idx), len(sids))) * 0.01, index=idx, columns=sids)
    meta = pd.DataFrame({"calendar": ["crypto"] * len(sids)}, index=sids)

    def hist(pit, s, end):
        H = pd.concat([W[s], pit.reindex(columns=s).fillna(0.0)])
        return H.reindex(pd.date_range(H.index.min(), max(end, H.index.max()))).fillna(0.0), meta.loc[s]

    monkeypatch.setattr(F, "history", hist)
    monkeypatch.setattr(F, "coin_dlogp", lambda days, now: {c: {} for c in SP.COINS})
    monkeypatch.setattr(F, "shadow_overlay", lambda d, rows=None: None)
    monkeypatch.setattr(F, "spec_a_exits", lambda lm: [{"sym": "BTCUSDT", "day": "2026-12-25", "n_exit": 1.0, "r_exit": -1.0}])
    now = datetime(2026, 12, 28, 23, 50, tzinfo=UTC)
    out1 = F.cycle(now)
    # FUT marked to 12-25 only: 12-24 and 12-25 final; 12-26 waits (now - d = 2 days); with the wait rule 12-26 is not final yet
    assert out1["finalised"] == ["2026-12-24", "2026-12-25"] and out1["pending_from"] == "2026-12-26" and out1["exits_added"] == 1
    out2 = F.cycle(now)
    assert out2["finalised"] == [] and out2["exits_added"] == 0
    rows = F._jsonl(F.BOOK_MARKS)
    assert [r["day"] for r in rows] == ["2026-12-24", "2026-12-25"]
    for r in rows:
        assert set(r["books"]) == {"v1", "v1b"} and r["books"]["v1"]["raw"] == pytest.approx(sum(r["books"]["v1"]["contrib"].values()))
        assert r["books"]["v1b"]["contrib"]["CARRY"] == pytest.approx(r["r"][SP.CARRY] / 3)
        assert any("TRB" in f for f in r["flags"])
    out3 = F.cycle(datetime(2026, 12, 29, 23, 50, tzinfo=UTC))       # 12-26 now 3 days old -> final with FUT flagged missing
    assert out3["finalised"][0] == "2026-12-26"
    r26 = next(r for r in F._jsonl(F.BOOK_MARKS) if r["day"] == "2026-12-26")
    assert r26["missing"] == [SP.FUT]
    st = json.loads(F.STATUS.read_text(encoding="utf-8"))
    assert st["kill_rules"]["K3_producers"][SP.TRB]["flag"] is True and "K2_book_dd_v1b" in st["kill_rules"]
