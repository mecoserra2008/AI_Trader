"""Book v1c' forward (H-BOOKV1-FcP, block V1CPRIME): construction = v1c, Fc / Fb untouched, first-seen ledger, entry rule,
empty slot, idempotent cycle. Offline (synthetic inputs; the frozen-hash test skips when the local frozen files are absent)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ai_trader.research.bookv1 import forward_prime as FP
from ai_trader.research.bookv1 import spec as SP
from ai_trader.research.bookx import streams as ST

LEDGER = ("ZECUSDT", "XRPUSDT", "HYPEUSDT")
BXC = ("BTCUSDT", "ETHUSDT", "SOLUSDT")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------------- registration constants
def test_registered_constants():
    assert FP.SET_2027H1 == ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ZECUSDT", "XRPUSDT", "HYPEUSDT")
    assert FP.FORWARD_START == pd.Timestamp("2026-12-28") and FP.READ_DAY == pd.Timestamp("2027-06-26")
    assert len(pd.date_range(FP.FORWARD_START, FP.READ_DAY)) == 181
    assert abs(FP.K2_MULT * FP.P95 - 0.1811387) < 1e-7 and FP.W1_MULT == 1.0
    assert FP.HYP == "H-BOOKV1-FcP"
    p = ST.ROOT / "research" / "hypotheses_pending" / "V1CPRIME.yaml"
    txt = p.read_text(encoding="utf-8")
    assert "0.1811387" in txt and "BTCUSDT, ETHUSDT, SOLUSDT, ZECUSDT, XRPUSDT, HYPEUSDT" in txt


# ---------------------------------------------------------------------- Fc / Fb untouched
def test_fc_fb_code_matches_frozen_hashes():
    """The frozen Fc / Fb specs record the sha256 of their code; this module must not have changed any of it."""
    found = 0
    for f in ("frozen_spec_v1c.json", "frozen_spec.json"):
        p = ST.R / "bookv1" / f
        if not p.exists():
            continue
        found += 1
        for path, h in json.loads(p.read_text(encoding="utf-8"))["code_sha256"].items():
            assert _sha(ST.ROOT / path) == h, f"{path} differs from the hash frozen in {f}"
    if not found:
        pytest.skip("frozen Fc / Fb specs not present locally")


def test_module_writes_only_its_own_dir():
    assert FP.OUT.name == "bookv1_prime" and FP.OUT != ST.R / "bookv1"
    P = FP.paths()
    assert all(ST.R / "bookv1" not in [*p.parents, p] for p in P.values())


# ---------------------------------------------------------------------- construction
def _V(cols, n=300, seed=0, start="2026-01-01"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="D")
    return pd.DataFrame(rng.standard_normal((n, len(cols))) * SP.TGT, index=idx, columns=cols)


def test_compose_prime_with_the_six_equals_v1c():
    """v1c = v1b book - contrib_CARRY (carry notional, outside M) == compose_prime with the same coins (carry = 0)."""
    cl = SP.clusters("v1P")                       # the forward v1b clusters (six WS16 coins, FUT, CARRY)
    V = _V(SP.all_streams(cl), seed=1)
    raw = _V(SP.all_streams(cl), seed=2)          # any carry raw return: it must not matter
    ref = SP.compose(V, cl, crypto_cap=SP.CRYPTO_CAP, notional=SP.NOTIONAL_B, raw=raw)
    v1c = ref["book"] - ref["contrib_CARRY"]
    got = FP.compose_prime(V.drop(columns=[SP.CARRY]), coins=SP.COINS)
    assert np.allclose(got["v1cp"].to_numpy(), v1c.to_numpy(), atol=1e-15, rtol=0)
    assert np.allclose(got["M"], ref["M"]) and np.allclose(got["e_FUT"], got["M"] / 3)


def test_empty_slot_is_zero_and_ignores_values():
    cols = [FP.sid(c) for c in FP.SET_2027H1] + [SP.FUT]
    V = _V(cols, seed=3)
    A = pd.DataFrame(True, index=V.index, columns=cols)
    A[FP.sid("ZECUSDT")] = False
    a = FP.compose_prime(V, active=A)
    V2 = V.copy()
    V2[FP.sid("ZECUSDT")] *= 100
    b = FP.compose_prime(V2, active=A)
    V3 = V.copy()
    V3[FP.sid("ZECUSDT")] = 0.0
    c = FP.compose_prime(V3)
    assert np.allclose(a["v1cp"], b["v1cp"]) and np.allclose(a["v1cp"], c["v1cp"])
    assert np.allclose(FP.clusters_prime()[SP.CRYPTO][FP.sid("ZECUSDT")], 1 / 6)


def test_active_mask_rules():
    idx = pd.date_range("2026-12-01", "2027-01-10")
    ent = {FP.sid("XRPUSDT"): "2026-12-28", FP.sid("ZECUSDT"): "2027-01-05"}
    A = FP.active_mask(idx, FP.SET_2027H1, ent, BXC)
    assert A[FP.sid("BTCUSDT")].all() and A[SP.FUT].all()
    assert A[FP.sid("XRPUSDT")].all()                                   # entered at FORWARD_START: history counts (as Fc)
    z = A[FP.sid("ZECUSDT")]
    assert not z.loc[:"2027-01-04"].any() and z.loc["2027-01-05":].all()  # late entry: no back history in the composite
    assert not A[FP.sid("HYPEUSDT")].any()                             # never entered: empty


# ---------------------------------------------------------------------- ledger
def _ser(days, vals):
    return pd.Series(vals, index=pd.DatetimeIndex(pd.to_datetime(days)), dtype=float)


def test_entry_rule_first_markable_cycle_and_late_entry():
    ent, state = {}, {}
    s = {FP.sid("XRPUSDT"): _ser(["2026-12-26", "2026-12-27"], [0.1, 0.2]), FP.sid("ZECUSDT"): None}
    assert FP.update_entries(ent, state, s, datetime(2026, 12, 28, 23, 50, tzinfo=UTC)) == []   # cannot mark 12-28 yet
    assert not state
    new = FP.update_entries(ent, state, s, datetime(2026, 12, 29, 23, 50, tzinfo=UTC))
    assert new == [FP.sid("XRPUSDT")] and ent[FP.sid("XRPUSDT")] == "2026-12-28" and state["first_markable_cycle_done"]
    s[FP.sid("ZECUSDT")] = _ser(pd.date_range("2025-01-01", "2027-01-08"), 0.01)
    FP.update_entries(ent, state, s, datetime(2027, 1, 9, 23, 50, tzinfo=UTC))
    assert ent[FP.sid("ZECUSDT")] == "2027-01-08"                      # late: its first complete day, no back-dating


def test_coin_marks_cum_delta_revisions_and_no_backdating():
    x = FP.sid("XRPUSDT")
    ent = {x: "2026-12-28"}
    s1 = _ser(pd.date_range("2026-12-20", "2026-12-29"), 0.0)
    s1.loc["2026-12-28"], s1.loc["2026-12-29"] = 0.5, -0.2
    s1.loc["2026-12-27"] = 9.0                                          # before entry: never booked
    r1 = FP.record_coin_marks([], {x: s1}, ent, datetime(2026, 12, 30, 23, 50, tzinfo=UTC))
    assert len(r1) == 1 and r1[0]["day"] == "2026-12-29" and abs(r1[0]["cum"] - 0.3) < 1e-12 and r1[0]["lumped_days"] == 2
    assert FP.record_coin_marks(r1, {x: s1}, ent, datetime(2026, 12, 30, 23, 55, tzinfo=UTC)) == []    # idempotent
    s2 = s1.copy()
    s2.loc["2026-12-28"] = 0.7                                          # revision of an earlier day ...
    s2.loc["2026-12-30"] = 0.1
    r2 = FP.record_coin_marks(r1, {x: s2}, ent, datetime(2026, 12, 31, 23, 50, tzinfo=UTC))
    pit = FP.pit_coin(r1 + r2)
    assert abs(pit.at[pd.Timestamp("2026-12-29"), x] - 0.3) < 1e-12    # first-seen lump on the first recorded day
    assert abs(pit.at[pd.Timestamp("2026-12-30"), x] - 0.3) < 1e-12    # ... booked when first known (0.2 + 0.1)
    assert pit.index.min() == pd.Timestamp("2026-12-28") and pit.at[pd.Timestamp("2026-12-28"), x] == 0.0


def test_history_sources():
    idx = pd.date_range("2026-06-01", "2026-12-22")
    W = pd.DataFrame({FP.sid("BTCUSDT"): 0.01, FP.sid("XRPUSDT"): 0.02, SP.FUT: 0.03}, index=idx)
    bx = pd.DataFrame({FP.sid("BTCUSDT"): 0.1, FP.sid("XRPUSDT"): 0.9, SP.FUT: 0.3}, index=pd.date_range("2026-12-23", "2026-12-30"))
    own = pd.DataFrame({FP.sid("XRPUSDT"): 0.2}, index=pd.date_range("2026-12-28", "2026-12-30"))
    hist = {FP.sid("XRPUSDT"): _ser(pd.date_range("2026-01-01", "2026-12-27"), 0.05),
            FP.sid("ZECUSDT"): _ser(pd.date_range("2026-11-01", "2026-12-27"), 0.07)}
    cols = [FP.sid(c) for c in ("BTCUSDT", "XRPUSDT", "ZECUSDT")] + [SP.FUT]
    H = FP.history(W, bx, own, hist, cols, {FP.sid("XRPUSDT"), FP.sid("ZECUSDT")}, pd.Timestamp("2026-12-30"))
    x, z, b = FP.sid("XRPUSDT"), FP.sid("ZECUSDT"), FP.sid("BTCUSDT")
    assert H.at[pd.Timestamp("2026-12-01"), x] == 0.02                # stored stream wins before BACKTEST_END
    assert H.at[pd.Timestamp("2026-12-25"), x] == 0.05                # frozen snapshot after it (never BOOKX's 0.9)
    assert H.at[pd.Timestamp("2026-12-29"), x] == 0.2                 # own first-seen marks from entry
    assert H.at[pd.Timestamp("2026-12-01"), z] == 0.07                # no stored stream: snapshot everywhere before entry
    assert H.at[pd.Timestamp("2026-12-29"), z] == 0.0                 # no marks: 0 after BACKTEST_END
    assert H.at[pd.Timestamp("2026-12-29"), b] == 0.1 and H.at[pd.Timestamp("2026-12-29"), SP.FUT] == 0.3


# ---------------------------------------------------------------------- end-to-end cycle (synthetic inputs)
def _setup(monkeypatch, tmp_path, cache_end: dict[str, str]):
    rng = np.random.default_rng(7)
    idx = pd.date_range("2025-06-01", FP.BACKTEST_END)
    cols = [FP.sid(c) for c in FP.SET_2027H1 if c != "ZECUSDT"] + [SP.FUT]
    W = pd.DataFrame(rng.standard_normal((len(idx), len(cols))) * 0.01, index=idx, columns=cols)
    meta = pd.DataFrame({"calendar": ["crypto"] * (len(cols) - 1) + ["tradfi"]}, index=cols)
    state = {"bx_end": "2026-12-26"}

    def bookx_inputs():
        rows = []
        for s in [FP.sid(c) for c in BXC] + [SP.FUT]:
            days = pd.date_range("2026-12-23", state["bx_end"])
            rows.append({"sid": s, "day": str(days[-1].date()), "cum": 0.001 * len(days), "first": {}})
        return pd.DataFrame(rows), [FP.sid(c) for c in BXC] + [SP.FUT, FP.sid("AVAXUSDT")]

    def bookx_pit(m):
        out = {}
        for _, r in m.iterrows():
            out[r["sid"]] = pd.Series(0.001, index=pd.date_range("2026-12-23", r["day"]))
        return pd.DataFrame(out)

    def ledger_series(coin, now, work):
        if coin == "ZECUSDT" or coin not in cache_end:
            return None, "own_rewalk_skip_no_lake_data"
        d = pd.date_range("2025-06-01", cache_end[coin])
        return pd.Series(np.sin(np.arange(len(d))) * 0.01, index=d), "bookx_ws16_cache"

    monkeypatch.setattr(FP, "bookx_inputs", bookx_inputs)
    monkeypatch.setattr(FP, "bookx_pit", bookx_pit)
    monkeypatch.setattr(FP, "stored_streams", lambda: (W, meta))
    monkeypatch.setattr(FP, "ledger_series", ledger_series)
    return state


def test_cycle_end_to_end_idempotent_and_flags(monkeypatch, tmp_path):
    fc_dir = ST.R / "bookv1"
    before = {p.name: _sha(p) for p in fc_dir.glob("**/*") if p.is_file()} if fc_dir.exists() else {}
    cache_end = {"XRPUSDT": "2026-12-26", "HYPEUSDT": "2026-12-26"}
    st = _setup(monkeypatch, tmp_path, cache_end)
    out = tmp_path / "prime"
    r0 = FP.cycle(now=datetime(2026, 12, 27, 23, 50, tzinfo=UTC), out=out)
    assert r0["finalised"] == [] and r0["pending_from"] is None
    fz = json.loads((out / "frozen_spec_v1cprime.json").read_text(encoding="utf-8"))
    assert fz["bookx_coins"] == list(BXC) and fz["ledger_coins"] == list(LEDGER) and fz["dd_threshold"] == pytest.approx(0.1811387)
    # 12-29 23:50: first markable cycle; BOOKX and caches through 12-28
    st["bx_end"] = "2026-12-28"
    cache_end.update(XRPUSDT="2026-12-28", HYPEUSDT="2026-12-28")
    r1 = FP.cycle(now=datetime(2026, 12, 29, 23, 50, tzinfo=UTC), out=out)
    assert r1["finalised"] == ["2026-12-28"] and sorted(r1["new_entries"]) == sorted([FP.sid("XRPUSDT"), FP.sid("HYPEUSDT")])
    assert r1["no_entry_yet"] == ["ZECUSDT"] and r1["entries_open"] and not r0["entries_open"]
    row = [json.loads(x) for x in (out / "forward" / "book_marks.jsonl").read_text(encoding="utf-8").splitlines()][0]
    assert row["empty_slots"] == ["ZECUSDT"] and "ZECUSDT" not in row["active"] and row["missing"] == []
    assert np.isfinite(row["v1cp_raw"]) and row["v"][FP.sid("ZECUSDT")] == 0.0
    assert (out / "forward" / "hist" / "XRPUSDT.parquet").exists()
    # same cycle again: nothing new
    r1b = FP.cycle(now=datetime(2026, 12, 29, 23, 55, tzinfo=UTC), out=out)
    assert r1b["finalised"] == [] and r1b["coin_marks_added"] == 0
    # HYPE cache stale: day 12-29 waits for it, then finalises after 3 days with HYPE flagged missing
    st["bx_end"] = "2026-12-29"
    cache_end.update(XRPUSDT="2026-12-29")
    r2 = FP.cycle(now=datetime(2026, 12, 30, 23, 50, tzinfo=UTC), out=out)
    assert r2["finalised"] == [] and r2["pending_from"] == "2026-12-29"
    r3 = FP.cycle(now=datetime(2027, 1, 1, 23, 50, tzinfo=UTC), out=out)
    assert r3["finalised"][0] == "2026-12-29"
    rows = [json.loads(x) for x in (out / "forward" / "book_marks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["day"] for r in rows] == sorted({r["day"] for r in rows})                     # each day once, in order
    assert FP.sid("HYPEUSDT") in rows[1]["missing"]
    first = rows[0]
    # finalised rows are never rewritten
    assert json.loads((out / "forward" / "book_marks.jsonl").read_text(encoding="utf-8").splitlines()[0]) == first
    stat = json.loads((out / "forward" / "status.json").read_text(encoding="utf-8"))
    assert stat["hypothesis"] == "H-BOOKV1-FcP" and stat["empty_slot_days"]["ZECUSDT"] == len(rows)
    assert stat["coverage"]["budget_share_with_80pct_days"] <= 1.0
    after = {p.name: _sha(p) for p in fc_dir.glob("**/*") if p.is_file()} if fc_dir.exists() else {}
    assert before == after                                                                  # Fc / Fb outputs untouched


def test_summary_rules():
    fz = {"forward_start": "2026-12-28", "read_day": "2027-06-26", "K2_dd_mult": 2.0, "W1_dd_mult": 1.0,
          "dd_p95_182d_IS_LIQ6H_V11": FP.P95, "set_2027H1": list(FP.SET_2027H1)}
    rows = [{"day": str(d.date()), "v1cp_raw": -0.01, "missing": [], "empty_slots": ["ZECUSDT"]} for d in pd.date_range("2026-12-28", periods=25)]
    s = FP.summary(rows, fz)
    assert s["K2_fires"] and s["W1_warning"]                     # -22 % compounded
    assert s["coverage"]["budget_share_with_80pct_days"] == pytest.approx(1 - 1 / 12)
