"""OPTREC offline tests (no recorder, lake or network access)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from ai_trader.research.optrec import common as C
from ai_trader.research.optrec import dchecks as D


def _snap(t: datetime, cur: str, E: datetime | None, ok: bool = True) -> dict:
    ex = {E.isoformat(): True} if E is not None else {}
    return {"as_of": t, "path": "x", "cur": {cur: {"ok": ok, "expiries": ex}}}


def test_guard_refuses_outside_out():
    with pytest.raises(SystemExit):
        C.guard(C.ROOT / "data" / "lake" / "x.json")
    assert C.guard(C.OUT / "x.json").name == "x.json"


def test_d_opt_2_coverage_window_edges():
    E = datetime(2026, 12, 27, 8, tzinfo=UTC)
    inside = [_snap(E - timedelta(hours=23), "BTC", E)]
    assert D.coverage(inside, "BTC", E)["covered"]
    outside = [_snap(E - timedelta(hours=22, minutes=59), "BTC", E), _snap(E - timedelta(hours=25, minutes=1), "BTC", E)]
    c = D.coverage(outside, "BTC", E)
    assert not c["covered"] and c["window_snaps"] == 0 and c["prev_snap"] and c["next_snap"]
    not_listed = [_snap(E - timedelta(hours=24), "BTC", None)]
    c = D.coverage(not_listed, "BTC", E)
    assert not c["covered"] and c["window_snaps"] == 1 and c["window_ok"] == 1 and c["window_listed"] == 0
    bad_block = [_snap(E - timedelta(hours=24), "BTC", E, ok=False)]
    assert D.coverage(bad_block, "BTC", E)["window_ok"] == 0


def test_d_opt_2_projection():
    n = (D.PROJ_LAST - D.PROJ_FIRST).days + 1
    assert n == 176
    assert D.projection(4, 0.5) == pytest.approx(4 + 88)
    assert D.projection(4, None) is None


# ---------------------------------------------------------------------------------------------------- AUD-SVIX-INPUT
import polars as pl

from ai_trader.research.optrec import gx7 as G
from ai_trader.research.optrec import svixin as S


def _cells(days: int, fired_per_day: int, agree_per_day: int, quoted: bool = True) -> pl.DataFrame:
    rows = []
    for k in range(days):
        d = datetime(2027, 1, 1, tzinfo=UTC).date() + timedelta(days=k)
        for j in range(fired_per_day + 3):
            fire = j < fired_per_day
            agree = j < agree_per_day
            rows.append({"day": d, "instrument": f"I{k}_{j}", "fire": fire, "q": 1, "quoted": quoted,
                         "fire_q": agree if fire else False, "q_q": 1, "z": 1.5 if fire else 0.2, "z_q": 1.2 if agree else 0.3,
                         "F": 100.0, "F_q": 100.0, "F_rec": 100.0})
    return pl.DataFrame(rows)


def test_svixin_statistic_pass_contra_gate():
    st = S.statistic(_cells(10, 2, 2), n_boot=200)
    assert st["n"] == 20 and st["k"] == 20 and st["P"] == 1.0 and st["verdict"] == "supports"
    st = S.statistic(_cells(10, 2, 0), n_boot=200)
    assert st["P"] == 0.0 and st["verdict"] == "contradicts"
    st = S.statistic(_cells(4, 2, 2), n_boot=200)          # 8 fired cells on 4 days: below the gate
    assert not st["gate"] and st["verdict"] == "inconclusive"
    st = S.statistic(_cells(10, 2, 1), n_boot=200)          # P = 0.5: neither
    assert st["verdict"] == "inconclusive"
    st = S.statistic(_cells(10, 2, 2, quoted=False), n_boot=200)
    assert st["n"] == 0 and st["print_fired_unquoted"] == 20


def test_svixin_side_must_match():
    c = _cells(10, 2, 2).with_columns(pl.lit(-1).alias("q_q"))
    assert S.statistic(c, n_boot=50)["k"] == 0


def test_design_effect_and_floor():
    assert S.design_effect([1, 1, 1], [2, 2, 2]) == 1.0
    assert S.design_effect([4, 0, 4, 0], [4, 4, 4, 4]) > 1.0
    assert S.agreement_floor(0.02, 0.02) == pytest.approx(0.96)
    assert S.agreement_floor(0.9, 0.9) == pytest.approx(0.8)


def test_two_sided():
    assert S.two_sided({"bid_price": 0.01, "ask_price": 0.012})
    assert not S.two_sided({"bid_price": 0.0, "ask_price": 0.012})
    assert not S.two_sided({"bid_price": 0.013, "ask_price": 0.012})
    assert not S.two_sided(None)


def test_rec_window_reads_hour_files_and_respects_bounds(tmp_path):
    d = datetime(2027, 1, 5, tzinfo=UTC)
    for hh, snaps in (("07", [d.replace(hour=7, minute=58), d.replace(hour=7, minute=59)]), ("08", [d.replace(hour=8), d.replace(hour=8, minute=1)])):
        p = tmp_path / "tob" / "2027-01-05"
        p.mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"snap_ts": snaps, "instrument": ["X", "X"], "bid_price": [1.0, 1.0], "ask_price": [1.1, 1.1]}).with_columns(
            pl.col("snap_ts").cast(pl.Datetime("ms", "UTC"))).write_parquet(p / f"BTC_{hh}.parquet")
    df = S._rec_window("tob", "BTC", d.replace(hour=7, minute=59), d.replace(hour=8, second=5), ["X"], root=tmp_path)
    got = sorted(t.to_pydatetime() for t in df["snap_ts"])
    assert got == [d.replace(hour=7, minute=59), d.replace(hour=8)]


def test_rec_ticks_light_pit_and_dedup(tmp_path):
    d = datetime(2027, 1, 5, tzinfo=UTC)
    p = tmp_path / "trades" / "2027-01-05"
    p.mkdir(parents=True)
    ev = [d.replace(hour=7, minute=10), d.replace(hour=7, minute=20), d.replace(hour=7, minute=20), d.replace(hour=7, minute=59, second=59)]
    rc = [ev[0], ev[1], ev[2] + timedelta(seconds=1), d.replace(hour=8, second=9)]         # the last one is known after 08:00:05
    pl.DataFrame({"event_ts": ev, "recv_ts": rc, "instrument": ["BTC-29JAN27-100000-C"] * 4, "trade_id": ["a", "b", "b", "c"],
                  "direction": ["buy", "sell", "sell", "buy"], "price": [0.01] * 4, "amount": [1.0] * 4, "iv": [50.0] * 4,
                  "mark_price": [0.011] * 4, "index_price": [95000.0] * 4, "block_trade_id": [None] * 4, "combo_id": [None] * 4}).with_columns(
        pl.col("event_ts").cast(pl.Datetime("ms", "UTC")), pl.col("recv_ts").cast(pl.Datetime("ms", "UTC")),
        pl.col("block_trade_id").cast(pl.Utf8), pl.col("combo_id").cast(pl.Utf8)).write_parquet(p / "BTC_07.parquet")
    x = S.rec_ticks_light("BTC", d.replace(hour=7), d.replace(hour=8), d.replace(hour=8, second=5), root=tmp_path)
    assert x.height == 2                                    # duplicate 'b' kept once; 'c' not yet known


def test_svixin_read_refuses_before_date():
    with pytest.raises(RuntimeError):
        S.read(today=datetime(2027, 1, 20, tzinfo=UTC))
    with pytest.raises(RuntimeError):
        S.read(today=datetime(2027, 3, 1, tzinfo=UTC), later=True)


# ---------------------------------------------------------------------------------------------------- REP-GX7-F
def _ref(d, minutes: int = 30, last_s: int = 58, idx: float = 4000.0) -> pl.DataFrame:
    t0 = int(datetime(d.year, d.month, d.day, 7, 30, tzinfo=UTC).timestamp() * 1000)
    rows = []
    for m in range(minutes):
        for s in (5, last_s):
            rows.append({"srv_ts": t0 + m * 60_000 + s * 1000, "category": "linear", "symbol": "XAUTUSDT", "index": idx + m})
    rows.append({"srv_ts": t0 + 5000, "category": "linear", "symbol": "XAUUSDT", "index": 1.0})
    return pl.DataFrame(rows)


def test_gx7_minute_closes_and_qualify():
    d = datetime(2027, 1, 5, tzinfo=UTC).date()
    cl = G.minute_closes(_ref(d), d)
    assert len(cl) == 30 and cl[0][0] == 4000.0 and cl[29][0] == 4029.0 and cl[0][1] == 58.0
    assert G.qualify(cl, True) and not G.qualify(cl, False)
    assert not G.qualify(G.minute_closes(_ref(d, minutes=29), d), True)
    assert not G.qualify(G.minute_closes(_ref(d, last_s=30), d), True)
    assert G.deviation_bp(4014.5, cl) == pytest.approx(0.0, abs=1e-9)


def test_gx7_statistic_and_verdict():
    st = G.statistic([0.1] * 40)
    assert st["share"] == 1.0 and G.verdict(st, 40) == "supports"
    st = G.statistic([0.1] * 37 + [5.0] * 3)               # 0.925 < 0.95
    assert G.verdict(st, 40) == "inconclusive"
    st = G.statistic([0.1] * 30 + [5.0] * 10)               # 0.75 < 0.80
    assert G.verdict(st, 40) == "contradicts"
    assert G.verdict(G.statistic([0.1] * 10), 20) == "inconclusive"


def test_gx7_read_void_and_refusal(monkeypatch):
    monkeypatch.setattr(C, "exists", lambda name: True)
    monkeypatch.setattr(C, "load", lambda name: {"all_passed": True})
    saved = {}
    monkeypatch.setattr(C, "save", lambda name, obj: saved.setdefault(name, obj))
    r = G.read(now=datetime(2027, 1, 10, tzinfo=UTC), recorder_stopped_by_user=True)
    assert r["run"] is False and r["verdict"] == "inconclusive"
    monkeypatch.setattr(G, "scan", lambda now=None: [{"expiry": None, "qualifies": True}] * 5)
    with pytest.raises(RuntimeError):
        G.read(now=datetime(2027, 1, 10, tzinfo=UTC))


def _synthetic_day(root, bump_k: float = 90000.0):
    """One synthetic recorder day (BTC, 2027-01-05): hour-07 prints, 07:59 / 08:00-08:02 tob, per-expiry forward."""
    import numpy as np

    from ai_trader.research import opx_surface as X

    d = datetime(2027, 1, 5, tzinfo=UTC)
    E = datetime(2027, 1, 29, 8, tzinfo=UTC)
    S0, F0 = 95400.0, 95500.0
    ks = [80000, 85000, 88000, 90000, 92000, 94000, 95000, 96000, 98000, 100000, 103000, 105000, 110000, 115000]
    insts = []
    for k in ks:
        cps = ["P"] if k < 95000 else (["C", "P"] if k in (95000, 96000) else ["C"])
        insts += [(k, c) for c in cps]
    tau = (E - d.replace(hour=7, minute=50)).total_seconds() / (365 * 86400)

    def mark(k, c):
        x = np.log(k / F0)
        iv = 0.5 + 2.0 * x * x + (0.08 if k == bump_k else 0.0)
        return float(X.b76_price(F0, k, tau, iv, 1.0 if c == "C" else -1.0)) / F0

    tr, tob, fw = [], [], []
    for j, (k, c) in enumerate(insts):
        name = f"BTC-29JAN27-{k}-{c}"
        m = mark(k, c)
        for t in (d.replace(hour=7, minute=10), d.replace(hour=7, minute=50)):
            tr.append({"event_ts": t, "recv_ts": t, "instrument": name, "trade_id": f"{j}-{t.minute}", "direction": "buy", "price": m,
                       "amount": 1.0, "iv": 50.0, "mark_price": m, "index_price": S0, "block_trade_id": None, "combo_id": None})
        for t in (d.replace(hour=7, minute=59), d.replace(hour=8), d.replace(hour=8, minute=1), d.replace(hour=8, minute=2)):
            tob.append({"snap_ts": t, "instrument": name, "expiry_ts": E, "bid_price": m * 0.98, "ask_price": m * 1.02, "bid_amount": 5.0,
                        "ask_amount": 5.0, "mark_price": m, "mark_iv": 50.0, "underlying_price": F0, "index_price": S0})
    for t in (d.replace(hour=7, minute=59), d.replace(hour=8)):
        fw.append({"snap_ts": t, "expiry_ts": E, "underlying_price": F0, "estimated_delivery_price": S0})
    ts = pl.Datetime("ms", "UTC")
    for sub, rows, hours in (("trades", tr, None), ("tob", tob, None), ("fwd", fw, None)):
        df = pl.DataFrame(rows).with_columns([pl.col(c).cast(ts) for c in ("event_ts", "recv_ts", "snap_ts", "expiry_ts") if c in rows[0]])
        if sub == "trades":
            df = df.with_columns(pl.col("block_trade_id").cast(pl.Utf8), pl.col("combo_id").cast(pl.Utf8))
        p = root / sub / "2027-01-05"
        p.mkdir(parents=True, exist_ok=True)
        col = "event_ts" if sub == "trades" else "snap_ts"
        for hh in ("07", "08"):
            part = df.filter(pl.col(col).dt.hour() == int(hh))
            if part.height:
                part.write_parquet(p / f"BTC_{hh}.parquet")
    return d.date()


def test_svixin_arms_end_to_end_on_a_synthetic_day(tmp_path):
    from ai_trader.research.optw2 import cost as CO
    from ai_trader.research.svix import signals as SG

    try:
        CO.model()
        SG.smiles("BTC")
    except Exception:  # noqa: BLE001
        pytest.skip("local cost model / SVIX fits not available")
    d = _synthetic_day(tmp_path / "rec")
    fits = tmp_path / "fits"
    fits.mkdir()
    cells = S.day_cells("BTC", d, fits=fits, root=tmp_path / "rec")
    assert cells.height >= 8 and cells["quoted"].all() and cells["F_rec"].is_not_null().all()
    b = cells.filter(pl.col("instrument") == "BTC-29JAN27-90000-P").row(0, named=True)
    assert b["fire"] and b["fire_q"] and b["q"] == b["q_q"] == -1          # mark above the smile: sell
    st = S.statistic(cells, n_boot=50)
    assert st["n"] >= 1 and st["P"] == 1.0 and not st["gate"] and st["verdict"] == "inconclusive"
    assert S.descriptive(cells)["quoted_share"] == 1.0
