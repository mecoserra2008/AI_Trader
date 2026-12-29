"""LIQMAP desk display changes (offline): the est_usd upper-bound label (H-AUD-LQMAP-CAL) on geometry.md and on the challenge
card's oi_model_7d line, and the LQ3 hide threshold 7 -> 20 d with an age warning (H-AUD-LQ3-DECAY). Text only: the liq_map
JSON, the card JSON and every printed number stay byte-identical. The "before" renderers are the modules at PRE (git, local)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import types
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ai_trader.desk import challenge as CH
from ai_trader.desk import geometry as G
from ai_trader.desk import snapshot as SN

ROOT = Path(__file__).resolve().parents[1]
PRE = "c95a2fe"   # origin/main before the change (LIQMAP results); geometry / snapshot / challenge as printed until now
T0 = datetime(2026, 12, 1, tzinfo=UTC)
NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _old(path: str, name: str) -> types.ModuleType:
    try:
        src = subprocess.run(["git", "show", f"{PRE}:{path}"], cwd=ROOT, capture_output=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip(f"git show {PRE}:{path} unavailable")
    mod = types.ModuleType(name)
    mod.__file__ = str(ROOT / path)
    sys.modules[name] = mod
    try:
        exec(compile(src.decode("utf-8"), path, "exec"), mod.__dict__)  # noqa: S102 - the repo's own committed source
    finally:
        sys.modules.pop(name, None)
    return mod


def _frames(n: int, seed: int, px: float = 100.0) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    et = [T0 + timedelta(hours=i) for i in range(n)]
    c = px * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    o = np.r_[px, c[:-1]]
    h, lo = np.maximum(o, c) * (1 + rng.uniform(0, 0.003, n)), np.minimum(o, c) * (1 - rng.uniform(0, 0.003, n))
    b = pl.DataFrame({"event_ts": et, "open": o, "high": h, "low": lo, "close": c})
    b = b.with_columns((pl.col("event_ts") + pl.duration(hours=1)).alias("close_ts"))
    oi = list(1e6 + np.cumsum(rng.normal(500, 4000, n + 1)))
    oi_df = pl.DataFrame({"event_ts": et + [T0 + timedelta(hours=n)], "oi": oi}).with_columns(pl.col("event_ts").alias("known_ts"))
    return b, oi_df


def _maps() -> list[tuple[pl.DataFrame, pl.DataFrame, datetime, float]]:
    out = []
    for seed, px in ((1, 100.0), (2, 48_061.0), (3, 0.3889)):
        b, o = _frames(170, seed, px)
        out.append((b, o, T0 + timedelta(hours=170), float(b["close"][-1])))
    return out


# ---------------------------------------------------------------------------------------------------------- JSON
def test_liq_map_json_byte_identical_to_before():
    oldG = _old("src/ai_trader/desk/geometry.py", "_geometry_pre")
    for b, o, as_of, px in _maps():
        new, old = G.liq_map(b, o, as_of, px), oldG.liq_map(b, o, as_of, px)
        assert new["status"] == "ok" and new["long_liq_below"] and new["short_liq_above"]
        assert json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)
    assert (G.LIQ_LEVERAGE, G.LIQ_MMR, G.LIQ_BIN_FRAC) == (oldG.LIQ_LEVERAGE, oldG.LIQ_MMR, oldG.LIQ_BIN_FRAC)


# ---------------------------------------------------------------------------------------------------------- geometry.md
def _tok(sym: str, lm: dict, px: float) -> dict:
    lvl = {"price": px * 1.01, "kind": "24h POC", "dist_pct": 1.0, "dist_atr_1h": 1.3}
    return {"symbol": sym, "price": px, "atr14": {"1h": px * 0.008}, "profile": {"24h": {"poc": px, "val": px * 0.99, "vah": px * 1.01},
                                                                                "7d": {"poc": px * 1.02}},
            "liq_map": lm, "nearest": {"above": [lvl], "below": [lvl]}, "why": ["top20 turnover"]}


def test_geometry_digest_label_only_numbers_unchanged():
    oldSN = _old("src/ai_trader/desk/snapshot.py", "_snapshot_pre")
    toks = [_tok(s, G.liq_map(b, o, a, px), px) for s, (b, o, a, px) in zip(("AAAUSDT", "BTCUSDT", "MAGMAUSDT"), _maps(), strict=True)]
    toks.append(_tok("NOOIUSDT", {"status": "no OI"}, 5.0))
    g = {"as_of": "2026-12-29T16:39:00+00:00", "note": "n", "tokens": toks}
    before = json.dumps(g, sort_keys=True)
    new, old = SN.digest_geometry(g), oldSN.digest_geometry(g)
    assert json.dumps(g, sort_keys=True) == before
    assert G.LIQ_EST_LABEL in new[1] and "upper bound" in new[1] and "1/12 in sum" in new[1] and "1/20 at the median" in new[1]
    est = [x for x in new if " | est liq (upper bound): " in x]
    assert len(est) == 3
    undo = [x.replace(f"; {G.LIQ_EST_LABEL})", ")").replace(" | est liq (upper bound): ", " | est liq: ") for x in new]
    assert undo == old                                                       # the label is the only difference
    for n_, o_ in zip(new, old, strict=True):
        assert NUM.findall(n_.replace(G.LIQ_EST_LABEL, "")) == NUM.findall(o_)


# ---------------------------------------------------------------------------------------------------------- challenge card
AS_OF = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)


def _card(map_age_d: float | None, oi_model: dict | None) -> dict:
    row = {"price": 101.0, "dist_logpct": 1.0, "dist_sig24": 0.5, "k_usd": 40}
    po = {"oi": {}, "funding": {}, "liquidations": {}}
    if map_age_d is not None:
        po["lq3_map"] = {"map_as_of": (AS_OF - timedelta(days=map_age_d)).isoformat(), "short_liq_above": {"nearest": row, "largest_10pct": row},
                         "long_liq_below": {"nearest": row, "largest_10pct": row}, "sum5_k_usd": {"short_above": 40, "long_below": 10}}
    if oi_model is not None:
        po["oi_model_7d"] = oi_model
    return {"symbol": "SOLUSDT", "side": "long", "kind": "open", "source": "spec A", "verdict": "continuation intact", "score": 0,
            "core_score": 0, "core_verdict": "continuation intact", "action": "hold", "momentum": {"s": 0.1}, "flow": {"windows": {}},
            "positioning": po, "levels": {"pivots": []}, "drivers": [], "news": {}, "key_obs": [], "supportive": [], "conditions": []}


def test_card_oi_model_line_label_and_numbers_as_stored():
    b, o, a, px = _maps()[1]
    lm = G.liq_map(b, o, a, px)
    c = _card(None, lm)
    before = json.dumps(c, sort_keys=True)
    lines = CH.card_lines(c, AS_OF)
    assert json.dumps(c, sort_keys=True) == before and CH.VERSION == "challenge3d.v1"
    om = [x for x in lines if x.startswith("- OI model 7d")]
    assert len(om) == 1 and G.LIQ_EST_LABEL in om[0]
    body = om[0].replace(G.LIQ_EST_LABEL, "")
    lb, sa = lm["long_liq_below"][0], lm["short_liq_above"][0]
    want = [str(lb["price"]), str(lb["dist_pct"]), str(lb["est_usd"]), str(sa["price"]), str(sa["dist_pct"]), str(sa["est_usd"]),
            str(lm["total_est_usd"]["long_below"]), str(lm["total_est_usd"]["short_above"])]
    assert NUM.findall(body.replace("OI model 7d", "")) == want                # the stored values, verbatim
    for st in ({"status": "no OI"}, {"status": "error KeyError"}):          # no line without a map
        assert not [x for x in CH.card_lines(_card(None, st), AS_OF) if x.startswith("- OI model 7d")]


def test_card_unchanged_before_apart_from_new_lines():
    oldCH = _old("src/ai_trader/desk/challenge.py", "_challenge_pre")
    b, o, a, px = _maps()[0]
    for age in (2.0, 9.5, 21.5):
        c = _card(age, G.liq_map(b, o, a, px))
        new, old = CH.card_lines(c, AS_OF), oldCH.card_lines(c, AS_OF)
        new = [x for x in new if not x.startswith("- OI model 7d")]
        if age <= 7:
            assert new == old
        elif age <= 20:      # was hidden at 9.5 d; now shown with the warning
            assert [x for x in old if "LQ3" in x] == ["- LQ3 map hidden: 9.5 d old (> 7 d; refresh with scripts/lq2_build.py)"]
            assert [x for x in new if not x.startswith("- LQ3")] == [x for x in old if not x.startswith("- LQ3")]
        else:
            assert [x for x in new if "LQ3" in x] == ["- LQ3 map hidden: 21.5 d old (> 20 d; refresh with scripts/lq2_build.py)"]


def test_lq3_shown_with_age_warning_between_7_and_20_days():
    assert CH.LQ3_SHOW_MAX_AGE_D == 20.0 and CH.LQ3_AGE_WARN_D == 7.0
    fresh = [x for x in CH.card_lines(_card(2.0, None), AS_OF) if "LQ3" in x]
    aging = [x for x in CH.card_lines(_card(9.5, None), AS_OF) if "LQ3" in x]
    edge = [x for x in CH.card_lines(_card(19.9, None), AS_OF) if "LQ3" in x]
    gone = [x for x in CH.card_lines(_card(20.5, None), AS_OF) if "LQ3" in x]
    assert len(fresh) == 1 and "2.0 d old, model" in fresh[0] and "WARNING" not in fresh[0]
    assert len(aging) == 1 and "9.5 d old WARNING > 7 d" in aging[0] and "shorts above nearest 101 (+1.0%, +0.5s24) 40k" in aging[0]
    assert len(edge) == 1 and "19.9 d old WARNING" in edge[0]
    assert gone == ["- LQ3 map hidden: 20.5 d old (> 20 d; refresh with scripts/lq2_build.py)"]
    doc = {"version": CH.VERSION, "as_of": AS_OF.isoformat(), "runtime_s": 1.0, "errors": [], "cards": [],
           "lq3_map": {"as_of": (AS_OF - timedelta(days=9.5)).isoformat()}, "base_rates": {"status": "not built"}}
    assert "(9.5 d old; WARNING > 7 d, shown to 20 d)" in CH.digest(doc)[1]
    doc["lq3_map"]["as_of"] = (AS_OF - timedelta(days=2)).isoformat()
    assert "(2.0 d old)" in CH.digest(doc)[1]
