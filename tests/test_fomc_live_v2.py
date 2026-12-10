"""FOMCV2: Q&A detection, pre-show gating, by-part z, nervousness, SEP parser, statement decision, push docs, speaker
features, and the 2026-12-09 regression (skipped when the git-ignored recording / baseline are absent)."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from ai_trader.research.fomc_live import parts, push, sep
from ai_trader.research.fomc_live.feeds import parse_decision

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "fomc"
RUN_1209 = ROOT / "data" / "research" / "fomc_live" / "2026-12-09"
BASELINE = ROOT / "data" / "research" / "fomc_live" / "baseline.json"

FEATS = {  # toy baseline: opening slow/high, Q&A fast/low
    "wpm": {"mean": 150.0, "sd": 20.0, "by_part": {"opening": {"mean": 130.0, "sd": 10.0}, "qa": {"mean": 160.0, "sd": 20.0}}},
    "pause_ratio": {"mean": 0.16, "sd": 0.06, "by_part": {"opening": {"mean": 0.19, "sd": 0.07}, "qa": {"mean": 0.14, "sd": 0.05}}},
    "jitter": {"mean": 0.027, "sd": 0.003},  # no by_part -> pooled fallback
}


def _row(t, text="", speaker="chair", **kw):
    return {"t_utc": f"2026-12-09T19:{30 + int(t // 60) % 30:02d}:{int(t % 60):02d}+00:00", "t_rel_s": t, "text": text,
            "speaker": speaker, **kw}


# ------------------------------------------------------------------ Q&A detection
def test_qa_phrase_rule():
    tr = parts.PartTracker()
    assert tr.update(-10, "take any questions") == ("pre", "pre_show")
    assert tr.update(120, "I'll take your questions")[0] == "opening"  # before qa_min_s: ignored
    assert tr.update(400, "inflation is too high. What do we find?")[0] == "opening"  # '?' is not a hand-over
    part, why = tr.update(778, "best for this holiday season and to take any questions you might have")
    assert part == "qa" and why.startswith("phrase")
    assert tr.update(800, "anything")[0] == "qa" and tr.qa_t == 778


@pytest.mark.parametrize("text", ["we are now ready to take your questions", "happy to take questions",
                                  "glad to answer any questions", "any questions you may have", "the floor is open"])
def test_qa_phrases_other_banks(text):
    assert parts.QA_PHRASE.search(text)


def test_qa_fallback_and_manual():
    tr = parts.PartTracker()
    assert tr.update(600, "Thank you, Mr. Chairman. My question is")[0] == "opening"  # cue before 15 min: no fallback
    part, why = tr.update(905, "Thank you, Mr. Chairman. My question is")
    assert part == "qa" and why.startswith("fallback")
    tr = parts.PartTracker(qa_start_s=500)
    assert tr.update(499, "")[0] == "opening" and tr.update(500, "")[0] == "qa"


def test_detect_qa_start_rows():
    rows = [_row(t) for t in range(0, 700, 15)] + [_row(705, "to take any questions you might have"), _row(720)]
    assert parts.detect_qa_start(rows) == (705, "phrase: take any questions")


# ------------------------------------------------------------------ pre-show gating
def test_pre_show_gating_moves_voice_to_other():
    r = parts.gate_pre_show(_row(-30, "I'm Ian, and I work for the Federal Reserve", f0_mean=180.0, valence=0.2))
    assert r["speaker"] == "other" and r["speaker_why"] == "pre_show"
    assert r["f0_mean"] is None and r["f0_mean_other"] == 180.0 and r["valence_other"] == 0.2
    rows = parts.relabel([_row(-30, wpm=200.0), _row(15, wpm=140.0)], FEATS)
    assert rows[0]["part"] == "pre" and rows[0]["wpm_zp"] is None and rows[0]["nervousness"] is None
    assert [r["t_rel_s"] for r in parts.chair_rows(rows)] == [15]


# ------------------------------------------------------------------ by-part z and nervousness
def test_by_part_z_and_fallback():
    assert parts.z_part(140.0, FEATS, "wpm", "opening") == pytest.approx(1.0)
    assert parts.z_part(140.0, FEATS, "wpm", "qa") == pytest.approx(-1.0)
    assert parts.z_part(140.0, FEATS, "wpm", None) == pytest.approx(-0.5)  # pooled
    assert parts.z_part(0.030, FEATS, "jitter", "qa") == pytest.approx(1.0)  # no by_part -> pooled
    assert parts.z_part(None, FEATS, "wpm", "qa") is None and parts.z_part(1.0, FEATS, "hnr", "qa") is None


def test_nervousness_prefers_by_part():
    r = {"wpm_zp": -2.0, "wpm_zs": 0.0, "pause_ratio_zp": 1.0, "jitter_zs": 9.0, "shimmer_z": 0.5}
    comps, m, n = parts.nervousness(r)
    assert comps["wpm_z_abs"] == 2.0 and comps["pause_ratio_z"] == 1.0 and comps["jitter_z"] == 4.0  # clipped
    assert m == pytest.approx((2 + 1 + 4 + 0.5) / 4) and n == pytest.approx(math.tanh(m / 2))


def test_compare_uses_part_rows():
    rows = parts.relabel([_row(30, wpm=140.0), _row(400, "take any questions", wpm=180.0), _row(415, wpm=180.0),
                          _row(430, speaker="other", wpm=999.0)], FEATS)
    c = parts.compare(rows, FEATS, "opening", ["wpm"])["wpm"]
    assert c["n"] == 1 and c["z"] == pytest.approx(1.0)
    c = parts.compare(rows, FEATS, "qa", ["wpm"])["wpm"]
    assert c["n"] == 2 and c["z"] == pytest.approx(1.0)


# ------------------------------------------------------------------ SEP
def test_sep_parser_dec_2026():
    doc = sep.build("20261209", (FIX / "fomcprojtabl20261209.htm").read_text(encoding="utf-8"))
    ffr, prev = doc["median"]["ffr"], doc["prev_median"]["ffr"]
    assert doc["columns"] == ["2026", "2027", "2028", "2029", "Longer run"] and doc["prev_label"] == "September"
    assert (ffr["2027"], prev["2027"]) == (4.6, 4.1)
    assert (ffr["2028"], prev["2028"]) == (4.1, 3.9)
    assert (ffr["Longer run"], prev["Longer run"]) == (3.4, 3.2)
    assert doc["median"]["pce"]["2026"] == 3.7 and doc["median"]["core_pce"]["Longer run"] is None
    assert doc["median"]["unemp"]["2027"] == 4.2 and doc["median"]["gdp"]["2026"] == 2.9
    assert doc["hawk"]["delta_bp"] == {"2027": 50.0, "2028": 20.0, "Longer run": 20.0}
    assert doc["hawk"]["score"] == pytest.approx(0.70)
    assert doc["dot_stats"]["2027"]["n"] == 18 and doc["dot_stats"]["2027"]["median"] == 4.625


def test_sep_parser_sep_2026_and_cross_page():
    dec = sep.build("20261209", (FIX / "fomcprojtabl20261209.htm").read_text(encoding="utf-8"))
    sepd = sep.build("20260916", (FIX / "fomcprojtabl20260916.htm").read_text(encoding="utf-8"))
    assert sepd["prev_label"] == "June"
    assert sepd["prev_median"]["ffr"] == {"2026": 3.8, "2027": 3.6, "2028": 3.4, "2029": None, "Longer run": 3.1}
    assert sepd["hawk"]["delta_bp"]["2026"] == 30.0 and sepd["hawk"]["score"] > 0.5
    # December's own "September projection" row equals the September page's medians
    for v in ("ffr", "pce", "core_pce", "unemp", "gdp"):
        assert dec["prev_median"][v] == sepd["median"][v], v


def test_sep_hawk_score_weights():
    m = {"ffr": {"2027": 4.0, "2028": 3.5, "2029": 3.0, "Longer run": 3.0}}
    p = {"ffr": {"2027": 4.5, "2028": 4.0, "2029": 3.5, "Longer run": 3.0}}
    h = sep.hawk_score(m, p, 2027, december=False)
    assert h["score"] == pytest.approx(-(0.4 * 50 + 0.3 * 50 + 0.1 * 50) / 50)
    assert sep.hawk_score({}, {}, 2027, False)["score"] is None


def test_parse_decision_hike_with_step():
    t = ("The Committee decided to raise the target range for the federal funds rate by 1/4 percentage point to "
         "4 to 4-1/4 percent. ... by a 12-0 vote")
    assert parse_decision(t) == {"action": "raise", "range": "4 to 4-1/4", "step": "1/4 pp", "dissents": None, "vote": "12-0"}
    d = parse_decision("decided to maintain the target range for the federal funds rate at 3-3/4 to 4 percent")
    assert d["action"] == "maintain" and d["range"] == "3-3/4 to 4"


# ------------------------------------------------------------------ push docs (field names used by the artifact)
def test_push_docs_fields(tmp_path):
    run = tmp_path / "2026-12-09"
    run.mkdir()
    rows = [_row(-20, "promo", wpm=190.0), _row(30, "Good afternoon. Inflation is too high.", wpm=140.0, pause_ratio=0.2,
                                                  hawk_text=0.1, valence=-0.1, voice_stress=0.1, lag_s=5.0,
                                                  assets={"BTC": {"score": -0.2, "reason": "hawkish"}},
                                                  ensemble_dir_ewma=0.3, ensemble_tone_ewma=-0.1),
            _row(400, "to take any questions you might have", wpm=170.0, pause_ratio=0.15)]
    (run / "windows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    px = [{"t_utc": "2026-12-09T19:00:00+00:00", "px": {"BTCUSDT": {"bid": 100.0, "ask": 100.0}}},
          {"t_utc": "2026-12-09T19:30:30+00:00", "px": {"BTCUSDT": {"bid": 99.0, "ask": 99.0}}}]
    (run / "prices.jsonl").write_text("".join(json.dumps(r) + "\n" for r in px), encoding="utf-8")
    (run / "meta.json").write_text(json.dumps({"statement_from": "2026-12-09T18:59:30+00:00", "t0": "2026-12-09T19:30:00+00:00",
                                               "stop_at": "2026-12-09T21:15:00+00:00", "chair": "Warsh"}), encoding="utf-8")
    sd = sep.build("20261209", (FIX / "fomcprojtabl20261209.htm").read_text(encoding="utf-8"))
    (run / "sep.json").write_text(json.dumps(sd), encoding="utf-8")
    docs = push.build(run, {"features": FEATS, "pressers": []}, now=push._ts("2026-12-09T19:40:00+00:00"))
    now = docs["now"]
    assert set(now) == {"t", "phase", "dir", "tone", "nerv", "lag_s", "reading", "quote", "comp", "assets", "cmp", "statement"}
    assert set(now["comp"]) == {"text", "claude", "voice", "face"}
    assert now["assets"] == [{"k": "BTC", "s": -0.2, "why": "hawkish"}]
    assert all(set(c) == {"k", "now", "base", "z"} for c in now["cmp"])
    assert {"decision", "changes", "score"} <= set(now["statement"]) and now["statement"]["score"] == pytest.approx(0.7)
    assert now["phase"].startswith("conferência ao vivo") and now["phase"].endswith("Q&A")
    assert set(docs["tick"]) == {"t", "dir", "tone", "nerv", "text", "claude", "px"}
    assert docs["tick"]["px"]["BTC"] == pytest.approx(1e4 * math.log(0.99), abs=0.1)
    assert {"sep", "qa_start"} <= set(docs["notes"])
    assert all({"t", "kind", "title", "body", "impl"} <= set(n) for n in docs["notes"].values())
    assert set(docs["summary"]) == {"head", "points", "rows", "note"}
    out = push.write(run, docs)
    assert (out / "now.json").exists() and (out / "tick_id.txt").read_text().startswith("t")


# ------------------------------------------------------------------ speaker features
def test_fbank_shape_and_cmn():
    from ai_trader.research.fomc_live.speaker import fbank, speech_chunks, voice_share

    x = np.sin(2 * np.pi * 220 * np.arange(16000 * 3) / 16000).astype(np.float32) * 0.1
    f = fbank(x)
    assert f.shape == (298, 80) and np.allclose(f.mean(axis=0), 0, atol=1e-3)
    words = [{"s": 0.0, "e": 2.0}, {"s": 6.0, "e": 6.5}]
    ch = speech_chunks(np.zeros(16000 * 9, np.float32), words, 9.0)
    assert [c[0] for c in ch] == [0.0]  # only the first chunk holds >= 1.5 s of words
    assert voice_share([0.5, 0.1, 0.6, 0.7], 0.4) == 0.75 and voice_share([], 0.4) is None


# ------------------------------------------------------------------ 2026-12-09 regression (recorded windows)
needs_1209 = pytest.mark.skipif(not ((RUN_1209 / "windows.jsonl").exists() and BASELINE.exists()),
                                reason="2026-12-09 recording / baseline not present (data/ is git-ignored)")


@needs_1209
def test_regression_1209_parts_and_gating():
    rows = [json.loads(x) for x in (RUN_1209 / "windows.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    feats = json.loads(BASELINE.read_text(encoding="utf-8"))["features"]
    assert parts.detect_qa_start(rows) == (778.0, "phrase: take any questions")  # opening ends ~13:00, not 6:23
    assert sum(r["speaker"] == "chair" and r["t_rel_s"] < 0 for r in rows) == 8  # promo video read as "chair" live
    rel = parts.relabel(rows, feats)
    assert not [r for r in rel if r["t_rel_s"] < 0 and r["speaker"] == "chair"]
    assert len(parts.chair_rows(rel, "opening")) == 46 and len(parts.chair_rows(rel, "qa")) == 89


@needs_1209
def test_regression_1209_comparison_table():
    rows = [json.loads(x) for x in (RUN_1209 / "windows.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    feats = json.loads(BASELINE.read_text(encoding="utf-8"))["features"]
    rel = parts.relabel(rows, feats)
    op = parts.compare(rel, feats, "opening", ["wpm", "pause_ratio", "f0_mean", "jitter", "shimmer", "hnr"])
    want = {"wpm": 0.7, "pause_ratio": 0.3, "f0_mean": -0.3, "jitter": -0.3, "shimmer": -0.4, "hnr": -0.9}
    for f, z in want.items():
        assert round(op[f]["z"], 1) == z, (f, op[f]["z"])
    qa = [r for r in rel if r["part"] == "qa"]
    first = [r for r in qa if r["t_rel_s"] < qa[0]["t_rel_s"] + 300]  # first 5 min of the Q&A
    z = parts.compare(first, feats, "qa", ["pause_ratio"])["pause_ratio"]["z"]
    assert z == pytest.approx(1.7, abs=0.1)
