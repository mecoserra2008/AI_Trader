"""Assemble data/research/fomc_live/baseline.json from the per-presser window records.

    python -m ai_trader.research.fomcbase.build text      # official transcripts -> base/windows_text.jsonl (+ FinBERT if RAM allows)
    python -m ai_trader.research.fomcbase.build assemble  # base/windows_asr.jsonl (+ transcript windows) -> baseline.json (atomic)

ASR windows (fomcbase.asr) carry the live pipeline's own feature definitions and are the primary source. Transcript
windows (75-word chunks of the Chair's official words, ~30 s at 150 wpm) are a fallback for the text features and a
cross-check. Pooled stats use the Warsh pressers only; Powell pressers are a cross-chair reference block.
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "data" / "research" / "fomc_live" / "base"
OUT = ROOT / "data" / "research" / "fomc_live" / "baseline.json"

PRESSERS = [  # date, chair, transcript id, YouTube (introductory statement, full press conference)
    ("2026-01-28", "Powell", "20260128", "mcfZzlI9f10", "q5Q7h0HB5JQ"),
    ("2026-03-18", "Powell", "20260318", "SVrdJINZGIM", "GHkkYKb4rco"),
    ("2026-06-17", "Warsh", "20260617", "Y19yD0aEljs", "fR7oZvlk_eY"),
    ("2026-07-29", "Warsh", "20260729", "r4TBMRxMqi0", "DLFXUkOc_7I"),
    ("2026-09-16", "Warsh", "20260916", "hgpxmJrsPBY", "ELU3u2Ny7r0"),
    ("2026-10-28", "Warsh", "20261028", "hnM84eo2xQU", "hs8YWtNQQ40"),
]
LIVE_FEATS = ["wpm", "pause_ratio", "filler_rate", "f0_mean", "f0_sd", "jitter", "shimmer", "hnr", "loudness_db",
              "hawk_text", "tone_text"]
LEX_FEATS = ["hawk_lex", "tone_lex", "uncert_rate", "hedge_rate", "disfluency_rate"]
MIN_N = 20


def _pdf_url(d: str) -> str:
    return f"https://www.federalreserve.gov/mediacenter/files/FOMCpresconf{d}.pdf"


def _yt(v: str) -> str:
    return f"https://www.youtube.com/watch?v={v}"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def stage_text(model: bool = True) -> None:
    from ai_trader.research.fomcbase.text import chair_parts, chunks, lex_scores, parse_transcript

    scorer = None
    if model:
        from ai_trader.research.fomc_live.models import TextScorer
        scorer = TextScorer(floor_mb=700.0)
    rows, meta = [], []
    for date, chair, d, _, _ in PRESSERS:
        turns = parse_transcript((BASE / "pdf" / f"FOMCpresconf{d}.txt").read_text(encoding="utf-8"))
        label, opening, answers = chair_parts(turns)
        assert chair.upper() in label, (d, label)
        for part, texts in (("opening", opening), ("qa", answers)):
            for ai, txt in enumerate(texts):
                for ci, ch in enumerate(chunks(txt)):
                    lex = lex_scores(ch)
                    r = {"date": date, "chair": chair, "part": part, "answer": ai, "chunk": ci, "n_words": lex["n_words"], "text": ch,
                         "hawk_lex": lex["hawk_text"], "tone_lex": lex["tone_text"],
                         **{k: lex[k] for k in ("uncert_rate", "hedge_rate", "disfluency_rate")}}
                    if scorer is not None and scorer.models:
                        ts = scorer.score(ch)
                        r["hawk_text"], r["tone_text"] = ts["hawk_text"], ts["tone_text"]
                    rows.append(r)
        meta.append({"date": date, "chair": chair, "n_words_opening": len(opening[0].split()),
                     "n_words_qa": sum(len(a.split()) for a in answers), "n_answers": len(answers),
                     "answer_words": [len(a.split()) for a in answers]})
    _write_jsonl(BASE / "windows_text.jsonl", rows)
    (BASE / "text_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"text windows: {len(rows)}; model scores: {bool(scorer and scorer.models)}")


def _stats(v: list[float]) -> dict:
    v = [float(x) for x in v if x is not None and math.isfinite(float(x))]
    if not v:
        return {"mean": None, "sd": None, "n": 0}
    a = np.asarray(v)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if a.size > 1 else None, "n": int(a.size),
            "median": float(np.median(a)), "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}


def _feat(rows: list[dict], f: str, src: str) -> dict:
    s = _stats([r.get(f) for r in rows])
    s["by_part"] = {p: _stats([r.get(f) for r in rows if r["part"] == p]) for p in ("opening", "qa")}
    s["by_presser"] = {d: {k: v for k, v in _stats([r.get(f) for r in rows if r["date"] == d]).items() if k in ("mean", "sd", "n")}
                       for d in sorted({r["date"] for r in rows})}
    s["src"] = src
    return s


def assemble() -> dict:
    text = _read_jsonl(BASE / "windows_text.jsonl")
    asr = _read_jsonl(BASE / "windows_asr.jsonl")
    for r in asr:
        r.setdefault("loudness_db", r.get("loudness"))
    face = _read_jsonl(BASE / "windows_face.jsonl")
    meta = {m["date"]: m for m in json.loads((BASE / "text_meta.json").read_text(encoding="utf-8"))}
    dur = json.loads((BASE / "durations.json").read_text()) if (BASE / "durations.json").exists() else {}
    warsh = lambda rows: [r for r in rows if r["chair"] == "Warsh"]  # noqa: E731
    feats, transcript = {}, {}
    for f in LIVE_FEATS + LEX_FEATS:
        a = _feat(warsh(asr), f, "asr_windows") if asr else {"n": 0}
        t = _feat(warsh(text), f, "transcript_chunks") if any(r.get(f) is not None for r in text) else {"n": 0}
        if t["n"]:
            transcript[f] = t
        if a["n"] >= MIN_N:
            feats[f] = a
        elif t["n"] >= MIN_N:
            feats[f] = t
    if face:
        for f in ("valence", "arousal", "neg_share", "head_motion"):
            feats[f] = _feat(warsh(face), f, "video_1fps")
    ans = [n for m in meta.values() if m["chair"] == "Warsh" for n in m["answer_words"]]
    feats["answer_words"] = {**_stats(ans), "by_part": {"qa": _stats(ans)}, "src": "official transcript"}
    asr_dates = sorted({r["date"] for r in warsh(asr)})
    doc = {
        "as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": "fomcbase-v2",
        "pressers": [{"date": dt, "chair": ch, "source_urls": [_pdf_url(d), _yt(o), _yt(f)],
                      "n_words_chair": meta[dt]["n_words_opening"] + meta[dt]["n_words_qa"],
                      "n_words_opening": meta[dt]["n_words_opening"], "n_words_qa": meta[dt]["n_words_qa"],
                      "n_answers": meta[dt]["n_answers"], "duration_s": dur.get(d),
                      "in_pooled_baseline": ch == "Warsh", "audio_windows": dt in asr_dates}
                     for dt, ch, d, o, f in PRESSERS],
        "features": feats,
        "transcript_features": transcript,
        "reference_powell": {f: _feat([r for r in text if r["chair"] == "Powell"], f, "transcript_chunks")
                             for f in ["hawk_text", "tone_text"] + LEX_FEATS if any(r.get(f) is not None for r in text)},
        "notes": NOTES + [f"audio/ASR windows present for: {asr_dates or 'none yet'}"],
    }
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    os.replace(tmp, OUT)
    print("wrote", OUT, doc["as_of"], {k: (v["n"], v.get("src")) for k, v in feats.items()})
    return doc


NOTES = [
    "Pooled stats = Warsh as Chairman only (2026-06-17, 07-29, 09-16, 10-28; chair verified from each transcript header). "
    "Powell 2026-01-28 / 03-18 are in reference_powell (text only), not pooled.",
    "Primary unit: a 30 s window on a 15 s step (as FOMCLIVE) of the full Fed YouTube press-conference audio, kept when "
    ">= 80% of its ASR words are the Chair's (words aligned to the official transcript). Features computed with "
    "ai_trader.research.fomc_live.models (voice_features, speech_stats, TextScorer), so definitions match the live rows; "
    "faster-whisper tiny.en here vs the live ASR model can shift wpm / filler_rate slightly.",
    "Overlapping windows (15 s step) and within-presser autocorrelation: n overstates information; by_presser gives the "
    "between-presser spread (4 pressers).",
    "hawk_text / tone_text = FinBERT-FOMC hawk/dove and ProsusAI/finbert (FOMCLIVE's int8 ONNX). hawk_lex / tone_lex / "
    "uncert_rate / hedge_rate / disfluency_rate = FOMCBASE lexicons (src/ai_trader/research/fomcbase/text.py).",
    "transcript_features = the same text scores on 75-word chunks of the official transcript (cleaner text than ASR, "
    "no fillers: transcripts drop um/uh). A feature falls back to it when ASR windows are missing (see src).",
    "loudness_db is uncalibrated (stream gain): FOMCLIVE should prefer session z for it.",
    "Face features (valence, arousal, neg_share) not built: skipped for RAM/time on 2026-12-09.",
]

if __name__ == "__main__":
    {"text": lambda: stage_text(model="--no-model" not in sys.argv), "assemble": assemble}[sys.argv[1]]()
