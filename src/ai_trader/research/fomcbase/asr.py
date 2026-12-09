"""ASR-timed Chair windows for the full press-conference audio, with FOMCLIVE's own feature functions.

Stage ``asr`` (faster-whisper tiny.en, int8, 2 threads, word timestamps) caches timed words per 3-min piece; at most 3
pieces per process because RSS creeps per call (cap 400 MB) - the caller re-runs until done (exit code 3 = more to do).
Stage ``windows`` aligns ASR words to the official transcript (difflib on normalised tokens) so each word inherits a
speaker and part, then builds 30 s windows on a 15 s step like the live pipeline. A window is a Chair window when
>= 80% of its words are the Chair's. Per window, features come from ``ai_trader.research.fomc_live.models``
(voice_features, speech_stats, TextScorer: FinBERT-FOMC hawk/dove and ProsusAI/finbert tone, int8 ONNX), so baseline
and live numbers share one definition; the FOMCBASE lexicon scores are added as hawk_lex / tone_lex / uncert_rate /
hedge_rate / disfluency_rate. clock_min = minutes since video start (~presser start: the Chair's "Good day" is at ~7 s).

    python -m ai_trader.research.fomcbase.asr asr 20260617
    python -m ai_trader.research.fomcbase.asr windows 20260617 [...]
"""

from __future__ import annotations

import difflib
import json
import os
import re
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "data" / "research" / "fomc_live" / "base"
TOK = re.compile(r"[a-z0-9]+")
CHAIR_SHARE = 0.8
WIN_S, STEP_S = 30.0, 15.0
PIECE_S, PIECES_PER_RUN = 180, 2


def asr(d: str) -> None:
    from faster_whisper import WhisperModel

    from ai_trader.research.fomcbase.acoustic import load_wav

    wav = BASE / "audio" / f"{d}_full.wav"
    x, sr = load_wav(str(wav))
    model, done = None, 0
    n_pieces = int(np.ceil(len(x) / (PIECE_S * sr)))
    for i in range(n_pieces):
        cp = BASE / "asrw" / f"{d}_c{i:02d}.json"
        if cp.exists():
            continue
        if done == PIECES_PER_RUN:
            sys.exit(3)
        if model is None:
            model = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=2, num_workers=1)
        c0 = i * PIECE_S * sr
        segs, _ = model.transcribe(x[c0:c0 + PIECE_S * sr], language="en", beam_size=1, vad_filter=True,
                                   condition_on_previous_text=False, word_timestamps=True)
        off = c0 / sr
        words = [{"w": w.word.strip(), "s": round(w.start + off, 3), "e": round(w.end + off, 3), "p": round(w.probability, 3)}
                 for s in segs for w in (s.words or [])]
        cp.parent.mkdir(exist_ok=True)
        cp.write_text(json.dumps(words))
        done += 1
        print(f"  asr {d}: piece {i + 1}/{n_pieces}", flush=True)
    allw = []
    for i in range(n_pieces):
        allw += json.loads((BASE / "asrw" / f"{d}_c{i:02d}.json").read_text())
    (BASE / f"asrw_{d}.json").write_text(json.dumps(allw))
    dur = json.loads((BASE / "durations.json").read_text()) if (BASE / "durations.json").exists() else {}
    dur[d] = len(x) / sr
    (BASE / "durations.json").write_text(json.dumps(dur))


def label_words(words: list[dict], turns) -> None:
    """Adds 'spk' (chair/other) and 'part' (opening/qa) to each ASR word by aligning to the official transcript."""
    chair = next(t.speaker for t in turns if t.speaker.startswith("CHAIR"))
    ref, ref_lab = [], []
    seen = 0
    for t in turns:
        seen += t.speaker == chair
        lab = ("chair" if t.speaker == chair else "other", "opening" if (t.speaker == chair and seen == 1) else "qa")
        for w in TOK.findall(t.text.lower()):
            ref.append(w)
            ref_lab.append(lab)
    hyp, owner = [], []
    for i, w in enumerate(words):
        for tok in TOK.findall(w["w"].lower()):
            hyp.append(tok)
            owner.append(i)
    lab = [None] * len(words)
    for a, b, n in difflib.SequenceMatcher(a=hyp, b=ref, autojunk=False).get_matching_blocks():
        for k in range(n):
            lab[owner[a + k]] = ref_lab[b + k]
    last = ("chair", "opening")
    for w, lb in zip(words, lab):
        if lb is not None:
            last = lb
        w["spk"], w["part"] = last


def _write_wav(path: str, seg: np.ndarray, sr: int) -> None:
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes())


def windows(ds: list[str]) -> None:
    from ai_trader.research.fomc_live.models import speech_stats, voice_features
    from ai_trader.research.fomcbase.acoustic import load_wav
    from ai_trader.research.fomcbase.build import PRESSERS
    from ai_trader.research.fomcbase.text import lex_scores, parse_transcript

    path = BASE / "windows_asr.jsonl"
    old = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    tmpwav = os.path.join(tempfile.gettempdir(), f"fomcbase_{os.getpid()}.wav")
    for d in ds:
        date, chair = next((p[0], p[1]) for p in PRESSERS if p[2] == d)
        words = json.loads((BASE / f"asrw_{d}.json").read_text())
        label_words(words, parse_transcript((BASE / "pdf" / f"FOMCpresconf{d}.txt").read_text(encoding="utf-8")))
        x, sr = load_wav(str(BASE / "audio" / f"{d}_full.wav"))
        total = len(x) / sr
        rows, t = [], 0.0
        while t + WIN_S <= total:
            ww = [w for w in words if t <= w["s"] < t + WIN_S]
            nch = sum(w["spk"] == "chair" for w in ww)
            if len(ww) >= 10 and nch / len(ww) >= CHAIR_SHARE:
                _write_wav(tmpwav, x[int(t * sr):int((t + WIN_S) * sr)], sr)
                text = " ".join(w["w"] for w in ww)
                parts = [w["part"] for w in ww if w["spk"] == "chair"]
                lex = lex_scores(text)
                rows.append({"date": date, "chair": chair, "part": max(set(parts), key=parts.count), "t0": t,
                             "clock_min": t / 60.0, **voice_features(tmpwav), **speech_stats(ww, WIN_S),
                             "text": text,
                             "hawk_lex": lex["hawk_text"], "tone_lex": lex["tone_text"],
                             **{k: lex[k] for k in ("uncert_rate", "hedge_rate", "disfluency_rate")}})
            t += STEP_S
        old = [r for r in old if r["date"] != date] + rows
        n_open = sum(r["part"] == "opening" for r in rows)
        print(date, "words", len(words), "chair windows", len(rows), "opening", n_open, "qa", len(rows) - n_open, flush=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in old), encoding="utf-8")
        os.replace(tmp, path)
    if os.path.exists(tmpwav):
        os.remove(tmpwav)


def one_model_scorer(key: str):
    """FOMCLIVE's TextScorer with only one of its two ONNX models loaded (both at once exceed the 400 MB cap)."""
    import json as _json

    import onnxruntime as ort
    from tokenizers import Tokenizer

    from ai_trader.research.fomc_live.models import MODEL_DIR, TextScorer

    sc = TextScorer.__new__(TextScorer)
    tok = Tokenizer.from_file(str(MODEL_DIR / f"{key}_tokenizer.json"))
    tok.enable_truncation(128)
    tok.enable_padding()
    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 2, 1
    so.enable_cpu_mem_arena = False
    sess = ort.InferenceSession(str(MODEL_DIR / f"{key}_int8.onnx"), sess_options=so, providers=["CPUExecutionProvider"])
    lab = {int(k): v for k, v in _json.load(open(MODEL_DIR / f"{key}_labels.json")).items()}
    sc.models, sc.cache = {key: (tok, sess, lab)}, {}
    return sc


def score(key: str, files: list[str]) -> None:
    """Adds hawk_text (key=hawk) or tone_text (key=tone) to window files, in place (atomic rewrite)."""
    sc = one_model_scorer(key)
    field = {"hawk": "hawk_text", "tone": "tone_text"}[key]
    for f in files:
        path = BASE / f
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in rows:
            if r.get(field) is None and r.get("text"):
                s = sc.score(r["text"])
                r[field] = s[field]
                r["n_sent"] = s["n_sent"]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        os.replace(tmp, path)
        print(key, f, sum(r.get(field) is not None for r in rows), "/", len(rows), flush=True)


if __name__ == "__main__":
    {"asr": lambda a: asr(a[0]), "windows": windows, "score": lambda a: score(a[0], a[1:])}[sys.argv[1]](sys.argv[2:])
