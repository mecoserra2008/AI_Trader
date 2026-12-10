"""Model wrappers for the FOMC live pipeline: ASR, text (hawk/dove + tone), voice, face.

All CPU, <= 2 threads each. RAM is checked before each load; below the floor the
smaller fallback is used.
"""
from __future__ import annotations

import ctypes
import os
import re
from pathlib import Path

import numpy as np

THREADS = 2
ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = ROOT / "data" / "models" / "fomc_live"

HAWK_MODEL = "LorenzoAleCon29/finbert-fomc-hawkish-dovish"  # BERT-base, labels dovish/hawkish/neutral
TONE_MODEL = "ProsusAI/finbert"  # BERT-base, positive/negative/neutral
FACE_DET = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
FACE_EMO = Path.home() / ".hsemotion" / "enet_b0_8_va_mtl.onnx"
EMO_CLASSES = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
NEG_EMO = {"anger", "contempt", "disgust", "fear", "sadness"}

FILLERS = {"um", "uh", "er", "ah", "hmm", "mm", "erm"}
FILLER_PHRASES = ("you know", "i mean", "sort of", "kind of")


def free_ram_mb() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
    try:
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2**20
    except Exception:
        return float("nan")


def rss_mb() -> float:
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 2**20
    except Exception:
        return float("nan")


# ----------------------------------------------------------------- ASR
class ASR:
    def __init__(self, size: str = "small.en", floor_mb: float = 700.0, log=print):
        from faster_whisper import WhisperModel
        fr = free_ram_mb()
        if size == "small.en" and fr < floor_mb + 450:
            log(f"ASR: free RAM {fr:.0f} MB -> falling back to base.en")
            size = "base.en"
        self.size = size
        self.m = WhisperModel(size, device="cpu", compute_type="int8", cpu_threads=THREADS, num_workers=1)

    def transcribe(self, wav: str):
        import wave as _wave
        with _wave.open(wav) as w:  # 16 kHz mono s16 from ffmpeg; avoids PyAV decode
            audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        segs, _ = self.m.transcribe(audio, language="en", beam_size=1, word_timestamps=True,
                                    vad_filter=True, vad_parameters={"min_silence_duration_ms": 300},
                                    condition_on_previous_text=False)
        words = []
        for s in segs:
            for w in (s.words or []):
                words.append({"w": w.word.strip(), "s": round(w.start, 2), "e": round(w.end, 2),
                              "p": round(w.probability, 3)})
        return words


# ----------------------------------------------------------------- text
_SENT = re.compile(r"(?<!\s[A-Z]\.)(?<![A-Z]\.[A-Z]\.)(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    out = [s.strip() for s in _SENT.split(text) if len(s.strip().split()) >= 4]
    return out


class TextScorer:
    """Hawk/dove (FinBERT-FOMC hawkish-dovish) and tone (ProsusAI/finbert), int8 ONNX, no torch at runtime."""

    def __init__(self, floor_mb: float = 700.0, log=print):
        import json as _json

        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.models = {}
        for key in ("hawk", "tone"):
            fr = free_ram_mb()
            if fr < floor_mb + 150:
                log(f"text: free RAM {fr:.0f} MB, skipping {key}")
                continue
            tok = Tokenizer.from_file(str(MODEL_DIR / f"{key}_tokenizer.json"))
            tok.enable_truncation(128)
            tok.enable_padding()
            so = ort.SessionOptions()
            so.intra_op_num_threads = THREADS
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(MODEL_DIR / f"{key}_int8.onnx"), sess_options=so,
                                        providers=["CPUExecutionProvider"])
            lab = {int(k): v for k, v in _json.load(open(MODEL_DIR / f"{key}_labels.json")).items()}
            self.models[key] = (tok, sess, lab)
        self.cache: dict[tuple[str, str], dict] = {}

    def _run(self, key, todo):
        tok, sess, lab = self.models[key]
        enc = tok.encode_batch(todo)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        am = np.array([e.attention_mask for e in enc], dtype=np.int64)
        tt = np.array([e.type_ids for e in enc], dtype=np.int64)
        lg = sess.run(None, {"input_ids": ids, "attention_mask": am, "token_type_ids": tt})[0]
        e = np.exp(lg - lg.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True), lab

    def _probs(self, key: str, sents: list[str]) -> list[dict]:
        if key not in self.models:
            return [{} for _ in sents]
        todo = [x for x in dict.fromkeys(sents) if (key, x) not in self.cache]
        if todo:
            p, lab = self._run(key, todo)
            for x, row in zip(todo, p):
                self.cache[(key, x)] = {lab[i]: float(row[i]) for i in range(len(row))}
        if len(self.cache) > 5000:
            self.cache.clear()
        return [self.cache.get((key, x), {}) for x in sents]

    def score(self, text: str) -> dict:
        sents = split_sentences(text)
        if not sents:
            return {"hawk_text": None, "tone_text": None, "n_sent": 0, "sent_scores": []}
        hp = self._probs("hawk", sents)
        tp = self._probs("tone", sents)
        hawk = [d.get("hawkish", 0) - d.get("dovish", 0) for d in hp if d]
        tone = [d.get("positive", 0) - d.get("negative", 0) for d in tp if d]
        per = []
        for s, h, t in zip(sents, hp, tp):
            per.append({"s": s[:200], "hawk": round(h.get("hawkish", 0) - h.get("dovish", 0), 3) if h else None,
                        "tone": round(t.get("positive", 0) - t.get("negative", 0), 3) if t else None})
        return {"hawk_text": float(np.mean(hawk)) if hawk else None,
                "tone_text": float(np.mean(tone)) if tone else None,
                "n_sent": len(sents), "sent_scores": per}


# ----------------------------------------------------------------- voice
def voice_features(wav: str, words: list[dict] | None = None) -> dict:
    """Praat features on voiced speech: F0 mean/sd (Hz), jitter local, shimmer local, HNR (dB), loudness (dB)."""
    import parselmouth
    from parselmouth.praat import call
    out = {"f0_mean": None, "f0_sd": None, "jitter": None, "shimmer": None, "hnr": None, "loudness": None,
           "voiced_frac": None}
    try:
        snd = parselmouth.Sound(wav)
        if snd.get_total_duration() < 1.0:
            return out
        pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=350)
        f0 = pitch.selected_array["frequency"]
        v = f0[f0 > 0]
        out["voiced_frac"] = round(float(len(v) / max(len(f0), 1)), 3)
        if len(v) < 30:
            return out
        out["f0_mean"] = round(float(np.mean(v)), 2)
        out["f0_sd"] = round(float(np.std(v)), 2)
        pp = call(snd, "To PointProcess (periodic, cc)", 70, 350)
        out["jitter"] = round(float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)), 5)
        out["shimmer"] = round(float(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)), 5)
        harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=70)
        hv = harm.values[harm.values > -200]
        out["hnr"] = round(float(np.mean(hv)), 2) if len(hv) else None
        inten = snd.to_intensity(minimum_pitch=70)
        iv = inten.values.flatten()
        iv = iv[np.isfinite(iv)]
        out["loudness"] = round(float(np.mean(iv)), 2) if len(iv) else None
    except Exception as e:  # keep going
        out["err"] = str(e)[:120]
    return out


def speech_stats(words: list[dict], dur: float) -> dict:
    n = len(words)
    toks = [re.sub(r"[^a-z']", "", w["w"].lower()) for w in words]
    fill = sum(1 for t in toks if t in FILLERS)
    txt = " ".join(toks)
    fill += sum(txt.count(p) for p in FILLER_PHRASES)
    speech = 0.0
    if words:
        # speaking time = sum of word durations + short intra-phrase gaps (<0.25 s)
        for i, w in enumerate(words):
            speech += max(0.0, w["e"] - w["s"])
            if i + 1 < n:
                g = words[i + 1]["s"] - w["e"]
                if 0 < g < 0.25:
                    speech += g
    pause_ratio = 1.0 - min(speech / dur, 1.0) if dur > 0 else None
    span = (words[-1]["e"] - words[0]["s"]) if n >= 2 else 0
    wpm = n / span * 60 if span > 3 else None
    return {"n_words": n, "wpm": round(wpm, 1) if wpm else None,
            "pause_ratio": round(pause_ratio, 3) if pause_ratio is not None else None,
            "fillers": fill, "filler_rate": round(fill / n, 4) if n else None}


# ----------------------------------------------------------------- face
class Face:
    def __init__(self):
        import cv2
        import onnxruntime as ort
        cv2.setNumThreads(THREADS)
        self.cv2 = cv2
        self.det = cv2.FaceDetectorYN.create(str(FACE_DET), "", (320, 320), 0.7, 0.3, 50)
        so = ort.SessionOptions()
        so.intra_op_num_threads = THREADS
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(FACE_EMO), sess_options=so, providers=["CPUExecutionProvider"])
        self.prev_nose = None

    def _prep(self, img):
        cv2 = self.cv2
        x = cv2.resize(img, (224, 224)).astype(np.float32) / 255
        x[..., 0] = (x[..., 0] - 0.485) / 0.229
        x[..., 1] = (x[..., 1] - 0.456) / 0.224
        x[..., 2] = (x[..., 2] - 0.406) / 0.225
        return x.transpose(2, 0, 1)[np.newaxis]

    def frame(self, path: str) -> dict:
        img = self.cv2.imread(path)
        if img is None:
            return {"ok": False}
        return self.frame_img(img)

    def frame_img(self, img) -> dict:
        """Same as frame() on a decoded BGR image (FOMCBASE face baseline pipes raw frames from ffmpeg)."""
        cv2 = self.cv2
        h, w = img.shape[:2]
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(img)
        if faces is None or len(faces) == 0:
            self.prev_nose = None
            return {"ok": False, "n_faces": 0}
        # chair = largest face
        f = max(faces, key=lambda r: r[2] * r[3])
        x, y, fw, fh = [int(v) for v in f[:4]]
        area = fw * fh / (w * h)
        cx = (x + fw / 2) / w
        pad = int(0.1 * max(fw, fh))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        crop = img[y0:min(h, y + fh + pad), x0:min(w, x + fw + pad)]
        if crop.size == 0 or fw < 40:
            return {"ok": False, "n_faces": len(faces), "small": True}
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        s = self.sess.run(None, {"input": self._prep(rgb)})[0][0]
        logits = s[:8]
        e = np.exp(logits - logits.max())
        e /= e.sum()
        nose = np.array([f[8], f[9]]) / fw  # landmark 2 = nose tip, normalised by face width
        motion = float(np.linalg.norm(nose - self.prev_nose)) if self.prev_nose is not None else None
        self.prev_nose = nose
        return {"ok": True, "n_faces": len(faces), "area": round(area, 4), "cx": round(cx, 3),
                "valence": float(s[8]), "arousal": float(s[9]),
                "emo": {c: float(p) for c, p in zip(EMO_CLASSES, e)},
                "neg_share": float(sum(p for c, p in zip(EMO_CLASSES, e) if c in NEG_EMO)),
                "motion": motion}
