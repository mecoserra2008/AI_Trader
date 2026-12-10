"""Chair voice check for the FOMC live pipeline (FOMCV2): speaker embeddings vs a chair centroid.

Problem (2026-12-09): the camera often stays on the Chair while a reporter asks, so the face rule labels reporter speech
"chair" and leaks it into the voice aggregates. Fix: a small speaker-verification model (WeSpeaker ResNet34-LM,
VoxCeleb, 26.5 MB ONNX, 256-d embeddings, input = 80-dim Kaldi-style log-mel fbank with mean normalisation) scores
3 s chunks of speech (1.5 s hop) by cosine similarity to the Chair's centroid. A window's ``chair_voice_share`` is the
share of its speech chunks with sim >= thr; a face-chair window with share < share_min becomes "other".

Calibration (``calibrate``) uses FOMCBASE's labelled data: ASR words of the four previous Warsh pressers aligned to the
official transcripts (speaker per word). Leave-one-presser-out: centroid, chunk threshold and window share_min
from three pressers, precision / recall on the fourth. The final reference (all four) goes to
data/models/fomc_live/chair_spk_<name>.json; chunk embeddings are cached in base/spk_chunks_<date>.npz.

    python -m ai_trader.research.fomc_live.speaker calibrate [--name warsh]
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
MODEL_DIR = ROOT / "data" / "models" / "fomc_live"
SPK_MODEL = MODEL_DIR / "spk_voxceleb_resnet34_LM.onnx"
SR = 16000
CHUNK_S, HOP_S, MIN_SPEECH_S = 3.0, 1.5, 1.5


# ----------------------------------------------------------------- features
def _mel_banks(n_mels=80, n_fft=512, sr=SR, low=20.0, high=None):
    high = high or sr / 2
    mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)  # noqa: E731
    lo, hi = mel(low), mel(high)
    centers = np.linspace(lo, hi, n_mels + 2)
    fft_mel = mel(np.arange(n_fft // 2) * sr / n_fft)
    w = np.zeros((n_mels, n_fft // 2), np.float32)
    for m in range(n_mels):
        l, c, r = centers[m], centers[m + 1], centers[m + 2]
        up = (fft_mel - l) / (c - l)
        down = (r - fft_mel) / (r - c)
        w[m] = np.maximum(0, np.minimum(up, down))
    return w


_BANKS = None


def fbank(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Kaldi-compatible (to a close approximation) 80-bin log-mel fbank: 25 ms / 10 ms, povey window, pre-emphasis 0.97,
    DC removal, 512-pt FFT, power spectrum, no dither, then cepstral-mean normalisation over time. x in [-1, 1]."""
    global _BANKS
    if _BANKS is None:
        _BANKS = _mel_banks()
    x = np.asarray(x, np.float64) * 32768.0
    fl, fs = int(0.025 * sr), int(0.010 * sr)
    if len(x) < fl:
        return np.zeros((0, 80), np.float32)
    n = 1 + (len(x) - fl) // fs
    idx = np.arange(fl)[None, :] + fs * np.arange(n)[:, None]
    fr = x[idx]
    fr = fr - fr.mean(axis=1, keepdims=True)
    fr = np.concatenate([fr[:, :1] * (1 - 0.97), fr[:, 1:] - 0.97 * fr[:, :-1]], axis=1)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(fl) / (fl - 1))) ** 0.85
    spec = np.abs(np.fft.rfft(fr * win, n=512, axis=1)) ** 2
    feats = np.log(np.maximum(spec[:, :256] @ _BANKS.T, np.finfo(np.float32).eps))
    feats = feats - feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


class Embedder:
    def __init__(self, path: Path = SPK_MODEL, threads: int = 2):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        so.enable_cpu_mem_arena = False
        self.sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])

    def embed(self, chunks: list[np.ndarray]) -> np.ndarray:
        """L2-normalised embeddings, one per audio chunk (equal-length chunks are batched)."""
        if not chunks:
            return np.zeros((0, 256), np.float32)
        out = []
        feats = [fbank(c) for c in chunks]
        for i in range(0, len(feats), 8):  # batch 8 keeps activations < ~200 MB
            batch = feats[i:i + 8]
            if len({f.shape[0] for f in batch}) == 1:
                e = self.sess.run(None, {"feats": np.stack(batch)})[0]
            else:
                e = np.concatenate([self.sess.run(None, {"feats": f[None]})[0] for f in batch])
            out.append(e)
        e = np.concatenate(out)
        return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9)


def speech_chunks(x: np.ndarray, words: list[dict], dur: float, sr: int = SR,
                  hop: float = HOP_S) -> list[tuple[float, float, np.ndarray]]:
    """3 s chunks (default 1.5 s hop) that hold >= 1.5 s of ASR word time. Returns (t0, t1, samples)."""
    out, t = [], 0.0
    while t + CHUNK_S <= dur + 1e-6:
        cover = sum(max(0.0, min(w["e"], t + CHUNK_S) - max(w["s"], t)) for w in words)
        if cover >= MIN_SPEECH_S:
            out.append((t, t + CHUNK_S, x[int(t * sr):int((t + CHUNK_S) * sr)]))
        t += hop
    return out


class ChairVoice:
    """Live use: per segment, sims of its speech chunks to the Chair centroid."""

    def __init__(self, ref_path: Path, hop_s: float = 3.0):
        # live: non-overlapping chunks (5 per 15 s segment, ~0.3-0.5 s each on 2 threads) to keep the lag down
        ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
        self.centroid = np.asarray(ref["centroid"], np.float32)
        self.thr = float(ref["thr"])
        self.share_min = float(ref.get("share_min", 0.5))
        self.name = ref.get("name")
        self.hop_s = hop_s
        self.emb = Embedder()

    def segment_sims(self, wav: str, words: list[dict]) -> list[list[float]]:
        import wave

        with wave.open(wav) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        ch = speech_chunks(x, words, len(x) / SR, hop=self.hop_s)
        if not ch:
            return []
        e = self.emb.embed([c[2] for c in ch])
        return [[round(a, 2), round(float(s), 4)] for (a, _, _), s in zip(ch, e @ self.centroid)]


def voice_share(sims: list[float], thr: float) -> float | None:
    return float(np.mean([s >= thr for s in sims])) if sims else None


# ----------------------------------------------------------------- calibration (FOMCBASE labelled pressers)
def _labelled_chunks(d: str, emb: Embedder):
    from ai_trader.research.fomcbase.acoustic import load_wav
    from ai_trader.research.fomcbase.asr import label_words
    from ai_trader.research.fomcbase.text import parse_transcript

    base = ROOT / "data" / "research" / "fomc_live" / "base"
    words = json.loads((base / f"asrw_{d}.json").read_text())
    label_words(words, parse_transcript((base / "pdf" / f"FOMCpresconf{d}.txt").read_text(encoding="utf-8")))
    x, sr = load_wav(str(base / "audio" / f"{d}_full.wav"))
    dur = len(x) / sr
    rows, t, batch, embs = [], 0.0, [], []  # embed every 32 chunks: never hold the whole presser's audio
    while t + CHUNK_S <= dur:
        ww = [w for w in words if w["s"] < t + CHUNK_S and w["e"] > t]
        cover = sum(max(0.0, min(w["e"], t + CHUNK_S) - max(w["s"], t)) for w in ww)
        if cover >= MIN_SPEECH_S and len(ww) >= 3:
            share = sum(w["spk"] == "chair" for w in ww) / len(ww)
            parts = [w["part"] for w in ww if w["spk"] == "chair"]
            rows.append({"t0": t, "share": share, "part": max(set(parts), key=parts.count) if parts else "qa"})
            batch.append(x[int(t * sr):int((t + CHUNK_S) * sr)])
            if len(batch) == 32:
                embs.append(emb.embed(batch))
                batch = []
        t += HOP_S
    if batch:
        embs.append(emb.embed(batch))
    return rows, np.concatenate(embs)


def _best_thr(sim_chair: np.ndarray, sim_other: np.ndarray) -> float:
    """Threshold maximising balanced accuracy on pure chunks (chair share >= 0.9 vs <= 0.1)."""
    grid = np.linspace(-0.2, 0.9, 221)
    ba = [(np.mean(sim_chair >= g) + np.mean(sim_other < g)) / 2 for g in grid]
    return float(grid[int(np.argmax(ba))])


def _window_eval(rows, sims, thr, share_min):
    """30 s windows on a 15 s step: truth chair = >= 80% chair words (FOMCBASE rule); predicted chair = voice share >= share_min.
    Also counts pure reporter windows (<= 20% chair words) that would pass as chair (leak)."""
    t0 = np.array([r["t0"] for r in rows])
    truth_share = np.array([r["share"] for r in rows])
    c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "pure_other": 0, "pure_other_leak": 0}
    last = t0.max() if len(t0) else 0
    t = 0.0
    while t + 30 <= last + CHUNK_S:
        m = (t0 >= t) & (t0 + CHUNK_S <= t + 30)
        if m.sum() >= 4:
            ts = truth_share[m].mean()
            truth = ts >= 0.8
            pred = np.mean(sims[m] >= thr) >= share_min
            c["tp" if truth and pred else "fp" if pred else "fn" if truth else "tn"] += 1
            if ts <= 0.2:
                c["pure_other"] += 1
                c["pure_other_leak"] += int(pred)
        t += 15
    return c


def _pr(c):
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else None
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else None
    po = c["tn"] / (c["tn"] + c["fn"]) if c["tn"] + c["fn"] else None
    ro = c["tn"] / (c["tn"] + c["fp"]) if c["tn"] + c["fp"] else None
    return {"chair_precision": p, "chair_recall": r, "other_precision": po, "other_recall": ro, **c}


SHARE_GRID = (0.5, 0.6, 0.7, 0.8, 0.9)


def _fit(data: dict, train: list[str]) -> tuple[np.ndarray, float, float]:
    """Centroid (training openings, pure chair chunks), chunk threshold (balanced accuracy on pure chunks), and the window
    share_min that maximises window balanced accuracy on the training pressers."""
    cen = np.concatenate([data[k][1][[r["part"] == "opening" and r["share"] >= 0.9 for r in data[k][0]]] for k in train]).mean(0)
    cen /= np.linalg.norm(cen)
    sc = np.concatenate([data[k][1][[r["share"] >= 0.9 for r in data[k][0]]] @ cen for k in train])
    so = np.concatenate([data[k][1][[r["share"] <= 0.1 for r in data[k][0]]] @ cen for k in train])
    thr = _best_thr(sc, so)
    best = None
    for sm in SHARE_GRID:
        c = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for k in train:
            w = _window_eval(data[k][0], data[k][1] @ cen, thr, sm)
            for q in c:
                c[q] += w[q]
        ba = (c["tp"] / max(c["tp"] + c["fn"], 1) + c["tn"] / max(c["tn"] + c["fp"], 1)) / 2
        if best is None or ba > best[0] + 1e-9:
            best = (ba, sm)
    return cen, thr, best[1]


def _cached_chunks(d: str, emb):
    cache = ROOT / "data" / "research" / "fomc_live" / "base" / f"spk_chunks_{d}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        return json.loads(str(z["rows"])), z["emb"]
    rows, e = _labelled_chunks(d, emb())
    np.savez_compressed(cache, rows=json.dumps(rows), emb=e.astype(np.float32))
    return rows, e


def calibrate(name: str = "warsh", dates=("20260617", "20260729", "20260916", "20261028")) -> dict:
    holder = {}
    emb = lambda: holder.setdefault("e", Embedder())  # noqa: E731 (load the model only when a cache is missing)
    data = {}
    for d in dates:
        data[d] = _cached_chunks(d, emb)
        print(d, "chunks", len(data[d][0]), flush=True)
    keys = ("tp", "fp", "fn", "tn", "pure_other", "pure_other_leak")
    folds, tot_c, tot_w = {}, dict.fromkeys(keys[:4], 0), dict.fromkeys(keys, 0)
    for d in dates:  # leave one presser out
        cen, thr, sm = _fit(data, [k for k in dates if k != d])
        rows, e = data[d]
        sims = e @ cen
        share = np.array([r["share"] for r in rows])
        pc, po = sims[share >= 0.9], sims[share <= 0.1]
        cc = {"tp": int((pc >= thr).sum()), "fn": int((pc < thr).sum()), "fp": int((po >= thr).sum()), "tn": int((po < thr).sum())}
        wc = _window_eval(rows, sims, thr, sm)
        folds[d] = {"thr": round(thr, 3), "share_min": sm, "chunks": _pr(cc), "windows": _pr(wc),
                    "sim_chair_med": round(float(np.median(pc)), 3), "sim_other_med": round(float(np.median(po)), 3),
                    "sim_other_p95": round(float(np.percentile(po, 95)), 3), "sim_chair_p05": round(float(np.percentile(pc, 5)), 3)}
        for k in tot_c:
            tot_c[k] += cc[k]
        for k in tot_w:
            tot_w[k] += wc[k]
        print(d, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in folds[d].items() if k != "chunks"}), flush=True)
    cen, thr, sm = _fit(data, list(dates))
    ref = {"name": name, "model": SPK_MODEL.name, "centroid": [round(float(v), 6) for v in cen], "thr": round(thr, 4),
           "share_min": sm, "chunk_s": CHUNK_S, "hop_s": HOP_S, "min_speech_s": MIN_SPEECH_S,
           "train": list(dates), "eval_loo": {"chunks": _pr(tot_c), "windows": _pr(tot_w), "folds": folds}}
    out = MODEL_DIR / f"chair_spk_{name}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(ref, indent=1), encoding="utf-8")
    os.replace(tmp, out)
    print("LOO chunks", json.dumps(ref["eval_loo"]["chunks"]))
    print("LOO windows", json.dumps(ref["eval_loo"]["windows"]))
    print("final thr", ref["thr"], "share_min", sm, "->", out)
    return ref


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate(sys.argv[sys.argv.index("--name") + 1] if "--name" in sys.argv else "warsh")
