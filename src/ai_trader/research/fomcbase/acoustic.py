"""Acoustic window features (Praat via parselmouth) for the FOMC presser baselines.

One function, ``window_features``, so the live pipeline can compute identical numbers on its 30 s windows:

- ``f0_mean`` / ``f0_sd``: pitch in Hz over voiced frames (autocorrelation, floor 75 Hz, ceiling 300 Hz: male voice).
- ``jitter``: local jitter (Praat "Get jitter (local)", 0.0001-0.02 s, factor 1.3), a fraction.
- ``shimmer``: local shimmer (Praat "Get shimmer (local)"), a fraction.
- ``hnr``: mean harmonics-to-noise ratio in dB (cross-correlation, 0.01 s, 75 Hz, 0.1, 1.0) over frames > -199.
- ``loudness_db``: mean intensity in dB of the voiced/active frames (relative: depends on the stream gain).
- ``pause_ratio``: share of 10 ms intensity frames more than 25 dB below the window's 95th-percentile intensity and
  in runs >= 250 ms (silent pauses, De Jong & Wempe style threshold).
"""

from __future__ import annotations

import math

import numpy as np
import parselmouth
from parselmouth.praat import call

F0_FLOOR, F0_CEIL = 75.0, 300.0
PAUSE_DB, PAUSE_MIN_S = 25.0, 0.25


def window_features(samples: np.ndarray, sr: int) -> dict:
    snd = parselmouth.Sound(samples.astype(np.float64), sampling_frequency=sr)
    out = {"dur_s": snd.duration}
    inten = snd.to_intensity(minimum_pitch=F0_FLOOR, time_step=0.01)
    iv = inten.values[0]
    iv = iv[np.isfinite(iv)]
    if iv.size == 0:
        return out
    thr = np.percentile(iv, 95) - PAUSE_DB
    low = iv < thr
    min_run = int(PAUSE_MIN_S / 0.01)
    paused, run = 0, 0
    for x in np.append(low, False):
        if x:
            run += 1
        else:
            if run >= min_run:
                paused += run
            run = 0
    out["pause_ratio"] = paused / iv.size
    out["loudness_db"] = float(np.mean(iv[~low])) if (~low).any() else float("nan")
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=F0_FLOOR, pitch_ceiling=F0_CEIL)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[f0 > 0]
    out["voiced_share"] = f0.size / max(pitch.get_number_of_frames(), 1)
    if f0.size >= 20:
        out["f0_mean"] = float(f0.mean())
        out["f0_sd"] = float(f0.std(ddof=1))
        pp = call(snd, "To PointProcess (periodic, cc)", F0_FLOOR, F0_CEIL)
        out["jitter"] = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["shimmer"] = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=F0_FLOOR, silence_threshold=0.1, periods_per_window=1.0)
        hv = harm.values[0]
        hv = hv[hv > -199]
        out["hnr"] = float(hv.mean()) if hv.size else float("nan")
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in out.items()}


class _Mono16:
    """Memory-mapped 16-bit mono PCM wav; slicing returns float32 in [-1, 1] (keeps a 45 min file off the heap)."""

    def __init__(self, path: str):
        import wave

        with wave.open(path, "rb") as w:
            assert w.getnchannels() == 1 and w.getsampwidth() == 2, path
            self.sr, n = w.getframerate(), w.getnframes()
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        off = bytes(raw[:4096]).find(b"data") + 8  # first 'data' chunk
        self.pcm = np.memmap(path, dtype="<i2", mode="r", offset=off, shape=(n,))

    def __len__(self) -> int:
        return self.pcm.shape[0]

    def __getitem__(self, s):
        return np.asarray(self.pcm[s], dtype=np.float32) / 32768.0


def load_wav(path: str):
    m = _Mono16(path)
    return m, m.sr


def windows(samples: np.ndarray, sr: int, start_s: float = 0.0, end_s: float | None = None, win_s: float = 30.0):
    end_s = len(samples) / sr if end_s is None else min(end_s, len(samples) / sr)
    t = start_s
    while t + win_s * 0.5 <= end_s:
        a, b = int(t * sr), int(min(t + win_s, end_s) * sr)
        yield t, samples[a:b]
        t += win_s
