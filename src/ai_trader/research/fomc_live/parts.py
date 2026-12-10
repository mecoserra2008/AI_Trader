"""Press-conference parts, pre-show gating, by-part baseline z-scores and nervousness (FOMCV2).

Pure functions, shared by the live pipeline (``pipeline.build_window``), the artifact push (``push``) and the offline
replay of recorded windows (``relabel``), so the three agree by construction.

- **Parts.** ``pre`` (t_rel_s < 0: stream slate, promo video), ``opening`` (the Chair's prepared statement) and ``qa``.
  The Q&A starts at the first window (t_rel_s >= ``qa_min_s``) whose text has a hand-over phrase ("take any questions",
  "questions you might have", "ready to take your questions", ...), else at the first strong reporter cue
  ("Mr. Chairman", "my question", ...) once t_rel_s >= ``qa_fallback_s`` (15 min). A manual ``qa_start_s`` wins.
  On 2026-12-09 the old per-window cue rule put the Q&A at 6:23 (a "?" in the opening); the phrase rule gives ~13:00.
- **By-part z.** ``(x - mean) / sd`` with mean/sd from ``baseline.json features.<f>.by_part.<part>`` (FOMCBASE: Warsh
  speaks ~31 wpm faster and ~20 Hz lower in the Q&A than in the opening, so a pooled z is partly the part effect);
  falls back to the pooled stats when the part block is missing. No in-session widening.
- **Nervousness.** mean of the clipped (+-4) by-part z of |wpm|, pause_ratio, jitter, shimmer, filler_rate and
  neg_share (each falls back to the within-session z, then the pooled z); ``nervousness = tanh(mean / 2)``.
"""

from __future__ import annotations

import math
import re

import numpy as np

Z_FEATS = ["wpm", "pause_ratio", "filler_rate", "f0_mean", "f0_sd", "jitter", "shimmer", "hnr", "loudness",
           "valence", "arousal", "neg_share", "head_motion", "hawk_text", "tone_text"]
BASE_ALIAS = {"loudness": "loudness_db"}
CHAIR_ONLY = ["f0_mean", "f0_sd", "jitter", "shimmer", "hnr", "loudness", "valence", "arousal", "neg_share", "head_motion"]
NERV_KEYS = [("wpm_z_abs", "wpm"), ("pause_ratio_z", "pause_ratio"), ("jitter_z", "jitter"), ("shimmer_z", "shimmer"),
             ("filler_rate_z", "filler_rate"), ("neg_share_z", "neg_share")]

# hand-over to questions (Fed, ECB "we are now ready to take your questions", BoE "happy to take your questions")
QA_PHRASE = re.compile(
    r"\b(?:take|taking)\s+(?:any|your|some|a few|a couple of)?\s*(?:of\s+your\s+)?questions\b"
    r"|\b(?:answer|answering)\s+(?:any|your|some)\s+(?:of\s+your\s+)?questions\b"
    r"|\bquestions (?:that )?you (?:might|may) have\b"
    r"|\b(?:open|turn)(?:ing)?\s+(?:it|things)?\s*(?:up|over)?\s*(?:to|for)\s+(?:your\s+)?questions\b"
    r"|\bthe floor is (?:now )?open\b", re.I)
# strong reporter cues (introductions / question openers); "?" alone is not one (the Chair asks rhetorical questions)
Q_CUES = ("my question", "thanks for taking", "thank you, chair", "thank you chair", "mr. chair", "chair warsh",
          "mr. chairman", "madam chair", "madam president", "governor bailey", "follow up", "follow-up",
          "i wanted to ask", "i want to ask", "can you talk about", "could you talk about")


def strong_cue(text: str) -> bool:
    low = (text or "").lower()
    return any(c in low for c in Q_CUES)


class PartTracker:
    """Streaming part labeller. ``update(t_rel_s, text)`` -> (part, why). Once the Q&A starts it stays started."""

    def __init__(self, qa_min_s: float = 300.0, qa_fallback_s: float = 900.0, qa_start_s: float | None = None):
        self.qa_min_s, self.qa_fallback_s = qa_min_s, qa_fallback_s
        self.qa_t = qa_start_s
        self.qa_why = "manual" if qa_start_s is not None else None

    def update(self, t_rel: float | None, text: str | None) -> tuple[str, str]:
        if t_rel is None or t_rel < 0:
            return "pre", "pre_show"
        if self.qa_t is None and t_rel >= self.qa_min_s:
            m = QA_PHRASE.search(text or "")
            if m:
                self.qa_t, self.qa_why = t_rel, f"phrase: {m.group(0).lower()}"
            elif t_rel >= self.qa_fallback_s and strong_cue(text):
                self.qa_t, self.qa_why = t_rel, "fallback: reporter cue after 15 min"
        if self.qa_t is not None and t_rel >= self.qa_t:
            return "qa", self.qa_why
        return "opening", "before Q&A hand-over"


def detect_qa_start(rows: list[dict], **kw) -> tuple[float | None, str | None]:
    tr = PartTracker(**kw)
    for r in rows:
        tr.update(r.get("t_rel_s"), r.get("text"))
        if tr.qa_t is not None:
            break
    return tr.qa_t, tr.qa_why


def _fin(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def base_stats(features: dict, f: str, part: str | None) -> dict | None:
    """by_part stats for opening / qa when present (sd > 0), else the pooled block."""
    b = features.get(f) or features.get(BASE_ALIAS.get(f, ""))
    if not b:
        return None
    bp = (b.get("by_part") or {}).get(part) if part in ("opening", "qa") else None
    if bp and _fin(bp.get("mean")) and _fin(bp.get("sd")) and bp["sd"] > 0:
        return bp
    return b if _fin(b.get("mean")) and _fin(b.get("sd")) and b["sd"] > 0 else None


def z_part(x, features: dict, f: str, part: str | None) -> float | None:
    if not _fin(x):
        return None
    b = base_stats(features, f, part)
    return (x - b["mean"]) / b["sd"] if b else None


def nervousness(row: dict) -> tuple[dict, float | None, float | None]:
    """Components, raw mean z, tanh(mean/2). Uses <f>_zp, then <f>_zs, then <f>_z."""
    def zz(f):
        for suf in ("_zp", "_zs", "_z"):
            v = row.get(f + suf)
            if _fin(v):
                return v
        return None

    comps = {}
    for key, f in NERV_KEYS:
        v = zz(f)
        if v is not None and key == "wpm_z_abs":
            v = abs(v)
        comps[key] = float(np.clip(v, -4, 4)) if v is not None else None
    vals = [v for v in comps.values() if v is not None]
    m = float(np.mean(vals)) if vals else None
    return comps, m, (math.tanh(m / 2) if m is not None else None)


def gate_pre_show(row: dict) -> dict:
    """t_rel_s < 0: never a Chair window; voice/face move to <f>_other (as for reporter windows)."""
    t = row.get("t_rel_s")
    if t is not None and t < 0 and row.get("speaker") == "chair":
        row["speaker"], row["speaker_why"] = "other", "pre_show"
        for k in CHAIR_ONLY:
            if row.get(k) is not None:
                row[k + "_other"] = row[k]
            row[k] = None
    return row


def relabel(rows: list[dict], features: dict, **kw) -> list[dict]:
    """Offline replay of recorded window rows through the FOMCV2 logic: pre-show gating, parts, by-part z, nervousness.
    Returns new dicts (inputs untouched)."""
    tr = PartTracker(**kw)
    out = []
    for r0 in rows:
        r = gate_pre_show(dict(r0))
        r["part"], r["part_why"] = tr.update(r.get("t_rel_s"), r.get("text"))
        for f in Z_FEATS:
            r[f + "_zp"] = z_part(r.get(f), features, f, r["part"]) if r["part"] != "pre" else None
        if r.get("speaker") == "chair" and r["part"] != "pre":
            comps, m, n = nervousness(r)
        else:
            comps, m, n = {}, None, None
        r["nerv_components"], r["nervousness_z"], r["nervousness"] = comps, m, n
        out.append(r)
    return out


def chair_rows(rows: list[dict], part: str | None = None) -> list[dict]:
    """Chair windows that count for aggregates: speaker chair, t_rel_s >= 0, optional part filter."""
    return [r for r in rows if r.get("speaker") == "chair" and _fin(r.get("t_rel_s")) and r["t_rel_s"] >= 0
            and (part is None or r.get("part") == part)]


def compare(rows: list[dict], features: dict, part: str, feats: list[str]) -> dict:
    """Today's mean over the part's Chair windows vs the baseline's by-part mean: {f: {now, base, z, n}}."""
    cw = chair_rows(rows, part)
    out = {}
    for f in feats:
        xs = [r[f] for r in cw if _fin(r.get(f))]
        now = float(np.mean(xs)) if xs else None
        b = base_stats(features, f, part)
        out[f] = {"now": now, "base": b["mean"] if b else None,
                  "z": (now - b["mean"]) / b["sd"] if (b and now is not None) else None, "n": len(xs)}
    return out
