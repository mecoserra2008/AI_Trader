"""Face baseline (valence / arousal / neg_share / head_motion) from the previous Warsh pressers' video (FOMCV2).

Same definitions as the live pipeline: video sampled at 1 fps, scaled to 640 px wide, YuNet face detector + HSEmotion
enet_b0_8_va_mtl (``ai_trader.research.fomc_live.models.Face``). Per 30 s window the live rule applies: the window counts
as an on-camera Chair window when a face is found in >= 50% of frames and the mean face box is >= 1% of the frame.
Windows are the FOMCBASE ASR Chair windows (``base/windows_asr.jsonl``: >= 80% of the words are the Chair's, with part
opening / qa), so the face baseline is aligned with the voice baseline.

    python -m ai_trader.research.fomcbase.face run 20260617 [20260729 ...]   # download -> frames -> delete video
    python -m ai_trader.research.fomcbase.face windows                        # base/windows_face.jsonl
    python -m ai_trader.research.fomcbase.face patch                          # add face features to baseline.json (atomic)

Ops: one video at a time; free RAM >= 1 GB is checked before each video; 2 threads; the raw video is deleted as soon as
the per-frame features are written (``base/face_frames_<d>.jsonl``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
BASE = ROOT / "data" / "research" / "fomc_live" / "base"
OUT = ROOT / "data" / "research" / "fomc_live" / "baseline.json"
YTDLP = str(ROOT / ".venv" / "Scripts" / "yt-dlp.exe")
FACE_FEATS = ["valence", "arousal", "neg_share", "head_motion"]
FACE_RATE_MIN, FACE_AREA_MIN = 0.5, 0.01  # live pipeline defaults (--face-rate-min / --face-area-min)
W, H = 640, 360
MIN_FREE_MB = 1024


def _video_id(d: str) -> str:
    from ai_trader.research.fomcbase.build import PRESSERS

    return next(p[4] for p in PRESSERS if p[2] == d)


def download(d: str) -> Path:
    from ai_trader.research.fomc_live.models import free_ram_mb

    fr = free_ram_mb()
    if fr < MIN_FREE_MB:
        raise SystemExit(f"free RAM {fr:.0f} MB < {MIN_FREE_MB} MB: not starting {d}")
    vdir = BASE / "video"
    vdir.mkdir(exist_ok=True)
    out = vdir / f"{d}.mp4"
    if out.exists():
        return out
    subprocess.run([YTDLP, "--js-runtimes", "node", "-f", "134/396/243/bv*[height<=360]", "--concurrent-fragments", "1", "--no-part", "-q",
                    "-o", str(out), f"https://www.youtube.com/watch?v={_video_id(d)}"], check=True, timeout=1800)
    return out


def frames(d: str, video: Path) -> Path:
    """1 fps raw BGR frames piped from ffmpeg -> Face.frame_img -> base/face_frames_<d>.jsonl (t = seconds from start)."""
    from ai_trader.research.fomc_live.models import Face

    face = Face()
    outp = BASE / f"face_frames_{d}.jsonl"
    tmp = outp.with_suffix(".tmp")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-threads", "1", "-i", str(video),
           "-vf", f"fps=1,scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=W * H * 3)
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        while True:
            buf = p.stdout.read(W * H * 3)
            if len(buf) < W * H * 3:
                break
            img = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
            r = face.frame_img(img)
            r.pop("emo", None)
            f.write(json.dumps({"t": n, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}}) + "\n")
            n += 1
    p.wait()
    os.replace(tmp, outp)
    print(f"{d}: {n} frames", flush=True)
    return outp


def run(ds: list[str]) -> None:
    for d in ds:  # sequential, one video at a time
        if (BASE / f"face_frames_{d}.jsonl").exists():
            print(d, "frames already done", flush=True)
            continue
        v = download(d)
        try:
            frames(d, v)
        finally:
            v.unlink(missing_ok=True)  # never keep the raw video


def window_face(fr: list[dict]) -> dict:
    """Live build_window face aggregation for one 30 s window of per-frame results."""
    ok = [r for r in fr if r.get("ok")]
    rate = len(ok) / len(fr) if fr else 0.0

    def mean(k):
        xs = [r[k] for r in ok if r.get(k) is not None]
        return float(np.mean(xs)) if xs else None

    area = mean("area")
    cam = rate >= FACE_RATE_MIN and (area or 0) >= FACE_AREA_MIN
    out = {"face_ok": round(rate, 3), "n_frames": len(fr), "face_area": area, "cam_chair": cam}
    for k, src in (("valence", "valence"), ("arousal", "arousal"), ("neg_share", "neg_share"), ("head_motion", "motion")):
        out[k] = mean(src) if cam else None
    return out


def windows() -> list[dict]:
    from ai_trader.research.fomcbase.build import PRESSERS

    asr = [json.loads(x) for x in (BASE / "windows_asr.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = []
    for date, chair, d, _, _ in PRESSERS:
        p = BASE / f"face_frames_{d}.jsonl"
        if not p.exists():
            continue
        fr = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        for w in (r for r in asr if r["date"] == date):
            sel = [f for f in fr if w["t0"] <= f["t"] < w["t0"] + 30]
            rows.append({"date": date, "chair": chair, "part": w["part"], "t0": w["t0"], **window_face(sel)})
    tmp = BASE / "windows_face.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, BASE / "windows_face.jsonl")
    for date in sorted({r["date"] for r in rows}):
        rr = [r for r in rows if r["date"] == date]
        print(date, "chair windows", len(rr), "on camera", sum(r["cam_chair"] for r in rr), flush=True)
    return rows


def patch_baseline() -> dict:
    """Adds features.{valence, arousal, neg_share, head_motion} (pooled, by_part, by_presser) to baseline.json, atomically.
    Leaves every other key untouched (no recompute of the voice / text baseline)."""
    from ai_trader.research.fomcbase.build import _feat

    rows = [json.loads(x) for x in (BASE / "windows_face.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rows = [r for r in rows if r["chair"] == "Warsh" and r.get("cam_chair")]
    doc = json.loads(OUT.read_text(encoding="utf-8"))
    for f in FACE_FEATS:
        doc["features"][f] = _feat(rows, f, "video_1fps")
    doc["version"] = "fomcbase-v2.1-face"
    doc["face_as_of"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    doc["notes"] = [n for n in doc.get("notes", []) if not n.startswith("Face features")] + [(
        "Face features (valence, arousal, neg_share, head_motion; FOMCV2 2026-12-10): YouTube video of the 4 Warsh pressers at "
        "1 fps, 640x360, YuNet + HSEmotion enet_b0_8_va_mtl (FOMCLIVE's Face); per FOMCBASE Chair window (>= 80% Chair "
        "words), kept when the live camera rule holds (face in >= 50% of frames, mean box >= 1% of frame).")]
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    os.replace(tmp, OUT)
    for f in FACE_FEATS:
        b = doc["features"][f]
        print(f, {p: (round(v["mean"], 3), round(v["sd"], 3), v["n"]) if v["n"] > 1 else v for p, v in b["by_part"].items()})
    return doc


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(sys.argv[2:])
    elif cmd == "windows":
        windows()
    elif cmd == "patch":
        patch_baseline()
