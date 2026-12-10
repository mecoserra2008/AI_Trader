"""FOMC live pipeline main loop.

Usage (normally via scripts/fomc_live.py):
  python -m ai_trader.research.fomc_live.pipeline --source live --date 20261209
  python -m ai_trader.research.fomc_live.pipeline --source replay --input clip.mp4 --out <dir>

Research only. No orders, no keys.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import threading
import time
import traceback
import wave
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from . import feeds, parts
from . import sep as sepmod
from .models import ASR, Face, TextScorer, free_ram_mb, rss_mb, speech_stats, voice_features

ROOT = Path(__file__).resolve().parents[4]
YTDLP = str(ROOT / ".venv" / "Scripts" / "yt-dlp.exe")
LIVE_PAGE = "https://www.youtube.com/@federalreserve/live"
# federalreserve.gov/live-broadcast.htm embeds this Brightcove live video (account 66043936001)
BC_LIVE = "https://players.brightcove.net/66043936001/default_default/index.html?videoId=6376885161112"
SEG = 15.0
EWMA_HL_S = 120.0
ALPHA = 1 - 0.5 ** (SEG / EWMA_HL_S)

# features that get baseline / session z-scores (shared with parts.py / push.py)
Z_FEATS = parts.Z_FEATS
BASE_ALIAS = parts.BASE_ALIAS
Q_CUES = parts.Q_CUES


def utc():
    return datetime.now(timezone.utc)


class Writer:
    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")
        self.lock = threading.Lock()

    def row(self, obj):
        with self.lock:
            self.f.write(json.dumps(obj, ensure_ascii=False, default=_js) + "\n")
            self.f.flush()


def _js(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, datetime):
        return o.isoformat()
    return str(o)


def _r(x, n=4):
    if x is None:
        return None
    try:
        if math.isnan(x):
            return None
    except TypeError:
        return x
    return round(float(x), n)


class Pipeline:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.raw = self.out / "raw"
        (self.raw / "audio").mkdir(parents=True, exist_ok=True)
        (self.raw / "frames").mkdir(parents=True, exist_ok=True)
        self.stop_at = datetime.fromisoformat(a.stop_at) if a.stop_at else None
        self.t0_rel = datetime.fromisoformat(a.t0) if a.t0 else None
        self.errors = deque(maxlen=20)
        self.stage = "init"
        self.last_window = None
        self.lag_s = None
        self.stream_url = None
        self.ff = None
        self.stopping = False
        self.log_lock = threading.Lock()
        self.win_w = Writer(self.out / "windows.jsonl")
        self.seg_w = Writer(self.out / "segments.jsonl")
        self.px_w = Writer(self.out / "prices.jsonl")
        self.seg_done = {}  # seg index -> dict
        self.frames: list[tuple[float, dict]] = []  # (epoch, face result)
        self.baseline = {}
        self.baseline_t = 0.0
        self.session_hist: dict[str, list[float]] = {k: [] for k in Z_FEATS}
        self.ewma = {}
        self.prev_wpm = None
        self.chair_f0: list[float] = []
        self.models_info = {}
        self.parts = parts.PartTracker(qa_min_s=a.qa_min_s, qa_fallback_s=a.qa_fallback_s, qa_start_s=a.qa_start_s)
        self.chair_voice = None

    # ------------------------------------------------------------ util
    def log(self, *m):
        s = f"{utc().strftime('%H:%M:%S')} " + " ".join(str(x) for x in m)
        with self.log_lock:
            print(s, flush=True)

    def err(self, where, e):
        msg = f"{where}: {type(e).__name__}: {str(e)[:200]}"
        self.errors.append({"t": utc().isoformat(), "e": msg})
        self.log("ERR", msg)

    def should_stop(self):
        return self.stopping or (self.stop_at is not None and utc() >= self.stop_at)

    # ------------------------------------------------------------ models
    def load_models(self):
        self.stage = "loading_models"
        self.log(f"free RAM before models {free_ram_mb():.0f} MB, rss {rss_mb():.0f} MB")
        self.text = TextScorer(floor_mb=self.a.floor_mb, log=self.log)
        self.log(f"text loaded {list(self.text.models)} rss {rss_mb():.0f} MB free {free_ram_mb():.0f}")
        self.asr = ASR(self.a.asr, floor_mb=self.a.floor_mb, log=self.log)
        self.log(f"ASR {self.asr.size} rss {rss_mb():.0f} MB free {free_ram_mb():.0f}")
        self.face = Face()
        self.log(f"face loaded rss {rss_mb():.0f} MB free {free_ram_mb():.0f}")
        spk = Path(self.a.chair_voice) if self.a.chair_voice else None
        if spk is not None and spk.exists() and free_ram_mb() >= self.a.floor_mb + 100:
            from .speaker import ChairVoice
            try:
                self.chair_voice = ChairVoice(spk)
                self.log(f"chair voice check loaded ({spk.name}, thr {self.chair_voice.thr}) rss {rss_mb():.0f} MB")
            except Exception as e:
                self.err("chair_voice", e)
        self.models_info = {"asr": f"faster-whisper {self.asr.size} int8", "text": list(self.text.models),
                            "face": "YuNet 2023mar + HSEmotion enet_b0_8_va_mtl (onnx)",
                            "speaker": f"WeSpeaker ResNet34-LM vs {spk.name}" if self.chair_voice else "f0 rule",
                            "rss_mb": round(rss_mb())}

    # ------------------------------------------------------------ capture
    def resolve_live(self) -> list[str] | None:
        """Official stream: federalreserve.gov live-broadcast (Brightcove), then YouTube @federalreserve/live."""
        pages = [self.a.url] if self.a.url else [*self.fed_pages(), LIVE_PAGE]
        for page in pages:
            try:
                r = subprocess.run([YTDLP, "--js-runtimes", "node", "-g", "-f",
                                    "hls-635+hls-audio_0-aac1/bv*[height<=480]+ba/b[height<=480]/b", page],
                                   capture_output=True, text=True, timeout=60)
                urls = [u for u in r.stdout.strip().splitlines() if u.startswith("http")]
                if urls and self.playlist_ended(urls[0]):
                    self.log("resolve: playlist has ENDLIST (slate / not live yet) at", page[:60])
                    continue
                if urls:
                    self.stream_page = page
                    return urls[:2]
                self.log("resolve: no url from", page, r.stderr.strip()[-200:])
            except Exception as e:
                self.err("resolve", e)
        return None

    def fed_pages(self) -> list[str]:
        """Brightcove video IDs embedded on federalreserve.gov live pages (re-scraped at most every 60 s)."""
        if time.time() - getattr(self, "_fed_t", 0) < 60 and getattr(self, "_fed_pages", None):
            return self._fed_pages
        import re

        import requests
        out = []
        for u in ("https://www.federalreserve.gov/live-broadcast.htm",
                  f"https://www.federalreserve.gov/monetarypolicy/fomcpresconf{self.a.statement_date or '20261209'}.htm"):
            try:
                r = requests.get(u, timeout=10, headers=feeds.UA)
                if r.status_code == 200:
                    for acc, vid in re.findall(r'data-account="(\d+)"[^>]*?data-video-id="(\d+)"', r.text, re.S):
                        out.append(f"https://players.brightcove.net/{acc}/default_default/index.html?videoId={vid}")
                    for vid in re.findall(r'data-video-id="(\d+)"', r.text):
                        out.append(f"https://players.brightcove.net/66043936001/default_default/index.html?videoId={vid}")
            except Exception as e:
                self.err("fed_pages", e)
        out = list(dict.fromkeys(out + [BC_LIVE]))
        self._fed_t, self._fed_pages = time.time(), out
        return out

    def playlist_ended(self, url: str) -> bool:
        """True if the HLS media playlist is finished (#EXT-X-ENDLIST), i.e. the event is not live."""
        try:
            import requests
            t = requests.get(url, timeout=10).text
            if "#EXT-X-STREAM-INF" in t:  # master playlist: check the first variant
                from urllib.parse import urljoin
                v = [ln for ln in t.splitlines() if ln and not ln.startswith("#")]
                if v:
                    t = requests.get(urljoin(url, v[0]), timeout=10).text
            return "#EXT-X-ENDLIST" in t
        except Exception as e:
            self.err("playlist_check", e)
            return False

    def ffmpeg_cmd(self, src, live: bool):
        a = self.raw / "audio" / "seg_%Y%m%dT%H%M%S.wav"
        v = self.raw / "frames" / "f_%Y%m%dT%H%M%S.jpg"
        srcs = src if isinstance(src, list) else [src]
        opt = ["-re"] if not live else ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10"]
        inputs = []
        for u in srcs:
            inputs += [*opt, "-i", u]
        amap, vmap = ("1:a:0", "0:v:0") if len(srcs) == 2 else ("0:a:0", "0:v:0")
        return ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostdin", "-threads", "1", *inputs,
                "-map", amap, "-ac", "1", "-ar", "16000", "-f", "segment", "-segment_time", str(int(SEG)),
                "-reset_timestamps", "1", "-strftime", "1", str(a),
                "-map", vmap, "-vf", "fps=1,scale=640:-2", "-q:v", "5", "-f", "image2", "-strftime", "1", str(v)]

    def capture_loop(self):
        live = self.a.source == "live"
        while not self.should_stop():
            try:
                if live:
                    self.stage = "resolving_stream"
                    url = self.resolve_live()
                    if not url:
                        self.log("stream not up; retry in 20 s")
                        time.sleep(20)
                        continue
                    self.stream_url = " | ".join(url)
                else:
                    url = self.a.input
                    self.stream_url = url
                self.stage = "capturing"
                self.log("ffmpeg start", str(url)[:160])
                self.ff = subprocess.Popen(self.ffmpeg_cmd(url, live), stdout=subprocess.DEVNULL,
                                           stderr=open(self.out / "ffmpeg.log", "a"))
                t_start = time.time()
                while self.ff.poll() is None and not self.should_stop():
                    time.sleep(2)
                    if live and time.time() - t_start > 90:  # watchdog: no new audio for 90 s -> restart
                        segs = glob.glob(str(self.raw / "audio" / "seg_*.wav"))
                        newest = max((os.path.getmtime(p) for p in segs), default=0)
                        if time.time() - newest > 90:
                            self.log("watchdog: no audio for 90 s, restarting ffmpeg")
                            self.ff.terminate()
                            break
                if self.ff.poll() is None:
                    self.ff.terminate()
                self.log("ffmpeg exited", self.ff.returncode)
                if not live:
                    time.sleep(SEG + 2)
                    self.replay_done = True
                    return
                time.sleep(5)
            except Exception as e:
                self.err("capture", e)
                time.sleep(20)

    # ------------------------------------------------------------ processing
    def _file_t(self, p: str) -> datetime:
        b = os.path.basename(p).split("_", 1)[1].split(".")[0]
        return datetime.strptime(b, "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)

    def process_frames(self):
        fs = sorted(glob.glob(str(self.raw / "frames" / "f_*.jpg")))
        # the newest file may still be written; ffmpeg overwrites a same-second name, so skip the newest
        for p in fs[:-1]:
            try:
                t = self._file_t(p).timestamp()
                r = self.face.frame(p)
                self.frames.append((t, r))
                # keep 1 frame per 10 s for later review, drop the rest
                if int(t) % 10 != 0:
                    os.remove(p)
                else:
                    os.rename(p, p.replace("f_", "k_"))
            except Exception as e:
                self.err("face", e)
                try:
                    os.remove(p)
                except OSError:
                    pass
        cutoff = time.time() - 600
        self.frames = [x for x in self.frames if x[0] >= cutoff]

    def process_segments(self):
        segs = sorted(glob.glob(str(self.raw / "audio" / "seg_*.wav")))
        done_any = []
        complete = segs[:-1]
        if getattr(self, "replay_done", False) or (self.ff is not None and self.ff.poll() is not None):
            complete = segs
        for p in complete:
            if p in self.seg_done:
                continue
            t0 = time.time()
            try:
                with wave.open(p) as w:
                    dur = w.getnframes() / w.getframerate()
            except Exception:
                dur = 0
            if dur < 2:
                self.seg_done[p] = None
                continue
            ts = self._file_t(p)
            try:
                words = self.asr.transcribe(p)
            except Exception as e:
                self.err("asr", e)
                words = []
            vf = voice_features(p)
            ss = speech_stats(words, dur)
            sims = None
            if self.chair_voice is not None:
                try:
                    sims = self.chair_voice.segment_sims(p, words)
                except Exception as e:
                    self.err("chair_voice", e)
            rec = {"t_utc": ts, "file": os.path.basename(p), "dur": round(dur, 2),
                   "text": " ".join(w["w"] for w in words), "words": words, **ss, **vf, "spk_sims": sims,
                   "proc_s": round(time.time() - t0, 2)}
            self.seg_done[p] = rec
            self.seg_w.row({k: v for k, v in rec.items()})
            done_any.append(p)
        return done_any

    def reload_baseline(self):
        p = self.out.parent / "baseline.json"
        if time.time() - self.baseline_t < 180 and self.baseline:
            return
        self.baseline_t = time.time()
        if p.exists():
            try:
                self.baseline = json.load(open(p, encoding="utf-8")).get("features", {})
                self.log(f"baseline loaded: {len(self.baseline)} features")
            except Exception as e:
                self.err("baseline", e)

    def zscore(self, name, x):
        if x is None:
            return None, None
        b = self.baseline.get(name) or self.baseline.get(BASE_ALIAS.get(name, ""))
        h = self.session_hist.get(name) or []
        if b and b.get("sd"):
            # FOMCBASE sd is across longer chunks; widen to the in-session window sd when larger
            sd = b["sd"]
            if len(h) >= 6:
                sd = max(sd, float(np.std(h)))
            return (x - b["mean"]) / sd, "baseline"
        if len(h) >= 6:
            sd = float(np.std(h))
            if sd > 0:
                return (x - float(np.mean(h))) / sd, "session"
        return None, None

    def judgement(self):
        p = self.out / "claude_judgement.jsonl"
        if not p.exists():
            return None
        try:
            rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
            if not rows:
                return None
            r = rows[-1]
            t = datetime.fromisoformat(str(r["t"]).replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=timezone.utc)
            if (utc() - t).total_seconds() > 900 and self.a.source == "live":
                return None
            return {"hawk": float(r["hawk"]), "conf": float(r.get("conf", 0.5))}
        except Exception as e:
            self.err("judgement", e)
            return None

    def ew(self, key, x):
        if x is None:
            return self.ewma.get(key)
        prev = self.ewma.get(key)
        self.ewma[key] = x if prev is None else prev + ALPHA * (x - prev)
        return self.ewma[key]

    def build_window(self, p_cur: str):
        segs = sorted(k for k, v in self.seg_done.items() if v is not None)
        i = segs.index(p_cur)
        segp = [self.seg_done[s] for s in segs[max(0, i - 1): i + 1]]
        t_start = segp[0]["t_utc"]
        t_end = segp[-1]["t_utc"] + timedelta(seconds=segp[-1]["dur"])
        dur = sum(p["dur"] for p in segp)
        words = []
        off = 0.0
        for p in segp:
            words += [{**w, "s": w["s"] + off, "e": w["e"] + off} for w in p["words"]]
            off += p["dur"]
        text = " ".join(w["w"] for w in words)
        ss = speech_stats(words, dur)
        # voice: duration-weighted mean of segment features
        vf = {}
        for k in ("f0_mean", "f0_sd", "jitter", "shimmer", "hnr", "loudness"):
            xs = [p.get(k) for p in segp if p.get(k) is not None]
            vf[k] = float(np.mean(xs)) if xs else None
        # face over the window
        a, b = t_start.timestamp(), t_end.timestamp()
        fr = [r for t, r in self.frames if a <= t < b]
        ok = [r for r in fr if r.get("ok")]
        face_rate = len(ok) / len(fr) if fr else 0.0
        mean = lambda k: float(np.mean([r[k] for r in ok if r.get(k) is not None])) if any(r.get(k) is not None for r in ok) else None  # noqa: E731
        emo = {}
        if ok:
            for c in ok[0]["emo"]:
                emo[c] = round(float(np.mean([r["emo"][c] for r in ok])), 3)
        area = mean("area")
        t_rel = round((t_end - self.t0_rel).total_seconds(), 1) if self.t0_rel else round(
            (t_end - self.first_t).total_seconds(), 1)
        part, part_why = self.parts.update(t_rel, text)
        # speaker: chair if a sizeable single face is on screen most of the window
        chair = face_rate >= self.a.face_rate_min and (area or 0) >= self.a.face_area_min
        speaker = "chair" if chair else "other"
        why = "face" if chair else "no_close_face"
        f0 = vf.get("f0_mean")
        # voice check: the camera often stays on the chair while a reporter asks. With the speaker model (speaker.py),
        # the window is the chair's only if >= share_min of its speech chunks match the chair's voice; without it, a
        # pitch far from the chair's running median F0 (>= 6 chair windows) marks someone else talking
        voice_share = None
        if self.chair_voice is not None:
            from .speaker import voice_share as _vshare
            sims = [x[1] for p in segp for x in (p.get("spk_sims") or [])]
            voice_share = _vshare(sims, self.chair_voice.thr)
            if chair and voice_share is not None and voice_share < self.chair_voice.share_min:
                speaker, why = "other", f"voice {voice_share:.2f}"
        elif chair and f0 is not None and len(self.chair_f0) >= 6:
            med = float(np.median(self.chair_f0[-40:]))
            if abs(f0 - med) > self.a.f0_tol:
                speaker, why = "other", f"f0 {f0:.0f} vs chair {med:.0f}"
        strong_q = parts.strong_cue(text)
        q_cue = strong_q or ("?" in text)
        if strong_q and speaker == "chair":  # reporter introduction / question in the window
            speaker, why = "other", "q_cue"
        if part == "pre":  # stream slate / promo video before the presser: never the chair
            speaker, why = "other", "pre_show"
        if speaker == "chair" and f0 is not None:
            self.chair_f0.append(f0)
        ts = self.text.score(text)
        row = {
            "t_utc": t_end.isoformat(), "t_start": t_start.isoformat(),
            "t_rel_s": t_rel, "part": part, "part_why": part_why,
            "speaker": speaker, "speaker_why": why, "chair_voice_share": _r(voice_share, 3),
            "q_cue": q_cue, "text": text, **ss,
            "hawk_text": _r(ts["hawk_text"]), "tone_text": _r(ts["tone_text"]), "n_sent": ts["n_sent"],
            "sent_scores": ts["sent_scores"],
            "f0_mean": _r(vf["f0_mean"], 2), "f0_sd": _r(vf["f0_sd"], 2), "jitter": _r(vf["jitter"], 5),
            "shimmer": _r(vf["shimmer"], 5), "hnr": _r(vf["hnr"], 2), "loudness": _r(vf["loudness"], 2),
            "face_ok": round(face_rate, 3), "n_frames": len(fr), "face_area": _r(area),
            "valence": _r(mean("valence")), "arousal": _r(mean("arousal")),
            "neg_share": _r(mean("neg_share")), "emotions": emo, "head_motion": _r(mean("motion")),
        }
        if speaker != "chair":  # keep voice/face out of the chair aggregates
            for k in ("f0_mean", "f0_sd", "jitter", "shimmer", "hnr", "loudness", "valence", "arousal",
                      "neg_share", "head_motion"):
                row[k + "_other"] = row[k]
                row[k] = None
        # z-scores
        self.reload_baseline()
        zsrc = set()
        for k in Z_FEATS:
            z, src = self.zscore(k, row.get(k))
            row[k + "_z"] = _r(z, 3)
            if src:
                zsrc.add(src)
            h = self.session_hist.get(k) or []
            zs = None
            if row.get(k) is not None and len(h) >= 6 and float(np.std(h)) > 0:
                zs = (row[k] - float(np.mean(h))) / float(np.std(h))
            row[k + "_zs"] = _r(zs, 3)
            row[k + "_zp"] = _r(parts.z_part(row.get(k), self.baseline, k, part), 3) if part != "pre" else None
        row["z_src"] = sorted(zsrc)
        # speech-rate change (vs previous chair window)
        wpm_chg = None
        if speaker == "chair" and row["wpm"] and self.prev_wpm:
            wpm_chg = row["wpm"] - self.prev_wpm
        if speaker == "chair" and row["wpm"]:
            self.prev_wpm = row["wpm"]
        row["wpm_change"] = _r(wpm_chg, 1)
        # session history (chair windows only for voice/face; text always; never the pre-show)
        for k in Z_FEATS:
            if row.get(k) is not None and part != "pre":
                self.session_hist[k].append(row[k])
        row.update(self.ensemble(row, speaker))
        return row

    def ensemble(self, row, speaker):
        sq = lambda z: math.tanh(z / 2) if z is not None else None  # noqa: E731
        # nervousness (FOMCV2): by-part baseline z (opening vs Q&A) of |wpm|, pause, jitter, shimmer, fillers and face
        # neg share; within-session z, then pooled z, as fallbacks (parts.nervousness)
        comps_n, nerv_z, nerv = {}, None, None
        if speaker == "chair":
            comps_n, nerv_z, nerv = parts.nervousness(row)
        # voice stress (higher = risk-off): jitter, shimmer, f0_sd, -hnr (by-part z first)
        zz2 = lambda k: next((row[k + s] for s in ("_zp", "_zs", "_z") if row.get(k + s) is not None), None)  # noqa: E731
        vs = [zz2(k) for k in ("jitter", "shimmer", "f0_sd")] + ([-zz2("hnr")] if zz2("hnr") is not None else [])
        vs = [float(np.clip(v, -4, 4)) for v in vs if v is not None]
        voice_stress = sq(float(np.mean(vs))) if vs else None
        # direction
        j = self.judgement()
        h = row.get("hawk_text") if speaker == "chair" or self.a.text_other else None
        dparts = []
        if h is not None and row.get("n_sent", 0) > 0:
            dparts.append((h, 1.0))
        if j is not None:
            dparts.append((j["hawk"], 1.5 * j["conf"]))
        direction = sum(x * w for x, w in dparts) / sum(w for _, w in dparts) if dparts else None
        # tone/risk: text tone, -voice stress, face valence
        tparts = [row.get("tone_text") if (speaker == "chair" or self.a.text_other) else None,
                  -voice_stress if voice_stress is not None else None,
                  row.get("valence")]
        tparts = [t for t in tparts if t is not None]
        tone = float(np.clip(np.mean(tparts), -1, 1)) if tparts else None
        d_s, t_s, n_s = self.ew("dir", direction), self.ew("tone", tone), self.ew("nerv", nerv)
        assets = asset_map(d_s, t_s, n_s)
        return {"claude_hawk": j["hawk"] if j else None, "claude_conf": j["conf"] if j else None,
                "voice_stress": _r(voice_stress, 3), "nerv_components": {k: _r(v, 3) for k, v in comps_n.items()},
                "nervousness": _r(nerv, 3), "nervousness_z": _r(nerv_z, 3),
                "ensemble_dir": _r(direction, 3), "ensemble_tone": _r(tone, 3),
                "ensemble_dir_ewma": _r(d_s, 3), "ensemble_tone_ewma": _r(t_s, 3), "nervousness_ewma": _r(n_s, 3),
                "assets": assets}

    def process_loop(self):
        self.first_t = None
        while True:
            try:
                self.stage = "processing" if self.stage in ("capturing", "processing") else self.stage
                self.process_frames()
                new = self.process_segments()
                for p in new:
                    t_w0 = time.time()
                    if self.first_t is None:
                        self.first_t = self.seg_done[p]["t_utc"]
                    row = self.build_window(p)
                    row["proc_s"] = round(self.seg_done[p]["proc_s"] + time.time() - t_w0, 2)
                    end = datetime.fromisoformat(row["t_utc"])
                    if self.a.source == "live":
                        self.lag_s = round((utc() - end).total_seconds(), 1)
                    else:
                        self.lag_s = row["proc_s"]
                    row["lag_s"] = self.lag_s
                    row["t_written"] = utc().isoformat()
                    self.win_w.row(row)
                    self.last_window = row["t_utc"]
                    # latency guard: if the live lag keeps growing, drop to the smaller ASR model
                    self.slow = (getattr(self, "slow", 0) + 1) if (self.lag_s or 0) > 40 else 0
                    if self.slow >= 3 and self.asr.size != "base.en" and self.a.source == "live":
                        self.log("lag > 40 s for 3 windows: switching ASR to base.en")
                        del self.asr
                        import gc
                        gc.collect()
                        self.asr = ASR("base.en", floor_mb=self.a.floor_mb, log=self.log)
                        self.models_info["asr"] = "faster-whisper base.en int8 (fallback)"
                        self.slow = 0
                    self.log(f"win {row['t_utc'][11:19]} {row['speaker']} n={row['n_words']} wpm={row['wpm']} "
                             f"hawk={row['hawk_text']} tone={row['tone_text']} val={row['valence']} "
                             f"dir={row['ensemble_dir_ewma']} nerv={row['nervousness']} proc={row['proc_s']}s "
                             f"lag={self.lag_s} rss={rss_mb():.0f}")
                if getattr(self, "replay_done", False) and not new:
                    self.log("replay finished")
                    self.stopping = True
                    return
                if self.should_stop():
                    return
            except Exception as e:
                self.err("process", e)
                traceback.print_exc()
            time.sleep(1)

    def prices_loop(self):
        while not self.should_stop():
            t = utc()
            try:
                self.px_w.row({"t_utc": t.isoformat(), "px": feeds.fetch_prices()})
            except Exception as e:
                self.err("prices", e)
            dt = 15 - (utc() - t).total_seconds()
            time.sleep(max(dt, 1))

    def status_loop(self):
        while not self.should_stop():
            feeds.write_json(self.out / "status.json", {
                "t_utc": utc().isoformat(), "pid": os.getpid(), "stage": self.stage, "lag_s": self.lag_s,
                "last_window": self.last_window, "stream_url": (self.stream_url or "")[:300],
                "source": self.a.source, "models": self.models_info, "rss_mb": round(rss_mb()),
                "free_ram_mb": round(free_ram_mb()), "errors": list(self.errors),
                "stop_at": self.a.stop_at})
            time.sleep(10)

    def run(self):
        self.log("start", vars(self.a))
        threading.Thread(target=self.status_loop, daemon=True).start()
        if self.a.prices:
            threading.Thread(target=self.prices_loop, daemon=True).start()
        feeds.write_json(self.out / "meta.json", {
            "date": self.a.statement_date, "prev_statement_date": self.a.prev_statement_date,
            "statement_from": self.a.statement_from, "t0": self.a.t0, "stop_at": self.a.stop_at, "chair": self.a.chair,
            "bank": self.a.bank, "source": self.a.source, "qa_start_s": self.a.qa_start_s, "pid": os.getpid()})
        self.load_models()
        if self.a.statement_date:
            st = datetime.fromisoformat(self.a.statement_from)
            stop = self.stop_at or st + timedelta(hours=1)
            threading.Thread(target=feeds.statement_loop, daemon=True, args=(
                self.out, self.a.statement_date, self.a.prev_statement_date, self.text.score, st,
                stop), kwargs={"log": self.log, "stop_flag": self.should_stop}).start()
            want_sep = self.a.sep == "on" or (self.a.sep == "auto" and sepmod.is_sep_meeting(self.a.statement_date))
            if want_sep:
                threading.Thread(target=sepmod.sep_loop, daemon=True, args=(self.out, self.a.statement_date, st, stop),
                                 kwargs={"log": self.log, "stop_flag": self.should_stop,
                                         "prev_date": self.a.prev_sep_date}).start()
        threading.Thread(target=self.capture_loop, daemon=True).start()
        self.process_loop()
        self.stopping = True
        if self.ff is not None and self.ff.poll() is None:
            self.ff.terminate()
        self.stage = "stopped"
        feeds.write_json(self.out / "status.json", {"t_utc": utc().isoformat(), "pid": os.getpid(), "stage": "stopped",
                                                    "last_window": self.last_window, "errors": list(self.errors)})
        self.log("stopped")


# ------------------------------------------------------------------ asset map (documented prior)
ASSET_W = {
    # asset: (w_dir, w_tone, w_nerv, reason)
    "USD": (0.8, -0.1, 0.1, "hawkish -> USD up (rate differential); risk-off/nervous -> mild USD bid"),
    "UST2Y_yield": (0.9, 0.0, 0.0, "hawkish -> front-end yields up"),
    "TLT": (-0.6, 0.1, 0.1, "hawkish -> long bonds down (less than the front end); nervous -> duration bid"),
    "NDX": (-0.6, 0.4, -0.3, "hawkish -> Nasdaq down (duration-heavy); positive tone -> up; nervous -> down"),
    "SPX": (-0.5, 0.4, -0.3, "hawkish -> S&P down; positive tone -> up; nervous -> down (no Bybit S&P perp priced)"),
    "GOLD": (-0.5, -0.1, 0.3, "hawkish -> gold down (real yields, USD); nervous -> haven bid"),
    "BTC": (-0.5, 0.4, -0.3, "hawkish -> crypto down (liquidity); positive tone -> up; nervous -> down"),
    "ETH": (-0.55, 0.45, -0.35, "as BTC with higher beta"),
    "VOL": (0.3, -0.2, 0.7, "nervousness and |surprise| -> vol up"),
}


def asset_map(d, t, n) -> dict:
    out = {}
    for k, (wd, wt, wn, why) in ASSET_W.items():
        dd = abs(d) if (k == "VOL" and d is not None) else d
        s = sum(w * x for w, x in ((wd, dd), (wt, t), (wn, n)) if x is not None)
        drivers = []
        for lab, w, x in (("dir", wd, dd), ("tone", wt, t), ("nerv", wn, n)):
            if x is not None and abs(w * x) >= 0.05:
                drivers.append(f"{lab}{'+' if w * x > 0 else '-'}{abs(w * x):.2f}")
        out[k] = {"score": round(float(np.clip(s, -1, 1)), 3), "reason": f"{why}; drivers: {' '.join(drivers) or 'none'}"}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["live", "replay"], default="live")
    ap.add_argument("--input", help="replay file")
    ap.add_argument("--url", help="override live page/stream URL")
    ap.add_argument("--out", default=str(ROOT / "data" / "research" / "fomc_live" / "2026-12-09"))
    ap.add_argument("--asr", default="small.en")
    ap.add_argument("--floor-mb", type=float, default=700.0)
    ap.add_argument("--stop-at", default=None, help="ISO UTC")
    ap.add_argument("--t0", default=None, help="ISO UTC for t_rel_s=0 (press conference start)")
    ap.add_argument("--prices", action="store_true")
    ap.add_argument("--statement-date", default=None)
    ap.add_argument("--prev-statement-date", default="20261028")
    ap.add_argument("--statement-from", default="2026-12-09T18:59:00+00:00")
    ap.add_argument("--face-rate-min", type=float, default=0.5)
    ap.add_argument("--face-area-min", type=float, default=0.01)
    ap.add_argument("--f0-tol", type=float, default=40.0)
    ap.add_argument("--text-other", action="store_true", help="let reporter text count in direction/tone")
    ap.add_argument("--qa-min-s", type=float, default=300.0, help="earliest t_rel_s for the Q&A hand-over phrase")
    ap.add_argument("--qa-fallback-s", type=float, default=900.0, help="reporter-cue fallback for the Q&A start")
    ap.add_argument("--qa-start-s", type=float, default=None, help="manual Q&A start (t_rel_s), overrides detection")
    ap.add_argument("--sep", choices=["auto", "on", "off"], default="auto", help="fetch the SEP (auto: Mar/Jun/Sep/Dec)")
    ap.add_argument("--prev-sep-date", default=None, help="previous SEP meeting (fallback diff base)")
    ap.add_argument("--chair-voice", default=str(ROOT / "data" / "models" / "fomc_live" / "chair_spk_warsh.json"),
                    help="chair voice reference (speaker.calibrate); '' disables the speaker check")
    ap.add_argument("--chair", default="Warsh")
    ap.add_argument("--bank", default="fed")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Pipeline(a).run()


if __name__ == "__main__":
    sys.exit(main())
