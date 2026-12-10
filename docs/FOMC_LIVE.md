# FOMC live: how to run it on a meeting day

Research only. The pipeline opens no positions and touches no keys; trading limits and rules are unchanged.
Code: `src/ai_trader/research/fomc_live/` (pipeline, models, parts, speaker, sep, push, feeds). Baseline builder:
`src/ai_trader/research/fomcbase/` (FOMCBASE 2026-12-09, face added by FOMCV2). Output schema:
`data/research/fomc_live/SCHEMA.md` (local, git-ignored; the main fields are repeated at the end of this page).
First live run and the issues it found: `research/reports/fomc_live_2026-12-09.md`.

## What it does

1. **Capture.** ffmpeg reads the official stream (federalreserve.gov Brightcove first, then YouTube @federalreserve/live). It
   writes 15 s WAV segments (16 kHz mono) and 1 fps JPEG frames.
2. **Per segment.** faster-whisper small.en (int8, 2 threads; it falls back to base.en when lagging) gives words. Praat
   gives F0, jitter, shimmer, HNR and loudness. WeSpeaker ResNet34-LM gives 3 s chunk embeddings, scored against the
   Chair's voice centroid.
3. **Per 30 s window (15 s step).** The window gets text hawk/dove (FinBERT-FOMC) and tone (FinBERT), face affect (YuNet +
   HSEmotion), speaker gating, part (pre / opening / qa), z-scores (by-part baseline `_zp`, within-session `_zs`,
   pooled `_z`), nervousness, voice stress, an ensemble direction/tone and the prior asset map.
4. **Side threads.** Bybit public prices every 15 s, then the statement poll and diff from 1 min before the statement,
   then the SEP poll and parse at March/June/September/December meetings.
5. **Push.** `push.py` turns the run directory into the docs of the "FOMC ao Vivo" artifact. The coordinator sends them
   with ArtifactData.

## Meeting-day runbook (times for a 14:00 ET statement)

| when (ET) | step |
|---|---|
| T-1 day | Check the baseline: `data/research/fomc_live/baseline.json` (version `fomcbase-v2.1-face` or later, with features wpm ... valence/arousal/neg_share). If there was a new presser since the last build, rebuild FOMCBASE for it (asr -> windows -> score -> assemble, then `fomcbase.face run/windows/patch`) and re-run `speaker calibrate`. |
| T-1 day | `uv run pytest tests/test_fomc_live_v2.py tests/test_fomcbase.py` (the 2026-12-09 regression runs when the recording is present). |
| 12:45 | Free RAM: the pipeline needs about 1.1 GB (ASR ~450 MB at load, text 2x~120 MB, face ~100 MB, speaker ~60 MB, Python ~150 MB) and must leave >= 1 GB free on the machine. Use `python scripts/ops/governor.py status`. If needed, pause research loops by PID and log it. Never touch the desk loops, recorders or the user's processes. |
| 13:00 | `python scripts/fomc_live.py live --date YYYYMMDD --prev <previous meeting YYYYMMDD> [--prev-sep <previous SEP meeting>]`. Times are converted ET -> UTC with DST: statement poll from 13:59 ET, t0 = 14:30 ET, auto-stop 16:15 ET. PID goes to `logs/run/fomc_live.pid` and the log to `logs/fomc_live_<date>.log`. Check `status.json` (stage, lag_s, rss_mb, free_ram_mb, errors). |
| 13:59-14:01 | `statement.json` (decision, changed sentences, text score). At SEP meetings `sep.json` follows: medians vs the previous SEP, the dot stats and the dot hawk score. **Read the dots before the text score:** on 2026-12-09 the text model scored the statement diff -0.46 (dovish), the dots scored +0.70 (2027 median +50 bp), and the market followed the dots. |
| 14:00-14:30 | Run `python scripts/fomc_live.py push <run_dir>` every 30-60 s. Send `push/now.json` to `live/now`, `push/tick.json` to `ticks/<tick_id>` and each `push/notes.json` entry to `notes/<id>`. Windows before t0 are `part = pre` (stream slate, promo video) and never count as the Chair. |
| 14:30 | The presser starts (t_rel_s = 0). Opening statement: compare against the **opening** baseline (Warsh reads slower and higher in the opening). |
| ~14:43 | Q&A hand-over ("... take any questions you might have"). `part` switches to `qa` and the comparison switches to the Q&A baseline; a `qa_start` note is written. If the detector misses it, restart with `--qa-start-s <t_rel>`, or note it for the push (meta `qa_start_s`). |
| 15:15-15:30 | The presser ends. `phase` turns "terminado" 5 min after the last window. Send `push/summary.json` to `live/summary` after editing `head` / `why` with the final reading. |
| 16:15 | Auto-stop, or run `python scripts/fomc_live.py stop`, which kills only our PID tree. Write the report (`research/reports/fomc_live_<date>.md`) and the diary entry. |

## What to watch

- **Dots vs text.** The SEP fed-funds median shift (next year, the year after and the longer run) is the main surprise
  at SEP meetings. The `statement.score` shown in the artifact is the dot score when an SEP exists.
- **Opening vs Q&A, by part.** Use z against the same part of the previous pressers (`_zp`); a pooled z mixes the part
  effect into everything. On 2026-12-09 the opening was within +-1 sd on every voice measure (wpm +0.7, pause +0.3,
  F0 -0.3, jitter -0.3, shimmer -0.4, HNR -0.9). The first 5 min of the Q&A had pauses at +1.7 sd (+2.1 once reporter-voice windows are removed): he weighed his
  words.
- **Nervousness** is the mean by-part z of |wpm|, pauses, jitter, shimmer, fillers and face negative share. Notes fire at
  |z| >= 1.5. One window is noise; look for runs of windows tied to a topic.
- **Speaker leakage.** `chair_voice_share` under the threshold means a reporter is talking while the camera is on the
  Chair. Those windows are `other` (`speaker_why = voice X`).
- **Market path.** `tick.px` is in bp from 30 s before the statement. On 2026-12-09 FX, gold and rates reversed the SEP
  shock during the presser, and only crypto stayed lower.

## Other central banks

The Q&A phrase rule covers the common hand-overs ("we are now ready to take your questions", "happy to take questions",
"the floor is open"). To reuse the pipeline for an ECB/BoE presser:
- build that speaker's baseline (FOMCBASE pattern: transcript + ASR alignment, `fomcbase.face`) and run
  `speaker.calibrate(name=...)`;
- pass `--url <stream>`, `--t0`, `--chair-voice data/models/fomc_live/chair_spk_<name>.json`, `--chair`, `--bank` and
  `--sep off`;
- the statement and SEP fetchers are Fed-specific, so run without `--statement-date`.

## Fixes in FOMCV2 (2026-12-10), with the 2026-12-09 replay as regression

1. **Q&A start inside the pipeline** (`parts.PartTracker`). It uses the phrase rule from t_rel >= 300 s, falls back to
   the first strong reporter cue after 900 s, and accepts a manual override. On 12-09 the old rule fired at 6:23 (a
   "?" in the opening). The new rule gives 12:58 (t_rel 778 s): 46 opening and 89 Q&A Chair windows.
2. **SEP** (`sep.py`). It parses Table 1 medians (GDP, unemployment, PCE, core PCE, fed funds) and the Figure 2 dots,
   diffs against the page's own previous-SEP rows, and scores the dot shift. Tested on 2026-12-09 (2027 4.6 vs 4.1,
   2028 4.1 vs 3.9, LR 3.4 vs 3.2: +0.70) and 2026-09-16 (vs June: 2026 +30 bp, 2027 +50 bp: +0.68). The December page's
   "September projection" rows equal the September page's medians.
3. **Pre-show gating.** t_rel < 0 gives part `pre` and speaker `other`, with no session-history updates. On 12-09, eight
   promo-video windows had been read as "chair".
4. **Face baseline.** Warsh's four pressers were sampled at 1 fps with the live face model and the live camera rule, and
   added by part to baseline.json (`fomcbase/face.py`; 393 windows). Opening: valence −0.057 / 0.119, arousal
   0.035 / 0.078, neg_share 0.568 / 0.073. Q&A: −0.037 / 0.119, 0.012 / 0.061 and 0.501 / 0.084.
5. **Speaker check** (`speaker.py`). Warsh centroid, thr 0.53, share_min 0.8. Leave-one-presser-out windows: chair
   precision 0.995, recall 1.000, reporter recall 0.989, and 0 of 35 pure-reporter windows leak. On 12-09 it flags 26
   of 89 face-"chair" Q&A windows as reporters and 0 of 46 in the opening. Details:
   `research/reports/fomcv2_2026-12-10.md`.
6. **Artifact push in the repo** (`push.py`). Same field names as the live page. The live pusher has been retired.
7. **Decision parser.** "raise ... by 1/4 percentage point to 4 to 4-1/4 percent" now parses (12-09: no action/range).

## Main output fields (full list in data/research/fomc_live/SCHEMA.md)

- `windows.jsonl`: t_utc, t_rel_s, part, part_why, speaker, speaker_why, chair_voice_share, text, wpm, pause_ratio,
  filler_rate, f0_mean, f0_sd, jitter, shimmer, hnr, loudness, valence, arousal, neg_share, head_motion, hawk_text,
  tone_text, `<f>_z` / `_zs` / `_zp`, nerv_components, nervousness(_z), voice_stress, ensemble_dir/tone(_ewma), assets.
- `segments.jsonl`: per 15 s segment, with words and `spk_sims`.
- `statement.json`, `sep.json`, `meta.json`, `prices.jsonl`, `status.json`.
- `push/`: now.json (`live/now`: t, phase, dir, tone, nerv, lag_s, reading, quote, comp{text,claude,voice,face},
  assets[{k,s,why}], cmp[{k,now,base,z}], statement{decision,changes,score}), tick.json + tick_id.txt (`ticks`: t, dir,
  tone, nerv, text, claude, px{}), notes.json (`notes`: t, kind, title, body, impl), summary.json (`live/summary`).
