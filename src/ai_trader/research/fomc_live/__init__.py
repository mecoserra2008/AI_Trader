"""FOMC live press-conference pipeline (research only, no orders).

capture (ffmpeg HLS -> 15 s WAV + 2 fps JPEG) -> per-segment ASR/voice/face ->
30 s windows (15 s step) -> text hawk/dove + tone, voice and face affect,
baseline z-scores, ensemble and a documented asset-map prior.
"""
