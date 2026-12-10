"""Artifact push docs for the "FOMC ao Vivo" page (FOMCV2: the live pusher moved into the repo).

Reads a run directory (windows.jsonl, prices.jsonl, statement.json, sep.json, meta.json, status.json,
claude_judgement.jsonl, claude_reading.txt) and baseline.json, and writes JSON files under ``<run>/push/`` for the
coordinator to send with ArtifactData (this module never talks to the artifact itself):

- ``now.json``: doc ``live/now`` with fields t, phase, dir, tone, nerv, lag_s, reading, quote,
  comp{text, claude, voice, face}, assets[{k, s, why}], cmp[{k, now, base, z}], statement{decision, changes, score}.
  ``statement`` also has extra keys (text_score, sep_score, sep) that the page ignores.
- ``tick.json`` / ``tick_id.txt``: one ``ticks`` doc {t (ms), dir, tone, nerv, text, claude, px{asset: bp}}, also appended
  to ``ticks.jsonl``.
- ``notes.json``: {doc_id: {t (ms), kind, title, body, impl}} for the ``notes`` collection: statement, SEP, Q&A start, and
  nervousness spikes (|by-part z| >= 1.5, at most one per 3 min). Ids are stable, so re-sending is an upsert.
- ``summary.json``: doc ``live/summary`` {head, points, rows[{k, worst, end, why}], note} (send at the end).

Windows without the FOMCV2 fields (``part``, ``<f>_zp``; e.g. the 2026-12-09 recording) go through ``parts.relabel``
first, so the comparison table uses the same by-part logic as the live pipeline.

    python -m ai_trader.research.fomc_live.push [run_dir] [--now ISO]
"""

from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import parts
from .feeds import parse_decision, write_json

ROOT = Path(__file__).resolve().parents[4]
LIVE_DIR = ROOT / "data" / "research" / "fomc_live"

SYM = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "XAUTUSDT": "Ouro", "QQQUSDT": "Nasdaq (QQQ)", "TLTUSDT": "Treasuries (TLT)",
       "EURUSDUSDT": "EUR/USD", "USDJPYUSDT": "USD/JPY"}
ASSET = [("USD", "USD"), ("UST2Y_yield", "Yields 2 anos"), ("TLT", "Treasuries longas"), ("SPX", "S&P 500"),
         ("NDX", "Nasdaq-100"), ("GOLD", "Ouro"), ("BTC", "BTC"), ("ETH", "ETH"), ("VOL", "Volatilidade")]
CMP = [("Palavras/min", "wpm", 0), ("Pausas (fração)", "pause_ratio", 2), ("Hesitações por palavra", "filler_rate", 3),
       ("Tom de voz F0 (Hz)", "f0_mean", 0), ("Variação F0 (Hz)", "f0_sd", 0), ("Jitter (tremor)", "jitter", 4),
       ("Shimmer (tremor)", "shimmer", 3), ("HNR (dB)", "hnr", 1), ("Hawkish do texto", "hawk_text", 2),
       ("Tom do texto", "tone_text", 2), ("Emoção negativa (rosto)", "neg_share", 2), ("Valência (rosto)", "valence", 2)]
NERV_SPIKE_Z, NERV_GAP_S = 1.5, 180


def _rows(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            pass
    return out


def _load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    except json.JSONDecodeError:
        return None


def _ts(s: str) -> float:
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()


def _fin(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _mean(xs):
    xs = [x for x in xs if _fin(x)]
    return sum(xs) / len(xs) if xs else None


def _r(x, d=2):
    return round(x, d) if _fin(x) else None


def _mid(q):
    if not isinstance(q, dict) or "err" in q:
        return None
    b, a = q.get("bid"), q.get("ask")
    try:
        if b and a:
            return (float(b) + float(a)) / 2
        return float(q.get("last") or q.get("mark"))
    except (TypeError, ValueError):
        return None


def price_bp(prices: list[dict], ref_t: float) -> tuple[dict, list[tuple[float, dict]]]:
    """bp (log) of each asset vs its first quote at/after ref_t; returns (last, path)."""
    ref, path = {}, []
    for p in prices:
        t = _ts(p["t_utc"])
        if t < ref_t:
            continue
        row = {}
        for s, q in (p.get("px") or {}).items():
            m = _mid(q)
            if s not in SYM or not m:
                continue
            ref.setdefault(s, m)
            row[SYM[s]] = round(1e4 * math.log(m / ref[s]), 1)
        if row:
            path.append((t, row))
    return (path[-1][1] if path else {}), path


def _phase(now: float, meta: dict, last_w: float | None) -> str:
    st = _ts(meta["statement_from"]) if meta.get("statement_from") else None
    t0 = _ts(meta["t0"]) if meta.get("t0") else None
    stop = _ts(meta["stop_at"]) if meta.get("stop_at") else None
    if st is not None and now < st:
        return "aguardando comunicado"
    if t0 is not None and now < t0 - 120:
        return "comunicado"
    if (stop is not None and now >= stop) or (t0 is not None and now > t0 + 1200 and (last_w is None or now - last_w > 300)):
        return "terminado"
    return "conferência ao vivo"


def statement_doc(st: dict | None, sep: dict | None) -> dict | None:
    if not st and not sep:
        return None
    dec = (st or {}).get("decision") or {}
    if st and st.get("text") and not dec.get("action"):  # older statement.json (pre-FOMCV2 parser)
        dec = {**dec, **{k: v for k, v in parse_decision(st["text"]).items() if v}}
    decision = " ".join(str(x) for x in [dec.get("action"), dec.get("step") and f"({dec['step']})", dec.get("range"),
                                          f"voto {dec['vote']}" if dec.get("vote") else None,
                                          f"dissidências: {dec['dissents']}" if dec.get("dissents") else None] if x)
    text_score = (st or {}).get("hawk_changed") if _fin((st or {}).get("hawk_changed")) else (st or {}).get("hawk_full")
    sep_score = ((sep or {}).get("hawk") or {}).get("score")
    changes = []
    if st:
        changes.append(f"{len(st.get('changed_sentences') or [])} frases mudaram face ao comunicado anterior"
                       + (f" (modelo de texto {text_score:+.2f})" if _fin(text_score) else ""))
    if sep:
        changes.append(sep.get("summary_pt", ""))
    # the dots dominate when present (2026-12-09: text model -0.46 dovish, dots +0.70 hawkish; the market sided with the dots)
    score = sep_score if _fin(sep_score) else text_score
    return {"decision": decision or None, "changes": " · ".join(c for c in changes if c), "score": _r(score),
            "text_score": _r(text_score), "sep_score": _r(sep_score),
            "sep": {k: sep.get(k) for k in ("median", "prev_median", "delta", "hawk", "dot_stats")} if sep else None}


def build(run: Path, baseline: dict | None = None, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    W = _rows(run / "windows.jsonl")
    P = _rows(run / "prices.jsonl")
    st, sep = _load(run / "statement.json"), _load(run / "sep.json")
    meta = _load(run / "meta.json") or {}
    stat = _load(run / "status.json") or {}
    cj = _rows(run / "claude_judgement.jsonl")
    rd = (run / "claude_reading.txt").read_text(encoding="utf-8").strip() if (run / "claude_reading.txt").exists() else ""
    base = baseline if baseline is not None else (_load(run.parent / "baseline.json") or {})
    F = base.get("features", {})
    if W and any("part" not in w or "pause_ratio_zp" not in w for w in W):
        W = parts.relabel(W, F, qa_start_s=meta.get("qa_start_s"))
    W = [w for w in W if _ts(w["t_utc"]) <= now]
    cj = [r for r in cj if _fin(r.get("hawk")) and ("t" not in r or _ts(r["t"]) <= now)]
    P = [p for p in P if _ts(p["t_utc"]) <= now]
    if not meta.get("statement_from") and P:  # legacy runs without meta.json: 2026-12-09 timings
        meta = {"statement_from": "2026-12-09T18:59:30+00:00", "t0": "2026-12-09T19:30:00+00:00",
                "stop_at": "2026-12-09T21:15:00+00:00", "chair": "Warsh", **meta}
    pw = [w for w in W if _fin(w.get("t_rel_s")) and w["t_rel_s"] >= 0]
    last = pw[-1] if pw else (W[-1] if W else {})
    lastv = next((w for w in reversed(pw or W) if w.get("assets")), last)  # latest row carrying the ensemble
    cur = last.get("part") if last.get("part") in ("opening", "qa") else "opening"
    lab_part = "abertura" if cur == "opening" else "Q&A"
    phase = _phase(now, meta, _ts(W[-1]["t_utc"]) if W else None)
    if phase == "conferência ao vivo" and pw:
        phase += f" · {lab_part}"

    # comparison table: today's part vs the same part of the previous pressers
    comp_tbl = parts.compare(W, F, cur, [f for _, f, _ in CMP])
    cmp = []
    for lab, f, d in CMP:
        c = comp_tbl[f]
        if c["now"] is None and c["base"] is None:
            continue
        cmp.append({"k": f"{lab} ({lab_part})", "now": _r(c["now"], d), "base": _r(c["base"], d), "z": _r(c["z"], 1)})
    chair_all = parts.chair_rows(W)
    words_today = sum(w.get("n_words") or 0 for w in chair_all[::2])  # 15 s step: every other window ~ no overlap
    prev = [p.get("n_words_chair") for p in base.get("pressers", []) if _fin(p.get("n_words_chair"))
            and str(meta.get("chair") or "Warsh").lower() in str(p.get("chair", "")).lower()]
    cmp.insert(0, {"k": "Palavras ditas pelo presidente", "now": words_today or None,
                   "base": round(sum(prev) / len(prev)) if prev else None, "z": None})
    cw = parts.chair_rows(W, cur)
    nerv = _mean([w.get("nervousness_z") for w in cw[-4:]])

    prec = pw[-4:]
    comp = {"text": _r(_mean([w.get("hawk_text") for w in prec if w.get("speaker") == "chair"])),
            "claude": _r(cj[-1]["hawk"]) if cj else None,
            "voice": _r(-last["voice_stress"]) if _fin(last.get("voice_stress")) else None,
            "face": _r(_mean([w.get("valence") for w in prec]))}
    assets = [{"k": lab, "s": _r(a.get("score")), "why": (a.get("reason") or "")[:160]}
              for k, lab in ASSET if (a := (lastv.get("assets") or {}).get(k))]
    ref_t = _ts(meta["statement_from"]) if meta.get("statement_from") else 0.0
    pxb, path = price_bp(P, ref_t)
    quote = " ".join(w.get("text", "") for w in chair_all[-6:][::2])[-260:].strip()
    nowdoc = {"t": datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "phase": phase,
              "dir": _r(lastv.get("ensemble_dir_ewma")), "tone": _r(lastv.get("ensemble_tone_ewma")), "nerv": _r(nerv, 1),
              "lag_s": _r(last.get("lag_s"), 0), "reading": rd or "–", "quote": quote, "comp": comp, "assets": assets,
              "cmp": cmp, "statement": statement_doc(st, sep)}
    tick = {"t": int(now * 1000), "dir": nowdoc["dir"], "tone": nowdoc["tone"], "nerv": nowdoc["nerv"],
            "text": comp["text"], "claude": comp["claude"], "px": pxb}
    return {"now": nowdoc, "tick": tick, "notes": notes(W, st, sep, F), "summary": summary(path, st, sep, W, F),
            "status": {"windows": len(W), "chair": len(chair_all), "stage": stat.get("stage"),
                       "free_ram_mb": stat.get("free_ram_mb"), "errors": len(stat.get("errors") or []),
                       "qa_start_s": next((w["t_rel_s"] for w in W if w.get("part") == "qa"), None)}}


def notes(W: list[dict], st: dict | None, sep: dict | None, F: dict) -> dict:
    out = {}
    if st:
        sd = statement_doc(st, None)
        out["stmt"] = {"t": int(_ts(st["t_found"]) * 1000), "kind": "comunicado", "title": sd["decision"] or "Comunicado",
                       "body": sd["changes"], "impl": None}
    if sep:
        h = sep.get("hawk") or {}
        impl = None
        if _fin(h.get("score")):
            impl = ("dots mais hawkish: USD e yields curtos ↑, ouro/ações/cripto ↓ (prior)" if h["score"] > 0.2 else
                    "dots mais dovish: USD ↓, ações/cripto/ouro ↑ (prior)" if h["score"] < -0.2 else "dots sem mudança relevante")
        out["sep"] = {"t": int(_ts(sep["t_found"]) * 1000), "kind": "SEP", "title": f"Dot plot: score {h.get('score'):+.2f}"
                      if _fin(h.get("score")) else "Dot plot", "body": sep.get("summary_pt"), "impl": impl}
    qa = next((w for w in W if w.get("part") == "qa"), None)
    if qa:
        op = parts.compare(W, F, "opening", ["wpm", "pause_ratio", "f0_mean", "hnr"])
        body = "Abertura vs conferências anteriores (z por parte): " + ", ".join(
            f"{k} {v['z']:+.1f}" for k, v in op.items() if v["z"] is not None)
        out["qa_start"] = {"t": int(_ts(qa["t_utc"]) * 1000), "kind": "conferência",
                           "title": f"Início das perguntas ({int(qa['t_rel_s'] // 60)}:{int(qa['t_rel_s'] % 60):02d})",
                           "body": body + f" · deteção: {qa.get('part_why')}", "impl": None}
    last_t = -1e9
    for w in parts.chair_rows(W):
        z = w.get("nervousness_z")
        t = _ts(w["t_utc"])
        if _fin(z) and abs(z) >= NERV_SPIKE_Z and t - last_t >= NERV_GAP_S:
            last_t = t
            comps = {k: v for k, v in (w.get("nerv_components") or {}).items() if _fin(v) and abs(v) >= 1}
            out[f"nerv_{int(t)}"] = {"t": int(t * 1000), "kind": "voz", "title": f"Nervosismo {z:+.1f} σ ({w.get('part')})",
                                     "body": (w.get("text") or "")[-220:],
                                     "impl": "componentes: " + ", ".join(f"{k} {v:+.1f}" for k, v in comps.items())}
    return out


def summary(path: list[tuple[float, dict]], st: dict | None, sep: dict | None, W: list[dict], F: dict) -> dict:
    rows = []
    if path:
        end = path[-1][1]
        for k in end:
            vals = [(t, r[k]) for t, r in path if k in r]
            t_w, worst = max(vals, key=lambda x: abs(x[1]))
            rows.append({"k": k, "worst": f"{worst:+.0f} bp ({datetime.fromtimestamp(t_w, timezone.utc):%H:%M})",
                         "end": f"{end[k]:+.0f} bp", "why": ""})
    pts = []
    sd = statement_doc(st, sep)
    if sd:
        pts.append(" · ".join(x for x in (sd["decision"], sd["changes"]) if x))
    for part, lab in (("opening", "Abertura"), ("qa", "Q&A")):
        c = parts.compare(W, F, part, ["wpm", "pause_ratio", "f0_mean", "jitter", "shimmer", "hnr"])
        zs = {k: v["z"] for k, v in c.items() if v["z"] is not None}
        if zs:
            pts.append(f"{lab} ({c['wpm']['n']} janelas do presidente), z por parte: "
                       + ", ".join(f"{k} {z:+.1f}" for k, z in zs.items()))
    return {"head": "Resumo automático (FOMCV2 push); a leitura final é do coordenador.", "points": pts, "rows": rows,
            "note": "bp = log-retorno desde 30 s antes do comunicado (perps Bybit). Descritivo, n = 1."}


def write(run: Path, docs: dict) -> Path:
    out = run / "push"
    out.mkdir(exist_ok=True)
    write_json(out / "now.json", docs["now"])
    write_json(out / "tick.json", docs["tick"])
    (out / "tick_id.txt").write_text(f"t{docs['tick']['t']}", encoding="utf-8")
    with open(out / "ticks.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(docs["tick"], ensure_ascii=False) + "\n")
    write_json(out / "notes.json", docs["notes"])
    write_json(out / "summary.json", docs["summary"])
    return out


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    now = None
    if "--now" in argv:
        i = argv.index("--now")
        now = _ts(argv[i + 1])
        del argv[i:i + 2]
    run = Path(argv[0]) if argv else max((p for p in LIVE_DIR.glob("20??-??-??") if p.is_dir()), default=LIVE_DIR)
    docs = build(run, now=now)
    out = write(run, docs)
    n, s = docs["now"], docs["status"]
    print(f"phase {n['phase']} | windows {s['windows']} chair {s['chair']} qa_start {s['qa_start_s']} | lag {n['lag_s']} | "
          f"stage {s['stage']} free {s['free_ram_mb']} MB err {s['errors']}")
    print(f"dir {n['dir']} tone {n['tone']} nerv {n['nerv']} | comp {n['comp']} | px {docs['tick']['px']}")
    print("statement:", n["statement"] and {k: n["statement"][k] for k in ("decision", "changes", "score")})
    print("cmp:", [(c["k"], c["z"]) for c in n["cmp"]])
    print("notes:", list(docs["notes"]), "| tick_id", f"t{docs['tick']['t']}", "| wrote", out)


if __name__ == "__main__":
    main()
