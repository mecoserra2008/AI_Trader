"""SENT-LLM quality check: a held-out headline sample, hand labels, extractor agreement and the GDELT CAMEO comparison.

    uv run python -m ai_trader.research.sent.llm_quality sample          # build the 200-headline sample (once; frozen)
    uv run python -m ai_trader.research.sent.llm_quality run --stub      # stub over the sample + score vs hand labels / CAMEO
    uv run python -m ai_trader.research.sent.llm_quality session-export --batch k     # k = 0..7: 25 sample items to code in-session
    uv run python -m ai_trader.research.sent.llm_quality session-score <tuples_0.json ...>   # score the in-session coding

Sample (seed 20261208, headlines first seen 2026-12-01 .. 2026-12-08 00:00 UTC): 50 desk RSS, 50 STOCK SCANNER live_news,
40 news_stories (the runner's filter), 60 STOCK SCANNER gdelt_events rows with a headline and at least one CAMEO actor
(the overlap with the deterministic CAMEO adapter, sent.tuples.from_cameo). Held out by construction: the prompt's worked
examples are invented, none comes from these sources. Hand labels (data/research/sent_llm/quality/hand_labels_v1.yaml) are
written from the titles alone, before any extractor output is read; label fields: relevant, actor, target, polarity.

Agreement (per headline, first tuple vs the hand label): relevance (Cohen kappa), actor and target exact id match, polarity
class (< -0.15 / middle / > 0.15) with kappa, |polarity| error. The CAMEO comparison uses the gdelt subset: polarity sign vs
the Goldstein sign, CAMEO root equality where the verb class maps to one, actor = GDELT actor1 country, target = actor2
country; and the same hand-label agreement for the CAMEO adapter itself.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ai_trader.research.sent import headlines as H
from ai_trader.research.sent import llm as L
from ai_trader.research.sent.tuples import from_cameo

SEED = 20261208
START, END = datetime(2026, 12, 1, tzinfo=UTC), datetime(2026, 12, 8, tzinfo=UTC)
QUOTA = {"desk": 50, "live_news": 50, "news_stories": 40, "gdelt_events": 60}
QDIR = H.ROOT / "data" / "research" / "sent_llm" / "quality"


def _rank(key: str) -> str:
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()


def gdelt_items(start: datetime, end: datetime) -> list[dict]:
    import pyarrow.parquet as pq

    out = []
    cols = ["global_event_id", "date_added", "event_root_code", "quad_class", "goldstein", "num_articles", "actor1_name", "actor1_country",
            "actor2_name", "actor2_country", "source_url", "headline"]
    for f in sorted(glob.glob(os.path.join(H.NORM, "gdelt_events", "year_month=2026-1[12]", "*.parquet"))):
        pf = pq.ParquetFile(f)
        parts = []
        for b in pf.iter_batches(batch_size=100_000, columns=cols):  # streamed: the monthly files are large
            t = b.to_pandas()
            t = t[t["headline"].notna() & (t["headline"].str.len() >= 25) & (t["actor1_name"].notna() | t["actor2_name"].notna())]
            parts.append(t[(t["date_added"] >= start) & (t["date_added"] < end)].drop_duplicates("headline"))
        import pandas as pd

        t = pd.concat(parts, ignore_index=True).drop_duplicates("headline") if parts else pd.DataFrame(columns=cols)
        for r in t.itertuples(index=False):
            out.append({"source_kind": "gdelt_events", "doc_id": f"gdelt_events:{r.global_event_id}", "title": r.headline, "lang": "en",
                        "source_seen": r.date_added.to_pydatetime(), "source_ts": r.date_added.to_pydatetime(), "url": r.source_url or "",
                        "cameo": {"root": r.event_root_code, "quad": int(r.quad_class) if r.quad_class == r.quad_class else None,
                                  "goldstein": float(r.goldstein) if r.goldstein == r.goldstein else None,
                                  "actor1": r.actor1_name, "actor1_country": r.actor1_country, "actor2": r.actor2_name,
                                  "actor2_country": r.actor2_country, "n_articles": int(r.num_articles or 1)}})
    return out


def build_sample() -> Path:
    QDIR.mkdir(parents=True, exist_ok=True)
    p = QDIR / "sample_v1.jsonl"
    if p.exists():
        return p  # frozen once built
    pools = {"desk": H.desk_items(END, 24 * 7), "live_news": H.live_news_items(END, 24 * 7),
             "news_stories": H.news_story_items(END, 24 * 7), "gdelt_events": gdelt_items(START, END)}
    rows, seen = [], set()
    for kind, items in pools.items():
        items = [r for r in items if START <= r["source_seen"] < END and len(r["title"].strip()) >= H.MIN_TITLE]
        if kind == "live_news":
            items = [r for r in items if (r.get("lang") or "en") in ("en", "pt", "de", "es")]
        items.sort(key=lambda r: _rank(H.title_key(r["title"])))
        k = 0
        for r in items:
            key = H.title_key(r["title"])
            if key in seen:
                continue
            seen.add(key)
            rows.append({**r, "key": key, "source_seen": r["source_seen"].isoformat(),
                         "source_ts": r["source_ts"].isoformat() if r.get("source_ts") else None})
            k += 1
            if k >= QUOTA[kind]:
                break
    rows.sort(key=lambda r: _rank(r["key"]))
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return p


def load_sample() -> list[dict]:
    return [json.loads(ln) for ln in (QDIR / "sample_v1.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]


# ====================================================================== agreement

def pcls(p: float | None) -> int:
    if p is None:
        return 0
    return -1 if p < -0.15 else (1 if p > 0.15 else 0)


def kappa(a: list, b: list) -> float | None:
    if not a:
        return None
    cats = sorted(set(a) | set(b), key=str)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return None if pe >= 1 else (po - pe) / (1 - pe)


def agree(pred: dict[str, dict | None], gold: dict[str, dict]) -> dict[str, Any]:
    """pred / gold: key -> {actor, target, polarity} or None (no event). Scored on keys present in gold."""
    keys = [k for k in gold if k in pred]
    rel_p = [pred[k] is not None for k in keys]
    rel_g = [bool(gold[k].get("relevant")) for k in keys]
    both = [k for k in keys if pred[k] is not None and gold[k].get("relevant")]
    am = [pred[k]["actor"] == gold[k]["actor"] for k in both]
    tm = [pred[k]["target"] == gold[k]["target"] for k in both]
    pc_p = [pcls(pred[k]["polarity"]) for k in both]
    pc_g = [pcls(gold[k]["polarity"]) for k in both]
    err = [abs(pred[k]["polarity"] - gold[k]["polarity"]) for k in both]
    return {"n": len(keys), "relevance_agree": float(np.mean([a == b for a, b in zip(rel_p, rel_g, strict=True)])) if keys else None,
            "relevance_kappa": kappa(rel_p, rel_g), "n_both_relevant": len(both),
            "actor_match": float(np.mean(am)) if am else None, "target_match": float(np.mean(tm)) if tm else None,
            "polarity_class_agree": float(np.mean([a == b for a, b in zip(pc_p, pc_g, strict=True)])) if both else None,
            "polarity_kappa": kappa(pc_p, pc_g), "polarity_mae": float(np.mean(err)) if err else None,
            "pred_relevant_share": float(np.mean(rel_p)) if keys else None, "gold_relevant_share": float(np.mean(rel_g)) if keys else None}


def first(tl: list[L.ExtractedTuple]) -> dict | None:
    if not tl:
        return None
    t = tl[0]
    return {"actor": t.actor, "target": t.target, "polarity": t.polarity, "cameo_root": t.cameo_root, "event_class": t.event_class}


def _s(v: Any) -> str:
    return v.strip().upper() if isinstance(v, str) else ""


def cameo_pred(row: dict) -> dict | None:
    c = row.get("cameo") or {}
    a = _s(c.get("actor1_country")) or _s(c.get("actor1")) or None
    b = _s(c.get("actor2_country")) or _s(c.get("actor2")) or None
    t = from_cameo(datetime.fromisoformat(row["source_seen"]), a, b, c.get("root") or "00", c.get("goldstein"), c.get("n_articles") or 1)
    if t is None:
        return None
    return {"actor": t.actor, "target": t.target, "polarity": t.polarity, "cameo_root": t.action}


def cameo_compare(sample: list[dict], pred: dict[str, dict | None]) -> dict[str, Any]:
    rows = [r for r in sample if r["source_kind"] == "gdelt_events"]
    n_rel = [r for r in rows if pred.get(r["key"]) is not None]
    def g(r):
        v = r["cameo"].get("goldstein")
        return float(v) if isinstance(v, (int, float)) and v == v else 0.0

    sign = [np.sign(pred[r["key"]]["polarity"]) == np.sign(g(r)) for r in n_rel if abs(pred[r["key"]]["polarity"]) > 0.15 and abs(g(r)) > 0]
    root = [pred[r["key"]]["cameo_root"] == str(r["cameo"].get("root")).zfill(2) for r in n_rel if pred[r["key"]]["cameo_root"]]
    act = [pred[r["key"]]["actor"] in {_s(r["cameo"].get("actor1_country")), _s(r["cameo"].get("actor1"))} - {""} for r in n_rel]
    tgt = [pred[r["key"]]["target"] in {_s(r["cameo"].get("actor2_country")), _s(r["cameo"].get("actor2"))} - {""}
           for r in n_rel if (_s(r["cameo"].get("actor2")) or _s(r["cameo"].get("actor2_country")))]
    return {"n_gdelt": len(rows), "n_extracted": len(n_rel), "polarity_sign_agree_vs_goldstein": float(np.mean(sign)) if sign else None,
            "n_sign": len(sign), "cameo_root_agree": float(np.mean(root)) if root else None, "n_root": len(root),
            "actor_eq_gdelt_actor1": float(np.mean(act)) if act else None,
            "target_eq_gdelt_actor2": float(np.mean(tgt)) if tgt else None}


def load_labels() -> dict[str, dict]:
    import yaml

    p = QDIR / "hand_labels_v1.yaml"
    if not p.exists():
        return {}
    y = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {k: v for k, v in (y.get("labels") or {}).items()}


def score(res: dict[str, list[L.ExtractedTuple]], extractor: str, prompt_sha: str, extra: dict | None = None, tag: str = "stub") -> dict[str, Any]:
    sample = load_sample()
    pred = {k: first(v) for k, v in res.items()}
    gold = load_labels()
    out: dict[str, Any] = {"as_of": datetime.now(UTC).isoformat(), "extractor": extractor, "prompt_sha256": prompt_sha,
                           "n_sample": len(sample), "n_coded": len(res), "n_labels": len(gold), **(extra or {}),
                           "tuples_per_headline": float(np.mean([len(v) for v in res.values()])) if res else None,
                           "evidence_verbatim_share": float(np.mean([t.evidence_ok for v in res.values() for t in v])) if any(res.values()) else None,
                           "by_source": {}}
    out["vs_hand"] = agree(pred, gold)
    for kind in QUOTA:
        ks = {r["key"] for r in sample if r["source_kind"] == kind}
        out["by_source"][kind] = agree({k: v for k, v in pred.items() if k in ks}, {k: v for k, v in gold.items() if k in ks})
    cam = {r["key"]: cameo_pred(r) for r in sample if r["source_kind"] == "gdelt_events"}
    gd = {k: v for k, v in gold.items() if k in cam}
    out["cameo_vs_hand"] = agree(cam, gd)
    out["extractor_vs_hand_on_gdelt"] = agree({k: v for k, v in pred.items() if k in cam}, gd)
    out["extractor_vs_cameo"] = cameo_compare(sample, pred)
    (QDIR / f"result_{tag}.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return out


def run(stub: bool, store: Path | None = None, api: bool = False) -> dict[str, Any]:
    """Stub (or, on an explicit api=True opt-in, the disabled Haiku API path) over the sample."""
    sample = load_sample()
    if stub:
        tr: Any = L.StubTransport()
    else:
        tr = L.HTTPTransport.from_env(allow_api=api)  # raises APIDisabled unless api=True
        if tr is None:
            return {"error": "set ANTHROPIC_API_KEY in .env (or run with --stub)"}
    store = store or (QDIR / ("stub" if stub else "live"))
    ex = L.LLMTupleExtractor(tr, store, L.DailyBudget(store, 300_000, 100_000))
    heads = [L.Headline(key=r["key"], title=r["title"], knowledge_ts=datetime.fromisoformat(r["source_seen"]), source_kind=r["source_kind"],
                        doc_id=r["doc_id"], lang=r.get("lang") or "") for r in sample]
    res = ex.extract_batch(heads)
    return score(res, ex.version, L.PROMPT_SHA256, {"stats": ex.stats, "usage": ex.budget.used()}, "stub" if stub else "live")


# ====================================================================== in-session quality run (the live extractor since 2026-12-08)

def session_export(batch: int, size: int = 25) -> str:
    """Batch `batch` (0..7) of the frozen sample in the queue format, for the coordinator to code under sent-session-v1.
    Hand labels are never shown. Writes quality/session/batch_<k>.json and returns the text block."""
    from ai_trader.research.sent import session as SS

    sample = load_sample()[batch * size: (batch + 1) * size]
    q = {"queue_id": f"quality-{batch}", "as_of": datetime.now(UTC).isoformat(), "prompt_sha256": SS.PROMPT_SHA256,
         "instructions": "src/ai_trader/research/sent/session_prompt_v1.md", "write_to": f"data/research/sent_llm/quality/session/tuples_{batch}.json",
         "n_salient": len(sample), "n_pending_fresh": len(sample), "dropped_old": 0,
         "items": [{"id": r["key"], "headline": r["title"], "source": r["source_kind"], "first_seen": r["source_seen"],
                    "asset_hints": SS.asset_hints(r["title"]), "lang": r.get("lang") or ""} for r in sample]}
    d = QDIR / "session"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"batch_{batch}.json").write_text(json.dumps(q, indent=1, ensure_ascii=False), encoding="utf-8")
    return SS.render(q).replace("llm_run ingest", "llm_quality session-score")


def session_score(files: list[Path]) -> dict[str, Any]:
    """Score the coordinator's in-session tuples for the sample (same validation as session.ingest; nothing is stored live)."""
    from ai_trader.research.sent import session as SS

    titles = {r["key"]: r["title"] for r in load_sample()}
    res: dict[str, list[L.ExtractedTuple]] = {}
    rejected = []
    for f in files:
        for e in json.loads(Path(f).read_text(encoding="utf-8-sig")):
            k = str(e.get("id"))
            if k not in titles or k in res:
                rejected.append({"id": k, "reason": "unknown or duplicate id"})
                continue
            tl = []
            for ev in (e.get("events") or [])[:3]:
                if not isinstance(ev, dict) or any(f_ not in ev for f_ in SS.REQUIRED):
                    rejected.append({"id": k, "reason": "missing fields"})
                    continue
                t = L.validate_tuple(ev, titles[k])
                if not t.evidence_ok:
                    rejected.append({"id": k, "reason": "evidence not verbatim"})
                    continue
                tl.append(t)
            res[k] = tl
    return score(res, SS.EXTRACTOR, SS.PROMPT_SHA256, {"rejected": rejected}, "session")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="sent.llm_quality")
    ap.add_argument("cmd", choices=["sample", "run", "session-export", "session-score"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--api", action="store_true", help="explicit opt-in to the disabled Haiku API path")
    ap.add_argument("--batch", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "sample":
        print(build_sample())
    elif a.cmd == "run":
        print(json.dumps(run(a.stub, api=a.api), indent=1, default=str))
    elif a.cmd == "session-export":
        print(session_export(a.batch))
    else:
        print(json.dumps(session_score([Path(f) for f in a.files]), indent=1, default=str))


if __name__ == "__main__":
    main()
