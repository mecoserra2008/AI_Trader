"""Build research/atlas/atlas.json: one compact JSON with every registered hypothesis, its latest
recorded verdict per segment, the registration block it belongs to (header comment in
research/hypotheses.yaml), the report(s) that describe it and a diary timeline.

Read-only over the registry, the results file, the reports and the diary: nothing is recomputed
and verdicts are copied as recorded.

    uv run python scripts/build_atlas.py [--out research/atlas/atlas.json]

Notes
- Block of a hypothesis = id prefix with sub-family suffixes folded in (H-DCX-F1 -> DCX,
  H-FUNDX-M3 -> FUNDX, H-WKMMR-F1 -> WKMMR); H-DCXT-C* stays its own block (separate
  registration and report). The header comment group right above the first hypothesis of a
  block is the block header; later header groups inside the block are appended as amendments.
- Per (id, segment) the latest row by ts is kept; `n_rows` = number of earlier (superseded) rows.
  Segments: llm_in_sample -> "is", clean_holdout -> "ho", anything else (pooled, combined,
  exploratory) -> "pooled".
- overall = the common verdict when all recorded segments agree, "mixed" when they differ,
  "untested" when no row exists.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "research" / "hypotheses.yaml"
RES = ROOT / "research" / "hypotheses_results.jsonl"
REPORTS = ROOT / "research" / "reports"
DIARY_INDEX = ROOT / "research" / "diary" / "index.jsonl"

ID_LINE = re.compile(r"""^  ["']?((?:H|R|F)-[^"':\s]+)["']?:\s*$""")
SUBFAM = re.compile(r"-(F|S|CV|M|P)$")
SUMMARY_HEADS = re.compile(
    r"^(#{1,4})\s*(?:\d+\.\s*)?(in plain words|plain words|plain-language|summary|bottom line|tl;?dr|verdicts?|"
    r"registered verdicts|headline|results in one|what this changes|conclusions?)\b",
    re.I,
)
PRIORITY = re.compile(r"(^|[._])(t|t_nw|t_hac|tstat|p|p_holm|holm|p_one|mean|median|sharpe|sr|dsr|pbo|ic|auc|brier|bss|r2|"
                      r"diff|delta|ratio|n|n_obs|n_trades|n_weekends|n_events|share|hit|net|bp|r_per_trade)($|[._])", re.I)
SUMMARY_LABEL = re.compile(r"^\s*(\*\*|__)?(short answer|bottom line|in plain words|the answer|answer in short|tl;?dr)\b", re.I)
MAX_SUMMARY = 1200
BOILER = re.compile(r"^[_>*]*\s*(_|>|code|tests?|registration|registered|research only|agent |data|data and|outputs?|date |splits|source|user|user request|hypotheses|every result|notebooks?|files|plan|the question|question \(|disclosures|samples|registry|code and data|this is research)", re.I)
GENERIC = re.compile(r"^(SCOREBOARD|playbook|rules_audit|synthesis|forward_tests_status|verdict_fix|lit_)", re.I)
KIND_RANK = {"result": 0, "decision": 1, "mistake": 2, "hypothesis": 3, "test": 4, "trade": 5, "reflection": 6,
             "question": 7, "observation": 8}


def block_of(hid: str) -> str:
    core = re.sub(r"^[HRF]-", "", hid)
    # a digit-bearing block code followed by a dash and a running number: WS08-3, S2-1 (SPREADS2), SP3-2 (SPREADS3),
    # LQ2-1b, TSX2-4, CH3D-1, D7F-2, AUD2-1
    m = re.match(r"^([A-Z]+\d+[A-Z]*)-", core)
    if m:
        return m.group(1)
    core = re.sub(r"[-_]?\d.*$", "", core)  # strip the running number and anything after
    core = SUBFAM.sub("", core)
    return core or hid


def sig(x: float, n: int = 4):
    if isinstance(x, bool) or x is None:
        return x
    if isinstance(x, int):
        return x
    if not math.isfinite(x):
        return None
    if x == 0:
        return 0.0
    return float(f"{x:.{n}g}")


def flat_numeric(d, prefix="", depth=0, out=None):
    out = {} if out is None else out
    if not isinstance(d, dict) or depth > 2:
        return out
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            out[key] = v
        elif isinstance(v, dict):
            flat_numeric(v, key + ".", depth + 1, out)
    return out


def key_metrics(m: dict, k: int = 6) -> dict:
    flat = flat_numeric(m)
    keys = list(flat)
    pri = [x for x in keys if PRIORITY.search(x)]
    rest = [x for x in keys if x not in pri]
    chosen = (pri + rest)[:k]
    return {c: sig(flat[c]) for c in chosen if sig(flat[c]) is not None}


def clean_comment(line: str) -> str:
    s = line.strip()
    s = re.sub(r"^#+", "", s).strip()
    return s


def parse_headers(lines: list[str]):
    """Return {hyp_id: header_text} for hypotheses directly preceded by a comment group."""
    out = {}
    group: list[str] = []
    for ln in lines:
        raw = ln.rstrip("\r\n")
        m = ID_LINE.match(raw)
        if m:
            txt = [clean_comment(x) for x in group]
            txt = [t for t in txt if t and not re.fullmatch(r"[-=*#_ ]+", t)]
            if txt:
                out[m.group(1)] = "\n".join(txt)
            group = []
            continue
        if re.match(r"^\s{0,2}#", raw):
            group.append(raw)
        elif raw.strip() == "":
            continue
        elif re.match(r"^    ", raw) or re.match(r"^\S", raw):
            # body of a hypothesis or a top-level key: a comment group must sit right above an id
            if not re.match(r"^\s*#", raw):
                group = []
    return out


def header_fields(text: str) -> dict:
    flat = " ".join(re.sub(r"^[-=]+\s*|\s*[-=]+$", "", ln).strip() for ln in text.splitlines())
    flat = re.sub(r"\s+", " ", flat).strip()
    first = text.splitlines()[0]
    first = re.sub(r"^[-=]+\s*|\s*[-=]+$", "", first).strip()
    title = re.sub(r"\([^)]*\)?", "", first).strip(" :.;-")
    title = re.sub(r"^(?:block|Block|BLOCK)\s+[A-Z0-9_+/-]+\s*[:.]?\s*", "", title).strip(" :.;-")
    title = title[:160]
    reg = None
    m = re.search(r"registered[^0-9]{0,40}(\d{4}-\d{2}-\d{2}(?:\s*~?\s*\d{2}:\d{2}(?:\s*UTC)?)?)", flat, re.I)
    if not m:
        m = re.search(r"(\d{4}-\d{2}-\d{2}(?:\s*~?\s*\d{2}:\d{2}(?:\s*UTC)?)?)", flat)
    if m:
        reg = re.sub(r"\s+", " ", m.group(1)).strip()
    req = []
    for mm in re.finditer(r"[Uu]ser\b[^\"]{0,120}?\"([^\"]{6,})\"", flat):
        q = mm.group(1).strip()
        if q not in req:
            req.append(q)
    request = " / ".join(req)[:900] if req else ""
    design = flat[:1500]
    return {"title": title, "registered": reg, "request": request, "design": design}


def report_title(p: Path) -> str:
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("# "):
            return ln[2:].strip()
    return ""


def strip_md(s: str) -> str:
    s = re.sub(r"```.*?```", "", s, flags=re.S)
    s = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"\*\*|__|`", "", s)
    s = re.sub(r"<[^>]+>", "", s)
    return s


def _prose(lines: list[str]) -> str:
    body = [ln for ln in lines if not ln.lstrip().startswith("|") and not re.match(r"^#{1,6}\s", ln)]
    txt = strip_md("\n".join(body))
    return re.sub(r"\n{3,}", "\n\n", txt).strip()


def _trim(txt: str) -> str:
    if len(txt) <= MAX_SUMMARY:
        return txt
    cut = txt[:MAX_SUMMARY]
    k = max(cut.rfind(". "), cut.rfind("\n"))
    return (cut[: k + 1] if k > MAX_SUMMARY * 0.6 else cut).rstrip() + " [...]"


def report_summary(p: Path) -> str:
    """Verbatim summary of a report (never written by this script): prose paragraphs only (tables and headings
    dropped), skipping provenance boilerplate (code / registration / data paths / user quote, which live in the
    block's own fields). Preference: a 'Short answer / Bottom line / In plain words' label, then a summary-like
    heading ('Summary', 'Verdicts', ...), then the document from the top. Trimmed at MAX_SUMMARY chars."""
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
    start = next((i for i, ln in enumerate(lines) if SUMMARY_LABEL.match(ln)), None)
    if start is None:
        start = next((i + 1 for i, ln in enumerate(lines) if SUMMARY_HEADS.match(ln)), 0)
    text = "\n".join(ln for ln in lines[start:] if not ln.lstrip().startswith("|"))
    out = []
    size = 0
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if re.match(r"^#{1,6}\s", para):
            para = "\n".join(x for x in para.splitlines() if not re.match(r"^#{1,6}\s", x)).strip()
            if not para:
                continue
        if BOILER.match(para):
            continue
        para = strip_md(para).strip()
        if not para:
            continue
        out.append(para)
        size += len(para)
        if size >= MAX_SUMMARY:
            break
    return _trim("\n\n".join(out))


def segkey(seg: str) -> str:
    if seg == "llm_in_sample":
        return "is"
    if seg == "clean_holdout":
        return "ho"
    return "pooled"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "research" / "atlas" / "atlas.json"))
    a = ap.parse_args()

    text = REG.read_text(encoding="utf-8")
    reg = yaml.safe_load(text)["hypotheses"]
    lines = text.splitlines()
    ids_in_order = [m.group(1) for ln in lines if (m := ID_LINE.match(ln.rstrip("\r")))]
    assert len(ids_in_order) == len(reg) == len(set(ids_in_order)), (len(ids_in_order), len(reg))
    headers = parse_headers(lines)

    # ---- results: latest per (id, segment)
    rows = [json.loads(ln) for ln in RES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by = defaultdict(list)
    for r in rows:
        by[(r["id"], segkey(r.get("segment", "")))].append(r)
    orphan_ids = sorted({r["id"] for r in rows} - set(reg))

    # ---- block assignment and headers
    blocks: dict[str, dict] = {}
    hyps = []
    report_refs = defaultdict(Counter)
    for hid in ids_in_order:
        b = block_of(hid)
        blk = blocks.setdefault(b, {"block": b, "_headers": [], "families": [], "_ids": []})
        if hid in headers:
            blk["_headers"].append(headers[hid])
        blk["_ids"].append(hid)
        h = reg[hid]
        fam = str(h.get("family", "") or "")
        if fam and fam not in blk["families"]:
            blk["families"].append(fam)
        rec = {"id": hid, "block": b, "family": fam, "title": h.get("title", ""), "statement": h.get("statement", ""),
               "test": h.get("test", ""), "success": h.get("success", ""),
               "prior": h.get("prior") if isinstance(h.get("prior"), (int, float)) else None,
               "status": h.get("status", "")}
        verdicts = []
        for sk in ("is", "ho", "pooled"):
            rs = sorted(by.get((hid, sk), []), key=lambda r: r["ts"])
            if not rs:
                if sk != "pooled":
                    rec[sk] = None
                continue
            last = rs[-1]
            note = (last.get("note") or "").strip()
            seg_rec = {"verdict": last["verdict"], "ts": last["ts"][:19] + "Z",
                       "metrics": key_metrics(last.get("metrics") or {}),
                       "note": note[:300]}
            if sk == "pooled":
                seg_rec["segment"] = last.get("segment")
            if len(rs) > 1:
                seg_rec["n_rows"] = len(rs) - 1
            rec[sk] = seg_rec
            verdicts.append(last["verdict"])
            for src in (note, last.get("data") or ""):
                for p in re.findall(r"research/reports/[\w./-]+?\.md", str(src)):
                    report_refs[b][p] += 1
        vs = set(verdicts)
        rec["overall"] = "untested" if not vs else (verdicts[0] if len(vs) == 1 else "mixed")
        hyps.append(rec)

    # ---- reports: stem match, paths cited in headers / result notes, id mentions
    rep_files = sorted(REPORTS.glob("*.md"))
    stem_of = {}
    for p in rep_files:
        s = p.stem.lower()
        s = re.sub(r"_\d{4}-\d{2}-\d{2}.*$", "", s)
        s = re.sub(r"_(tables|stage\w*|design|retest|results|gen\d.*)$", "", s)
        stem_of[p] = s
    id_mentions = {}
    id_re = re.compile(r"\b[HR]-[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*\b")
    for p in rep_files:
        found = set(id_re.findall(p.read_text(encoding="utf-8", errors="replace")))
        cnt = Counter(block_of(x) for x in found if x in reg)
        id_mentions[p] = cnt
    for b, blk in blocks.items():
        refs = []
        key = b.lower().replace("-", "_")
        for p in rep_files:
            if stem_of[p] == key:
                refs.append(p)
        for htxt in blk["_headers"]:
            for m in re.findall(r"research/reports/[\w./-]+?\.md", htxt):
                pp = ROOT / m
                if pp.exists() and pp not in refs:
                    refs.append(pp)
        for m, _ in report_refs[b].most_common():
            pp = ROOT / m
            if pp.exists() and pp not in refs:
                refs.append(pp)
        if not refs:
            cands = []
            for p in rep_files:
                c = id_mentions[p]
                if c.get(b, 0) >= 2 and c.most_common(1)[0][0] == b:
                    cands.append((c[b], p))
            refs = [p for _, p in sorted(cands, key=lambda t: (-t[0], t[1].name))[:3]]
        # main report first: stem match without _tables, else the first cited
        order = {p: i for i, p in enumerate(refs)}
        refs.sort(key=lambda p: (stem_of[p] != key, "tables" in p.stem, order[p]))
        blk["_reports"] = refs

    out_blocks = []
    hyp_by_block = defaultdict(list)
    for r in hyps:
        hyp_by_block[r["block"]].append(r)
    for b, blk in blocks.items():
        hdr = blk["_headers"][0] if blk["_headers"] else ""
        hf = header_fields(hdr) if hdr else {"title": "", "registered": None, "request": "", "design": ""}
        reps = blk["_reports"]
        title = ""
        summary = ""
        main_rep = next((p for p in reps if "tables" not in p.stem and not GENERIC.match(p.stem)), None)
        if main_rep is not None:
            title = report_title(main_rep)
            summary = report_summary(main_rep)
        if not title:
            fam0 = blk["families"][0] if blk["families"] else ""
            title = hf["title"] or (f"{b}: {fam0} ({blk['_ids'][0]}..)" if fam0 else reg[blk["_ids"][0]].get("title", ""))
        if not hf["registered"]:
            # fall back on the first result ts or explicit `registered` field
            first = reg[blk["_ids"][0]]
            if first.get("registered"):
                hf["registered"] = str(first["registered"])
        amend = [header_fields(x)["design"][:400] for x in blk["_headers"][1:4]]
        design = hf["design"]
        if amend:
            design = (design + " || Later header notes: " + " | ".join(amend))[:2200]
        vc = Counter(r["overall"] for r in hyp_by_block[b])
        out_blocks.append({
            "block": b, "title": title, "registered": hf["registered"], "request": hf["request"],
            "design": design, "reports": [str(p.relative_to(ROOT)).replace("\\", "/") for p in reps],
            "summary": summary, "families": blk["families"], "n_hyp": len(blk["_ids"]),
            "first_line": blk["_ids"][0],
            "verdicts": {k: vc.get(k, 0) for k in ("supports", "contradicts", "inconclusive", "mixed", "untested")},
        })

    # ---- timeline from the diary index
    tl = defaultdict(list)
    for ln in DIARY_INDEX.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        e = json.loads(ln)
        tl[e["ts"][:10]].append(e)
    timeline = []
    for day in sorted(tl):
        es = sorted(tl[day], key=lambda e: (KIND_RANK.get(e.get("kind"), 9), e["ts"]))[:12]
        es.sort(key=lambda e: e["ts"])
        timeline.append({"date": day, "n_entries": len(tl[day]),
                         "events": [f"{e['ts'][11:16]} [{e.get('kind')}] {e.get('title', '')}"[:220] for e in es]})

    # ---- validation and counts
    assert len(hyps) == len({h["id"] for h in hyps}) == len(reg)
    tot = Counter(h["overall"] for h in hyps)
    assert sum(b["n_hyp"] for b in out_blocks) == len(hyps)
    assert sum(sum(b["verdicts"].values()) for b in out_blocks) == len(hyps)
    seg_tot = {sk: Counter(h[sk]["verdict"] for h in hyps if h.get(sk)) for sk in ("is", "ho", "pooled")}
    counts = {
        "hypotheses": len(hyps), "blocks": len(out_blocks), "result_rows": len(rows),
        "result_rows_used": sum(1 for h in hyps for sk in ("is", "ho", "pooled") if h.get(sk)),
        "orphan_result_ids": orphan_ids,
        "overall": {k: tot.get(k, 0) for k in ("supports", "contradicts", "inconclusive", "mixed", "untested")},
        "segments": {sk: dict(v) for sk, v in seg_tot.items()},
        "blocks_with_report": sum(1 for b in out_blocks if b["reports"]),
        "blocks_with_header": sum(1 for b in blocks.values() if b["_headers"]),
        "diary_days": len(timeline), "diary_entries": sum(t["n_entries"] for t in timeline),
    }
    atlas = {"generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "sources": {"registry": "research/hypotheses.yaml", "results": "research/hypotheses_results.jsonl",
                         "reports": "research/reports/*.md", "diary": "research/diary/index.jsonl"},
             "notes": "Latest row per (id, segment) by ts; n_rows = earlier superseded rows. overall = common verdict "
                      "across recorded segments, 'mixed' when they differ. Verdicts copied as recorded. Summaries are "
                      "verbatim excerpts of the main report (tables dropped, trimmed).",
             "counts": counts, "blocks": out_blocks, "hypotheses": hyps, "timeline": timeline}
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    json.loads(outp.read_text(encoding="utf-8"))
    print(f"wrote {outp} ({outp.stat().st_size / 1e6:.2f} MB)")
    print(json.dumps({k: v for k, v in counts.items() if k != "orphan_result_ids"}, indent=1))
    if orphan_ids:
        print("result ids not in the registry:", orphan_ids)
    print(f"{'block':<12}{'n':>5}{'sup':>5}{'con':>5}{'inc':>5}{'mix':>5}{'unt':>5}  reports")
    for b in sorted(out_blocks, key=lambda x: x["block"]):
        v = b["verdicts"]
        print(f"{b['block']:<12}{b['n_hyp']:>5}{v['supports']:>5}{v['contradicts']:>5}{v['inconclusive']:>5}"
              f"{v['mixed']:>5}{v['untested']:>5}  {', '.join(r.split('/')[-1] for r in b['reports'][:3])}")


if __name__ == "__main__":
    main()
