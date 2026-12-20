"""Render research/atlas/atlas.json into the single-file 'Atlas de Hipoteses' page (published as a claude.ai artifact).

Usage: python scripts/build_atlas.py && python scripts/build_atlas_page.py [out.html]
Block dates come from the block header ('written / registered YYYY-MM-DD'), else the first result timestamp.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    a = json.loads((ROOT / "research/atlas/atlas.json").read_text(encoding="utf-8"))
    first: dict[str, str] = {}
    for h in a["hypotheses"]:
        for seg in ("is", "ho", "pooled"):
            s = h.get(seg)
            if s and s.get("ts"):
                d, b = s["ts"][:10], h["block"]
                if b not in first or d < first[b]:
                    first[b] = d
    pat = re.compile(r"(?:written|registered|registration)[^0-9]{0,40}(20\d\d-\d\d-\d\d)", re.I)
    for b in a["blocks"]:
        m = pat.search(b.get("design") or "")
        b["date"] = m.group(1) if m else (first.get(b["block"]) or b.get("registered") or "")
        if b.get("design") and len(b["design"]) > 2500:
            b["design"] = b["design"][:2500] + " …"
    for h in a["hypotheses"]:
        for seg in ("is", "ho", "pooled"):
            s = h.get(seg)
            if s and s.get("note") and len(s["note"]) > 400:
                s["note"] = s["note"][:400] + "…"
    data = json.dumps(a, ensure_ascii=False, separators=(",", ":")).replace("<", "\u003c")
    html = (ROOT / "research/atlas/page_template.html").read_text(encoding="utf-8").replace("__DATA__", data)
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "research/atlas/atlas_hipoteses.html"
    out.write_text(html, encoding="utf-8")
    print(out, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
