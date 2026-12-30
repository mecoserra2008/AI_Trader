"""D-RL1D-CENSUS (DCHK19 exact check, descriptive, propose only): every output and text built on RULELIVE's daily frame
(rulelive.frames.bybit_frame(sym, '1d'), labelled with regimes.label(f, 4.0): DCHK18 D-RL8-REREAD), with D-RL8-REREAD's
corrected figures beside. Nothing is corrected.

Sources (read only): git grep / git show at origin/main (src, scripts, research, docs, config); data/research/rulelive outputs;
data/sessions PACKET.md / cards.txt since 2026-12-29; data/research/cryup/d_rl8.json (DCHK18's corrected table).

    $G .venv/Scripts/python.exe -m ai_trader.research.dchk19.rl1d
"""

from __future__ import annotations

import json
import re

from . import common as C

# the inherited daily-frame figures (rulelive premise_labels.json RULE8, IS / HO) as printed in texts
INHERITED = {
    "11-16 %": "P(daily R9 | 1h R9) 0.159 / 0.113 printed as a range",
    "11-16%": "same",
    "0.159 / 0.113": "P(daily R9 | 1h R9)",
    "0.224 / 0.141": "P(daily R9 | 4h R9)",
    "0.136 / 0.080": "P(daily R6 | 1h R6)",
    "0.167 / 0.102": "P(daily R6 | 4h R6)",
    "0.200 / 0.221": "P(daily R3 | 1h R3)",
    "0.202 / 0.204": "1h / daily agreement",
    "0.200 / 0.167": "P(1h R9 | daily R9)",
    "0.16 / 0.11": "P(daily R9 | 1h R9) rounded",
    "16 % / 11 %": "P(daily R9 | 1h R9) rounded",
    "0.11-0.16": "P(daily R9 | 1h R9) as a range",
}
CORRECTED = {
    "11-16 %": "19-30 % (0.192 IS / 0.300 HO)", "11-16%": "19-30 % (0.192 IS / 0.300 HO)",
    "0.159 / 0.113": "0.192 / 0.300", "0.224 / 0.141": "0.264 / 0.336", "0.136 / 0.080": "0.231 / 0.312",
    "0.167 / 0.102": "0.292 / 0.391", "0.200 / 0.221": "0.289 / 0.376", "0.202 / 0.204": "0.250 / 0.274", "0.200 / 0.167": "0.286 / 0.288",
    "0.16 / 0.11": "0.19 / 0.30", "16 % / 11 %": "19 % / 30 %", "0.11-0.16": "0.19-0.30",
}
TEXT_PAT = r"D-RL-RULE-8|11-16 ?%|0\.16 / 0\.11|16 % / 11 %|0\.11-0\.16|0\.159 / 0\.113|0\.224 / 0\.141|0\.136 / 0\.080|0\.167 / 0\.102|daily-R9|daily R9|daily cell|RULE8"
CODE_PAT = r"bybit_frame\([^)]*['\"]1d['\"]|1\.0 if freq == ['\"]1h['\"] else 4\.0|else 4\.0\)"
# texts that ARE the correction or the check (not inheritors)
OWN = ("research/reports/dchk18_2026-12-30.md", "src/ai_trader/research/cryup/", "research/hypotheses_pending/DCHK19.yaml",
       "research/hypotheses_pending/CRYUP.yaml", "src/ai_trader/research/dchk19/")
OWN_TEXT = ("D-RL8-REREAD", "DCHK18", "DCHK19", "every call of rulelive.frames.bybit_frame with freq '1d'", "19-30 %")


def grep(pat: str, paths=("src", "scripts", "research", "docs", "config")) -> list[dict]:
    try:
        txt = C.git("grep", "-n", "-E", pat, "origin/main", "--", *paths)
    except Exception:  # noqa: BLE001
        return []
    out = []
    for ln in txt.splitlines():
        _, path, no, *rest = ln.split(":", 3)
        out.append({"file": path, "line": int(no), "text": (rest[0] if rest else "")})
    return out


def classify(h: dict) -> dict:
    t, f = h["text"], h["file"]
    loose = ("11-16 %", "11-16%", "0.16 / 0.11", "16 % / 11 %", "0.11-0.16")      # short forms need a daily / R9 context on the line
    figs = [k for k in INHERITED if k in t and (k not in loose or re.search(r"daily|R9|D-RL-RULE-8", t))]
    same_digits = [k for k in INHERITED if k in t and k not in figs]
    if f.startswith("research/diary/"):
        cls = "diary (listed; never edited)"
    elif any(f.startswith(o) or f == o for o in OWN) or any(x in t for x in OWN_TEXT):
        cls = "the defect / correction itself (DCHK18 / DCHK19)"
    elif f == "research/hypotheses_results.jsonl":
        cls = "result row (append-only; an SC-2 annotation row, not an edit)" if figs or "D-RL-RULE-8" in t else "result row, other"
    elif figs:
        cls = "inherits a daily-frame figure"
    elif same_digits and not re.search(r"D-RL-RULE-8|RULE8|daily", t):
        cls = "same digits, different quantity (not inherited)"
    elif "D-RL-RULE-8" in t or "RULE8" in t:
        cls = "cites D-RL-RULE-8 without a figure"
    else:
        cls = "mentions a daily cell (check source)"
    return {**h, "text": t.strip()[:300], "figures": figs, "corrected": [CORRECTED[k] for k in figs], "class": cls}


def results_rows() -> list[dict]:
    """Result rows at origin whose id is D-RL-RULE-8 or whose metrics / note carry RULE8 daily cross-tabs."""
    out = []
    for i, ln in enumerate(C.origin_text("research/hypotheses_results.jsonl").splitlines(), 1):
        if "D-RL-RULE-8" in ln or '"h1_d"' in ln or '"h4_d"' in ln or re.search(r"11-16 ?%[^.]{0,80}daily|daily[^.]{0,80}11-16 ?%", ln):
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            m = r.get("metrics") or {}
            out.append({"line": i, "id": r.get("id"), "segment": r.get("segment"), "verdict": r.get("verdict"), "ts": r.get("ts"),
                        "programme": m.get("programme"), "uses_h1_d": '"h1_d"' in ln, "uses_h4_d": '"h4_d"' in ln,
                        "figures": [k for k in INHERITED if k in ln], "note": str(r.get("note", ""))[:300]})
    return out


def rulelive_outputs() -> list[dict]:
    d = C.ROOT / "data" / "research" / "rulelive"
    out = []
    for p in sorted(d.glob("*.json")):
        try:
            s = p.read_text(encoding="utf-8")
        except OSError:
            continue
        k = len(re.findall(r'"h1_d"|"h4_d"', s))
        if k:
            out.append({"file": f"data/research/rulelive/{p.name}", "h1_d_h4_d_keys": k})
    return out


def packets() -> list[dict]:
    out = []
    for d in sorted((C.ROOT / "data" / "sessions").iterdir()):
        if not (d.is_dir() and d.name >= "S20261229"):
            continue
        for n in ("PACKET.md", "cards.txt"):
            p = d / n
            if p.is_file():
                for i, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if re.search(r"R-PX-8|11-16 ?%|daily cell|daily R9", ln):
                        out.append({"session": d.name, "file": n, "line": i, "text": ln.strip()[:240], "figures": [k for k in INHERITED if k in ln]})
    return out


def main() -> dict:
    code = grep(CODE_PAT, ("src", "scripts"))
    texts = [classify(h) for h in grep(TEXT_PAT)]
    rows = results_rows()
    outs = rulelive_outputs()
    pk = packets()
    # distinct packet lines (the same rule line repeats every session)
    pk_lines = sorted({(x["file"], x["text"]) for x in pk})
    d_rl8 = json.loads((C.ROOT / "data" / "research" / "cryup" / "d_rl8.json").read_text(encoding="utf-8"))
    cls_counts: dict = {}
    for t in texts:
        cls_counts[t["class"]] = cls_counts.get(t["class"], 0) + 1
    out = {"code_calls": code, "rulelive_outputs": outs, "results_rows": rows, "texts": texts, "class_counts": cls_counts,
           "packet_hits": len(pk), "packet_sessions": len({x["session"] for x in pk}), "packet_distinct_lines": [{"file": a, "text": b} for a, b in pk_lines],
           "corrected_table": d_rl8["table"], "corrected_map": CORRECTED}
    C.save("d_rl1d_census.json", out)
    C.log("code", len(code), "texts", len(texts), cls_counts, "rows", len(rows), "packet hits", len(pk))
    return out


if __name__ == "__main__":
    main()
