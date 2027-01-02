"""D-NULLCAL-CENSUS: the ideation's naive rules on real-noise worlds in the premises of 2026-12-26 .. 2027-01-02 (origin's
premise reports, registry block comments and diary index): machine extraction of false-pass / false-contradiction rates,
rule family and replacement kind by fixed keywords (registered a5e4f67); ideation vs premise power text units.

    $G .venv/Scripts/python.exe -m ai_trader.research.dchk22.nullcal
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

from . import common as C

LO, HI = "2026-12-26", "2027-01-02"
RATE = re.compile(r"(?<![\w.])(\d{1,3}(?:\.\d+)?)\s?%")
SIZE = re.compile(r"\bsizes?\b[^.;|]{0,40}?\b(0\.\d{2,3})\b", re.I)
KEY = re.compile(r"false[- ]pass|false[- ]contradict|falsely|false[- ]kill|\bsizes?\b|\bfired\b|liberal|over-reject|miscalibrat|undercover|false positive", re.I)
NAIVE = re.compile(r"ideation|\bbare\b|naive|literal|as written|unamended|the card's|written rule|first (?:form|pass|calibration)", re.I)
AFTER = re.compile(r"\bregistered\b|\bcalibrated\b|sizes? after|after (?:the )?(?:fix|amendment|calibration)|replac", re.I)
FAMILIES = [  # first match wins (order fixed at registration)
    ("DM", re.compile(r"diebold|\bDM\b", re.I)),
    ("HAC", re.compile(r"\bHAC\b|newey|bartlett|\bNW\b", re.I)),
    ("label-swap / randomisation", re.compile(r"label[- ]swap|sign[- ]flip|randomi[sz]ation|permutation", re.I)),
    ("bootstrap", re.compile(r"bootstrap|\bCBB\b|\blb90\b|\bub90\b", re.I)),
    ("single-family null", re.compile(r"design null|pseudo[- ]event|placebo|shift[- ]only|single[- ]family|one family", re.I)),
    ("fixed line", re.compile(r"absolute line|fixed threshold|fixed[- ]k\b|fixed line", re.I)),
]
REPL = [
    ("most conservative across families", re.compile(r"most conservative|widest|across (?:the |all |three |four |two )?(?:null )?(?:families|structures)|max(?:imum)? over (?:the )?families|more conservative of", re.I)),
    ("surrogate worlds", re.compile(r"\bAAFT\b|phase[- ]random|surrogate|circular(?:ly)? shift", re.I)),
    ("design / placebo quantile lines", re.compile(r"design[- ]null (?:line|quantile|threshold|q\d)|placebo (?:line|quantile|worlds?)|\bq95\b|\bq05\b|\bq975\b|\bq025\b", re.I)),
    ("rank / world null", re.compile(r"rank[- ]world|world null|rank worlds", re.I)),
    ("studentized / calibrated multipliers", re.compile(r"studenti[sz]ed|calibrated multiplier", re.I)),
    ("widened lines", re.compile(r"\bwiden", re.I)),
    ("Monte Carlo lines", re.compile(r"monte carlo", re.I)),
]
POWER = re.compile(r"ideation[^|]{0,200}power|power[^|]{0,200}ideation", re.I)


def units(text: str) -> list[str]:
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith("|"):
            out.append(ln)
            continue
        for s in re.split(r"(?<=[.;])\s+(?=[A-Z(*])", ln):
            if s.strip():
                out.append(s.strip())
    return out


def family(u: str) -> str:
    for name, rx in FAMILIES:
        if rx.search(u):
            return name
    return "other"


def rates(u: str) -> list[float]:
    r = [float(x) for x in RATE.findall(u) if float(x) <= 100]
    r += [100 * float(x) for x in SIZE.findall(u)]
    return r


def sources() -> list[dict]:
    src = []
    names = C.git("ls-tree", "--name-only", "origin/main", "research/reports/").split()
    for n in names:
        m = re.search(r"/([a-z0-9]+)_premise(?:_[a-z0-9]+)?_(\d{4}-\d\d-\d\d)\.md$", n)
        if m and LO <= m.group(2) <= HI:
            src.append({"prog": m.group(1).upper(), "kind": "premise report", "file": n, "text": C.origin_text(n)})
    reg = C.origin_text("research/hypotheses.yaml").splitlines()
    i = 0
    while i < len(reg):
        m = re.match(r"  # Block (\S+?)[ (].*?registered (\d{4}-\d\d-\d\d)", reg[i])
        if m and LO <= m.group(2) <= HI:
            j, buf = i, []
            while j < len(reg) and reg[j].startswith("  #"):
                buf.append(reg[j][3:])
                j += 1
            src.append({"prog": m.group(1).upper().rstrip(":,;"), "kind": "registry block", "file": f"research/hypotheses.yaml:{i + 1}", "text": "\n".join(buf)})
            i = j
        else:
            i += 1
    for ln in C.origin_text("research/diary/index.jsonl").splitlines():
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if LO <= r.get("ts", "")[:10] <= HI and r.get("kind") in ("test", "mistake", "observation", "result"):
            tag = (r.get("tags") or ["?"])[0].upper()
            src.append({"prog": tag, "kind": f"diary {r['kind']}", "file": f"research/diary/index.jsonl@{r['ts'][:19]}", "text": r["title"] + ". " + r["body"]})
    return src


def extract(src: list[dict]) -> list[dict]:
    rows = []
    for s in src:
        for u in units(s["text"]):
            if not KEY.search(u):
                continue
            rs = rates(u)
            if not rs:
                continue
            role = "naive" if NAIVE.search(u) else ("after" if AFTER.search(u) else "unlabelled")
            kind = ("contradiction" if re.search(r"contradict|false[- ]kill", u, re.I) else "") + ("+" if re.search(r"contradict|false[- ]kill", u, re.I) and re.search(r"false[- ]pass|falsely pass", u, re.I) else "")
            kind = kind + ("pass" if re.search(r"false[- ]pass|falsely pass|passes", u, re.I) else "")
            rows.append({"prog": s["prog"], "source": s["kind"], "file": s["file"], "family": family(u), "role": role, "kind": kind or "size",
                         "rates_pct": rs, "max_pct": max(rs), "unit": u[:600]})
    return rows


def replacements(src: list[dict]) -> dict[str, list[str]]:
    by = defaultdict(set)
    for s in src:
        t = s["text"]
        for name, rx in REPL:
            if rx.search(t):
                by[s["prog"]].add(name)
    return {k: sorted(v) for k, v in by.items()}


def power_units(src: list[dict]) -> list[dict]:
    out = []
    for s in src:
        for u in units(s["text"]):
            if POWER.search(u) and re.search(r"\b0\.\d+", u):
                out.append({"prog": s["prog"], "file": s["file"], "numbers": re.findall(r"\b0\.\d+", u)[:8], "unit": u[:500]})
    return out


def main() -> dict:
    src = sources()
    rows = extract(src)
    rep = replacements([s for s in src if s["kind"] in ("premise report", "registry block")])
    naive = [r for r in rows if r["role"] == "naive" and r["max_pct"] > 5.0]
    per_prog = {}
    for r in naive:
        p = per_prog.setdefault(r["prog"], {"families": Counter(), "max_false_pass_pct": None, "max_false_contra_pct": None, "max_any_pct": 0.0, "units": 0, "files": set()})
        p["families"][r["family"]] += 1
        p["units"] += 1
        p["files"].add(r["file"].split("@")[0].split(":")[0])
        p["max_any_pct"] = max(p["max_any_pct"], r["max_pct"])
        if "pass" in r["kind"]:
            p["max_false_pass_pct"] = max(p["max_false_pass_pct"] or 0, r["max_pct"])
        if "contradiction" in r["kind"]:
            p["max_false_contra_pct"] = max(p["max_false_contra_pct"] or 0, r["max_pct"])
    for k, p in per_prog.items():
        p["replacement"] = rep.get(k, [])
        p["files"] = sorted(p["files"])
        p["families"] = dict(p["families"])
    fam = {}
    for name in [f for f, _ in FAMILIES] + ["other"]:
        rs = [r for r in naive if r["family"] == name]
        if not rs:
            continue
        progs = sorted({r["prog"] for r in rs})
        mx = sorted(r["max_pct"] for r in rs)
        repl = Counter(x for p in progs for x in rep.get(p, []))
        fam[name] = {"programmes": progs, "n_programmes": len(progs), "n_units": len(rs), "false_rate_min_pct": mx[0], "false_rate_median_pct": mx[len(mx) // 2],
                     "false_rate_max_pct": mx[-1], "replacement_kinds": dict(repl.most_common())}
    progs_in_window = sorted({s["prog"] for s in src if s["kind"] == "premise report"})
    out = {"window": [LO, HI], "n_sources": Counter(s["kind"].split()[0] for s in src), "premise_reports": [s["file"] for s in src if s["kind"] == "premise report"],
           "programmes_with_premise": progs_in_window, "n_units": len(rows), "n_naive_units_gt5": len(naive), "role_counts": Counter(r["role"] for r in rows),
           "family_table": fam, "per_programme": per_prog, "programmes_with_naive_gt5": sorted(per_prog),
           "premise_programmes_without_naive_gt5": [p for p in progs_in_window if p not in per_prog],
           "replacement_by_programme": rep, "power_units": power_units(src), "units": rows}
    C.save("d_nullcal_census.json", out)
    C.log("sources", dict(out["n_sources"]), "units", len(rows), "naive>5%", len(naive), "programmes", len(per_prog), "of premise progs", len(progs_in_window))
    for k, v in fam.items():
        C.log(f"{k:28s}", v["n_programmes"], "progs", v["n_units"], "units", f"{v['false_rate_min_pct']:.1f}-{v['false_rate_max_pct']:.1f} (med {v['false_rate_median_pct']:.1f})", v["replacement_kinds"])
    return out


if __name__ == "__main__":
    main()
