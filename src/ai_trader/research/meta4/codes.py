"""META4's frozen codebook (fixed in the premise commit, before any META4 statistic on outcomes).

The analyst had read the programme reports, the commit messages and research/PIPELINE.md before writing this file, so
the analyst knows the programme-level outcomes. Every code below is therefore either mechanical (ideation CSV fields,
registered priors, id prefixes, title labels, regexes) or a hand code taken from a premise report's design section
(PREMISE_CHANGED, PREMISE_POWER). Hand codes are graded exploratory in the report.

CLAIM KIND (charter v3 / META3 section 3), first rule that applies:
  1. registered prior <= 0.021            -> incremental ('X improves the forecast of Y beyond Y's own history', cap 0.02)
  2. a title label (TITLE_KIND)           -> that kind (the registration's own label)
  3. the ideation CSV 'kind' (KIND_TEXT)  -> normalised kind (written by the ideation round before any test)
  4. 'Arm of X' / 'Secondary: X' titles   -> the kind of the parent id X
  5. the id prefix (PREFIX_KIND)          -> kind
"""

from __future__ import annotations

import re

# ideation rounds since META3 (file stem -> round number); the CSV is research/ideation/<stem>_candidates_top20.csv
IDEATION = {"2026-12-29d": 4, "2026-12-29e": 5, "2026-12-29f": 6, "2026-12-29g": 7, "2026-12-29h": 8, "2026-12-29i": 9,
            "2026-12-29j": 10, "2026-12-29k": 11, "2026-12-30a": 12, "2026-12-30b": 13, "2026-12-30c": 14}

KINDS = ("audit", "replication", "trait", "mechanical", "own_structural", "monetisation", "post_hoc", "event",
         "incremental", "other")

# META3 / charter v3 caps (PIPELINE header, adopted 2026-12-29). own_structural: 0.10, or 0.20 with HO power >= 0.5
# stated (cap_of uses 0.20 when the registered prior is above 0.10).
CAP = {"audit": 0.30, "replication": 0.20, "trait": 0.15, "mechanical": 0.10, "own_structural": 0.10,
       "monetisation": 0.03, "post_hoc": 0.03, "event": 0.03, "incremental": 0.02, "other": 0.10}

# cap order used by H-META4-5 (the META3 ranking of kinds by expected survival)
CAP_RANK = {"audit": 0.30, "replication": 0.20, "trait": 0.15, "mechanical": 0.10, "own_structural": 0.10,
            "monetisation": 0.03, "post_hoc": 0.03, "event": 0.03, "incremental": 0.02, "other": 0.10}


def cap_of(kind: str, prior: float | None) -> float:
    if kind == "own_structural" and prior is not None and prior > 0.10 + 1e-9:
        return 0.20
    return CAP[kind]


TITLE_KIND = [
    (re.compile(r"post hoc re-test", re.I), "post_hoc"),
    (re.compile(r"^\s*(primary[: ]+)?monetisation", re.I), "monetisation"),
    (re.compile(r"own[- ]structural|own-history structural", re.I), "own_structural"),
    (re.compile(r"mechanical audit", re.I), "mechanical"),
]

KIND_TEXT = [
    (re.compile(r"post hoc re-test", re.I), "post_hoc"),
    (re.compile(r"own structural|structural", re.I), "own_structural"),
    (re.compile(r"monetis", re.I), "monetisation"),
    (re.compile(r"replication", re.I), "replication"),
    (re.compile(r"trait", re.I), "trait"),
    (re.compile(r"mechanical", re.I), "mechanical"),
    (re.compile(r"audit", re.I), "audit"),
    (re.compile(r"event", re.I), "event"),
    (re.compile(r"beyond|incremental|conditioner", re.I), "incremental"),
]

RX_PARENT = re.compile(r"(?:\b[Aa]rm of|^Secondary:)\s+((?:H-)?[A-Z][A-Z0-9]*(?:-[A-Za-z0-9]+)+)")

PREFIX_KIND = [
    (re.compile(r"^(H-AUD|AUD|MRA|RL)-"), "audit"),
    (re.compile(r"^(H-REP|REP|OLD)-"), "replication"),
    (re.compile(r"^(H-TRT|TRT|COST)-"), "trait"),
    (re.compile(r"^(H-MEC|MEC|H-MIN)-"), "mechanical"),
    (re.compile(r"^OSA-"), "own_structural"),
    (re.compile(r"^MON-"), "monetisation"),
    (re.compile(r"^H-L2-"), "post_hoc"),
]


def kind_text(s: str | None) -> str | None:
    if not s:
        return None
    for rx, k in KIND_TEXT:
        if rx.search(s):
            return k
    return None


def prefix_kind(hid: str) -> str:
    for rx, k in PREFIX_KIND:
        if rx.match(hid):
            return k
    return "other"


def code_kind(hid: str, entry: dict, ideation_kind: str | None, kinds_so_far: dict[str, str]) -> tuple[str, str]:
    """(kind, rule) by the module docstring's order. kinds_so_far holds already-coded ids (parents precede arms)."""
    prior = entry.get("prior")
    if isinstance(prior, (int, float)) and prior <= 0.021:
        return "incremental", "prior<=0.02"
    title = str(entry.get("title", ""))[:120]
    for rx, k in TITLE_KIND:
        if rx.search(title):
            return k, "title"
    k = kind_text(ideation_kind)
    if k:
        return k, "ideation"
    m = RX_PARENT.search(title)
    if m:
        p = m.group(1)
        for cand in (p, "H-" + p, p[2:] if p.startswith("H-") else None):
            if cand and cand in kinds_so_far:
                return kinds_so_far[cand], f"parent {cand}"
    return prefix_kind(hid), "prefix"


def judged_power_min(s: str | None) -> float | None:
    """The ideation CSV 'judged_power' as one number: the smallest value in [0, 1] it states ('0.9 IS / 0.6 HO' -> 0.6)."""
    if not s:
        return None
    xs = [float(x) for x in re.findall(r"\d*\.\d+|\d+", str(s))]
    xs = [x for x in xs if 0.0 <= x <= 1.0]
    return min(xs) if xs else None


# ---------------------------------------------------------------- premise step: did it change the registered design?
# 1 = the premise report (or the registration's premise text) states at least one material change to the registered
# design relative to the ideation: statistic, universe / units, split or halves, controls, thresholds or verdict rule,
# or an id voided / added because of premise facts. 0 = none (implementation details, a corrected power figure, IP-1
# later reads or a prior change alone do not count). None = no premise step (registered before or outside PS-1).
PREMISE_CHANGED: dict[str, tuple[int | None, str]] = {
    "MICRO": (None, "registered before charter v3 (IDEATION-3); no premise step"),
    "READAUD": (None, "registered without a premise step (a90031d)"),
    "GATEAUD": (1, "re-specified on 1h bars (worst-case ordering)"),
    "COSTAUD": (0, "comparators and counts only"),
    "REPL": (1, "REP-RV4-XV re-specified (the ideation's Bybit source holds BTC only)"),
    "COSTTRT": (0, "counts and power only"),
    "REPL-2": (0, "counts and power only"),
    "DESKAUD-2": (0, "power better than the ideation's guess; design kept"),
    "RISKTRT": (0, "counts and published SEs only"),
    "REPL-2b": (0, "counts only"),
    "COSTREP": (0, "spot tick rule stated; design kept"),
    "MODELRISK": (1, "'What changes in the registration': the ideation's median-zero premise was wrong"),
    "XVREP": (1, "REP-FREAD-TF void by its own rule; re-specification checked"),
    "D3X": (0, "pilot and power only"),
    "RULELIVE": (1, "section 6, what the premise changes before registration"),
    "SIGREP": (1, "pilot peak at 00 UTC; ETH 2017-2020 arm replaces BTC"),
    "OLDREAD": (1, "section 6, what the premise changes before registration"),
    "STOPTAPE": (1, "the ideation's mid count was wrong; sample restated"),
    "MARKSTOP": (0, "counts and judged power only"),
    "PKTAUD": (1, "AUD-PAPERSLIP added beside the noise-dominated AUD-PAPERFILL"),
    "LIQGATE": (1, "deviations section: dedup of prints, day clusters, H- ids, later reads"),
    "LIQMAP": (1, "LQ3-DECAY parts re-cut; NET gets a materiality margin"),
    "LIQCOST": (0, "placebo SDs only"),
    "XVTF": (1, "MEC-XT-LEAD void; XT pilot bars replace xt/live"),
    "SENTAUD": (1, "AUD-SENT-CLOCK and AUD-TONE-LLM re-specified"),
    "INFRAUD": (1, "primary universe = the 37 configured liquid symbols, not 82"),
    "TFRISK": (1, "section 6; clustered rate ratio replaces the ideation's Poisson GLM"),
    "V1CCOST": (0, "counts and power only"),
    "SIGAUD": (0, "AUD-SIG-YOUNG re-priced to 0.02 (prior only)"),
    "MICROREP": (1, "mid-tier gate re-specified from counts"),
    "TFREP": (1, "section 3, what the premise changes; REP-AS1-TF-L dropped"),
    "D2GATE": (0, "lean reader replaces read_klines (implementation); power corrected"),
    "LQFOLLOW": (0, "approximate power only"),
    "XVBASIS": (1, "'What changes in the registration': relative leg replaces the ideation's absolute leg"),
    "EXECCOST": (0, "adverse-fill share restated; IP-1 later reads only"),
    "COSTSESS": (1, "mistakes and deviations section"),
    "SESSIG": (1, "deviation disclosed"),
    "TRENDCOST": (1, "AUD-LATCOST bound restated in R after placebo powers"),
    "XVLEG": (1, "'What changes in the registration because of this premise'"),
    "AUDIT3": (1, "contradiction rules set (AUD-XSV4-Q90 bracket as a label; MEC-TFSTOPSLIP-SESS)"),
    "SWEEP": (1, "deviations and fixes section"),
    "TFTRAIT": (1, "commodity / FX arms void; part split from counts; pooled holdout rule"),
    "TRENDHS": (0, "reproductions and pilot power only"),
    "DBTFUND": (1, "F1-lite funding-only (no Deribit OI in the lake)"),
    "CRYTRAIT": (1, "spec A arm void; floors from counts"),
    "FUTPANEL": (0, "the ideation's 19 spreads unchanged; IP-1 later reads only"),
    "TFLATE": (1, "harsher two-way cluster bound than the ideation's"),
    "STRESSCORR": (0, "the ideation pilot reproduced exactly; design kept"),
    "VOVREP": (1, "units and halves restated (the ideation's 100-150 units and 2021-23 halves)"),
    "FUNDDECAY": (1, "decisions fixed here; the ideation's objective became an arm"),
    "CRYSESS": (1, "SIGAUD's halves replace the ideation's; other-hour |z| control added; the ideation's controls an arm"),
}

# ---------------------------------------------------------------- premise-stated power of each programme primary
# The binding (smallest) segment or part power the premise report or registration states for the primary at its
# pre-stated / plausible effect, at the premise's central assumption; a stated range -> its midpoint; None = not stated
# as a number. Read from the premise reports' power sections (research/reports/<prog>_premise_*.md) and the
# registration blocks. The ideation side is judged_power_min of the round's CSV (IDEATION-4 has no judged power).
PREMISE_POWER: dict[str, tuple[float | None, str]] = {
    "H-TRT-TAKSLIP": (0.84, "costtrt premise (e): n 60, true rho 0.6"),
    "H-REP-D3SE-BN": (0.861, "repl2 premise: HO R_el rule, deff 3.0 (0.573 at 7.9)"),
    "H-TRT-JMP2": (None, "risktrt premise: counts and published SEs, no number"),
    "H-AUD-SECT": (0.5, "deskaud2 premise (e): HO power at a true Delta 0.10 about 0.5"),
    "H-MEC-C1M": (0.98, "costrep premise (e): about 0.98 at a true rho 0.93"),
    "MRA-SIG-2": (None, "modelrisk premise: HO power at a true bias 0.15 'below 0.5' (no number)"),
    "H-REP-D3PX-BN": (1.0, "d3x premise: HO R_el power 1.00 (deff 3.0), 0.998 (7.9)"),
    "RL-RB1-1H": (0.18, "rulelive premise: HO 0.18 at -0.10 R"),
    "AUD-HOD-4H": (0.2, "sigrep premise: HO about 0.2 at a true spread 0.12"),
    "AUD-WKM": (0.15, "oldread premise: HO about 0.15 at B 0.23"),
    "AUD-STOPB-MID": (0.2, "stoptape premise: about 0.2 overall (0.78 Dec x 0.25 Nov)"),
    "AUD-TRIG-NET": (None, "markstop premise: no number"),
    "AUD-ER-MEAS": (0.9, "pktaud registration: TOST power above 0.9 in both segments"),
    "H-REP-WS05-10-NP": (0.89, "liqgate premise: RR 2.0, Part A 0.89 (deff 3.0) / 0.55 (7.9); Part B 1.00 / 0.89"),
    "H-AUD-LQMAP-CAL": (1.0, "liqmap registration: power near 1 for any overstatement beyond about 6x"),
    "MEC-LQ-STOPSLIP": (None, "liqcost premise: placebo SDs only"),
    "REP-WICK-TF-X": (0.2, "xvtf premise: about 0.2 at the pre-stated 0.70 share (0.5 at 0.75)"),
    "H-AUD-SENT-CLOCK": (0.14, "sentaud premise: TOST power at d 0, Part A 0.14 / Part B 0.44"),
    "MEC-COL-STALL": (0.426, "infraud premise: Part A 0.426 at design effect 10 (the stated failing check)"),
    "AUD-SIG-TFSESS": (0.96, "tfrisk premise: 0.96 IS / 1.00 HO at a true ratio 1.5"),
    "AUD-ER-FUND": (0.82, "v1ccost premise: IS 0.82 / HO 0.97 at 0.03 R"),
    "TRT-SIGBIAS": (0.98, "sigaud premise: 0.98 IS / 0.99 HO at a true partial 0.3"),
    "REP-AS1-SPOT": (1.0, "microrep premise: spot, P(point >= 0.2) at 0.3 bp about 1"),
    "REP-AS1-TF": (0.999, "tfrep premise: 0.999 / 1.00 at 0.1 bp"),
    "AUD-D2-TAIL": (0.085, "d2gate registration: HO power 0.07-0.10"),
    "AUD-LQMAP-MMR": (0.46, "lqfollow premise: Part A 0.46 / Part B 0.75 at Delta 0.20"),
    "MEC-RV4-LEG": (0.99, "xvbasis premise: relative leg 0.99 / 1.00 at 2.5 bp"),
    "MEC-AS1-PEGFILL": (0.15, "execcost premise: Part A 0.15 / Part B 0.31 at D -0.3"),
    "COST-SESS": (0.93, "costsess premise: joint 0.93 at rho 0.7 (IP-1 line)"),
    "AUD-TFSTOP-HIT": (0.99, "sessig premise: > 0.99 / 1.00 at 5 pp"),
    "AUD-LATCOST": (0.99, "trendcost premise: HO 0.99 at the 0.02 R bound"),
    "REP-RV4-LEG-3S": (None, "xvleg premise: 0.95 at 1.5 bp but 0.25 at the 1.0 bp bar (no single pre-stated effect)"),
    "AUD-XSV4-Q90": (0.63, "audit3 registration: two-part power 0.63 at e 0.06"),
    "TRT-SWEEP-SHARE": (0.67, "sweep premise: joint 0.67"),
    "REP-TAILX-TF": (0.24, "tftrait premise: pooled HO 0.24 at the crypto gain"),
    "TRT-V11-MKT": (0.185, "trendhs registration: HO power 0.07-0.30"),
    "REP-FCAP-DBT": (0.275, "dbtfund registration: HO 0.23-0.32 at the pre-stated effect"),
    "TRT-WKND-COIN": (None, "crytrait premise: 'both HO powers are below 0.5' (no number for the HO)"),
    "OSA-FUTRV-AR": (0.465, "futpanel registration: HO 0.15-0.78"),
    "TRT-TFPREMKT": (0.99, "tflate registration: HO 0.99 at the ideation's effect"),
    "OSA-CORR-STRESS": (0.90, "stresscorr registration: HO 0.90 (mean clause, gain 0.05)"),
    "REP-VOV-ALLPERP": (None, "vovrep registration: HO 'about 0' (truncated in text; no number)"),
    "OSA-FPHI-REFIT": (0.53, "funddecay registration: stated HO power 0.53"),
    "TRT-USOPEN-CRY": (0.11, "crysess registration: 0.62 IS / 0.11 HO"),
}

# ---------------------------------------------------------------- earlier meta-studies' base rates (strict)
BASE_RATES = {
    "META S_old (frozen rule, 2026-12-26)": (104, 988),
    "META2 S_new (frozen rule, 2026-12-27)": (10, 180),
    "META3 all tested (META3 rule, 2026-12-29)": (7, 109),
    "META3 all tested, audited": (5, 109),
}
# META3 section 3 counts by kind (rule / n), mapped to META4 kinds for the Beta update of the caps
META3_KIND = {"audit": (1, 1), "replication": (1, 1), "trait": (1, 4), "mechanical": (3, 16), "own_structural": (0, 6),
              "incremental": (0, 55), "event": (0, 9), "monetisation": (0, 3), "post_hoc": (0, 1)}
META_PERSIST = {"persistent": 0.176, "near_martingale": 0.051}  # META H-META-2 rates
BETA_M = 10  # pseudo-observations at the old cap in the proposed-cap rule (D-META4-R)
CAP_MAX = 0.50

# ---------------------------------------------------------------- process errors (diary 'mistake' entries)
MISTAKE_TYPES = [
    ("git", re.compile(r"\bgit\b|\bcommit|\bpush|rebase|temporary index|\brace\b|revert|origin/main|gitguard|read-tree|commit-tree", re.I)),
    ("governor_caps", re.compile(r"governor|--mb\b|\bRAM\b|memory|\bOOM\b|MemoryError|peak \d+ ?MB|\bMB cap|killed", re.I)),
    ("power", re.compile(r"\bpower\b|\bMDE\b|underpowered|design effect|reliabilit", re.I)),
    ("data_assumption", re.compile(r"ideation'?s? (count|counts|halves|assum|expect|said|guess|universe|window|data)|calendar upper bound|data (gap|assumption)|not in the lake|known_ts|timestamp|stale|coverage|not prints|listing|delist|missing|truncat", re.I)),
    ("scope", re.compile(r"\bscope\b|universe|overlap|duplicate|already (registered|tested|run)|population|out of window|outside the window", re.I)),
    ("code_bug", re.compile(r"\bbug\b|typo|precedence|wrong sign|off-by-one|crash|exception|caught in review|fixed in review|\bNaN\b|division", re.I)),
    ("record", re.compile(r"verdict|re-?record|correction|result row|tier3a|segment label|registry", re.I)),
    ("prior_kind", re.compile(r"\bprior\b|\bcap\b|\bkind\b", re.I)),
]
RX_TOUCH = re.compile(r"verdict (changed|would (have )?change|flipped|was wrong|moved)|changed the verdict|wrong verdict|"
                      r"re-?recorded|correction row|affect(s|ed)? the verdict|touch(ed|es) (a|the) verdict|"
                      r"verdict (is|was) (re-?read|corrected|void)", re.I)
RX_NOTOUCH = re.compile(r"(no|not|never|nothing) (verdict|result)s? (changed|affected|touched|moved)|"
                        r"did not (change|touch|affect|move) (a|the|any) (verdict|result)|no verdict (moved|changed)|"
                        r"verdicts? (are|is|were|was) unaffected|does not (change|affect|touch) (a|the|any) verdict", re.I)

# ---------------------------------------------------------------- desk impact tiers (D-META4-11)
DESK_TIERS = [
    ("A safety / hard limits", re.compile(r"liquidat\w* (price|check)|margin mode|kill|hard limit|risk limit|loss limit|watchdog", re.I)),
    ("B live number", re.compile(r"sigma|funding|cost|slip|phi|stop|budget|threshold|band|\bcap\b|gate|size|\bR\b|multiplier|decay|correlation", re.I)),
    ("C label / display", re.compile(r"label|display|card|print|read-?out|text|wording", re.I)),
]
