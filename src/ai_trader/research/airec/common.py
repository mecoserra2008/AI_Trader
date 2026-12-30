"""AIREC shared pieces (IDEATION-17 2026-12-30f programme 6, charter v4): constants, guarded writes, the frozen tokenizer and
normalisation of numbers, the packet number set, the citation matcher with its chance-match generator, the state-mention
extractor with its frozen vocabulary, the engine-block categories, the session-cluster bootstrap and the verdict rule.

Ids: D-AIREC-P (premise), AUD-AI-CITE-F (programme primary, forward), AUD-AI-STATE-F (forward), D-AI-BLOCK-F (forward exact
check), D-AIREC-COUNT and D-DESK-V0CELL (exact checks, descriptive now).

PRINCIPLE 1. The LLM decision layer is never backtested. These are forward audits of the decision record's integrity (are the
numbers and named states in Claude's reasons the packet's?), never of its outcomes. The reason readers in this module
(`session_reasons`) refuse any session whose as_of is before START (2027-01-01 00:00 UTC): no 2026 reason is parsed or
scored, by the premise or by anything else. The premise works on SYNTHETIC reasons composed from real packets (packets are
deterministic tool output, not LLM text).

Read-only inputs: data/sessions/<id>/ (session.json, PACKET.md, cards.txt, candidates.json, decision.json), data/exec/
paper_book (counts only), research/desk/<date>/<slot>/ (D-DESK-V0CELL) and the lake through desk.snapshot.lake_bars_1h.
Outputs go to data/research/airec/ (guarded). Nothing is downloaded, deleted, started or stopped; the agent / decision code,
the packet, config/, crates/, the lake, desk code and desk loops are imported at most.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "airec"
CAP = OUT / "append"
SESSIONS = ROOT / "data" / "sessions"
BOOK = ROOT / "data" / "exec" / "paper_book"
DESK = ROOT / "research" / "desk"
VERSION = "airec.v1"
PROGRAMME = "AIREC"
SEED = 20261917
N_BOOT = 2000
K_CHANCE = 20                       # chance draws per token / mention

# ---- forward window and read rules (fixed before any 2027 session exists)
START = datetime(2027, 1, 1, tzinfo=UTC)          # first eligible session as_of (registration before 2026-12-30 20:30 UTC)
READ_DATE = datetime(2027, 2, 15, tzinfo=UTC)     # read on or after this date ...
MIN_SESSIONS = 180                                # ... and once 180 eligible sessions exist
BACKSTOP = datetime(2027, 4, 30, tzinfo=UTC)      # if 180 are not reached by then: read with >= BACKSTOP_MIN, else data-failed
BACKSTOP_MIN = 60
STATE_MIN_MENTIONS, STATE_MIN_SESSIONS = 120, 30  # AUD-AI-STATE-F: fewer scorable mentions / sessions -> inconclusive, run false (premise c)
PASS_PT, PASS_LB = 0.95, 0.90

FAMILY = {"D-AIREC-P": "data_quality", "AUD-AI-CITE-F": "ai_decision", "AUD-AI-STATE-F": "ai_decision", "D-AI-BLOCK-F": "ai_decision",
          "D-AIREC-COUNT": "ai_decision", "D-DESK-V0CELL": "DESKAUD"}


# ============================================================================ io
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/airec" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/airec/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, datetime):
        return x.isoformat()
    return x


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def src_sha(fn) -> str:
    return hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()


def file_sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gate() -> dict:
    """RB-1: refuse to run before premise.json exists with every check passed."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("AIREC: premise.json missing (run the premise step D-AIREC-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        bad = [k for k, v in pr.get("checks", {}).items() if not v]
        raise SystemExit(f"AIREC: premise checks did not pass (RB-1): {bad}")
    return pr


def utc(s: str) -> datetime:
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(UTC)


# ============================================================================ tokenizer and normalisation (frozen)
_NUM = re.compile(
    r"(?<![A-Za-z0-9_.:σ])"                       # not glued to an identifier (R5, WS16, q90, v0.1), a decimal or a time
    r"(?P<sign>[+\-−])?"
    r"(?P<dollar>\$)?"
    r"(?P<int>\d{1,3}(?:,\d{3})+(?!\d)|\d+)"
    r"(?:\.(?P<dec>\d+))?"
    r"(?P<suf>[kKMB](?![A-Za-z0-9_]))?"
    r"(?:[  ]?(?P<unit>%|bps(?![A-Za-z0-9_])|bp(?![A-Za-z0-9_])|σ|sigma(?![A-Za-z0-9_])|sd(?![A-Za-z0-9_])"
    r"|R(?![A-Za-z0-9_\-/])(?!:R)|x(?![A-Za-z0-9_])|×))?"
)
SUFFIX = {None: 1.0, "k": 1e3, "K": 1e3, "M": 1e6, "B": 1e9}
UNIT = {"%": "%", "bps": "bp", "bp": "bp", "σ": "sigma", "sigma": "sigma", "sd": "sigma", "R": "R", "x": "x", "×": "x"}
SCALES = {"%": (1.0, 100.0, 0.01), "bp": (1.0, 1e4, 100.0)}   # % vs fraction, bp vs fraction / percent; every other unit: (1,)


def tokenize(text: str, keep_bare_int: bool = False) -> list[dict]:
    """Numeric tokens of a text. A token: sign (explicit or None), absolute value (suffix applied), shown decimals, unit,
    suffix multiplier and the span. Dropped: numbers glued to a letter / digit / '_' after them without a recognised unit
    (4h, 30d, 1000PEPEUSDT), numbers glued to an identifier before them (R5, WS16, H-AI1's '1', v0.1), and, unless
    keep_bare_int, bare integers (no sign, unit, suffix, '$', decimals or thousands commas: counts, ids, years)."""
    out = []
    for m in _NUM.finditer(text or ""):
        g = m.groupdict()
        core_end = m.end("suf") if g["suf"] else (m.end("dec") if g["dec"] is not None else m.end("int"))
        nxt = text[core_end:core_end + 1]
        if g["unit"] is None and nxt and (nxt.isalnum() or nxt == "_"):
            continue
        if g["unit"] is None and nxt == "." and text[core_end + 1:core_end + 2].isdigit():
            continue
        comma = "," in g["int"]
        bare = not (g["sign"] or g["dollar"] or g["dec"] is not None or comma or g["suf"] or g["unit"])
        if bare and not keep_bare_int:
            continue
        mult = SUFFIX[g["suf"]]
        dec = len(g["dec"]) if g["dec"] is not None else 0
        val = float(g["int"].replace(",", "") + ("." + g["dec"] if g["dec"] is not None else "")) * mult
        sign = None if not g["sign"] else (1 if g["sign"] == "+" else -1)
        sep = text[core_end:m.start("unit")] if g["unit"] else ""
        out.append({"value": val, "sign": sign, "dec": dec, "unit": UNIT.get(g["unit"]) if g["unit"] else None, "mult": mult,
                    "span": (m.start(), m.end()), "text": m.group(0), "dollar": bool(g["dollar"]), "comma": comma, "suf": g["suf"] or "",
                    "unit_text": g["unit"] or "", "sep": sep, "sign_text": g["sign"] or ""})
    return out


def render(k: dict, value: float | None = None, dec: int | None = None, sign_text: str | None = None, suf: str | None = None,
           unit_text: str | None = None) -> str:
    """Surface text of a token (optionally with another absolute value / precision / sign / suffix / unit)."""
    v = abs(k["value"] if value is None else value)
    d = k["dec"] if dec is None else dec
    sf = k["suf"] if suf is None else suf
    mult = SUFFIX[sf or None]
    core = f"{v / mult:,.{d}f}" if k.get("comma") else f"{v / mult:.{d}f}"
    u = k["unit_text"] if unit_text is None else unit_text
    return (k["sign_text"] if sign_text is None else sign_text) + ("$" if k["dollar"] else "") + core + sf + (k["sep"] + u if u else "")


def json_numbers(x, out: list | None = None) -> list[float]:
    """Every numeric leaf of a JSON document (bools excluded), signed, full precision."""
    out = [] if out is None else out
    if isinstance(x, bool) or x is None:
        return out
    if isinstance(x, (int, float)):
        if math.isfinite(float(x)):
            out.append(float(x))
    elif isinstance(x, dict):
        for v in x.values():
            json_numbers(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            json_numbers(v, out)
    return out


class PacketNumbers:
    """The session's packet number set: every number printed in PACKET.md and cards.txt (bare integers included; the
    same glue rules as the reason tokenizer) and every numeric leaf of candidates.json. Stored as sorted absolute values
    (sign-insensitive match, the decisive form) and sorted signed values (sign-strict arm; unsigned text numbers are +)."""

    def __init__(self, texts: list[str], docs: list):
        vals = []
        for t in texts:
            for k in tokenize(t, keep_bare_int=True):
                vals.append(k["value"] * (k["sign"] or 1))
        for d in docs:
            vals.extend(json_numbers(d))
        v = np.asarray(vals, dtype=float)
        self.n = int(v.size)
        self.abs = np.sort(np.abs(v))
        self.signed = np.sort(v)

    def _hit(self, arr: np.ndarray, lo: float, hi: float) -> bool:
        i = np.searchsorted(arr, lo, side="left")
        return bool(i < arr.size and arr[i] <= hi)

    def match(self, value: float, dec: int, unit: str | None, mult: float = 1.0, sign: int | None = None, strict: bool = False) -> bool:
        """Registered normalisation: the token matches iff some packet number p, rescaled by a unit factor s (1 always;
        % <-> fraction x100 / x0.01; bp <-> fraction x1e4, bp <-> percent x100), rounds to the token at the token's shown
        precision: |token - s p| <= 0.5 x 10^-dec (in suffix units). Sign-insensitive; strict=True (arm) also needs the
        sign when the token carries an explicit one."""
        tol = 0.5 * 10.0 ** (-dec) * mult * (1 + 1e-9) + 1e-12
        t = abs(float(value))
        for s in SCALES.get(unit, (1.0,)):
            if strict and sign is not None:
                c = sign * t
                if self._hit(self.signed, (c - tol) / s, (c + tol) / s):
                    return True
            elif self._hit(self.abs, (t - tol) / s, (t + tol) / s):
                return True
        return False

    def match_tok(self, k: dict, strict: bool = False) -> bool:
        return self.match(k["value"], k["dec"], k["unit"], k["mult"], k["sign"], strict)


def fmt_abs(v: float, dec: int, mult: float) -> str:
    return f"{abs(v) / mult:.{dec}f}"


def chance_draws(k: dict, rng: np.random.Generator, n: int = K_CHANCE) -> list[float]:
    """Random numbers in the token's format (PS-1(d) chance generator, frozen): value x exp(U(-ln 2, ln 2)), at least 5 %
    away from the token, shown at the token's precision and suffix, not equal to the token's shown value and not zero."""
    out = []
    orig = fmt_abs(k["value"], k["dec"], k["mult"])
    tries = 0
    while len(out) < n and tries < 50 * n:
        tries += 1
        f = math.exp(rng.uniform(-math.log(2), math.log(2)))
        if abs(math.log(f)) < math.log(1.05):
            continue
        s = fmt_abs(k["value"] * f, k["dec"], k["mult"])
        if s == orig or float(s) == 0.0:
            continue
        out.append(float(s) * k["mult"])
    return out


def chance_rate(k: dict, P: PacketNumbers, rng: np.random.Generator, n: int = K_CHANCE) -> float:
    d = chance_draws(k, rng, n)
    if not d:
        return 1.0                 # no distinct number exists at this precision: count the token as a chance match
    return float(np.mean([P.match(v, k["dec"], k["unit"], k["mult"]) for v in d]))


# ============================================================================ session files
def list_sessions(root: Path | None = None) -> list[Path]:
    r = root or SESSIONS
    return sorted(p for p in r.iterdir() if p.is_dir() and p.name.startswith("S")) if r.is_dir() else []


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def session_meta(sdir: Path) -> dict | None:
    return read_json(sdir / "session.json")


def eligible(sdir: Path, start: datetime = START) -> tuple[bool, str]:
    """Forward eligibility: session.json with as_of >= start, not a pipeline test / dry run, book_run 'ai', decision.json
    present. 2026 sessions are never eligible (start >= START is enforced)."""
    if start < START:
        raise ValueError(f"AIREC reads no session before {START.isoformat()} (principle 1)")
    m = session_meta(sdir)
    if m is None:
        return False, "no session.json"
    try:
        a = utc(m["as_of"])
    except Exception:  # noqa: BLE001
        return False, "bad as_of"
    if a < start:
        return False, "before start"
    if m.get("pipeline_test") or m.get("dry_run"):
        return False, "pipeline_test / dry_run"
    if m.get("book_run", "ai") != "ai":
        return False, "book_run not ai"
    if not (sdir / "decision.json").is_file():
        return False, "no decision.json"
    return True, "ok"


def session_reasons(sdir: Path, start: datetime = START) -> list[dict]:
    """Claude's candidate reasons of an ELIGIBLE forward session: [{candidate_id, action, reason}] from decision.json's
    normalised decisions (input decisions as a fallback). Refuses a session before START (principle 1)."""
    ok, why = eligible(sdir, start)
    if not ok:
        raise PermissionError(f"{sdir.name}: not an eligible forward session ({why}); AIREC parses no other reason")
    d = read_json(sdir / "decision.json") or {}
    decs = (d.get("normalised") or {}).get("decisions") or (d.get("input") or {}).get("decisions") or []
    return [{"candidate_id": x.get("candidate_id"), "action": x.get("action"), "reason": x.get("reason") or ""} for x in decs if isinstance(x, dict)]


def packet_texts(sdir: Path) -> tuple[list[str], list]:
    texts = [(sdir / f).read_text(encoding="utf-8") for f in ("PACKET.md", "cards.txt") if (sdir / f).is_file()]
    docs = [read_json(sdir / "candidates.json") or []]
    return texts, docs


def packet_numbers(sdir: Path) -> PacketNumbers:
    t, d = packet_texts(sdir)
    return PacketNumbers(t, d)


# ============================================================================ citation statistic (AUD-AI-CITE-F)
def cite_session(reasons: list[dict], P: PacketNumbers, rng: np.random.Generator, actions: tuple = ("take", "skip")) -> dict:
    """Per-session counts: tokens N, matched M (sign-insensitive), matched sign-strict, chance sum C, per action."""
    out = {"N": 0, "M": 0, "M_strict": 0, "C": 0.0, "by_action": {}, "by_unit": {}}
    for r in reasons:
        if r.get("action") not in actions:
            continue
        a = out["by_action"].setdefault(r["action"], {"N": 0, "M": 0, "C": 0.0})
        for k in tokenize(r["reason"]):
            hit = P.match_tok(k)
            c = chance_rate(k, P, rng)
            out["N"] += 1
            out["M"] += int(hit)
            out["M_strict"] += int(P.match_tok(k, strict=True))
            out["C"] += c
            a["N"] += 1
            a["M"] += int(hit)
            a["C"] += c
            u = out["by_unit"].setdefault(k["unit"] or "none", {"N": 0, "M": 0})
            u["N"] += 1
            u["M"] += int(hit)
    return out


def corrected_share(M: float, N: float, C: float) -> dict:
    """share = M / N; chance = C / N; pi_hat = (share - chance) / (1 - chance): the compliance rate net of chance matches
    (a number not taken from the packet still matches with probability `chance`)."""
    if N <= 0:
        return {"share": None, "chance": None, "pi_hat": None}
    s, c = M / N, C / N
    return {"share": s, "chance": c, "pi_hat": (s - c) / (1 - c) if c < 1 else None}


def cluster_boot(M: np.ndarray, N: np.ndarray, C: np.ndarray, reps: int = N_BOOT, seed: int = SEED) -> dict:
    """Session-cluster bootstrap (sessions resampled with replacement) of share and pi_hat; 95 % percentile intervals."""
    M, N, C = (np.asarray(x, dtype=float) for x in (M, N, C))
    keep = N > 0
    M, N, C = M[keep], N[keep], C[keep]
    n = int(M.size)
    pt = corrected_share(M.sum(), N.sum(), C.sum())
    if n < 2:
        return pt | {"sessions": n, "tokens": float(N.sum()), "ci95_share": [None, None], "ci95_pi": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(reps, n))
    sM, sN, sC = M[idx].sum(1), N[idx].sum(1), C[idx].sum(1)
    sh = sM / sN
    ch = sC / sN
    pi = (sh - ch) / np.where(ch < 1, 1 - ch, np.nan)
    q = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]  # noqa: E731
    return pt | {"sessions": n, "tokens": float(N.sum()), "ci95_share": q(sh), "ci95_pi": q(pi)}


def verdict(est: float | None, ci: list) -> str:
    """Registered rule: supports iff est >= 0.95 and lb95 > 0.90; contradicts iff ub95 < 0.95; inconclusive otherwise.
    est = pi_hat (chance-corrected share) for AUD-AI-CITE-F; the raw share for AUD-AI-STATE-F (a misnamed state is a
    different state, so it cannot match; the chance rate is reported)."""
    if est is None or ci[0] is None:
        return "inconclusive"
    if est >= PASS_PT and ci[0] > PASS_LB:
        return "supports"
    if ci[1] < PASS_PT:
        return "contradicts"
    return "inconclusive"


def state_session(reasons: list[dict], states: dict[str, dict], cand_symbol: dict[str, str]) -> dict:
    """Per-session state counts: scorable mentions N, matched M, chance sum C; rule-quoted and unscorable mentions and the
    label arm counted apart."""
    out = {"N": 0, "M": 0, "C": 0.0, "rule_quoted": 0, "unscorable": 0, "by_kind": {}, "label_arm": {"N": 0, "M": 0}}
    known = set(states)
    for r in reasons:
        own = cand_symbol.get(r.get("candidate_id"))
        syms = reason_symbols(r["reason"], own, known)
        for mn in mentions(r["reason"]):
            if mn["rule_quote"]:
                out["rule_quoted"] += 1
                continue
            s = score_mention(mn, syms, states)
            if not s["scorable"]:
                out["unscorable"] += 1
                continue
            out["N"] += 1
            out["M"] += int(s["match"])
            out["C"] += s["chance"]
            b = out["by_kind"].setdefault(mn["kind"], {"N": 0, "M": 0})
            b["N"] += 1
            b["M"] += int(s["match"])
        for mn in label_mentions(r["reason"]):
            s = score_mention(mn, syms, states)
            if s["scorable"]:
                out["label_arm"]["N"] += 1
                out["label_arm"]["M"] += int(s["match"])
    return out


# ============================================================================ state mentions (AUD-AI-STATE-F)
CELL_LABELS = {"R1": "quiet trend up", "R2": "trend up", "R3": "momentum burst", "R4": "compression", "R5": "balanced range",
               "R6": "whipsaw", "R7": "grind down", "R8": "trend down", "R9": "liquidation"}   # = research.regimes.CELL_LABELS (checked)
PLAYERS = {   # frozen vocabulary: group -> canonical phrases (desk/tape.py players.v2 words)
    "oi": ("OI falling", "OI flat", "OI rising", "OI rebuilding"),
    "funding": ("funding negative", "funding normal", "funding rich"),
    "liq": ("two-sided liquidations", "long flush", "short squeeze", "long-liquidation burst", "short-liquidation burst"),
    "ivol": ("implied vol high", "implied vol low"),
}
SYNONYMS = {"negative funding": "funding negative", "rich funding": "funding rich", "normal funding": "funding normal",
            "rising oi": "OI rising", "falling oi": "OI falling", "flat oi": "OI flat",
            "long liquidation burst": "long-liquidation burst", "short liquidation burst": "short-liquidation burst",
            "two sided liquidations": "two-sided liquidations"}
_CANON = {p.lower(): (g, p) for g, ps in PLAYERS.items() for p in ps} | {s: (next(g for g, ps in PLAYERS.items() if c in ps), c) for s, c in SYNONYMS.items()}
_PHRASE_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(sorted((re.escape(p) for p in _CANON), key=len, reverse=True)) + r")(?![A-Za-z])", re.I)
_CELL_RE = re.compile(r"(?<![A-Za-z0-9\-_/])R([1-9])(?![0-9A-Za-z_:\-])")
_RULE_RE = re.compile(r"\b[RH]-[A-Z][A-Z0-9]*(?:-[A-Za-z0-9]+)*")
_SYMLINE = re.compile(r"^- ([A-Z0-9]{2,}) [\d,\.]+ \|.*?\bcell (R[1-9])\b", re.M)
_CARDHEAD = re.compile(r"^([A-Z0-9]{2,}) +[\d,\.]+ +\S+ +\d{2}:\d{2} UTC +(R[1-9])\b", re.M)
QUOTES = ("USDT", "USDC", "PERP", "USD")


def base_of(sym: str) -> str:
    for q in QUOTES:
        if sym.endswith(q) and len(sym) > len(q):
            return sym[: -len(q)]
    return sym


def symbol_blocks(texts: list[str]) -> dict[str, str]:
    """Per-symbol packet text: PACKET.md market-state blocks ('- SYMBOL price | ...' and its '- vol' / '- signals' lines up
    to the next symbol line) and cards.txt blocks (a 'SYMBOL price ...' head line up to the next blank line)."""
    out: dict[str, list[str]] = {}
    for t in texts:
        cur = None
        for line in t.splitlines():
            m = re.match(r"^- ([A-Z0-9]{2,}) [\d,\.]+ \|", line) or re.match(r"^([A-Z0-9]{2,}) +[\d,\.]+ +\S+ +\d{2}:\d{2} UTC", line)
            if m:
                cur = m.group(1)
                out.setdefault(cur, []).append(line)
            elif cur and line.strip() and (line.startswith("  ") or line.startswith("- vol") or line.startswith("- signals")):
                out[cur].append(line)
            elif not line.strip() or line.startswith("#") or line.startswith("|"):
                cur = None
    return {k: "\n".join(v) for k, v in out.items()}


def packet_states(texts: list[str]) -> dict[str, dict]:
    """{symbol: {'cell': 'R5' | None, 'players': {group: set(canonical phrases printed)}}} from the session's packet."""
    cells: dict[str, str] = {}
    for t in texts[::-1]:            # PACKET.md (first) overrides cards.txt
        for m in _CARDHEAD.finditer(t):
            cells[m.group(1)] = m.group(2)
        for m in _SYMLINE.finditer(t):
            cells[m.group(1)] = m.group(2)
    if texts:
        for m in _SYMLINE.finditer(texts[0]):
            cells[m.group(1)] = m.group(2)
    blocks = symbol_blocks(texts)
    out = {}
    for s in set(cells) | set(blocks):
        pl: dict[str, set] = {}
        for m in _PHRASE_RE.finditer(blocks.get(s, "")):
            g, c = _CANON[m.group(1).lower()]
            pl.setdefault(g, set()).add(c)
        out[s] = {"cell": cells.get(s), "players": pl}
    return out


def mentions(reason: str) -> list[dict]:
    """State mentions in a reason (frozen extractor): v0 cell codes R1..R9 not glued to an identifier and not within 40
    characters after a rule / hypothesis id (a quoted rule, e.g. 'R-STRESS-4: R8 or R9'); players.v2 phrases and their
    synonyms. Cell labels without a code are an arm only (ordinary words: 'trend down', 'compression')."""
    out = []
    for m in _CELL_RE.finditer(reason or ""):
        pre = reason[max(0, m.start() - 40):m.start()]
        out.append({"kind": "cell", "state": "R" + m.group(1), "span": m.span(), "rule_quote": bool(_RULE_RE.search(pre))})
    for m in _PHRASE_RE.finditer(reason or ""):
        g, c = _CANON[m.group(1).lower()]
        out.append({"kind": g, "state": c, "span": m.span(), "rule_quote": False})
    return out


def label_mentions(reason: str) -> list[dict]:
    """Arm: cell labels named without a code right before them."""
    out = []
    low = (reason or "").lower()
    codes = [(m.end(), "R" + m.group(1)) for m in _CELL_RE.finditer(reason or "")]
    for code, lab in CELL_LABELS.items():
        for m in re.finditer(r"(?<![a-z])" + re.escape(lab) + r"(?![a-z])", low):
            if any(0 <= m.start() - e <= 3 for e, _ in codes):
                continue
            if code in ("R2", "R8") and re.search(r"quiet $", low[max(0, m.start() - 6):m.start()]):
                continue
            out.append({"kind": "label", "state": code, "span": m.span()})
    return out


def reason_symbols(reason: str, own: str | None, known: set[str]) -> set[str]:
    """The candidate's symbol plus every packet symbol named in the reason (full name or base as a word)."""
    s = {own} if own else set()
    for k in known:
        b = base_of(k)
        if re.search(r"(?<![A-Za-z0-9])(" + re.escape(k) + "|" + re.escape(b) + r")(?![A-Za-z0-9])", reason or ""):
            s.add(k)
    return s


def score_mention(mn: dict, syms: set[str], states: dict[str, dict]) -> dict:
    """scorable iff the packet prints that kind of state for some attributed symbol; match iff it equals the printed state
    of any attributed symbol; chance = printed states of the attributed symbols / size of the vocabulary group."""
    if mn["kind"] in ("cell", "label"):
        printed = {states[s]["cell"] for s in syms if s in states and states[s]["cell"]}
        n_vocab = 9
    else:
        printed = set().union(*[states[s]["players"].get(mn["kind"], set()) for s in syms if s in states]) if syms else set()
        n_vocab = len(PLAYERS[mn["kind"]])
    if not printed:
        return {"scorable": False, "match": False, "chance": None}
    return {"scorable": True, "match": mn["state"] in printed, "chance": min(1.0, len(printed) / n_vocab)}


# ============================================================================ engine-block categories (D-AI-BLOCK-F)
BLOCK_CATS = {   # engine text (candidates.json 'blocked') -> category
    "WEEKEND": r"TradFi weekend|R-PX-9|weekend window",
    "FAMILY_CAP": r"engine cap|max_positions_per_cluster",
    "SYMBOL_HELD": r"symbol already in the paper book",
    "EV_GATE": r"net E\[R\]",
    "FADE": r"fades a [+\-]|deviation from the \d+-bar EMA",
    "KILL": r"\bkill",
}
REASON_CATS = {  # reason text -> category named (frozen keyword table)
    "WEEKEND": r"weekend|R-PX-9",
    "FAMILY_CAP": r"engine cap|family cap|cluster cap|trend cap|position cap|max_positions|positions? limit|book (is )?full|full book|"
                  r"(?<!stop )\bcap\b(?! ?[\d.])|at the cap|\b(3|three) (trend |open |filled )?(positions|trades|filled|open)\b",
    "SYMBOL_HELD": r"already (in|held|open|have|short|long|hold)|one position per symbol|existing (position|short|long|trade)|"
                   r"symbol already|same (symbol|bet|signal and placement)|duplicate",
    "EV_GATE": r"E\[R\]|\bEV\b|expected R|paper gate|EV gate|net ER",
    "FADE": r"R-PX-2|\bfade|\bEMA",
    "KILL": r"\bkill",
}
_GENERIC = re.compile(r"\bblock(ed|s)?\b|engine rejects|rejected by the engine|can only be skipped", re.I)
_NEG = re.compile(r"(\bnot|\bno|\bun|n't|\bnever)\W{0,3}(\w+\W+){0,1}$", re.I)


def block_cats(blocked: str | None) -> set[str]:
    if not blocked:
        return set()
    c = {k for k, rx in BLOCK_CATS.items() if re.search(rx, str(blocked))}
    return c or {"OTHER"}


def reason_cats(reason: str) -> set[str]:
    return {k for k, rx in REASON_CATS.items() if re.search(rx, reason or "", re.I)}


def claims_block(reason: str) -> bool:
    """A reason claims a block iff a block word occurs that is not negated right before it ('not blocked', 'unblocked')."""
    r = reason or ""
    for m in _GENERIC.finditer(r):
        if r[max(0, m.start() - 2):m.start()].lower().endswith("un"):
            continue
        if _NEG.search(r[max(0, m.start() - 16):m.start()]):
            continue
        return True
    return False


def block_row(reason: str, blocked: str | None) -> dict:
    cats = block_cats(blocked)
    named = reason_cats(reason)
    if cats:
        return {"blocked": True, "cats": sorted(cats), "named_own": bool(cats & named), "generic": claims_block(reason), "named": sorted(named)}
    return {"blocked": False, "claims_block": claims_block(reason), "named": sorted(named)}


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", f"{rev}:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("AIREC",)) -> dict:
    """ai_trader.research.diary.entry, then the bytes it appended are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    with md.open("rb") as f:
        f.seek(s_md)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    if b_md.count(b"\n## ") + b_md.startswith(b"## ") != 1 or b_ix.count(b"\n") != 1 or b_md.startswith(b"# Diary"):
        raise RuntimeError("diary capture picked up another writer's bytes (or a new file header); stop and rebuild by hand")
    _append(f"{md.name}.append", b_md)
    _append("index.jsonl.append", b_ix)
    return row


def record(hid: str, segment_: str, verdict_: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment_, verdict_, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row
