"""LOOPH loop-health detector (pure functions, no I/O): the object D-LOOPH-REPLAY calibrates and AUD-LOOPH-F audits forward.

Per desk slot i and producer p:
  r_i      artefact ratio = artefact age / producer cadence (None when unobserved; inf when the block is null)
  c_i      consecutive most recent log runs of p's loop (started before the slot's as_of, the latest within 3 x the loop
           cadence, or 2 h when the cadence is null) that carry a 'not run' line attributed to p under pattern set P
  flag_art = r_i > k and slot i is not among the first E slots after an asleep gap
  flag_log = c_i >= m
  flag     = flag_art or flag_log
Truth: stale = r > 2; a truth run is >= 3 consecutive observed stale slots (an unobserved slot ends a run).

Pattern sets: P1 a line matching \\bnot run\\b; P2 = P1 or 'not starting'; P3 = P2 or \\bskip(ped|ping)?\\b on a non-JSON line.
Attribution: '#... <label>: not run' -> sub-producer '<loop>/<label>' ('xs_v3' when the label contains 'cross-section v3');
any other matching line -> the loop itself.

FROZEN is the configuration selected by D-LOOPH-REPLAY's registered rule (registration 6b0c8d2); AUD-LOOPH-F reads it.
"""

from __future__ import annotations

import bisect
import math
import re
from datetime import datetime

GRID_K = (1.5, 2.0, 3.0)
GRID_M = (1, 2, 3)
GRID_P = (1, 2, 3)
GRID_E = (0, 1, 2)
DEFAULT = {"k": 2.0, "m": 1, "P": 1, "E": 1}
TRUTH_K = 2.0
TRUTH_MIN_SLOTS = 3
DETECT_WITHIN = 2           # slots after the truth run's start
EARLY_PAIR = 2              # an episode ending up to 2 slots before a truth run still belongs to it
SLOT_GAP_MIN = 45
SLOTS_PER_WEEK = 336

# Selected by D-LOOPH-REPLAY's registered rule (6b0c8d2) on 848 slots 2026-11-15 16:40 .. 2026-12-31 03:40; frozen for AUD-LOOPH-F.
FROZEN: dict = {"k": 1.5, "m": 3, "P": 1, "E": 2}

RUN_START = re.compile(r"^### (?:start )?(20\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ)")
RUN_EXIT = re.compile(r"^### exit (-?\d+)")
NOT_RUN = re.compile(r"\bnot run\b", re.I)
NOT_STARTING = re.compile(r"not starting", re.I)
SKIP = re.compile(r"\bskip(ped|ping)?\b", re.I)
LABEL = re.compile(r"^#+\s*(.+?):\s*not run\b", re.I)


def pattern_level(line: str) -> int | None:
    """Smallest pattern set (1, 2, 3) that the line matches, or None."""
    if NOT_RUN.search(line):
        return 1
    if NOT_STARTING.search(line):
        return 2
    s = line.strip()
    if SKIP.search(s) and not s.startswith(("{", "[", '"')) and '": ' not in s:
        return 3
    return None


def attribute(line: str, loop: str) -> str:
    m = LABEL.match(line.strip())
    if not m:
        return loop
    lab = " ".join(m.group(1).lower().split())
    if "cross-section v3" in lab:
        return "xs_v3"
    return f"{loop}/{lab}"


def parse_runs(lines, loop: str) -> list[dict]:
    """Runs of one loop's log: start (UTC), exit code (None if no '### exit' line), hits {producer key: min pattern level},
    lines {key: first matching line, trimmed}."""
    runs: list[dict] = []
    cur = None
    for raw in lines:
        line = raw.rstrip("\r\n")
        m = RUN_START.match(line)
        if m:
            cur = {"start": datetime.fromisoformat(m.group(1).replace("Z", "+00:00")), "exit": None, "hits": {}, "text": {}}
            runs.append(cur)
        if cur is None:
            continue
        e = RUN_EXIT.match(line)
        if e:
            cur["exit"] = int(e.group(1))
            continue
        lv = pattern_level(line)
        if lv is not None:
            key = attribute(line, loop)
            if key not in cur["hits"] or lv < cur["hits"][key]:
                cur["hits"][key] = lv
                cur["text"][key] = line.strip()[:140]
    return runs


def consecutive(runs: list[dict], starts: list[datetime], as_of: datetime, key: str, P: int, window_s: float) -> int:
    """Consecutive most recent runs (start < as_of) with a 'not run' line for `key` under pattern set P; 0 when the latest
    run started more than window_s before as_of."""
    j = bisect.bisect_left(starts, as_of) - 1
    if j < 0 or (as_of - starts[j]).total_seconds() > window_s:
        return 0
    c = 0
    while j >= 0:
        lv = runs[j]["hits"].get(key)
        if lv is None or lv > P:
            break
        c += 1
        j -= 1
    return c


def window_s(cadence_s) -> float:
    return 3.0 * cadence_s if cadence_s else 7200.0


def awake(gap_min: float, live_nn_runs_inside: int) -> bool:
    """D-XSV3-GAP's reading rule: the hourly producer ran during the gap."""
    return live_nn_runs_inside >= max(1, int(gap_min / 60) - 2)


def exempt_indices(times: list[datetime], live_nn_starts: list[datetime], E: int) -> set[int]:
    """The first E slots after each asleep gap (slot gap > 45 min without enough live_nn runs inside)."""
    out: set[int] = set()
    if E <= 0:
        return out
    for i in range(1, len(times)):
        g = (times[i] - times[i - 1]).total_seconds() / 60
        if g <= SLOT_GAP_MIN:
            continue
        lo = bisect.bisect_right(live_nn_starts, times[i - 1])
        hi = bisect.bisect_left(live_nn_starts, times[i])
        if not awake(g, hi - lo):
            out.update(range(i, min(len(times), i + E)))
    return out


def flags(r: list, c: list[int], exempt: set[int], k: float, m: int) -> list[tuple[bool, bool]]:
    """Per slot (flag_art, flag_log)."""
    out = []
    for i, (ri, ci) in enumerate(zip(r, c, strict=True)):
        fa = ri is not None and ri > k and i not in exempt
        out.append((fa, ci >= m))
    return out


def truth_runs(r: list) -> list[tuple[int, int]]:
    """(first, last) slot indices of >= 3 consecutive observed stale slots (r > 2); None ends a run."""
    out, a = [], None
    for i, ri in enumerate(list(r) + [None]):
        st = ri is not None and ri > TRUTH_K
        if st and a is None:
            a = i
        elif not st and a is not None:
            if i - a >= TRUTH_MIN_SLOTS:
                out.append((a, i - 1))
            a = None
    return out


def episodes(on: list[bool]) -> list[tuple[int, int]]:
    out, a = [], None
    for i, x in enumerate(list(on) + [False]):
        if x and a is None:
            a = i
        elif not x and a is not None:
            out.append((a, i - 1))
            a = None
    return out


def evaluate(r: list, c: list[int], exempt: set[int], k: float, m: int) -> dict:
    """Truth runs with latency (None = never flagged during the run), false episodes and flags on judged slots.
    Judged slots are those with an observed artefact (r not None); log flags on unobserved slots are counted apart."""
    fl = flags(r, c, exempt, k, m)
    obs = [ri is not None for ri in r]
    on = [(fa or fg) and ob for (fa, fg), ob in zip(fl, obs, strict=True)]
    eps = episodes(on)
    tr = truth_runs(r)
    lat = []
    for a, b in tr:
        hit = [e for e in eps if e[0] <= b and e[1] >= a - EARLY_PAIR]
        lat.append(None if not hit else min(e[0] for e in hit) - a)
    false = [e for e in eps if not any(e[0] <= b + 0 and e[1] + EARLY_PAIR >= a for a, b in tr)]
    fresh_flags = sum(1 for o, ri in zip(on, r, strict=True) if o and ri is not None and ri <= TRUTH_K)
    unjudged = sum(1 for (fa, fg), ob in zip(fl, obs, strict=True) if fg and not ob)
    return {"observed": sum(obs), "truth": tr, "latency": lat, "episodes": len(eps), "false": false, "fresh_flag_slots": fresh_flags,
            "flag_slots": sum(on), "art_flag_slots": sum(1 for (fa, _), ob in zip(fl, obs, strict=True) if fa and ob),
            "log_flag_slots": sum(1 for (_, fg), ob in zip(fl, obs, strict=True) if fg and ob), "unjudged_log_flag_slots": unjudged}


def poisson_bounds(n: int, t: float, conf: float = 0.90) -> tuple[float, float]:
    """Exact two-sided (1 - conf) / 2 Poisson bounds on a rate n / t (chi-square), e.g. 5 % / 95 % for conf 0.90."""
    from scipy.stats import chi2

    a = (1 - conf) / 2
    lo = 0.0 if n == 0 else chi2.ppf(a, 2 * n) / 2
    hi = chi2.ppf(1 - a, 2 * n + 2) / 2
    return (lo / t, hi / t) if t > 0 else (math.nan, math.nan)


def planted_latency(cadence_s: float, k: float, draws: int = 2000, seed: int = 20261231, slot_s: float = 1800.0) -> int:
    """Max over draws of (first slot with age > k x cadence) - (first slot with age > 2 x cadence) for an artefact updated
    every cadence_s (random phase) that stops at a uniform random time; slots every slot_s (random offset); E = 0."""
    import numpy as np

    rng = np.random.default_rng(seed)
    worst = -10**9
    for _ in range(draws):
        phase = rng.uniform(0, cadence_s)
        stop = rng.uniform(0, 10 * max(cadence_s, slot_s))
        last = phase + math.floor(max(0.0, stop - phase) / cadence_s) * cadence_s if stop >= phase else phase - cadence_s
        off = rng.uniform(0, slot_s)
        t_truth = last + TRUTH_K * cadence_s
        t_flag = last + k * cadence_s
        i_truth = math.floor((t_truth - off) / slot_s) + 1      # first slot strictly after the crossing
        i_flag = math.floor((t_flag - off) / slot_s) + 1
        worst = max(worst, i_flag - i_truth)
    return int(worst)


def configs() -> list[dict]:
    return [{"k": k, "m": m, "P": p, "E": e} for k in GRID_K for m in GRID_M for p in GRID_P for e in GRID_E]


def distance_from_default(cfg: dict) -> int:
    return sum(cfg[x] != DEFAULT[x] for x in DEFAULT)


def select(rows: list[dict]) -> dict | None:
    """Registered selection rule over per-configuration rows {cfg, admissible, false_rate, sum_latency}."""
    adm = [r for r in rows if r["admissible"]]
    if not adm:
        return None
    adm.sort(key=lambda r: (r["false_rate"], r["sum_latency"], distance_from_default(r["cfg"]), -r["cfg"]["k"], -r["cfg"]["m"],
                            r["cfg"]["P"], r["cfg"]["E"]))
    return adm[0]
