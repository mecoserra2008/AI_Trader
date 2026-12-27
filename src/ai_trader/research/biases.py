"""Dynamic bias ledger: every rule (research/rules.yaml) and every tracked hypothesis is a prior that forward evidence
keeps updating, with exponential forgetting (program BIAS part B, 2026-12-06).

Why: the rules only change when a registered test is run, so between tests they go stale ("temos que ir fazendo update
aos nossos vieses, caso contrario se tornam estaticos", the user, 2026-12-06). The ledger does not change rules.yaml and
never touches risk limits; it measures how strongly the evidence still backs each rule, as a graded strength in [0, 1]
plus a direction, in place of a binary active / retired flag.

    uv run python -m ai_trader.research.biases update [--as-of ISO] [--no-vetoes]   # idempotent, point in time
    uv run python -m ai_trader.research.biases show [-n 20]                         # strongest / weakest / drifting
    uv run python -m ai_trader.research.biases prompt                               # graded biases for a decision session
    uv run python -m ai_trader.research.biases shadow-report                        # shadow graded gate vs the veto (bias_shadow)
    uv run python -m ai_trader.research.biases shadow [--recompute] [--since ISO]   # backfill shadow files + forward scoring

Model (one track on a z scale, one outcome track in R)
-----------------------------------------------------
* Evidence item i = (target, ts, z_i, w_i): z_i is the evidence for the rule's CLAIM in standard-error units (positive =
  the claim holds), and z_i ~ N(mu, 1 / w_i). mu is the "expected z of one standard registered test of the claim".
  Conjugate normal update with a prior pseudo-test (z0 from the grade: A 2.5, B 1.5, C 0.75, retired 0; for a
  hypothesis z0 = Phi^-1(registered prior)) of weight 1 that does not decay:
      mu_post = (z0 + sum w_i z_i) / (1 + sum w_i),   sd_post = 1 / sqrt(1 + sum w_i),
      P(claimed sign) = Phi(mu_post / sd_post)     (with w_i = 1 and a flat prior this is Stouffer's combined z).
  w_i = segment weight (clean_holdout 1, llm_in_sample / pooled 0.5: Claude may have read about that period) x the
  forgetting factor 0.5 ** (age_days / half_life); half-life 60 days for microstructure / execution areas, 180 days
  otherwise. Old evidence fades, so without new evidence a rule drifts back to its grade prior, never to certainty.
* Sources of items (only what is known at as_of):
  - results   research/hypotheses_results.jsonl rows with ts <= as_of, for every rule that cites the hypothesis (and for
              the links in research/bias_links.yaml, with a sign). z magnitude from the row's t statistic, else its
              one-sided p, else estimate / (CI width / 3.92), else 1.96 / 1.0; the sign from the recorded verdict
              (supports +, contradicts -); inconclusive rows count as z = 0 (a test that did not find the claimed effect
              pulls toward no effect); rows whose holdout was not read are skipped. |z| is capped at 4.
              Each (rule, hypothesis) link has an orientation, the direction in which the hypothesis backed the rule when
              it was written (`orientations`): +1 for a rule built on a supported hypothesis, -1 for an avoid rule built on
              a failed one, from the summed in-sample z of the rows recorded up to min(as_of, EPOCH). With orientation -1
              an inconclusive row counts +0.5 for the rule (the edge was again not found).
  - forward   data/research/forward_tests/status.json (interim forward statistics), if its as_of <= ledger as_of: one
              item per hypothesis, z = t oriented by the registered criterion (> 0 / < 0), weight 0.5 x min(1, n / need).
              BIAS stage 2 (2026-12-07): the same for the forward streams' status_history.jsonl (newest line <= as_of):
              research.srz.runner (H-SRZ-1..4) and research.wkd_forward (H-WKD-3); these items also reach the rules linked in
              research/bias_links.yaml, with the link's sign.
  - outcomes  forward counterfactuals of candidates the gate BLOCKED in decision sessions (data/sessions/*/candidates.json,
              session as_of <= ledger as_of): entry at the candidate's price, its stop, exit at the stop or after 24 h on
              Bybit 1h bars read point in time, net of 10.8 bp round trip; R per event. Per UTC day, mean R with an
              effective sample size m / (1 + (m - 1) rho) over the m symbols that day (rho 0.6: crypto moves together).
              A conjugate normal on the rule's mean blocked-trade R (prior N(0, 0.5^2), same forgetting) gives mu_R; for
              an avoid rule the claim is mu_R <= 0, so z_O = -mu_R / sd_R joins the z track as ONE item (weight 1, dated
              at the last outcome): a live stream counts as one test whose z grows with its data. A Beta hit rate
              (blocked trade would have lost) is kept alongside.
* Outputs per target: mu_post, sd_post, P(claimed sign), strength = |2P - 1| x min(1, |mu| / 1.5) in [0, 1], direction
  (with / against), grade_gap (prior z0 - mu: how far the grade overstates the evidence),
  n_eff (sum of w_i), last evidence time, drift flag (|mu(as_of) - mu(as_of - 30 d)| > sd(as_of - 30 d) or the
  direction flipped), stale flag (no evidence item within 30 days for fast areas, 60 days otherwise).
* Point in time: rules.yaml is read as committed at as_of (the working file when as_of is after its last change), every
  source is filtered by its own timestamp, lake reads use Lake.read_asof via market_frame(as_of). The same as_of always
  gives the same state (the drift reference is recomputed, not read back).

Files: research/bias_links.yaml (extra hypothesis -> rule links), data/research/biases/state.json (full state),
data/research/biases/history.jsonl (one compact line per as_of, replaced on re-run), data/research/biases/vetoes.parquet
(scored blocked candidates), research/live/BIASES.md (human view).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml

VERSION = "biases.v1"
GRADE_Z = {"A": 2.5, "B": 1.5, "C": 0.75}
PRIOR_W = 1.0
SEG_W = {"clean_holdout": 1.0, "llm_in_sample": 0.5, "pooled": 0.5}
Z_CAP = 4.0
HL_FAST, HL_SLOW = 60.0, 180.0
STALE_FAST, STALE_SLOW = 30.0, 60.0
DRIFT_DAYS = 30.0
FAST_AREAS = frozenset({"MS", "FLOW", "EXEC", "EXE", "MM", "MMR", "SIM", "FLD", "KFD", "OBG", "MD", "MINE", "WS05", "SP"})
VETO_H_HOURS = 24
VETO_COST_BPS = 10.8          # peg entry 2 + 1.3 slip, taker exit 5.5 + 2 slip (stress.Costs defaults)
VETO_RHO = 0.6
VETO_PRIOR_SD = 0.5
VETO_SD_FLOOR = 0.3
FWD_W = 0.5
INCONCL_NULL_Z = 0.5          # an inconclusive row, for a rule built on the ABSENCE of that hypothesis' effect (orientation -1)
DRIFT_MIN_NEFF = 1.0          # no drift flag while the 30-day-old posterior had less than one test of evidence (cold start)
Z_FULL = 1.5                  # strength saturates when a standard test is expected to show >= 1.5 SE for the claim (grade B level)
STALE_SOON_DAYS = 7.0
EPOCH = datetime(2026, 12, 6, 22, 0, tzinfo=UTC)   # ledger seeded: link orientation reads rows recorded up to min(as_of, EPOCH)
T_KEYS = ("t", "nw_t", "t_stat", "tstat", "t_nw", "dk_t", "t_diff", "z")
P_KEYS = ("p_one", "p_one_sided", "p", "p_ni", "p_rw", "pval", "p_value")
EST_KEYS = ("delta", "D", "diff", "est", "delta4", "b", "mean", "effect")


# ====================================================================== paths
def root() -> Path:
    from ai_trader.core.config import find_root

    return find_root()


def out_dir() -> Path:
    return root() / "data" / "research" / "biases"


# ====================================================================== items
@dataclass
class Item:
    target: str
    ts: datetime
    z: float
    w: float
    source: str                  # result | forward | outcome
    ref: str = ""
    note: str = ""


@dataclass
class Target:
    id: str
    kind: str                    # rule kind (expect / prefer / avoid) or "hypothesis"
    grade: str                   # A / B / C / H (hypothesis)
    status: str
    z0: float
    half_life: float
    stale_days: float
    text: str = ""
    links: list[str] = field(default_factory=list)


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _phi_inv(p: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(min(max(p, 1e-9), 1 - 1e-9))


def _ts(s: str) -> datetime:
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=UTC)


def area_of(tid: str) -> str:
    return tid.split("-")[1] if tid.count("-") >= 2 else ""


def half_life(tid: str) -> tuple[float, float]:
    return (HL_FAST, STALE_FAST) if area_of(tid) in FAST_AREAS else (HL_SLOW, STALE_SLOW)


def _num(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def row_z(row: dict[str, Any]) -> float | None:
    """Evidence for the registered claim in SE units from one recorded result row (None = no evidence)."""
    m = row.get("metrics") or {}
    if not isinstance(m, dict):
        m = {}
    if m.get("read") is False:
        return None
    v = row.get("verdict")
    if v == "inconclusive":
        return 0.0
    sign = 1.0 if v == "supports" else -1.0 if v == "contradicts" else None
    if sign is None:
        return None
    mag = None
    for k in T_KEYS:
        t = _num(m.get(k))
        if t is not None:
            mag = abs(t)
            break
    if mag is None:
        for k in P_KEYS:
            p = _num(m.get(k))
            if p is not None and 0 < p < 0.5:
                mag = _phi_inv(1 - p)
                break
    if mag is None and isinstance(m.get("ci"), list) and len(m["ci"]) == 2:
        lo, hi = _num(m["ci"][0]), _num(m["ci"][1])
        for k in EST_KEYS:
            e = _num(m.get(k))
            if e is not None and lo is not None and hi is not None and hi > lo:
                mag = abs(e) / ((hi - lo) / 3.92)
                break
    if mag is None:
        mag = 1.96 if sign > 0 else 1.0
    if sign < 0:
        mag = max(mag, 0.5)
    return sign * min(mag, Z_CAP)


def criterion_sign(text: str) -> float | None:
    s = str(text)
    if re.search(r"<\s*0\b", s):
        return -1.0
    if re.search(r">\s*0\b", s):
        return 1.0
    return None


# ====================================================================== targets (point in time)
def rules_at(as_of: datetime) -> list[dict[str, Any]]:
    """rules.yaml as known at as_of: the working file if as_of is after its last modification, else the last commit
    before as_of (falls back to the working file outside a git checkout)."""
    p = root() / "research" / "rules.yaml"
    mtime = datetime.fromtimestamp(p.stat().st_mtime, UTC)
    if as_of >= mtime:
        return yaml.safe_load(p.read_text(encoding="utf-8")).get("rules", [])
    try:
        rev = subprocess.run(["git", "log", "-1", "--format=%H", f"--before={as_of.isoformat()}", "--", "research/rules.yaml"],
                             cwd=root(), capture_output=True, text=True, check=True).stdout.strip()
        if rev:
            txt = subprocess.run(["git", "show", f"{rev}:research/rules.yaml"], cwd=root(), capture_output=True, text=True,
                                 check=True, encoding="utf-8").stdout
            return yaml.safe_load(txt).get("rules", [])
        return []
    except (OSError, subprocess.CalledProcessError):
        return yaml.safe_load(p.read_text(encoding="utf-8")).get("rules", [])


def load_links(path: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    p = path or root() / "research" / "bias_links.yaml"
    if not p.exists():
        return {}
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("links", {}) or {}


def build_targets(rules: list[dict[str, Any]], registry: dict[str, dict[str, Any]], tracked: Iterable[str]) -> dict[str, Target]:
    out: dict[str, Target] = {}
    for r in rules:
        hl, st = half_life(r["id"])
        z0 = 0.0 if r.get("status") == "retired" else GRADE_Z.get(str(r.get("confidence")), 0.75)
        out[r["id"]] = Target(r["id"], str(r.get("kind")), str(r.get("confidence")), str(r.get("status")), z0, hl, st,
                              text=str(r.get("rule", "")),
                              links=[e for e in r.get("evidence", []) if isinstance(e, str) and e.startswith("H-")])
    for h in tracked:
        if h not in registry or h in out:
            continue
        pr = _num(registry[h].get("prior"))
        z0 = max(-2.0, min(2.0, _phi_inv(pr))) if pr is not None else 0.0
        hl, st = half_life(h)
        out[h] = Target(h, "hypothesis", "H", str(registry[h].get("status", "")), z0, hl, st, text=str(registry[h].get("title", "")), links=[h])
    return out


# ====================================================================== sources
def orientations(targets: dict[str, Target], rows: list[dict[str, Any]], as_of: datetime,
                 overrides: dict[str, dict[str, float]] | None = None) -> dict[tuple[str, str], float]:
    """Sign with which each cited hypothesis bears on its rule's claim, as the rule was written.

    Rules generalise the IN-SAMPLE results of their hypotheses (the holdout then confirms or not): a rule built on a
    supported hypothesis has orientation +1, an avoid rule built on a failed one ('W2/W3/W6 not supported') -1. So the
    sign is that of the summed z of the hypothesis' llm_in_sample rows recorded up to min(as_of, EPOCH); if those are all
    inconclusive, of all its rows; if still 0, -1 for avoid rules (built on an absent edge) and +1 otherwise.
    research/bias_links.yaml `orient` overrides single pairs."""
    cut = min(as_of, EPOCH)
    zin: dict[str, float] = {}
    zall: dict[str, float] = {}
    for row in rows:
        if _ts(row["ts"]) > cut:
            continue
        z = row_z(row)
        if z is None:
            continue
        h = row.get("id")
        zall[h] = zall.get(h, 0.0) + SEG_W.get(row.get("segment", ""), 0.5) * z
        if row.get("segment") == "llm_in_sample":
            zin[h] = zin.get(h, 0.0) + z
    out: dict[tuple[str, str], float] = {}
    for t in targets.values():
        for h in t.links:
            if t.kind == "hypothesis":
                out[(t.id, h)] = 1.0
                continue
            v = zin.get(h, 0.0) or zall.get(h, 0.0)
            out[(t.id, h)] = float(np.sign(v)) if v else (-1.0 if t.kind == "avoid" else 1.0)
    for rid, d in (overrides or {}).items():
        for h, sg in (d or {}).items():
            out[(rid, h)] = float(sg)
    return out


def result_items(rows: list[dict[str, Any]], targets: dict[str, Target], links: dict[str, list[dict[str, Any]]], as_of: datetime,
                 overrides: dict[str, dict[str, float]] | None = None) -> list[Item]:
    orient = orientations(targets, rows, as_of, overrides)
    by_h: dict[str, list[tuple[str, float]]] = {}
    for t in targets.values():
        for h in t.links:
            by_h.setdefault(h, []).append((t.id, orient[(t.id, h)]))
    for rid, ls in links.items():
        if rid not in targets:
            continue
        for lk in ls or []:
            h = lk.get("h")
            if h and all(tid != rid for tid, _ in by_h.get(h, [])):
                by_h.setdefault(h, []).append((rid, float(lk.get("sign", 1.0))))
    out: list[Item] = []
    for row in rows:
        ts = _ts(row["ts"])
        if ts > as_of or row.get("id") not in by_h:
            continue
        z = row_z(row)
        if z is None:
            continue
        w = SEG_W.get(row.get("segment", ""), 0.5)
        for tid, sign in by_h[row["id"]]:
            zz = INCONCL_NULL_Z if (row.get("verdict") == "inconclusive" and sign < 0) else sign * z
            out.append(Item(tid, ts, zz, w, "result", ref=f"{row['id']}:{row.get('segment')}", note=f"{row.get('verdict')} (orientation {sign:+.0f})"))
    return out


def forward_items(status: dict[str, Any] | None, targets: dict[str, Target], as_of: datetime,
                  links: dict[str, list[dict[str, Any]]] | None = None) -> list[Item]:
    """One item per (forward test, target): the hypothesis' own target and every rule citing it (+1), plus the rules linked
    to it in research/bias_links.yaml with the link's sign (BIAS stage 2: SRZ and WKD forward streams reach R-PX-4,
    R-GEO-2 and R-PX-9 this way)."""
    if not status or "as_of" not in status or _ts(status["as_of"]) > as_of:
        return []
    ts = _ts(status["as_of"])
    by_h: dict[str, list[tuple[str, float]]] = {}
    for t in targets.values():
        for h in t.links:
            by_h.setdefault(h, []).append((t.id, 1.0))
    for rid, ls in (links or {}).items():
        if rid not in targets:
            continue
        for lk in ls or []:
            h = lk.get("h")
            if h and all(tid != rid for tid, _ in by_h.get(h, [])):
                by_h.setdefault(h, []).append((rid, float(lk.get("sign", 1.0))))
    out: list[Item] = []
    for t in status.get("tests", []):
        h, tv, sgn = t.get("hypothesis"), _num(t.get("t")), criterion_sign(t.get("criterion", ""))
        if h not in by_h or tv is None or sgn is None:
            continue
        need, n = _num(t.get("need")) or 1.0, _num(t.get("n")) or 0.0
        w = FWD_W * min(1.0, n / need)
        if w <= 0:
            continue
        z = max(-Z_CAP, min(Z_CAP, sgn * tv))
        src = status.get("source", "forward_tests")
        for tid, sg in by_h[h]:
            out.append(Item(tid, ts, sg * z, w, "forward", ref=f"{h}:{src} interim n {int(n)}/{int(need)}",
                            note="" if sg > 0 else f"link sign {sg:+.0f}"))
    return out


STREAMS = (("data", "research", "srz", "forward", "status_history.jsonl"),   # research.srz.runner (H-SRZ-1..4)
           ("data", "research", "wkd", "forward", "status_history.jsonl"),   # research.wkd_forward (H-WKD-3)
           ("data", "research", "fpt", "forward", "status_history.jsonl"),   # research.fpt.forward (H-FPT-21 GLM-L/1h vs t-mixture)
           ("data", "research", "sent_llm", "forward", "status_history.jsonl"),   # research.sent.llm_forward (H-SENTLLM-1..3)
           ("data", "research", "carry", "forward", "status_history.jsonl"),  # research.carry.forward (H-CARRY-1/2 paper carry)
           ("data", "research", "tsx", "forward2", "status_history.jsonl"),   # research.tsx.forward2 (H-TSX2-1..5, SPCX/TSLA anchor)
           ("data", "research", "tsx", "forward", "status_history.jsonl"),   # research.tsx.forward (H-TSX-7/8, SPCX/TSLA gated book, co-movement)
           ("data", "research", "pairs", "forward", "status_history.jsonl"),   # research.pairs.forward (H-PAIRS-6..9, LETF / NAV pairs)
           ("data", "research", "spreadmm", "forward", "status_history.jsonl"),   # research.spreadmm.shadow (H-SPREADMM-8)
           ("data", "research", "spreads2", "forward", "status_history.jsonl"),   # research.spreads2.forward (H-S2-6)
           ("data", "research", "ecmdtw", "forward", "status_history.jsonl"),   # research.ecmdtw.forward (H-ED-5)
           ("data", "research", "sprgb", "forward", "status_history.jsonl"))   # research.sprgb.forward (H-SG-5)


def status_at(path: Path, as_of: datetime) -> dict[str, Any] | None:
    """The newest line of a forward stream's status_history.jsonl with as_of <= as_of (point in time)."""
    if not path.exists():
        return None
    best = None
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        if _ts(r["as_of"]) <= as_of and (best is None or _ts(r["as_of"]) > _ts(best["as_of"])):
            best = r
    return best


def stream_statuses(as_of: datetime, base: Path | None = None) -> list[dict[str, Any]]:
    R = base or root()
    return [st for parts in STREAMS if (st := status_at(R.joinpath(*parts), as_of))]


# ---------------------------------------------------------------------- blocked-candidate counterfactuals
def veto_events(sessions_dir: Path, as_of: datetime) -> list[dict[str, Any]]:
    """Unique candidates blocked by a rule in decision sessions prepared at or before as_of."""
    seen: dict[tuple, dict[str, Any]] = {}
    for d in sorted(sessions_dir.glob("S*")):
        try:
            sess = json.loads((d / "session.json").read_text(encoding="utf-8"))
            cands = json.loads((d / "candidates.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        s_asof = _ts(sess.get("as_of") or sess.get("prepared_at"))
        if s_asof > as_of or sess.get("pipeline_test"):
            continue
        for c in cands if isinstance(cands, list) else []:
            g = c.get("gate") or {}
            rules = [r for r in (g.get("blocked_by") or []) if isinstance(r, str) and r.startswith("R-")]
            t0 = c.get("signal_close") or c.get("shock_ts")
            if not rules or not t0 or c.get("side") not in ("long", "short"):
                continue
            e, s = _num(c.get("entry")), _num(c.get("stop"))
            if e is None or s is None or e <= 0 or s <= 0 or e == s:
                continue
            key = (c.get("symbol"), c.get("side"), c.get("sleeve"), str(t0))
            if key not in seen:
                seen[key] = {"symbol": c.get("symbol"), "side": c.get("side"), "sleeve": c.get("sleeve"), "t0": _ts(t0), "entry": e, "stop": s,
                             "rules": rules, "session": d.name, "seen": s_asof}
            else:
                seen[key]["rules"] = sorted(set(seen[key]["rules"]) | set(rules))
    return sorted(seen.values(), key=lambda x: (x["t0"], x["symbol"], x["sleeve"] or ""))


BarReader = Callable[[str, datetime, datetime], "Any"]


def lake_reader(as_of: datetime) -> BarReader:
    """(symbol, start, end) -> (open_ms, high, low, close) arrays of Bybit 1h bars known at as_of."""
    from ai_trader.research.frame import market_frame

    cache: dict[str, Any] = {}

    def read(sym: str, start: datetime, end: datetime):
        if sym not in cache:
            try:
                f = market_frame(sym, "1h", as_of, start=start - timedelta(days=40), funding=False, oi=False)
                cache[sym] = (f["event_ts"].dt.epoch("ms").to_numpy().astype(np.int64), f["high"].to_numpy().astype(float),
                              f["low"].to_numpy().astype(float), f["close"].to_numpy().astype(float))
            except Exception:  # noqa: BLE001 - a symbol the lake cannot serve is skipped (scored None)
                cache[sym] = None
        return cache[sym]

    return read


def score_event(ev: dict[str, Any], bars: Any, as_of: datetime, horizon_h: int = VETO_H_HOURS) -> float | None:
    """Net R of the blocked candidate had it been taken: stop first (worst case inside a bar), else the close after
    horizon_h hours. None if the window is not complete at as_of or bars are missing."""
    t0 = ev["t0"]
    t1 = t0 + timedelta(hours=horizon_h)
    if t1 > as_of or bars is None:
        return None
    ts, hi, lo, cl = bars
    a = int(np.searchsorted(ts, int(t0.timestamp() * 1000), "left"))
    b = int(np.searchsorted(ts, int(t1.timestamp() * 1000), "left"))
    if b - a < 0.9 * horizon_h:
        return None
    d = 1.0 if ev["side"] == "long" else -1.0
    e, s = ev["entry"], ev["stop"]
    risk = abs(e - s)
    if (d > 0 and s >= e) or (d < 0 and s <= e):
        return None
    cost = VETO_COST_BPS * 1e-4 * e / risk
    for i in range(a, b):
        if (d > 0 and lo[i] <= s) or (d < 0 and hi[i] >= s):
            return -1.0 - cost
    return d * (cl[b - 1] - e) / risk - cost


def score_vetoes(events: list[dict[str, Any]], as_of: datetime, reader: BarReader) -> list[dict[str, Any]]:
    out = []
    for ev in events:
        r = score_event(ev, reader(ev["symbol"], ev["t0"], as_of), as_of)
        if r is not None:
            out.append({**ev, "r": float(r)})
    return out


def outcome_track(scored: list[dict[str, Any]], tgt: Target, as_of: datetime) -> dict[str, Any] | None:
    """Conjugate normal on the mean R of the candidates this rule blocked (forgetting), plus a Beta hit rate."""
    ev = [x for x in scored if tgt.id in x["rules"] and x["seen"] <= as_of and x["t0"] + timedelta(hours=VETO_H_HOURS) <= as_of]
    if not ev:
        return None
    rs = np.array([x["r"] for x in ev])
    sd = max(VETO_SD_FLOOR, float(np.std(rs, ddof=1)) if len(rs) > 1 else 1.0)
    days: dict[Any, list[dict[str, Any]]] = {}
    for x in ev:
        days.setdefault(x["t0"].date(), []).append(x)
    prec, num, a, b, n_eff = 1.0 / VETO_PRIOR_SD ** 2, 0.0, 1.0, 1.0, 0.0
    last = max(x["t0"] for x in ev) + timedelta(hours=VETO_H_HOURS)
    for d, xs in days.items():
        m = len({x["symbol"] for x in xs})
        ess = m / (1 + (m - 1) * VETO_RHO)
        end = max(x["t0"] for x in xs) + timedelta(hours=VETO_H_HOURS)
        w = 0.5 ** (max(0.0, (as_of - end).total_seconds() / 86400) / tgt.half_life)
        r_d = float(np.mean([x["r"] for x in xs]))
        hit = float(np.mean([x["r"] <= 0 for x in xs]))
        prec += w * ess / sd ** 2
        num += w * ess / sd ** 2 * r_d
        if tgt.kind != "avoid":
            hit = 1 - hit
        a += w * ess * hit
        b += w * ess * (1 - hit)
        n_eff += w * ess
    mu, s_post = num / prec, 1 / math.sqrt(prec)
    claim = -1.0 if tgt.kind == "avoid" else 1.0
    return {"n_events": len(ev), "days": len(days), "mean_r_raw": float(rs.mean()), "mu_r": mu, "sd_r": s_post, "n_eff": n_eff,
            "z": max(-Z_CAP, min(Z_CAP, claim * mu / s_post)), "hit_rate": a / (a + b), "last": last, "sd_trade": sd}


# ====================================================================== posterior
def strength(mu: float, p: float) -> float:
    """Graded strength in [0, 1] of the evidence in the posterior's direction: certainty of the sign (|2P - 1|) times the
    size of the expected support per standard test relative to Z_FULL."""
    return abs(2 * p - 1) * min(1.0, abs(mu) / Z_FULL)


def posterior(tgt: Target, items: list[Item], at: datetime) -> dict[str, Any]:
    num, den, n_eff, last, by_src = tgt.z0 * PRIOR_W, PRIOR_W, 0.0, None, {}
    for it in items:
        if it.ts > at:
            continue
        w = it.w * 0.5 ** (max(0.0, (at - it.ts).total_seconds() / 86400) / tgt.half_life)
        num += w * it.z
        den += w
        n_eff += w
        by_src[it.source] = by_src.get(it.source, 0.0) + w
        last = it.ts if last is None or it.ts > last else last
    mu, sd = num / den, 1 / math.sqrt(den)
    p = _phi(mu / sd)
    return {"mu": mu, "sd": sd, "p_claim": p, "strength": strength(mu, p), "direction": "with" if p >= 0.5 else "against",
            "n_eff": n_eff, "last": last, "by_source": by_src}


def evaluate(targets: dict[str, Target], items: list[Item], as_of: datetime, ref_items: list[Item] | None = None) -> dict[str, dict[str, Any]]:
    """Posterior per target at as_of, and the drift reference at as_of - 30 days (from ref_items when given: the
    outcome track summarised as it was known then)."""
    def group(xs: list[Item]) -> dict[str, list[Item]]:
        g: dict[str, list[Item]] = {}
        for it in xs:
            g.setdefault(it.target, []).append(it)
        return g

    by_t, by_ref = group(items), group(items if ref_items is None else ref_items)
    ref = as_of - timedelta(days=DRIFT_DAYS)
    out = {}
    for tid, tgt in targets.items():
        its = by_t.get(tid, [])
        now_ = posterior(tgt, its, as_of)
        old = posterior(tgt, by_ref.get(tid, []), ref)
        moved = now_["mu"] - old["mu"]
        drift = old["n_eff"] >= DRIFT_MIN_NEFF and (abs(moved) > old["sd"] or now_["direction"] != old["direction"])
        age = (as_of - now_["last"]).total_seconds() / 86400 if now_["last"] else None
        soon = age is not None and tgt.stale_days - STALE_SOON_DAYS < age <= tgt.stale_days
        out[tid] = {**now_, "stale_soon": bool(soon), "grade_gap": tgt.z0 - now_["mu"], "mu_30d_ago": old["mu"],
                    "p_claim_30d_ago": old["p_claim"], "n_eff_30d_ago": old["n_eff"], "moved": moved, "drift": bool(drift),
                    "stale": age is None or age > tgt.stale_days, "age_days": age, "n_items": len([i for i in its if i.ts <= as_of]),
                    "kind": tgt.kind, "grade": tgt.grade, "status": tgt.status, "z0": tgt.z0, "half_life": tgt.half_life, "text": tgt.text}
    return out


# ====================================================================== update
def load_orient(path: Path | None = None) -> dict[str, dict[str, float]]:
    p = path or root() / "research" / "bias_links.yaml"
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("orient", {}) or {} if p.exists() else {}


def load_track(path: Path | None = None) -> list[str]:
    p = path or root() / "research" / "bias_links.yaml"
    return list((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("track", []) or []) if p.exists() else []


def tracked_hypotheses(status: dict[str, Any] | None, links: dict[str, list[dict[str, Any]]], extra: Iterable[str] = ()) -> list[str]:
    hs = [t["hypothesis"] for t in (status or {}).get("tests", []) if t.get("hypothesis")] + list(extra)
    for ls in links.values():
        hs += [lk["h"] for lk in ls or [] if lk.get("h")]
    return list(dict.fromkeys(hs))


def update(as_of: datetime | None = None, *, vetoes: bool = True, write: bool = True, reader: BarReader | None = None) -> dict[str, Any]:
    from ai_trader.core.time import now
    from ai_trader.research.hypotheses import registry, results

    as_of = (as_of or now()).astimezone(UTC)
    R = root()
    links = load_links()
    st_path = R / "data" / "research" / "forward_tests" / "status.json"
    status = json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists() else None
    streams = stream_statuses(as_of, R)
    all_tests = {"tests": [t for st in [status, *streams] if st for t in st.get("tests", [])]}
    targets = build_targets(rules_at(as_of), registry(), tracked_hypotheses(all_tests, links, load_track()))
    items = result_items(results(), targets, links, as_of, load_orient()) + forward_items(status, targets, as_of)
    for st in streams:
        items += forward_items(st, targets, as_of, links)
    scored: list[dict[str, Any]] = []
    outcomes: dict[str, dict[str, Any]] = {}
    ref_items = list(items)
    if vetoes:
        ev = veto_events(R / "data" / "sessions", as_of)
        scored = score_vetoes(ev, as_of, reader or lake_reader(as_of))
        for tid in sorted({r for x in scored for r in x["rules"]}):
            if tid not in targets:
                continue
            o = outcome_track(scored, targets[tid], as_of)
            if o:
                outcomes[tid] = o
                items.append(Item(tid, o["last"], o["z"], 1.0, "outcome",
                                  ref=f"{o['n_events']} blocked candidates, {o['days']} days", note=f"mean R {o['mu_r']:+.3f}"))
            old = outcome_track(scored, targets[tid], as_of - timedelta(days=DRIFT_DAYS))
            if old:   # the drift reference sees the outcome stream only as it was known 30 days ago
                ref_items.append(Item(tid, old["last"], old["z"], 1.0, "outcome", ref="30d reference"))
    res = evaluate(targets, items, as_of, ref_items)
    for tid, o in outcomes.items():
        res[tid]["outcome"] = o
    state = {"version": VERSION, "as_of": as_of.isoformat(), "params": _params(), "n_targets": len(res), "n_items": len(items),
             "n_scored_vetoes": len(scored), "streams": {st.get("source", "?"): st["as_of"] for st in streams}, "targets": res}
    if write:
        _write(state, scored)
    return state


def _params() -> dict[str, Any]:
    return {"grade_z": GRADE_Z, "prior_w": PRIOR_W, "seg_w": SEG_W, "z_cap": Z_CAP, "half_life": {"fast": HL_FAST, "slow": HL_SLOW},
            "stale_days": {"fast": STALE_FAST, "slow": STALE_SLOW}, "inconclusive_null_z": INCONCL_NULL_Z, "drift_min_neff": DRIFT_MIN_NEFF,
            "orientation_epoch": EPOCH.isoformat(), "fast_areas": sorted(FAST_AREAS), "drift_days": DRIFT_DAYS,
            "z_full": Z_FULL, "veto": {"horizon_h": VETO_H_HOURS, "cost_bps": VETO_COST_BPS, "rho": VETO_RHO, "prior_sd": VETO_PRIOR_SD}, "forward_w": FWD_W}


def _js(o: Any) -> Any:
    if isinstance(o, datetime):
        return o.isoformat()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def read_history(hist: Path) -> tuple[list[dict[str, Any]], int]:
    """history.jsonl rows that parse and carry an as_of, and the number of torn lines skipped (a non-atomic in-place
    rewrite raced by a duplicated loop left an orphan fragment at line 2 on 2026-12-12; it blocked every update until
    FEEDFIX, 2026-12-27). Torn lines are dropped from the next rewrite; the torn original is kept by hand as *.corrupt-*."""
    rows: list[dict[str, Any]] = []
    bad = 0
    if not hist.exists():
        return rows, bad
    for x in hist.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            r = json.loads(x)
        except json.JSONDecodeError:
            bad += 1
            continue
        if isinstance(r, dict) and isinstance(r.get("as_of"), str):
            rows.append(r)
        else:
            bad += 1
    return rows, bad


def _write(state: dict[str, Any], scored: list[dict[str, Any]]) -> None:
    from ai_trader.core.atomic import atomic_write_parquet, atomic_write_text, run_lock

    d = out_dir()
    d.mkdir(parents=True, exist_ok=True)
    with run_lock(d / ".write.lock") as got:
        if not got:  # another update is writing right now (duplicated loop / an agent): its files win, ours are not written
            print("[biases] another writer holds data/research/biases/.write.lock; outputs of this pass not written", flush=True)
            return
        atomic_write_text(d / "state.json", json.dumps(state, indent=1, default=_js))
        hist = d / "history.jsonl"
        rows, bad = read_history(hist)
        if bad:
            print(f"[biases] history.jsonl: skipped {bad} torn line(s); they are dropped from this rewrite", flush=True)
        rows = [r for r in rows if r.get("as_of") != state["as_of"]]
        rows.append({"as_of": state["as_of"], "version": VERSION,
                     "t": {k: [round(v["mu"], 4), round(v["p_claim"], 4), round(v["n_eff"], 3)] for k, v in state["targets"].items()}})
        rows.sort(key=lambda r: r["as_of"])
        atomic_write_text(hist, "".join(json.dumps(r) + "\n" for r in rows))
        if scored:
            import polars as pl

            atomic_write_parquet(pl.DataFrame([{**{k: v for k, v in x.items() if k != "rules"}, "rules": ",".join(x["rules"])} for x in scored]),
                                 d / "vetoes.parquet")
        atomic_write_text(root() / "research" / "live" / "BIASES.md", render_md(state))


# ====================================================================== views
def load_state(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or out_dir() / "state.json").read_text(encoding="utf-8"))


def graded(state: dict[str, Any] | None = None, include_hypotheses: bool = False) -> dict[str, dict[str, Any]]:
    """id -> {kind, strength in [0, 1], direction, p_claim, stale, drift} for the decision session."""
    st = state or load_state()
    return {k: {"kind": v["kind"], "strength": round(v["strength"], 3), "direction": v["direction"], "p_claim": round(v["p_claim"], 3),
                "stale": v["stale"], "drift": v["drift"]}
            for k, v in st["targets"].items() if include_hypotheses or v["kind"] != "hypothesis"}


def for_prompt(state: dict[str, Any] | None = None, rules: list[dict[str, Any]] | None = None, min_strength: float = 0.0) -> str:
    """One line per non-retired rule, strongest first: strength (signed: '-' = the evidence now points against the
    claim), kind, id, rule text, flags. Replaces the binary active / provisional view of rules.for_prompt."""
    st = state or load_state()
    txt = {r["id"]: r["rule"] for r in rules} if rules else {}
    rows = []
    for k, v in st["targets"].items():
        if v["kind"] == "hypothesis" or v["status"] == "retired":
            continue
        s = v["strength"] if v["direction"] == "with" else -v["strength"]
        if abs(s) < min_strength:
            continue
        flags = ",".join(f for f, on in (("stale", v["stale"]), ("drift", v["drift"])) if on)
        rows.append((-s, k, f"[{s:+.2f}] {k} ({v['kind']}, grade {v['grade']}{', ' + flags if flags else ''}): {txt.get(k, v['text'])}"))
    rows.sort()
    head = (f"# Graded biases as of {st['as_of'][:16]}Z (strength = |2 P(claim) - 1| x min(1, |mu| / 1.5) in [0, 1]; "
            "a minus sign = the evidence now points against the claim). "
            "Hard risk limits are not biases: they stay in code and cannot be graded away.")
    return "\n".join([head] + [r[2] for r in rows])


def _fmt_row(k: str, v: dict[str, Any]) -> str:
    last = v["last"][:10] if isinstance(v.get("last"), str) and v["last"] else "-"
    o = v.get("outcome")
    oc = f"{o['n_events']} / {o['mu_r']:+.2f} R / hit {o['hit_rate']:.2f}" if o else ""
    flags = " ".join(f for f, on in (("STALE", v["stale"]), ("DRIFT", v["drift"])) if on)
    return (f"| {k} | {v['kind']} | {v['grade']} | {v['p_claim']:.2f} | {v['strength']:.2f} {v['direction']} | {v['mu']:+.2f} +- {v['sd']:.2f} | "
            f"{v['moved']:+.2f} | {v['n_eff']:.1f} | {last} | {oc} | {flags} |")


def render_md(state: dict[str, Any], focus: tuple[str, ...] = ("R-PX-9", "R-VOL-1", "R-VOL-2", "R-PX-2", "R-PD-1", "R-PD-2")) -> str:
    T = {k: (v if isinstance(v.get("last"), str) or v.get("last") is None else {**v, "last": _js(v["last"])}) for k, v in state["targets"].items()}
    rules = {k: v for k, v in T.items() if v["kind"] != "hypothesis" and v["status"] != "retired"}
    hyps = {k: v for k, v in T.items() if v["kind"] == "hypothesis"}
    hdr = ("| id | kind | grade | P(claim) | strength | mu +- sd (z) | moved 30d | n_eff | last evidence | blocked outcomes (n / mean R / hit) "
           "| flags |\n|---|---|---|---|---|---|---|---|---|---|---|")
    srt = sorted(rules.items(), key=lambda kv: -kv[1]["p_claim"])
    drift = [kv for kv in srt if kv[1]["drift"]]
    stale = [k for k, v in rules.items() if v["stale"]]
    lines = [
        "# Bias ledger",
        "",
        f"_Generated by `uv run python -m ai_trader.research.biases update` ({state['version']}), as_of {state['as_of'][:16]}Z; do not edit. "
        "Each rule in [rules.yaml](../rules.yaml) is a prior (grade A/B/C -> z 2.5/1.5/0.75, worth one test) updated by recorded results "
        "(holdout weight 1, in-sample 0.5), interim forward tests and forward counterfactuals of the candidates the gate blocked, with "
        "exponential forgetting (half-life 60 d fast areas / 180 d otherwise). z units: mu = expected z of one standard test of the claim. "
        "strength = |2 P(claim) - 1| x min(1, |mu| / 1.5). DRIFT = mu moved more than one SD in 30 days; STALE = no evidence in 30 / 60 days. "
        "The ledger grades beliefs; it never changes rules.yaml or any risk limit._",
        "",
        f"{len(rules)} live rules, {len(hyps)} tracked hypotheses, {state['n_items']} evidence items, {state['n_scored_vetoes']} scored blocked candidates. "
        f"Drifting: {len(drift)}. Stale: {len(stale)} (+{sum(1 for v in rules.values() if v.get('stale_soon'))} within a week). "
        f"Evidence now against the claim (P < 0.5): {sum(1 for v in rules.values() if v['p_claim'] < 0.5)}.",
        "",
        "## Focus", "", hdr,
    ]
    lines += [_fmt_row(k, T[k]) for k in focus if k in T]
    lines += ["", "## Drifting (last 30 days)", "", hdr] + [_fmt_row(k, v) for k, v in drift[:30]]
    lines += ["", "## Weakest (lowest P(claim))", "", hdr] + [_fmt_row(k, v) for k, v in srt[::-1][:20]]
    lines += ["", "## Strongest", "", hdr] + [_fmt_row(k, v) for k, v in srt[:20]]
    lines += ["", "## Tracked hypotheses (forward statistics)", "", hdr] + [_fmt_row(k, v) for k, v in sorted(hyps.items())]
    gap = sorted(rules.items(), key=lambda kv: -kv[1]["grade_gap"])
    lines += ["", "## Grade overstates the evidence (largest prior z minus posterior mu)", "", hdr] + [_fmt_row(k, v) for k, v in gap[:20]]
    soon = sorted(k for k, v in rules.items() if v.get("stale_soon"))
    lines += ["", f"## Stale ({len(stale)})", "", ", ".join(sorted(stale)) or "-", "",
              f"## Stale within {STALE_SOON_DAYS:.0f} days without new evidence ({len(soon)})", "", ", ".join(soon) or "-", ""]
    lines += ["## All live rules", "", hdr] + [_fmt_row(k, v) for k, v in sorted(rules.items())] + [""]
    return "\n".join(lines)


# ====================================================================== CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="biases")
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("update")
    u.add_argument("--as-of", default=None)
    u.add_argument("--no-vetoes", action="store_true")
    s = sub.add_parser("show")
    s.add_argument("-n", type=int, default=15)
    sub.add_parser("prompt")
    sub.add_parser("shadow-report")
    sh = sub.add_parser("shadow")
    sh.add_argument("--recompute", action="store_true", help="sessions older than the first ledger row: recompute the ledger at their as_of")
    sh.add_argument("--since", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "update":
        st = update(_ts(a.as_of) if a.as_of else None, vetoes=not a.no_vetoes)
        T = st["targets"]
        print(f"{st['as_of']}: {st['n_targets']} targets, {st['n_items']} items, {st['n_scored_vetoes']} scored vetoes; "
              f"drift {sum(v['drift'] for v in T.values())}, stale {sum(v['stale'] for v in T.values())}")
    elif a.cmd == "show":
        st = load_state()
        T = sorted(((k, v) for k, v in st["targets"].items() if v["kind"] != "hypothesis"), key=lambda kv: kv[1]["p_claim"])
        for k, v in T[: a.n] + [("...", None)] + T[-a.n:]:
            flags = ("DRIFT " if v and v["drift"] else "") + ("STALE" if v and v["stale"] else "")
            print(k if v is None else f"{k:12s} P {v['p_claim']:.2f} mu {v['mu']:+.2f} n_eff {v['n_eff']:.1f} {flags}")
    elif a.cmd == "shadow-report":
        from ai_trader.research.bias_shadow import report_lines

        print(chr(10).join(report_lines()))
    elif a.cmd == "shadow":
        from ai_trader.core.time import now
        from ai_trader.research.bias_shadow import backfill, score

        t = now()
        done = backfill(t, recompute=a.recompute, since=_ts(a.since) if a.since else None)
        sc = score(t)
        print(f"shadow: {len(done)} sessions backfilled, {len(sc)} candidates scored")
    else:
        print(for_prompt())


if __name__ == "__main__":
    main()


__all__ = ["Item", "Target", "update", "graded", "for_prompt", "row_z", "posterior", "outcome_track", "score_event", "veto_events"]
