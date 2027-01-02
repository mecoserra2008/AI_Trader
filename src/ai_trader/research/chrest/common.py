"""CHREST part 2 shared pieces (IDEATION-24 2027-01-02c, commit 53d0c0d, programme 4 CHREST; charter v4): the challenge card's zone
point L_zone replayed point in time from 1h bars with the desk's frozen SRZ functions (research.srz.zones: iterate / cluster / nearest /
zone_features; the card's rule in desk.challenge.build_card: ZONE_SIG1H, ZONE_CONF), the zone series per symbol on its 4h close grid,
guarded writes, the RB-1 gate, the captured appends (diary, results) and the ledger helpers.

Ids: D-LZONE-P (descriptive premise), MEC-LZONE-R72 (mechanical, prior 0.200: D_Z = mean R72(Z on) - mean R72(Z off) < 0 below the
calibrated line in E2 and E3; E1 an arm; HO reported) and, where the premise's holdout power is below 0.5, MEC-LZONE-R72-L.

The card's zone point (desk.challenge.build_card, challenge3d.v1):
  zc = research.srz.card.zone_card(sym, as_of): 1h bars with close <= as_of (210 days), sig_1 = the desk sigma (market_frame 1h,
       sigma_risk_next of the last closed bar), levels = zones.iterate(...) at the last closed hour g, zones = zones.cluster(levels,
       log close_g, sig_1), per side the n = 2 nearest zones with d_near > 0 (zones.nearest);
  key = 'below' for a short, 'above' for a long (the favourable side, ahead of the trade);
  L_zone = 1 iff any of those two zones has round(d_near, 2) <= ZONE_SIG1H (2.0) and confluence >= ZONE_CONF (2); 0 otherwise; not scored
       (absent) when zc has a status (fewer than 720 1h bars, no sigma).
Replica (zone_walk): one walk of zones.iterate over the symbol's whole 1h history (as the SRZ research's build.symbol_rows), emitting at
every 4h close; sig_1 = robust_bc sigma_risk_next from research.frame.market_frame on the same 1h bars (the stop-sigma spec forced to
robust_bc, the spec in force before 2026-12-11); the zone card's 210-day window is replaced by the full history (vecopen leg warm-up
and the 4h / 1d swing lists are the only window-dependent pieces; D-LZONE-P measures the agreement with the frozen zone_card itself).
Every zone kind is bars-only (swings, prior period extremes, period opens, vecopen legs, 1h-volume profiles, round numbers): no flow.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.edge19 import common as E19
from ai_trader.research.edge20 import common as E20

jsonable = E19.jsonable
sha_file = E19.sha_file
holm = E19.holm
sidak = E19.sidak
origin_text = E19.origin_text

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "chrest"
CAP = OUT / "append"
VERSION = "chrest.v1"
PROGRAMME = "CHREST"
SEED = 20270302
H1_MS = 3_600_000
HOUR_US = 3_600_000_000
N_NEAR = 2
NO, YES, NA = 0, 1, -1

FAMILY = {"D-LZONE-P": "DESKAUD", "MEC-LZONE-R72": "DESKAUD", "MEC-LZONE-R72-L": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"MEC-LZONE-R72": 0.200, "MEC-LZONE-R72-L": 0.200}


# ============================================================================ the card's rule
def card_rule(zones: list[dict]) -> int:
    """desk.challenge.build_card's zone_near on one side's stored zone list (d_sigma already rounded to 2)."""
    from ai_trader.desk import challenge as CH

    hits = [z for z in zones if z.get("d_sigma") is not None and z["d_sigma"] <= CH.ZONE_SIG1H and (z.get("confluence") or 0) >= CH.ZONE_CONF]
    return int(bool(hits))


# ============================================================================ sigma and vol state on a 1h bar set
class BarStand:
    """Read-only Lake stand-in over one symbol's 1h bars (ts ms, o, h, l, c, v, turnover): bars() for market_frame (as cryeq.cap._Stand)
    and read_asof('bars', ...) for srz.build.lake_1h (used only to call the frozen zone_card on Binance bars in D-LZONE-P)."""

    def __init__(self, b1: pl.DataFrame):
        from ai_trader.research.cryeq.cap import _Stand

        self._s = _Stand(b1)

    def bars(self, symbol, freq, as_of, *, price_type="last", start=None, venue="bybit"):
        return self._s.bars(symbol, freq, as_of, price_type=price_type, start=start, venue=venue)

    def read_asof(self, table, known_by, symbols=None, start=None, end=None, filters=None, columns=None):
        if table != "bars" or (filters or {}).get("freq", "1h") != "1h":
            raise ValueError("BarStand serves 1h bars only")
        x = self._s.f["1h"].filter(pl.col("known_ts") <= known_by)
        if start is not None:
            x = x.filter(pl.col("event_ts") >= start)
        if end is not None:
            x = x.filter(pl.col("event_ts") < end)
        return x.select(columns) if columns else x


def sigma_series(b1: pl.DataFrame, as_of: datetime, lake=None, sym: str = "X") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(close ms, robust_bc sigma_risk_next, v0 vol code 0 / 1 / 2 / NaN) per 1h bar: research.frame.market_frame on the bars (a BarStand
    unless `lake` is given), the stop sigma forced to robust_bc; regimes.label for the v0 vol state (the card's _desk_sigma_and_vol)."""
    from ai_trader.research.frame import market_frame
    from ai_trader.research.regimes import label
    from ai_trader.risk import sigma as SG

    lk = lake if lake is not None else BarStand(b1)
    tok = SG._FORCE_RBC.set(True)
    try:
        f = market_frame(sym, "1h", as_of, funding=False, oi=False, lake=lk)
    finally:
        SG._FORCE_RBC.reset(tok)
    if f.height == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    f = f.sort("event_ts")
    lab = label(f, bar_hours=1.0)
    cm = lab["close_ts"].dt.epoch("ms").to_numpy().astype(np.int64)
    s = lab["sigma_risk_next"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    v = np.asarray([{"low": 0.0, "normal": 1.0, "high": 2.0}.get(x, np.nan) for x in lab["vol_state"].to_list()], float)
    return cm, s, v


# ============================================================================ the zone walk
def zone_walk(b1: pl.DataFrame, emit_close_ms: np.ndarray, sig_cm: np.ndarray, sig: np.ndarray, v0: np.ndarray | None = None,
              model: dict | None = None) -> dict:
    """The zone point's inputs at every close in emit_close_ms (the close of the 1h bar opening one hour earlier), both sides.

    Returns arrays aligned with emit_close_ms: z_up / z_dn (1 / 0; -1 = not scored: no bar, fewer than 720 bars before, no sigma),
    for each side the first hit zone's d (d_near), confluence, width (sig_1) and, with `model`, its SRZ hold probability (the zone card's
    hold model, as if touched now), the nearest zone's d and confluence, and sig_1 / c0."""
    from ai_trader.desk import challenge as CH
    from ai_trader.research.srz import zones as Z

    emit_close_ms = np.asarray(emit_close_ms, np.int64)
    ne = len(emit_close_ms)
    out = {k: np.full(ne, NA, np.int8) for k in ("z_up", "z_dn")}
    for sd in ("up", "dn"):
        for k in ("d_hit", "w_hit", "ph_hit", "pn_hit", "d_near1"):
            out[f"{k}_{sd}"] = np.full(ne, np.nan)
        for k in ("c_hit", "c_near1", "n_hit"):
            out[f"{k}_{sd}"] = np.zeros(ne, np.int8)
    out["s1"], out["c0"] = np.full(ne, np.nan), np.full(ne, np.nan)
    if b1.height == 0 or ne == 0:
        return out
    ts = b1["ts"].to_numpy().astype(np.int64)
    t0_ms = int(ts.min())
    n = int((int(ts.max()) - t0_ms) // H1_MS) + 1
    O, H, L, Cl, V = (np.full(n, np.nan) for _ in range(5))
    gi = (ts - t0_ms) // H1_MS
    for arr, c in ((O, "o"), (H, "h"), (L, "l"), (Cl, "c"), (V, "v")):
        arr[gi] = b1[c].cast(pl.Float64).to_numpy()
    ok_l = (L > 0) & (H >= L)                       # srz.build.lake_1h's filter
    for arr in (O, H, L, Cl, V):
        arr[~ok_l] = np.nan
    cnt = np.cumsum(np.isfinite(Cl))
    g_of = (emit_close_ms - H1_MS - t0_ms) // H1_MS
    sig_at = dict(zip(np.asarray(sig_cm, np.int64).tolist(), np.asarray(sig, float).tolist(), strict=True))
    v_at = dict(zip(np.asarray(sig_cm, np.int64).tolist(), np.asarray(v0, float).tolist(), strict=True)) if v0 is not None else {}
    row_of = {}
    for r, g in enumerate(g_of):
        if 0 <= g < n and math.isfinite(Cl[g]) and cnt[g] >= 24 * 30:
            row_of.setdefault(int(g), []).append(r)
    if not row_of:
        return out
    hn = model["hold"]["names"] if model else None
    for g, levels in Z.iterate(t0_ms * 1000, O, H, L, Cl, V, sorted(row_of)):
        c0 = math.log(Cl[g])
        cm = t0_ms + (g + 1) * H1_MS
        s1 = sig_at.get(cm, np.nan)
        rows = row_of[g]
        if not (s1 and math.isfinite(s1) and s1 > 0):
            continue
        zs = Z.cluster(levels, c0, s1)
        mv4 = c0 - math.log(Cl[g - 4]) if g >= 4 and math.isfinite(Cl[g - 4]) else 0.0
        vv = v_at.get(cm, np.nan)
        rec = {}
        for side, sd in ((1, "up"), (-1, "dn")):
            near = Z.nearest(zs, c0, side, N_NEAR, 0.0, s1)
            feats = [Z.zone_features(z, g, c0, s1, H, L) for z in near]
            hits = [f for f in feats if round(f["d_near"], 2) <= CH.ZONE_SIG1H and f["conf"] >= CH.ZONE_CONF]
            rec[f"z_{sd}"] = int(bool(hits))
            rec[f"n_hit_{sd}"] = len(hits)
            rec[f"d_near1_{sd}"] = feats[0]["d_near"] if feats else np.nan
            rec[f"c_near1_{sd}"] = feats[0]["conf"] if feats else 0
            if hits:
                f = hits[0]
                rec[f"d_hit_{sd}"], rec[f"c_hit_{sd}"], rec[f"w_hit_{sd}"] = f["d_near"], f["conf"], f["width"]
                if model:
                    rec[f"ph_hit_{sd}"], rec[f"pn_hit_{sd}"] = hold_prob(model, hn, f, side, mv4, s1, vv, cm)
        for r in rows:
            out["s1"][r], out["c0"][r] = s1, c0
            for k, v in rec.items():
                out[k][r] = v
    return out


def hold_prob(model: dict, hn: list[str], f: dict, side: int, mv4: float, s1: float, v0: float, origin_ms: int) -> tuple[float, float]:
    """The zone card's P(hold | touched now) and its geometric null for one zone (srz.card.zone_card's xv, hold_prob_X)."""
    from ai_trader.research.srz import card as SC
    from ai_trader.research.srz import fit as F

    origin_us = origin_ms * 1000
    w = f["width"]
    p_null = (w + F.O.B_SIG) / (w + 2 * F.O.B_SIG)
    hr = (origin_us // HOUR_US) % 24
    dow = ((origin_us // (24 * HOUR_US)) + 3) % 7
    xv = {"conf": min(f["conf"], 4) - 1, "first": float(f["ptests"] == 0), "vol_low": float(v0 == 0), "vol_high": float(v0 == 2),
          "speed": float(np.clip(side * mv4 / (2 * s1), -4, 4)), "weekend": float(dow >= 5), "up": float(side > 0),
          "log_w": math.log(w + 0.05), "d": f["d_near"], "hb_6": float(6 <= hr < 12), "hb_12": float(12 <= hr < 18), "hb_18": float(hr >= 18)}
    ph = float(SC.hold_prob_X(model, np.array([[xv[k] for k in hn]]), np.array([F.logit(p_null)]), hn)[0])
    return ph, float(p_null)


def state_zone(zs: dict, idx: np.ndarray, side: np.ndarray) -> np.ndarray:
    """L_zone per state from a symbol's side-free zone series: z_up for longs, z_dn for shorts (-1 = not scored)."""
    up, dn = zs["z_up"][idx], zs["z_dn"][idx]
    return np.where(np.asarray(side) > 0, up, dn).astype(np.int8)


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/chrest" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/chrest/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def save(name: str, obj) -> Path:
    p = guard(OUT / name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def log(*a) -> None:
    print(datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def gate() -> dict:
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("CHREST: premise.json missing (run D-LZONE-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"CHREST: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"CHREST: input {rel} changed since the premise (RB-1)")
    return pr


def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("CHREST",)) -> dict:
    """ai_trader.research.diary.entry, then only this entry's block and index line are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as DI

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = DI.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    md = d / f"{datetime.fromisoformat(row['ts']):%Y-%m-%d}.md"
    with md.open("rb") as f:
        f.seek(s_md if md.name == f"{now():%Y-%m-%d}.md" else 0)
        b_md = f.read()
    with ix.open("rb") as f:
        f.seek(s_ix)
        b_ix = f.read()
    head = f"## {row['ts'][11:16]} UTC [{kind}] {title}".encode()
    i = b_md.find(head)
    if i < 0:
        raise RuntimeError("diary capture: own entry not found; stop and rebuild by hand")
    j = b_md.find(b"\n## ", i + 1)
    blk = b_md[i:] if j < 0 else b_md[i:j + 1]
    lines_ = [ln for ln in b_ix.splitlines(keepends=True) if json.loads(ln).get("ts") == row["ts"] and json.loads(ln).get("title") == title]
    if len(lines_) != 1:
        raise RuntimeError("diary capture: own index line not found exactly once; stop and rebuild by hand")
    _append(f"{md.name}.append", blk)
    _append("index.jsonl.append", lines_[0])
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    from ai_trader.research import hypotheses as H

    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("programme", PROGRAMME)
    m.setdefault("version", VERSION)
    reg = registry if registry is not None else origin_registry()
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = old
    _append("results.append", (json.dumps(row, default=float) + "\n").encode("utf-8"))
    return row


def ledger_root() -> Path:
    root = Path(os.environ.get("CHREST_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "chrest_ledger_root"))
    for rel in ("research/hypotheses.yaml", "research/hypotheses_results.jsonl", "research/ledger/trials.yaml",
                "research/ledger/forward_reads.yaml"):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(origin_text(rel), encoding="utf-8", newline="\n")
    return root


def n_trials(family: str, as_of: str = "2027-01-02") -> int:
    from ai_trader.research import ledger as L

    return L.n_trials(family, as_of=as_of, root=ledger_root())


def ledger_family(label: str) -> str:
    from ai_trader.research import ledger as L

    return L.family_of(label, root=ledger_root())
