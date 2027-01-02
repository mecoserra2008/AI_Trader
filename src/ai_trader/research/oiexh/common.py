"""OIEXH shared pieces (IDEATION-22 2027-01-02a, commit f450e59, programme 6 OIEXH; charter v4): constants, the card's OI class
replica (checked against the desk's frozen challenge.oi_features / sigma_1h / oi_class), the open-state panel, R72, the two-class
contrast with its clustered t, guarded writes, the RB-1 gate and the captured appends (FCROWD's helpers, imported).

Ids: D-OIEXH-P (premise, descriptive), MEC-OIEXH-R72 (mechanical, prior 0.233: at the 4h closes of open spec A positions open
>= 24 h, mean R72 of 'exhausting' states - mean R72 of 'fuelled' states < 0), OVL-OIEXH-EXIT-WS16 (overlay, prior 0.03: exit at the
first 4h close, >= 24 h after entry, whose state is 'exhausting', vs the signal exit, identical entries) and, where the premise's
holdout power is below 0.5, their IP-1 later reads MEC-OIEXH-R72-L / OVL-OIEXH-EXIT-WS16-L.

The card rule as coded (src/ai_trader/desk/challenge.py, challenge3d.v1, read only):
  Data.oi          Bybit /v5/market/open-interest, intervalTime 1h, limit 200 (the last 200 hourly snapshots; known at the fetch).
  Data.bars_1h     the lake's Bybit 1h bars, read_asof(as_of), event_ts >= as_of - 200 d (REST fallback when stale).
  build_card       'no 1h bars' when fewer than 30 bars; s24 = sigma_1h(b1) x sqrt(24) (sd, ddof 1, of the log returns of the last
                   169 closes; None when <= 10 returns or 0).
  oi_features      OI rows with event_ts <= as_of and known_ts <= as_of (>= 5, else 'no OI'); t1 = the last snapshot; p1 = the close
                   of the 1h bar whose close_ts == t1, else b1's last close; for h in 4 / 24 / 72: prev = the last snapshot <= t1 - h
                   (within the fetched rows), dln_oi_h = round(ln(oi_t1 / oi_prev), 4), dln_px_h = round(ln(p1 / p0), 4) with p0 the
                   close of the bar whose close_ts == prev (None if absent); any |dln_oi_h| > OI_SUSPECT (1.0) -> dln_oi_24h not
                   scored; fav_sig_24h = round(side x dln_px_24h / s24, 3).
  oi_class         |dln_oi| < OI_MIN (0.01) or |fav| < MOVE_MIN_SIG (0.5) -> neutral; fav > 0: OI up 'fuelled' (0 pts), OI down
                   'exhausting' (1 pt); fav < 0: OI down 'covering', OI up 'building against' (1 pt each).

History proxy (ideation PS-1 proxy rule (b)): Binance bn1h `oi` (casclong: the relx binance_metrics_5m sum_open_interest snapshot
taken on the hour, row ts = the snapshot time) for the card's Bybit OI, and the stream's own Binance 1h bars (bn_stream's screened
path) for the card's Bybit bars. Point in time: a snapshot at T is known at T + 5 min (Binance metrics), so at a 4h close t the
last usable snapshot is t - 1 h; the state is read AS OF the close t (1 h older OI than a card run at t + 15 min; disclosed).

Inputs are read-only: EDGE20's frozen stream (edge20.book.stream / walk), the desk's challenge module (imported, never edited),
FCROWD's frozen funding and exit helpers (imported), bn1h files, the lake's Bybit 1h OI and bars (RB-1 on stored cards; read only),
data/desk/challenge/*.json. Derived data go to data/research/oiexh/ (guarded, < 20 MB). Nothing is downloaded or deleted; no lake
write; config/, crates/, desk code, desk loops, the engine and gates are read at most. Principle 1: no LLM decision is evaluated.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.edge19 import common as E19
from ai_trader.research.edge20 import common as E20
from ai_trader.research.fcrowd import common as FC

jsonable = E19.jsonable
sha_file = E19.sha_file
holm = E19.holm
sidak = E19.sidak
origin_text = E19.origin_text
t_stat = E20.t_stat
boot_worlds = E20.boot_worlds
design_thresholds = E20.design_thresholds
block_ids = E20.block_ids
ms = E20.ms
iso = E20.iso
verdicts = E20.verdicts

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "oiexh"
CAP = OUT / "append"
VERSION = "oiexh.v1"
PROGRAMME = "OIEXH"
SEED = 20270202
DAY, H1, H4 = E20.DAY, E20.H1, E20.H4
ERAS, SEGS, CUT, BN_END = E20.ERAS, E20.SEGS, E20.CUT, E20.BN_END
IS = ("E2", "E3")                               # the ideation's IS eras (2023-24H1, 2024H2-26H1); E1 an arm (58 % OI coverage)
IS_ALL = ("E1", "E2", "E3")
BLOCK_D = E20.BLOCK_D                           # 30-day blocks
BN1H = ROOT / "data" / "research" / "casclong" / "bn1h"
CARD_DIR = ROOT / "data" / "desk" / "challenge"
OI_PRINTS = 200                                 # Data.oi -> Bybit open_interest(1h, limit 200)
OI_KNOWN_LAG = 5 * 60_000                       # Binance metrics snapshot at T known at T + 5 min
BAR_DAYS = 200                                  # Data.bars_1h(days=200)
MIN_AGE_H = 24                                  # the ideation: states of positions open >= 24 h
H_R72 = 72
NA, NEU, FUEL, EXH, COV, BLD = 0, 1, 2, 3, 4, 5
LABELS = {NA: "n/a", NEU: "neutral", FUEL: "fuelled", EXH: "exhausting", COV: "covering", BLD: "building against"}
# PS-1(d) placebo-structure worlds: every symbol's OI-change series shifted by the same whole number of days (>= 90, circular over
# the symbol's OI span); the price side of the class stays real.
N_PLACEBO = 40
N_PLACEBO_OOD = 20                              # fresh shifts for the out-of-design check
PLACEBO_MIN_D = 90
N_BOOT_PLACEBO = 250
REPAIR_B = (30, 90)                             # circular re-pairing worlds: >= 95 % of re-paired states >= B days apart
N_REPAIR_GRID = 400
N_PERM = 99                                     # the ideation's within-trade 30-day-block label permutation (companion)
EFFECTS_MEC = (0.10, 0.20, 0.30)                # IP-1 effects on D (R72 units); pre-stated 0.20
EFFECT_MEC = 0.20
EFFECTS_OVL = (0.05, 0.10, 0.25, 0.50)
EFFECT_OVL = 0.05

FAMILY = {"D-OIEXH-P": "DESKAUD", "MEC-OIEXH-R72": "DESKAUD", "MEC-OIEXH-R72-L": "DESKAUD",
          "OVL-OIEXH-EXIT-WS16": "TRISK", "OVL-OIEXH-EXIT-WS16-L": "TRISK"}
LEDGER = {"DESKAUD": "FORECAST", "TRISK": "TREND_OVERLAY"}
PRIOR = {"MEC-OIEXH-R72": 0.233, "MEC-OIEXH-R72-L": 0.233, "OVL-OIEXH-EXIT-WS16": 0.03, "OVL-OIEXH-EXIT-WS16-L": 0.03}
KIND = {"MEC-OIEXH-R72": "mechanical", "OVL-OIEXH-EXIT-WS16": "overlay"}

load_funding = FC.load_funding
trade_marks = FC.trade_marks
exit_r = FC.exit_r
first_fire = FC.first_fire


# ============================================================================ the card's OI class (replica)
def load_oi(sym: str) -> dict | None:
    """bn1h hourly OI snapshots (ts = snapshot time, ms), positive values only; known at ts + 5 min."""
    import polars as pl

    p = BN1H / f"{sym}.parquet"
    if not p.is_file():
        return None
    f = pl.read_parquet(p, columns=["ts", "oi"]).filter(pl.col("oi").is_not_null() & (pl.col("oi") > 0)).unique("ts", keep="last").sort("ts")
    if f.height == 0:
        return None
    ts = f["ts"].to_numpy().astype(np.int64)
    return {"ts": ts, "known": ts + OI_KNOWN_LAG, "oi": f["oi"].to_numpy().astype(float)}


def _r(x, nd: int):
    from ai_trader.desk import challenge as CH

    return CH._r(x, nd)


def card_series(as_of_ms: np.ndarray, oi: dict | None, path: dict) -> dict:
    """The card's OI block at each as_of (ms), side-free: dln24 (rounded 4; NaN when not scored: no OI, no prev, or OI_SUSPECT),
    suspect (bool), dpx24 (rounded 4; NaN when absent), s24 (NaN when None), bars_ok (>= 30 1h bars in the 200-day window),
    oi_ok (>= 5 OI rows known). A replica of challenge.build_card / oi_features / sigma_1h on (oi, path)."""
    from ai_trader.desk import challenge as CH

    t_all = np.asarray(as_of_ms, np.int64)
    n = len(t_all)
    out = {"dln24": np.full(n, np.nan), "suspect": np.zeros(n, bool), "dpx24": np.full(n, np.nan), "s24": np.full(n, np.nan),
           "bars_ok": np.zeros(n, bool), "oi_ok": np.zeros(n, bool)}
    pts = np.asarray(path["ts"], np.int64)
    bcl = pts + H1
    bc = np.asarray(path["c"], float)
    kb_all = np.searchsorted(bcl, t_all, side="right") - 1
    ks_all = np.searchsorted(pts, t_all - BAR_DAYS * DAY, side="left")
    if oi is not None:
        ots, oval = oi["ts"], oi["oi"]
        j_all = np.searchsorted(oi["known"], t_all, side="right") - 1
    for i in range(n):
        kb, ks = int(kb_all[i]), int(ks_all[i])
        if kb - ks + 1 < 30:
            continue
        out["bars_ok"][i] = True
        c = bc[max(ks, kb - CH_TAIL):kb + 1]
        r = np.diff(np.log(c))
        r = r[np.isfinite(r)]
        s1 = float(np.std(r, ddof=1)) if len(r) > 10 else None
        s24 = s1 * math.sqrt(24) if s1 else None
        if s24 is not None:
            out["s24"][i] = s24
        if oi is None:
            continue
        j = int(j_all[i])
        a = max(0, j - OI_PRINTS + 1)
        if j < 0 or j - a + 1 < 5:
            continue
        out["oi_ok"][i] = True
        t1 = int(ots[j])
        ii = int(np.searchsorted(bcl, t1, side="left"))
        p1 = float(bc[ii]) if (ks <= ii <= kb and bcl[ii] == t1) else float(bc[kb])
        dln, dpx = {}, {}
        for h in (4, 24, 72):
            pj = int(np.searchsorted(ots, t1 - h * H1, side="right")) - 1
            if pj < a or not p1:
                continue
            dln[h] = _r(math.log(float(oval[j]) / float(oval[pj])), 4) if oval[pj] else None
            i0 = int(np.searchsorted(bcl, int(ots[pj]), side="left"))
            p0 = float(bc[i0]) if (ks <= i0 <= kb and bcl[i0] == ots[pj]) else None
            dpx[h] = _r(math.log(p1 / p0), 4) if p0 else None
        bad = [h for h in (4, 24, 72) if dln.get(h) is not None and abs(dln[h]) > CH.OI_SUSPECT]
        if bad:
            out["suspect"][i] = True
        elif dln.get(24) is not None:
            out["dln24"][i] = dln[24]
        if dpx.get(24) is not None:
            out["dpx24"][i] = dpx[24]
    return out


CH_TAIL = 168                                   # sigma_1h(b1, n=168): tail(n + 1) closes


def fav_of(dpx24: np.ndarray, s24: np.ndarray, side: int | np.ndarray) -> np.ndarray:
    """fav_sig_24h = round(side x dln_px_24h / s24, 3) (Python round, as challenge._r); NaN when an input is missing."""
    dp, sg = np.asarray(dpx24, float), np.asarray(s24, float)
    sd = np.broadcast_to(np.asarray(side, float), dp.shape)
    out = np.full(dp.shape, np.nan)
    ok = np.isfinite(dp) & np.isfinite(sg) & (sg != 0)
    for k in np.flatnonzero(ok):
        out[k] = round(float(sd[k]) * float(dp[k]) / float(sg[k]), 3)
    return out


def klass(fav: np.ndarray, dln: np.ndarray) -> np.ndarray:
    """challenge.oi_class as integer codes (NA / NEU / FUEL / EXH / COV / BLD), vectorised; checked against the frozen function."""
    from ai_trader.desk import challenge as CH

    f, d = np.asarray(fav, float), np.asarray(dln, float)
    out = np.full(f.shape, NA, np.int8)
    ok = np.isfinite(f) & np.isfinite(d)
    neu = ok & ((np.abs(d) < CH.OI_MIN) | (np.abs(f) < CH.MOVE_MIN_SIG))
    live = ok & ~neu
    out[neu] = NEU
    out[live & (f > 0) & (d > 0)] = FUEL
    out[live & (f > 0) & ~(d > 0)] = EXH
    out[live & ~(f > 0) & (d < 0)] = COV
    out[live & ~(f > 0) & ~(d < 0)] = BLD
    return out


def klass_frozen(fav: float | None, dln: float | None) -> int:
    from ai_trader.desk import challenge as CH

    lab = CH.oi_class(fav, dln)[1]
    for k, v in LABELS.items():
        if lab.startswith(v if v != "n/a" else "n/a"):
            return k
    raise ValueError(lab)


def shift_series(x: np.ndarray, valid: np.ndarray, shift_days: int) -> np.ndarray:
    """x rolled by 6 x shift_days 4h closes, circular over the span of `valid` (first .. last True); NaN outside."""
    q = np.full(len(x), np.nan)
    ok = np.flatnonzero(valid)
    if len(ok) == 0:
        return q
    seg = np.asarray(x, float)[ok[0]:ok[-1] + 1]
    q[ok[0]:ok[-1] + 1] = np.roll(seg, 6 * int(shift_days) % len(seg))
    return q


# ============================================================================ states and R72
def r72(tr: dict, d: dict, idx: np.ndarray) -> np.ndarray:
    """R72 at 4h closes idx of an open position (H-CH3D-1's unit): side x (ln P_x - ln P_t) / |ln(stop / entry)|, P_t = the 4h close,
    P_x = the stop if a 1h bar opening at or after t and ending by t + 72 h touches it (the bar's open if it gapped through), else the
    close of the last 1h bar ending by t + 72 h; the rule exit is ignored. NaN when the 1h path does not reach t + 72 h."""
    p = d["path"]
    ts = np.asarray(p["ts"], np.int64)
    end = ts + H1
    lo_, hi_, op, cl = (np.asarray(p[k], float) for k in ("l", "h", "o", "c"))
    side, e, st = int(tr["side"]), float(tr["entry"]), float(tr["stop"])
    den = abs(math.log(st / e))
    cm = np.asarray(d["close_ms"], np.int64)
    px = np.asarray(d["close"], float)
    out = np.full(len(idx), np.nan)
    last_end = int(end[-1]) if len(end) else -1
    for k, i in enumerate(np.asarray(idx, np.int64)):
        t = int(cm[i])
        t2 = t + H_R72 * H1
        if last_end < t2:
            continue
        i0 = int(np.searchsorted(ts, t, side="left"))
        i1 = int(np.searchsorted(end, t2, side="right"))
        if i1 <= i0:
            continue
        hit = np.flatnonzero(lo_[i0:i1] <= st) if side > 0 else np.flatnonzero(hi_[i0:i1] >= st)
        if len(hit):
            j = i0 + int(hit[0])
            gap = (side > 0 and op[j] < st) or (side < 0 and op[j] > st)
            x = float(op[j]) if gap else st
        else:
            x = float(cl[i1 - 1])
        out[k] = side * (math.log(x) - math.log(float(px[i]))) / den
    return out


def state_idx(tr: dict, d: dict, end_ms: int = BN_END) -> np.ndarray:
    """4h closes t with t - entry >= 24 h, t strictly before the trade's own exit (open trades: closes before end_ms)."""
    cm = np.asarray(d["close_ms"], np.int64)
    own = end_ms if tr.get("exit_ms") is None else min(int(tr["exit_ms"]), end_ms)
    t0 = int(np.searchsorted(cm, int(tr["entry_ms"]) + MIN_AGE_H * H1, side="left"))
    t1 = int(np.searchsorted(cm, own, side="left"))
    return np.arange(t0, max(t0, t1))


def panel(st: dict, trades: list[dict], series: dict, with_r72: bool = True, end_ms: int = BN_END) -> dict:
    """The open-state panel: one row per (trade, 4h close) state; arrays sym, trade, t, side, fav, dln, lab, R72 (optional), idx."""
    cols = {k: [] for k in ("trade", "t", "side", "fav", "dln", "idx", "R72", "sym")}
    syms = st["symbols"]
    for n, tr in enumerate(trades):
        s = tr["symbol"]
        d, se = st["data"][s], series[s]
        ix = state_idx(tr, d, end_ms)
        if len(ix) == 0:
            continue
        side = int(tr["side"])
        cols["trade"].append(np.full(len(ix), n))
        cols["sym"].append(np.full(len(ix), syms.index(s)))
        cols["t"].append(np.asarray(d["close_ms"], np.int64)[ix])
        cols["side"].append(np.full(len(ix), side))
        cols["fav"].append(fav_of(se["dpx24"][ix], se["s24"][ix], side))
        cols["dln"].append(se["dln24"][ix])
        cols["idx"].append(ix)
        cols["R72"].append(r72(tr, d, ix) if with_r72 else np.full(len(ix), np.nan))
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    for k in ("trade", "t", "side", "idx", "sym"):
        out[k] = out[k].astype(np.int64)
    out["lab"] = klass(out["fav"], out["dln"])
    return out


def era_of(t: np.ndarray) -> np.ndarray:
    e = np.full(len(t), "", dtype=object)
    for k, (lo, hi) in ERAS.items():
        e[(t >= lo) & (t < hi)] = k
    return e


# ============================================================================ the contrast and its clustered t
def contrast_blocks(blk: np.ndarray, lab: np.ndarray, y: np.ndarray, G: int, a: int = EXH, b: int = FUEL) -> np.ndarray:
    """(4, G) per-block nA, sA, nB, sB over states with finite y (blk = 0 .. G-1)."""
    ok = np.isfinite(y)
    ma, mb = ok & (lab == a), ok & (lab == b)
    return np.vstack([np.bincount(blk[ma], minlength=G), np.bincount(blk[ma], weights=y[ma], minlength=G),
                      np.bincount(blk[mb], minlength=G), np.bincount(blk[mb], weights=y[mb], minlength=G)]).astype(float)


def contrast_t(nA, sA, nB, sB) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise D = SA / NA - SB / NB and t = D / se, se from the linearised per-block influence
    z_g = (sA_g - mA nA_g) / NA - (sB_g - mB nB_g) / NB (CR1 over blocks: se = sqrt(G / (G - 1) sum z^2))."""
    nA, sA, nB, sB = (np.atleast_2d(np.asarray(x, float)) for x in (nA, sA, nB, sB))
    G = nA.shape[1]
    NA_, NB_ = nA.sum(1), nB.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mA, mB = sA.sum(1) / NA_, sB.sum(1) / NB_
        D = mA - mB
        z = (sA - mA[:, None] * nA) / NA_[:, None] - (sB - mB[:, None] * nB) / NB_[:, None]
        se = np.sqrt(G / max(G - 1, 1) * (z * z).sum(1))
        t = np.where(se > 0, D / se, np.nan)
    return D, t


def centred(cb: np.ndarray) -> np.ndarray:
    """Per-block sums centred so that both classes' pooled means are 0 (a null world's raw material)."""
    nA, sA, nB, sB = cb
    mA = sA.sum() / nA.sum() if nA.sum() else 0.0
    mB = sB.sum() / nB.sum() if nB.sum() else 0.0
    return np.vstack([nA, sA - mA * nA, nB, sB - mB * nB])


def resample_t(cc: np.ndarray, n_world: int, rng, delta: float = 0.0) -> np.ndarray:
    """t of block-resampled worlds from centred block sums cc (4, G); delta added to class A's per-state mean (power)."""
    G = cc.shape[1]
    idx = rng.integers(0, G, size=(n_world, G))
    nA, sA, nB, sB = (cc[k][idx] for k in range(4))
    return contrast_t(nA, sA + delta * nA, nB, sB)[1]


def perm_within(groups: np.ndarray, lab: np.ndarray, y: np.ndarray, rng, n_perm: int = N_PERM) -> np.ndarray:
    """The ideation's null: labels permuted within each (trade, 30-day block) group; D of each permutation (simple difference of
    means of A and B over finite y)."""
    ok = np.isfinite(y)
    g, lb, yy = groups[ok], lab[ok], y[ok]
    order = np.argsort(g, kind="stable")
    g, lb, yy = g[order], lb[order], yy[order]
    out = np.full(n_perm, np.nan)
    for k in range(n_perm):
        p = np.lexsort((rng.random(len(g)), g))
        lp = lb[p]
        a, b = lp == EXH, lp == FUEL
        if a.any() and b.any():
            out[k] = yy[a].mean() - yy[b].mean()
    return out


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/oiexh" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/oiexh/)")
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
    """RB-1: refuse to run a test before premise.json exists with every check passed and the input files unchanged."""
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("OIEXH: premise.json missing (run the premise D-OIEXH-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"OIEXH: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"OIEXH: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("OIEXH",)) -> dict:
    """ai_trader.research.diary.entry, then only this entry's block and index line are captured (LF) for the commit on origin's blob."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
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
    lines = [ln for ln in b_ix.splitlines(keepends=True) if json.loads(ln).get("ts") == row["ts"] and json.loads(ln).get("title") == title]
    if len(lines) != 1:
        raise RuntimeError("diary capture: own index line not found exactly once; stop and rebuild by hand")
    _append(f"{md.name}.append", blk)
    _append("index.jsonl.append", lines[0])
    return row


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "", registry: dict | None = None) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the exact line it wrote is captured."""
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
    root = Path(os.environ.get("OIEXH_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "oiexh_ledger_root"))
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
