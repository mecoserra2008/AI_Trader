"""DRVEXT shared pieces (IDEATION-23 2027-01-02b, commit 47a6c07, programme 6 DRVEXT; charter v4): constants, the card's driver
level-test point replica (checked against the desk's frozen challenge.driver_block), the open-state panel, R72 with its BTC-hedged
and BTC-forward companions, the two-class contrast (OIEXH's frozen contrast_blocks / contrast_t, imported), guarded writes, the
RB-1 gate and the captured appends.

Ids: D-DRVEXT-P (premise, descriptive), MEC-DRVEXT-R72 (mechanical, prior 0.200: at the 4h closes of open spec A positions on a coin
other than BTC, open >= 24 h, mean R72 of states where the card's driver point is on - mean R72 of states where it is off < 0) and,
where the premise's holdout power is below 0.5, its IP-1 later read MEC-DRVEXT-R72-L.

The card rule as coded (src/ai_trader/desk/challenge.py, challenge3d.v1, read only):
  Data.bars_1h     the lake's Bybit 1h bars, read_asof(as_of), event_ts >= as_of - 200 d, then public.closed(as_of) (REST klines
                   when stale); the same for the position's symbol and its drivers.
  drivers_for      a crypto coin other than BTC has primary driver BTCUSDT.
  driver_block     for the driver BTC (>= 48 1h bars, else 'no bars'): c = the last close; s24 = sigma_1h(b) x sqrt(24) (sd, ddof 1,
                   of the log returns of the last 169 closes); hi / lo = max high / min low of the bars with event_ts >= as_of - 72 h;
                   beta = cov / var (ddof 1) of the 1h log returns of the coin and BTC joined on close_ts, the last 721 joined rows,
                   non-finite and rd == 0 returns dropped (only when the coin has > 100 bars, > 100 joined rows, > 50 returns and
                   var(rd) > 0; else None); fav = side x (+1 if beta is None or >= 0 else -1); gap = ln(hi / c) / s24 when fav > 0,
                   ln(c / lo) / s24 when fav < 0; at_extreme_in_our_favour = gap <= DRIVER_SIG24 (0.5). No s24 -> not scored.
  build_card       driver_flag = at_extreme_in_our_favour or spec_a_fading (BTC's spec A for us < A_WEAK and fading); L_driver 1 pt.
The registered point is at_extreme_in_our_favour ('a level test'); the full L_driver flag is a VAR arm.

History proxy (ideation PS-1 proxy rule (b), as OIEXH): the stream's own Binance 1h bars (bn_stream's screened path) for the card's
Bybit bars, BTC's and the coin's; the state at a 4h close t is read AS OF t (bars with close <= t; a card run at t + 15 min sees the
same closed bars). BTC's spec A s for the VAR arm: the stream's BTC zoo_ew at the 4h close t.

Inputs are read-only: EDGE20's frozen stream (edge20.book.stream / walk), the desk's challenge module (imported, never edited),
OIEXH's frozen state / R72 / contrast functions (imported), bn1h files via the stream, the lake's Bybit 1h bars (RB-1 on stored cards;
read only), data/desk/challenge/*.json. Derived data go to data/research/drvext/ (guarded, < 20 MB). Nothing is downloaded or
deleted; no lake write; config/, crates/, desk code, desk loops, the engine and gates are read at most. Principle 1: no LLM decision
is evaluated.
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
from ai_trader.research.oiexh import common as O

jsonable = E19.jsonable
sha_file = E19.sha_file
holm = E19.holm
sidak = E19.sidak
origin_text = E19.origin_text
block_ids = E20.block_ids
ms = E20.ms
iso = E20.iso
verdicts = E20.verdicts
contrast_blocks = O.contrast_blocks
contrast_t = O.contrast_t
centred = O.centred
resample_t = O.resample_t
state_idx = O.state_idx
r72_oiexh = O.r72
era_of = O.era_of
shift_series = O.shift_series

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "drvext"
CAP = OUT / "append"
VERSION = "drvext.v1"
PROGRAMME = "DRVEXT"
SEED = 20270203
DAY, H1, H4 = E20.DAY, E20.H1, E20.H4
ERAS, SEGS, CUT, BN_END = E20.ERAS, E20.SEGS, E20.CUT, E20.BN_END
IS = ("E2", "E3")                               # the ideation's IS eras (2023-24H1, 2024H2-26H1); E1 an arm (as OIEXH)
BLOCK_D = E20.BLOCK_D                           # 30-day blocks
CARD_DIR = ROOT / "data" / "desk" / "challenge"
DRIVER = "BTCUSDT"
BAR_DAYS = 200                                  # Data.bars_1h(days=200)
MIN_BARS_DRV = 48                               # driver_block: 'no bars' below 48
WIN_H = 72                                      # the 72 h extreme window
BETA_ROWS = 721                                 # joined rows (720 returns)
SIG_TAIL = 168                                  # sigma_1h(b, n=168)
MIN_AGE_H = O.MIN_AGE_H                         # states of positions open >= 24 h
H_R72 = O.H_R72
NA, OFF, ON = 0, 1, 2
LABELS = {NA: "n/a", OFF: "off", ON: "on"}
# PS-1(d) placebo-structure worlds: BTC's two gap series (to its 72 h high and low, in sigma_24h) shifted by the same whole number
# of days (>= 90, circular over BTC's span); every trade's side, age, beta sign and R72 stay real.
N_PLACEBO = 40                                  # shifts resampled as whole blocks (family A)
N_RAW = 200                                     # raw placebo worlds in design (family C; the first N_PLACEBO are A's shifts)
N_PLACEBO_OOD = 60                              # fresh shifts for the out-of-design checks (raw; the first 20 also resampled)
N_OOD_RESAMPLED = 20
N_PERM_WORLDS = 60                              # raw worlds on which the ideation's forbidden permutation is scored
PLACEBO_MIN_D = 90
N_BOOT_PLACEBO = 250
REPAIR_B = (30, 90)
N_REPAIR_GRID = 400
N_PERM = 99
EFFECTS_MEC = (0.10, 0.20, 0.30)
EFFECT_MEC = 0.20

FAMILY = {"D-DRVEXT-P": "DESKAUD", "MEC-DRVEXT-R72": "DESKAUD", "MEC-DRVEXT-R72-L": "DESKAUD"}
LEDGER = {"DESKAUD": "FORECAST"}
PRIOR = {"MEC-DRVEXT-R72": 0.200, "MEC-DRVEXT-R72-L": 0.200}
KIND = {"MEC-DRVEXT-R72": "mechanical"}


# ============================================================================ the card's driver point (replica)
def btc_series(path: dict, t_all: np.ndarray) -> dict:
    """BTC's side-free driver quantities at each as_of t (ms), as driver_block computes them from the bars closed by t in the 200-day
    window: c, s24 (NaN when None), hi72, lo72, gap_up = ln(hi / c) / s24, gap_dn = ln(c / lo) / s24 (NaN when not scored), the
    index kb of the last closed bar, and fwd72 = ln(close at t + 72 h / c) (NaN when the path does not reach it)."""
    t_all = np.asarray(t_all, np.int64)
    n = len(t_all)
    pts = np.asarray(path["ts"], np.int64)
    bcl = pts + H1
    bc, bh, bl = (np.asarray(path[k], float) for k in ("c", "h", "l"))
    out = {k: np.full(n, np.nan) for k in ("c", "s24", "hi72", "lo72", "gap_up", "gap_dn", "fwd72")}
    out["kb"] = np.full(n, -1, np.int64)
    kb_all = np.searchsorted(bcl, t_all, side="right") - 1
    ks_all = np.searchsorted(pts, t_all - BAR_DAYS * DAY, side="left")
    i72_all = np.searchsorted(pts, t_all - WIN_H * H1, side="left")
    kf_all = np.searchsorted(bcl, t_all + WIN_H * H1, side="left")
    for i in range(n):
        kb, ks = int(kb_all[i]), int(ks_all[i])
        if kb < 0 or kb - ks + 1 < MIN_BARS_DRV:
            continue
        out["kb"][i] = kb
        c = float(bc[kb])
        out["c"][i] = c
        cc = bc[max(ks, kb - SIG_TAIL):kb + 1]
        r = np.diff(np.log(cc))
        r = r[np.isfinite(r)]
        s1 = float(np.std(r, ddof=1)) if len(r) > 10 else None
        kf = int(kf_all[i])
        if kf < len(bcl) and bcl[kf] == t_all[i] + WIN_H * H1:
            out["fwd72"][i] = math.log(float(bc[kf]) / c)
        if not s1:
            continue
        s24 = s1 * math.sqrt(24)
        a = max(int(i72_all[i]), ks)
        if a > kb:
            continue
        hi, lo = float(bh[a:kb + 1].max()), float(bl[a:kb + 1].min())
        out["s24"][i], out["hi72"][i], out["lo72"][i] = s24, hi, lo
        out["gap_up"][i] = math.log(hi / c) / s24
        out["gap_dn"][i] = math.log(c / lo) / s24
    return out


def joined(alt_path: dict, btc_path: dict) -> dict:
    """The coin's and BTC's 1h closes joined on close time (driver_block's join on close_ts)."""
    a_ts = np.asarray(alt_path["ts"], np.int64)
    b_ts = np.asarray(btc_path["ts"], np.int64)
    ct, ia, ib = np.intersect1d(a_ts + H1, b_ts + H1, assume_unique=True, return_indices=True)
    return {"ct": ct, "ca": np.asarray(alt_path["c"], float)[ia], "cb": np.asarray(btc_path["c"], float)[ib], "a_ts": a_ts}


def beta_at(J: dict, t_all: np.ndarray) -> np.ndarray:
    """driver_block's beta_30d_1h (unrounded) at each as_of t: NaN where the card has None."""
    t_all = np.asarray(t_all, np.int64)
    out = np.full(len(t_all), np.nan)
    a_ts, ct = J["a_ts"], J["ct"]
    n_alt = (np.searchsorted(a_ts + H1, t_all, side="right") - np.searchsorted(a_ts, t_all - BAR_DAYS * DAY, side="left"))
    j1s = np.searchsorted(ct, t_all, side="right")
    j0s = np.searchsorted(ct, t_all - BAR_DAYS * DAY + H1, side="left")
    for i in range(len(t_all)):
        if n_alt[i] <= 100:
            continue
        j1 = int(j1s[i])
        j0 = max(int(j0s[i]), j1 - BETA_ROWS)
        if j1 - j0 <= 100:
            continue
        ra, rd = np.diff(np.log(J["ca"][j0:j1])), np.diff(np.log(J["cb"][j0:j1]))
        ok = np.isfinite(ra) & np.isfinite(rd) & (rd != 0)
        ra, rd = ra[ok], rd[ok]
        if len(ra) > 50 and np.var(rd) > 0:
            out[i] = float(np.cov(ra, rd)[0, 1] / np.var(rd, ddof=1))
    return out


def fav_dir(side: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """side x (+1 if beta is None or beta >= 0 else -1)."""
    b = np.asarray(beta, float)
    return np.asarray(side, np.int64) * np.where(np.isfinite(b) & (b < 0), -1, 1)


def point(gap_up: np.ndarray, gap_dn: np.ndarray, fav: np.ndarray) -> np.ndarray:
    """at_extreme_in_our_favour as codes: ON (gap <= DRIVER_SIG24), OFF, NA (not scored)."""
    from ai_trader.desk import challenge as CH

    g = np.where(np.asarray(fav) > 0, np.asarray(gap_up, float), np.asarray(gap_dn, float))
    return np.where(np.isfinite(g), np.where(g <= CH.DRIVER_SIG24, ON, OFF), NA).astype(np.int8)


def fading(s_btc: np.ndarray, gi: np.ndarray, fav: np.ndarray) -> np.ndarray:
    """spec_a_fading of BTC for the position (VAR arm): fav x s < A_WEAK and fav x (s - s 6 closes back) <= SLOPE_1."""
    from ai_trader.desk import challenge as CH

    s = np.asarray(s_btc, float)
    gi = np.asarray(gi, np.int64)
    out = np.zeros(len(gi), bool)
    ok = (gi >= 6) & (gi < len(s))
    g = gi[ok]
    s0, s6 = s[g], s[g - 6]
    f = np.asarray(fav, float)[ok]
    with np.errstate(invalid="ignore"):
        out[ok] = np.isfinite(s0) & np.isfinite(s6) & (f * np.round(s0, 3) < CH.A_WEAK) & (f * np.round(s0 - s6, 3) <= CH.SLOPE_1)
    return out


# ============================================================================ R72 with the BTC companions
def r72x(tr: dict, d: dict, idx: np.ndarray, btc_path: dict) -> tuple[np.ndarray, np.ndarray]:
    """R72 exactly as oiexh.common.r72 (H-CH3D-1's unit; stop on 1h bars; rule exit ignored) and the BTC log change from the 4h close
    t to the end of the bar that set P_x (the stop bar or the last bar ending by t + 72 h): (R72, dlnB). NaN where R72 is NaN or BTC
    has no bar closing at either instant."""
    p = d["path"]
    ts = np.asarray(p["ts"], np.int64)
    end = ts + H1
    lo_, hi_, op, cl = (np.asarray(p[k], float) for k in ("l", "h", "o", "c"))
    side, e, st = int(tr["side"]), float(tr["entry"]), float(tr["stop"])
    den = abs(math.log(st / e))
    cm = np.asarray(d["close_ms"], np.int64)
    px = np.asarray(d["close"], float)
    bcl = np.asarray(btc_path["ts"], np.int64) + H1
    bc = np.asarray(btc_path["c"], float)
    out = np.full(len(idx), np.nan)
    dlb = np.full(len(idx), np.nan)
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
            j = i1 - 1
            x = float(cl[j])
        out[k] = side * (math.log(x) - math.log(float(px[i]))) / den
        b0 = int(np.searchsorted(bcl, t, side="left"))
        b1 = int(np.searchsorted(bcl, int(end[j]), side="left"))
        if b0 < len(bcl) and b1 < len(bcl) and bcl[b0] == t and bcl[b1] == end[j]:
            dlb[k] = math.log(float(bc[b1]) / float(bc[b0]))
    return out, dlb


# ============================================================================ the panel
def grid_index(g: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of each t on BTC's 4h close grid g (-1 when absent)."""
    k = np.searchsorted(g, t, side="left")
    ok = (k < len(g)) & (g[np.minimum(k, len(g) - 1)] == t)
    return np.where(ok, k, -1).astype(np.int64)


def panel(st: dict, trades: list[dict], bs: dict, end_ms: int = BN_END, with_r72: bool = True) -> dict:
    """One row per (trade, 4h close) state of every non-BTC trade (oiexh.common.state_idx: >= 24 h after entry, before the own exit):
    trade, sym, t, side, gi (BTC grid index), beta, fav, lab (the point), R72, dlnB (BTC log change over R72's window)."""
    g = np.asarray(bs["grid"], np.int64)
    btc_path = st["data"][DRIVER]["path"]
    cols = {k: [] for k in ("trade", "sym", "t", "side", "gi", "beta", "R72", "dlnB", "idx", "den")}
    syms = st["symbols"]
    Js: dict = {}
    for n, tr in enumerate(trades):
        s = tr["symbol"]
        if s == DRIVER:
            continue
        d = st["data"][s]
        ix = state_idx(tr, d, end_ms)
        if len(ix) == 0:
            continue
        if s not in Js:
            Js[s] = joined(d["path"], btc_path)
        t = np.asarray(d["close_ms"], np.int64)[ix]
        cols["trade"].append(np.full(len(ix), n))
        cols["sym"].append(np.full(len(ix), syms.index(s)))
        cols["t"].append(t)
        cols["side"].append(np.full(len(ix), int(tr["side"])))
        cols["gi"].append(grid_index(g, t))
        cols["beta"].append(beta_at(Js[s], t))
        cols["idx"].append(ix)
        cols["den"].append(np.full(len(ix), abs(math.log(float(tr["stop"]) / float(tr["entry"])))))
        if with_r72:
            r, dl = r72x(tr, d, ix, btc_path)
        else:
            r = dl = np.full(len(ix), np.nan)
        cols["R72"].append(r)
        cols["dlnB"].append(dl)
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    for k in ("trade", "sym", "t", "side", "gi", "idx"):
        out[k] = out[k].astype(np.int64)
    out["fav"] = fav_dir(out["side"], out["beta"])
    out["lab"] = labels(bs["gap_up"], bs["gap_dn"], out["gi"], out["fav"])
    return out


def labels(gap_up: np.ndarray, gap_dn: np.ndarray, gi: np.ndarray, fav: np.ndarray) -> np.ndarray:
    gu = np.where(gi >= 0, np.asarray(gap_up, float)[np.maximum(gi, 0)], np.nan)
    gd = np.where(gi >= 0, np.asarray(gap_dn, float)[np.maximum(gi, 0)], np.nan)
    return point(gu, gd, fav)


def btc_grid(st: dict) -> dict:
    """BTC's driver series on its own 4h close grid (the stream's BTC close_ms)."""
    d = st["data"][DRIVER]
    g = np.asarray(d["close_ms"], np.int64)
    bs = btc_series(d["path"], g)
    bs["grid"] = g
    bs["s"] = np.asarray(d["s"], float)
    bs["valid"] = np.isfinite(bs["gap_up"]) & np.isfinite(bs["gap_dn"])
    return bs


def placebo_gaps(bs: dict, k_days: int) -> tuple[np.ndarray, np.ndarray]:
    return shift_series(bs["gap_up"], bs["valid"], k_days), shift_series(bs["gap_dn"], bs["valid"], k_days)


def hedged(P: dict) -> np.ndarray:
    """BTC-hedged R72 (arm, SPECLIQ's lesson): R72 - beta x side x dlnB / |ln(stop / entry)|; NaN where beta or dlnB is NaN."""
    return P["R72"] - P["beta"] * P["side"] * P["dlnB"] / P["den"]


# ============================================================================ nulls
def perm_within(groups: np.ndarray, lab: np.ndarray, y: np.ndarray, rng, n_perm: int = N_PERM) -> np.ndarray:
    """The ideation's forbidden null (OIEXH's finding): labels permuted within each (trade, 30-day block) group; D per permutation."""
    ok = np.isfinite(y)
    g, lb, yy = groups[ok], lab[ok], y[ok]
    order = np.argsort(g, kind="stable")
    g, lb, yy = g[order], lb[order], yy[order]
    out = np.full(n_perm, np.nan)
    for k in range(n_perm):
        p = np.lexsort((rng.random(len(g)), g))
        lp = lb[p]
        a, b = lp == ON, lp == OFF
        if a.any() and b.any():
            out[k] = yy[a].mean() - yy[b].mean()
    return out


def repair_worlds(t: np.ndarray, lab: np.ndarray, y: np.ndarray, blk: np.ndarray, G: int, B_days: float, delta: float = 0.0) -> tuple[np.ndarray, int]:
    """TSTOPX-style circular re-pairing of y (in time order) against the real labels; t of every admissible shift on a grid (>= 95 %
    of re-paired states >= B days apart); delta added to ON states' y after re-pairing (power). As OIEXH's premise.repair_worlds."""
    o = np.argsort(t, kind="stable")
    tt, ll, yy, bb = t[o], lab[o], y[o], blk[o]
    n = len(tt)
    if n < 10:
        return np.zeros(0), 0
    grid = np.unique(np.linspace(1, n - 1, min(N_REPAIR_GRID, n - 1)).astype(int))
    out = []
    for m in grid:
        sep = np.abs(np.roll(tt, -m) - tt) >= B_days * DAY
        if sep.mean() < 0.95:
            continue
        yk = np.roll(yy, -m) + delta * (ll == ON)
        cb = contrast_blocks(bb, ll, yk, G, ON, OFF)
        out.append(float(contrast_t(*cb)[1][0]))
    return np.asarray(out), len(out)


def era_blocks(t: np.ndarray, e: str) -> tuple[np.ndarray, int]:
    lo, _ = ERAS[e]
    blk = block_ids(t, lo)
    _, inv = np.unique(blk, return_inverse=True)
    return inv, int(inv.max() + 1) if len(inv) else 0


# ============================================================================ IO, gate
def guard(p: Path) -> Path:
    s = str(Path(p).resolve()).replace("\\", "/")
    if "/data/research/drvext" not in s:
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/drvext/)")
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
        raise SystemExit("DRVEXT: premise.json missing (run the premise D-DRVEXT-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"DRVEXT: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    for rel, h in (pr.get("sha256") or {}).items():
        if sha_file(ROOT / rel) != h:
            raise SystemExit(f"DRVEXT: input {rel} changed since the premise (RB-1)")
    return pr


# ============================================================================ origin's registry and captured appends
def origin_registry(rev: str = "origin/main") -> dict:
    import yaml

    return yaml.safe_load(origin_text("research/hypotheses.yaml", rev)).get("hypotheses", {})


def _append(name: str, b: bytes) -> None:
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("DRVEXT",)) -> dict:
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
    root = Path(os.environ.get("DRVEXT_LEDGER_ROOT") or (Path(tempfile.gettempdir()) / "drvext_ledger_root"))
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
