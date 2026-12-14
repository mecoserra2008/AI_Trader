"""XSEW books: the registered configuration grid, the Rust replay runner (crates/at-xsew) and a Python reference replay
used for the parity test (block XSEW).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.xsew_book run      -> data/research/xsew/books/<grid>.{bin,json,cfg.json}

Configuration ids: "<univ>|<ranker>|<mode>|<brk or B0>|q<q>|<EW|IV>|<DN|BN>|<taker|maker>".
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np

from ai_trader.research import xsew_data as XD
from ai_trader.research import xsew_features as XF

BOOKS = XD.OUT / "books"
MIN_NAMES = 10
COLS = ("ls_g", "ls_fee", "ls_fund", "ls_gl", "ls_gs", "ls_expo", "lo_g", "lo_fee", "lo_fund", "so_g", "so_fee", "so_fund")
QS = (3, 5)
WTS = ("EW", "IV")
NEUT = ("DN", "BN")
S_BENCH = ("XSMOM7", "XSMOM30", "TSMOM30", "ZOO_EW")
X_BENCH = ("XSMOM7", "XSMOM30", "TSMOM30", "ZOO_EW", "LV30")
PRIMARY = {"univ": "pit", "ranker": "H2e", "mode": "S", "brk": None, "q": 5, "wt": "EW", "neut": "DN", "cost": "taker"}


def cfg_id(c: dict) -> str:
    return "|".join([c["univ"], c["ranker"], c["mode"], c["brk"] or "B0", f"q{c['q']}", c["wt"], c["neut"], c["cost"]])


def parse_id(s: str) -> dict:
    u, r, m, b, q, w, n, c = s.split("|")
    return {"univ": u, "ranker": r, "mode": m, "brk": None if b == "B0" else b, "q": int(q[1:]), "wt": w, "neut": n, "cost": c}


def _c(univ, ranker, mode, brk, q, wt, neut, cost="taker") -> dict:
    return {"univ": univ, "ranker": ranker, "mode": mode, "brk": brk, "q": q, "wt": wt, "neut": neut, "cost": cost}


def universe_grid(univ: str) -> list[dict]:
    """The 1490 registered configs of one universe for one rebalance speed is 745; this returns those of ONE speed."""
    out = []
    for a, b, q, w, n in itertools.product(XF.AGGS, (None, *XF.BRKS), QS, WTS, NEUT):
        out.append(_c(univ, a, "S", b, q, w, n))
    for a, q, w, n in itertools.product(XF.AGGS, QS, WTS, NEUT):
        out.append(_c(univ, a, "X", None, q, w, n))
    for r, q, w, n in itertools.product(S_BENCH, QS, WTS, NEUT):
        out.append(_c(univ, r, "S", None, q, w, n))
    for r, q, w, n in itertools.product(X_BENCH, QS, WTS, NEUT):
        out.append(_c(univ, r, "X", None, q, w, n))
    out.append(_c(univ, "H2e", "EW", None, 1, "EW", "DN"))   # EW long-only universe book (ranker only filters finiteness)
    return out


def grid_configs(grid: str) -> list[dict]:
    if grid in ("lake_1d", "lake_4h"):
        return universe_grid("pit") + universe_grid("l")
    if grid in ("lake_1d_d0", "lake_1d_hl24"):
        return [dict(PRIMARY), _c("pit", "H2e", "EW", None, 1, "EW", "DN")]
    if grid == "lake_1d_maker":
        return [dict(PRIMARY, cost="maker"), _c("pit", "H2e", "EW", None, 1, "EW", "DN", "maker")]
    if grid.startswith("tradfi"):
        out = [_c("t", a, m, None, 3, "EW", "DN") for a in XF.AGGS for m in ("S", "X")]
        out.append(_c("t", "H2e", "EW", None, 1, "EW", "DN"))
        return out
    if grid == "ix_1d":
        return [_c("ix", "H0", "S", None, 5, "EW", "DN"), _c("ix", "H0", "S", None, 10, "EW", "DN"),
                _c("ix", "XSMOM30", "X", None, 5, "EW", "DN"), _c("ix", "XSMOM30", "X", None, 10, "EW", "DN"),
                _c("ix", "H0", "EW", None, 1, "EW", "DN")]
    raise KeyError(grid)


def arrays_of(grid: str) -> str:
    return "lake_1d" if grid == "lake_1d_maker" else grid


def manifest(grid: str, threads: int = 3) -> dict:
    hdr = json.loads((XF.ARR / f"{arrays_of(grid)}.json").read_text(encoding="utf-8"))
    cfgs = grid_configs(grid)
    day = None
    stem = XF.ARR / arrays_of(grid)
    raw = np.fromfile(stem.with_suffix(".bin"), dtype="<u1")
    off = 0
    for a in hdr["arrays"]:
        if a["name"] == "day":
            day = raw[off: off + 8 * a["len"]].view("<i8")
            break
        off += 8 * a["len"]
    day0, day1 = int(day.min()), int(day.max())
    rows = [{"univ": c["univ"], "ranker": c["ranker"], "mode": c["mode"], "brk": c["brk"], "nondir": c["brk"] in XF.NONDIR, "q": c["q"],
             "iv": c["wt"] == "IV", "bn": c["neut"] == "BN", "maker": c["cost"] == "maker"} for c in cfgs]
    return {"arrays": str(stem), "out": str(BOOKS / grid), "day0": day0, "n_days": day1 - day0 + 1, "min_names": MIN_NAMES if not grid.startswith("tradfi") else 6,
            "threads": threads, "configs": rows, "ids": [cfg_id(c) for c in cfgs]}


def build_rust() -> None:
    subprocess.run(["cargo", "build", "--release", "-p", "at-xsew"], cwd=XD.ROOT, check=True)


def run_grid(grid: str, threads: int = 3) -> Path:
    BOOKS.mkdir(parents=True, exist_ok=True)
    m = manifest(grid, threads)
    mp = BOOKS / f"{grid}.manifest.json"
    mp.write_text(json.dumps(m), encoding="utf-8")
    (BOOKS / f"{grid}.cfg.json").write_text(json.dumps(m["ids"]), encoding="utf-8")
    exe = XD.ROOT / "target" / "release" / "atx-xsew.exe"
    if not exe.exists():
        exe = XD.ROOT / "target" / "release" / "atx-xsew"
    subprocess.run([str(exe), "replay", "--manifest", str(mp)], check=True)
    return BOOKS / grid


class Books:
    """Daily P&L components of one replayed grid: data[cfg, day, col] (float64 view of the f32 output)."""

    def __init__(self, grid: str):
        self.grid = grid
        hdr = json.loads((BOOKS / f"{grid}.json").read_text(encoding="utf-8"))
        self.ids = json.loads((BOOKS / f"{grid}.cfg.json").read_text(encoding="utf-8"))
        self.index = {s: i for i, s in enumerate(self.ids)}
        self.n_days, self.day0 = hdr["n_days"], hdr["day0"]
        self.sums = np.array(hdr["sums"])
        self.sum_cols = hdr["sum_cols"]
        self.data = np.memmap(BOOKS / f"{grid}.bin", dtype="<f4", mode="r", shape=(len(self.ids), self.n_days, len(COLS)))
        self.days = np.arange(self.day0, self.day0 + self.n_days)

    def col(self, cid: str | int, name: str) -> np.ndarray:
        i = self.index[cid] if isinstance(cid, str) else cid
        return self.data[i, :, COLS.index(name)].astype(float)

    def stream(self, cid: str | int, book: str = "ls", net: str = "fund") -> np.ndarray:
        """book in {ls, lo, so}; net in {gross, fee, fund} (fee = net of fees, fund = net of fees and funding)."""
        g = self.col(cid, f"{book}_g")
        if net == "gross":
            return g
        g = g + self.col(cid, f"{book}_fee")
        return g if net == "fee" else g + self.col(cid, f"{book}_fund")


# ====================================================================== Python reference replay (parity)
def replay_py(d: dict, c: dict, min_names: int = MIN_NAMES) -> tuple[np.ndarray, np.ndarray]:
    """Slow loop reference of the Rust kernel for one config: returns (days, daily[n_days, 12])."""
    f, i64 = d["f64"], d["i64"]
    R, K = d["meta"]["R"], d["meta"]["K"]
    elig, score, tie = f[f"elig_{c['univ']}"], f[f"score_{c['ranker']}"], f["tie"]
    brk = f[f"brk_{c['brk']}"] if c["brk"] else None
    nondir = c["brk"] in XF.NONDIR
    ret, fund, sig, beta = f["ret"], f["fund"], f["sig"], f["beta"]
    cost = f["cmk"] if c["cost"] == "maker" else f["ctk"]
    day = i64["day"]
    day0 = int(day.min())
    out = np.zeros((int(day.max()) - day0 + 1, 12))
    w = {b: np.zeros(K) for b in ("ls", "lo", "so")}
    q = c["q"]

    def legw(ix, r):
        if c["wt"] == "IV":
            u = np.array([1 / sig[r, j] if np.isfinite(sig[r, j]) and sig[r, j] > 0 else 0.0 for j in ix])
        else:
            u = np.ones(len(ix))
        return u / u.sum() if u.sum() > 0 else np.full(len(ix), 1 / len(ix))

    for r in range(R):
        t = {b: np.zeros(K) for b in w}
        E = [j for j in range(K) if elig[r, j] > 0.5 and np.isfinite(score[r, j])]
        if len(E) >= min_names:
            if c["mode"] == "EW":
                t["lo"][E] = 1 / len(E)
            else:
                key = lambda j: (-score[r, j], -(tie[r, j] if np.isfinite(tie[r, j]) else 0.0), j)  # noqa: E731
                if c["mode"] == "X":
                    L_, S_ = list(E), list(E)
                else:
                    def ok(j, side):
                        if brk is None:
                            return True
                        return brk[r, j] > 0.5 if nondir else brk[r, j] * side > 0.5
                    L_ = [j for j in E if score[r, j] > 0 and ok(j, 1)]
                    S_ = [j for j in E if score[r, j] < 0 and ok(j, -1)]
                # Rust: stable descending sort by (score, tie), then the short list is reversed
                L_ = sorted(L_, key=key)[:q]
                S_ = sorted(S_, key=key)[::-1][:q]
                nl, ns = len(L_), len(S_)
                if nl:
                    t["lo"][L_] = legw(L_, r) * nl / q
                if ns:
                    t["so"][S_] = -legw(S_, r) * ns / q
                m = min(nl, ns)
                if m:
                    vl, vs = legw(L_, r), legw(S_, r)
                    gross = m / q
                    cl = cs = 0.5 * gross
                    if c["neut"] == "BN":
                        bl, bs = float(vl @ beta[r, L_]), float(vs @ beta[r, S_])
                        if np.isfinite(bl) and np.isfinite(bs) and bl > 0 and bs > 0:
                            cl, cs = gross * bs / (bl + bs), gross * bl / (bl + bs)
                    t["ls"][L_] += cl * vl
                    t["ls"][S_] -= cs * vs
        o = int(day[r]) - day0
        for bi, b in enumerate(("ls", "lo", "so")):
            tw = t[b]
            fee = float(np.abs(tw - w[b]) @ np.where(np.isfinite(cost[r]), cost[r], 0.0))
            p = tw * ret[r]
            fu = -float(tw @ np.where(np.isfinite(fund[r]), fund[r], 0.0))
            base = {0: 0, 1: 6, 2: 9}[bi]
            out[o, base] += p.sum()
            out[o, base + 1] -= fee
            out[o, base + 2] += fu
            if b == "ls":
                out[o, 3] += p[tw > 0].sum()
                out[o, 4] += p[tw < 0].sum()
                out[o, 5] += np.abs(tw).sum()
            w[b] = np.where(tw != 0, tw * (1 + ret[r]), 0.0)
    return np.arange(day0, day0 + len(out)), out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args(argv)
    build_rust()
    grids = a.only.split(",") if a.only else ["lake_1d", "lake_4h", "lake_1d_d0", "lake_1d_hl24", "lake_1d_maker", "tradfi_1d", "tradfi_4h", "ix_1d"]
    for g in grids:
        run_grid(g, a.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
