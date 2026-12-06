"""Kronos-mini embeddings for H-NNE-6 (brain B), in-sample origins only (stage A).

    PYTHONIOENCODING=utf-8 uv run python -m ai_trader.research.nne.kronos run      # chunks via the governor, resumable
    ... kronos pack                                                                # -> data/research/nne/kronos/emb_is.npz

Reuses NNX's security-reviewed setup unchanged: scripts/nnx_kronos_runner.py in the isolated nnx_venv, Kronos-mini@f4e68697
+ Tokenizer-2k@26966d00 safetensors (sha256 verified by the runner before loading), the 3 pinned code files; mode 'embed'
(one deterministic pass; residual stream after each of the 4 blocks + final normed state at the last context token).
Windows: NNX's 512 1h bars ending at t-1 (nnx_pt.windows; NNX's bars cache is only read), the 8 NNX Kronos symbols,
origins every 4 h from 2025-09-10 00:00 to the last origin whose 24 h label closes by 2026-07-01 (llm_in_sample).
Inputs and outputs live under data/research/nne/kronos/; NNX's directories are never written.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research import nnx_pt as PT
from ai_trader.research.nne import validity as V

START = datetime(2025, 9, 10, tzinfo=UTC)
PER = 256


def kdir() -> Path:
    from ai_trader.research.nne.data import root

    p = root() / "kronos"
    p.mkdir(parents=True, exist_ok=True)
    return p


def origins() -> np.ndarray:
    s = int(START.timestamp() * 1e6)
    last = V.CUT - V.MAX_H * V.HOUR
    return np.arange(s, last + 1, 4 * V.HOUR, dtype=np.int64)


def chunks() -> list[dict]:
    p = kdir() / "plan_is.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    out = []
    org = origins()
    n = 0
    for j, sym in enumerate(PT.SYMS):
        f = PT.kdir() / f"bars_{sym}.npz"  # NNX cache, read only (exists)
        if not f.is_file():
            raise FileNotFoundError(f)
        d = np.load(f)
        keep, _, _ = PT.windows(d["ts"], d["X"], org)
        for c0 in range(0, len(keep), PER):
            out.append({"id": f"emb_{n:04d}", "sym": j, "origins": [int(x) for x in keep[c0:c0 + PER]]})
            n += 1
    p.write_text(json.dumps(out), encoding="utf-8")
    return out


def make_input(c: dict, path: Path) -> None:
    d = np.load(PT.kdir() / f"bars_{PT.SYMS[c['sym']]}.npz")
    org = np.array(c["origins"], dtype=np.int64)
    keep, Xs, Ts = PT.windows(d["ts"], d["X"], org)
    assert np.array_equal(keep, org)
    np.savez(path, X=Xs.astype(np.float32), ts=Ts.astype(np.int64), yts=org[:, None].astype(np.int64),
             seed=np.zeros(len(org), dtype=np.int64), sym=np.full(len(org), c["sym"], dtype=np.int16), origin=org,
             n_samples=1, pred_len=1, chunk=16)


def run() -> None:
    root = Path(__file__).resolve().parents[4]
    gov = [sys.executable, str(root / "scripts" / "ops" / "governor.py"), "run", "--mb", "1000", "--slots", "light",
           "--threads", "2", "--name", "nne"]
    runner = str(root / "scripts" / "nne_kronos_wrap.py")  # EcoQoS opt-out, then NNX's runner unchanged
    log = kdir() / "run.jsonl"
    for c in chunks():
        out = kdir() / f"{c['id']}_out.npz"
        if out.is_file():
            continue
        inp = kdir() / f"{c['id']}_in.npz"
        make_input(c, inp)
        for attempt in (1, 2):
            t0 = time.time()
            try:
                r = subprocess.run([*gov, "--", str(PT.VENV_PY), runner, "embed", str(inp), str(out)], timeout=3600,
                                   capture_output=True, text=True)
                ok, err = r.returncode == 0 and out.is_file(), (r.stderr or "")[-300:]
            except subprocess.TimeoutExpired:
                ok, err = False, "timeout"
            rec = {"chunk": c["id"], "n": len(c["origins"]), "attempt": attempt, "ok": ok, "sec": round(time.time() - t0, 1),
                   "err": None if ok else err}
            with log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if ok:
                break
        inp.unlink(missing_ok=True)


def pack() -> Path:
    """All chunks -> one float16 file (sym, origin, acts (n, 5, 256)); chunk outputs deleted."""
    dst = kdir() / "emb_is.npz"
    if dst.is_file():
        return dst
    sym, org, acts, hashes = [], [], [], set()
    for c in chunks():
        d = np.load(kdir() / f"{c['id']}_out.npz")
        acts.append(d["acts"].astype(np.float16))
        sym.append(np.full(len(c["origins"]), c["sym"], dtype=np.int16))
        org.append(np.array(c["origins"], dtype=np.int64))
        hashes.add(str(d["hashes_json"]))
    np.savez(dst, sym=np.concatenate(sym), origin=np.concatenate(org), acts=np.concatenate(acts),
             hashes_json=np.array(sorted(hashes)))
    for c in chunks():
        (kdir() / f"{c['id']}_out.npz").unlink(missing_ok=True)
    return dst


if __name__ == "__main__":
    {"run": run, "pack": pack}[sys.argv[1]]()
