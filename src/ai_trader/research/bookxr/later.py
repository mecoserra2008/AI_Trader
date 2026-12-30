"""BOOKXR later read (IP-1), frozen at the BOOKXR premise commit: REP-V1CP-CORR17-L.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 \
        --name bookxr_l -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookxr.later run [--allow-changed]

Refuses to run before 2027-07-01 00:00 UTC, unless the BOOKXR premise passed (RB-1), and when a pinned source changed since
registration (--allow-changed runs anyway and records every changed pin as a deviation).

Data: the bookv1_prime producer's first-seen book rows (bookfwd.common.load_rows: data/research/bookv1_prime/forward/
book_marks.jsonl, the first line per day wins), book days 2027-01-04 .. 2027-06-26 inclusive (bookfwd.common.window_rows);
fewer than 157 window days -> inconclusive with run false. Statistic: bookxr.common.corr_equiv of the daily vol-scaled cluster
contributions contrib_CRYPTO and contrib_FUT (e_k L_k c_k) with band 0.15, block 10, 2,000 draws, seed SEED + 900: supports iff
|r| < 0.15 and both 90 % intervals (HAC and paired circular block bootstrap) lie inside (-0.15, 0.15); contradicts iff both lie
wholly outside on one side; inconclusive otherwise. One clean_holdout row.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (premise_f.json; BOOKXR premise)
    "bookfwd.common.load_rows": "a608bcd863440ff2365147b1596bd76e71b0dc69ebcba41706b7553a60647046",
    "bookfwd.common.window_rows": "68bc8521ff03b26bb3f4e0f0ffa22ea9345d0a95b28ec1beb54ad69aec5d7db2",
    "bookxr.common.corr_equiv": "71f2c0f889633669bcb8c432c6ed7ebd627d767d385867acc04a1b3b22692e48",
    "bookxr.common.corr_hac_se": "4556f5e91d3e6e5990b346e5fa7485aaa5dfbba5d273c468f89848dc983e0fca",
    "bookxr.common.nw_var_mean": "c3c5eeb1350fc6bfa5605163e9cdd2dbaf3664a7b78fbb9e5c81fd827745c1e2",
    "bookxr.common.cbb_index": "5a3df939d89c44b0b7aceda65e01fa8f0f8eeb910b965d6533e08d09140b7b0a",
    "bookxr.common.gate": "7701da4dfa5d4b786b659fd679c71aeceb2398ad9622bb48a9e1c1d42e5906c8",
    "bookxr.later.series": "a458a97c97513208f2c57b9c9f7b5e2c6e69c64d5d9a28688012755f937c1356",
    "bookxr.later.read": "91bcea577527672a9a16fa906c41b86f43bd1d118cd7e07cad303d6bd5b57d20",
    "bookxr.later.run": "34897964a843f62f36d8e5c38cf652bbf2b487dcb593cae62db9553c90686f7c",
    "bookxr.later._gate": "a820af491a429668143079ee11c90fec058573102cd16cdb7eb9812ccdcf2fd3",
    "file:src/ai_trader/research/bookv1/spec.py": "90ffa6e7fc2191cbf9d8ee464f206882c52d10ef80f619b6f31072fd78c65e50",
    "file:src/ai_trader/research/bookv1/forward_prime.py": "ea816cb44696cda5eb5cca9ac432c7682497c22a629e72d26eccd031149c1ec0",
    "file:bookv1_prime/frozen_spec_v1cprime.json": "b9cb4d0565eee540d0c537d8dc70c2705a85428f9c4a5c84a6792a64c9f13883",
    "bookxr.later.constants": "e2d05fc3ec66a9c4c6c6ec30147448df59fa57f753d8baf03b8cc1a4f03c5add",
}


def constants() -> dict:
    k = ("L_WINDOW", "L_MIN_DAYS", "BAND_R", "BLOCK_R", "N_BOOT", "SEED")
    return json.loads(json.dumps({x: getattr(C, x) for x in k} | {"L_READ": C.L_READ.isoformat()}, default=str, sort_keys=True))


def pins() -> dict:
    from ai_trader.research.bookfwd import common as BF

    fns = {"bookfwd.common.load_rows": BF.load_rows, "bookfwd.common.window_rows": BF.window_rows, "bookxr.common.corr_equiv": C.corr_equiv,
           "bookxr.common.corr_hac_se": C.corr_hac_se, "bookxr.common.nw_var_mean": C.nw_var_mean, "bookxr.common.cbb_index": C.cbb_index,
           "bookxr.common.gate": C.gate, "bookxr.later.series": series, "bookxr.later.read": read, "bookxr.later.run": run, "bookxr.later._gate": _gate}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    for rel in ("src/ai_trader/research/bookv1/spec.py", "src/ai_trader/research/bookv1/forward_prime.py"):
        out[f"file:{rel}"] = C.file_sha(C.ROOT / rel)
    out["file:bookv1_prime/frozen_spec_v1cprime.json"] = C.file_sha(C.R / "bookv1_prime" / "frozen_spec_v1cprime.json")
    out["bookxr.later.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out


def _frozen_pins() -> dict:
    if PINS:
        return PINS
    p = C.OUT / "premise_f.json"
    return json.loads(p.read_text(encoding="utf-8")).get("pins", {}) if p.exists() else {}


def _gate(now: datetime, allow_changed: bool) -> dict:
    if now < C.L_READ:
        raise SystemExit(f"BOOKXR later read is read on or after {C.L_READ.date()}; now {now.isoformat()}")
    C.gate()
    ref = _frozen_pins()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in ref.items() if got.get(k) != v}
    if not ref:
        changed = {"PINS": ["empty", "not frozen"]}
    if changed and not allow_changed:
        raise SystemExit(f"BOOKXR later read: pinned sources changed since registration: {sorted(changed)} (use --allow-changed)")
    return {"changed_pins": changed}


def series(rows: list[dict]) -> dict[str, np.ndarray]:
    g = lambda r, a, b: float((r.get(a) or {}).get(b, 0.0))  # noqa: E731
    return {"day": np.array([r["day"] for r in rows]), "cC": np.array([g(r, "contrib", "CRYPTO") for r in rows]),
            "cF": np.array([g(r, "contrib", "FUT") for r in rows])}


def read(S: dict) -> dict:
    t = C.corr_equiv(S["cC"], S["cF"], band=C.BAND_R, block=C.BLOCK_R, reps=C.N_BOOT, seed=C.SEED + 900)
    v = "supports" if t["pass"] else ("contradicts" if t["contra"] else "inconclusive")
    return {"test": t, "verdict": v}


def run(now: datetime | None = None, allow_changed: bool = False) -> dict:
    from ai_trader.research.bookfwd import common as BF

    now = now or datetime.now(UTC)
    g = _gate(now, allow_changed)
    rows = BF.window_rows(BF.load_rows(), C.L_WINDOW[0], C.L_WINDOW[1])
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "read_as_of": now.isoformat(timespec="seconds"), "window": list(C.L_WINDOW), "days": len(rows)} | g
    if len(rows) < C.L_MIN_DAYS:
        res["REP-V1CP-CORR17-L"] = {"verdict": "inconclusive", "run": False, "why": f"data-failed: {len(rows)} window days (< {C.L_MIN_DAYS})"}
    else:
        res["REP-V1CP-CORR17-L"] = read(series(rows)) | {"run": True}
    C.save("res_later.json", res)
    return res


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        print(json.dumps(C.jsonable(run(allow_changed="--allow-changed" in sys.argv)), indent=1))
