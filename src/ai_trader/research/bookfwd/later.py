"""BOOKFWD later reads, frozen at the BOOKFWD premise commit: AUD-V1CP-VOL-L and AUD-V1CP-CORR-L.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 \
        --name bookfwd_l -- .venv/Scripts/python.exe -W ignore -m ai_trader.research.bookfwd.later run [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.bookfwd.later record <registration commit>

Refuses to run before 2027-07-01 00:00 UTC, unless the BOOKFWD premise passed (RB-1), and when a pinned source (this module's
functions, bookv1/spec.py, bookv1/forward_prime.py, frozen_spec_v1cprime.json) changed since registration (--allow-changed
runs anyway and records every changed pin as a deviation).

Data: the bookv1_prime producer's first-seen book rows (data/research/bookv1_prime/forward/book_marks.jsonl; the first line
per day wins), book days 2027-01-04 .. 2027-06-26 inclusive (174 days). Fewer than 157 finalised window days -> both reads
inconclusive with run false (data-failed). Rows are used as finalised (missing streams at 0 after 3 days, empty slots at 0,
as the producer's H-BOOKV1-FcP rule); flags are counted and reported.

AUD-V1CP-VOL-L: ratio = sd(v1cp_raw, ddof 1) x sqrt(365) / 10 %; 90 % circular block bootstrap interval (block 10 days, 2,000
draws); supports iff the ratio and the whole interval lie in [0.8, 1.25]; contradicts iff the interval lies wholly outside;
inconclusive otherwise. Arms: blocks 5 / 20, the HAC delta-method interval, each cluster's normalised composite L_k c_k
(= contrib_k / e_k) against the target, days with M = 0.
AUD-V1CP-CORR-L: Pearson correlation of the daily contributions contrib_CRYPTO and contrib_FUT (e_k L_k c_k, the vol-scaled
cluster contributions) over the window; decisive ub95 = max(paired circular block bootstrap p95, Fisher ub95), decisive lb95 =
min(p05, Fisher lb95); supports iff decisive ub95 < 0.30; contradicts iff decisive lb95 > 0.30; inconclusive otherwise. Arms:
the worst 10 % of book days by v1cp_raw, Spearman, FUT-active days (contrib_FUT != 0), 7-day sums. One clean_holdout row per id.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime

import numpy as np

from ai_trader.research.bookfwd import common as C

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (pins(); BOOKFWD premise)
    "bookfwd.common.load_rows": "a608bcd863440ff2365147b1596bd76e71b0dc69ebcba41706b7553a60647046",
    "bookfwd.common.window_rows": "68bc8521ff03b26bb3f4e0f0ffa22ea9345d0a95b28ec1beb54ad69aec5d7db2",
    "bookfwd.common.cbb_index": "e7266cdaa2c645881de28b79ee5b8e973e351900548ddb7b972555a9ea8cf931",
    "bookfwd.common.nw_var_mean": "92ad9af6577d4aa58598e394bbdee5e9f3e3fa8928c0a91a64db13fca34b0e1c",
    "bookfwd.common.vol_test": "233ffc539b2495557ec5d1e88ea02582aa7ef26270d1c7b96a5703e05daabda6",
    "bookfwd.common.corr_test": "5102b8acd7ccb3daa5a38afd97cc466c0cc9871ca86a1eb0b8b3eee1fe2ed283",
    "bookfwd.common.spearman": "1569090bd6c8a444e81df9acdc64f1a171a5b0b67ec4745de26c634cf6415125",
    "bookfwd.common.gate": "44e0bc4e490550781082c3ed05f834388363c433283e6dd6b626c31446639a8c",
    "bookfwd.later.series": "e167d0a2d99c9e87c27fc75dd06c716153bfa0e96c4374eb9b0d4e0852aa2d3e",
    "bookfwd.later.read_vol": "14d3b132695f0547e11b16e9ddb370f55d52a4c92b9884c9bb5049602bdc3df2",
    "bookfwd.later.read_corr": "a6d1625e6f78c6689b2f6513d20bef38356e6f032d6e6f56e44904193ae3ef64",
    "bookfwd.later.run": "14b785a58d488604b017d451faee15ea079a8a8847d9e934687b7e5dee3a4284",
    "bookfwd.later._gate": "26774a06727f911a0436528041939a3fa9c56ccb2ac289b4489e5a5af5763fcc",
    "file:src/ai_trader/research/bookv1/spec.py": "90ffa6e7fc2191cbf9d8ee464f206882c52d10ef80f619b6f31072fd78c65e50",
    "file:src/ai_trader/research/bookv1/forward_prime.py": "ea816cb44696cda5eb5cca9ac432c7682497c22a629e72d26eccd031149c1ec0",
    "file:bookv1_prime/frozen_spec_v1cprime.json": "b9cb4d0565eee540d0c537d8dc70c2705a85428f9c4a5c84a6792a64c9f13883",
    "bookfwd.constants": "de5fad07805b2f2a0a589ed9e303e91c2d2821d9b2808731ec44c287b52f2ea6",
}


def constants() -> dict:
    k = ("WINDOW", "N_WINDOW", "MIN_DAYS", "TGT", "ANN", "BAND", "CORR_BAR", "WORST", "BLOCK", "BLOCK_ARMS", "N_BOOT", "SEED")
    return json.loads(json.dumps({x: getattr(C, x) for x in k} | {"READ": C.READ.isoformat()}, default=str, sort_keys=True))


def pins() -> dict:
    fns = {"bookfwd.common.load_rows": C.load_rows, "bookfwd.common.window_rows": C.window_rows, "bookfwd.common.cbb_index": C.cbb_index,
           "bookfwd.common.nw_var_mean": C.nw_var_mean, "bookfwd.common.vol_test": C.vol_test, "bookfwd.common.corr_test": C.corr_test,
           "bookfwd.common.spearman": C.spearman, "bookfwd.common.gate": C.gate, "bookfwd.later.series": series, "bookfwd.later.read_vol": read_vol,
           "bookfwd.later.read_corr": read_corr, "bookfwd.later.run": run, "bookfwd.later._gate": _gate}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    for rel in ("src/ai_trader/research/bookv1/spec.py", "src/ai_trader/research/bookv1/forward_prime.py"):
        out[f"file:{rel}"] = C.sha_file(C.ROOT / rel)
    out["file:bookv1_prime/frozen_spec_v1cprime.json"] = C.sha_file(C.FROZEN_PRIME)
    out["bookfwd.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out


def _gate(now: datetime, allow_changed: bool) -> dict:
    if now < C.READ:
        raise SystemExit(f"BOOKFWD later reads are read on or after {C.READ.date()}; now {now.isoformat()}")
    C.gate()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    if not PINS:
        changed = {"PINS": ["empty", "not frozen"]}
    if changed and not allow_changed:
        raise SystemExit(f"BOOKFWD later reads: pinned sources changed since registration: {sorted(changed)} (use --allow-changed)")
    return {"changed_pins": changed}


def series(rows: list[dict]) -> dict[str, np.ndarray]:
    """Per window row: book (v1cp_raw), contributions, cluster exposures e_k, normalised composites L_k c_k = contrib_k / e_k
    (NaN where e_k = 0), M, and flag counts."""
    g = lambda r, a, b: float((r.get(a) or {}).get(b, 0.0))  # noqa: E731
    out = {"day": np.array([r["day"] for r in rows]), "book": np.array([float(r["v1cp_raw"]) for r in rows]),
           "cC": np.array([g(r, "contrib", "CRYPTO") for r in rows]), "cF": np.array([g(r, "contrib", "FUT") for r in rows]),
           "eC": np.array([g(r, "e", "CRYPTO") for r in rows]), "eF": np.array([g(r, "e", "FUT") for r in rows]),
           "M": np.array([float(r.get("M", np.nan)) for r in rows]),
           "flags": np.array([len(r.get("flags") or []) for r in rows]), "missing": np.array([len(r.get("missing") or []) for r in rows])}
    with np.errstate(invalid="ignore", divide="ignore"):
        out["LcC"] = np.where(out["eC"] > 0, out["cC"] / out["eC"], np.nan)
        out["LcF"] = np.where(out["eF"] > 0, out["cF"] / out["eF"], np.nan)
    out["sum_gap"] = np.abs(out["book"] - out["cC"] - out["cF"])
    return out


def read_vol(S: dict) -> dict:
    t = C.vol_test(S["book"], seed=C.SEED + 1)
    arms = {f"block_{b}": C.vol_test(S["book"], block=b, seed=C.SEED + 1 + b) for b in C.BLOCK_ARMS}
    for k in ("LcC", "LcF"):
        x = S[k][np.isfinite(S[k])]
        arms[f"normalised_{k}"] = {"n": int(len(x)), "ratio": float(np.std(x, ddof=1) * C.ANN / C.TGT) if len(x) > 20 else None}
    arms["M_zero_days"] = int((S["M"] == 0).sum())
    return {"test": t, "arms": arms, "verdict": t["verdict"]}


def read_corr(S: dict) -> dict:
    t = C.corr_test(S["cC"], S["cF"], seed=C.SEED + 2)
    arms = {"spearman": C.spearman(S["cC"], S["cF"])}
    k = max(int(round(C.WORST * len(S["book"]))), 5)
    worst = np.argsort(S["book"])[:k]
    arms["worst_10pct_days"] = {"n": int(k), "r": float(np.corrcoef(S["cC"][worst], S["cF"][worst])[0, 1]) if np.std(S["cF"][worst]) > 0 else None}
    act = S["cF"] != 0
    arms["fut_active_days"] = C.corr_test(S["cC"][act], S["cF"][act], seed=C.SEED + 3) if act.sum() >= 20 else {"n": int(act.sum())}
    n7 = len(S["book"]) // 7
    if n7 >= 10:
        a7 = S["cC"][: n7 * 7].reshape(n7, 7).sum(1)
        b7 = S["cF"][: n7 * 7].reshape(n7, 7).sum(1)
        arms["weekly_sums"] = {"n": n7, "r": float(np.corrcoef(a7, b7)[0, 1])}
    return {"test": t, "arms": arms, "verdict": t["verdict"]}


def run(now: datetime | None = None, allow_changed: bool = False) -> dict:
    now = now or datetime.now(UTC)
    g = _gate(now, allow_changed)
    rows = C.window_rows(C.load_rows())
    res = {"ts": C.iso_now(), "read_as_of": now.isoformat(timespec="seconds"), "window": list(C.WINDOW), "days": len(rows)} | g
    if len(rows) < C.MIN_DAYS:
        for i in C.IDS:
            res[i] = {"verdict": "inconclusive", "run": False, "why": f"data-failed: {len(rows)} finalised window days (< {C.MIN_DAYS})"}
        C.save("res_later.json", res)
        return res
    S = series(rows)
    res["flags"] = {"days_with_flags": int((S["flags"] > 0).sum()), "days_with_missing": int((S["missing"] > 0).sum()),
                    "max_sum_gap": float(S["sum_gap"].max()), "first_day": str(S["day"][0]), "last_day": str(S["day"][-1])}
    res["AUD-V1CP-VOL-L"] = read_vol(S) | {"run": True}
    res["AUD-V1CP-CORR-L"] = read_corr(S) | {"run": True}
    C.save("res_later.json", res)
    return res


def record(reg_commit: str) -> list:
    r = C.load("res_later.json")
    rows = []
    for i in C.IDS:
        x = r[i]
        m = {"registered": reg_commit, "family": C.FAMILY[i], "run": x.get("run", False), "window": r["window"], "days": r["days"], "flags": r.get("flags"),
             "changed_pins": r.get("changed_pins"), "test": x.get("test"), "arms": x.get("arms")}
        note = f"BOOKFWD {i}: {x['verdict']}" + (f" ({x.get('why')})" if x.get("why") else "")
        rows.append(C.record(i, "clean_holdout", x["verdict"], m, note=note, data="data/research/bookfwd/res_later.json"))
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "record":
        print(record(a[1]))
    elif a and a[0] == "pins":
        print(json.dumps(pins(), indent=1))
    else:
        print(json.dumps(C.jsonable(run(allow_changed="--allow-changed" in a)), indent=1, default=str)[:4000])
