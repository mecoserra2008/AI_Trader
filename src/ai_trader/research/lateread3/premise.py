"""LATEREAD3 premise (charter v3 PS-1 / RB-1; before the registration of AUD-XSV4-REL24-L). Reads only data that exist
before 2027: AUDIT3's stored arm and panel, the xs.v4 journal and the shadow loop's kline cache to 2026-12-30, the frozen
spec.json hashes. No 2027 line exists or is read.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name lateread3 --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.lateread3.premise
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import later as L

AUDIT3 = C.ROOT / "data" / "research" / "audit3"


def run() -> dict:
    from ai_trader.research.audit3 import common as AC
    from ai_trader.research.audit3 import stats as AS
    from ai_trader.research.audit3 import xsv4 as XV

    checks, info = {}, {}
    # (a) AUDIT3's 24h relative arm as published (report: 0.297 [0.235, 0.355] on 18 origins in A; 0.240 [0.195, 0.287] in B)
    pub = json.loads((AUDIT3 / "res_xsv4.json").read_text(encoding="utf-8"))
    arm = {p: pub["parts"][p]["rel24_q10_q90_miss_origins"] for p in ("A", "B")}
    info["audit3_arm"] = {p: {k: arm[p].get(k) for k in ("n", "days", "e", "lb95", "ub95", "p_hi", "se_cluster", "deff", "p_hi_an")} for p in arm}
    checks["AUDIT3 arm re-read (0.297 / 0.240)"] = abs(arm["A"]["e"] - 0.297) < 5e-4 and abs(arm["B"]["e"] - 0.240) < 5e-4 and arm["A"]["days"] == 18 and arm["B"]["days"] == 17
    # (b) the same arm from AUDIT3's stored panel with the frozen share_arm and AUDIT3's seeds (exact)
    T = pl.read_parquet(AUDIT3 / "xs_token_lines.parquet")
    rep = {}
    for k, p in enumerate(("A", "B")):
        g = T.filter((pl.col("part") == p) & pl.col("pinned") & pl.col("origin24") & pl.col("rel24_miss").is_not_null())
        r = AS.share_arm(g["rel24_miss"].to_numpy(), g["day"].to_numpy(), 0.20, seed=AC.SEED + 100 * k + 5)
        ok = all(abs(r[x] - arm[p][x]) < 1e-12 for x in ("e", "lb95", "ub95", "p_hi")) and r["n"] == arm[p]["n"]
        rep[p] = {"e": r["e"], "lb95": r["lb95"], "ub95": r["ub95"], "n": r["n"], "days": r["days"], "pass": bool(ok)}
        checks[f"AUDIT3 arm {p} rebuilt from its stored panel (exact)"] = ok
    info["stored_panel_rebuild"] = rep
    # (c) the later read's own path (select + measure) on AUDIT3's windows from the raw journal and cache
    allf = XV.first_lines()
    raw = {}
    for k, (p, win) in enumerate((("A", AC.XS_A), ("B", AC.XS_B))):
        sel = L.select(allf, win=win)
        sel_codeonly = L.select(allf, win=win, weights=False)
        pinned00 = [r for r in allf if AC.ms_of(r["S"]) % C.DAY == 0 and win[0] <= AC.ms_of(r["S"]) < win[1] and XV.pinned(r)]
        r, g = L.measure(sel, AC.XS_END, seed=AC.SEED + 100 * k + 5)
        ok = abs(r["e"] - arm[p]["e"]) < 1e-12 and r["n"] == arm[p]["n"] and abs(r["lb95"] - arm[p]["lb95"]) < 1e-12
        raw[p] = {"selected": len(sel), "pinned_00utc_first_lines": len(pinned00), "weights_filter_kept_all": len(sel) == len(pinned00) == len(sel_codeonly),
                  "e": r["e"], "n": r["n"], "days": r["days"], "lb95": r["lb95"], "ub95": r["ub95"], "pass": bool(ok)}
        checks[f"later-read path reproduces AUDIT3 arm {p} from journal + cache (exact)"] = ok
        checks[f"weights filter keeps every pinned 00 UTC line in {p}"] = raw[p]["weights_filter_kept_all"]
    info["raw_rebuild"] = raw
    # (d) the v4 weights hash and the journal / cache now (read only)
    spec = json.loads((AC.XS4_FROZEN / "spec.json").read_text(encoding="utf-8"))
    pref = {k: v[:16] for k, v in spec["files_sha256"].items()}
    info["spec_json_sha256"] = hashlib.sha256((AC.XS4_FROZEN / "spec.json").read_bytes()).hexdigest()
    info["spec"] = {"files_sha256": spec["files_sha256"], "trained_at": spec.get("trained_at"), "git_commit": spec.get("git_commit")}
    checks["WEIGHTS_PREFIX = spec.json files_sha256[:16]"] = pref == L.WEIGHTS_PREFIX
    rows = XV.all_lines()
    S = np.array([AC.ms_of(r["S"]) for r in rows], np.int64)
    last7 = [r for r in rows if AC.ms_of(r["S"]) >= int(S.max()) - 7 * C.DAY]
    info["journal"] = {"lines": len(rows), "first_S": C.iso(S.min()), "last_S": C.iso(S.max()), "lines_last_7d": len(last7),
                       "pinned_share_last_7d": float(np.mean([XV.pinned(r) for r in last7])) if last7 else None,
                       "weights_ok_share_last_7d": float(np.mean([(r.get("model") or {}).get("weights_sha256") == pref for r in last7])) if last7 else None,
                       "any_2027_line": bool((S >= C.ms(2027, 1, 1)).any())}
    checks["no 2027 line read"] = not info["journal"]["any_2027_line"]
    fdec = [r for r in allf if AC.ms_of(r["S"]) % C.DAY == 0 and C.ms(2026, 12, 1) <= AC.ms_of(r["S"]) < C.ms(2026, 12, 30)]
    info["december_00utc_first_lines"] = {"days": len(fdec), "selected": len(L.select(fdec, win=(C.ms(2026, 12, 1), C.ms(2026, 12, 30))))}
    last = {}
    for p in sorted(AC.XS4_RAW.glob("kline_*.parquet")):
        k = pl.read_parquet(p, columns=["ts"])
        last[p.stem[6:]] = int(k["ts"].max()) + C.H1
    toks = XV.tokens_of(last7)
    info["cache"] = {"files": len(last), "first_kept_close": "2024-07-01 (cache keeps history; nothing pruned)",
                     "tokens_in_last_7d_lines": len(toks), "tokens_without_cache": sorted(set(toks) - set(last)),
                     "median_last_close_of_line_tokens": C.iso(int(np.median([last[t] for t in toks if t in last]))) if toks else None}
    checks["every token of the last 7 days of lines has a cache file"] = not info["cache"]["tokens_without_cache"]
    # (e) power at 87 possible origins (2027-01-04 .. 03-31): SE from AUDIT3's day-cluster SE scaled by days
    n_days = (C.WIN[1] - C.WIN[0]) // C.DAY
    se = {p: arm[p]["se_cluster"] * (arm[p]["days"] / n_days) ** 0.5 for p in arm}
    se_pool = float(np.mean(list(se.values())))
    info["power"] = {"origins_max": int(n_days), "se_scaled": se, "se_used": se_pool,
                     **{f"e_true_{e}": C.power(e, se_pool) for e in (0.297, 0.27, 0.25, 0.24)},
                     "at_75pct_coverage_e_0.27": C.power(0.27, se_pool * (1 / 0.75) ** 0.5)}
    # (f) the rule on synthetic extremes
    checks["rule: pass"] = C.rule({"e": 0.30, "lb95": 0.22, "ub95": 0.36, "days": 80})["pass"]
    checks["rule: point above but lb95 not"] = not C.rule({"e": 0.26, "lb95": 0.19, "ub95": 0.33, "days": 80})["pass"]
    checks["rule: contra"] = C.rule({"e": 0.20, "lb95": 0.16, "ub95": 0.24, "days": 80})["contra"]
    checks["rule: too few days"] = not any(C.rule({"e": 0.40, "lb95": 0.30, "ub95": 0.45, "days": 29})[k] for k in ("pass", "contra"))
    checks["read refuses before 2027-04-07"] = _refuses()
    # (g) pins
    now = L.pins()
    diff = sorted(k for k in set(now) | set(L.PINS) if now.get(k) != L.PINS.get(k))
    info["pins"] = now
    checks["later.PINS equal the code"] = not diff
    out = {"all_pass": all(checks.values()), "checks": {k: bool(v) for k, v in checks.items()}, "ran_at": datetime.now(UTC).isoformat(), **info}
    C.save("premise.json", out)
    print(json.dumps(C.jsonable({"all_pass": out["all_pass"], "failed": [k for k, v in checks.items() if not v]})))
    return out


def _refuses() -> bool:
    try:
        L.read(now_ms=C.ms(2027, 4, 6, 23))
    except SystemExit as e:
        return "refuses" in str(e)
    return False


if __name__ == "__main__":
    run()
