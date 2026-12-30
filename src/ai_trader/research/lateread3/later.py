"""AUD-XSV4-REL24-L (LATEREAD3), frozen at the LATEREAD3 registration commit (before 2027-01-04 and before any 2027 data).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name lateread3 --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.lateread3.later [--allow-changed]

Claim: on pinned first-logged xs.v4 lines issued at 00 UTC (forecast hour S at 00:00) from 2027-01-04 to 2027-03-31, the 24h
relative q10-q90 band misses more than 25 % of next-24h relative returns (nominal 20 %).

Lines (AUDIT3's frozen definitions, audit3.xsv4): journal rows id xs4-<S> in data/journal/live_xs_v4; first line per S = the
earliest as_of; kept iff S is 00 UTC in [2027-01-04, 2027-04-01), audit3.xsv4.pinned (every model.code_sha256_ok flag true)
and model.weights_sha256 equals WEIGHTS_PREFIX (the frozen v4 weights at registration; a refit is another model). Per present
token (SPYUSDT excluded): rel24_bp q10 / q90. Outcome: relative 24h log return (bp) = 1e4 (R_s - mean R over the line's
present tokens with both closes), closes from the shadow loop's own kline cache (audit3.xsv4.cache_closes / rel24); miss iff
outside [q10, q90]. Statistic: miss share over token-lines, audit3.stats.share_arm (stationary day bootstrap, mean block 3
days, B 2,000, seed 20261245; one-sided 95 % bounds = 5 / 95 % quantiles; CR1 day-cluster normal companion).
Rule: supports iff e >= 0.25 and lb95 > 0.20; contradicts iff ub95 < 0.25; inconclusive otherwise or with fewer than 30
scored origins (days). One clean_holdout row. Refuses before 2027-04-07 00:00 UTC and when a pinned function changed
(--allow-changed records every changed pin as a deviation).
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import polars as pl

from . import common as C

WEIGHTS_PREFIX: dict[str, str] = {"v4_seed0.pt": "787be7ca6d62addf", "v4_seed1.pt": "f48f2e522071e6c3", "v4_seed2.pt": "ea6c25fcf6921131"}

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (later.pins())
    "audit3.xsv4.all_lines": "d1957f5da25082a2385b62d2522d29a31049c9706f60871273f0669a20db424d",
    "audit3.xsv4.pinned": "c55934916515fe68c45e40a464f775f10667c9352bdd7dd1802ec3b4f2854aa0",
    "audit3.xsv4.first_lines": "02c3784ab355347707e7f9b9d1c21acedfaa7bc1368f49993c9e5a97db66a3b2",
    "audit3.xsv4.token_lines": "20c82d6d630c847f2de77b19677b5c6e05fa86087d973173e040ac1b1fbf2258",
    "audit3.xsv4.tokens_of": "71662f1f9893904c49148b845a71aa0478592c4548d4a67d0e3f4c2e4f64f6ed",
    "audit3.xsv4.cache_closes": "5904a587bb649fba0dd176f14c8e16e48c9ba697aaacea09af1bce1b1e31984d",
    "audit3.xsv4.realised": "f12249d8c4697eb8352f29d08ffe2ba81f2694b54c4f948a2149a9051a6af71c",
    "audit3.xsv4.rel24": "456bba3e8f5f79c98e069aca3f3cfbb40dbe0beaee4c0b06c0a97722ddf04b86",
    "audit3.xsv4.outcomes": "1dcd93ac89b0ae974828bcc59d29b232693a8b8d70909acef4e5d90069eca881",
    "audit3.xsv4.panel": "a41ca1d59bcbddb9adff14c2b85dcffb48e3613f40681e5875d3e96ee6b01991",
    "audit3.stats.share_arm": "edc08a0c090b9155184d222c8db056ee5cd0161857e2d3a14a177b14bc58fa56",
    "sigaud.stats.boot_ratio": "f05b42e1ed43f7cc143b69b658154869a8cc0b0ac9d0a5e3859d76a5f3a7a234",
    "sigaud.stats.day_totals": "a760bf455eb9d46c8728cd3acaf330ffc5094476fb4f68e1178c756e2e3bc1be",
    "sigaud.stats.cluster_se_mean": "f7fc9afe408985d4a902b5e361a5ed09e4110c5dfbb2f9a68ab2e1f994d70329",
    "sigaud.stats.norm_sf": "30c5661d2dee1aba41096293cba39bb3e8a9cc054d08d355cc7998f5eb998cab",
    "lateread3.rule": "d2625378fc0f41fcac6a5b388d41839a1319c5e3bc4c4bc766e991752f487aa5",
    "lateread3.verdict": "fd51280fa6d0507d72ad46eae3c6442adc3dde9435257a54d29f9bcf727f0b3e",
    "lateread3.select": "87b6b604552963a806c0196e502a85439b46f7db2580d6d299744e3fbfab8608",
    "lateread3.measure": "77ed202ad834ad3b72b32ecc528891e0f7673708dfec6ee8038b818f24d65424",
    "audit3.constants": "EXCLUDED=['SPYUSDT'];JOURNAL=data/journal/live_xs_v4;RAW=data/research/xs_v4/raw;N_BOOT=2000;BLOCK=3",
}


def pins() -> dict:
    from ai_trader.research.audit3 import stats as AS
    from ai_trader.research.audit3 import xsv4 as XV
    from ai_trader.research.sigaud import stats as SS

    fns = {"audit3.xsv4.all_lines": XV.all_lines, "audit3.xsv4.pinned": XV.pinned, "audit3.xsv4.first_lines": XV.first_lines,
           "audit3.xsv4.token_lines": XV.token_lines, "audit3.xsv4.tokens_of": XV.tokens_of, "audit3.xsv4.cache_closes": XV.cache_closes,
           "audit3.xsv4.realised": XV.realised, "audit3.xsv4.rel24": XV.rel24, "audit3.xsv4.outcomes": XV.outcomes, "audit3.xsv4.panel": XV.panel,
           "audit3.stats.share_arm": AS.share_arm, "sigaud.stats.boot_ratio": SS.boot_ratio, "sigaud.stats.day_totals": SS.day_totals,
           "sigaud.stats.cluster_se_mean": SS.cluster_se_mean, "sigaud.stats.norm_sf": SS.norm_sf,
           "lateread3.rule": C.rule, "lateread3.verdict": C.verdict, "lateread3.select": select, "lateread3.measure": measure}
    import hashlib
    import inspect

    from ai_trader.research.audit3 import common as AC

    out = {k: hashlib.sha256(inspect.getsource(f).encode("utf-8")).hexdigest() for k, f in fns.items()}
    out["audit3.constants"] = f"EXCLUDED={sorted(AC.EXCLUDED)};JOURNAL={AC.XS4_JOURNAL.relative_to(AC.ROOT).as_posix()};RAW={AC.XS4_RAW.relative_to(AC.ROOT).as_posix()};N_BOOT={AS.N_BOOT};BLOCK={AS.MEAN_BLOCK_D}"
    return out


def select(lines: list[dict], win: tuple[int, int] = C.WIN, weights: dict | bool | None = None) -> list[dict]:
    """First lines whose S is 00 UTC inside win, pinned (code flags) and on the registered v4 weights (weights=False skips
    the weights condition; the premise's comparison only)."""
    from ai_trader.research.audit3 import common as AC
    from ai_trader.research.audit3 import xsv4 as XV

    weights = WEIGHTS_PREFIX if weights is None else weights
    out = []
    for r in lines:
        S = AC.ms_of(r["S"])
        if S % C.DAY or not (win[0] <= S < win[1]):
            continue
        if not XV.pinned(r) or (weights is not False and (r.get("model") or {}).get("weights_sha256") != weights):
            continue
        out.append(r)
    return out


def check_pins(allow_changed: bool) -> list[str]:
    now = pins()
    diff = sorted(k for k in set(now) | set(PINS) if now.get(k) != PINS.get(k))
    if diff and not allow_changed:
        raise SystemExit(f"AUD-XSV4-REL24-L: pinned functions changed {diff} (rerun with --allow-changed to record them as deviations)")
    return diff


def measure(lines: list[dict], end_ms: int, seed: int = C.SEED) -> tuple[dict, pl.DataFrame]:
    """The registered statistic on already selected lines (also used by the premise on AUDIT3's window)."""
    from ai_trader.research.audit3 import stats as AS
    from ai_trader.research.audit3 import xsv4 as XV

    if not lines:
        return {"n": 0, "e": None, "days": 0}, pl.DataFrame()
    from ai_trader.research.audit3 import common as AC

    toks = XV.tokens_of(lines)
    lo = min(AC.ms_of(r["S"]) for r in lines)
    cc = XV.cache_closes(toks, lo, end_ms)
    T = XV.panel(lines, cc, end_ms=end_ms)
    g = T.filter(pl.col("origin24") & pl.col("rel24_miss").is_not_null())
    r = AS.share_arm(g["rel24_miss"].to_numpy(), g["day"].to_numpy(), C.NOMINAL, seed=seed)
    return r | {"lines": len(lines), "tokens": len(toks)}, g


def read(now_ms: int | None = None, allow_changed: bool = False) -> dict:
    from ai_trader.research.audit3 import xsv4 as XV

    now_ms = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < C.READ:
        raise SystemExit("AUD-XSV4-REL24-L: refuses to run before 2027-04-07 00:00 UTC")
    dev = check_pins(allow_changed)
    allf = XV.first_lines()
    sel = select(allf)
    res = {"id": "AUD-XSV4-REL24-L", "pin_deviations": dev, "first_lines_in_window_00utc": sum(1 for r in allf if C.WIN[0] <= _S(r) < C.WIN[1] and _S(r) % C.DAY == 0),
           "selected_lines": len(sel)}
    r, g = measure(sel, C.XS_END)
    rr = C.rule(r)
    res |= {"stat": r, "rule": rr, "verdict": C.verdict(rr), "run": bool(sel)}
    if g.height:
        g.write_parquet(C.guard(C.OUT / "rel24_l_rows.parquet"))
    C.save("res_rel24_l.json", res)
    return res


def _S(r: dict) -> int:
    from ai_trader.research.audit3 import common as AC

    return AC.ms_of(r["S"])


if __name__ == "__main__":
    print(read(allow_changed="--allow-changed" in sys.argv[1:]))
