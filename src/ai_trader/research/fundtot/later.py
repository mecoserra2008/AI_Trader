"""FUNDTOT later read OSA-FPHI-TOTAL-L, frozen at the FUNDTOT premise commit (registered with block FUNDTOT before any
statistic and before any 2027 data).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name fundtot_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundtot.later total [--allow-changed]

OSA-FPHI-TOTAL-L: the parent's total-calibrated phi_T (data/research/fundtot/res_total.json, which must equal the phi_T of the
parent's recorded clean_holdout row on origin), frozen. Source: the allperp files (crypto perps, prints < 2027-07-01) if the
user refreshed them so that >= 300 crypto perps reach 2027-06-30 00:00; otherwise Bybit lake funding
(Lake.read_asof('funding', 2027-07-01 00:00), venue bybit, crypto symbols, prints from 2026-09-01). 00:00 UTC origins
2027-01-04 .. 2027-06-23 (t + 7 d <= 2027-06-30); FUNDDECAY's construction (READAUD origins / features, decile extremes,
timestamp eligibility with the 24 h count), D(0.85) = E085 > 0; the parent's statistic (run.seg_eval: L = ln(sum realised
24 h payer funding / sum E(phi_T)), day- and symbol-cluster bootstraps B 2,000, seeds 20261500 / 20261501). One
clean_holdout row: supports iff phi_T was not a grid end, L is inside (ln 0.8, ln 1.25) and max(p_band day, p_band symbol)
< 0.05; contradicts iff both 90 % intervals lie wholly outside the band on the same side; inconclusive otherwise, with fewer
than 300 D(0.85) rows or 60 origin days, or (run false) when allperp is not refreshed and fewer than 80 % of the lake's
crypto symbols with prints in 2027-06 reach 2027-06-30 00:00.

Refuses to run before 2027-07-01 00:00 UTC, unless the FUNDTOT premise passed (RB-1), and when a pinned function changed
(--allow-changed runs anyway and records every changed pin as a deviation).
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D

LDIR = C.OUT / "later"
SEED_L = 20261500

PINS: dict[str, str] = {          # sha256 of the pinned sources at the premise (premise.pins())
    "readaud.origins": "31d95c7efb4d69de8e1898349aa400a57dbca177a542f68e67a8ff92ef5b60e8",
    "readaud.origin_features": "f7fea5b76dcdad632618f8b7b4d49cbe8c24c328bbd6c16ad6b0412ae8dd4dbc",
    "readaud.eligible": "279dade7db3d9261bfbb316276078dae0a7d788edf2d0d4c366b8b32f7272fc7",
    "desk.decay_cost": "15ec8463e8d7c09cd35ae3493cfea14d438e172606f061727384d38e9ea026f6",
    "funddecay.decay_sum": "f9f16eb831f35cdb4c6e822dc5b40078180dfd3b665cc18a46fc001c28617489",
    "funddecay.eligibility_ts": "8086614df23a88e09b23642e0cb878170c1ca66d7aef6de5866da2ffa22053a3",
    "funddecay.window_mean": "052da97cd4da1e2a4f671cd74665685e0c0bf8f6fb2de947a70750a1e3b2921c",
    "funddecay.data.eligible": "4d2fb501e9eb08a563f4daefd6b7046cfcf48589a066c25687cfe29390d2dd2e",
    "funddecay.data.lake_series": "b55eefc4129423a3b224e62d93e0b1cc3c63933bb952d126615d5a92de0eb053",
    "funddecay.data.panel_from_series": "659550c9cb80c45f46834cb3568c3f9accdce26c4655942d6b1e732320df4b2f",
    "funddecay.data.allperp_map": "df5b7c9d3626dbd65c9ae410789b93eae4668439b45c42f076a1b18220bc59a8",
    "funddecay.data.series": "cec522b9ab3aeb5b25807f0637294d1337f1911af7e36b84750821fa9ddbe00a",
    "funddecay.data.files": "ebd3c896e6488e0b440be6625f4af62f6dd766364dd9160c672d3be96d87132c",
    "funddecay.data.universe": "a61dc78633e0fa40b4673c2b1f6f83340cddbc831fa4083057823473150c82bb",
    "funddecay.data.kind_of": "ac5940629330d7eb0891477e06262e4e919fd5d07a15024500373d1da2a606b8",
    "fundtot.cost": "11eb5eb6d890fd2bbfcb3b9d045290fcac893b39562f32530e81d142c1fc2d89",
    "fundtot.log_total": "0e273fd06de1e4e997cc35623821952a10e9f6ab4ac16c0f55a6c7aca2309c04",
    "fundtot.total_fit": "ffc0e5b496a320fe5e753357dc3896e11ddd6a63ef6c15bce7302922cfca3ddb",
    "fundtot.cluster_sums": "0a7b16ac0bbb3a4dccf85f81f7add4a1b79abdc4b3de3b7a56c0f8d41889b5b1",
    "fundtot.ratio_boot": "ed5c5d0eb134bfba56beec29cc6340216a2692990fd9031603c8e68c5715ccb7",
    "fundtot.delta_se": "95b577b2ec636adae49a7b0c00039098d076b2a4a68adf4f00f993e5240fab92",
    "fundtot.norm_sf": "88f171525f140ae504d20fb682fd9a341af11c4d419196772dcb17cc3e69105a",
    "fundtot.band_test": "c3ab8e58effec05c11b5c2fe914a186d782b03cf3c63aae896e82ba59c0b24c4",
    "fundtot.total_part": "e315c67d2f718de03de2d8d852200fb056e4cc57234d1175a2745b67b446c6ec",
    "fundtot.data.with_e085": "8ae23de6f19f3091cfaf8b6ec5f7c49695fcc780569a91a872b9a42fb0221f28",
    "fundtot.data.later_panel": "921e6f44a18cb7228246039c08141c0cd7e653f735cae6323333160d93041fb9",
    "fundtot.run.seg_eval": "50f24e40bd70d536ddaf899f74953e1c5d049ecf1ce9bf7b4ade3f2bdf0c811b",
    "fundtot.later.total_l": "10e45d547af5c85a5ac7a66f6feff6ade6b9df626d37755e5c7d12ff4754ef1a",
    "fundtot.later.parent_phi": "c2f59e084f8a92014f0ad6318121b149fadd99460a80dd87e67355be2860c790",
    "constants": "PHI_DESK=0.85;GRID=0.01..0.99/99;LO=-0.2231435513142097;HI=0.22314355131420976;B=2000;SEED=20261400;TOTAL_L=(1799020800000, 1813708800000);READ=1814400000000;LAKE_FROM=1788220800000;MIN_ROWS_L=300;MIN_DAYS_L=60;MIN_ALLPERP_L=300;desk_phi=0.85;readaud_hi_lo=0.9,0.1;TRADFI=stock,ETF,etf,commodity,forex",
}


def parent_phi() -> tuple[float, bool]:
    """phi_T from res_total.json, checked against the parent's recorded clean_holdout row (origin's results file)."""
    r = C.load("res_total.json")
    phi = r["phi_T"]
    txt = subprocess.run(["git", "show", "origin/main:research/hypotheses_results.jsonl"], cwd=C.ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    rows = [json.loads(x) for x in txt.splitlines() if '"OSA-FPHI-TOTAL"' in x]
    rec = [x for x in rows if x.get("id") == "OSA-FPHI-TOTAL" and x.get("segment") == "clean_holdout"]
    if not rec or rec[-1]["metrics"].get("phi_T") != phi:
        raise SystemExit(f"FUNDTOT-L: res_total.json phi_T {phi} does not equal the parent's recorded clean_holdout row")
    return float(phi), bool(r["edge"])


def total_l(allow_changed: bool = False, now_ms: int | None = None) -> dict:
    from . import premise as P
    from . import run as R

    now_ms = int(datetime.now(UTC).timestamp() * 1000) if now_ms is None else now_ms
    if now_ms < C.TOTAL_L_READ:
        raise SystemExit("OSA-FPHI-TOTAL-L: refuses to read before 2027-07-01 00:00 UTC")
    C.gate()
    cur = P.pins()
    changed = sorted(k for k in set(cur) | set(PINS) if cur.get(k) != PINS.get(k))
    if changed and not allow_changed:
        raise SystemExit(f"OSA-FPHI-TOTAL-L: pinned functions changed {changed} (rerun with --allow-changed to record them as deviations)")
    phi, edge = parent_phi()
    E, info = D.later_panel(C.TOTAL_L_AS_OF, C.TOTAL_L)
    X = E.filter(pl.col("E085") > 0) if E.height else E
    res = {"phi_T": phi, "edge": edge, "source": info, "deviations": changed, "rows": X.height}
    run_ok = True
    if info.get("source") == "lake":
        lk = info.get("lake", {})
        run_ok = lk.get("symbols_with_june_prints", 0) > 0 and lk.get("reaching_end", 0) >= 0.8 * lk.get("symbols_with_june_prints", 0)
    days = int(len(np.unique(X["t"].to_numpy() // C.DAY))) if X.height else 0
    res["days"] = days
    if not run_ok or X.height < C.MIN_ROWS_L or days < C.MIN_DAYS_L:
        res |= {"verdict": "inconclusive", "run": run_ok, "reason": "coverage" if not run_ok else "fewer than 300 rows or 60 days"}
    else:
        s = R.seg_eval(X, phi, edge, SEED_L)
        part = s["part"]
        res |= {"segment": s, "verdict": "supports" if part["pass"] else ("contradicts" if part["contra"] else "inconclusive"), "run": True,
                "decisive_p": part["decisive_p"], "decisive_p_analytic": part["decisive_p_analytic"]}
    p = C.guard(LDIR / "res_total_l.json")
    p.write_text(json.dumps(C.jsonable(res), indent=1), encoding="utf-8", newline="\n")
    m = {"phi_T": phi, "rows": X.height, "days": days, "run": res["run"], "source": info.get("source"), "deviations": changed,
         "decisive_p": res.get("decisive_p"), "decisive_p_analytic": res.get("decisive_p_analytic")}
    if "segment" in res:
        sp = res["segment"]["part"]
        m |= {"L": sp["L"], "ratio": sp["ratio"], "ci90_day": res["segment"]["day"]["ci90"], "ci90_symbol": res["segment"]["symbol"]["ci90"]}
    C.record("OSA-FPHI-TOTAL-L", "clean_holdout", res["verdict"], m, note="FUNDTOT later read (frozen at the premise; one read)")
    return res


if __name__ == "__main__":
    if sys.argv[1:2] == ["total"]:
        r = total_l(allow_changed="--allow-changed" in sys.argv)
        print(r.get("verdict"), r.get("rows"), r.get("days"))
