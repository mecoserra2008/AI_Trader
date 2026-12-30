"""FUNDVEN later reads, frozen at the FUNDVEN premise commit (registered with block FUNDVEN before any statistic and before any
2027 data). Each read refuses before 2027-07-01 00:00 UTC, unless the FUNDVEN premise passed (RB-1), and when a pinned function or
the constants changed (--allow-changed runs anyway and records every changed pin as a deviation). One clean_holdout row per id;
each is read once, regardless of the parent's verdict.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name fundven_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.fundven.later tab|8h|7d|bn [--allow-changed] [--record]

Bybit source (tab, 8h, 7d): fundtot.data.later_panel as of 2027-07-01 00:00 (the allperp files if the user refreshed them so that
>= 300 crypto perps reach 2027-06-30 00:00; otherwise Bybit lake funding from 2026-09-01); FUNDDECAY's construction (READAUD
origins / features, decile extremes, timestamp eligibility with the 24 h count); D(0.85) = E085 > 0. Run false (inconclusive) on
the lake fallback when fewer than 80 % of the lake's crypto symbols with prints in 2027-06 reach 2027-06-30 00:00.

- OSA-FUNDTAB-ROLL-L (tab): the parent's table (fundven.common.table_rows: trailing 90 days, venue x interval x side, >= 30 rows per
  cell, fallbacks side then venue) on Bybit origins 2026-10-01 .. 2027-06-23 for the test months 2027-01 .. 06 (origins 2027-01-04 ..
  06-23); fundven.common.seg_test (month and symbol clusters, seed SEED + 900). Supports iff L is inside (ln 0.8, ln 1.25) and both
  90 % intervals lie inside the band; contradicts iff both lie wholly outside on the same side; inconclusive otherwise, with fewer
  than 300 scored rows or 60 origin days, or run false.
- OSA-FPHI-8H-L (8h): phi 0.66 on the 8 h perps' D(0.85) rows, origins 2027-01-04 .. 06-23; fundtot.run.seg_eval (L = ln(sum real24
  payer / sum E(0.66)); day and symbol cluster bootstraps, seed SEED + 910; fundtot.common.total_part with edge False). Same
  verdict rule; fewer than 150 rows or 60 days: inconclusive.
- OSA-FPHI-7D-L (7d): phi 0.81, cost over 168 h, realised over 7 d (real7), every interval, same rows and rule (seed SEED + 920).
- OSA-FPHI-BN-L (bn): phi 0.75 on Binance USDT-M perps, origins 2027-01-04 .. 06-23 (fundven.data.binance_later: the relx archive
  plus the REST top-up, REPL-2b's filler rule, READAUD's construction, TradFi prefixes out, eligible with the 24 h count, E085 > 0);
  fundtot.run.seg_eval at 0.75 (seed SEED + 930). DATA-FAILED RULE: run false (inconclusive, recorded) unless >= 80 % of the
  Binance symbols with prints in 2026-11 have prints reaching 2027-06-30 00:00; the refresh (relx_data funding monthly archives
  and bnrefresh funding) is a download and the user's decision; this read never downloads.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D

LDIR = C.OUT / "later"
IDS = {"tab": "OSA-FUNDTAB-ROLL-L", "8h": "OSA-FPHI-8H-L", "7d": "OSA-FPHI-7D-L", "bn": "OSA-FPHI-BN-L"}
SEEDS = {"tab": C.SEED + 900, "8h": C.SEED + 910, "7d": C.SEED + 920, "bn": C.SEED + 930}
PINS: dict[str, str] = {          # sha256 of the pinned sources at the premise (premise.pins())
    "fundven.common.table_rows": "8e64e25780efbb36df1c7db42ee4b1d9f83659110412490d5d047ae80cc4bfbc",
    "fundven.common.seg_test": "46079149abd761fe1967edfb6bd86a16a24eac942cd073e1a59245c15bfdec3c",
    "fundven.data.arrays": "5788cab73d90f1a8aa80908fb1c6e77f2f0d738d8a22bae442bb39127781ee32",
    "fundven.data.segment_table": "47aa7b233ecee3e63ef039d9afbaa8a88c5817b9d2e7677193e2a4877e5fd4e4",
    "fundven.data.bybit_later": "30887cc992b6b9bbd7922ce096da09bb354d1e3541c6b35bd547a21f3278e029",
    "fundven.data.with_e168": "ef45f94282462567edcbd4ade131b894b64b084bf3e1f5df9b9f3f8e97aa923a",
    "fundven.data.bn_series": "1a8c83814b8d5a6ccbe9a26adf9e334829f2088ca13f6c82bac385882a698864",
    "fundven.data.binance_later": "07b6ee37dc53d4af66c19f7f82670940b96379a197dd9a3a3d3663d1f381d3ce",
    "fundven.later.read": "ab64068ed0e3d9bbf4e79d0a9b88fd9f52e1e2cf3e8d2e9e8fde7d46b5baf362",
    "fundven.later.bybit_run_ok": "0d9ad053093cd261300143df27224b3c8eee738a807b48a247e71fa605c0744e",
    "fundtot.data.later_panel": "921e6f44a18cb7228246039c08141c0cd7e653f735cae6323333160d93041fb9",
    "fundtot.data.with_e085": "8ae23de6f19f3091cfaf8b6ec5f7c49695fcc780569a91a872b9a42fb0221f28",
    "fundtot.data.eligible24": "337befb735233a3642aaa0f4f03e8ab249b079aba534c3b8def21c344bc9195d",
    "fundtot.data.filler_infos": "f9b7aab97eba3101f0d1c91dc1532159bd298073603af401c0c5fe277847c991",
    "fundtot.data.bn_tradfi": "162ec2dd603779e4d1f36c48efe4fb404ddafdd0a0c146acbbfd4b0d0a0400dc",
    "fundtot.run.seg_eval": "50f24e40bd70d536ddaf899f74953e1c5d049ecf1ce9bf7b4ade3f2bdf0c811b",
    "fundtot.run._num_den": "e86e8a1a42635e493eab04821684e1def5760b4531aa688f3a4e74cacf4ceaf9",
    "fundtot.common.cost": "11eb5eb6d890fd2bbfcb3b9d045290fcac893b39562f32530e81d142c1fc2d89",
    "fundtot.common.band_test": "c3ab8e58effec05c11b5c2fe914a186d782b03cf3c63aae896e82ba59c0b24c4",
    "fundtot.common.ratio_boot": "ed5c5d0eb134bfba56beec29cc6340216a2692990fd9031603c8e68c5715ccb7",
    "fundtot.common.delta_se": "95b577b2ec636adae49a7b0c00039098d076b2a4a68adf4f00f993e5240fab92",
    "fundtot.common.total_part": "e315c67d2f718de03de2d8d852200fb056e4cc57234d1175a2745b67b446c6ec",
    "fundtot.common.log_total": "0e273fd06de1e4e997cc35623821952a10e9f6ab4ac16c0f55a6c7aca2309c04",
    "fundtot.common.cluster_sums": "0a7b16ac0bbb3a4dccf85f81f7add4a1b79abdc4b3de3b7a56c0f8d41889b5b1",
    "funddecay.decay_sum": "f9f16eb831f35cdb4c6e822dc5b40078180dfd3b665cc18a46fc001c28617489",
    "funddecay.data.panel_from_series": "659550c9cb80c45f46834cb3568c3f9accdce26c4655942d6b1e732320df4b2f",
    "funddecay.data.eligible": "4d2fb501e9eb08a563f4daefd6b7046cfcf48589a066c25687cfe29390d2dd2e",
    "funddecay.data.lake_series": "b55eefc4129423a3b224e62d93e0b1cc3c63933bb952d126615d5a92de0eb053",
    "funddecay.data.allperp_map": "df5b7c9d3626dbd65c9ae410789b93eae4668439b45c42f076a1b18220bc59a8",
    "funddecay.data.series": "cec522b9ab3aeb5b25807f0637294d1337f1911af7e36b84750821fa9ddbe00a",
    "readaud.origins": "31d95c7efb4d69de8e1898349aa400a57dbca177a542f68e67a8ff92ef5b60e8",
    "readaud.origin_features": "f7fea5b76dcdad632618f8b7b4d49cbe8c24c328bbd6c16ad6b0412ae8dd4dbc",
    "readaud.eligible": "279dade7db3d9261bfbb316276078dae0a7d788edf2d0d4c366b8b32f7272fc7",
    "desk.decay_cost": "15ec8463e8d7c09cd35ae3493cfea14d438e172606f061727384d38e9ea026f6",
    "constants": "L_ORIGINS=(1799020800000, 1813708800000);L_TABLE_FROM=1790812800000;L_READ=1814400000000;L_MONTHS=[(1799020800000, 1801440000000), (1801440000000, 1803859200000), (1803859200000, 1806537600000), (1806537600000, 1809129600000), (1809129600000, 1811808000000), (1811808000000, 1814400000000)];WINDOW_D=90;MIN_CELL=30;PHI_8H=0.66;PHI_7D=0.81;PHI_BN=0.75;LO=-0.2231435513142097;HI=0.22314355131420976;MIN_ROWS_L=300;MIN_ROWS_L8=150;MIN_DAYS_L=60;BN_REACH=0.8;SEED=20261700;B=2000;desk_phi=0.85;readaud_hi_lo=0.9,0.1",
}


def _guard(now_ms: int | None, allow_changed: bool) -> list[str]:
    from . import premise as P

    now_ms = int(datetime.now(UTC).timestamp() * 1000) if now_ms is None else now_ms
    if now_ms < C.L_READ:
        raise SystemExit("FUNDVEN later reads: refuse to read before 2027-07-01 00:00 UTC")
    pr = C.gate()
    cur = P.pins()
    ref = PINS or pr["pins"]
    changed = sorted(k for k in set(cur) | set(ref) if cur.get(k) != ref.get(k))
    if changed and not allow_changed:
        raise SystemExit(f"FUNDVEN later reads: pinned functions changed {changed} (rerun with --allow-changed to record them as deviations)")
    return changed


def bybit_run_ok(info: dict) -> bool:
    if info.get("source") != "lake":
        return True
    lk = info.get("lake", {})
    return bool(lk.get("symbols_with_june_prints", 0) > 0 and lk.get("reaching_end", 0) >= 0.8 * lk.get("symbols_with_june_prints", 0))


def _verdict(part: dict) -> str:
    return "supports" if part["pass"] else ("contradicts" if part["contra"] else "inconclusive")


def read(which: str, allow_changed: bool = False, now_ms: int | None = None, record: bool = False, frames: dict | None = None) -> dict:
    from ai_trader.research.fundtot import run as FR

    changed = _guard(now_ms, allow_changed)
    lo, hi = C.L_ORIGINS
    res: dict = {"id": IDS[which], "deviations": changed}
    if which == "bn":
        X, info = (frames or {}).get("bn") or D.binance_later()
        run_ok = info["run"]
    else:
        X, info = (frames or {}).get("by") or D.bybit_later()
        run_ok = bybit_run_ok(info)
    res["source"] = info
    if which == "tab":
        tab = D.segment_table(X, C.L_MONTHS) if X.height else {"num": np.array([]), "month": np.array([]), "counts": {}}
        days = int(len(np.unique(X.filter((pl.col("t") >= lo) & (pl.col("t") <= hi))["t"].to_numpy() // C.DAY))) if X.height else 0
        rows = int(len(tab["num"]))
        if not run_ok or rows < C.MIN_ROWS_L or days < C.MIN_DAYS_L:
            res |= {"verdict": "inconclusive", "run": run_ok, "rows": rows, "days": days}
        else:
            s = C.seg_test(tab, SEEDS["tab"])
            res |= {"segment": s, "verdict": _verdict(s["part"]), "run": True, "rows": rows, "days": days}
    else:
        Y = X.filter((pl.col("t") >= lo) & (pl.col("t") <= hi)) if X.height else X
        phi, hours, real = {"8h": (C.PHI_8H, 24.0, "real24"), "7d": (C.PHI_7D, 168.0, "real7"), "bn": (C.PHI_BN, 24.0, "real24")}[which]
        if which == "8h" and Y.height:
            Y = Y.filter(pl.col("interval_h") == 8)
        need = C.MIN_ROWS_L8 if which == "8h" else C.MIN_ROWS_L
        days = int(len(np.unique(Y["t"].to_numpy() // C.DAY))) if Y.height else 0
        if not run_ok or Y.height < need or days < C.MIN_DAYS_L:
            res |= {"verdict": "inconclusive", "run": run_ok, "rows": Y.height, "days": days, "phi": phi}
        else:
            s = FR.seg_eval(Y, phi, False, SEEDS[which], hours=hours, real_col=real)
            res |= {"segment": s, "verdict": _verdict(s["part"]), "run": True, "rows": Y.height, "days": days, "phi": phi}
    p = C.guard(LDIR / f"res_{which}_l.json")
    p.write_text(json.dumps(C.jsonable(res), indent=1), encoding="utf-8", newline="\n")
    if record:
        part = res.get("segment", {}).get("part", {})
        m = {k: res.get(k) for k in ("rows", "days", "run", "deviations", "phi")} | {"L": part.get("L"), "ratio": part.get("ratio"),
                                                                                        "decisive_p": part.get("decisive_p"),
                                                                                        "decisive_p_analytic": part.get("decisive_p_analytic")}
        C.record(IDS[which], "clean_holdout", res["verdict"], m, note=f"FUNDVEN later read {IDS[which]} (frozen at the premise; one read)",
                 data=f"data/research/fundven/later/res_{which}_l.json")
    return res


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else ""
    if w in IDS:
        r = read(w, allow_changed="--allow-changed" in sys.argv, record="--record" in sys.argv)
        print(r["id"], r["verdict"], r.get("rows"), r.get("days"))
