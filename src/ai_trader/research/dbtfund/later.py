"""DBTFUND IP-1 later reads, frozen at the DBTFUND premise commit (registered with block DBTFUND before any statistic).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name dbtfund_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.dbtfund.later fcap|fread [--allow-changed]

- REP-FCAP-DBT-L: REP-FCAP-DBT's frozen statistic on 8h origins 2027-01-04 00:00 .. 2027-06-30 16:00 (targets end <=
  2027-07-03 16:00); quarterly expanding refits continued (2027-01-01, 2027-04-01); the 2026-07-01 .. 12-26 16:00 origins
  are re-scored as walk's first segment (descriptive only). One clean_holdout row: supports iff mean d > 0 and decisive
  p = max(week-cluster bootstrap p, HLN-DM lag 9 p) < 0.05; contradicts iff the bootstrap ub95 < 0; inconclusive with fewer
  than 250 scored origins.
- REP-FREAD-DBT-L: REP-FREAD-DBT's frozen statistic on 00:00 origins 2027-01-04 .. 2027-06-30 with t + 7 d <= 2027-07-07.
  One clean_holdout row: supports iff median ln ratio < ln 0.8 and the week-cluster bootstrap p_reg < 0.05; contradicts iff
  lb95 > ln 0.8; inconclusive with fewer than 30 eligible origins.

Both refuse to run before 2027-07-08 00:00 UTC, unless the DBTFUND premise passed (RB-1), and when a pinned function changed
(--allow-changed runs anyway and records every changed pin as a deviation). Lake reads are point in time at 2027-07-08 00:00
UTC. If the Deribit hourly prints do not reach the window's end, the read is recorded inconclusive with run false.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as D

MIN_ORIGINS_FCAP = 250
LDIR = C.OUT / "later"

PINS: dict[str, str] = {          # sha256 of the pinned sources at the premise (premise.pins())
    "fcap2.bars4h": "9ad1cb89df60b92d405777bfaf2ce11572a6f796ea2c6d6b062a0e906abd4538",
    "fcap2.perp_features": "1c45531f7899ee478193350d9a1c67c28a9fcd680008a9063a25e97b0d54d2b1",
    "fcap2.design": "117746ea3bac58b875ce709f449a1ebf750409ad10b4dc60ef94ea26414d5ff8",
    "fcap2.walk": "c10117f4c9b3a341dd7e491668352bdd278918f16ef0033f660e4804a55fa510",
    "fundr.r8_series": "a0287b442664ff717bf65a02738a4288a91bc20b59f86e0ffed68b5454484d5a",
    "fundr.latest_known": "79ca705bd7b91678247de45ba51e7246a6bf3ac9d45d8923331ebb3c30d4120c",
    "fundr.window_mean": "81a5d55895e2a83804bf7545058495b8bfd55955dddfec424e2c6e0f4854d638",
    "fundr.trailing_pct": "fce3aefd71b10c7ffe2e8b7c09b44a7951ba1466b7cff8eee0ad4d354f82c6e2",
    "life.dm": "1049dffcca1840a9b9ec9e46f224509700080185688a9a630f3f94b8fb7fb6ed",
    "life.nw_lrv": "2b22fa4129ee358c0b82a502dca6d0f095134eacbc235084a0a18c30555171ff",
    "readaud.origins": "31d95c7efb4d69de8e1898349aa400a57dbca177a542f68e67a8ff92ef5b60e8",
    "readaud.origin_features": "f7fea5b76dcdad632618f8b7b4d49cbe8c24c328bbd6c16ad6b0412ae8dd4dbc",
    "readaud.eligible": "279dade7db3d9261bfbb316276078dae0a7d788edf2d0d4c366b8b32f7272fc7",
    "readaud.arm_values": "692b8ba484a7f025f964506c1ab81782468a90e995efa270130dd89c28b66ef2",
    "readaud.test_median": "d9ff0b1e2f0052d2f347de430e8030a1cf79d0b699e1ddd131e28eb5a98daf6f",
    "readaud.log_ratio": "39942673986c6fe1f90ca4082e656a66ab7246e5c1022f84710c21ea21022e4c",
    "readaud.boot_median": "1a80af96071612e8df52c6bfda3b3ea628a68420cc58a4eae41717ff1af60790",
    "readaud.p_le": "3a7d48054a0de5e8c99bccbcf4feb24c2bf2fca512424eebfa48beb9e55ba27d",
    "readaud.p_ge": "061d80960af2fcab4be514a60ebc8dbaac075621d55118f3fb6648388a065879",
    "readaud.iso_week": "992c0d56b52eea7bb95657260856e2637a7b43e6dc861c5528587d8fd93c4b84",
    "freadbn.week_sign_p": "ab51b569042a18c66423226c0337f59dcfc0656928695c74df81bd04c6c68464",
    "dbtfund.build_f8": "060877e4369a4adcd14210f387fd00cf95247af0a4d8487c4dfa249734196fbf",
    "dbtfund.fcap_segment": "2827b447060b3a21b000fd65575deb7628601ad84439a142cae8c5333b474999",
    "dbtfund.fread_segment": "04066855675c213b1179c9598c3e95da07fb8b539bf685d86e59123a6f789965",
    "dbtfund.week_boot": "94303bbe71c4910d9e66d6eac41ac31f25b6ed40f7ae87d23d35665c7b0f0ebe",
    "dbtfund.fcap_part": "5ba3afe9e5b2e2ea6a9d5521fd918a078eb4ed13737c93adf72848a6b7136a58",
    "dbtfund.fread_part": "60f1bbf9aac2f15e0a699a324de684b4be986f98d1742c0e7572de79fe34c7cb",
    "dbtfund.one_read_verdict": "f32e803804b61a4c33abf090bd8e57e1657abb287f1a6a6acdb4b53229fc3a4b",
    "dbtfund.funding_1h": "d6b3c3fddd877730421ad5a727ec914b3484881cf36e98c636034cce2ee5a522",
    "dbtfund.write_inputs": "8a14c10afbd3b67089afd4e72bff9a5d524395166389850b60b876430470513e",
    "dbtfund._patch": "9be54522c9e477e8ef437f2665f7715c861aa4c838aa351e5efedd9ffa8914ef",
    "dbtfund.origin_d": "af3e6fdfb9ee57f0bd4222c9b825f3f7bb18e342bc7c30a6a89eed223f7af549",
    "dbtfund.fread_origins": "62e2266aba21634938759655c657a88dcda40f1d36c1d97ede9c5c1ca4b3609e",
    "dbtfund.fread_test": "a618b715cae1a88b6cf17e81d30995477106cc27d473feae03415445867ab11c",
    "readaud.constants": "THR=-0.2231435513142097;B=2000;HI=0.9;LO=0.1;SEED=20261229",
    "fcap2.constants": "HZ=18;FEATS=pct,in_side,dpct24,dloi24,dloi24_na,r24z,tsign",
}


def fread_l_segment(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, np.int64)
    return np.where((t >= C.FREAD_L[0]) & (t <= C.FREAD_L[1]) & (t + C.WEEK <= C.FREAD_L_TEND), "HO", "")


def check_pins(allow_changed: bool) -> list[str]:
    from .premise import pins

    now = pins()
    diff = sorted(k for k in set(now) | set(PINS) if now.get(k) != PINS.get(k))
    if diff and not allow_changed:
        raise SystemExit(f"DBTFUND later read: pinned functions changed {diff} (rerun with --allow-changed to record them as deviations)")
    return diff


def _refuse(now_ms: int | None) -> None:
    now_ms = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < C.LATER_READ:
        raise SystemExit("DBTFUND later reads: refuse to run before 2027-07-08 00:00 UTC")


def _series(t_end: int) -> tuple[dict, dict]:
    lk = D.lake()
    out, cov = {}, {}
    for ent in C.ENTS:
        t1, v1 = D.funding_1h(ent, as_of=C.LATER_AS_OF, lk=lk)
        T, F8, cnt = C.build_f8(t1, v1, t_end)
        cov[ent] = {"last_1h": C.iso(t1.max()) if len(t1) else None, "f8_last": C.iso(T[-1]) if len(T) else None, "reaches": bool(len(T) and int(T[-1]) == t_end)} | cnt
        out[ent] = (T, F8)
    return out, cov


def fcap_l(now_ms: int | None = None, allow_changed: bool = False) -> dict:
    _refuse(now_ms)
    C.gate()
    dev = check_pins(allow_changed)
    S, cov = _series(C.FCAP_L_TEND)
    res = {"id": "REP-FCAP-DBT-L", "coverage": cov, "pin_deviations": dev}
    if not all(c["reaches"] for c in cov.values()):
        res |= {"verdict": "inconclusive", "run": False, "reason": "Deribit hourly prints do not reach 2027-07-03 16:00"}
        C.save("res_later_fcap.json", res)
        return res
    for ent, (T, F8) in S.items():
        D.write_inputs(ent, T, F8, C.FCAP_L_TEND, fund_dir=LDIR / "funding", bars_dir=LDIR / "bars")
    keep = D._patch(LDIR / "funding", LDIR / "bars", C.FCAP_L_REFITS, C.FCAP_HO, C.FCAP_L)
    try:
        from ai_trader.research.fcap import fcap2 as F2

        P = pl.concat([F2.perp_features(e) for e in C.ENTS]).sort("t", "sym")
        w = F2.walk(P, True)
    finally:
        D._unpatch(keep)
    od = D.origin_d(P, C.FCAP_L_REFITS, C.FCAP_HO, C.FCAP_L)
    x = od.filter(pl.col("seg") == "HO")
    wb = C.week_boot(x["d"].to_numpy(), x["t"].to_numpy(), seed=C.SEED + 11)
    part = C.fcap_part(w["clean_holdout"]["dm"], wb) | {"dm": w["clean_holdout"]["dm"], "boot": wb, "origins": w["clean_holdout"]["origins"],
                                                         "skill": 1 - w["clean_holdout"]["brier_model"] / w["clean_holdout"]["brier_markov"]}
    enough = part["origins"] >= MIN_ORIGINS_FCAP
    res |= {"verdict": C.one_read_verdict(part, enough), "run": True, "enough": enough, "part": part,
            "rescored_2026H2_descriptive": {"mean_d": w["llm_in_sample"]["dm"]["mean_d"], "p_dm": w["llm_in_sample"]["dm"]["p_gt"]}}
    C.save("res_later_fcap.json", res)
    return res


def fread_l(now_ms: int | None = None, allow_changed: bool = False) -> dict:
    from ai_trader.research.readaud import fread as F

    _refuse(now_ms)
    C.gate()
    dev = check_pins(allow_changed)
    S, cov = _series(C.FREAD_L_TEND)
    res = {"id": "REP-FREAD-DBT-L", "coverage": cov, "pin_deviations": dev}
    if not all(c["reaches"] for c in cov.values()):
        res |= {"verdict": "inconclusive", "run": False, "reason": "Deribit hourly prints do not reach 2027-07-07 00:00"}
        C.save("res_later_fread.json", res)
        return res
    df, cnt = D.fread_origins(S, seg_fn=fread_l_segment)
    el = F.eligible(df)
    t = D.fread_test(el, "7D_LAST", "HO")
    part = C.fread_part(t)
    res |= {"verdict": C.one_read_verdict(part, True), "run": True, "counts": cnt, "eligible": el.height, "test": t, "part": part}
    C.save("res_later_fread.json", res)
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    allow = "--allow-changed" in a
    which = [x for x in a if not x.startswith("--")] or ["fcap", "fread"]
    for wname in which:
        print({"fcap": fcap_l, "fread": fread_l}[wname](allow_changed=allow))
