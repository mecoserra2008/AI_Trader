"""FUNDDECAY later reads, frozen at the FUNDDECAY premise commit (registered with block FUNDDECAY before any statistic).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name funddecay_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.funddecay.later refit|dbt [--allow-changed]

- OSA-FPHI-REFIT-L: the parent's refitted phi (data/research/funddecay/res_refit.json phi_hat, which must equal the phi_hat of
  the parent's recorded clean_holdout row), frozen. Source: the allperp files (crypto perps, prints < 2027-07-01) if the user
  refreshed them so that >= 300 crypto perps reach 2027-06-30 00:00; otherwise Bybit lake funding (Lake.read_asof('funding',
  2027-07-01 00:00), venue bybit, crypto symbols: latest instruments symbol_type not stock / ETF / commodity / forex), prints
  from 2026-09-01 (with allperp, the lake read is a descriptive arm). 00:00 UTC origins 2027-01-04 .. 2027-06-23 (t + 7 d <=
  2027-06-30); the parent's construction (readaud.fread origins / features, decile extremes, eligibility, D(phi)) and the
  parent's registered statistic (run.osa_segment: band and paired calibration gain, day- and symbol-cluster bootstraps,
  B 2,000). One clean_holdout row: supports iff the band and gain conditions hold with decisive p < 0.05 (and the parent's phi
  was not a grid end); contradicts iff both intervals lie wholly outside the band on one side; inconclusive otherwise, with
  fewer than 300 D(phi) rows or 60 origin days, or (run false) when allperp is not refreshed and fewer than 80 % of the lake's
  crypto symbols with prints in 2027-06 reach 2027-06-30 00:00.
- REP-DECAY-DBT-L: H-AUD-DECAY's statistic (deskaud2.decay eligible / values / test) on Deribit F8 (dbtfund.data.funding_1h at
  2027-07-08 00:00, dbtfund.common.build_f8 to 2027-07-07 00:00), 00:00 origins 2027-01-04 .. 2027-06-30 with t + 7 d <=
  2027-07-07. One clean_holdout row: supports iff median < ln 0.8 and p_reg < 0.05; contradicts iff the 90 % interval lies
  inside [ln 0.8, ln 1.25]; inconclusive otherwise or with fewer than 30 rows; run false if F8 does not reach 2027-07-07.

Both refuse to run before their read date (2027-07-01 / 2027-07-08 00:00 UTC), unless the FUNDDECAY premise passed (RB-1),
and when a pinned function changed (--allow-changed runs anyway and records every changed pin as a deviation).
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

PINS: dict[str, str] = {          # sha256 of the pinned sources at the premise (premise.pins())
    "readaud.origins": "31d95c7efb4d69de8e1898349aa400a57dbca177a542f68e67a8ff92ef5b60e8",
    "readaud.origin_features": "f7fea5b76dcdad632618f8b7b4d49cbe8c24c328bbd6c16ad6b0412ae8dd4dbc",
    "desk.decay_cost": "15ec8463e8d7c09cd35ae3493cfea14d438e172606f061727384d38e9ea026f6",
    "desk.pct_rank": "e3658f86c85dfc1b0ca4b65f17ba722e5584d0b6dec9471b60319580f05bdab3",
    "deskaud2.eligible": "972edb514f29ecbafa2a6a447f21b9048509c80012e5ee0b43a2bf5c53c68016",
    "deskaud2.values": "0bb11ab7ff84e74bac158ca20bcff38b6f5062317f10ad2ae8b59187bf9cef9d",
    "deskaud2.test": "3a9438552b502db950dd314264718d23fb3333b385edcc881a1196ebac4645bd",
    "deskaud2.boot_median": "b5eb0361b0bc630c0490355a186a7b7a3ab8f4825920fa19b25449b22bb9b5be",
    "deskaud2.segment_of": "3fbe93604b0133135dafd16e857f09a8d202191aae25cd2a07cbbefca1b78f33",
    "deskaud2.week_of": "dfed17490216153eca734e57d2532abb277e347dd19993640df15c52a9bf732f",
    "deskaud2.norm_sf": "88f171525f140ae504d20fb682fd9a341af11c4d419196772dcb17cc3e69105a",
    "funddecay.decay_sum": "f9f16eb831f35cdb4c6e822dc5b40078180dfd3b665cc18a46fc001c28617489",
    "funddecay.in_scored_set": "3c978b001e47a164d3e9843c3a1b4ab849934a65977e82debac279f6aed277b8",
    "funddecay.log_ratio": "55f211c5eda6b40d276e54433858043f8f3d98c52dad6d3ad418c8aed9e540e3",
    "funddecay.eligibility_ts": "8086614df23a88e09b23642e0cb878170c1ca66d7aef6de5866da2ffa22053a3",
    "funddecay.window_mean": "052da97cd4da1e2a4f671cd74665685e0c0bf8f6fb2de947a70750a1e3b2921c",
    "funddecay.cost_matrix": "cb5cbf66395f402a8571d85c1e759dc5010e77fe62a0949849d1e231f14a85e8",
    "funddecay.in_pop": "63babb7a9cb187e57fddeb220f735a58bd2701234eae86741cc8cab505d31a56",
    "funddecay.nae": "94b1f3071bde9c20665c57c8222bdcee3d475225de0fc9de31a4910eab071e09",
    "funddecay.mean_p": "927dc01e34835b20086bba8957830c20af9d5aea240132a432edccc02a745666",
    "funddecay.run.mean_bias": "5a2cf59711cd089809cb8edd2420e892a858a75c31adb462b08199e6ae3e5928",
    "funddecay.run.costs": "98c66e54f5299f80b5a70a1d2dfc4de68befa3c1cdb8d3ac2d20ed64380e0012",
    "funddecay.run._inputs": "cf4e2b5635eb26eb45c5db4dde1ddd8069791f5c8ea3db30f06ec49720583015",
    "funddecay.fit_phi": "a3f6ec9ff34ed476c4428b215bec86d6c174e32f132eb7d3efadcb84388a2e2f",
    "funddecay._median_from_weights": "1a9e6403de11a65b13fe02995571c7407eec21ab094aa23e7c5cde0856035158",
    "funddecay.cluster_boot": "c1d37b828ac699598db3c38b8ede57e561d740b41b43717eba50766c271665a9",
    "funddecay.share_p": "a3d8ab6de98e234c3acbd209fc98bddc4237c2f9b6e099d4d260a57a5429ba14",
    "funddecay.band_gain": "0f8325ca12ab17aa7214f9b33a16c8c02314e2d60b83386f3009b0db6ceaae2c",
    "funddecay.osa_part": "6d9badf5a3ceb033564652d74d46d3c93ed6fb36402e79350b389823fe1f030c",
    "funddecay.dbt_part": "2e7745b815a0341459c942677897cbf53ef2ae23d0e3f959db1b46694a3371b1",
    "funddecay.one_read_verdict": "910d10504c5f0d11a0c9525684fbb4c7358a5ba089df1c81cadc1424880e9636",
    "funddecay.eligible": "4d2fb501e9eb08a563f4daefd6b7046cfcf48589a066c25687cfe29390d2dd2e",
    "funddecay.with_s": "d797c5763a4ca357912282fbd6b3ad892aba62c1e59d058fdce9c34e43980bee",
    "funddecay.haud_build": "4812fd062a430578941b07064cc8f8cb1056b4f5cf74ed6b578d52d5d7e37f5f",
    "funddecay.dbt_rows": "747168896da9d0f37dd5bc1f5aeee6117349b8768bf29426276ceb16e7b27687",
    "funddecay.lake_series": "b55eefc4129423a3b224e62d93e0b1cc3c63933bb952d126615d5a92de0eb053",
    "funddecay.panel_from_series": "659550c9cb80c45f46834cb3568c3f9accdce26c4655942d6b1e732320df4b2f",
    "funddecay.allperp_map": "df5b7c9d3626dbd65c9ae410789b93eae4668439b45c42f076a1b18220bc59a8",
    "funddecay.series": "cec522b9ab3aeb5b25807f0637294d1337f1911af7e36b84750821fa9ddbe00a",
    "funddecay.panel": "a16c68ad87d45417b941cd64d917f0f8fed1d09effa3bbcbb623d8a2fb7a3ad1",
    "funddecay.later.refit_l": "b777132207aff2d54ff2c31332514fdc8f7d36978b3530ee8db5cca0eec04884",
    "funddecay.later.dbt_l": "2d7bef2e2064b89e3a6ec706af62e236bcc77d7a939a8c25e714acb3ad9288f1",
    "funddecay.later.parent_phi": "f0de71bf50f1605c399322f25b64c2cd531b4ab20d23fe2fa367a0103dee6791",
    "funddecay.run.y_at": "2c75342977f0e20689d9195c21b42a8998bc421b063d864bfbf16b7697afd08a",
    "funddecay.run.osa_segment": "69e044d369ffa14a9d9e531642befc2cb79bcf6ba8bca08d8dcf2572b1d617b4",
    "funddecay.later.refit_l_segment": "4d0d4595c695943111e54f1a91ddc8ebf0f6b2fe14e4d34275ce89063d8d901a",
    "funddecay.later.dbt_l_rows": "a7ea5dbffaeafe270e5a2e04f6eadf1e59039fa00522e977eb28e2c4c509568c",
    "dbtfund.funding_1h": "d6b3c3fddd877730421ad5a727ec914b3484881cf36e98c636034cce2ee5a522",
    "dbtfund.build_f8": "060877e4369a4adcd14210f387fd00cf95247af0a4d8487c4dfa249734196fbf",
    "constants": "PHI_DESK=0.85;GRID=0.01..0.99/99;LO=-0.2231435513142097;HI=0.22314355131420976;B=2000;SEED=20261245;TRADFI=stock,ETF,etf,commodity,forex;WIN90=7776000000;WIN30=2592000000;desk_phi=0.85;readaud_hi_lo=0.9,0.1",
    "deskaud2.constants": "THR=-0.2231435513142097;HI=0.22314355131420976;B=2000;KNOWN_LAG=60000;SEED=20261229;CUT=1782864000000",
}


def refit_l_segment(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, np.int64)
    return np.where((t >= C.REFIT_L[0]) & (t <= C.REFIT_L[1]), "HO", "")


def dbt_l_rows(t1: np.ndarray, v1: np.ndarray) -> pl.DataFrame:
    """REP-DECAY-DBT-L rows for one coin's hourly prints: F8 to DBT_L_TEND, H-AUD-DECAY rows, the read's origin window."""
    from ai_trader.research.dbtfund.common import build_f8

    T, F8, _ = build_f8(t1, v1, C.DBT_L_TEND)
    if not len(T):
        return pl.DataFrame()
    d = D.haud_build("x", T, T.copy(), F8)
    if not d.height:
        return d
    t = d["t"].to_numpy()
    seg = np.where((t >= C.DBT_L[0]) & (t <= C.DBT_L[1]) & (t + C.WEEK <= C.DBT_L_TEND), "HO", "")
    return d.with_columns(pl.Series("seg", seg)).filter(pl.col("seg") == "HO")


def check_pins(allow_changed: bool) -> list[str]:
    from .premise import pins

    now = pins()
    diff = sorted(k for k in set(now) | set(PINS) if now.get(k) != PINS.get(k))
    if diff and not allow_changed:
        raise SystemExit(f"FUNDDECAY later read: pinned functions changed {diff} (rerun with --allow-changed to record them as deviations)")
    return diff


def _refuse(now_ms: int | None, read_ms: int) -> None:
    now_ms = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
    if now_ms < read_ms:
        raise SystemExit(f"FUNDDECAY later read: refuse to run before {C.iso(read_ms)}")


def parent_phi() -> tuple[float, bool]:
    """phi_hat and edge from res_refit.json; must equal the parent's recorded clean_holdout row (research/hypotheses_results.jsonl)."""
    r = C.load("res_refit.json")
    phi, edge = r.get("phi_hat"), r.get("edge")
    rec = None
    p = C.ROOT / "research" / "hypotheses_results.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        if '"OSA-FPHI-REFIT"' in line:
            row = json.loads(line)
            if row.get("id") == "OSA-FPHI-REFIT" and row.get("segment") == "clean_holdout":
                rec = row["metrics"].get("phi_hat")
    if phi is None or rec is None or abs(float(rec) - float(phi)) > 1e-12:
        raise SystemExit(f"FUNDDECAY later read: parent phi missing or not equal to the recorded row ({phi} vs {rec})")
    return float(phi), bool(edge)


def refit_l(now_ms: int | None = None, allow_changed: bool = False) -> dict:
    from . import run as R

    _refuse(now_ms, C.REFIT_L_READ)
    C.gate()
    dev = check_pins(allow_changed)
    phi, edge = parent_phi()
    ap, ap_info = D.allperp_map(C.REFIT_L_READ, C.ms(2027, 6, 30))
    use_allperp = ap_info["reaching"] >= C.MIN_ALLPERP_L
    ser, info = D.lake_series(C.REFIT_L_AS_OF, C.ms(2026, 9, 1))
    recent = {s: v for s, v in ser.items() if len(v[0]) and v[0][-1] >= C.ms(2027, 6, 1)}
    reach = sum(int(v[0][-1]) >= C.ms(2027, 6, 30) for v in recent.values())
    res = {"id": "OSA-FPHI-REFIT-L", "phi": phi, "edge": edge, "source": "allperp" if use_allperp else "lake", "allperp": ap_info,
           "lake": info | {"recent": len(recent), "reaching_2027-06-30": reach}, "pin_deviations": dev}
    if not use_allperp and (not recent or reach < 0.8 * len(recent)):
        res |= {"verdict": "inconclusive", "run": False, "reason": "allperp not refreshed and lake funding does not reach 2027-06-30 for >= 80 % of the crypto symbols"}
        C.save("res_later_refit.json", res)
        return res
    out = {}
    for nm, src in (("allperp", ap), ("lake", ser)):
        if nm == "allperp" and not use_allperp:
            continue
        P = D.panel_from_series(src, refit_l_segment, realised=True)
        Q = D.eligible(P) if P.height else P
        Q.write_parquet(C.guard(LDIR / f"refit_l_rows_{nm}.parquet"))
        out[nm] = R.osa_segment(Q, phi, edge, C.SEED + 60) if Q.height else {"rows": 0, "days": 0, "part": {"pass": False, "contra": False}}
    seg = out[res["source"]]
    enough = seg["rows"] >= C.MIN_ROWS_L and seg.get("days", 0) >= C.MIN_DAYS_L
    res |= {"verdict": C.one_read_verdict(seg["part"], enough), "run": True, "enough": enough, "segment": seg,
            "lake_arm_descriptive": out.get("lake") if use_allperp else None}
    C.save("res_later_refit.json", res)
    return res


def dbt_l(now_ms: int | None = None, allow_changed: bool = False) -> dict:
    from ai_trader.research.dbtfund import data as DBD
    from ai_trader.research.deskaud2 import decay as DD

    _refuse(now_ms, C.DBT_L_READ)
    C.gate()
    dev = check_pins(allow_changed)
    lk = DBD.lake()
    rows, cov = [], {}
    for e in ("BTC", "ETH"):
        t1, v1 = DBD.funding_1h(e, as_of=C.DBT_L_AS_OF, lk=lk)
        cov[e] = {"last_1h": C.iso(t1.max()) if len(t1) else None, "reaches": bool(len(t1) and int(t1.max()) + C.H1 >= C.DBT_L_TEND)}
        d = dbt_l_rows(t1, v1)
        if d.height:
            rows.append(d.with_columns(pl.lit(e).alias("symbol")))
    res = {"id": "REP-DECAY-DBT-L", "coverage": cov, "pin_deviations": dev}
    if not all(c["reaches"] for c in cov.values()):
        res |= {"verdict": "inconclusive", "run": False, "reason": "Deribit hourly prints do not reach 2027-07-07 00:00"}
        C.save("res_later_dbt.json", res)
        return res
    df = pl.concat(rows, how="vertical_relaxed")
    el = DD.eligible(df)
    y, g, dropped = DD.values(el)
    t = DD.test(y, g)
    part = C.dbt_part(t)
    res |= {"verdict": C.one_read_verdict(part, part["n"] >= 30), "run": True, "test": t, "part": part, "dropped": dropped}
    C.save("res_later_dbt.json", res)
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    allow = "--allow-changed" in a
    which = [x for x in a if not x.startswith("--")] or ["refit", "dbt"]
    for wname in which:
        print({"refit": refit_l, "dbt": dbt_l}[wname](allow_changed=allow))
