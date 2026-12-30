"""DISCX later read REP-TFDISC-ES-L (registered before 2027-01-01 00:00 UTC and before any 2027 data; frozen at the DISCX
premise commit).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 600 --slots light --threads 1 --name discx_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.discx.later read [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.discx.later record <registration commit>

REP-TFDISC-ES's statistic on 2027 H1: pooled 'weekday' rows (IVV on ES_F, QQQ on NQ_F) dated 2027-01-04 .. 2027-06-25 from
data/raw/ext/{IVV,QQQ}_1d.parquet (raw official open / close; ex-dividend days from the file's own adj_close steps) and
data/raw/ext/{ES_F,NQ_F}_1h.parquet as refreshed (a refresh needs the user's approval and must append, never overwrite, and
update manifest.json's fetch times; none is made here), with the futures QA of discx.data.fut_flags (2027 expiry weeks
2027-03-15 .. 19 and 2027-06-14 .. 18, defect dates and early closes removed); decision discx.stats.disc_seg (day-block
bootstrap B 2,000 seed SEED + 700 as companion; the registered calibrated design-null rule on the 2027 design with the
premise's rho_day, 2,000 draws per threshold, seed SEED + 900). Supports iff q95(b | 0.85) <= b <= q05(b | 1.15) and R^2 >=
max(0.70, q95(R^2 | 0.70)); contradicts iff R^2 < q05(R^2 | 0.70) or b < q05(b | 0.85) or b > q95(b | 1.15); inconclusive
below 40 days (run true); data-failed (inconclusive, run false) when either ETF file has no row
dated on or after 2027-06-25 or either futures file has no kept bar opening at or after 2027-06-25 08:00 ET. Refuses before
2027-07-06 00:00 UTC, without the DISCX premise's all_pass (RB-1), or when a pinned source changed since registration
(--allow-changed reads anyway and records every changed pin as a deviation).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime

from . import common as C
from . import data as DA
from . import stats as ST

PINS: dict[str, str] = {          # sha256 of the pinned sources and constants at registration (pins(); premise step d)
    "discx.data.fetched_ms": "246f4ef7fead45d70f4cd4e06a9beeb57c7fbf5e19b21496d097123ad3d5216f",
    "discx.data.fut_raw": "55dbbb9c144387811c91d3ca1ae337ad882e9a6a72c691afc96f793e629568d3",
    "discx.data.expiry_weeks": "5b61b2a36c063b0f8958d9e7aab7a2f28cffedf4941746ebc20123e657fa36ac",
    "discx.data.fut_flags": "97ec4e54066e3200cc9868b6739a0bafa6c8835b51cc10b0e3cf58c5e6d05926",
    "discx.data.globex_open": "098452753be2dedbe3df240194a1494235569aba3feaf0d00c4182200d4c03ba",
    "discx.data.FutClock": "754c925d41b4f15701366a018064465966c757e923fdf50b80dddae7ec66da32",
    "discx.data._close_hm": "26facdd0b32985461c08a1fceffd1f84bd0bf4be6d3a6d4b63ed6414cd766061",
    "discx.data.etf_1d": "3753b08402a2ceb6745ed0fffbddf58022f7f7a85747a57f5b80eb3a3ceb4e38",
    "discx.data.etf_rows": "b3741bb8002893924e19ab36dcd1dd745e0139f5052c47e9f021b830a028c1c0",
    "discx.data.panel": "505f0618ab3c1ca2011159ddc0920be1760a99b7f8dfc96f90223e04b932ec99",
    "discx.data.usable": "89d4749b4f5da933aba29075fccd5d1bc4d6c8b9fab7114ce6186633ab68270a",
    "discx.data.seg_rows": "c4db352a54a68403ed0ce22bc88dadd8e4b8819de3e6d79c8573719e99eb97fe",
    "discx.data.pooled": "b2753b21544550b74a05ec50f1957a847da9eddd65b573bce58f3ef2dda40e8e",
    "discx.data.day_index": "344450d0562bf3020e7b0c02813080f973967f1112163aab17d9548d26a85da1",
    "discx.stats.ols": "c1ef9bec13fbb1eb856e4cc465a6de735dfec80ad2e72cb7ea95f3a751d2cc84",
    "discx.stats.wols": "ab0134867ee073596f0a86aae09fc8482092e0c7fda4038fee1160a3b1914c7f",
    "discx.stats.nw_se_slope": "5ad8d9297f66ef568785a29c44b8f8bf1d114b1184a3e9775a9aba0b397c844a",
    "discx.stats.allowance": "9ab3283134c0bb725c65bdc2584a8108dc8d59467f7fd0d9aa717c67e5fac881",
    "discx.stats.day_sums": "2e1c8235b188c828c8915d75c0b93a5a0ec7eda8e4ad572c16cae368f27c804b",
    "discx.stats.disc_rule": "5e7218690dcad07f63c2db63622516d2cd1e5f02f897a7df54224a95e177e8c9",
    "discx.stats.residual": "0c7c219a5ddf39300977cb650f05b1089be7d9d01a0b07c549fafb7aeb8f7718",
    "discx.stats.disc_seg": "e7e887d98129c95ddbb8cac507af93f7590c2d09f9cf691cbe6fe2ddc4925cc1",
    "discx.stats.disc_cal": "ce82805b2cbf2827b3961653cc799854d9cb46760754114dab8d1be1d4ce974c",
    "discx.stats.disc_rule_cal": "dcae7a19f247181477a952aea701fc4c013a67e31b4cac0a0c9dd46a44e2b9ec",
    "discx.stats.sim_y_day": "e36c03dc1d33ea08691b466ea6bc5d6d35fdf628f38409be3b9d428253312c42",
    "discx.stats.ols_rows": "ce5a662743bd6ca97fd05cf1fa5e33587d8f9ef922d0b7557db78ddcab971c47",
    "discx.stats.local_scale": "b50ee33d6cd9e65d278359a04cba8d44496ac3d3d3c84f3e67579a2833f1f442",
    "discx.common.t4": "57b3a1db418c6ebb0a896c6ac237ef13e9d0c69efc5110b8dbeec69e7d47bb3e",
    "tfallow.stats.ols_rows": "fc49f3ea670c32e5939321a8531a984c29c2e396ac00c2a92907ab68b2fa71d8",
    "tfallow.stats.local_scale": "f7090558bb3f71ad3b38fc143d7204cc0b18879e7a6b55ba09a4e7a126c78779",
    "discx.common.et_ms": "6bcc40a548a0ec706087dbac6d351141bf07ce07d2f26bb6bdbebfad0cf47a73",
    "discx.common.seg_of": "7a53bd9cf253cf0710b3975ae5de2dd1e68f967a1e3ec9660ef7897f4cecae55",
    "discx.common.q": "f8fb2020fc8113f9e037ab53d07ff4a1943eb8b21bf065d9dc4de415da56744e",
    "discx.common.p_le": "627c970931f9481a485d9ae53e14ee2cb751e979fca00a7c44ab8e298aa26b08",
    "discx.common.p_ge": "dbb57d6071a5d1c9ac4fe141950f66c62a1c57784da598a974b3393b95e4815d",
    "discx.common.day_counts": "dd286163916caf17d06148cc992d525063c5e7d35ed05c82dc26777d09c844f3",
    "discx.common.nw_lrv": "462640166ccea7347ff2a1d130071a687422c96d1e56c5c7254820fbca522998",
    "discx.common.gate": "4f452282f052addef73ad9682e352c11b090725cfec5468ef7f5f81d610722e4",
    "tfallow.stats.ols": "53265ef78ab3e0ba1fd3bc38d9d91baa4d6c4fe7700e38098b26c340bad6cabc",
    "tfallow.stats.wols": "5a2d2396488658834ca83f0593752dcb3dfcfbac3e3d80bf486757c51e64dcdf",
    "tfallow.common.stationary_counts": "d2a14e3a10b51ff28313455690a1b010d21645250344e755993d222253fbae38",
    "tfallow.common.stationary_idx": "60be5ce14f299d3b6fac6017d927a42375dc00c3465b3d3f13ab65aeb6767e1c",
    "tfsessx.common.ny_parts": "ca283d04c4e92be599bcf5236fa9fa8766732ac94154595b8268b149444e79ce",
    "tfsessx.common.trade_date": "e11a60e3f1b64752046c070037fd213324ddbb262f7b321daa1e7f1ddbc03916",
    "tfsessx.common.expiry_weeks": "245c3c78dc25f42ecd2838001a830c5f316fafb088198d9ef821b22ce945fc88",
    "tflong.data.classify": "c1135aba1fa2a928bad25a20cbba3487cb05b481229f18d2707c8181327e032f",
    "tflong.common.nyse_holidays": "056dea7a68b91fa5a678ae676f025db35f1d6e48fea65be4e1268b0eeabb778d",
    "tflong.common.nyse_early": "c619be2ac0b309cff89adc50cdb373421abc80634651375f262f8547447eb1ab",
    "tflong.common.nyse_day": "c1657d51db8192acf79dcd1cc37a7cf790838267105c6c5b9d92f663ee6ef036",
    "tflong.common.nyse_days": "d8574b60754876ca98cd144ee20d90d600ef8503511302ded57419d7090d17f8",
    "discx.later.read": "6bfdfe634fa9b881eb9eb835be8ac8eb09dfb8ff7fda3105a1014baafe64e51f",
    "discx.common.constants": "c1ccbbc488f80b502fbe43d90b7fa7bb5aa93500e63a77ed5bd07685d13e1350",
    "discx.data.DEFECT_GAP": "03631d4380d280e3793f9f1b51e5757798c9cc28c719f151ecc4fce19a67559e",
}


def _fns() -> dict:
    from ai_trader.research.tfallow import common as TAC
    from ai_trader.research.tfallow import stats as TAS
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD
    from ai_trader.research.tfsessx import common as TS

    return {"discx.data.fetched_ms": DA.fetched_ms, "discx.data.fut_raw": DA.fut_raw, "discx.data.expiry_weeks": DA.expiry_weeks,
            "discx.data.fut_flags": DA.fut_flags, "discx.data.globex_open": DA.globex_open, "discx.data.FutClock": DA.FutClock,
            "discx.data._close_hm": DA._close_hm, "discx.data.etf_1d": DA.etf_1d, "discx.data.etf_rows": DA.etf_rows, "discx.data.panel": DA.panel,
            "discx.data.usable": DA.usable, "discx.data.seg_rows": DA.seg_rows, "discx.data.pooled": DA.pooled, "discx.data.day_index": DA.day_index,
            "discx.stats.ols": ST.ols, "discx.stats.wols": ST.wols, "discx.stats.nw_se_slope": ST.nw_se_slope, "discx.stats.allowance": ST.allowance,
            "discx.stats.day_sums": ST.day_sums, "discx.stats.disc_rule": ST.disc_rule, "discx.stats.residual": ST.residual,
            "discx.stats.disc_seg": ST.disc_seg, "discx.stats.disc_cal": ST.disc_cal, "discx.stats.disc_rule_cal": ST.disc_rule_cal,
            "discx.stats.sim_y_day": ST.sim_y_day, "discx.stats.ols_rows": ST.ols_rows, "discx.stats.local_scale": ST.local_scale,
            "discx.common.t4": C.t4, "tfallow.stats.ols_rows": TAS.ols_rows, "tfallow.stats.local_scale": TAS.local_scale, "discx.common.et_ms": C.et_ms, "discx.common.seg_of": C.seg_of, "discx.common.q": C.q,
            "discx.common.p_le": C.p_le, "discx.common.p_ge": C.p_ge, "discx.common.day_counts": C.day_counts, "discx.common.nw_lrv": C.nw_lrv,
            "discx.common.gate": C.gate, "tfallow.stats.ols": TAS.ols, "tfallow.stats.wols": TAS.wols,
            "tfallow.common.stationary_counts": TAC.stationary_counts, "tfallow.common.stationary_idx": TAC.stationary_idx,
            "tfsessx.common.ny_parts": TS.ny_parts, "tfsessx.common.trade_date": TS.trade_date, "tfsessx.common.expiry_weeks": TS.expiry_weeks,
            "tflong.data.classify": TD.classify, "tflong.common.nyse_holidays": TC.nyse_holidays, "tflong.common.nyse_early": TC.nyse_early,
            "tflong.common.nyse_day": TC.nyse_day, "tflong.common.nyse_days": TC.nyse_days, "discx.later.read": read}


def _consts() -> str:
    keys = ("PAIRS", "MANIFEST_KEY", "FUT_TO", "B_LO", "B_HI", "R2_BAR", "N_BOOT", "N_CAL", "BLOCK", "NW_LAG", "SEED", "L_LO", "L_HI", "L_READ", "L_LATEST",
            "L_MIN_DAYS", "CASH_HOURS", "KS", "HS")
    return json.dumps({k: getattr(C, k) for k in keys}, sort_keys=True, default=str)


def pins() -> dict[str, str]:
    out = {k: C.src_sha(f) for k, f in _fns().items()}
    out["discx.common.constants"] = hashlib.sha256(_consts().encode()).hexdigest()
    out["discx.data.DEFECT_GAP"] = hashlib.sha256(repr(DA.DEFECT_GAP).encode()).hexdigest()
    return out


def check_pins(allow_changed: bool) -> list[str]:
    now = pins()
    changed = sorted(k for k in set(PINS) | set(now) if PINS.get(k) != now.get(k))
    if changed and not allow_changed:
        raise SystemExit(f"DISCX later: pinned sources changed {changed} (use --allow-changed to read anyway and record them)")
    return changed


def read(allow_changed: bool = False, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now.date().isoformat() < C.L_READ:
        raise SystemExit(f"REP-TFDISC-ES-L refuses before {C.L_READ}")
    pr = C.gate()
    changed = check_pins(allow_changed)
    futs = {fut: DA.fut_raw(fut) for _, fut in C.PAIRS}
    etfs = {etf: DA.etf_rows(etf, "ext1d") for etf, _ in C.PAIRS}
    last_etf = {k: v["ds"].max() for k, v in etfs.items()}
    last_fut = {}
    for k, d in futs.items():
        fl = DA.fut_flags(d)
        t = d["t"].to_numpy()[~fl["remove"]]
        last_fut[k] = C.iso(t.max()) if len(t) else None
    t_need = C.et_ms(C.L_LATEST, 8)
    run = bool(all(v >= C.L_LATEST for v in last_etf.values()) and all(
        len(d) and int(d["t"].to_numpy()[~DA.fut_flags(d)["remove"]].max()) >= t_need for d in futs.values()))
    out = {"id": "REP-TFDISC-ES-L", "read_at": now.isoformat(), "last_etf_row": last_etf, "last_kept_futures_bar": last_fut, "changed_pins": changed, "run": run}
    if not run:
        out |= {"verdict": "inconclusive", "why": "data-failed: no ETF row / kept futures bar at or after 2027-06-25"}
        C.save("res_later.json", out)
        return out
    P = DA.pooled(("weekday",), lo=C.L_LO, hi=C.L_HI, fut_ds=futs, etf_ds=etfs)
    if P.height:
        r = ST.disc_seg(P["f"].to_numpy(), P["g"].to_numpy(), P["oc"].to_numpy(), P["ds"].to_list(), pr["rho_day"], seed=C.SEED + 700,
                        min_days=C.L_MIN_DAYS)
    else:
        r = {"n_rows": 0, "n_days": 0, "verdict": "inconclusive"}
    out |= {"rows": P.height, "first": P["ds"].min() if P.height else None, "last": P["ds"].max() if P.height else None, "test": r, "verdict": r["verdict"]}
    C.save("res_later.json", out)
    C.log("REP-TFDISC-ES-L", out["verdict"], r.get("b"), r.get("r2"))
    return out


def record(reg_commit: str) -> dict:
    r = C.load("res_later.json")
    t = r.get("test") or {}
    return C.record("REP-TFDISC-ES-L", "clean_holdout", r["verdict"],
                    {"registered": reg_commit, "run": r["run"], "rows": r.get("rows"), "test": t, "changed_pins": r["changed_pins"],
                     "prior": C.PRIOR["REP-TFDISC-ES-L"], "family": "DESKAUD"},
                    note=f"REP-TFDISC-ES-L 2027 H1: {r['verdict']}; b {t.get('b')}, R^2 {t.get('r2')}, days {t.get('n_days')}",
                    data="data/research/discx/res_later.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "read":
        read(allow_changed="--allow-changed" in a)
    elif a and a[0] == "record":
        record(a[1])
    else:
        raise SystemExit(__doc__)
