"""FUTPANEL IP-1 later reads, frozen at the FUTPANEL premise commit: OSA-FUTRV-AR-L, TRT-FUTRV-HL-L, REP-SIGBIAS-FUT-L,
OSA-FUTVOL-RANGE-L.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name futpanel_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.futpanel.later run [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.futpanel.later record <registration commit>

Refuses to run before 2028-01-10 (UTC), unless the FUTPANEL premise passed (RB-1), and when a pinned source changed since
registration (--allow-changed runs anyway and records every changed pin as a deviation). Data: the forward producer's merged
cache data/research/trendsr/forward/raw (newest value per date, i.e. yfinance revisions up to the read are kept: a
disclosed proxy for point-in-time bars); files absent there fall back to TRENDSR's frozen cache (YM is not in the
producer's list, so ES_YM has no 2027 origins unless the feed adds it). If the forward cache's last bar is before
2027-12-24 every read is recorded inconclusive with run false (data-failed).

OSA-FUTRV-AR-L: the frozen primary (rv.primary_rows on the raw level, rv.cw_pool) on the global 20-session grid from
2027-01-04 with windows ending by 2027-12-31; spreads with >= 3 origins; supports iff mean CW > 0 and decisive p < 0.05;
contradicts iff the pooled MSPE ratio's bootstrap lb95 > 1; inconclusive otherwise or with fewer than 10 spreads.
TRT-FUTRV-HL-L: kappa over the IS full period (2005-01-04 .. 2026-06-30) vs 2027-01-04 .. 12-31 on the parent's IS units
(>= 504 common sessions in each IS half) with >= 200 common sessions in 2027 (traits.pair_test, traits.hl_new_rule).
REP-SIGBIAS-FUT-L: b over the IS full period vs 2027 on the parent's IS units with >= 160 origins in 2027 (traits.sig_test,
traits.sig_rule). OSA-FUTVOL-RANGE-L: the frozen vol.market_forecasts (h 5; CC, GK, V11) on the parent's markets with >= 150
origins whose window ends in 2027; passes iff GK-HAR beats both CC-HAR and V11 by >= 2 % QLIKE with decisive p < 0.05
(vol.gain_test); contradicts iff GK vs CC's bootstrap p95 and cluster ub95 are both below 0. One clean_holdout row per id.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime

import numpy as np

from . import common as C
from . import data as DA
from . import rv as RV
from . import traits as TR
from . import vol as VO

IDS = ("OSA-FUTRV-AR-L", "TRT-FUTRV-HL-L", "REP-SIGBIAS-FUT-L", "OSA-FUTVOL-RANGE-L")
PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (pins(); FUTPANEL premise)
    "trendsr.run.futures_frames": "2d1c7c8a3f903b955d5eaa0182930fa12f4df3e1a02aecb02663f84a3725a814",
    "trendsr.run.set_costs": "cd871cc3b2ca570b8fa668ba8b8d90d1d3575e6e7660bab66e73835c729f34a1",
    "trendsr.run.fx_dict": "5dad4800b915456bbf77509550764b9b42ab93864b21d0619dbb7735a63cdbdd",
    "trendhs.panel.inputs": "036eca61ebab729cf64189b22c8eb5e559b8d527b9dbede269c94741cf52d880",
    "trendhs.common.spearman": "1e26247b76b95b8826955b14db09646556588d3f8781098c8a65dd2793d41e57",
    "trendhs.common.rank": "570f28e02fd7a961e4379f393d780d6086c264904189478b82b55a78a7be222e",
    "trendhs.common.resid": "be24a1623b69d191088c83c0abb364e859fefbf031f7c08d81b5de06524b718a",
    "trendhs.common.fisher": "2a319610ccbe8bca9d6a9a6db4e942ccbd513e9287a2602330a16f38c615b41b",
    "trendhs.common.dummies": "47c83f8929c1e3f63952ddf2c1c00d4a2ba1d256c2ed7865e8200c900b567a75",
    "trendhs.common.halves_test": "09e7e546b7c088858824b1eb2106d1d1c61f9672f33fc136908dc86d406b086b",
    "trendhs.common.perm_p": "8617af195acb1851daac8137862c252259a2c513b6434c58765b819d9cdfe7cf",
    "trendhs.common.boot_summary": "b93d5eb88ea7dc607be54600ac311e8e1b1e2fcae9321bd9e4c00bf041a5a3a2",
    "trendhs.common._draws": "7d50ee4543121dbbaf8ebcc56871e1ffe56edd19f4339cf317cf19e9ed37a88c",
    "trendhs.common.partial": "85321f49f4eabb7298e6666665f83f9c1449cda0c40cea07fdbc9548149c1210",
    "futpanel.common.t_sf": "67e18b427f0596abfc47d92e48bec046e72ad204c4b095387e72c852c8cccf9c",
    "futpanel.common.nw_lag": "a2cb3db2385ef00936b9ce5f4c6bfc0db3ace69df57ba208cd422b30c1218bea",
    "futpanel.common.nw_se_mean": "bff12ee41f4d9dbc42645993a4a4270acc08217b019809fbcaadef3acedea9cc",
    "futpanel.common.nw_test": "c11868afa9c114e950a9a6c47edd4f4604ad2dfae0211c2463d94f9630d29f99",
    "futpanel.common.cluster_test": "8cf813729c99dc35f39a454acb6a18f071e5143f711f801e2a23239cea3fd980",
    "futpanel.common.stationary_index": "b727ab9c655e7aaf290d59440b8e44e608d7d6d905fbd072c722afc04129cc64",
    "futpanel.common.boot_p_le0": "33952586de4cf6a8289841d0841f7013aed4bb47755fd59e397cdf3e257b7b0a",
    "futpanel.common.pmax": "fecdeffc7a3785c80ff386ab570fd6159a9796ac5161f77ad6ca9d959b9b1377",
    "futpanel.data.source_ctx": "46ed509ea421ceb789c3b8650b957086bceb9d35296d52f12a4ad35b53ed1321",
    "futpanel.data.leg_frames": "5682d6afc311e51db9445aa3a9555204a036672034d346448ca12e54f3c28072",
    "futpanel.data.leg_index": "13a5f5ea691be390a86da71b8768545dfe0eb3474b9ee0eb452147380114ded4",
    "futpanel.data.rolling_beta": "6dd4679b62bb3c7f37eadce627e3a815fdf959c69de6977f59c6809a4cc3db44",
    "futpanel.data.spread_frame": "686f51dbe4d4604a13dc09917ce9abd487e295e13bfe897aa52c7346e6de4fd5",
    "futpanel.data.target": "8c7c458b51009e032f3ff7105d029b486ff3d4bfd0447e0da2975b31165b2b6d",
    "futpanel.data.spreads": "711801eff2aaf28affa42a7e25d052061bef5610a95839eb791f2bc0345a2f1a",
    "futpanel.data.union_calendar": "1a4a19c64ccf42b3ecb4303b1695bd034603c8f14624aae799ec957b76bd7892",
    "futpanel.data.origin_dates": "2420109a0142447548349e821a4f40a349a89af8223814d4b810274e22ba5477",
    "futpanel.data.legs_of": "138ba51818857895c8c2419bcf1295ab99520d8861a42bfbbc589f495a0f5098",
    "futpanel.data.all_leg_codes": "5afb6d843b41f0b704947e278911e5de5c174b002602b141ebc91c5eb4d16a93",
    "futpanel.data.v11_inputs": "344e7da6628dcf448454063c4ba33744f2757417623528780fb78bb6c850bfcf",
    "futpanel.data.v11_pre": "68e175b1cb259ff70c1d35648e7452101ec67e447ec52fd8f79d0da294faa070",
    "futpanel.rv._cums": "f32094f894eba349481d7014ae984bdca918ee7def98cd84109b1ef0dbf136f4",
    "futpanel.rv.ar_at": "cc10ac0d9b8cd58c448b2bc17fceb39322b31730ca6ef3e5e37ec991a01ed1b7",
    "futpanel.rv.pairs_ok": "bcdbc52983a896d99a9f9dce749b0d87db8d3448abfcc7afef884fa7d063f938",
    "futpanel.rv.origin_positions": "e4dd9f324ab793276fc64ffd960d09649078181bd1e1d5f8a80eef15531b6140",
    "futpanel.rv.grid_date_of": "7a52e8d20eedb8b6d213c0910fa0ce1c08e4d66c28300cdc8c0c7559b73b38a0",
    "futpanel.rv.primary_rows": "3e9f1769fdcb70ac977d55e5dd6755120cc2cc00d0b864015effb38508589cfd",
    "futpanel.rv.cw": "0557a4cbb76f890e55f9da0ae205dde3cfb1283cd39e0c750bd19e920d3ab845",
    "futpanel.rv.cw_pool": "8d62f9e23b804e9249b475b31d8e4a0be43d3d891e22be72adfa0f41cd460ebe",
    "futpanel.traits.log_indices": "6d993bc5e73976af773d06dacd321236358e6a39192f645917aac1cb1eee2700",
    "futpanel.traits.within_class_pairs": "1970a1f67d95ffd061e5bfaff13cf063dd1461dbdc01c605e5bf2585277ee3e9",
    "futpanel.traits.hl_window": "d6db693c026c3f6c4c4eb6c94e954f74b3e88ed49c89a9326c52c6d56a972481",
    "futpanel.traits.hl_table": "d2e5cefbb6f8c759adefff88c384d9e7fab45e239bce51953f8d0e2e2893e2b0",
    "futpanel.traits.hl_units": "2703f8c6a3bdd79024e66ebebd7b5c6f8de0e4075837a2a3008a4c14e7f6cf72",
    "futpanel.traits.hl_arrays": "63f298e4906cb473f867a30cf4892fba79eed9886dd0c09d399725b527dd5444",
    "futpanel.traits.pair_test": "6ece0791f70ca88b0764fa44a093eab62693c814e184f4b8bb48cf78acf17eb1",
    "futpanel.traits.hl_new_rule": "4910a570250be3c2b73193e94094eb4067271dfc71970e68074718620c7c2bb6",
    "futpanel.traits.sig_origins": "e836af82942dfcc49a92a734fff2b422e35d196631c3823c6bf9eb877623dace",
    "futpanel.traits.sig_window": "44f381c0355faccbaf018b68db66876a18df2261e50d26906898570d3ef97c57",
    "futpanel.traits.sig_table": "a517b0667dc8b5adc55d674de5b09168256f6deef57262a6f507ab8af52dfb07",
    "futpanel.traits.sig_units": "23bb904ac31bb17a625e9bd6385912cf6354e7beb84e7db32c4b3c61be2c5a1c",
    "futpanel.traits.sig_test": "7ae42145b79479290fe90bff01b46d36113ed6892401e18c9193df729faa1c6d",
    "futpanel.traits.sig_rule": "c7a592239e0b22aeb569ee6f81e56981ba46d1c981ede9efb6cba57263874862",
    "futpanel.data.ohlc_frame": "0ca3db023123736bdd3e0b40589e93f6c9eebdba1f4059afed582663dfe85a7c",
    "futpanel.data.range_proxies": "f7f0eb0b306fd8c73cd649325f3518d9964ea2ec9d520757c981fc3b263d85f9",
    "futpanel.vol.har_x": "87ade16d7af0501424de0241557ab6b46703646a767029827155f8c52915bbac",
    "futpanel.vol.rv_target": "d484e2cff417306469871ea741d208bf8eefca012a8b4e8ead86954213adcff0",
    "futpanel.vol.qlike": "bc2872b986d15ddfb0e9d1f3a9fd82efcaf562036bfd06b1ab5eaa244a318514",
    "futpanel.vol.market_forecasts": "18a165a072df6cd629581efc8866f4629419445ccdf7c98cd92bf1d47eeeaec2",
    "futpanel.vol.segment": "7d3433bde86c674a3380cae2e1f9c63e8a01c9fb87b1e020a1fdab935a4c5120",
    "futpanel.vol.gain_test": "8b0b02656407852ee05ab438a008881803520029401bdfb7ce696b82ed5d6c5c",
    "futpanel.later.read_rv": "d766b16bfcbe76d3c993c6a40509e706eb43ea6172cd55c54357eae65dd04a1a",
    "futpanel.later.read_hl": "d9b86fd1eb3bbee5a03184bf1847e6a95ce73658bd46029c1637cf3c04f896ef",
    "futpanel.later.read_sig": "dd96475537661f7e59f00f9c4232d1cb372ac3cb21af8c0519f05f93edd2be90",
    "futpanel.later.read_vol": "099482cb773b3a429d5f5740f4acdcd425917a2badd3f605728f7fbd0bc770c8",
    "futpanel.later.run": "9c9aa3754c7d06fcba06abb26434248485334c7c2c678e9440c56cf8d8b5db82",
    "futpanel.later._gate": "aec8e40bba5d91392f6a8a3128f715cbb8e30f8168345b502a4e94df02ecae31",
    "file:trendsr/engine.py": "cdd55f225898008db2ea82ec0bf60a3320c373818843cbc98224be4b4e2f3f39",
    "file:v11u/fastv11.py": "d732f18167dead5bdf3b13f35706bf1ecca1a4ab0f13c17180ab6a909bf679b2",
    "file:trendsr/data.py": "4d2467b6b3057453795eb66eb12f619eb72b408af6704b03b88d5b7a631d163c",
    "futpanel.constants": "55851115b06207f25e7a50d3a88e29ce81d42c3ca5f2b287d41c51ed842a27a0",
}


def constants() -> dict:
    k = ("IS0", "IS1", "HO0", "TRAIN0", "H1", "H2", "LATER", "LATER_READ", "LATEST_FIRST_BAR", "H", "MIN_TRAIN", "MIN_ORIG_HO", "MIN_SPREADS",
         "BETA_WIN", "BETA_MIN", "MIN_SESS_HALF", "MIN_SESS_LATER", "MIN_ORIG_SIG_HALF", "MIN_ORIG_SIG_LATER", "SIG_FLOOR", "MIN_UNITS", "PART_BAR",
         "LB_BAR", "CONTRA_BAR", "LEVEL", "GROUP", "SEED", "N_BOOT", "PPY", "VOL_H", "VOL_MIN_TRAIN", "MIN_ORIG_VOL_LATER", "GAIN_BAR")
    out = {x: getattr(C, x) for x in k} | {"SPREADS": DA.SPREADS, "CRUSH_W": DA.CRUSH_W, "YM": DA.YM}
    return json.loads(json.dumps(out, default=str, sort_keys=True))


def pins() -> dict:
    from ai_trader.research.trendhs import common as TH
    from ai_trader.research.trendhs import panel as TP
    from ai_trader.research.trendsr import data as D
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import run as R
    from ai_trader.research.v11u import fastv11 as F

    fns = {"trendsr.run.futures_frames": R.futures_frames, "trendsr.run.set_costs": R.set_costs, "trendsr.run.fx_dict": R.fx_dict,
           "trendhs.panel.inputs": TP.inputs, "trendhs.common.spearman": TH.spearman, "trendhs.common.rank": TH.rank,
           "trendhs.common.resid": TH.resid, "trendhs.common.fisher": TH.fisher, "trendhs.common.dummies": TH.dummies,
           "trendhs.common.halves_test": TH.halves_test, "trendhs.common.perm_p": TH.perm_p, "trendhs.common.boot_summary": TH.boot_summary,
           "trendhs.common._draws": TH._draws, "trendhs.common.partial": TH.partial,
           "futpanel.common.t_sf": C.t_sf, "futpanel.common.nw_lag": C.nw_lag, "futpanel.common.nw_se_mean": C.nw_se_mean,
           "futpanel.common.nw_test": C.nw_test, "futpanel.common.cluster_test": C.cluster_test, "futpanel.common.stationary_index": C.stationary_index,
           "futpanel.common.boot_p_le0": C.boot_p_le0, "futpanel.common.pmax": C.pmax,
           "futpanel.data.source_ctx": DA.source_ctx, "futpanel.data.leg_frames": DA.leg_frames, "futpanel.data.leg_index": DA.leg_index,
           "futpanel.data.rolling_beta": DA.rolling_beta, "futpanel.data.spread_frame": DA.spread_frame, "futpanel.data.target": DA.target,
           "futpanel.data.spreads": DA.spreads, "futpanel.data.union_calendar": DA.union_calendar, "futpanel.data.origin_dates": DA.origin_dates,
           "futpanel.data.legs_of": DA.legs_of, "futpanel.data.all_leg_codes": DA.all_leg_codes, "futpanel.data.v11_inputs": DA.v11_inputs,
           "futpanel.data.v11_pre": DA.v11_pre,
           "futpanel.rv._cums": RV._cums, "futpanel.rv.ar_at": RV.ar_at, "futpanel.rv.pairs_ok": RV.pairs_ok, "futpanel.rv.origin_positions": RV.origin_positions,
           "futpanel.rv.grid_date_of": RV.grid_date_of, "futpanel.rv.primary_rows": RV.primary_rows, "futpanel.rv.cw": RV.cw, "futpanel.rv.cw_pool": RV.cw_pool,
           "futpanel.traits.log_indices": TR.log_indices, "futpanel.traits.within_class_pairs": TR.within_class_pairs, "futpanel.traits.hl_window": TR.hl_window,
           "futpanel.traits.hl_table": TR.hl_table, "futpanel.traits.hl_units": TR.hl_units, "futpanel.traits.hl_arrays": TR.hl_arrays,
           "futpanel.traits.pair_test": TR.pair_test, "futpanel.traits.hl_new_rule": TR.hl_new_rule, "futpanel.traits.sig_origins": TR.sig_origins,
           "futpanel.traits.sig_window": TR.sig_window, "futpanel.traits.sig_table": TR.sig_table, "futpanel.traits.sig_units": TR.sig_units,
           "futpanel.traits.sig_test": TR.sig_test, "futpanel.traits.sig_rule": TR.sig_rule,
           "futpanel.data.ohlc_frame": DA.ohlc_frame, "futpanel.data.range_proxies": DA.range_proxies, "futpanel.vol.har_x": VO.har_x,
           "futpanel.vol.rv_target": VO.rv_target, "futpanel.vol.qlike": VO.qlike, "futpanel.vol.market_forecasts": VO.market_forecasts,
           "futpanel.vol.segment": VO.segment, "futpanel.vol.gain_test": VO.gain_test,
           "futpanel.later.read_rv": read_rv, "futpanel.later.read_hl": read_hl, "futpanel.later.read_sig": read_sig, "futpanel.later.read_vol": read_vol,
           "futpanel.later.run": run,
           "futpanel.later._gate": _gate}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    for name, mod in (("trendsr/engine.py", E), ("v11u/fastv11.py", F), ("trendsr/data.py", D)):
        out[f"file:{name}"] = C.sha_file(mod.__file__)
    out["futpanel.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out


def _gate(now: datetime, allow_changed: bool) -> dict:
    if now.date() < datetime.fromisoformat(C.LATER_READ).date():
        raise SystemExit(f"FUTPANEL later reads are read on or after {C.LATER_READ}; now {now.isoformat()}")
    C.gate()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    if not PINS:
        changed = {"PINS": ["empty", "not frozen"]}
    if changed and not allow_changed:
        raise SystemExit(f"FUTPANEL later reads: pinned sources changed since registration: {sorted(changed)} (use --allow-changed)")
    return {"changed_pins": changed}


def read_rv(SP: dict, fr: dict) -> dict:
    cal = DA.union_calendar(fr)
    grid = DA.origin_dates(cal, C.LATER[0], C.LATER[1])
    rows = []
    for sid, S in SP.items():
        r = RV.primary_rows(sid, S, grid, C.LATER[1])
        if len(r) >= C.MIN_ORIG_HO:
            rows.append(r)
    import pandas as pd

    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    n_sp = int(df["sid"].nunique()) if len(df) else 0
    if n_sp < C.MIN_SPREADS:
        return {"n_spreads": n_sp, "verdict": "inconclusive", "why": f"fewer than {C.MIN_SPREADS} spreads with >= {C.MIN_ORIG_HO} origins"}
    t = RV.cw_pool(df, seed=C.SEED + 700)
    contra = bool(t.get("mspe_ratio_lb95") is not None and t["mspe_ratio_lb95"] > 1)
    v = "supports" if t["verdict_pass"] else "contradicts" if contra else "inconclusive"
    return {"n_spreads": n_sp, "spreads": sorted(df["sid"].unique().tolist()), "test": t, "verdict": v}


def read_hl(frames: dict, meta: dict) -> dict:
    LI = TR.log_indices(frames)
    cls = {n: meta[n]["cls"] for n in frames}
    pairs = TR.within_class_pairs(list(frames), cls)
    tab = TR.hl_table(LI, pairs, {"H1": C.H1, "H2": C.H2, "IS": (C.IS0, C.IS1), "L": C.LATER})
    parent = TR.hl_units(tab, "H1", "H2", C.MIN_SESS_HALF)
    later = set(TR.hl_units(tab, "IS", "L", C.MIN_SESS_LATER))
    units = [u for u in parent if u in later]
    k1, X1 = TR.hl_arrays(tab, units, "IS")
    k2, X2 = TR.hl_arrays(tab, units, "L")
    t = TR.pair_test(k1, k2, X1, X2, units, seed=C.SEED + 710)
    r = TR.hl_new_rule(t)
    return {"n_units": len(units), "n_parent_units": len(parent), "test": t, "rule": r, "verdict": r["verdict"]}


def read_sig(pre) -> dict:
    groups = {n: C.GROUP.get(str(c), str(c)) for n, c in zip(pre.names, pre.cls, strict=True)}
    tab = TR.sig_table(pre, {"H1": C.H1, "H2": C.H2, "IS": (C.IS0, C.IS1), "L": C.LATER})
    parent = TR.sig_units(tab, "H1", "H2", C.MIN_ORIG_SIG_HALF)
    units = [u for u in parent if tab[u]["L"]["n"] >= C.MIN_ORIG_SIG_LATER and tab[u]["L"]["b"] is not None]
    t = TR.sig_test(tab, units, groups, "IS", "L", seed=C.SEED + 720)
    r = TR.sig_rule(t)
    return {"n_units": len(units), "n_parent_units": len(parent), "test": t, "rule": r, "verdict": r["verdict"]}


def read_vol(codes: list) -> dict:
    import pandas as pd

    rows, used = [], []
    for c in codes:
        df = VO.segment(VO.market_forecasts(c, C.VOL_H, proxies=("CC", "GK"), source="forward"), C.LATER[0], C.LATER[1])
        if len(df) >= C.MIN_ORIG_VOL_LATER:
            rows.append(df)
            used.append(c)
    if len(used) < C.MIN_UNITS:
        return {"n_units": len(used), "verdict": "inconclusive", "why": f"fewer than {C.MIN_UNITS} markets with >= {C.MIN_ORIG_VOL_LATER} origins"}
    d = pd.concat(rows, ignore_index=True)
    a = VO.gain_test(d, "GK", "CC", C.VOL_H, seed=C.SEED + 730)
    b = VO.gain_test(d, "GK", "V11", C.VOL_H, seed=C.SEED + 731)
    ok = bool(a["pass"] and b["pass"])
    v = "supports" if ok else "contradicts" if a["contra"] else "inconclusive"
    return {"n_units": len(used), "markets": used, "test": {"GK_vs_CC": a, "GK_vs_V11": b}, "rule": {"pass": ok, "contra": a["contra"]}, "verdict": v}


def run(now: datetime | None = None, allow_changed: bool = False) -> dict:
    now = now or datetime.now(UTC)
    g = _gate(now, allow_changed)
    pr = C.gate()
    SP, fr = DA.spreads("forward")
    pre, frames, meta = DA.v11_pre("forward")
    last = max(str(f.index.max().date()) for f in frames.values())
    res = {"ts": C.iso_now(), "read_as_of": now.isoformat(timespec="seconds"), "forward_last_bar": last} | g
    if last < C.LATEST_FIRST_BAR:
        for i in IDS:
            res[i] = {"verdict": "inconclusive", "run": False, "why": f"data-failed: forward cache ends {last} (< {C.LATEST_FIRST_BAR})"}
        C.save("res_later.json", res)
        return res
    res["OSA-FUTRV-AR-L"] = read_rv(SP, fr) | {"run": True}
    res["TRT-FUTRV-HL-L"] = read_hl(frames, meta) | {"run": True}
    res["REP-SIGBIAS-FUT-L"] = read_sig(pre) | {"run": True}
    res["OSA-FUTVOL-RANGE-L"] = read_vol(pr["c"]["vol_markets"]) | {"run": True}
    C.save("res_later.json", res)
    return res


def record(reg_commit: str) -> list:
    r = C.load("res_later.json")
    rows = []
    for i in IDS:
        x = r[i]
        t = x.get("test", {})
        m = {"registered": reg_commit, "family": C.FAMILY[i], "run": x.get("run", False), "window": list(C.LATER), "forward_last_bar": r.get("forward_last_bar"),
             "changed_pins": r.get("changed_pins"), "test": t, "rule": x.get("rule"), "n_units": x.get("n_units", x.get("n_spreads"))}
        note = f"FUTPANEL {i}: {x['verdict']}" + (f" ({x.get('why')})" if x.get("why") else "")
        rows.append(C.record(i, "clean_holdout", x["verdict"], m, note=note, data="data/research/futpanel/res_later.json"))
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "record":
        print(record(a[1]))
    elif a and a[0] == "pins":
        print(json.dumps(pins(), indent=1))
    else:
        print(json.dumps(C.jsonable(run(allow_changed="--allow-changed" in a)), indent=1, default=str)[:4000])
