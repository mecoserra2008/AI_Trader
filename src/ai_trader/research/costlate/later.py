"""COSTLATE later reads on January 2027 data (frozen at the COSTLATE premise commit, registered before any 2027 data exists):
AUD-SLIPT-P-L (primary), AUD-ER-MEAS-L, OSA-TAKSLIP-L, OSA-PEGCOST-L, TRT-SWEEP-SHARE-L. One part each: clean_holdout.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name costlate --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.costlate.later [--allow-changed]

Scheduled 2027-02-03 .. 02-09 (before any lake prune can reach January; a read after 02-09 is flagged late, not refused).
Refuses before 2027-02-03 00:00 UTC, without a passed premise (data/research/costlate/premise.json all_pass; RB-1), when the
frozen December base changed (common.base()), and when a pinned source changed (pins(); --allow-changed reads anyway and
records every changed pin as a deviation). Every January input is read point in time at AS_OF_READ = 2027-02-03 00:00 UTC.

DATA-FAILED (each id recorded inconclusive, run false): fewer than 28 of January's 31 days covered (a day is covered iff its
linear flow_3s partition exists in the lake or in data/archive/flow_3s and the median universe-L perp has >= 25,920 of
28,800 candles); AUD-ER-MEAS-L also when fewer than 20 universe-L perps have lake 1h bars through 2027-01-31.

The reads need January 2027 flow_3s linear (2026-12-31 .. 2027-02-01 01:00) kept in the lake or copied to the archive before
any prune: a pending user decision (data gap 1, the disk).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from datetime import UTC, datetime

import polars as pl

from . import common as C
from . import frozen as F

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (pins(), the COSTLATE premise)
    "costaud.build.compact": "896c8361a5f62833b588355a87f3e52239af05e1fdff087122592da7f25f020d",
    "costaud.measure.arrays": "f23a7c71bd5c5148b69d85fce8a552aa338249f6fb21d69668f66a896c3fdf61",
    "costaud.measure.grid_idx": "bbd02e65be2297fcf943a0363e11a8f1c1a1861008a6d50688b10e033789b9c4",
    "costaud.measure.tier_inputs": "11ed7189445a729bd51e23c416892e83ec41700b29d2e3162393ba874df95a56",
    "costaud.measure.sym_meta": "deb67ebded54024a780bc9787c097ce20d72dc4a5f835c7d9fd84ef31f0b7a30",
    "costaud.measure.taker_rows": "b9c2ab6f42ef3ab233066f64f7862f8062fdb0bc85c85ddb7aaad632a81afbcf",
    "costaud.measure.fill_state": "e00d4ab7f13c513a62ba012608b10fb45cfdfb5cce3ee7f0868548f90295e862",
    "costaud.common.tier_for": "85a6688e07ba75dfc99fe84917512e4f5e82a246fbd795daf3e42b52349d1a16",
    "costaud.common.taker_slip": "34189458863cdb175299cb85b7657e3189a7b7c5d859f3925069aff7a7ddf2a5",
    "costaud.common.walk_bp": "7674001938335541d310c459f215ff78b137bcd6501ff32c85abe393161869db",
    "costaud.common.touch_arrays": "76399c7e42874a03d5bb4a635fe992093cc1d390dc5457fa3bfba3a3c5deaa2d",
    "costaud.common.cluster2_mean": "2a20dcb2f25977f320330c15abc6e9a2033dd272266d3ed2b7aa73cc708f95da",
    "costaud.common.t_test": "5bfae885e7a89760f468c9c6677a0bee9a461c80769b2ab7d846c4c22dcb37ae",
    "execcost.common.peg_sim": "886f531b45b16c31ec213c04c3be4a04a8db41902e36d49edb5fa40fdbcff406",
    "execcost.common.events": "2715fa9afe1a1f30d4a7aa93a2d071a48491dd67fbba554e95235ee1c8764df7",
    "execcost.common.as1_inputs": "81ae06dd0e9a3ef6230a95985ade16c1a94d5185a019798e2091b971487c9c13",
    "execcost.common.roll_stats": "f1965409a4c7c9ee0d28585d75a24a66fb12924709805bbac8e0448f585a2165",
    "microrep.common.as1_inputs": "bc264a9d96a66882a8da77204f322ae182460a437354aafe92472e85bded3aab",
    "untested2.flow3s.roll_stats": "9b7e72f149c9106f16f1edc25915db60c73cac3ed3f5aa30b3271930c9a0cb4d",
    "untested2.flow3s.DayPart": "66f570938c6c51a940af7085faf64694b30e688f24ef47c96a6d47cacaf84a56",
    "sweep.common.sweep_flag": "9f78eb370f0702b4e38532014764ac10c14466ebb01ec553a374a23825856332",
    "sweep.common.count_in": "77267418bf3dc0cbe4e68b74a487488f83d8f89653f7f7327f11f51862b761f1",
    "sweep.common.trait_test": "2fb2d0c29d7b5872e59e485fb17b299a18380c3f774b6a63205f6ff7363a715a",
    "sweep.common.spearman": "fd3596ebe9f9e5ac8ea804f9212a561277068260cbf8e47a601ce341de42408b",
    "sweep.common.partial_spearman": "081e0040bdd06615bfe4362937593563b65a9683220844073b45c02e357fe485",
    "sweep.common.boot_summary": "50bc03db445ebc64d4d4b4141df2852ca70d4aeea4e00ac7e039ad7974bb9803",
    "sweep.common.fisher_p_le": "b5891a45dd292955b9d8499fb92e2346ca35f112a0b224d29966b1839a96c30d",
    "costtrt.common.mae_arm": "b62d72805076dc5996aa19280a922d03bd3688c9c9d5a5d771b8812aa3504119",
    "costtrt.common.rank_rho": "b45821599472f0f4307948a69ebeab6eaa89ea4305507150ff9cf7a388561fa9",
    "costtrt.common.unit_boot": "32fdbd5e1d6b6edb357d7614ff2b23a38403edb32eae22cfe6f7a56ec7fb7fa1",
    "costtrt.common.boot_summary": "d975fc5b3c3244165796af7c2b1b9bc365c2af35b97ba3f1dfa09dfbd1a353a2",
    "pktaud.common.tost": "d3647bc04ab73d6bcefbe2a175243840560570cdc97e12f431a313487f130409",
    "pktaud.common.cluster_boot_means": "8b65bbc2498138acc413f8a3cee1bb34542a21c46f1d7b22a4425cbfe780e0f8",
    "pktaud.common.cr1_mean": "c76bb4beba61530b028cbc6edbefdb61894f42b7a09628c5ac214e642342ee59",
    "pktaud.common.p_le_boot": "04a23dc3063448da2e72d7b9a3a3d4fcc83da5c0227ff33811a1914fb326492a",
    "pktaud.common.p_ge_boot": "19a2df2b58025b93a4a5e992073790275a9ef4be4a4512262ef742258e7b49fc",
    "pktaud.checks._entry_bps": "4bafbac5c114de568dd9c5dd91a12de768d14d12466c201bd3512487cdd5abcd",
    "trend_sleeves.walk": "1bd8710278d69fb5030249486f6a83cfbaf5548d11718c280dd4d159a4ff4c9f",
    "trend_sleeves.symbol_signals": "a2864fcde388b528a5d7983e94d3f3ff9fee51f7dc34d9f514b6400ce0d03cd7",
    "trend_sleeves._path_from_bars": "466ac62ada206b5a1c770f5ebe6ba7e2929371fd3941589d7d3c39dd23bd8fba",
    "costlate.coverage_rule": "917879a42252681bcc034d313ac3514419f77378fd11ae2e46dd24597903a2f4",
    "costlate.slipt_rule": "4d0250190068af9bc6e067d2086d8dd4d39825440d29a2d5b0352cc01a5054e1",
    "costlate.mae_rule": "547ddd02a2aceff494943fa1a931d24ce05c134d7074e46c8288d03070604dcf",
    "costlate.sweep_rule": "43fd9e450d6b50e7dd53489cfa5255bd4a5317512d23b4ec74c7be136c46b633",
    "costlate.er_rule": "1c4c0ea0bc42d2ddaa58a5e74375b5efa6e29d3fe860eb54bab992ba43ad8895",
    "costlate.delta_r": "d6701707420959617fbe5f1c64013e6b46bd5e1502586248f0d16d8e64cdea81",
    "costlate.base": "8e166af36d732377713103168d96a87c0c9cb5c90996a4a7cf301f1d051bf2e8",
    "costlate.lakes": "edc10e1f1b35b9c75cfd5178ac5fd58ee9e96241aad9a3f3296f37556f8d9b0f",
    "costlate.lake_for": "4656a386ee960e6d03b50dd5b5483c173365dbb1182a13d9a2e5a7548b833b1b",
    "costlate.instruments": "58e463b2b0faa36d99c1ea017766782bc679e9614009d8227c46a8d9af592bbc",
    "costlate.day_turnover": "f1b0d6be6214b789e9ace3bf8e0475551e67c6cf45cc3a73169984b58e0d9bfb",
    "costlate.turnover_table": "46ef168a1d78dfe4f1a9065aa3d55169ba51e1ba2fbd64d2557e8813e0be2565",
    "costlate.coverage": "ad89e398146fb8b26b71f30eec4846de45e16237cba615a5fdb98eaac8ebc92a",
    "costlate.symbol_frames": "2cf9967cbf12295ec68c406c389a27aad422ae020150715abb6ecd51bc844ba2",
    "costlate.symbol_pass": "eeab2c0226e38b3b72fc32c52679f36218acd1f91c904817bfea65e1598a7664",
    "costlate.unit_measure": "7abd2c7d3b6e25ed87b39cff69f85b0efb08e764765cc86a57fd3561f3bf37fd",
    "costlate.run_pass": "f8e18b78f0fce0ac8b2ebdad34bb7fdd0c489d2d97964400b21a93173934deec",
    "costlate.pass_symbols": "f5f492b5e8b3d731d7ecdb83b7de81102e922fd746ddb958066701f7b5da99ad",
    "costlate.trend_units": "1297e5a72f9fbf1ae63036db149822a2c18b4d6a26ab7faacd5a9e62d656587d",
    "costlate.candidate_units": "949d8dce921b44a88c1b3351a52f103c9dc53d008c463563c7cb92c4fc954296",
    "costlate.engine_legs": "1abf60f22627cc34238db9481ecd90a530a0f5d0406ddc95538633155b54f531",
    "costlate.er_table": "3643b36a08cf9946d888f1d34ac55d53a7643605e3002489e4ce80994eed21c3",
    "costlate.symbol_slip_means": "d062b39d1b05d67daa72fa5ae0e2b0b39670ccd80bd0255783844b9e6706c6f4",
    "costlate.slipt_stat": "d03185226b6e7fe1895d08e829381dde7281e6603237bffcb04451dfa8214dcd",
    "costlate.taker_units": "c429672b98f151cf9271b46a1c4b49f3564ec5d7ea49899453a4e493209ab1fd",
    "costlate.peg_decisions": "7263c7611043e25c29d452d599e3b9d4fa9d167e931b9d253011967379091e2e",
    "costlate.peg_units": "f43efc9b2c2a1cd01af218031e98c8e6f46ed4853d1ce3ec106f0f6073747df2",
    "costlate.mae_stat": "1eed1b9339121e06736672df15edfc52a31b2dfe772cd4dc89165bae746063a6",
    "costlate.tf_arm": "c3774096e58d80477213851a0de51d4ba0390274700d4d5446868a5ae1b2a9d6",
    "costlate.sweep_tables": "9a3357f6cdfab0ff652233cdf7327b08e049474ed3ca0190cd94e691171b3bf4",
    "costlate.sweep_stat": "dad814a4043fe7286297f65ef8d499873a14811f2146884a49f6cd6edbb3000c",
    "costlate.er_stat": "df4631299db24df0178e3ecc0f5e24540ef416bef8763a0a7e668d51474c4058",
    "costlate.later.read": "13a8ddc24cda476d139ba243f28ae596bedb6b702d7f3f3ec212d7de03d7efe6",
    "costlate.later.gate": "6fab5366d90f86320638741e3222ff89620aa7b17aefa93835348d150b600609",
    "costlate.constants": "e42eded45bc472956d868f2f56f8e2252af90fffdd9164e7a7d1c41b312c818b",
}


def _src(f) -> str:
    return hashlib.sha256(inspect.getsource(f).encode("utf-8")).hexdigest()


def pins() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.costaud import build as CB
    from ai_trader.research.costaud import common as CC
    from ai_trader.research.costaud import measure as M
    from ai_trader.research.costtrt import common as CT
    from ai_trader.research.execcost import common as EC
    from ai_trader.research.microrep import common as MR
    from ai_trader.research.pktaud import checks as PKC
    from ai_trader.research.pktaud import common as PK
    from ai_trader.research.sweep import common as SW
    from ai_trader.research.untested2 import flow3s as U2

    fns = {
        "costaud.build.compact": CB.compact, "costaud.measure.arrays": M.arrays, "costaud.measure.grid_idx": M.grid_idx,
        "costaud.measure.tier_inputs": M.tier_inputs, "costaud.measure.sym_meta": M.sym_meta, "costaud.measure.taker_rows": M.taker_rows,
        "costaud.measure.fill_state": M.fill_state, "costaud.common.tier_for": CC.tier_for, "costaud.common.taker_slip": CC.taker_slip,
        "costaud.common.walk_bp": CC.walk_bp, "costaud.common.touch_arrays": CC.touch_arrays, "costaud.common.cluster2_mean": CC.cluster2_mean,
        "costaud.common.t_test": CC.t_test, "execcost.common.peg_sim": EC.peg_sim, "execcost.common.events": EC.events,
        "execcost.common.as1_inputs": EC.as1_inputs, "execcost.common.roll_stats": EC.roll_stats, "microrep.common.as1_inputs": MR.as1_inputs,
        "untested2.flow3s.roll_stats": U2.roll_stats, "untested2.flow3s.DayPart": U2.DayPart, "sweep.common.sweep_flag": SW.sweep_flag,
        "sweep.common.count_in": SW.count_in, "sweep.common.trait_test": SW.trait_test, "sweep.common.spearman": SW.spearman,
        "sweep.common.partial_spearman": SW.partial_spearman, "sweep.common.boot_summary": SW.boot_summary, "sweep.common.fisher_p_le": SW.fisher_p_le,
        "costtrt.common.mae_arm": CT.mae_arm, "costtrt.common.rank_rho": CT.rank_rho, "costtrt.common.unit_boot": CT.unit_boot,
        "costtrt.common.boot_summary": CT.boot_summary, "pktaud.common.tost": PK.tost, "pktaud.common.cluster_boot_means": PK.cluster_boot_means,
        "pktaud.common.cr1_mean": PK.cr1_mean, "pktaud.common.p_le_boot": PK.p_le_boot, "pktaud.common.p_ge_boot": PK.p_ge_boot,
        "pktaud.checks._entry_bps": PKC._entry_bps, "trend_sleeves.walk": TS.walk, "trend_sleeves.symbol_signals": TS.symbol_signals,
        "trend_sleeves._path_from_bars": TS._path_from_bars,
        "costlate.coverage_rule": C.coverage_rule, "costlate.slipt_rule": C.slipt_rule, "costlate.mae_rule": C.mae_rule, "costlate.sweep_rule": C.sweep_rule,
        "costlate.er_rule": C.er_rule, "costlate.delta_r": C.delta_r, "costlate.base": C.base,
        "costlate.lakes": F.lakes, "costlate.lake_for": F.lake_for, "costlate.instruments": F.instruments, "costlate.day_turnover": F.day_turnover,
        "costlate.turnover_table": F.turnover_table, "costlate.coverage": F.coverage, "costlate.symbol_frames": F.symbol_frames,
        "costlate.symbol_pass": F.symbol_pass, "costlate.unit_measure": F.unit_measure, "costlate.run_pass": F.run_pass, "costlate.pass_symbols": F.pass_symbols,
        "costlate.trend_units": F.trend_units, "costlate.candidate_units": F.candidate_units, "costlate.engine_legs": F.engine_legs, "costlate.er_table": F.er_table,
        "costlate.symbol_slip_means": F.symbol_slip_means, "costlate.slipt_stat": F.slipt_stat, "costlate.taker_units": F.taker_units,
        "costlate.peg_decisions": F.peg_decisions, "costlate.peg_units": F.peg_units, "costlate.mae_stat": F.mae_stat, "costlate.tf_arm": F.tf_arm,
        "costlate.sweep_tables": F.sweep_tables, "costlate.sweep_stat": F.sweep_stat, "costlate.er_stat": F.er_stat,
        "costlate.later.read": read, "costlate.later.gate": gate,
    }
    out = {k: _src(f) for k, f in fns.items()}
    out["costlate.constants"] = hashlib.sha256(json.dumps(C.jsonable({
        "windows": [C.BASE_LO, C.BASE_HI, C.J_WARM, C.J_LO, C.J_HI, C.J_TAIL, C.READ_FROM, C.AS_OF_READ], "cover": [C.COVER_DAY_MIN, C.COVER_SHARE],
        "engine": C.ENGINE, "peg_ref": C.PEG_REF, "band": C.PEG_BAND, "min_unit": C.MIN_UNIT, "mae_bar": C.MAE_BAR, "min_units": C.MIN_UNITS,
        "min_fills": C.MIN_FILLS, "partial": [C.PARTIAL_POINT, C.PARTIAL_LB], "er": [C.ER_MARGIN, C.MIN_CELL, C.DEC_BACK_C], "seed": C.SEED,
        "universe_L": F.UNIVERSE_L, "base_sha256": C.BASE_SHA256, "tiers": CC.TIERS, "grid": CC.GRID_C, "peg_w": EC.PEG_W}), sort_keys=True).encode()).hexdigest()
    return out


def gate(now: datetime, allow_changed: bool) -> dict:
    if now < C.READ_FROM:
        raise SystemExit(f"COSTLATE: refuses to run before {C.READ_FROM.isoformat()} (now {now.isoformat()})")
    pr = C.load("premise.json") if (C.OUT / "premise.json").exists() else {}
    if not pr.get("all_pass"):
        raise SystemExit("RB-1: the COSTLATE premise output is missing or did not pass")
    C.base()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    if changed and not allow_changed:
        raise SystemExit(f"COSTLATE: pinned sources changed since registration: {sorted(changed)} (use --allow-changed to read and record them)")
    return {"changed_pins": changed, "late": now >= C.READ_BY}


def read(now: datetime | None = None, allow_changed: bool = False) -> dict:
    now = now or datetime.now(UTC)
    g = gate(now, allow_changed)
    base = C.base()
    as_of = C.AS_OF_READ
    res = {"programme": C.PROGRAMME, "version": C.VERSION, "read_at": now.isoformat(), "as_of": as_of.isoformat(), **g}
    lks = F.lakes()
    turn = F.turnover_table(as_of, F.day_list(C.J_WARM, C.J_HI), lks)
    turn.write_parquet(C.guard(C.OUT / "j_turnover.parquet"))
    cov = F.coverage(turn, F.day_list(C.J_LO, C.J_HI))
    res["coverage"] = cov
    res["sources"] = turn.group_by("src").agg(pl.col("day").n_unique().alias("days")).to_dicts()
    if not cov["ok"]:
        for hid in C.IDS:
            res[hid] = C.verdict_data_failed(f"January coverage {cov['days_covered']} / {cov['days']} days below 90 %")
        C.save("later.json", res)
        return res
    inst = F.instruments(as_of)
    tu = F.trend_units(as_of, C.J_LO, C.J_HI)
    cu = F.candidate_units(C.J_LO, C.J_HI)
    units = tu + cu
    by_sym: dict[str, list[dict]] = {}
    for u in units:
        by_sym.setdefault(u["symbol"], []).append(u)
    syms = F.pass_symbols(turn, inst, list(by_sym))
    r = F.run_pass(as_of, C.J_WARM, C.J_LO, C.J_HI, C.J_TAIL, syms, turn, by_sym, lks, inst)
    D, P, U = r["D"], r["P"], r["U"]
    D.write_parquet(C.guard(C.OUT / "j_decisions.parquet"))
    P.write_parquet(C.guard(C.OUT / "j_peg.parquet"))
    res["pass"] = {"symbols": len(syms), "decisions": D.height, "peg_rows": P.height, "units": len(units)}
    # AUD-SLIPT-P-L
    res["AUD-SLIPT-P-L"] = F.slipt_stat(P) | {"segment": "clean_holdout"}
    res["AUD-SLIPT-P-L"]["verdict"] = res["AUD-SLIPT-P-L"]["rule"]["verdict"]
    # OSA-TAKSLIP-L / OSA-PEGCOST-L
    t = F.mae_stat(F.taker_units(D), base["taker"], seed=C.SEED + 11)
    t["tradfi_arm"] = F.tf_arm(D, base["tf"], seed=C.SEED + 13)
    res["OSA-TAKSLIP-L"] = t | {"segment": "clean_holdout", "verdict": t["rule"]["verdict"]}
    p = F.mae_stat(F.peg_units(P), base["peg"], seed=C.SEED + 21)
    res["OSA-PEGCOST-L"] = p | {"segment": "clean_holdout", "verdict": p["rule"]["verdict"]}
    # TRT-SWEEP-SHARE-L
    s = F.sweep_stat(F.sweep_tables(P), base["sweep"], seed=C.SEED + 31)
    res["TRT-SWEEP-SHARE-L"] = s | {"segment": "clean_holdout", "verdict": s["rule"]["verdict"]}
    # AUD-ER-MEAS-L
    bars_ok = _bars_through(as_of)
    if bars_ok < 20:
        res["AUD-ER-MEAS-L"] = C.verdict_data_failed(f"only {bars_ok} universe-L perps have lake 1h bars through 2027-01-31")
    else:
        E = F.er_table(units, U, F.symbol_slip_means(D))
        if E.height:
            E.write_parquet(C.guard(C.OUT / "j_er_units.parquet"))
        e = F.er_stat(E, seed=C.SEED + 41)
        res["AUD-ER-MEAS-L"] = e | {"segment": "clean_holdout", "verdict": e["rule"]["verdict"], "units_trend": len(tu), "units_candidates": len(cu), "bars_symbols": bars_ok}
    C.save("later.json", res)
    return res


def _bars_through(as_of: datetime) -> int:
    from ai_trader.storage.lake import Lake

    d = Lake().read_asof("bars", as_of, filters={"venue": "bybit", "price_type": "last", "freq": "1h"}, symbols=list(F.UNIVERSE_L),
                         start=datetime(2027, 1, 31, tzinfo=UTC), end=C.J_HI, columns=["symbol", "event_ts"])
    return int(d["symbol"].n_unique()) if d.height else 0


if __name__ == "__main__":
    out = read(allow_changed="--allow-changed" in sys.argv[1:])
    print(json.dumps(C.jsonable({k: (v.get("verdict") if isinstance(v, dict) else v) for k, v in out.items() if k in C.IDS or k in ("coverage", "changed_pins", "late")}), indent=1)[:4000])
