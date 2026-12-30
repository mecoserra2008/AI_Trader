"""RELGAP later reads (registered before any 2027 data; frozen at the RELGAP premise commit): MEC-RELGAP-ETF-L and
MEC-REL0830-ES-L.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name relgap_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.relgap.later etf|es [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.relgap.later record etf|es <registration commit>

Both refuse before their read date, without the RELGAP premise's all_pass (RB-1), or when a pinned source changed since
registration (--allow-changed reads anyway and records every changed pin as a deviation).

MEC-RELGAP-ETF-L (MEC-RELGAP-ETF's statistic on 2027): data/research/cotx/raw/{IVV,QQQ,DIA,IWM}.parquet as refreshed by
ai_trader.research.cotx_data (a refresh needs the user's approval; none is made here), rows by tflong.data.rows / used, ds in
[2027-01-01, 2028-01-01); release mornings = 'weekday' rows on the ET dates of the CPI / NFP rows of events.parquet; Q by
relgap.stats.q_test (month clusters, B 2,000, seed 20261730 + 700: companion bounds) and the registered decision
relgap.stats.calib_rule against relgap.placebo.q_stats (2,000 same-month placebo draws at Q = 1, seed 20261730 + 1200).
Supports iff Q > 1 and p < 0.05; contradicts iff p_low < 0.05; inconclusive with fewer than 12 release mornings (run true); data-failed (inconclusive, run false) if any file has
no row dated on or after 2027-12-30. Refuses before 2028-01-05.

MEC-REL0830-ES-L (MEC-REL0830-ES's statistic on 2027 H1): data/raw/ext/{ES_F,NQ_F}_1h.parquet as refreshed (fetch time from
manifest.json), relgap.data.fut_panel, the kept 08:00 ET bar, releases with release_ms in [2027-01-01, 2027-07-01) on NYSE
days, D2GATE's 8-baseline matching, r^2 winsorised at 50 x the trailing 56-day median, relgap.stats.rr_test (companion
bounds; B 10,000, seed 20261730 + 800) and calib_rule against relgap.placebo.rr_stats at RR 1.5 (2,000 draws, seed
20261730 + 1300). Supports iff RR >= 2 and p < 0.05; contradicts iff p_low < 0.05; inconclusive with fewer than 8 releases (run true); data-failed (run
false) if ES or NQ has no bar opening on or after 2027-06-30 00:00 UTC. Refuses before 2027-07-06.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import placebo as PL
from . import stats as ST

PINS: dict[str, str] = {          # sha256 of the pinned sources and constants at registration (pins(); premise step e)
    "relgap.data.etf_rows": "53cb10dbbf1f79f9e959c5163446354ed7f3792a87c8820c6f9eb8366e72faf5",
    "relgap.data.etf_design": "51599dcf837c92b515fc433b3ddc59a5a933904f5e0233664cbf72b181e2601e",
    "relgap.data.month_totals": "a1a1a3f34a24a7c8854deac3fc41ecc7da7fbdd9b06edbf1a9e0965d2558c198",
    "relgap.data.fut_raw": "954020c6cb9b19684cffbc265cc950e084766947607b1a4533a841390e32f694",
    "relgap.data.expiry_weeks_any": "05e6944c38ab2c678c3d69235fda5f71b3fb524b0b54bec328c039923e6bf1d8",
    "relgap.data.fut_panel": "122673954070102f75e5e298a8a7345787165eca3c650b8076ecb412b7938560",
    "relgap.data.fut_array": "0e40a2bbd676557f466b1d1a914658bb9b6e1d4743107345accfac29d71f39d7",
    "relgap.data.day_grid": "d62981472b63d3950f430405719af67927ed34b018a179c627ad40bc8fa290cc",
    "relgap.data.pairs_matrix": "d7a6882c4731bef69f83d8c300575a17ca08457511bd8a7a6224ead8c8164999",
    "relgap.data.anchors_for": "05f95025123f6c1ec9431bd8b3bb5f0c681f383586da2162f82d27856e30b671",
    "relgap.stats.q_test": "7c880076eac072429db59b081af32060b6a4e8c46734ebf933c494624b316953",
    "relgap.stats.q_point": "c4dff25255d0f4c6fda7e666cee40a3f5f9f76d69b7c7b5e7577b76638e51a54",
    "relgap.stats.p_upper": "57369a5ecd7fda583f1d55299b206d5f737504e0270b9484ec63f91229ee0470",
    "relgap.stats.rr_test": "8f719ec11b1d27ad1b0cb0d5ee7d0975cec9eed2e0b458f765e48609fe78e1b3",
    "relgap.stats.rr_boot": "800b7c97a5e86d9e5dc6e30108a22211417a3c3d9f68f0e4b3828e669afeea09",
    "relgap.data.trailing_median": "a7c3425f7b47576751a51d073041d802050f1bf2e8e02a946875b1f7fce7c5bc",
    "relgap.stats.calib_rule": "8c4f481fdfa61365a6d9e9eca8dc93b761b5460ada1ec85c9965c7ff52c22c31",
    "relgap.placebo.pool": "310faa9f2f19c28917b93fbfb4869fa07d925362b47e14d06233228761bf10d4",
    "relgap.placebo.anchors": "0a671fb3683975befbf94c3d74e69a9afe8fdeda8333f8680998709f12d79446",
    "relgap.placebo.rr_stats": "073635388524aac2a741b6ff88450ad78616967afd2793f5e6001fbec9a0e427",
    "relgap.placebo.q_stats": "8ee43e2492e43b1f77dcad7614e4a9573348ab9d9488e1b26644242fb34a0a57",
    "relgap.common.cluster_counts": "234c7f58b02be73870167aaf41862464ffcad316011683fc0a3bee111b2a6719",
    "relgap.common.q": "f84e14b1c90a5615837c1d6785d17bcd3d63978fd2a12a58436412bc9740fca2",
    "relgap.common.releases": "4f5e31b619d83a417a15197864a42f6764ad97eb9db2fccc5b4ac3405a530749",
    "relgap.common.release_day_sets": "e669c98053c7e97b088e3fb57e423184d7fac77dee2fcdfc5d508bd2fb9c9c5e",
    "relgap.common.baseline_ks": "6f7175b6494d3f7695e0200252d55d6864b7b8b52e6ea6fadf20ced4137180c2",
    "relgap.common.event_days": "301f0e349c758f053fae08d53515657f901ff57be823e8c2c9f82a299259bc9c",
    "relgap.common.et_date": "42d02ba9d4e32fc6c2cdb2b0dde285ca00f991034c7269967035801b329a21e2",
    "relgap.common.et_ms": "6bcc40a548a0ec706087dbac6d351141bf07ce07d2f26bb6bdbebfad0cf47a73",
    "relgap.common.month_of": "f69db4f9bd5fc81a09c3ff35bde5045c1e452fe3d28370abb836d43ba02c6c47",
    "relgap.common.add_days": "aae56da88bb6bd863412ba8a006db0e77326c4d6e3a53827718cc75aa42026f6",
    "relgap.common.gate": "bba329317332f24847c745b0159d66c23a28041ce528800172fa766b6f79c1d1",
    "tflong.data.rows": "13a93cd3e20df1bfcf96cb3188ee64411e1dceb5d4a597501d7f6e1478991492",
    "tflong.data.used": "2b79e042598b1c8170f27ab5d775b8eda27c9f01aa9f3dfa3e70176bd4859c04",
    "tflong.data.read_daily": "b1707831481063a5981ecf7b7518c9b085d89ed079239da9042369a9fd1f8a65",
    "tflong.data.classify": "c1135aba1fa2a928bad25a20cbba3487cb05b481229f18d2707c8181327e032f",
    "tflong.common.nyse_holidays": "056dea7a68b91fa5a678ae676f025db35f1d6e48fea65be4e1268b0eeabb778d",
    "tflong.common.nyse_early": "c619be2ac0b309cff89adc50cdb373421abc80634651375f262f8547447eb1ab",
    "tflong.common.nyse_day": "c1657d51db8192acf79dcd1cc37a7cf790838267105c6c5b9d92f663ee6ef036",
    "tflong.common.nyse_days": "d8574b60754876ca98cd144ee20d90d600ef8503511302ded57419d7090d17f8",
    "tfsessx.common.ny_parts": "ca283d04c4e92be599bcf5236fa9fa8766732ac94154595b8268b149444e79ce",
    "tfsessx.common.trade_date": "e11a60e3f1b64752046c070037fd213324ddbb262f7b321daa1e7f1ddbc03916",
    "tfsessx.common.expiry_weeks": "245c3c78dc25f42ecd2838001a830c5f316fafb088198d9ef821b22ce945fc88",
    "d2gate.common.baseline_days": "c34a67bc878f7e9d20847f619bdbac50ca043150fd29d83f63a3cd50364984e9",
    "d2gate.common.event_days": "7aae66d8deace82d25c222835c883c3f34139a8b20b1da2b9907b88c8f7a5db5",
    "relgap.common.constants": "8d5bd595ac025d7470a2679add4225be1ed4fc03de919fe21416e0a628d1f9c2",
}


def _fns() -> dict:
    from ai_trader.research.d2gate import common as DG
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD
    from ai_trader.research.tfsessx import common as TS

    return {"relgap.data.etf_rows": DA.etf_rows, "relgap.data.etf_design": DA.etf_design, "relgap.data.month_totals": DA.month_totals,
            "relgap.data.fut_raw": DA.fut_raw, "relgap.data.expiry_weeks_any": DA.expiry_weeks_any, "relgap.data.fut_panel": DA.fut_panel,
            "relgap.data.fut_array": DA.fut_array, "relgap.data.day_grid": DA.day_grid, "relgap.data.pairs_matrix": DA.pairs_matrix,
            "relgap.data.anchors_for": DA.anchors_for, "relgap.stats.q_test": ST.q_test, "relgap.stats.q_point": ST.q_point,
            "relgap.stats.p_upper": ST.p_upper, "relgap.stats.rr_test": ST.rr_test, "relgap.stats.rr_boot": ST.rr_boot,
            "relgap.data.trailing_median": DA.trailing_median, "relgap.stats.calib_rule": ST.calib_rule, "relgap.placebo.pool": PL.pool,
            "relgap.placebo.anchors": PL.anchors, "relgap.placebo.rr_stats": PL.rr_stats, "relgap.placebo.q_stats": PL.q_stats,
            "relgap.common.cluster_counts": C.cluster_counts, "relgap.common.q": C.q, "relgap.common.releases": C.releases,
            "relgap.common.release_day_sets": C.release_day_sets, "relgap.common.baseline_ks": C.baseline_ks, "relgap.common.event_days": C.event_days,
            "relgap.common.et_date": C.et_date, "relgap.common.et_ms": C.et_ms, "relgap.common.month_of": C.month_of,
            "relgap.common.add_days": C.add_days, "relgap.common.gate": C.gate, "tflong.data.rows": TD.rows, "tflong.data.used": TD.used,
            "tflong.data.read_daily": TD.read_daily, "tflong.data.classify": TD.classify, "tflong.common.nyse_holidays": TC.nyse_holidays,
            "tflong.common.nyse_early": TC.nyse_early, "tflong.common.nyse_day": TC.nyse_day, "tflong.common.nyse_days": TC.nyse_days,
            "tfsessx.common.ny_parts": TS.ny_parts, "tfsessx.common.trade_date": TS.trade_date, "tfsessx.common.expiry_weeks": TS.expiry_weeks,
            "d2gate.common.baseline_days": DG.baseline_days, "d2gate.common.event_days": DG.event_days}


def _consts() -> str:
    keys = ("ETFS", "Q_BAR", "N_BOOT_Q", "MIN_REL_DAYS", "FUTURES", "RR_H0_ES", "RR_H1_ES", "ES_HOUR", "DEFECT_GAP", "N_BASE",
            "MIN_BASE_VALID", "N_BOOT_RR", "MIN_RELEASES", "LE_LO", "LE_HI", "LE_READ", "LE_LATEST", "LS_LO", "LS_HI", "LS_READ", "LS_LATEST", "SEED",
            "CAP_K", "MED_WINDOW", "MED_MIN", "N_REF", "P_ALPHA")
    return json.dumps({k: getattr(C, k) for k in keys}, sort_keys=True, default=str)


def pins() -> dict[str, str]:
    out = {k: C.src_sha(f) for k, f in _fns().items()}
    out["relgap.common.constants"] = hashlib.sha256(_consts().encode()).hexdigest()
    return out


def check_pins(allow_changed: bool) -> list[str]:
    now = pins()
    changed = sorted(k for k in set(PINS) | set(now) if PINS.get(k) != now.get(k))
    if changed and not allow_changed:
        raise SystemExit(f"RELGAP later: pinned sources changed {changed} (use --allow-changed to read anyway and record them)")
    return changed


def _manifest_fetched(name: str) -> str | None:
    p = C.EXT / "manifest.json"
    if not p.is_file():
        return None
    m = json.loads(p.read_text(encoding="utf-8"))
    key = {"ES_F": "ES=F|1h", "NQ_F": "NQ=F|1h"}[name]
    return m.get(key, {}).get("fetched")


def read_etf(allow_changed: bool = False, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now.date().isoformat() < C.LE_READ:
        raise SystemExit(f"MEC-RELGAP-ETF-L refuses before {C.LE_READ}")
    C.gate()
    changed = check_pins(allow_changed)
    reld = C.release_day_sets()
    reld = reld.get("cpi", set()) | reld.get("nfp", set())
    tabs = {s: DA.etf_rows(s) for s in C.ETFS}
    last = {s: (t["ds"].max() if t.height else None) for s, t in tabs.items()}
    if any(v is None or v < C.LE_LATEST for v in last.values()):
        return {"run": False, "verdict": "inconclusive", "why": f"data-failed: last rows {last}", "changed_pins": changed}
    D = DA.etf_design(tabs, C.LE_LO, C.LE_HI, reld)
    T = DA.month_totals(D)
    r = ST.q_test(T, seed=C.SEED + 700)
    if r.get("Q") is not None:
        ref = PL.q_stats(D, (1.0,), C.N_REF, C.SEED + 1200)["stats"][1.0]
        cr = ST.calib_rule(r["Q"], ref, r["Q"] > C.Q_BAR)
        r["boot_verdict"] = r["verdict"]
        r.update(cr)
    per = {}
    for s in C.ETFS:
        Ds = DA.etf_design({s: tabs[s]}, C.LE_LO, C.LE_HI, reld)
        per[s] = ST.q_point(DA.month_totals(Ds))
    return {"run": True, "verdict": r["verdict"], "segment": r, "per_etf": per, "last_rows": last, "changed_pins": changed}


def read_es(allow_changed: bool = False, now: datetime | None = None) -> dict:
    from ai_trader.research.tflong.common import nyse_day

    now = now or datetime.now(UTC)
    if now.date().isoformat() < C.LS_READ:
        raise SystemExit(f"MEC-REL0830-ES-L refuses before {C.LS_READ}")
    C.gate()
    changed = check_pins(allow_changed)
    fp = {s: DA.fut_panel(s, _manifest_fetched(s)) for s in C.FUTURES}
    last = {s: (int(p["t"].max()) if p.height else None) for s, p in fp.items()}
    raw_last = {s: (int(DA.fut_raw(s, _manifest_fetched(s))["t"].max()) if fp[s].height else None) for s in C.FUTURES}
    if any(v is None or v < C.LS_LATEST for v in raw_last.values()):
        return {"run": False, "verdict": "inconclusive", "why": f"data-failed: last bars {raw_last}", "changed_pins": changed}
    rel = C.releases()
    rel = rel.filter(pl.Series([nyse_day(d) for d in rel["ds"].to_list()]))
    evd = C.event_days()
    sets = C.release_day_sets()
    reld = sets["cpi"] | sets["nfp"]
    FA = DA.fut_array(fp, C.ES_HOUR)
    med = DA.trailing_median(FA["X"], np.array([d in reld for d in FA["days"]]), C.MED_WINDOW, C.MED_MIN)
    an = DA.anchors_for(rel, evd, C.LS_LO, C.LS_HI)
    pm = DA.pairs_matrix(FA["X"], FA["pos"], an, None, None, med, C.CAP_K)
    r = ST.rr_test(pm["N"], pm["D"], C.RR_H0_ES, C.RR_H1_ES, seed=C.SEED + 800, pairs=pm["pairs"])
    if r.get("rr") is not None:
        days = [d for d in FA["days"] if np.isfinite(FA["X"][FA["pos"][d]]).any()]
        pool = PL.pool(days, reld, evd, nyse_only=True)
        ref = PL.rr_stats(FA["X"], FA["pos"], an, pool, evd, (C.RR_H0_ES,), C.N_REF, C.SEED + 1300, None, None, med, C.CAP_K)["stats"][C.RR_H0_ES]
        cr = ST.calib_rule(r["rr"], ref, r["rr"] >= C.RR_H1_ES)
        r["boot_verdict"] = r["verdict"]
        r.update(cr)
    return {"run": True, "verdict": r["verdict"], "segment": r, "releases": [a[1] for a in an], "last_kept": last, "changed_pins": changed}


def record(which: str, registration: str) -> dict:
    p = C.OUT / f"res_later_{which}.json"
    res = json.loads(p.read_text(encoding="utf-8"))
    hid = {"etf": "MEC-RELGAP-ETF-L", "es": "MEC-REL0830-ES-L"}[which]
    m = {"registered": registration, "run": res.get("run"), "segment_detail": res.get("segment"), "changed_pins": res.get("changed_pins"),
         "family": "DESKAUD", "ledger_family": "FORECAST"}
    return C.record(hid, "clean_holdout", res["verdict"], m, note=f"RELGAP later read {hid}: {res['verdict']}", data=str(p.relative_to(C.ROOT)))


if __name__ == "__main__":
    a = sys.argv[1:]
    allow = "--allow-changed" in a
    a = [x for x in a if x != "--allow-changed"]
    if a and a[0] == "record":
        record(a[1], a[2])
    elif a and a[0] in ("etf", "es"):
        res = read_etf(allow) if a[0] == "etf" else read_es(allow)
        C.save(f"res_later_{a[0]}.json", res)
        C.log(a[0], res.get("verdict"), res.get("why", ""))
    else:
        raise SystemExit(__doc__)
