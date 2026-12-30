"""TFLONG 2027 later reads (registered before any 2027 data; frozen at the TFLONG premise commit): REP-ONGAP-ETF-L and
AUD-SIG-TF4H-L.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name tflong_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tflong.later run [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tflong.later record <registration commit>

Both refuse before 2027-07-06 00:00 UTC, without the TFLONG premise's all_pass (RB-1), or when a pinned source changed since
registration (--allow-changed reads anyway and records every changed pin as a deviation).

REP-ONGAP-ETF-L (REP-ONGAP-ETF's statistic in 2027 H1): the daily files data/research/cotx/raw/{IVV,QQQ,DIA,IWM}.parquet as
refreshed by ai_trader.research.cotx_data (yfinance history(period='max', auto_adjust=True); a refresh needs the user's approval;
none is made here), rows by tflong.data.rows / used (the NYSE 2027 calendar of tflong.common), ds in [2027-01-04, 2027-06-26);
G = 6.5 sum(g^2) / sum(oc^2) pooled over the ETF-days used, day-cluster stationary bootstrap (mean block 5, B 2,000, seed
20261616 + 700) by tflong.stats.g_test. Supports iff G > 1, lb95 > 1 and p < 0.05; contradicts iff ub95 < 1; inconclusive
otherwise and with fewer than 60 pooled days (run true); data-failed (inconclusive, run false) if any of the four files has no
row dated on or after 2027-06-25. REPORTED: per-ETF G, the Monday / weekday split, the 2026 holdout value.

AUD-SIG-TF4H-L (SESSIG's AUD-SIG-TF4H statistic in 2027 H1): the 30 TradFi stock / ETF perps of tflate.common.LATER_UNIVERSE
(SPYUSDT and the gold tokens are not in it); per symbol sessig.data.panel_4h on Lake.read_asof 2027-07-06 01:00 UTC with end
2027-07-06 00:00 UTC (the lake's bybit LAST 4h bars, completed by complete 1h quartets on the UTC 4h grid; sig4 = the house 4h
sigma known at the bar open, robust_bc on the symbol's full lake history); cash minutes recomputed with tflate.common.session_of
(the 2027 H1 NYSE calendar) on a 5-minute grid; bars with open in [2027-01-04, 2027-06-26), finite sig4 and >= 120 cash
minutes; r = ln(C / O); L = ln(sum r^2 / sum sig4^2) by tfrisk.stats.tfsess with symbol-day clusters (symbol + UTC day; B
2,000, its seed); sessig.stats.lr_rule(h0 = target = ln 1.25, 'up'). Supports iff lb95 > ln 1.25, L >= ln 1.25 and p < 0.05;
contradicts iff ub95 < ln 1.25; inconclusive otherwise and with fewer than 15 symbols carrying such bars (run true);
data-failed (run false) if no universe symbol has a bar opening on or after 2027-06-25. REPORTED: the 0-cash and partial
classes, per-symbol L, the lake's own 4h sigma arm (sig4_lake), the 2026 HO value on the same universe (premise).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from . import common as C
from . import data as DA
from . import stats as ST

PINS: dict[str, str] = {          # sha256 of the pinned sources and constants at registration (pins(); premise step f)
    "tflong.data.read_daily": "b1707831481063a5981ecf7b7518c9b085d89ed079239da9042369a9fd1f8a65",
    "tflong.data.classify": "c1135aba1fa2a928bad25a20cbba3487cb05b481229f18d2707c8181327e032f",
    "tflong.data.rows": "13a93cd3e20df1bfcf96cb3188ee64411e1dceb5d4a597501d7f6e1478991492",
    "tflong.data.seg_of": "ce0e4a48e1604615529ba53952caa269fa8b95062ffb0fe0f953bfc3b11c3eac",
    "tflong.data.used": "2b79e042598b1c8170f27ab5d775b8eda27c9f01aa9f3dfa3e70176bd4859c04",
    "tflong.data.day_matrix": "eb091e9e5a0e04f4dc13a2bec0d0998edbf9964d8b9c938f8c7b25e8e9d0522b",
    "tflong.data.equity_tables": "45e5c77a92fe448e452ec4ad32cc0327b2d5222fe47b8241c76e03b6115a49bf",
    "tflong.stats.g_test": "54b66225de1cc1ad5a42608abd37f3e50aa48af57d9baf97a0472652e86c6314",
    "tflong.stats.ratio_boot": "c35f63e8cf53b6810f61da7f4af0d0e05d156280f9282e8db203f78f4f214e44",
    "tflong.common.stationary_counts": "43bdc681c09aa7c17c48c4eb6196015125e339576434b49d6ac2c5d9c3edc140",
    "tflong.common.stationary_idx": "130dd7d4d12b27b3e4c02dfb2b23bc1ac8e8ca0a9d072be978bdd98fa71af428",
    "tflong.common.p_upper": "cc3bd0c9dbf6c27035fea823d97a5225e046191bf5da4ead9e6e089890f99580",
    "tflong.common.q": "f84e14b1c90a5615837c1d6785d17bcd3d63978fd2a12a58436412bc9740fca2",
    "tflong.common.nw_lrv": "462640166ccea7347ff2a1d130071a687422c96d1e56c5c7254820fbca522998",
    "tflong.common.norm_sf": "44f9bdb558d095d8b7b1cd9fd5f56c3c99a2eafa24708040e2710028e356b8ca",
    "tflong.common.nyse_holidays": "056dea7a68b91fa5a678ae676f025db35f1d6e48fea65be4e1268b0eeabb778d",
    "tflong.common.nyse_early": "c619be2ac0b309cff89adc50cdb373421abc80634651375f262f8547447eb1ab",
    "tflong.common.nyse_days": "d8574b60754876ca98cd144ee20d90d600ef8503511302ded57419d7090d17f8",
    "tflong.common.nyse_day": "c1657d51db8192acf79dcd1cc37a7cf790838267105c6c5b9d92f663ee6ef036",
    "tflong.common.iso_week": "fb97384c39611f28e98a5ec2a2cfa99242fc32e01a44687c6db5e9e691c9e0c7",
    "tflong.common._observed": "04823f9a3bdec8b90de80ad9035a79ba612a9a83ea201d1dd99ed933a65fb946",
    "tflong.common._nth_weekday": "25821d78e6506910ca387329d2368ba2d2709a57f78adab58d8bea5c085dcbf1",
    "tflong.common._last_weekday": "41c1642806af78ee589f93ee0434b7f5d81561d0726b50401945891aaf208a76",
    "tflong.common._easter": "cd7e9382739726835e2cd5645e3cbeff51fc4b7087997880ec4b8e6b32ac2113",
    "tflong.common.gate": "87f80325eb7cbebe0568b62e63403b518e93d1bb0a51d83243bf541bf6f05002",
    "sessig.data.panel_4h": "e2e5d19ea1fff6ca9be4b8d71ffa420f9e9864743208872ebf6dfd6b961d42fa",
    "sessig.data._lake": "447714c3a243581d6a347059b02dd9c29316f3773da21050c0624f8cee4aab6f",
    "sessig.data._house": "688655396653db999af864ef497341f1490a240d007d935300e459c054578427",
    "sessig.data.agg_4h": "a4ae24261b73f1fda3bff7fd06e02e3a2b8522971affb77b6f1f5c95cca722b6",
    "sessig.stats.lr_rule": "aeb63e93a0159c63b38f0856971c67e60d9e1f8669268e1fb790c7bda3c4753c",
    "tfrisk.stats.tfsess": "b43ad98cd045ef2d98775066d8571ebd85c5c1b4ee7bcac99619796663e98e33",
    "tfrisk.stats.log_ratio": "d5ff8dad760175d35aaaab9c313721212353634ef0c15fe1eb8a48ba5915f3b7",
    "tfrisk.dchecks.house_sigma_series": "eafa88851960fd128e77109b7d301f31f6c634e7286a1259a87b4ea63cdc0b93",
    "tfrisk.dchecks.robust_bc": "ce59b13c0f119dfbc605b984218342f7e9fc648d7809f1fab16d3ee2a0ed6165",
    "tfrisk.dchecks.lake_bars": "530387bfafc3e34e2aafaee1216398e27a7bc5094ad2b78614516c2428f776a6",
    "tfrisk.dchecks.burn_days_for": "777eec9fa0fd45dffec55cd43ac70eadc5e7be82ca7418f36a6cb509f9193fc9",
    "tflate.common.session_of": "4d44ca07a3487dce1531d05db0433065fc6ee7c8f4fcd73a6c90cef357a68fa2",
    "tflate.common.ny_parts": "69946273fa47ce774fca995bbdb82acff7b60f76f70bb921dbbe829afe895321",
    "tflong.later.read_ongap": "6b458c739aa8af4d66fda0ce135a91bd305a851c026789cf530948c1dc6ea18d",
    "tflong.later.cash_min": "2c8b0c6c1e109501c8bab40eb3d816568de80125a13b71d5ef0ba0674f1f2528",
    "tflong.later.panel4h": "f784527afd51329770bd691437e7ded455e4e7c47ed6923cfeaf48a6f60cde80",
    "tflong.later.stat4h": "36321a74fc910d2ded6aa06c4f38ec04967b0fa897e00e929f9af6ac7c0acb3d",
    "tflong.later.read_tf4h": "ec95f0d5170bfe2b482eeaaed6d094b1b0e916ead26929323485f4875b0eb0bb",
    "tflong.later.run": "9196b6721044407810a0f32425f7a1d71ee00a90493d8851466e4789637be1a5",
    "tflong.later._gate": "53acd9444babcba2ad2c08cbf8ac699c4eec1830fcf372afd5bac1d0a3bea02c",
    "tflong.later.constants": "b723b1e083bcd9c862b11ec1c2d43a43dc39e8a9a68c391d6e586ce9437d108c",
}


def constants() -> dict:
    from ai_trader.research.tflate import common as TFC

    k = {"EQUITY_ETFS": list(C.EQUITY_ETFS), "L_LO": C.L_LO, "L_HI": C.L_HI, "L_READ": C.L_READ, "L_LATEST": C.L_LATEST, "L_MIN_DAYS": C.L_MIN_DAYS,
         "TF4H_BAR": C.TF4H_BAR, "TF4H_MIN_SYMBOLS": C.TF4H_MIN_SYMBOLS, "CASH_HOURS": C.CASH_HOURS, "BLOCK": C.BLOCK, "N_BOOT": C.N_BOOT,
         "SEED": C.SEED, "G_BAR": C.G_BAR, "HOLIDAYS_2027": sorted(x for x in C.HOLIDAYS if x.startswith("2027")),
         "EARLY_2027": sorted(x for x in C.EARLY if x.startswith("2027")), "LATER_UNIVERSE": list(TFC.LATER_UNIVERSE),
         "TFC_HOLIDAYS": sorted(TFC.HOLIDAYS), "TFC_EARLY": sorted(TFC.EARLY), "EXCLUDED": sorted(C.EXCLUDED)}
    return json.loads(json.dumps(k, sort_keys=True))


def pins() -> dict:
    from ai_trader.research.sessig import data as SD
    from ai_trader.research.sessig import stats as SST
    from ai_trader.research.tflate import common as TFC
    from ai_trader.research.tfrisk import dchecks as TR
    from ai_trader.research.tfrisk import stats as TS

    fns = {"tflong.data.read_daily": DA.read_daily, "tflong.data.classify": DA.classify, "tflong.data.rows": DA.rows, "tflong.data.seg_of": DA.seg_of,
           "tflong.data.used": DA.used, "tflong.data.day_matrix": DA.day_matrix, "tflong.data.equity_tables": DA.equity_tables,
           "tflong.stats.g_test": ST.g_test, "tflong.stats.ratio_boot": ST.ratio_boot, "tflong.common.stationary_counts": C.stationary_counts,
           "tflong.common.stationary_idx": C.stationary_idx, "tflong.common.p_upper": C.p_upper, "tflong.common.q": C.q, "tflong.common.nw_lrv": C.nw_lrv,
           "tflong.common.norm_sf": C.norm_sf, "tflong.common.nyse_holidays": C.nyse_holidays, "tflong.common.nyse_early": C.nyse_early,
           "tflong.common.nyse_days": C.nyse_days, "tflong.common.nyse_day": C.nyse_day, "tflong.common.iso_week": C.iso_week,
           "tflong.common._observed": C._observed, "tflong.common._nth_weekday": C._nth_weekday, "tflong.common._last_weekday": C._last_weekday,
           "tflong.common._easter": C._easter, "tflong.common.gate": C.gate,
           "sessig.data.panel_4h": SD.panel_4h, "sessig.data._lake": SD._lake, "sessig.data._house": SD._house, "sessig.data.agg_4h": SD.agg_4h,
           "sessig.stats.lr_rule": SST.lr_rule, "tfrisk.stats.tfsess": TS.tfsess, "tfrisk.stats.log_ratio": TS.log_ratio,
           "tfrisk.dchecks.house_sigma_series": TR.house_sigma_series, "tfrisk.dchecks.robust_bc": TR.robust_bc, "tfrisk.dchecks.lake_bars": TR.lake_bars,
           "tfrisk.dchecks.burn_days_for": TR.burn_days_for, "tflate.common.session_of": TFC.session_of, "tflate.common.ny_parts": TFC.ny_parts,
           "tflong.later.read_ongap": read_ongap, "tflong.later.cash_min": cash_min, "tflong.later.panel4h": panel4h, "tflong.later.stat4h": stat4h,
           "tflong.later.read_tf4h": read_tf4h, "tflong.later.run": run, "tflong.later._gate": _gate}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["tflong.later.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out


def _gate(now: datetime, allow_changed: bool) -> dict:
    if int(now.timestamp() * 1000) < C.ms_of(C.L_READ):
        raise SystemExit(f"TFLONG later reads are read on or after {C.L_READ}; now {now.isoformat()}")
    C.gate()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    if not PINS:
        changed = {"PINS": ["empty", "not frozen"]}
    if changed and not allow_changed:
        raise SystemExit(f"TFLONG later reads: pinned sources changed since registration: {sorted(changed)} (use --allow-changed)")
    return {"changed_pins": changed}


# ============================================================================ REP-ONGAP-ETF-L
def read_ongap(lo: str = C.L_LO, hi: str = C.L_HI, latest: str = C.L_LATEST, seed: int = C.SEED + 700) -> dict:
    tabs, last = {}, {}
    for s in C.EQUITY_ETFS:
        r = DA.rows(s, "cotx")
        last[s] = r["ds"].max() if r.height else None
        tabs[s] = DA.used(r)
    if any(v is None or v < latest for v in last.values()):
        return {"verdict": "inconclusive", "run": False, "why": f"data-failed: a file ends before {latest}", "last_row": last}
    M = DA.day_matrix(tabs, lo, hi)
    res = ST.g_test(M["A"], M["B"], seed=seed, min_days=C.L_MIN_DAYS)
    per = {}
    for j, s in enumerate(M["syms"]):
        a, b = M["A"][:, j].sum(), M["B"][:, j].sum()
        per[s] = {"G": float(C.CASH_HOURS * a / b) if b > 0 else None, "days": int(M["N"][:, j].sum())}
    mon = M["kind"] == "monday"
    split = {"G_mondays": float(C.CASH_HOURS * M["A"][mon].sum() / M["B"][mon].sum()) if M["B"][mon].sum() > 0 else None,
             "G_other": float(C.CASH_HOURS * M["A"][~mon].sum() / M["B"][~mon].sum()) if M["B"][~mon].sum() > 0 else None}
    return res | {"run": True, "window": [lo, hi], "last_row": last, "per_etf": per, "split": split, "etf_days": float(M["N"].sum())}


# ============================================================================ AUD-SIG-TF4H-L
def cash_min(open_ms: np.ndarray, hours: int = 4) -> np.ndarray:
    """Minutes of [open, open + hours) in us_cash by tflate.common.session_of (2026-27 NYSE calendar), 5-minute grid."""
    from ai_trader.research.tflate import common as TFC

    open_ms = np.asarray(open_ms, np.int64)
    if not len(open_ms):
        return np.array([], np.int64)
    steps = hours * 12
    grid = (open_ms[:, None] + (np.arange(steps) * 5 + 2.5) * C.MIN).astype(np.int64)
    ses = TFC.session_of(grid.ravel()).reshape(grid.shape)
    return (ses == "us_cash").sum(axis=1) * 5


def panel4h(symbols, as_of_ms: int, end_ms: int) -> pl.DataFrame:
    """sessig.data.panel_4h per symbol with cash minutes recomputed by cash_min; r and the symbol-day cluster."""
    from ai_trader.research.sessig import data as SD

    parts = [x for x in (SD.panel_4h(s, read_as_of=as_of_ms, end=end_ms) for s in symbols if s.upper() not in C.EXCLUDED) if x.height]
    if not parts:
        return pl.DataFrame()
    p = pl.concat(parts, how="diagonal_relaxed")
    return p.with_columns(pl.Series("cash_min_l", cash_min(p["ts"].to_numpy())), np.log(pl.col("close") / pl.col("open")).alias("r"),
                          (pl.col("symbol") + "_" + pl.col("day").cast(pl.Utf8)).alias("cl"))


def stat4h(p: pl.DataFrame, lo_ms: int, hi_ms: int, h0: float = C.TF4H_BAR, target: float = C.TF4H_BAR, cash_col: str = "cash_min_l",
           sig_col: str = "sig4") -> dict:
    from ai_trader.research.sessig import stats as SST
    from ai_trader.research.tfrisk import stats as TS

    a = p.filter((pl.col("ts") >= lo_ms) & (pl.col("ts") < hi_ms) & pl.col(sig_col).is_finite() & (pl.col(cash_col) >= 120))
    res = TS.tfsess(a["r"].to_numpy(), a[sig_col].to_numpy(), a["cl"].to_numpy())
    rule = SST.lr_rule(res, h0, target, "up")
    return rule | {"symbols": int(a["symbol"].n_unique()) if a.height else 0, "bars": a.height}


def read_tf4h(as_of_ms: int, end_ms: int, lo_ms: int, hi_ms: int, latest_ms: int, universe=None) -> dict:
    from ai_trader.research.tfrisk import stats as TS
    from ai_trader.research.tflate import common as TFC

    uni = list(universe if universe is not None else TFC.LATER_UNIVERSE)
    p = panel4h(uni, as_of_ms, end_ms)
    if not p.height or int(p["ts"].max()) < latest_ms:
        return {"verdict": "inconclusive", "run": False, "why": "data-failed: no universe bar at or after the latest date"}
    r = stat4h(p, lo_ms, hi_ms)
    if r["symbols"] < C.TF4H_MIN_SYMBOLS:
        v = "inconclusive"
    else:
        v = "supports" if (r["bound_ok"] and r["point_ok"] and (r["p"] if r["p"] is not None else 1) < 0.05) else ("contradicts" if r["fail"] else "inconclusive")
    w = p.filter((pl.col("ts") >= lo_ms) & (pl.col("ts") < hi_ms) & pl.col("sig4").is_finite())
    arms = {}
    for nm, m in (("none", pl.col("cash_min_l") == 0), ("partial", (pl.col("cash_min_l") > 0) & (pl.col("cash_min_l") < 120))):
        x = w.filter(m)
        arms[nm] = {"L": TS.log_ratio(x["r"].to_numpy() ** 2, x["sig4"].to_numpy() ** 2) if x.height else None, "bars": x.height}
    lake = stat4h(p.filter(pl.col("sig4_lake").is_finite()), lo_ms, hi_ms, sig_col="sig4_lake")
    per = {}
    for (s,), x in w.filter(pl.col("cash_min_l") >= 120).group_by(["symbol"]):
        per[s] = {"L": TS.log_ratio(x["r"].to_numpy() ** 2, x["sig4"].to_numpy() ** 2), "bars": x.height}
    return r | {"verdict": v, "run": True, "arms": arms, "lake_sigma_arm": {k: lake.get(k) for k in ("L", "lb95", "ub95", "bars")}, "per_symbol": per}


def run(allow_changed: bool = False) -> dict:
    now = datetime.now(UTC)
    g = _gate(now, allow_changed)
    on = read_ongap()
    tf = read_tf4h(C.ms_of(C.L_READ) + C.H1, C.ms_of(C.L_READ), C.ms_of(C.L_LO), C.ms_of(C.L_HI), C.ms_of(C.L_LATEST))
    out = {"read_at": now.isoformat(), "deviations": g["changed_pins"], "REP-ONGAP-ETF-L": on, "AUD-SIG-TF4H-L": tf, "pins_at_read": pins()}
    C.save("res_later.json", out)
    return out


def record(reg_commit: str) -> None:
    R = C.load("res_later.json")
    reg = C.origin_registry()
    for hid in ("REP-ONGAP-ETF-L", "AUD-SIG-TF4H-L"):
        x = R[hid]
        m = {"registered": reg_commit, "family": C.FAMILY[hid], "run": x.get("run"), "deviations": R["deviations"]} | {
            k: x.get(k) for k in ("G", "L", "ratio", "lb95", "ub95", "p", "p_an", "days", "symbols", "bars", "per_etf", "split", "arms", "why")}
        C.record(hid, "clean_holdout", x["verdict"], m, note=f"TFLONG {hid} (2027 H1 later read): {x['verdict']}", data="data/research/tflong/res_later.json", registry=reg)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "run":
        r = run(allow_changed="--allow-changed" in a)
        print({k: r[k].get("verdict") for k in ("REP-ONGAP-ETF-L", "AUD-SIG-TF4H-L")})
    elif a and a[0] == "record":
        record(a[1])
    else:
        print(json.dumps(pins(), indent=1))
    _ = math
