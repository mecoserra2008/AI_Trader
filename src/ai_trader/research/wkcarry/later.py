"""REP-SUNGAP-TF-L (WKCARRY later read, registered before any 2027 bar; frozen at the WKCARRY premise commit).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name wkcarry_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.wkcarry.later run [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkcarry.later record <registration commit>

SESSIG's MEC-TFWKND-GAP commodity statistic (sessig.run.wknd's ruled arm) on the weekends of 2027 H1: per 1h LAST bar of the
four commodity perps (sessig.common.COMMODITY: XAU, XAG, CL, BZ) from sessig.data.panel_1h on Lake.read_asof 2027-07-06 01:00
UTC (house 1h sigma known at the bar open, robust_bc on the symbol's full lake history, burn-in as market_frame), the bars
flagged sunday_1800 by sessig.data.reopen_flags (the Sunday 18:00 ET bar, the commodity week reopen) whose New York date is in
[2027-01-03, 2027-06-28); r = ln(C / O); L = ln(sum r^2 / sum sigma^2) by tfrisk.stats.tfsess with week clusters (ISO week of
the New York date, all symbols of a week together; B 2,000, its seed); sessig.stats.lr_rule(h0 = ln 3, target = ln 3, 'up').

Supports iff lb95 > ln 3, L >= ln 3 and the centred bootstrap p < 0.05; contradicts iff ub95 < ln 3; inconclusive otherwise,
with fewer than 15 week clusters (run true), or, with run false (data-failed), when no commodity symbol has a bar opening on or
after 2027-06-20. REPORTED (no verdict weight): the MARK arm (r = ln(C / O) of the mark bar on the same bars), the stock / ETF
Sunday 18:00 ET arm (the 30 TradFi stock / ETF perps of tflate.common.LATER_UNIVERSE), per-symbol L, any other commodity perp the
lake carries at the read (listed, not pooled), the live sigma spec and every pin's hash at the read.

Refuses before 2027-07-06 00:00 UTC, without the WKCARRY premise's all_pass (RB-1), or when a pinned source changed since
registration (--allow-changed reads anyway and records every changed pin as a deviation).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.wkcarry import common as C

PINS: dict[str, str] = {          # sha256 of the pinned sources and constants at registration (pins(); premise step f)
    "sessig.data.panel_1h": "429f7681b83682f8b0beb0e66d9d83938e57fb2f47bf3ff15fd95df7fa76cc44",
    "sessig.data._lake": "447714c3a243581d6a347059b02dd9c29316f3773da21050c0624f8cee4aab6f",
    "sessig.data._house": "688655396653db999af864ef497341f1490a240d007d935300e459c054578427",
    "sessig.data.reopen_flags": "aaf32a32e5d734c04b834fd18f0cf9476aa5e0e30ff1b84a7a508bae47b407e6",
    "sessig.common.session_of": "be05100249ae7d27107d751c6339429b7d0fdbbed6ee9b9abd5c9ce3f47daa52",
    "sessig.common.arm_of": "bf909c2341b7f5e23228a7bb90e4727c322804ac7d5a707b833bec0cbf368181",
    "sessig.stats.lr_rule": "aeb63e93a0159c63b38f0856971c67e60d9e1f8669268e1fb790c7bda3c4753c",
    "tfrisk.stats.tfsess": "b43ad98cd045ef2d98775066d8571ebd85c5c1b4ee7bcac99619796663e98e33",
    "tfrisk.stats.p_upper": "e80dd4992f356bdbc359ab6e56f9f9ff0678861f76341932c267def5989b586b",
    "tfrisk.stats.log_ratio": "d5ff8dad760175d35aaaab9c313721212353634ef0c15fe1eb8a48ba5915f3b7",
    "tfrisk.dchecks.house_sigma_series": "eafa88851960fd128e77109b7d301f31f6c634e7286a1259a87b4ea63cdc0b93",
    "tfrisk.dchecks.robust_bc": "ce59b13c0f119dfbc605b984218342f7e9fc648d7809f1fab16d3ee2a0ed6165",
    "tfrisk.dchecks.lake_bars": "530387bfafc3e34e2aafaee1216398e27a7bc5094ad2b78614516c2428f776a6",
    "tfrisk.dchecks.burn_days_for": "777eec9fa0fd45dffec55cd43ac70eadc5e7be82ca7418f36a6cb509f9193fc9",
    "wkcarry.later.panel": "9dad04bae454a01a5480230130ecbb174000d30a2e6803e8313c45c920dfde09",
    "wkcarry.later.arm_stat": "785cd7a8317badcc6ef8f4c1e276d917bf0adf5d85d297aa563cc1804bb7f313",
    "wkcarry.later.read": "e3f57f7f1806e9aca1cf3665c244fd5103f1fe280ea721a2a25d92525f4e342c",
    "wkcarry.later.run": "c081057272906c1089489ffc776efee7d43e0b5f2fc26661040eaa6c566333d3",
    "wkcarry.later._gate": "d25a274a85b9a86ef814fffb713d257e182f6f5c7d43ff56e959a8b587b6ff3c",
    "sessig.common.COMMODITY": "a8eb1306808f20a4a101b6cc3e2fc9b407de80ff12f6f3e80f679c87ba46bf2e",
    "wkcarry.later.constants": "ec234de0c9aa8ead9de7ad18fafd22e0418b330408f4c55845822fe2ed5b1fce",
}


def constants() -> dict:
    k = ("TF_COMMODITY", "TF_LO", "TF_HI", "TF_READ", "TF_AS_OF", "TF_BAR", "TF_MIN_WEEKS", "TF_LATEST", "EXCLUDED")
    return json.loads(json.dumps({x: (sorted(getattr(C, x)) if isinstance(getattr(C, x), frozenset) else getattr(C, x)) for x in k}, sort_keys=True))


def pins() -> dict:
    from ai_trader.research.sessig import common as SC
    from ai_trader.research.sessig import data as SD
    from ai_trader.research.sessig import stats as SST
    from ai_trader.research.tfrisk import dchecks as TR
    from ai_trader.research.tfrisk import stats as TS

    fns = {"sessig.data.panel_1h": SD.panel_1h, "sessig.data._lake": SD._lake, "sessig.data._house": SD._house,
           "sessig.data.reopen_flags": SD.reopen_flags, "sessig.common.session_of": SC.session_of, "sessig.common.arm_of": SC.arm_of,
           "sessig.stats.lr_rule": SST.lr_rule, "tfrisk.stats.tfsess": TS.tfsess, "tfrisk.stats.p_upper": TS.p_upper,
           "tfrisk.stats.log_ratio": TS.log_ratio, "tfrisk.dchecks.house_sigma_series": TR.house_sigma_series,
           "tfrisk.dchecks.robust_bc": TR.robust_bc, "tfrisk.dchecks.lake_bars": TR.lake_bars, "tfrisk.dchecks.burn_days_for": TR.burn_days_for,
           "wkcarry.later.panel": panel, "wkcarry.later.arm_stat": arm_stat, "wkcarry.later.read": read, "wkcarry.later.run": run,
           "wkcarry.later._gate": _gate}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["sessig.common.COMMODITY"] = hashlib.sha256(json.dumps(sorted(SC.COMMODITY)).encode()).hexdigest()
    out["wkcarry.later.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out


def _gate(now: datetime, allow_changed: bool) -> dict:
    if int(now.timestamp() * 1000) < C.ms_of(C.TF_READ):
        raise SystemExit(f"REP-SUNGAP-TF-L is read on or after {C.TF_READ}; now {now.isoformat()}")
    C.gate()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    if not PINS:
        changed = {"PINS": ["empty", "not frozen"]}
    if changed and not allow_changed:
        raise SystemExit(f"REP-SUNGAP-TF-L: pinned sources changed since registration: {sorted(changed)} (use --allow-changed)")
    return {"changed_pins": changed}


def panel(symbols, as_of_ms: int, end_ms: int, mark: bool = True) -> pl.DataFrame:
    """sessig.data.panel_1h per symbol, with reopen_flags and r / r_mark; bars with event_ts < end_ms."""
    from ai_trader.research.sessig import data as SD

    parts = [x for x in (SD.panel_1h(s, read_as_of=as_of_ms, end=end_ms, mark=mark) for s in symbols if s not in C.EXCLUDED) if x.height]
    if not parts:
        return pl.DataFrame()
    p = pl.concat(parts, how="diagonal_relaxed")
    fl = SD.reopen_flags(p["ts"].to_numpy())
    p = p.with_columns(*(pl.Series(k, v) for k, v in fl.items()), np.log(pl.col("close") / pl.col("open")).alias("r"))
    if "m_close" in p.columns:
        p = p.with_columns(np.log(pl.col("m_close") / pl.col("m_open")).alias("r_mark"))
    return p


def _ny_date_ok(ts: np.ndarray, lo: str, hi: str) -> np.ndarray:
    from ai_trader.research.janrep.common import NY

    d = np.array([datetime.fromtimestamp(int(t) / 1000, UTC).astimezone(NY).date().isoformat() for t in ts])
    return (d >= lo) & (d < hi)


def arm_stat(p: pl.DataFrame, lo: str, hi: str, col: str = "r", ruled: bool = True, n_boot: int | None = None, seed: int | None = None) -> dict:
    """The Sunday 18:00 ET bars of p with NY date in [lo, hi): tfrisk.stats.tfsess with week clusters, lr_rule at ln 3."""
    from ai_trader.research.sessig import stats as SST
    from ai_trader.research.tfrisk import stats as TS

    if p.height == 0:
        return {"n": 0, "clusters": 0, "L": None}
    g = p.filter(pl.col("sunday_1800") & pl.col("sig").is_finite() & pl.col(col).is_finite())
    if g.height == 0:
        return {"n": 0, "clusters": 0, "L": None}
    g = g.filter(pl.Series(_ny_date_ok(g["ts"].to_numpy(), lo, hi)))
    kw = {}
    if n_boot is not None:
        kw["n_boot"] = n_boot
    if seed is not None:
        kw["seed"] = seed
    r = TS.tfsess(g[col].to_numpy(), g["sig"].to_numpy(), g["week"].to_numpy(), **kw)
    if not ruled:
        return {"L": r["L"], "ratio": math.exp(r["L"]) if r["L"] is not None else None, "n": r["n"], "clusters": r["clusters"]}
    rule = SST.lr_rule(r, math.log(C.TF_BAR), math.log(C.TF_BAR), "up")
    return rule | {"per_symbol": {s: {"L": TS.log_ratio(x[col].to_numpy(), x["sig"].to_numpy()), "n": x.height} for (s,), x in g.group_by("symbol")}}


def verdict_of(rule: dict) -> str:
    if rule.get("L") is None or rule.get("clusters", 0) < C.TF_MIN_WEEKS:
        return "inconclusive"
    if rule["bound_ok"] and rule["point_ok"] and rule["p"] is not None and rule["p"] < 0.05:
        return "supports"
    return "contradicts" if rule["fail"] else "inconclusive"


def read(as_of_ms: int, end_ms: int, lo: str, hi: str) -> dict:
    from ai_trader.research.sessig import common as SC
    from ai_trader.research.tflate import common as TFC

    p = panel(SC.COMMODITY, as_of_ms, end_ms, mark=True)
    last = int(p["ts"].max()) if p.height else None
    if last is None or last < C.ms_of(C.TF_LATEST):
        return {"verdict": "inconclusive", "run": False, "lake_last_bar": C.iso(last),
                "why": f"data-failed: the lake's last commodity 1h bar is {C.iso(last)} (< {C.TF_LATEST})"}
    rule = arm_stat(p, lo, hi)
    v = verdict_of(rule)
    arms = {"mark": arm_stat(p, lo, hi, col="r_mark", ruled=False, n_boot=200) if "r_mark" in p.columns else None}
    st = panel(TFC.LATER_UNIVERSE, as_of_ms, end_ms, mark=False)
    arms["stock_etf_sunday_1800"] = arm_stat(st, lo, hi, ruled=False, n_boot=200)
    tf = SC.tradfi_types(as_of_ms)
    arms["other_commodity_listed"] = sorted(s for s, t in tf.items() if t == "commodity" and s not in SC.COMMODITY and s not in ("PAXGUSDT", "XAUTUSDT"))
    return {"verdict": v, "run": True, "lake_last_bar": C.iso(last), "rule": rule, "arms": arms,
            "why": None if rule.get("clusters", 0) >= C.TF_MIN_WEEKS else f"fewer than {C.TF_MIN_WEEKS} week clusters"}


def run(now: datetime | None = None, allow_changed: bool = False) -> dict:
    now = now or datetime.now(UTC)
    g = _gate(now, allow_changed)
    as_of = C.ms_of(C.TF_AS_OF)
    res = read(as_of, C.ms_of(C.TF_READ), C.TF_LO, C.TF_HI) | g | {"ts": datetime.now(UTC).isoformat(timespec="seconds")}
    C.save("res_later.json", res)
    return res


def record(reg_commit: str) -> dict:
    x = C.load("res_later.json")
    m = {"registered": reg_commit, "family": C.FAMILY["REP-SUNGAP-TF-L"], "run": x.get("run", False), "window": [C.TF_LO, C.TF_HI],
         "lake_last_bar": x.get("lake_last_bar"), "changed_pins": x.get("changed_pins"), "rule": x.get("rule"), "arms": x.get("arms")}
    note = f"WKCARRY REP-SUNGAP-TF-L: {x['verdict']}" + (f" ({x.get('why')})" if x.get("why") else "")
    return C.record("REP-SUNGAP-TF-L", "clean_holdout", x["verdict"], m, note=note, data="data/research/wkcarry/res_later.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "record":
        print(record(a[1]))
    elif a and a[0] == "pins":
        print(json.dumps(pins(), indent=1))
    else:
        print(json.dumps(C.jsonable(run(allow_changed="--allow-changed" in a)), indent=1, default=str)[:4000])
