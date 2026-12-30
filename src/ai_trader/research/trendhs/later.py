"""TRT-V11-MKT-L (IP-1 later read of TRT-V11-MKT), frozen at the TRENDHS premise commit.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1200 --slots light --threads 1 --name trendhs_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.trendhs.later run [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.trendhs.later record <registration commit>

Refuses to run before 2028-01-07 (UTC), unless the TRENDHS premise passed (RB-1), and when a pinned source changed since
registration (--allow-changed runs it anyway and records every changed pin as a deviation).

Statistic. Units: TRT-V11-MKT's units (>= 504 active sessions in each IS half and finite controls, rebuilt from TRENDSR's
frozen raw cache) with >= 250 active sessions in 2026-07-01 .. 2027-12-31. Per-market Sharpe of the official V11's daily net
contribution (common.table) in that window, rebuilt with panel.official('forward') from the forward producer's merged cache
(data/research/trendsr/forward/raw, newest value per date, i.e. yfinance revisions up to the read are kept: disclosed proxy for
point-in-time marks; the producer stores book-level first-seen marks only). Test (common.rank_test): Spearman of the IS
full-period (2005-01-04 .. 2026-06-30) per-market Sharpe vs the window's; supports iff rho > 0 and decisive p = max(permutation,
market bootstrap) < 0.05; contradicts iff the Fisher one-sided 95 % upper bound and the bootstrap 95th percentile are both
below 0; inconclusive otherwise, with fewer than 20 units, or if the forward cache's last bar is before 2027-12-24 (then
run: false, data-failed). One clean_holdout row.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from . import common as C
from . import panel as P

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (pins(); TRENDHS premise)
    "trendsr.run.futures_frames": "2d1c7c8a3f903b955d5eaa0182930fa12f4df3e1a02aecb02663f84a3725a814",
    "trendsr.run.set_costs": "cd871cc3b2ca570b8fa668ba8b8d90d1d3575e6e7660bab66e73835c729f34a1",
    "trendsr.run.fx_dict": "5dad4800b915456bbf77509550764b9b42ab93864b21d0619dbb7735a63cdbdd",
    "trendsr.forward._use_forward_raw": "e4888e2968f02a5f9b28f82c52765ec9c02a5162768b74d80c7ade93ba130c3e",
    "trendhs.panel.inputs": "036eca61ebab729cf64189b22c8eb5e559b8d527b9dbede269c94741cf52d880",
    "trendhs.panel.official": "841c02c0e3f419a195dab26c10a76d00242e19989a3722d81c45bc2579d39eb1",
    "trendhs.panel.tables": "73921d5f5c0fd669c9f7ae38af812e96da217fefcc2edbc1fde119f3ec051900",
    "trendhs.common.sharpe": "c93e9d420b619e8a08859e5b860fda13931b4ccb1070f59e3fe490f58dedce90",
    "trendhs.common.market_rows": "fbcfce1fc2af6efc3c7b178e437b32c486f66bfc485ef8edd47e8f79935f108a",
    "trendhs.common.vov": "972cc25e8b4cdc3a2183e85f8e0880a7d2fe1575de4a3406166fb2a86650eedb",
    "trendhs.common.table": "dfe0220942461bc39e3b92b70059836fdda3f38948958b9f903eefe0676c1b80",
    "trendhs.common.eligible": "72b212220689d805d893dfcbb0d83b16af3ae9a7384a5183f886cdfde059da2b",
    "trendhs.common.rank": "570f28e02fd7a961e4379f393d780d6086c264904189478b82b55a78a7be222e",
    "trendhs.common.spearman": "1e26247b76b95b8826955b14db09646556588d3f8781098c8a65dd2793d41e57",
    "trendhs.common.perm_p": "8617af195acb1851daac8137862c252259a2c513b6434c58765b819d9cdfe7cf",
    "trendhs.common.boot_summary": "b93d5eb88ea7dc607be54600ac311e8e1b1e2fcae9321bd9e4c00bf041a5a3a2",
    "trendhs.common.fisher": "2a319610ccbe8bca9d6a9a6db4e942ccbd513e9287a2602330a16f38c615b41b",
    "trendhs.common.rank_test": "ce606e85513490c400039b241fb25d5085324f6e158de5281740fd8e2e61d01a",
    "trendhs.later.units_later": "54f4bb2aa64abd90ad7b65748a6920142b21914a2fb1e0a740aa3d7a2383314d",
    "trendhs.later.run": "808f08b93f76d4293ec946071e8b5c6402edef0b04f83b0cc740a310e612e5ac",
    "file:trendsr/engine.py": "cdd55f225898008db2ea82ec0bf60a3320c373818843cbc98224be4b4e2f3f39",
    "file:v11u/fastv11.py": "d732f18167dead5bdf3b13f35706bf1ecca1a4ab0f13c17180ab6a909bf679b2",
    "file:trendsr/data.py": "4d2467b6b3057453795eb66eb12f619eb72b408af6704b03b88d5b7a631d163c",
    "trendhs.constants": "bbc4bf6f1da4b2bb9e0758f1eb1ab34c08c391cc01adacb25fc1501dc1cf53f8",
}
LATEST_FIRST_BAR = "2027-12-24"    # the forward cache must reach at least this session


def constants() -> dict:
    k = ("IS0", "IS1", "H1", "H2", "HO", "LATER", "LATER_READ", "MIN_ACTIVE_HALF", "MIN_ACTIVE_LATER", "MIN_UNITS", "LEVEL", "VOV_BLOCK",
         "VOV_MIN_RET", "VOV_MIN_BLOCKS", "GROUP", "SEED", "N_BOOT", "N_PERM", "PPY")
    out = {x: getattr(C, x) for x in k} | {"LATEST_FIRST_BAR": LATEST_FIRST_BAR}
    return json.loads(json.dumps(out, default=str, sort_keys=True))


def pins() -> dict:
    """sha256 of every source the later read depends on (functions by source text; engine / fastv11 / trendsr.data by file)."""
    from ai_trader.research.trendsr import engine as E
    from ai_trader.research.trendsr import forward as FW
    from ai_trader.research.trendsr import run as R
    from ai_trader.research.v11u import fastv11 as F
    from ai_trader.research.trendsr import data as D

    fns = {"trendsr.run.futures_frames": R.futures_frames, "trendsr.run.set_costs": R.set_costs, "trendsr.run.fx_dict": R.fx_dict,
           "trendsr.forward._use_forward_raw": FW._use_forward_raw, "trendhs.panel.inputs": P.inputs, "trendhs.panel.official": P.official,
           "trendhs.panel.tables": P.tables, "trendhs.common.sharpe": C.sharpe, "trendhs.common.market_rows": C.market_rows,
           "trendhs.common.vov": C.vov, "trendhs.common.table": C.table, "trendhs.common.eligible": C.eligible, "trendhs.common.rank": C.rank,
           "trendhs.common.spearman": C.spearman, "trendhs.common.perm_p": C.perm_p, "trendhs.common.boot_summary": C.boot_summary,
           "trendhs.common.fisher": C.fisher, "trendhs.common.rank_test": C.rank_test, "trendhs.later.units_later": units_later,
           "trendhs.later.run": run}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    for name, mod in (("trendsr/engine.py", E), ("v11u/fastv11.py", F), ("trendsr/data.py", D)):
        out[f"file:{name}"] = C.sha_file(mod.__file__)
    out["trendhs.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out


def units_later(tabs_is: dict, tab_new: dict) -> list[str]:
    return [n for n in C.eligible(tabs_is, outcome=True)
            if tab_new[n]["active"] >= C.MIN_ACTIVE_LATER and tab_new[n]["sharpe"] is not None and np.isfinite(tab_new[n]["sharpe"])]


def _gate(now: datetime, allow_changed: bool) -> dict:
    if now.date() < datetime.fromisoformat(C.LATER_READ).date():
        raise SystemExit(f"TRT-V11-MKT-L is read on or after {C.LATER_READ}; now {now.isoformat()}")
    C.gate()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    if changed and not allow_changed:
        raise SystemExit(f"TRT-V11-MKT-L: pinned sources changed since registration: {sorted(changed)} (use --allow-changed to read and record them)")
    return {"changed_pins": changed}


def run(now: datetime | None = None, allow_changed: bool = False) -> dict:
    now = now or datetime.now(UTC)
    g = _gate(now, allow_changed)
    Pf = P.official("frozen")
    tis = P.tables(Pf, {"H1": C.H1, "H2": C.H2, "IS": (C.IS0, C.IS1)})
    Pw = P.official("forward")
    tnew = P.tables(Pw, {"NEW": C.LATER})["NEW"]
    last = max(Pw["frames_last"].values())
    df = pd.DataFrame(Pf["inst"], index=Pf["dates"], columns=Pf["names"]).loc[C.IS0:C.IS1]
    dw = pd.DataFrame(Pw["inst"], index=Pw["dates"], columns=Pw["names"]).reindex(index=df.index, columns=df.columns)
    is_diff = float(np.nanmax(np.abs(df.to_numpy() - dw.to_numpy())))
    res = {"ts": C.iso_now(), "read_as_of": now.isoformat(timespec="seconds"), "forward_last_bar": last, "IS_inst_forward_vs_frozen_max_abs_diff": is_diff,
           "manifest_frozen": P.raw_manifest("frozen"), "manifest_forward": P.raw_manifest("forward")} | g
    if last < LATEST_FIRST_BAR:
        res |= {"verdict": "inconclusive", "run": False, "why": f"data-failed: forward cache ends {last} (< {LATEST_FIRST_BAR})"}
        C.save("res_later.json", res)
        return res
    units = units_later(tis, tnew)
    a = [tis["IS"][n]["sharpe"] for n in units]
    b = [tnew[n]["sharpe"] for n in units]
    t = C.rank_test(a, b, seed=C.SEED + 300)
    res |= {"units": units, "n_units": len(units), "test": t, "verdict": t["verdict"], "run": True,
            "per_market": {n: {"IS": tis["IS"][n]["sharpe"], "NEW": tnew[n]["sharpe"], "NEW_active": tnew[n]["active"]} for n in units}}
    C.save("res_later.json", res)
    return res


def record(reg_commit: str) -> dict:
    r = C.load("res_later.json")
    t = r.get("test", {})
    m = {"registered": reg_commit, "family": C.FAMILY["TRT-V11-MKT-L"], "run": r.get("run", False), "window": list(C.LATER), "forward_last_bar": r.get("forward_last_bar"),
         "n_units": r.get("n_units"), "rho": t.get("rho"), "p_perm": t.get("p_perm"), "boot": t.get("boot"), "fisher": t.get("fisher"),
         "decisive_p": t.get("decisive_p"), "decisive_p_analytic": t.get("decisive_p_analytic"), "changed_pins": r.get("changed_pins"),
         "IS_inst_forward_vs_frozen_max_abs_diff": r.get("IS_inst_forward_vs_frozen_max_abs_diff")}
    note = (f"TRENDHS TRT-V11-MKT-L: {r['verdict']}; Spearman of IS full-period vs 2026-07 .. 2027-12 per-market V11 Sharpe {t.get('rho')}, "
            f"decisive p {t.get('decisive_p')}, n {r.get('n_units')}" if r.get("run") else f"TRENDHS TRT-V11-MKT-L: not run ({r.get('why')})")
    return C.record("TRT-V11-MKT-L", "clean_holdout", r["verdict"], m, note=note, data="data/research/trendhs/res_later.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "record":
        print(record(a[1]))
    elif a and a[0] == "pins":
        print(json.dumps(pins(), indent=1))
    else:
        print(json.dumps(C.jsonable(run(allow_changed="--allow-changed" in a)), indent=1)[:4000])
