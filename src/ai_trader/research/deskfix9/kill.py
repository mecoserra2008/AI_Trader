"""D-KILL-1R (registered 28a16fc): D-KILL-1's kill-rule probabilities on PKTAUD's stop-correct WS16 trades (er_trades).

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskfix9.kill run
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.deskfix9.kill record <registration commit>

DCHK5's D-KILL-1 walked the sleeves with trend_sleeves.stream at FORWARD_START; its 1h stop path starts at WALK_START
(2025-11-27), so it checked no stop before then (TRENDCOST premise finding 5). Here:
  (1) the mean rule with D-KILL-1's own code (dchk5.trend.d_kill_1) on er_trades' net R;
  (2) both live rules (trend_sleeves.kill_rules / upper_bound, unchanged) on synthetic 1,000-trade sequences built by a
      stationary circular bootstrap of calendar entry days (empty days included; mean block as upper_bound), R de-meaned
      and shifted to m. Normal companion for the UB rule.
Read-only on trend_sleeves, dchk5 and sim.resample; outputs only in data/research/deskfix9/. Nothing here changes a rule.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "deskfix9"
ER = ROOT / "data" / "research" / "pktaud" / "er_trades.parquet"
ER_SHA256 = "a2e15845e96b07b2b4aab16cddcba0054df1800791aabb7d10c989a41ac769ce"
DKILL1 = ROOT / "data" / "research" / "dchk5" / "D-KILL-1.json"
HID = "D-KILL-1R"
SLEEVES = {"trend_zoo_ew": "A", "trend_tsmom30": "B"}
SHIFTS = (0.10, 0.0, -0.10, -0.30)
SEQ_N = 1000
B_SEQ = 1000
SEED = 20261231
DENSE = (400, 500, 600, 700, 800, 900)
DAY_MS = 86_400_000
Z95 = 1.6448536269514722


def _guard(p: Path) -> Path:
    if "data/research/deskfix9" not in str(Path(p).resolve()).replace("\\", "/"):
        raise PermissionError(f"refusing to write {p} (outputs go to data/research/deskfix9/)")
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    return Path(p)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ------------------------------------------------------------------------------------------------ data
def sleeve_trades(d: pl.DataFrame, sleeve: str, forward_start_ms: int) -> list[dict]:
    """The sleeve's trades closed by FORWARD_START with the stream's net R, ordered as trend_sleeves.stream."""
    from ai_trader.agent import trend_sleeves as TS

    x = d.filter((pl.col("sleeve") == sleeve) & (pl.col("exit_ms") <= forward_start_ms)).sort(["exit_ms", "entry_ms", "symbol"])
    out = []
    for r in x.iter_rows(named=True):
        out.append({"symbol": r["symbol"], "entry_ms": int(r["entry_ms"]), "exit_ms": int(r["exit_ms"]),
                    "R": float(TS.net_r(int(r["side"]), float(r["entry"]), float(r["stop"]), float(r["exit"]))),
                    "hold_days": (int(r["exit_ms"]) - int(r["entry_ms"])) / DAY_MS})
    return out


# ------------------------------------------------------------------------------------------------ day-bootstrap sequences
class DaySampler:
    """Stationary circular bootstrap of the sleeve's calendar entry days (empty days included), mean block as
    trend_sleeves.upper_bound (max(MIN_BLOCK_DAYS, p90 holding days)). A drawn day's trades keep their order, time of
    day and holding time; entry / exit move to the synthetic day; R is de-meaned and shifted to m (None: unshifted)."""

    def __init__(self, trades: list[dict], min_block_days: float):
        self.r = np.array([t["R"] for t in trades], float)
        self.mean = float(self.r.mean())
        self.ent = np.array([t["entry_ms"] for t in trades], np.int64)
        self.hold = np.array([t["exit_ms"] - t["entry_ms"] for t in trades], np.int64)
        day = self.ent // DAY_MS
        self.d0 = int(day.min())
        self.nd = int(day.max()) - self.d0 + 1
        self.tod = self.ent - day * DAY_MS
        order = np.argsort(day - self.d0, kind="stable")
        self.by_day = order
        cnt = np.bincount(day - self.d0, minlength=self.nd)
        self.start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        self.cnt = cnt
        hold_days = self.hold / DAY_MS
        self.block = max(float(min_block_days), float(np.quantile(hold_days, 0.9)))
        self.rate = len(self.r) / self.nd

    def day_draws(self, n_days: int, n_paths: int, rng: np.random.Generator) -> np.ndarray:
        from ai_trader.sim.resample import stationary_indices

        return stationary_indices(self.nd, n_days, self.block, n_paths, rng)

    def sequence(self, days: np.ndarray, m: float | None, k: int) -> list[dict] | None:
        """Trades of the drawn days (synthetic day j = position j), sorted by synthetic exit, first k; None if < k."""
        parts = [self.by_day[self.start[d]:self.start[d] + self.cnt[d]] for d in days]
        lens = [len(p) for p in parts]
        if sum(lens) < k:
            return None
        ix = np.concatenate(parts)
        syn_day = np.repeat(np.arange(len(days), dtype=np.int64), lens)
        ent = syn_day * DAY_MS + self.tod[ix]
        ext = ent + self.hold[ix]
        r = self.r[ix] - (self.mean - m if m is not None else 0.0)
        o = np.lexsort((ent, ext))[:k]
        return [{"entry_ms": int(ent[i]), "exit_ms": int(ext[i]), "R": float(r[i]), "hold_days": float(self.hold[ix[i]] / DAY_MS)} for i in o]


def simulate(trades: list[dict], shifts=SHIFTS, n_seq: int = B_SEQ, k: int = SEQ_N, dense=DENSE, seed: int = SEED) -> dict:
    """P(rule fires) under each shift m (and unshifted) on day-bootstrap sequences, with the live kill_rules / upper_bound."""
    from ai_trader.agent import trend_sleeves as TS

    S = DaySampler(trades, TS.MIN_BLOCK_DAYS)
    n_days = int(math.ceil(1.6 * k / S.rate)) + 30
    out = {"block_days": S.block, "n_days_hist": S.nd, "trades_per_day": S.rate, "n_days_drawn": n_days, "n_seq": n_seq, "k": k}
    keys = [("m_" + f"{m:+.2f}", m) for m in shifts] + [("unshifted", None)]
    for j, (lab, m) in enumerate(keys):
        rng = np.random.default_rng([seed, j])
        f = {"mean_100": [], "ub_300": [], "ub_1000": [], "dense": [], "m100": [], "ub300_val": []}
        short = 0
        while len(f["mean_100"]) < n_seq:
            need = n_seq - len(f["mean_100"])
            draws = S.day_draws(n_days, need, rng)
            for days in draws:
                seq = S.sequence(days, m, k)
                if seq is None:
                    short += 1
                    continue
                kr = TS.kill_rules(seq)
                ch = {(c["rule"], c["n"]): c for c in kr["checks"]}
                f["mean_100"].append(bool(ch[("mean_100", TS.KILL_MEAN_N)]["fires"]))
                f["m100"].append(float(ch[("mean_100", TS.KILL_MEAN_N)]["mean"]))
                f["ub_300"].append(bool(ch[("ub95", 300)]["fires"]))
                f["ub300_val"].append(float(ch[("ub95", 300)]["ub95"]))
                f["ub_1000"].append(bool(ch[("ub95", k)]["fires"]))          # k = 1,000 in the run (a checkpoint)
                fired = False
                for n in dense:
                    u = TS.upper_bound(seq[:n])["ub"]
                    if np.isfinite(u) and u < 0:
                        fired = True
                        break
                f["dense"].append(fired)
        a = {kk: np.array(v) for kk, v in f.items()}
        by300 = a["mean_100"] | a["ub_300"]
        by1000 = by300 | a["ub_1000"]
        out[lab] = {"shift": m, "P_mean_100": float(a["mean_100"].mean()), "P_ub95_300": float(a["ub_300"].mean()),
                    "P_ub95_1000": float(a["ub_1000"].mean()), "P_killed_by_300": float(by300.mean()),
                    "P_killed_by_1000_checkpoints": float(by1000.mean()), "P_killed_by_1000_with_100_step_checks": float((by1000 | a["dense"]).mean()),
                    "P_no_kill_by_1000_checkpoints": float(1 - by1000.mean()),
                    "mc_se_max": float(math.sqrt(0.25 / len(a["mean_100"]))),
                    "median_first100_mean": float(np.median(a["m100"])), "median_ub95_300": float(np.median(a["ub300_val"])), "short_draws": short}
    return out


def ub_normal(trades: list[dict], shifts=SHIFTS, ks=(300, 1000), seed: int = SEED, n_boot: int = 2000) -> dict:
    """P(UB95_k < 0 | m) = Phi(-m / se_k - z95), se_k = day-bootstrap sd of the full-sample mean x sqrt(n / k)."""
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.sim.resample import stationary_indices

    S = DaySampler(trades, TS.MIN_BLOCK_DAYS)
    day = S.ent // DAY_MS - S.d0
    n = np.bincount(day, minlength=S.nd).astype(float)
    sr = np.bincount(day, weights=S.r, minlength=S.nd)
    idx = stationary_indices(S.nd, S.nd, S.block, n_boot, np.random.default_rng([seed, 99]))
    ns, ss = n[idx].sum(axis=1), sr[idx].sum(axis=1)
    mm = ss[ns > 0] / ns[ns > 0]
    se_full = float(mm.std(ddof=1))
    iid = float(S.r.std(ddof=1) / math.sqrt(len(S.r)))
    out = {"se_full_day_bootstrap": se_full, "se_full_iid": iid, "design_effect_var": (se_full / iid) ** 2, "n_hist": len(S.r)}
    for k in ks:
        se = se_full * math.sqrt(len(S.r) / k)
        out[f"k{k}"] = {"se": se, **{f"P_ub95_lt0_given_{m:+.2f}": float(stats.norm.cdf(-m / se - Z95)) for m in shifts}}
    return out


def mean_rule_day_arm(sim: dict) -> dict:
    return {k: v["P_mean_100"] for k, v in sim.items() if isinstance(v, dict) and "P_mean_100" in v}


# ------------------------------------------------------------------------------------------------ run
def run() -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.dchk5 import trend as DT

    sha = hashlib.sha256(ER.read_bytes()).hexdigest()
    if sha != ER_SHA256:
        raise RuntimeError(f"er_trades changed: {sha}")
    d = pl.read_parquet(ER)
    fs = int(TS.FORWARD_START.timestamp() * 1000)
    tr = {s: sleeve_trades(d, s, fs) for s in SLEEVES}
    R = {s: [t["R"] for t in v] for s, v in tr.items()}
    res = {"id": HID, "result": "descriptive", "bug": False, "er_trades_sha256": sha,
           "rules": {"KILL_MEAN_N": TS.KILL_MEAN_N, "KILL_MEAN_R": TS.KILL_MEAN_R, "KILL_UB_MIN_N": TS.KILL_UB_MIN_N, "CHECKPOINTS": list(TS.CHECKPOINTS),
                     "N_BOOT": TS.N_BOOT, "UB_SEED": TS.SEED, "MIN_BLOCK_DAYS": TS.MIN_BLOCK_DAYS},
           "counts": {s: {"n": len(v), "stop_exits_before_WALK_START": int(d.filter((pl.col("sleeve") == s) & (pl.col("exit_ms") <= fs) & (pl.col("why") == "stop")
                                                                                   & (pl.col("exit_ms") < int(TS.WALK_START.timestamp() * 1000))).height)}
                      for s, v in tr.items()}}
    res["mean_rule_dkill1_code"] = DT.d_kill_1(R)          # D-KILL-1's own code, its own seed, on the stop-correct R
    res["before_dkill1"] = json.loads(DKILL1.read_text(encoding="utf-8"))
    res["sim"], res["ub_normal"], res["mean_rule_day_arm"] = {}, {}, {}
    for s, v in tr.items():
        print(f"[{HID}] {s}: {len(v)} trades, simulating", flush=True)
        res["sim"][s] = simulate(v)
        res["ub_normal"][s] = ub_normal(v)
        res["mean_rule_day_arm"][s] = mean_rule_day_arm(res["sim"][s])
    p = _guard(OUT / "dkill1r.json")
    p.write_text(json.dumps(jsonable(res), indent=1), encoding="utf-8")
    print(f"[{HID}] wrote {p}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------ record
def _origin_registry() -> dict:
    import subprocess

    import yaml

    txt = subprocess.run(["git", "show", "origin/main:research/hypotheses.yaml"], cwd=ROOT, capture_output=True, check=True).stdout
    return yaml.safe_load(txt.decode("utf-8")).get("hypotheses", {})


def _capture(path: Path, size0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(size0)
        b = f.read()
    with _guard(OUT / "append" / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def record(reg_commit: str) -> dict:
    """hypotheses.record with the registry patched in memory to origin's; the bytes it appended are captured (LF)."""
    from ai_trader.research import hypotheses as H

    res = json.loads((OUT / "dkill1r.json").read_text(encoding="utf-8"))
    mr = res["mean_rule_dkill1_code"]["sleeves"]
    metrics = {"result": "descriptive", "bug": False, "descriptive": True, "registered": reg_commit, "family": "DESKAUD", "programme": "DESKFIX9",
               "tier3a": False, "tier3a_eligible": False, "er_trades_sha256": res["er_trades_sha256"], "counts": res["counts"], "rules": res["rules"],
               "mean_rule_dkill1_code": mr, "sim": res["sim"], "ub_normal": res["ub_normal"],
               "before_dkill1": {s: {"hist_mean": v["hist_mean"], "hist_sd": v["hist_sd"], "bootstrap": v["bootstrap"], "normal": v["normal"]}
                                 for s, v in res["before_dkill1"]["sleeves"].items()}}
    a, sa = mr["trend_zoo_ew"], res["sim"]["trend_zoo_ew"]
    b0 = res["before_dkill1"]["sleeves"]["trend_zoo_ew"]["bootstrap"]
    note = (f"DESKFIX9 D-KILL-1R descriptive: spec A stop-correct er_trades {a['n_hist_trades']} trades, mean {a['hist_mean']:+.3f} R, sd {a['hist_sd']:.2f}; "
            f"mean rule P(kill at 100 | +0.10) {a['bootstrap']['P_kill_given_+0.10']:.3f} (D-KILL-1 {b0['P_kill_given_+0.10']:.3f}), "
            f"P(no kill | -0.10) {1 - a['bootstrap']['P_kill_given_-0.10']:.3f} (D-KILL-1 {1 - b0['P_kill_given_-0.10']:.3f}); both rules (day bootstrap): "
            f"P(killed by 300 | +0.10) {sa['m_+0.10']['P_killed_by_300']:.3f}, P(killed by 1000 | -0.10) {sa['m_-0.10']['P_killed_by_1000_checkpoints']:.3f}")
    reg = _origin_registry()
    if HID not in reg:
        raise KeyError(f"{HID} not on origin's registry")
    rf = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = rf.stat().st_size if rf.exists() else 0
    old = H.registry
    H.registry = lambda: reg
    try:
        row = H.record(HID, "pooled", "inconclusive", jsonable(metrics), note=note, data="data/research/deskfix9/dkill1r.json")
    finally:
        H.registry = old
    _capture(rf, s0, "results.append")
    return row


def diary(kind: str, title: str, body: str) -> dict:
    """ai_trader.research.diary.entry; the bytes it appended are captured (LF) for the commit on origin's blobs."""
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    dd = ROOT / "research" / "diary"
    md, ix = dd / f"{now():%Y-%m-%d}.md", dd / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=["DESKFIX9"], hypotheses=[HID])
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def main(argv: list[str]) -> None:
    if argv[0] == "run":
        run()
    elif argv[0] == "record":
        print(json.dumps(record(argv[1])["note"]))


if __name__ == "__main__":
    main(sys.argv[1:])
