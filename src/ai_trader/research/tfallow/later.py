"""TFALLOW later read MEC-TFPERP-DISC-L (registered before any 2027 data; frozen at the TFALLOW premise commit).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 800 --slots light --threads 1 --name tfallow_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tfallow.later read [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tfallow.later record <registration commit>

MEC-TFPERP-DISC's statistic on 2027 H1: the QQQ 09:30 ET gap g = ln(raw open / previous raw close) from
data/raw/ext/QQQ_1d.parquet as refreshed (a refresh needs the user's approval; none is made here) on 'weekday' rows dated
2027-01-04 .. 2027-06-25 (ex-dividend days out), regressed on QQQUSDT's move x from the previous close (16:00 ET; 13:00 ET on
early closes) to 09:00 ET, read from the lake's Bybit 1h last-price bars at the read time (tfallow.data.panel / usable);
decision tfallow.stats.disc_test (the calibrated design-null rule on the 2027 design; companions as registered). Supports iff
q95(b | 0.8) <= b <= q05(b | 1.2) and R^2 >= max(0.6, q95(R^2 | 0.6)); contradicts iff R^2 < q05(R^2 | 0.4) or b outside the
contradiction thresholds; inconclusive below 40 rows (run true); data-failed (inconclusive, run false) when the ETF file has
no row dated on or after 2027-06-25 or the lake has no QQQUSDT bar opening on or after 2027-06-25 13:00 UTC. Refuses before
2027-07-06 00:00 UTC, without the TFALLOW premise's all_pass (RB-1), or when a pinned source changed since registration
(--allow-changed reads anyway and records every changed pin as a deviation). The perp trades from 2027-01-01 00:00 UTC; the
read uses ETF rows from 2027-01-04 only. Ex-dividend days are identified from the raw / adjusted factor step (tflong.data.ex_div_steps),
so only where data/research/cotx/raw/QQQ.parquet is refreshed through the window too; otherwise they stay in (disclosed).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime

from . import common as C
from . import data as DA
from . import stats as ST

PINS: dict[str, str] = {          # sha256 of the pinned sources and constants at registration (pins(); premise step e)
    "tfallow.data.lake_bars": "ebf1ed81e24fd9ab4b12653fb1015167dabffe029aed039a012321d2a80074d9",
    "tfallow.data.eqk_bars": "ad9066a8d810373c955d08e38869313e83497b74b1aabb3b67b8a8b8373ff8c6",
    "tfallow.data.perp_bars": "1cce8458b129aa5ecdebb05816f36d8e33e71095bbea7279e548abeaa4b9d514",
    "tfallow.data.PerpClock": "2b66a56ac052f34d7fce528717cd85ebd5142e8df7ef71bdc253963b3e28efa0",
    "tfallow.data.etf_daily": "a61febe8b2bb90695fad0acf1c8fecb1500ef387073df8de64bd076d5681b16f",
    "tfallow.data.exdiv_dates": "b28ed9574779227069874e2ce2fab37937e699f15c48cccb394227bdef696e7f",
    "tfallow.data.panel": "4fec4e3443a96b610fe88f802b90d48239cb2a584f30ef28fa1998da6cd304b1",
    "tfallow.data.usable": "47c1e027817e66c16f07a281ffe823afda906f06aad2733860b22db259e50a1e",
    "tfallow.data.seg_rows": "c4db352a54a68403ed0ce22bc88dadd8e4b8819de3e6d79c8573719e99eb97fe",
    "tfallow.stats.ols": "53265ef78ab3e0ba1fd3bc38d9d91baa4d6c4fe7700e38098b26c340bad6cabc",
    "tfallow.stats.wols": "5a2d2396488658834ca83f0593752dcb3dfcfbac3e3d80bf486757c51e64dcdf",
    "tfallow.stats.nw_se_slope": "c7e4cb9b08871e52c60ac80db65d8033bc623690f0e5a46214d770f69b227aac",
    "tfallow.stats.local_scale": "f7090558bb3f71ad3b38fc143d7204cc0b18879e7a6b55ba09a4e7a126c78779",
    "tfallow.stats.sim_y": "698986aad5fcb875123abb8d2b8381a004d01a3bf6bf059009489e4cc454f721",
    "tfallow.stats.ols_rows": "fc49f3ea670c32e5939321a8531a984c29c2e396ac00c2a92907ab68b2fa71d8",
    "tfallow.stats.disc_cal": "b9a05f28aa689ab39d8bacfc976732b221bf7606ada3c329eab2e517eecab011",
    "tfallow.stats.disc_rule": "a1bcee4ba03f774c923b624957ade2427e96f99ecb5713152cb8f130c01e2ecf",
    "tfallow.stats.disc_test": "6607f4d04dd5c8ece3c1d19a75e2130829c93821b74b1d193bde1129b2b08341",
    "tfallow.stats.residual_g": "c960318406a5aaf82ab1e0d837de4ff6934c8535c731b0e706d5dc71b84b1d0c",
    "tfallow.stats.allowance": "48f799348aa441ce15a7143248156c16155712ab5515d03a4acdf665fbdb51e6",
    "tfallow.common.et_ms": "6bcc40a548a0ec706087dbac6d351141bf07ce07d2f26bb6bdbebfad0cf47a73",
    "tfallow.common.close_hm": "4d9ceb5b699a15cf259ea5eb83e90e2199b0635b209f32aa8e1ca321256b0bb0",
    "tfallow.common.t4": "57b3a1db418c6ebb0a896c6ac237ef13e9d0c69efc5110b8dbeec69e7d47bb3e",
    "tfallow.common.stationary_counts": "d2a14e3a10b51ff28313455690a1b010d21645250344e755993d222253fbae38",
    "tfallow.common.stationary_idx": "60be5ce14f299d3b6fac6017d927a42375dc00c3465b3d3f13ab65aeb6767e1c",
    "tfallow.common.q": "f84e14b1c90a5615837c1d6785d17bcd3d63978fd2a12a58436412bc9740fca2",
    "tfallow.common.nw_lrv": "1ff9209c88f55ef549dedbb778ea524688ea589ae0db7b290efc5b7a51e66405",
    "tfallow.common.gate": "70ea32c5c3bdde5bae5f334dda73bdbe0070897e38564e9230868bfc70fbbd9b",
    "tflong.data.classify": "c1135aba1fa2a928bad25a20cbba3487cb05b481229f18d2707c8181327e032f",
    "tflong.data.read_daily": "b1707831481063a5981ecf7b7518c9b085d89ed079239da9042369a9fd1f8a65",
    "tflong.data.ex_div_steps": "1b49b7bbbad874c91e43f1138f988e32df041fe3800149003a3d5de5d082c8a8",
    "tflong.common.nyse_holidays": "056dea7a68b91fa5a678ae676f025db35f1d6e48fea65be4e1268b0eeabb778d",
    "tflong.common.nyse_early": "c619be2ac0b309cff89adc50cdb373421abc80634651375f262f8547447eb1ab",
    "tflong.common.nyse_day": "c1657d51db8192acf79dcd1cc37a7cf790838267105c6c5b9d92f663ee6ef036",
    "tflong.common.nyse_days": "d8574b60754876ca98cd144ee20d90d600ef8503511302ded57419d7090d17f8",
    "tfallow.later.read": "34b439ce44e2d607423fe994a675bb74cba7afd60c6a2449369026157cc25c43",
    "tfallow.common.constants": "1cfea683a9cdb802c507d987256f838e94deaf64d1b695c3b2085c6a72c810c9",
}


def _fns() -> dict:
    from ai_trader.research.tflong import common as TC
    from ai_trader.research.tflong import data as TD

    return {"tfallow.data.lake_bars": DA.lake_bars, "tfallow.data.eqk_bars": DA.eqk_bars, "tfallow.data.perp_bars": DA.perp_bars,
            "tfallow.data.PerpClock": DA.PerpClock, "tfallow.data.etf_daily": DA.etf_daily, "tfallow.data.exdiv_dates": DA.exdiv_dates,
            "tfallow.data.panel": DA.panel, "tfallow.data.usable": DA.usable, "tfallow.data.seg_rows": DA.seg_rows,
            "tfallow.stats.ols": ST.ols, "tfallow.stats.wols": ST.wols, "tfallow.stats.nw_se_slope": ST.nw_se_slope,
            "tfallow.stats.local_scale": ST.local_scale, "tfallow.stats.sim_y": ST.sim_y, "tfallow.stats.ols_rows": ST.ols_rows,
            "tfallow.stats.disc_cal": ST.disc_cal, "tfallow.stats.disc_rule": ST.disc_rule, "tfallow.stats.disc_test": ST.disc_test,
            "tfallow.stats.residual_g": ST.residual_g, "tfallow.stats.allowance": ST.allowance,
            "tfallow.common.et_ms": C.et_ms, "tfallow.common.close_hm": C.close_hm, "tfallow.common.t4": C.t4,
            "tfallow.common.stationary_counts": C.stationary_counts, "tfallow.common.stationary_idx": C.stationary_idx,
            "tfallow.common.q": C.q, "tfallow.common.nw_lrv": C.nw_lrv, "tfallow.common.gate": C.gate,
            "tflong.data.classify": TD.classify, "tflong.data.read_daily": TD.read_daily, "tflong.data.ex_div_steps": TD.ex_div_steps,
            "tflong.common.nyse_holidays": TC.nyse_holidays, "tflong.common.nyse_early": TC.nyse_early, "tflong.common.nyse_day": TC.nyse_day,
            "tflong.common.nyse_days": TC.nyse_days, "tfallow.later.read": read}


def _consts() -> str:
    keys = ("PAIR", "PERP_TO", "B_LO", "B_HI", "R2_BAR", "R2_CONTRA", "N_BOOT", "N_CAL", "SCALE_K", "BLOCK", "NW_LAG", "SEED", "L_LO", "L_HI",
            "L_READ", "L_LATEST", "L_MIN_DAYS", "CASH_HOURS", "KS", "HS")
    return json.dumps({k: getattr(C, k) for k in keys}, sort_keys=True, default=str)


def pins() -> dict[str, str]:
    out = {k: C.src_sha(f) for k, f in _fns().items()}
    out["tfallow.common.constants"] = hashlib.sha256(_consts().encode()).hexdigest()
    return out


def check_pins(allow_changed: bool) -> list[str]:
    now = pins()
    changed = sorted(k for k in set(PINS) | set(now) if PINS.get(k) != now.get(k))
    if changed and not allow_changed:
        raise SystemExit(f"TFALLOW later: pinned sources changed {changed} (use --allow-changed to read anyway and record them)")
    return changed


def read(allow_changed: bool = False, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    if now.date().isoformat() < C.L_READ:
        raise SystemExit(f"MEC-TFPERP-DISC-L refuses before {C.L_READ}")
    C.gate()
    changed = check_pins(allow_changed)
    as_of = int(now.timestamp() * 1000)
    e = DA.etf_daily(C.PAIR[0], "ext1d")
    b = DA.perp_bars(C.PAIR[1], as_of, with_eqk=False)
    last_etf = e["ds"].max()
    last_bar = C.iso(b["t"].max()) if b.height else None
    run = bool(last_etf >= C.L_LATEST and b.height and int(b["t"].max()) >= C.ms(int(C.L_LATEST[:4]), int(C.L_LATEST[5:7]), int(C.L_LATEST[8:]), 13))
    out = {"id": "MEC-TFPERP-DISC-L", "read_at": now.isoformat(), "as_of_ms": as_of, "last_etf_row": last_etf, "last_perp_bar": last_bar,
           "changed_pins": changed, "run": run}
    if not run:
        out |= {"verdict": "inconclusive", "why": "data-failed: no ETF row / perp bar at or after 2027-06-25"}
        C.save("res_later.json", out)
        return out
    P = DA.usable(DA.panel(*C.PAIR, "ext1d", C.L_LO, C.L_HI, as_of_ms=as_of, bars=b))
    r = ST.disc_test(P["x"].to_numpy(), P["g"].to_numpy(), seed=C.SEED + 700, min_days=C.L_MIN_DAYS) if P.height else {"n": 0, "verdict": "inconclusive"}
    out |= {"rows": P.height, "first": P["ds"].min() if P.height else None, "last": P["ds"].max() if P.height else None, "test": r,
            "residual": ST.residual_g(P["g"].to_numpy(), P["x"].to_numpy(), P["oc"].to_numpy()) if P.height else None, "verdict": r["verdict"]}
    C.save("res_later.json", out)
    C.log("MEC-TFPERP-DISC-L", out["verdict"], r.get("b"), r.get("r2"))
    return out


def record(reg_commit: str) -> dict:
    r = C.load("res_later.json")
    t = r.get("test") or {}
    return C.record("MEC-TFPERP-DISC-L", "clean_holdout", r["verdict"],
                    {"registered": reg_commit, "run": r["run"], "rows": r.get("rows"), "test": t, "residual": r.get("residual"),
                     "changed_pins": r["changed_pins"], "prior": C.PRIOR["MEC-TFPERP-DISC-L"], "family": "DESKAUD"},
                    note=f"MEC-TFPERP-DISC-L 2027 H1: {r['verdict']}; b {t.get('b')}, R^2 {t.get('r2')}, rows {r.get('rows')}",
                    data="data/research/tfallow/res_later.json")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "read":
        read(allow_changed="--allow-changed" in a)
    elif a and a[0] == "record":
        record(a[1])
    else:
        raise SystemExit(__doc__)
