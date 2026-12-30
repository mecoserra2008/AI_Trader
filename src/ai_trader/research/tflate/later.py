"""TFLATE 2027 later reads, frozen at the TFLATE premise commit: REP-TFGAP-L, REP-VOV-TF-L, TRT-TFCLOSE-L (IP-1) and
MEC-TFPREOPEN-L (post hoc re-test).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name tflate_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tflate.later run [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tflate.later record <registration commit>

Refuses to run before 2027-07-06 00:00 UTC, unless the TFLATE premise passed (RB-1), and when a pinned source or constant
changed since registration (--allow-changed runs anyway and records every changed pin as a deviation).

Universe: the 30 TradFi stock / ETF perps the lake carried at 1h at registration (common.LATER_UNIVERSE; SPYUSDT and the gold
tokens excluded). A refresh of data/research/eq/klines/1h (about 250 more symbols, a pending user decision) is NOT part of
these reads: reading a refreshed universe would be a new id.

W1 (predictor, 2026 H2 as stored) = bar opens [2026-07-01, 2026-12-01) from TFTRAIT's sha-pinned klines tables
(data/research/tftrait/{bars_screen,daily_screen,days_screen}.parquet; known at registration; klines = lake LAST 1h on 99.96 %
of overlapping bars, TFTRAIT premise). The lake itself holds only 10 of the 30 symbols before 2026-11-05, so a lake-only W1
would start after the 30-day burn-in in December for 20 symbols; the stored klines give the full period for all of them.
W2 (target) = bar opens [2027-01-04, 2027-06-26) from Lake.read_asof('bars', 2027-07-06 01:00 UTC), bybit LAST 1h, bar
close <= 2027-07-06 00:00 UTC, through TFTRAIT's frozen panel rule (filler runs >= 3 h removed, house sigma with the 30-day
burn-in from the lake's first bar, dead share 20 %) and tflate's ET labels (NYSE 2027-H1 calendar). If no universe symbol has
a bar opening on or after 2027-06-25 every read is recorded inconclusive with run false (data-failed).

Units: universe symbols eligible in W1 and in W2 (per-window floors as the parents: >= 15 open bars and >= 30 us_cash bars;
close reads >= 15 close bars and >= 30 ex-close us_cash bars; vov reads >= 30 full daily origins; not dead).
REP-TFGAP-L: TRT-TFGAP's statistic (mean |z| of the bar opening 09:00 ET on NYSE days; partial on [L_cash, mean ln sigma]) W1
vs W2. REP-VOV-TF-L: REP-VOV-TF's b = mean ln(RV / s24^2 + 0.01) over full daily origins (partial on [ln turnover, mean ln
s24, ln age, L_cash]) W1 vs W2. TRT-TFCLOSE-L: TRT-TFCLOSE's statistic (close bar 15:00 ET, full NYSE days; partial on
[L_cash_x, mean ln sigma, open-bar |z|]) W1 vs W2. Each: supports iff rho >= 0.3 and the symbol-bootstrap P*(rho* <= 0.1) <
0.10; contradicts iff the Fisher ub95 and the bootstrap p95 are both < 0.1; inconclusive otherwise and with fewer than 15
units. REP-VOV-TF's own rule (rho >= 0.3 and max(perm p, boot P*(<= 0)) < 0.05) is reported beside it.
MEC-TFPREOPEN-L: SESSIG's house stop (sessig.data.panel_1h on the same lake read; D = 3 sigma sqrt(4); hit within 4 bars) at
bar opens in W2 on NYSE trading days, pre = opens 06:00 .. 09:00 ET, mid = opens 10:00 .. 14:00 ET; supports iff the hit-rate
ratio pre / mid >= 3 and min(symbol-day, day cluster bootstrap 5th percentile) > 1.5; contradicts iff max(the two 95th
percentiles) < 1.5; inconclusive otherwise and with fewer than 1,000 pre origins or 15 symbols. One clean_holdout row per id.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime

import numpy as np
import polars as pl

from ai_trader.research.tflate import common as C
from ai_trader.research.tflate import data as D

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (pins(); TFLATE premise)
    "tftrait.common.filler_flags": "e4b6dde094f2caca6df3c34e291a8623775a58184164259bb3a3acca30af3e2a",
    "tftrait.common.run_removal": "eea51f19b4e93befc0574b9af5d2726c71b9d08a1b014de2718efcaff3cce871",
    "tftrait.common.rank": "570f28e02fd7a961e4379f393d780d6086c264904189478b82b55a78a7be222e",
    "tftrait.common.spearman": "1e26247b76b95b8826955b14db09646556588d3f8781098c8a65dd2793d41e57",
    "tftrait.common.resid": "f37bfa1ba85d11345c22dffd4943b436818a682feb0f9429efa12def3f8fcf1e",
    "tftrait.common.fisher": "418572588b34c5aceeeae66c5abce2ce02aacd34ef55ba5b283723792c0420db",
    "tftrait.common.boot_summary": "ce6afe56008e8b97de6fe4cd2701a1e27c1e73a0256e370da43db84f39ba8dc9",
    "tftrait.common.perm_p": "0c2b2f82754b156e6671d6cf14baad9330631f4d25162ce8bf02bfda16d23afb",
    "tftrait.common.halves_trait": "7cdcea8be573863686f9688ad8ac6e13c691a54c08c877e776360c47bd7e63f5",
    "tftrait.data.screened": "642a148545ba2b9424cd119ba972c1ad82a1de0769b994e67dbaf7a24e6dcd13",
    "tftrait.data.series": "103df37cde4280d91c869d5251c6c10685f673a538c95d8500328f3fadd39892",
    "tftrait.data.day_counts": "7f6964c0306a52552493cc97163563b2bef7c997b5a8de0f00b8eacf3b9a456e",
    "tftrait.run.gap_half": "e24aa6c5ab8970ef8f763dd620cbdd3784ceedb048378c15a3984a53583c75c2",
    "tftrait.run.cash_table": "d8558f328e0b6aced4d957e558a9b397ea44a3a0fa04a282f74ded7bf8019e86",
    "tftrait.run.vov_half": "9efb0b934af1a0a6e9b90593b4564976ef0f85e7a53f7495a9c8b7fd3e836db2",
    "tftrait.premise._dead_parts": "9678311ea7760372f6d7d338c8c7595a3af0fb6e2ca5922c1a9cc065ecfc0dff",
    "tfrisk.dchecks.house_sigma_series": "eafa88851960fd128e77109b7d301f31f6c634e7286a1259a87b4ea63cdc0b93",
    "tfrisk.dchecks.burn_days_for": "777eec9fa0fd45dffec55cd43ac70eadc5e7be82ca7418f36a6cb509f9193fc9",
    "tfrisk.dchecks.lake_bars": "530387bfafc3e34e2aafaee1216398e27a7bc5094ad2b78614516c2428f776a6",
    "sessig.data._lake": "447714c3a243581d6a347059b02dd9c29316f3773da21050c0624f8cee4aab6f",
    "sessig.data._house": "688655396653db999af864ef497341f1490a240d007d935300e459c054578427",
    "sessig.data.panel_1h": "429f7681b83682f8b0beb0e66d9d83938e57fb2f47bf3ff15fd95df7fa76cc44",
    "sessig.stats.first_passage": "d323208d136cd098371989083e4417680c2fb2e7bae787b8ef5c81c03c381c1e",
    "tflate.common.ny_parts": "69946273fa47ce774fca995bbdb82acff7b60f76f70bb921dbbe829afe895321",
    "tflate.common.nyse_day": "365d026728fc7292e6787559b53f1338974ecfd1ce576e44ac7781daa49a4462",
    "tflate.common.early_day": "b8015b7fa366aa49f3bc3c216bacb97518b835d35338f18f347e24519538b7a0",
    "tflate.common.session_of": "4d44ca07a3487dce1531d05db0433065fc6ee7c8f4fcd73a6c90cef357a68fa2",
    "tflate.common.session_codes": "14095ccf846d80815d6debc3dc1283990d45acde5dc89c73d31a9a8c51cf91ee",
    "tflate.common.hour_labels": "a2f06e9576522cd1c7be54bc597ec7e1b29e2a9afce7cc582f1ff97666eb6ce6",
    "tflate.common.trait_rule": "b8e85dbd813ac4deae079b5f96b9a6c3eb15e0b242596f30895f95d6cdecd26a",
    "tflate.common.cluster_ratio": "8f0e529c43bc43712cf45ebab922bf3bee63ef78d06de4aaeffd412d16e5a580",
    "tflate.common.gate": "7c291d5faad2c4477a1bd93e659548ba92c1fa0e34c090eb17aeb241badcb11a",
    "tflate.data.add_labels": "ffe992f5c3497a83f01b51afa0e02be68a6e2553a96452a96b66fc8427e27e91",
    "tflate.data._win": "323ab73925ab287abef402994a05db1b0185b15203fd77947885023d7a9b733a",
    "tflate.data.close_half": "b3a7a2dbf16d7c4aad64b413c45ec0d6cf03a732e78ed18fbb86984b01ac5f0f",
    "tflate.data.gap_half": "cf92b32f2aa6d880326c583ec1fe72a5ecb760ea15f99ca9a367a9b7b0b3a66d",
    "tflate.data.dead_parts": "82bb6c5f9e7c53d7fc15cf9dc54b08224875a7c71e099189423704f67a296159",
    "tflate.data.gap_win": "bad07c42ae89e067dad775c477858d75db7bdc5ebcd949e5d8e6c546cc2fb8a6",
    "tflate.data.close_win": "837037f0c37a0ffbad05f50ae155c2dd20352c6229e5229f3b536bceaededf35",
    "tflate.data.vov_win": "0fad0b729b33b6f12c29824f6c29fa6ab4ad86dc4577bf54e2067faa52589f1a",
    "tflate.data.pair": "0203e624ae5cbd8b906022d5894e2a99269f3549128100ece66c45800e3b930c",
    "tflate.data.tftrait_w1": "9f7737874680b3b454624ce1d57b30244c6cab368df292240bc1bbce10ad477b",
    "tflate.data.lake_panel": "e0802943ee74490b96bb7d3a95e3aecceac1fc444b261a495ed09ba6f2a93171",
    "tflate.data.daily_rows": "f475cba704f747bb29e37d9dd280ee5ccade8a121a88f8bdc38b97be535b8282",
    "tflate.data.launch_times": "6ee5038afe59d0a3b4bd9fb78aa545d846ff7b316cca58f5791f57d605bee682",
    "tflate.data.build_tables": "50289c7fffee2905500666dd021d21d667ddfd1ad50d4ed7d3d23ea4e3072822",
    "tflate.data.preopen_rows": "fbc843f694141fa2df0326ae0b34470aa72178ae5bfebd8493255dbbf8f72511",
    "tflate.data.preopen_test": "e161eaff58943b95c6ca1169b62c8761138111c74a463216f21c1dde6aec5000",
    "tflate.data.preopen_rule": "5b05d2bcff93f193ac652edbdb546fb9561219f561b1559bb8e4f515ec451524",
    "tflate.later.read_gap": "9289037772b7d66fd96b464a7a9f5e9459b7e69477824e06c610ea821944f476",
    "tflate.later.read_vov": "9a7cb01c62df8e26875f7830b27a941302309f8f543f6c19f7f99364db967dfb",
    "tflate.later.read_close": "ebfde2202d0283e8d78aeb4d34f474c9f2c116b8d166edf0ffded974ad8bb598",
    "tflate.later.read_preopen": "32a588e3e0b8817f081ebd932406af665ddd4dc9d602ab7cf0884c593ce56e3c",
    "tflate.later.run": "528002d3837e0cc84fedde48534005047e7dcd8d69cac46e5546ad41542457d7",
    "tflate.later._gate": "cad0d6f9b7d6d106c6e51a26ea489a008cca505f6a287172959cb32d76e02b5a",
    "tflate.later._trait": "5f5fc9a6498cfde841bf3f465f8ef4dd11b7645d702b0ddb9e7f3f1e5b8d85e7",
    "file:eq/instruments_info.csv": "d4468fad7474e3dd252fc485421b46cb94bbcaf0a2d508abba38635b416fffc2",
    "file:tftrait/bars_screen.parquet": "5345221e5d96da1fb0dbe8f6560e027ebb0b96fca6b1022ec8433886c0badeb1",
    "file:tftrait/daily_screen.parquet": "4732c81cf12095cdf8394d88a426139da58f661930c2492fa163d6931f38d29a",
    "file:tftrait/days_screen.parquet": "a92c2be191a3b065af4c3ba1b79173f5ff322c743c4a5b8c8d831abd0377f12f",
    "tflate.constants": "562a5e5ceafecfa6f99e464200bf4a01310d297dac76012c67dab404a29391be",
}


def constants() -> dict:
    from ai_trader.research.tfrisk.dchecks import burn_days_for
    from ai_trader.research.tftrait import common as TC

    k = ("HOLIDAYS", "EARLY", "SESS", "LATER_UNIVERSE", "W1", "W2", "LATER_READ", "LATER_AS_OF", "LATEST_LAST_BAR", "MIN_UNITS_L", "MIN_ORIGINS_L",
         "PREOPEN_HOURS", "MID_HOURS", "PREOPEN_K", "PREOPEN_H", "PREOPEN_RATIO", "PREOPEN_LB", "MIN_PREOPEN_ORIGINS", "MIN_PREOPEN_SYMBOLS",
         "PRE_HOURS", "OPEN_HOUR", "CLOSE_HOUR", "POST_HOUR", "MIN_OPENS", "MIN_CASH", "MIN_CLOSE", "TARGET", "LB_BAR", "CONTRA_BAR", "SEED",
         "N_BOOT", "N_PERM", "EXCLUDED")
    out = {x: (sorted(getattr(C, x)) if isinstance(getattr(C, x), frozenset) else getattr(C, x)) for x in k}
    out |= {"tftrait.FILLER_RUN": TC.FILLER_RUN, "tftrait.DEAD_SHARE": TC.DEAD_SHARE, "tftrait.FLOOR": TC.FLOOR, "burn_days_2026": burn_days_for(2026)}
    return json.loads(json.dumps(out, default=str, sort_keys=True))


def pins() -> dict:
    from ai_trader.research.sessig import data as SD
    from ai_trader.research.sessig import stats as SST
    from ai_trader.research.tfrisk import dchecks as TR
    from ai_trader.research.tftrait import common as TC
    from ai_trader.research.tftrait import data as TD
    from ai_trader.research.tftrait import premise as TP
    from ai_trader.research.tftrait import run as TRUN

    fns = {"tftrait.common.filler_flags": TC.filler_flags, "tftrait.common.run_removal": TC.run_removal, "tftrait.common.rank": TC.rank,
           "tftrait.common.spearman": TC.spearman, "tftrait.common.resid": TC.resid, "tftrait.common.fisher": TC.fisher,
           "tftrait.common.boot_summary": TC.boot_summary, "tftrait.common.perm_p": TC.perm_p, "tftrait.common.halves_trait": TC.halves_trait,
           "tftrait.data.screened": TD.screened, "tftrait.data.series": TD.series, "tftrait.data.day_counts": TD.day_counts,
           "tftrait.run.gap_half": TRUN.gap_half, "tftrait.run.cash_table": TRUN.cash_table, "tftrait.run.vov_half": TRUN.vov_half,
           "tftrait.premise._dead_parts": TP._dead_parts, "tfrisk.dchecks.house_sigma_series": TR.house_sigma_series,
           "tfrisk.dchecks.burn_days_for": TR.burn_days_for, "tfrisk.dchecks.lake_bars": TR.lake_bars,
           "sessig.data._lake": SD._lake, "sessig.data._house": SD._house, "sessig.data.panel_1h": SD.panel_1h, "sessig.stats.first_passage": SST.first_passage,
           "tflate.common.ny_parts": C.ny_parts, "tflate.common.nyse_day": C.nyse_day, "tflate.common.early_day": C.early_day,
           "tflate.common.session_of": C.session_of, "tflate.common.session_codes": C.session_codes, "tflate.common.hour_labels": C.hour_labels,
           "tflate.common.trait_rule": C.trait_rule, "tflate.common.cluster_ratio": C.cluster_ratio, "tflate.common.gate": C.gate,
           "tflate.data.add_labels": D.add_labels, "tflate.data._win": D._win, "tflate.data.close_half": D.close_half, "tflate.data.gap_half": D.gap_half,
           "tflate.data.dead_parts": D.dead_parts, "tflate.data.gap_win": D.gap_win, "tflate.data.close_win": D.close_win, "tflate.data.vov_win": D.vov_win,
           "tflate.data.pair": D.pair, "tflate.data.tftrait_w1": D.tftrait_w1,
           "tflate.data.lake_panel": D.lake_panel, "tflate.data.daily_rows": D.daily_rows, "tflate.data.launch_times": D.launch_times,
           "tflate.data.build_tables": D.build_tables, "tflate.data.preopen_rows": D.preopen_rows, "tflate.data.preopen_test": D.preopen_test,
           "tflate.data.preopen_rule": D.preopen_rule, "tflate.later.read_gap": read_gap, "tflate.later.read_vov": read_vov,
           "tflate.later.read_close": read_close, "tflate.later.read_preopen": read_preopen, "tflate.later.run": run, "tflate.later._gate": _gate,
           "tflate.later._trait": _trait}
    out = {k: C.src_sha(f) for k, f in fns.items()}
    out["file:eq/instruments_info.csv"] = C.sha_file(TC.INFO)
    for name in ("bars_screen.parquet", "daily_screen.parquet", "days_screen.parquet"):
        out[f"file:tftrait/{name}"] = C.sha_file(C.TFT_OUT / name)
    out["tflate.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out


def _gate(now: datetime, allow_changed: bool) -> dict:
    if int(now.timestamp() * 1000) < C.LATER_READ:
        raise SystemExit(f"TFLATE later reads are read on or after {C.iso(C.LATER_READ)}; now {now.isoformat()}")
    C.gate()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    if not PINS:
        changed = {"PINS": ["empty", "not frozen"]}
    if changed and not allow_changed:
        raise SystemExit(f"TFLATE later reads: pinned sources changed since registration: {sorted(changed)} (use --allow-changed)")
    return {"changed_pins": changed}


def _trait(j: pl.DataFrame, y: str, cols, seed: int) -> dict:
    def X(sfx: str) -> np.ndarray:
        return np.column_stack([j[f"{c}{sfx}"].to_numpy().astype(float) for c in cols])

    if j.height < C.MIN_UNITS_L:
        return {"n_units": j.height, "verdict": "inconclusive", "why": f"fewer than {C.MIN_UNITS_L} eligible symbols", "units": j["sym"].to_list()}
    t = C.halves_trait(j[y].to_numpy().astype(float), X(""), j[f"{y}_2"].to_numpy().astype(float), X("_2"), C.TARGET, C.CONTRA_BAR, lb_bar=C.LB_BAR, seed=seed)
    r = C.trait_rule(t)
    return {"n_units": j.height, "units": j["sym"].to_list(), "test": t, "rule": r, "verdict": r["verdict"]}


def read_gap(W1: dict, T: dict) -> dict:
    j = D.pair(D.gap_win(W1["B"], W1["days"], *C.W1), D.gap_win(T["B"], T["days"], *C.W2), C.LATER_UNIVERSE)
    return _trait(j, "g", ("L_cash", "lsig"), C.SEED + 501)


def read_vov(W1: dict, T: dict) -> dict:
    j = D.pair(D.vov_win(W1["Dd"], W1["B"], W1["days"], *C.W1, C.MIN_ORIGINS_L), D.vov_win(T["Dd"], T["B"], T["days"], *C.W2, C.MIN_ORIGINS_L), C.LATER_UNIVERSE)
    r = _trait(j, "b", ("lqv", "lsig", "lage", "L_cash"), C.SEED + 511)
    if "test" in r:
        t = r["test"]
        dec = max(t["p_perm"], t["boot"]["p_le_0"]) if t.get("p_perm") is not None else None
        r["parent_rule"] = {"decisive_p": dec, "pass": bool(dec is not None and t["rho"] >= C.TARGET and dec < 0.05)}
    return r


def read_close(W1: dict, T: dict) -> dict:
    j = D.pair(D.close_win(W1["B"], W1["days"], *C.W1), D.close_win(T["B"], T["days"], *C.W2), C.LATER_UNIVERSE)
    return _trait(j, "c", ("L_cash_x", "lsig", "g"), C.SEED + 521)


def read_preopen(universe, as_of_ms: int, end_ms: int) -> dict:
    from ai_trader.research.sessig import data as SD

    parts = []
    for s in universe:
        if s in C.EXCLUDED:
            continue
        p = SD.panel_1h(s, read_as_of=as_of_ms, end=end_ms, mark=False)
        r = D.preopen_rows(p, *C.W2)
        if r.height:
            parts.append(r)
    R = pl.concat(parts) if parts else pl.DataFrame({"sym": [], "ts": [], "et_hour": [], "ny_date": [], "pre": [], "mid": [], "y": []})
    if R.height == 0 or int(R["pre"].sum()) < C.MIN_PREOPEN_ORIGINS or R["sym"].n_unique() < C.MIN_PREOPEN_SYMBOLS:
        return {"n_pre": int(R["pre"].sum()) if R.height else 0, "symbols": int(R["sym"].n_unique()) if R.height else 0, "verdict": "inconclusive",
                "why": f"fewer than {C.MIN_PREOPEN_ORIGINS} pre-open origins or {C.MIN_PREOPEN_SYMBOLS} symbols"}
    t = D.preopen_test(R, seed=C.SEED + 531)
    r = D.preopen_rule(t)
    return {"n_pre": t["n_pre"], "symbols": t["symbols"], "test": t, "rule": r, "verdict": r["verdict"]}


def run(now: datetime | None = None, allow_changed: bool = False) -> dict:
    now = now or datetime.now(UTC)
    g = _gate(now, allow_changed)
    P = D.lake_panel(C.LATER_UNIVERSE, C.LATER_AS_OF, C.LATER_READ)
    last = max((int(d["t"].max()) for d in P.values() if d.height), default=None)
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "read_as_of": now.isoformat(timespec="seconds"), "lake_last_bar": C.iso(last),
           "symbols_in_lake": sorted(P)} | g
    if last is None or last < C.LATEST_LAST_BAR:
        for i in C.LATER_IDS:
            res[i] = {"verdict": "inconclusive", "run": False, "why": f"data-failed: the lake's last TradFi 1h bar is {C.iso(last)} (< {C.iso(C.LATEST_LAST_BAR)})"}
        C.save("res_later.json", res)
        return res
    T = D.build_tables(P, C.LATER_READ)
    W1 = D.tftrait_w1()
    res["REP-TFGAP-L"] = read_gap(W1, T) | {"run": True}
    res["REP-VOV-TF-L"] = read_vov(W1, T) | {"run": True}
    res["TRT-TFCLOSE-L"] = read_close(W1, T) | {"run": True}
    res["MEC-TFPREOPEN-L"] = read_preopen(C.LATER_UNIVERSE, C.LATER_AS_OF, C.LATER_READ) | {"run": True}
    C.save("res_later.json", res)
    return res


def record(reg_commit: str) -> list:
    r = C.load("res_later.json")
    rows = []
    for i in C.LATER_IDS:
        x = r[i]
        m = {"registered": reg_commit, "family": C.FAMILY[i], "run": x.get("run", False), "windows": {"W1": [C.iso(C.W1[0]), C.iso(C.W1[1])], "W2": [C.iso(C.W2[0]), C.iso(C.W2[1])]},
             "lake_last_bar": r.get("lake_last_bar"), "changed_pins": r.get("changed_pins"), "test": x.get("test"), "rule": x.get("rule"),
             "n_units": x.get("n_units", x.get("symbols"))}
        note = f"TFLATE {i}: {x['verdict']}" + (f" ({x.get('why')})" if x.get("why") else "")
        rows.append(C.record(i, "clean_holdout", x["verdict"], m, note=note, data="data/research/tflate/res_later.json"))
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "record":
        print(record(a[1]))
    elif a and a[0] == "pins":
        print(json.dumps(pins(), indent=1))
    else:
        print(json.dumps(C.jsonable(run(allow_changed="--allow-changed" in a)), indent=1, default=str)[:4000])
