"""TFLATE2 2027 later reads (registered before any 2027 bar; frozen at the TFLATE2 premise commit): AUD-SIG-TFSESS-L and
TRT-TFPREMKT-L.

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name tflate2_l --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.tflate2.later run [--allow-changed]
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.tflate2.later record <registration commit>

Universe: the 30 TradFi stock / ETF perps the lake carried at 1h on 2026-12-30 (tflate.common.LATER_UNIVERSE; SPYUSDT and the
gold tokens excluded). Target window W2 = bar opens [2027-01-04, 2027-06-26) (tflate.common.W2); data: Lake.read_asof('bars',
2027-07-06 01:00 UTC), bybit LAST 1h, bar close <= 2027-07-06 00:00 UTC. Refuses before 2027-07-06 00:00 UTC, without the
TFLATE2 premise's all_pass (RB-1), or when a pinned source changed (--allow-changed reads anyway and records the deviations).
Data-failed (both ids inconclusive, run false) if no universe symbol has a bar opening on or after 2027-06-25.

AUD-SIG-TFSESS-L (TFRISK's AUD-SIG-TFSESS statistic in 2027 H1): per symbol, sessig.data.panel_1h (r = ln(C / O) of the LAST 1h
bar, sigma = the house 1h sigma known at the bar open: robust_bc on the symbol's full lake history, burn-in as market_frame);
cash bars = tflate.common.session_of(bar open + 30 min) == 'us_cash' (bar midpoint; NYSE 2027 H1 closures and early closes);
L = ln(sum r^2 / sum sigma^2) pooled over the universe's cash bars in W2 by tfrisk.stats.tfsess with symbol-day clusters
(symbol + UTC day; B 2,000, its seed); tfrisk.stats.tfsess_rule(h0 = ln 1.5, target = ln 1.5, 'up') for lb95 / ub95 / p.
Supports iff lb95 > ln 1.5, L >= ln 1.5 and p < 0.05; contradicts iff ub95 < ln 1.25; inconclusive otherwise and with fewer
than 15 symbols carrying cash bars. REPORTED: per-symbol L, the weekend / extended / closed_weekday classes, the 2026 HO
parent value on the same universe (premise), the live sigma spec.

TRT-TFPREMKT-L (TRT-TFPREMKT's statistic, W1 -> W2): p = mean |z| of the valid pre-market bars (opening 06:00, 07:00, 08:00 ET
on NYSE days) per symbol, residualised within each window on [1, L_cash, mean ln sigma, g] (g = the window's mean |z| of the
bar opening 09:00 ET); W1 = bar opens [2026-07-01, 2026-12-01) from TFTRAIT's sha-pinned klines tables (tflate.data.tftrait_w1),
W2 from the lake through TFTRAIT's frozen panel rule (tflate.data.lake_panel / build_tables). Eligible per window: >= 30
pre-market bars, >= 15 open bars, >= 30 us_cash bars, not dead (tflate.data.dead_parts). Partial Spearman of the W1 / W2
residuals (tftrait.common.halves_trait, k = 3, target 0.3, lb bar 0.1, seed 20261537); supports iff rho >= 0.3 and the
symbol-bootstrap P*(rho* <= 0.1) < 0.10 (tflate.common.trait_rule); contradicts iff the Fisher ub95 and the bootstrap p95 are
both < 0.1; inconclusive otherwise and with fewer than 15 units. REPORTED: TRT-TFGAP's two controls only; each pre-market hour.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from ai_trader.research.tflate import common as TFC
from ai_trader.research.tflate import data as TFD
from ai_trader.research.wkcarry import common as WC

OUT = WC.ROOT / "data" / "research" / "tflate2"
CAP = OUT / "append"
PROGRAMME = "TFLATE2"
VERSION = "tflate2.v1"
SEED = 20261537
CASH_BAR = math.log(1.5)
CONTRA_CASH = math.log(1.25)
MIN_SYMBOLS = 15
MIN_PRE = 30                                   # = tflate.common.MIN_PRE
PREMKT_CONTROLS = ("L_cash", "lsig", "g")      # = tflate.run.PREMKT_CONTROLS
IDS = ("D-TFLATE2-0", "AUD-SIG-TFSESS-L", "TRT-TFPREMKT-L")
LATER_IDS = ("AUD-SIG-TFSESS-L", "TRT-TFPREMKT-L")
FAMILY = {"D-TFLATE2-0": "data_quality", "AUD-SIG-TFSESS-L": "DESKAUD", "TRT-TFPREMKT-L": "TRAIT"}
PRIOR = {"AUD-SIG-TFSESS-L": 0.300, "TRT-TFPREMKT-L": 0.150}
PINS: dict[str, str] = {          # sha256 of the pinned sources and constants at registration (pins(); premise step f)
    "sessig.data.panel_1h": "429f7681b83682f8b0beb0e66d9d83938e57fb2f47bf3ff15fd95df7fa76cc44",
    "sessig.data._lake": "447714c3a243581d6a347059b02dd9c29316f3773da21050c0624f8cee4aab6f",
    "sessig.data._house": "688655396653db999af864ef497341f1490a240d007d935300e459c054578427",
    "tfrisk.stats.tfsess": "b43ad98cd045ef2d98775066d8571ebd85c5c1b4ee7bcac99619796663e98e33",
    "tfrisk.stats.tfsess_rule": "be6fe1aec3ea39f9278a8868e1b726662919ae5108210155b4f0993cae7c9bf4",
    "tfrisk.stats.p_upper": "e80dd4992f356bdbc359ab6e56f9f9ff0678861f76341932c267def5989b586b",
    "tfrisk.stats.log_ratio": "d5ff8dad760175d35aaaab9c313721212353634ef0c15fe1eb8a48ba5915f3b7",
    "tfrisk.dchecks.house_sigma_series": "eafa88851960fd128e77109b7d301f31f6c634e7286a1259a87b4ea63cdc0b93",
    "tfrisk.dchecks.robust_bc": "ce59b13c0f119dfbc605b984218342f7e9fc648d7809f1fab16d3ee2a0ed6165",
    "tfrisk.dchecks.lake_bars": "530387bfafc3e34e2aafaee1216398e27a7bc5094ad2b78614516c2428f776a6",
    "tfrisk.dchecks.burn_days_for": "777eec9fa0fd45dffec55cd43ac70eadc5e7be82ca7418f36a6cb509f9193fc9",
    "tflate.common.session_of": "4d44ca07a3487dce1531d05db0433065fc6ee7c8f4fcd73a6c90cef357a68fa2",
    "tflate.common.ny_parts": "69946273fa47ce774fca995bbdb82acff7b60f76f70bb921dbbe829afe895321",
    "tflate.common.nyse_day": "365d026728fc7292e6787559b53f1338974ecfd1ce576e44ac7781daa49a4462",
    "tflate.common.early_day": "b8015b7fa366aa49f3bc3c216bacb97518b835d35338f18f347e24519538b7a0",
    "tflate.common.session_codes": "14095ccf846d80815d6debc3dc1283990d45acde5dc89c73d31a9a8c51cf91ee",
    "tflate.common.hour_labels": "a2f06e9576522cd1c7be54bc597ec7e1b29e2a9afce7cc582f1ff97666eb6ce6",
    "tflate.common.trait_rule": "b8e85dbd813ac4deae079b5f96b9a6c3eb15e0b242596f30895f95d6cdecd26a",
    "tflate.data.premkt_half": "c2caee26116594044fa2ab59ba499f25aae059b543733b8cc8d71abb227dcc07",
    "tflate.data.gap_half": "cf92b32f2aa6d880326c583ec1fe72a5ecb760ea15f99ca9a367a9b7b0b3a66d",
    "tflate.data._win": "323ab73925ab287abef402994a05db1b0185b15203fd77947885023d7a9b733a",
    "tflate.data.dead_parts": "82bb6c5f9e7c53d7fc15cf9dc54b08224875a7c71e099189423704f67a296159",
    "tflate.data.pair": "0203e624ae5cbd8b906022d5894e2a99269f3549128100ece66c45800e3b930c",
    "tflate.data.tftrait_w1": "9f7737874680b3b454624ce1d57b30244c6cab368df292240bc1bbce10ad477b",
    "tflate.data.add_labels": "ffe992f5c3497a83f01b51afa0e02be68a6e2553a96452a96b66fc8427e27e91",
    "tflate.data.lake_panel": "e0802943ee74490b96bb7d3a95e3aecceac1fc444b261a495ed09ba6f2a93171",
    "tflate.data.build_tables": "50289c7fffee2905500666dd021d21d667ddfd1ad50d4ed7d3d23ea4e3072822",
    "tflate.data.daily_rows": "f475cba704f747bb29e37d9dd280ee5ccade8a121a88f8bdc38b97be535b8282",
    "tflate.data.launch_times": "6ee5038afe59d0a3b4bd9fb78aa545d846ff7b316cca58f5791f57d605bee682",
    "tflate.later.PINS": "b28e6d58dbe60f239c5cc7ab6b62cbb7e60fae58092cacb54e1345ced8b25006",
    "tftrait.common.halves_trait": "7cdcea8be573863686f9688ad8ac6e13c691a54c08c877e776360c47bd7e63f5",
    "tftrait.common.resid": "f37bfa1ba85d11345c22dffd4943b436818a682feb0f9429efa12def3f8fcf1e",
    "tftrait.common.spearman": "1e26247b76b95b8826955b14db09646556588d3f8781098c8a65dd2793d41e57",
    "tftrait.common.fisher": "418572588b34c5aceeeae66c5abce2ce02aacd34ef55ba5b283723792c0420db",
    "tftrait.common.boot_summary": "ce6afe56008e8b97de6fe4cd2701a1e27c1e73a0256e370da43db84f39ba8dc9",
    "tftrait.common.perm_p": "0c2b2f82754b156e6671d6cf14baad9330631f4d25162ce8bf02bfda16d23afb",
    "tflate2.later.cash_panel": "32dfb36e430766fa1e2b3604ed058f46fbf9234eee2c4935f05ecea804675c0c",
    "tflate2.later.read_tfsess": "b6bdfcd986cace230bd9077687d3619009004e68a7266b862a74caee3d078706",
    "tflate2.later.premkt_win": "cf4fa4efcf6255b972d934fde5aee6867a627c00a85b876d78c70fbe29519cda",
    "tflate2.later.read_premkt": "ad78e0a6d74045953f491fb1abb3fcdaf60ebdb56ffa9124b52cd5a139a6430f",
    "tflate2.later.run": "c2f0a22b2d8d0314672218482182c84159fb378dbc1c4233a8db0804e49358dd",
    "tflate2.later._gate": "9fc0308cd58c9f550681e6f3e4f35ef83fc1a21cee77d46c68cfbc4a333afd2d",
    "file:eq/instruments_info.csv": "d4468fad7474e3dd252fc485421b46cb94bbcaf0a2d508abba38635b416fffc2",
    "file:tftrait/bars_screen.parquet": "5345221e5d96da1fb0dbe8f6560e027ebb0b96fca6b1022ec8433886c0badeb1",
    "file:tftrait/daily_screen.parquet": "4732c81cf12095cdf8394d88a426139da58f661930c2492fa163d6931f38d29a",
    "file:tftrait/days_screen.parquet": "a92c2be191a3b065af4c3ba1b79173f5ff322c743c4a5b8c8d831abd0377f12f",
    "tflate2.constants": "4541ad93ec4d5299e9aeb33d0c4726ae96daa82d4f907f6134cf4d55e7a0631b",
}


def save(name: str, obj) -> Path:
    p = WC.guard(OUT / name)
    p.write_text(json.dumps(WC.jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def gate() -> dict:
    p = OUT / "premise.json"
    if not p.is_file():
        raise SystemExit("TFLATE2: premise.json missing (run the premise step D-TFLATE2-P first; RB-1)")
    pr = json.loads(p.read_text(encoding="utf-8"))
    if not pr.get("all_pass"):
        raise SystemExit(f"TFLATE2: premise checks did not pass (RB-1): {[k for k, v in pr.get('checks', {}).items() if not v]}")
    return pr


def constants() -> dict:
    k = {"CASH_BAR": CASH_BAR, "CONTRA_CASH": CONTRA_CASH, "MIN_SYMBOLS": MIN_SYMBOLS, "MIN_PRE": MIN_PRE, "SEED": SEED,
         "PREMKT_CONTROLS": list(PREMKT_CONTROLS), "LATER_UNIVERSE": list(TFC.LATER_UNIVERSE), "W1": list(TFC.W1), "W2": list(TFC.W2),
         "LATER_READ": TFC.LATER_READ, "LATER_AS_OF": TFC.LATER_AS_OF, "LATEST_LAST_BAR": TFC.LATEST_LAST_BAR, "HOLIDAYS": sorted(TFC.HOLIDAYS),
         "EARLY": sorted(TFC.EARLY), "PRE_HOURS": list(TFC.PRE_HOURS), "OPEN_HOUR": TFC.OPEN_HOUR, "MIN_OPENS": TFC.MIN_OPENS,
         "MIN_CASH": TFC.MIN_CASH, "TARGET": TFC.TARGET, "LB_BAR": TFC.LB_BAR, "CONTRA_BAR": TFC.CONTRA_BAR, "EXCLUDED": sorted(TFC.EXCLUDED)}
    return json.loads(json.dumps(k, sort_keys=True))


def pins() -> dict:
    from ai_trader.research.sessig import data as SD
    from ai_trader.research.tflate import later as TFL
    from ai_trader.research.tfrisk import dchecks as TR
    from ai_trader.research.tfrisk import stats as TS
    from ai_trader.research.tftrait import common as TC

    fns = {"sessig.data.panel_1h": SD.panel_1h, "sessig.data._lake": SD._lake, "sessig.data._house": SD._house,
           "tfrisk.stats.tfsess": TS.tfsess, "tfrisk.stats.tfsess_rule": TS.tfsess_rule, "tfrisk.stats.p_upper": TS.p_upper,
           "tfrisk.stats.log_ratio": TS.log_ratio, "tfrisk.dchecks.house_sigma_series": TR.house_sigma_series,
           "tfrisk.dchecks.robust_bc": TR.robust_bc, "tfrisk.dchecks.lake_bars": TR.lake_bars, "tfrisk.dchecks.burn_days_for": TR.burn_days_for,
           "tflate.common.session_of": TFC.session_of, "tflate.common.ny_parts": TFC.ny_parts, "tflate.common.nyse_day": TFC.nyse_day,
           "tflate.common.early_day": TFC.early_day, "tflate.common.session_codes": TFC.session_codes, "tflate.common.hour_labels": TFC.hour_labels,
           "tflate.common.trait_rule": TFC.trait_rule, "tflate.data.premkt_half": TFD.premkt_half, "tflate.data.gap_half": TFD.gap_half,
           "tflate.data._win": TFD._win, "tflate.data.dead_parts": TFD.dead_parts, "tflate.data.pair": TFD.pair, "tflate.data.tftrait_w1": TFD.tftrait_w1,
           "tflate.data.add_labels": TFD.add_labels, "tflate.data.lake_panel": TFD.lake_panel, "tflate.data.build_tables": TFD.build_tables,
           "tflate.data.daily_rows": TFD.daily_rows, "tflate.data.launch_times": TFD.launch_times, "tflate.later.PINS": None,
           "tftrait.common.halves_trait": TC.halves_trait, "tftrait.common.resid": TC.resid, "tftrait.common.spearman": TC.spearman,
           "tftrait.common.fisher": TC.fisher, "tftrait.common.boot_summary": TC.boot_summary, "tftrait.common.perm_p": TC.perm_p,
           "tflate2.later.cash_panel": cash_panel, "tflate2.later.read_tfsess": read_tfsess, "tflate2.later.premkt_win": premkt_win,
           "tflate2.later.read_premkt": read_premkt, "tflate2.later.run": run, "tflate2.later._gate": _gate}
    out = {}
    for k, f in fns.items():
        if f is None:
            out[k] = hashlib.sha256(json.dumps(TFL.PINS, sort_keys=True).encode()).hexdigest()
        else:
            out[k] = WC.src_sha(f)
    out["file:eq/instruments_info.csv"] = WC.sha_file(TC.INFO)
    for name in ("bars_screen.parquet", "daily_screen.parquet", "days_screen.parquet"):
        out[f"file:tftrait/{name}"] = WC.sha_file(TFC.TFT_OUT / name)
    out["tflate2.constants"] = hashlib.sha256(json.dumps(constants(), sort_keys=True).encode()).hexdigest()
    return out


def _gate(now: datetime, allow_changed: bool) -> dict:
    if int(now.timestamp() * 1000) < TFC.LATER_READ:
        raise SystemExit(f"TFLATE2 later reads are read on or after {TFC.iso(TFC.LATER_READ)}; now {now.isoformat()}")
    gate()
    got = pins()
    changed = {k: [v, got.get(k)] for k, v in PINS.items() if got.get(k) != v}
    if not PINS:
        changed = {"PINS": ["empty", "not frozen"]}
    if changed and not allow_changed:
        raise SystemExit(f"TFLATE2 later reads: pinned sources changed since registration: {sorted(changed)} (use --allow-changed)")
    return {"changed_pins": changed}


# ============================================================================ AUD-SIG-TFSESS-L
def cash_panel(universe, as_of_ms: int, end_ms: int, lo: int, hi: int) -> pl.DataFrame:
    """Per bar of the universe with bar open in [lo, hi): symbol, ts, r, sig, session (tflate's 2026-27 calendar at the bar
    midpoint), cluster symbol_day."""
    from ai_trader.research.sessig import data as SD

    parts = []
    for s in universe:
        if s in TFC.EXCLUDED:
            continue
        p = SD.panel_1h(s, read_as_of=as_of_ms, end=end_ms, mark=False)
        if p.height == 0:
            continue
        p = p.filter((pl.col("ts") >= lo) & (pl.col("ts") < hi))
        if p.height == 0:
            continue
        t = p["ts"].to_numpy().astype(np.int64)
        parts.append(pl.DataFrame({"symbol": p["symbol"], "ts": t, "r": np.log(p["close"].to_numpy() / p["open"].to_numpy()),
                                   "sig": p["sig"].to_numpy(), "session": TFC.session_of(t + 30 * 60_000).astype(str),
                                   "cl": [f"{s}_{d}" for d in (t // 86_400_000)]}))
    return pl.concat(parts) if parts else pl.DataFrame({"symbol": [], "ts": [], "r": [], "sig": [], "session": [], "cl": []})


def tfsess_rule(P: pl.DataFrame, n_boot: int | None = None, seed: int | None = None) -> dict:
    from ai_trader.research.tfrisk import stats as TS

    b = P.filter((pl.col("session") == "us_cash") & pl.col("sig").is_finite() & pl.col("r").is_finite())
    kw = {k: v for k, v in (("n_boot", n_boot), ("seed", seed)) if v is not None}
    r = TS.tfsess(b["r"].to_numpy(), b["sig"].to_numpy(), b["cl"].to_numpy(), **kw)
    rule = TS.tfsess_rule(r, CASH_BAR, CASH_BAR, "up")
    syms = int(b["symbol"].n_unique()) if b.height else 0
    ok = bool(rule.get("L") is not None and rule["lb95"] is not None and rule["lb95"] > CASH_BAR and rule["L"] >= CASH_BAR and rule["p"] < 0.05)
    contra = bool(rule.get("ub95") is not None and rule["ub95"] < CONTRA_CASH)
    v = "inconclusive" if syms < MIN_SYMBOLS else ("supports" if ok else "contradicts" if contra else "inconclusive")
    return rule | {"symbols": syms, "pass_": ok, "contra": contra, "verdict": v}


def read_tfsess(as_of_ms: int, end_ms: int) -> dict:
    from ai_trader.research.tfrisk import stats as TS

    P = cash_panel(TFC.LATER_UNIVERSE, as_of_ms, end_ms, *TFC.W2)
    out = tfsess_rule(P)
    arms = {}
    for name in ("extended", "closed_weekday", "weekend"):
        b = P.filter((pl.col("session") == name) & pl.col("sig").is_finite())
        r = TS.tfsess(b["r"].to_numpy(), b["sig"].to_numpy(), b["cl"].to_numpy(), n_boot=200)
        arms[name] = {"L": r["L"], "n": r["n"]}
    c = P.filter((pl.col("session") == "us_cash") & pl.col("sig").is_finite())
    arms["per_symbol"] = {s: {"L": TS.log_ratio(g["r"].to_numpy(), g["sig"].to_numpy()), "n": g.height} for (s,), g in c.group_by("symbol")}
    return out | {"arms": arms}


# ============================================================================ TRT-TFPREMKT-L
def premkt_win(B: pl.DataFrame, days: pl.DataFrame, lo: int, hi: int) -> pl.DataFrame:
    """TRT-TFPREMKT's per-symbol quantities in one window, eligible (>= 30 pre-market bars, >= 15 open bars, >= 30 us_cash
    bars, not dead): tflate.data.gap_half joined with tflate.data.premkt_half."""
    g = TFD.gap_half(B, lo, hi).join(TFD.premkt_half(B, lo, hi), on="sym")
    g = g.filter((pl.col("n_pre") >= MIN_PRE) & (pl.col("n_open") >= TFC.MIN_OPENS) & (pl.col("n_cash") >= TFC.MIN_CASH))
    return g.filter(~pl.col("sym").is_in(sorted(TFD.dead_parts(days, lo, hi))))


def _trait(j: pl.DataFrame, y: str, cols, seed: int, reps: int | None = None, n_perm: int | None = None) -> dict:
    def X(sfx: str) -> np.ndarray:
        return np.column_stack([j[f"{c}{sfx}"].to_numpy().astype(float) for c in cols])

    if j.height < MIN_SYMBOLS:
        return {"n_units": j.height, "verdict": "inconclusive", "why": f"fewer than {MIN_SYMBOLS} eligible symbols", "units": j["sym"].to_list()}
    kw = {k: v for k, v in (("reps", reps), ("n_perm", n_perm)) if v is not None}
    t = TFC.halves_trait(j[y].to_numpy().astype(float), X(""), j[f"{y}_2"].to_numpy().astype(float), X("_2"), TFC.TARGET, TFC.CONTRA_BAR,
                         lb_bar=TFC.LB_BAR, seed=seed, **kw)
    r = TFC.trait_rule(t)
    return {"n_units": j.height, "units": j["sym"].to_list(), "test": t, "rule": r, "verdict": r["verdict"]}


def read_premkt(W1: dict, T: dict) -> dict:
    j = TFD.pair(premkt_win(W1["B"], W1["days"], *TFC.W1), premkt_win(T["B"], T["days"], *TFC.W2), TFC.LATER_UNIVERSE)
    res = _trait(j, "p", PREMKT_CONTROLS, SEED)
    if j.height >= MIN_SYMBOLS:
        res["arms"] = {"tfgap_controls_only": _trait(j, "p", ("L_cash", "lsig"), SEED + 1)}
        for hr in TFC.PRE_HOURS:
            jj = j.filter((pl.col(f"n{hr}") >= 10) & (pl.col(f"n{hr}_2") >= 10))
            if jj.height >= MIN_SYMBOLS:
                res["arms"][f"hour_{hr:02d}"] = _trait(jj, f"p{hr}", PREMKT_CONTROLS, SEED + 2 + hr)
    return res


def run(now: datetime | None = None, allow_changed: bool = False) -> dict:
    now = now or datetime.now(UTC)
    g = _gate(now, allow_changed)
    P = TFD.lake_panel(TFC.LATER_UNIVERSE, TFC.LATER_AS_OF, TFC.LATER_READ)
    last = max((int(d["t"].max()) for d in P.values() if d.height), default=None)
    res = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "read_as_of": now.isoformat(timespec="seconds"), "lake_last_bar": TFC.iso(last)} | g
    if last is None or last < TFC.LATEST_LAST_BAR:
        for i in LATER_IDS:
            res[i] = {"verdict": "inconclusive", "run": False, "why": f"data-failed: the lake's last TradFi 1h bar is {TFC.iso(last)}"}
        save("res_later.json", res)
        return res
    res["AUD-SIG-TFSESS-L"] = read_tfsess(TFC.LATER_AS_OF, TFC.LATER_READ) | {"run": True}
    T = TFD.build_tables(P, TFC.LATER_READ)
    res["TRT-TFPREMKT-L"] = read_premkt(TFD.tftrait_w1(), T) | {"run": True}
    save("res_later.json", res)
    return res


def record(reg_commit: str) -> list:
    r = load("res_later.json")
    rows = []
    for i in LATER_IDS:
        x = r[i]
        m = {"registered": reg_commit, "family": FAMILY[i], "run": x.get("run", False), "W2": [TFC.iso(TFC.W2[0]), TFC.iso(TFC.W2[1])],
             "lake_last_bar": r.get("lake_last_bar"), "changed_pins": r.get("changed_pins")} | {k: v for k, v in x.items() if k not in ("verdict",)}
        note = f"TFLATE2 {i}: {x['verdict']}" + (f" ({x.get('why')})" if x.get("why") else "")
        rows.append(WC.record(i, "clean_holdout", x["verdict"], m, note=note, data="data/research/tflate2/res_later.json", programme=PROGRAMME,
                              version=VERSION, cap=CAP))
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "record":
        print(record(a[1]))
    elif a and a[0] == "pins":
        print(json.dumps(pins(), indent=1))
    else:
        print(json.dumps(WC.jsonable(run(allow_changed="--allow-changed" in a)), indent=1, default=str)[:4000])
