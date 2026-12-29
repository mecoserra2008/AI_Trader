"""JANREP later reads (registered with block JANREP before any January 2027 data existed; frozen code, see frozen.py).

    G=".venv/Scripts/python.exe scripts/ops/governor.py run --mb 1000 --slots light --threads 1 --name janrep --"
    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.janrep.later <id> [--allow-changed]

ids: AUD-TFSIG-SESS-L (on or after 2027-03-02), AUD-ER-FUND-L (2027-08-01), TRT-BASISSD-L and TRT-RV4HL-L (2027-02-03).
Each read refuses before its date, unless the JANREP premise passed (RB-1), and when a pinned source changed (frozen.pins();
--allow-changed runs it anyway and records every changed pin as a deviation). One segment: clean_holdout (new data)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime

import polars as pl

from . import common as C
from . import frozen as F

PINS: dict[str, str] = {          # sha256 of the pinned sources at registration (frozen.pins(), JANREP premise)
    "tfrisk.house_sigma_series": "eafa88851960fd128e77109b7d301f31f6c634e7286a1259a87b4ea63cdc0b93",
    "tfrisk.robust_bc": "ce59b13c0f119dfbc605b984218342f7e9fc648d7809f1fab16d3ee2a0ed6165",
    "tfrisk.burn_days_for": "777eec9fa0fd45dffec55cd43ac70eadc5e7be82ca7418f36a6cb509f9193fc9",
    "tfrisk.lake_bars": "530387bfafc3e34e2aafaee1216398e27a7bc5094ad2b78614516c2428f776a6",
    "tfrisk.stats.tfsess": "b43ad98cd045ef2d98775066d8571ebd85c5c1b4ee7bcac99619796663e98e33",
    "tfrisk.stats.p_upper": "e80dd4992f356bdbc359ab6e56f9f9ff0678861f76341932c267def5989b586b",
    "tfrisk.stats.p_lower": "e44b1cd80e41930b30dd8bca7c74f96a24674cf68655b6d19884812d51a84554",
    "v1ccost.fund.funding_per_trade": "64cfd9eef613cbb8e19a87f330bb2ac1ed8d1203e2ae9965c1bee88992d99286",
    "v1ccost.fund.SymbolFunding": "d1b5eab627bb397e9b099f1751e13bb847ff35613dcaa61acb5f2142859ae13c",
    "v1ccost.fund.load_symbols": "5a7a1db4ff85eb43da19799f7e4302be83f09e547a699caab3361d51787a6b76",
    "v1ccost.er_segment_test": "94477ab47613a16e0f094eafbfa8722313aba733e25a7ed64ee9b6831dfaa4ee",
    "v1ccost.funding_r": "ac8068e7ec4c82dcafd857382158ade4e1ef2e02c2b687d920059a9970bbbc8e",
    "v1ccost.window_end": "c5752b0986524c71ac69829e03832395dc63ee21b1e8269dfc16b1361974422a",
    "v1ccost.trait_test": "5d7d04f1d8df23c5f7274111e96abe5fbd0b3f183136504a56f7eb3c1c14b27a",
    "microrep.xs_files": "eb83d848aa435f2e5fd5a183db090c375ecc4ff738626ddbbbc4512f2c6b50bb",
    "microrep.basis_values": "7cb949762eb900bcfbb4b1e8f0f95b134e365fe650277b9048d688f5302e7827",
    "microrep.xv_events": "c91e8bffa753786d55b8e1b517807c232e9732c6d50af8620d179ab4f9cae84c",
    "microrep.spearman_trait": "5702983dbc77a51a1c74a83ceddafc33d26077388c5c8c39ba3c229fca6a4eb2",
    "microrep._xv_frame": "672aecd5b6801e258a5b517dfc929a7cefa19f08d2637436e12b60ed80123593",
    "trend_sleeves.walk": "1bd8710278d69fb5030249486f6a83cfbaf5548d11718c280dd4d159a4ff4c9f",
    "trend_sleeves.symbol_signals": "a2864fcde388b528a5d7983e94d3f3ff9fee51f7dc34d9f514b6400ce0d03cd7",
    "trend_sleeves._path_from_bars": "466ac62ada206b5a1c770f5ebe6ba7e2929371fd3941589d7d3c39dd23bd8fba",
    "janrep.panel_symbol": "5cd8bf89355bf3ee4990a525a81a08be632be7415c2c90f99db15f2b98ff17ee",
    "janrep.qlike_diff": "0c41d58d2b4d7c682320169805292657f8704124a99c0540db9aedb9ecc6a764",
    "janrep.cluster_mean_test": "679225406d589854b66084e484ac25af4fb5c1c0b0b7e6c32d11f8986180c251",
    "janrep.calibration": "6a34a6e32d2343e885ae18c73059812de665ac1d64517272487cda5717b4c45d",
    "janrep.tfsig_rule": "6b7298de28704d0a587c6280b57782f63dc6fc8e1f959cd79d6512e476673056",
    "janrep.symbol_trades": "ff91a9a5318f3c59ae50e91ad1f1a077470fd752f3f27e93e4b0bf212f516e46",
    "janrep.er_priced": "5f7be014eee49a987015ba1edaf3e72e7b449457147d668be25acdc9930ff974",
    "janrep.er_test": "66b4b68070bc720a837521965bacab082b7e302baf2161b0a0eef33d55990b89",
    "janrep.basis_trait": "b8091cc7b8e2be6980f069e86762a75df4a2cf248a57b64d6739e5601d3fe2d9",
    "janrep.trait_rule": "b462b2507108203ac46ff15550877ebe084634d221999f810b336501aace24b0",
    "janrep.xv_extract_window": "26fcef3bb4c331b4f6b763f7a3b7e7002fb1b5c056b8cdc6612605cd475e4153",
    "janrep.coin_series_window": "9b8e6cd9cccb6f2acc55e0e7cf282f0fe9b253867484037d5d09bff7b18762f2",
    "janrep.window_events": "f8420bccc4c4d586c1574f23f84599ae502962fe794df9fd8cccf39b7515e6b0",
    "janrep.rv4hl_trait": "ad25ba34c22995fbb242789413b1945e2b2b77a644d1feb808d5c964f10cdfbe",
    "janrep.session_of": "4a42e4984714c750452a56865586aff8862a62c925cbb686d2638d05a022ca35",
}


def _gate(hid: str, now: datetime, allow_changed: bool) -> dict:
    if now < C.READ[hid]:
        raise SystemExit(f"{hid} is read on or after {C.READ[hid].date()}; now {now.isoformat()}")
    pr = C.load("premise.json") if (C.OUT / "premise.json").exists() else {}
    if not pr.get("all_pass"):
        raise SystemExit("RB-1: the JANREP premise output is missing or did not pass")
    want = PINS
    got = F.pins()
    changed = {k: [v, got.get(k)] for k, v in want.items() if got.get(k) != v}
    if changed and not allow_changed:
        raise SystemExit(f"{hid}: pinned sources changed since registration: {sorted(changed)} (use --allow-changed to read and record them)")
    return {"changed_pins": changed}


def tfsig_sess_l(now: datetime, allow_changed: bool = False) -> dict:
    g = _gate("AUD-TFSIG-SESS-L", now, allow_changed)
    fac = C.factors()
    lo, hi = C.ms(C.TFSIG_WIN[0]), C.ms(C.TFSIG_WIN[1])
    rd = C.ms(C.READ["AUD-TFSIG-SESS-L"])
    out = {"id": "AUD-TFSIG-SESS-L", "segment": "clean_holdout", **g, "house_sigma_live": F.house_sigma_live_report()}
    for arm, syms in (("stock_etf", fac["stock_etf_symbols"]), ("commodity", fac["commodity_symbols"])):
        p = F.tfsig_panel(syms, lo, hi, rd)
        out[arm] = F.tfsig_arm(p, fac[arm]) | {"symbols": sorted(p["symbol"].unique().to_list()) if p.height else []}
    out["verdict"] = out["stock_etf"].get("verdict", "inconclusive")
    C.save("later_tfsig_sess_l.json", out)
    return out


def er_fund_l(now: datetime, allow_changed: bool = False) -> dict:
    g = _gate("AUD-ER-FUND-L", now, allow_changed)
    lo, hi = C.ms(C.ER_WIN[0]), C.ms(C.ER_WIN[1])
    rows, opened = [], []
    for sym in F.UNIVERSE_L:
        tr, op = F.symbol_trades(sym, C.ER_AS_OF)
        rows += [t for t in tr if lo <= t["entry_ms"] < hi]
        opened += [o for o in op if lo <= o["entry_ms"] < hi]
    d = pl.DataFrame(rows)
    out = {"id": "AUD-ER-FUND-L", "segment": "clean_holdout", **g, "open_at_read_censored": len(opened)}
    if d.height == 0:
        out.update(verdict="inconclusive", n=0)
    else:
        d = d.with_columns((pl.col("entry_ms") // C.WEEK).alias("week"))
        d = F.er_priced(d, C.ER_AS_OF)
        t = F.er_test(d, seed=C.SEED + 201)
        lg = F.er_test(d.filter(pl.col("side") == 1), seed=C.SEED + 202) if d.filter(pl.col("side") == 1).height else {"n": 0}
        out.update(test=t, long_arm=lg, verdict=t["verdict"], by_spec={s: int(d.filter(pl.col("spec") == s).height) for s in ("A", "B")})
        d.write_parquet(C.guard(C.OUT / "later_er_trades.parquet"))
    C.save("later_er_fund_l.json", out)
    return out


def basissd_l(now: datetime, allow_changed: bool = False) -> dict:
    from ai_trader.research.microrep.premise import xs_files

    g = _gate("TRT-BASISSD-L", now, allow_changed)
    base = xs_files(*C.BS_BASE)
    target = xs_files(*C.BS_TARGET)
    out = {"id": "TRT-BASISSD-L", "segment": "clean_holdout", **g, **F.basis_trait(base, target)}
    C.save("later_basissd_l.json", out)
    return out


def rv4hl_l(now: datetime, allow_changed: bool = False) -> dict:
    from ai_trader.research.microrep import common as M

    g = _gate("TRT-RV4HL-L", now, allow_changed)
    t0, t1, keep = C.ms(C.XV_JAN_WARM), C.ms(C.XV_JAN[1]), C.ms(C.XV_JAN[0])
    days = ["2026-12-31"] + [f"2027-01-{d:02d}" for d in range(1, 32)] + ["2027-02-01"]
    df = F.xv_extract_window(t0, t1, days)
    ev = F.window_events(df, t0, t1, keep) if df.height else pl.DataFrame()
    res = F.rv4hl_trait(C.rv4hl_base()["pairs"], ev)
    venues = {v: float(ev.filter(pl.col("venue") == v)["Rc"].mean()) for v in M.VENUES_XV7 if ev.height and ev.filter(pl.col("venue") == v).height}
    out = {"id": "TRT-RV4HL-L", "segment": "clean_holdout", **g, **res, "minutes": df.height, "events": ev.height, "jan_closure_by_venue": venues}
    C.save("later_rv4hl_l.json", out)
    return out


RUNS = {"AUD-TFSIG-SESS-L": tfsig_sess_l, "AUD-ER-FUND-L": er_fund_l, "TRT-BASISSD-L": basissd_l, "TRT-RV4HL-L": rv4hl_l}

if __name__ == "__main__":
    hid = sys.argv[1]
    r = RUNS[hid](datetime.now(UTC), allow_changed="--allow-changed" in sys.argv[2:])
    print(json.dumps(C.I.jsonable({k: v for k, v in r.items() if k in ("id", "verdict", "test", "changed_pins")}), indent=1)[:3000])
