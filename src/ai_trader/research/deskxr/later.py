"""DESKXR IP-1 later reads (frozen at the premise commit). Each read refuses before 2027-07-08 00:00 UTC, without the premise's
all_pass, or when a pinned source changed (allow_changed records the deviations instead).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.deskxr.later mrasig|stopgap [--allow-changed]

REP-MRASIG-BN-L. REP-MRASIG-BN's statistic on Binance 1h perps, origins 2027-01-01 00:00 .. 2027-06-29 00:00 UTC (t + 24 h <=
2027-06-30 00:00): bn1h main + refresh files as on disk at the read (stresscorr.data.read_bn1h; a refresh of bn1h_refresh
through 2027-06-30 is a download and the user's decision), bars opening before 2027-07-01, READAUD's filler rule
(stresscorr.data.valid_bars), the primary coin set (vovrep.data.bn_symbols minus the six filler coins), the DESKXR builder and
modelrisk.sig.origins_1h / logmean_stat; rule = REP-MRASIG-BN's HO rule (d = +1: d B >= 0.10 and p < 0.05 supports; 90 %
interval inside (-0.10, 0.10) or a significant reversal contradicts). Data-failed (run false) if fewer than 100 coins have a
bar opening at or after 2027-06-29 23:00 UTC.

AUD-STOPGAP-XR-L. The WS16 trades (agent.trend_sleeves.symbol_signals / walk, both specs, universe L at the read, lake bars as
of the read) entered 2027-01-01 .. 2027-06-30 and closed by the read; tier from day d - 1's lake 1d turnover rank (PKTAUD's
daily_tiers rule, pktaud.common.tier_from, missing -> illiquid); mid-tier stop exits; AUD-STOPGAP-XR's era rule (share of
slip > 35 bp; exit-week cluster bootstrap 2,000, seed SEED + 90): supports iff share > 1 % and lb90 > 1 %, contradicts iff
ub95 < 1 %; fewer than 30 mid stop exits -> inconclusive. If trend_sleeves.py's sha differs from the pin the read still runs and
records the deviation.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl

from ai_trader.research.deskxr import common as C
from ai_trader.research.deskxr import data as D


def _pins_ok(allow_changed: bool) -> dict:
    from ai_trader.research.deskxr import premise as P

    pr = C.gate()
    now = P.pins()
    dev = {k: (v, now.get(k)) for k, v in pr["pins"].items() if now.get(k) != v}
    if dev and not allow_changed:
        raise SystemExit(f"DESKXR later: pinned files changed: {sorted(dev)} (use --allow-changed to record deviations)")
    return dev


def _refuse_early() -> None:
    if datetime.now(UTC) < C.L_READ:
        raise SystemExit(f"DESKXR later reads refuse before {C.L_READ.isoformat()}")


def mrasig_l(allow_changed: bool = False) -> dict:
    from ai_trader.research.modelrisk import sig as S
    from ai_trader.research.stresscorr.data import read_bn1h, valid_bars

    _refuse_early()
    dev = _pins_ok(allow_changed)
    end = C.ms(C.L_HI)
    parts, late = [], 0
    for sym in D.bn_coins(primary=True):
        raw, _ = read_bn1h(sym)
        raw = raw.filter(pl.col("ts") < end)
        if raw.height == 0:
            continue
        raw = raw.filter(pl.Series(valid_bars(raw)))
        late += int(raw["ts"].max() >= end - C.H1)
        b = raw.select(pl.from_epoch("ts", time_unit="ms").dt.replace_time_zone("UTC").alias("event_ts"),
                       pl.from_epoch(pl.col("ts") + C.H1, time_unit="ms").dt.replace_time_zone("UTC").alias("close_ts"),
                       "open", "high", "low", "close")
        do_burn = bool(int(raw["ts"].min()) > C.ms(C.BN_FILE_START))
        o = D.origins(D.frame_from_bars(b, do_burn), sym)
        parts.append(o.filter((pl.col("t") >= C.L_LO) & (pl.col("t") <= C.L_HI - timedelta(days=2))).select("symbol", "t", "hour", "y_rb"))
    res = {"coins_reaching_end": late, "deviations": dev}
    if late < 100:
        return res | {"run": False, "verdict": "inconclusive", "why": "bn1h not refreshed through 2027-06-30 (fewer than 100 coins reach the end)"}
    p = pl.concat(parts)
    st = S.logmean_stat(p, "y_rb")
    from ai_trader.research.deskxr.run import bias_rule

    r = bias_rule(st, "HO")
    v = "supports" if r["pass"] else ("contradicts" if r["fail"] else "inconclusive")
    return res | {"run": True, "verdict": v} | {k: vv for k, vv in st.items() if k != "boot"} | r


def _daily_tiers(as_of: datetime) -> pl.DataFrame:
    from ai_trader.storage.lake import Lake

    b = Lake().read_asof("bars", as_of, filters={"venue": "bybit", "price_type": "last", "freq": "1d"}).select("symbol", "event_ts", "turnover")
    b = b.with_columns((pl.col("event_ts").dt.epoch("ms") // C.DAY).alias("d0")).unique(["symbol", "d0"], keep="last")
    b = b.with_columns(pl.col("turnover").rank("ordinal", descending=True).over("d0").alias("rank"), (pl.col("d0") + 1).alias("day"))
    return b.select("symbol", "day", "rank", "turnover")


def stopgap_l(allow_changed: bool = False, as_of: datetime | None = None) -> dict:
    from ai_trader.agent import trend_sleeves as TS
    from ai_trader.research.pktaud import common as PC

    _refuse_early()
    dev = _pins_ok(allow_changed)
    as_of = as_of or datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    rows = []
    for sym in TS.UNIVERSE_L:
        sg = TS.symbol_signals(sym, as_of)
        if not sg.warm:
            continue
        pth = TS._path_from_bars(TS._lake().bars(sym, "1h", as_of))
        for name, spec in TS.SLEEVES.items():
            w = TS.walk(sg.close_ms, sg.close, sg.s[spec.signal], sg.sigma4, pth, start_ms=None, peg=None)
            for tr in w["trades"]:
                if C.ms(C.L_LO) <= int(tr["entry_ms"]) < C.ms(C.L_HI):
                    rows.append({"symbol": sym, "spec": spec.spec, "side": int(tr["side"]), "entry_ms": int(tr["entry_ms"]), "exit_ms": int(tr["exit_ms"]),
                                 "stop": float(tr["stop"]), "exit": float(tr["exit"]), "why": tr["why"], "gap": bool(tr["gap"])})
        TS._SIG.clear()
        TS._PATH.clear()
    res = {"as_of": as_of.isoformat(), "deviations": dev, "trades": len(rows)}
    if not rows:
        return res | {"run": True, "verdict": "inconclusive", "why": "no trades"}
    d = pl.DataFrame(rows).with_columns((pl.col("entry_ms") // C.DAY).alias("day"))
    d = d.join(_daily_tiers(as_of), on=["symbol", "day"], how="left")
    tier = [PC.tier_from(r, t) for r, t in zip(d["rank"].to_list(), d["turnover"].to_list(), strict=True)]
    d = d.with_columns(pl.Series("tier", tier, dtype=pl.String).fill_null("illiquid"))
    s = d.filter((pl.col("why") == "stop") & (pl.col("tier") == "mid"))
    res["mid_stop_exits"] = s.height
    if s.height < 30:
        return res | {"run": True, "verdict": "inconclusive", "why": "fewer than 30 mid stop exits"}
    slip = C.gap_slip_bp(s["side"].to_numpy(), s["stop"].to_numpy(), s["exit"].to_numpy())
    r = C.share_rule((slip > C.TIER_THR["mid"]).astype(float), (s["exit_ms"] // C.WEEK).to_numpy(), seed=C.SEED + 90)
    v = "supports" if r["pass"] else ("contradicts" if r["fail"] else "inconclusive")
    return res | {"run": True, "verdict": v} | r | {"gap_slip_q": {q: float(np.quantile(slip[slip > 0], q)) for q in (0.5, 0.9, 0.99)} if (slip > 0).any() else None}


if __name__ == "__main__":
    allow = "--allow-changed" in sys.argv
    which = [a for a in sys.argv[1:] if not a.startswith("--")]
    for w in which:
        out = mrasig_l(allow) if w == "mrasig" else stopgap_l(allow)
        C.save(f"later_{w}.json", out)
        print(w, out.get("verdict"), out.get("run"))
