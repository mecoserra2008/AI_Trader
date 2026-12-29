"""LIQGATE IP-1 later reads with frozen code (registered with the block, before any LIQGATE outcome). Each read runs once,
refuses before its read date, and re-uses the frozen statistics with new windows:

  H-REP-WS05-10-NP-L   Part C = 2027-01-01 .. 02-28 (events by episode end), non-pool coins, read on or after 2027-03-08.
  H-AUD-D3LIQ-DECAY-L  Part C = 2027-01-01 .. 01-31 on the gate cache, (0, 60] bucket, read 2027-02-08 .. 2027-03-31
                       (the cache keeps 90 days).
  H-TRT-LQBURST-L      Part A = 2026-12-01 .. 12-31 against Part C = 2027-01-01 .. 02-28, read on or after 2027-03-08.
  H-TRT-LQELAST-L      the same windows, read on or after 2027-03-08.
  H-REP-WS05-10-NP-BTC2-L  (post hoc re-specification, registered after the LIQGATE results) Part C as -NP-L, BTC-split
                       cells with the pseudo-count centred on the coin-part rate (posthoc.symbol_events_alt); read
                       2027-03-08 .. 2027-03-31 (the gate cache holds BTC's proxy state for 90 days).

Data are rebuilt into data/research/liqgate/later/<id>/ from the lake (liquidations from 2026-11-08, flow_1m, OI, bars) with
AS_OF = the end of Part C. The coverage rule, the detector, the jump definition and every test are unchanged.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.liqgate.later <id>
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime

from . import common as C

READS = {
    "H-REP-WS05-10-NP-L": {"read_on": C.ms(2027, 3, 8), "as_of": C.ms(2027, 3, 1), "parts": {"C": (C.ms(2027, 1, 1), C.ms(2027, 3, 1))}},
    "H-AUD-D3LIQ-DECAY-L": {"read_on": C.ms(2027, 2, 8), "read_before": C.ms(2027, 4, 1), "as_of": C.ms(2027, 2, 1),
                            "parts": {"C": (C.ms(2027, 1, 1), C.ms(2027, 2, 1))}},
    "H-TRT-LQBURST-L": {"read_on": C.ms(2027, 3, 8), "as_of": C.ms(2027, 3, 1),
                        "parts": {"A": (C.ms(2026, 12, 1), C.ms(2027, 1, 1)), "B": (C.ms(2027, 1, 1), C.ms(2027, 3, 1))}},
    "H-TRT-LQELAST-L": {"read_on": C.ms(2027, 3, 8), "as_of": C.ms(2027, 3, 1),
                        "parts": {"A": (C.ms(2026, 12, 1), C.ms(2027, 1, 1)), "B": (C.ms(2027, 1, 1), C.ms(2027, 3, 1))}},
    "H-REP-WS05-10-NP-BTC2-L": {"read_on": C.ms(2027, 3, 8), "read_before": C.ms(2027, 4, 1), "as_of": C.ms(2027, 3, 1),
                                "parts": {"C": (C.ms(2027, 1, 1), C.ms(2027, 3, 1))}},
}


def _setup(hid: str, now_ms: int | None = None) -> dict:
    r = READS[hid]
    t = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
    if t < r["read_on"]:
        raise SystemExit(f"{hid}: refuses to read before {C.iso(r['read_on'])}")
    if r.get("read_before") and t >= r["read_before"]:
        raise SystemExit(f"{hid}: the read window closed at {C.iso(r['read_before'])} (gate cache retention)")
    C.AS_OF = r["as_of"]
    C.PARTS = dict(r["parts"])
    C.OUT = C.OUT / "later" / hid
    C.CAP = C.OUT / "append"
    return r


def read(hid: str) -> dict:
    from . import data as D
    from . import np_, traits

    r = _setup(hid)
    D.build_liq()
    D.build_slim()
    D.build_clusters()
    if hid == "H-REP-WS05-10-NP-L":
        from ai_trader.live import gates as G
        import polars as pl

        syms = sorted(D.clusters()["symbol"].unique().to_list())
        ev, _ = np_.all_events(syms, outcome=True, with_btc=False)
        q = np_.eligible(ev.filter(~pl.col("symbol").is_in(G.POOL)), "C")
        s = np_.rr_stats(q)
        v = "supports" if s["pass"] else "contradicts" if s["fail"] else "inconclusive"
    elif hid == "H-REP-WS05-10-NP-BTC2-L":
        import polars as pl

        from ai_trader.live import gates as G

        from . import posthoc

        cl = D.clusters()
        btc = D.btc_proxy_state()
        ev = [posthoc.symbol_events_alt(sym, cl.filter(pl.col("symbol") == sym)["minute"].to_numpy(), btc)
              for sym in sorted(cl["symbol"].unique().to_list()) if sym not in G.POOL]
        ev = pl.concat([e for e in ev if e.height], how="vertical_relaxed")
        s = np_.rr_stats(np_.eligible(ev, "C", "n_bins_btc"), "obs_btc", "exp_btc")
        v = "supports" if s["pass"] else "contradicts" if s["fail"] else "inconclusive"
    elif hid == "H-AUD-D3LIQ-DECAY-L":
        from . import decay

        q = decay.panel(outcome=True)
        s = decay.c_stats(decay.sample(q, *r["parts"]["C"], (0, 60)))
        v = "supports" if s["pass"] else "contradicts" if s["fail"] else "inconclusive"
    elif hid == "H-TRT-LQBURST-L":
        s = traits.burst_stats(traits.burst_table(outcome=True))
        v = "supports" if s["pass"] else "contradicts" if s["fail"] else "inconclusive"
    else:
        s = traits.elast_stats(traits.elast_table(outcome=True))
        v = "supports" if s["pass"] else "contradicts" if s["fail"] else "inconclusive"
    C.save("result.json", {"id": hid, "verdict": v, "stats": s})
    return {"id": hid, "verdict": v, "stats": s}


if __name__ == "__main__":
    print(read(sys.argv[1]))
