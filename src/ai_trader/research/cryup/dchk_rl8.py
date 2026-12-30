"""D-RL8-REREAD (DCHK18 exact check 5; descriptive): D-RL-RULE-8's daily figures with daily bar_hours.

RULELIVE's premise (rulelive.premise.part_labels, frozen at the RULELIVE premise) labels every non-1h frame through
rulelive.frames.bybit_frame, which calls regimes.label(f, 1.0 if freq == '1h' else 4.0): the DAILY frame is labelled with
bar_hours 4. regimes.label turns hours into bars with bar_hours, so the daily cell used direction horizons of 6 / 18 / 60 days
(settings 24 / 72 / 240 h divided by 4) and a 1,080-day vol window (4,320 h / 4) instead of 1 / 3 / 10 days and 180 days.

This check re-runs part_labels twice in one process, src untouched:
  (a) as frozen: RB-1, every RULE8 cross-tab must equal data/research/rulelive/premise_labels.json;
  (b) with an in-memory patched copy of rulelive.frames.bybit_frame that labels '1d' frames with bar_hours 24 (1h and 4h
      unchanged); the daily-related cross-tabs (daily given 1h, daily given 4h) beside the recorded ones, and the re-label table
      for the rules RULELIVE re-labelled on these figures (R-PX-8: daily close evidence; R-RB-3: 4h flush evidence, whose 4h
      figures do not change).
Outputs data/research/cryup/d_rl8.json (cross-tabs only; the flush rows are dropped).
"""

from __future__ import annotations

import json

from . import common as C

CELLS = ("R9", "R3", "R6")


def _strip(lb: dict) -> dict:
    r8 = {s: lb["RULE8"][s] for s in ("IS", "HO")}
    fl = {k: v for k, v in lb["RULE8"]["flush_lag"].items() if k != "rows"}
    return {"RULE8": r8, "flush_lag": fl, "checks": lb.get("checks")}


def run() -> dict:
    from ai_trader.research.regimes import label
    from ai_trader.research.rulelive import common as RC
    from ai_trader.research.rulelive import frames as F
    from ai_trader.research.rulelive import premise as RP

    ref = json.loads((C.ROOT / "data" / "research" / "rulelive" / "premise_labels.json").read_text(encoding="utf-8"))
    C.log("rl8: frozen run (RB-1)")
    a = RP.part_labels()
    rb1 = {s: {k: a["RULE8"][s][k] == ref["RULE8"][s][k] for k in ("h1_h4", "h1_d", "h1_sod", "h4_d")} for s in ("IS", "HO")}
    orig = F.bybit_frame

    def bybit_frame_daily24(sym: str, freq: str, oi: bool = False):
        if freq != "1d":
            return orig(sym, freq, oi)
        from ai_trader.research.frame import market_frame
        import polars as pl

        f = market_frame(sym, freq, RC.BYBIT_AS_OF, funding=False, oi=oi)
        if f.height < 200:
            return pl.DataFrame()
        return label(f, 24.0)

    F.bybit_frame = bybit_frame_daily24
    try:
        C.log("rl8: patched run (daily bar_hours 24)")
        b = RP.part_labels()
    finally:
        F.bybit_frame = orig
    table = {}
    for s in ("IS", "HO"):
        for k in ("h1_d", "h4_d"):
            for c in CELLS:
                x, y = a["RULE8"][s][k][c], b["RULE8"][s][k][c]
                table[f"{s}|{k}|{c}"] = {"P(b|a) frozen": x["P(b|a)"], "P(b|a) daily24": y["P(b|a)"], "P(a|b) frozen": x["P(a|b)"], "P(a|b) daily24": y["P(a|b)"],
                                         "n_daily_cell frozen": x["n_b"], "n_daily_cell daily24": y["n_b"]}
        table[f"{s}|h1_d|agree"] = {"frozen": a["RULE8"][s]["h1_d"]["agree"], "daily24": b["RULE8"][s]["h1_d"]["agree"]}
        table[f"{s}|h4_h1|R9 unchanged"] = {"P(4h|1h) frozen": a["RULE8"][s]["h1_h4"]["R9"]["P(b|a)"], "daily24": b["RULE8"][s]["h1_h4"]["R9"]["P(b|a)"]}
    out = {"id": "D-RL8-REREAD", "rb1_equal_to_recorded": rb1, "rb1_all": bool(all(v for s in rb1.values() for v in s.values())),
           "frozen": _strip(a), "daily24": _strip(b), "table": table,
           "bug": "rulelive.frames.bybit_frame labels '1d' frames with regimes.label(f, 4.0): daily horizons 6 / 18 / 60 days and a 1,080-day vol window",
           "result": "descriptive"}
    C.save("d_rl8.json", out)
    C.log("rl8", out["rb1_all"], {k: v for k, v in table.items() if "R9" in k})
    return out


if __name__ == "__main__":
    run()
