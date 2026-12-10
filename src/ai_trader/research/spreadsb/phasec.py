"""SPREADSB -> phase C: net daily return streams per strategy x chosen variant (realistic fills plus haircut variants).

    python -m ai_trader.research.spreadsb.phasec  -> data/research/spreadsb/streams/phaseC_streams.parquet + README.md
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ai_trader.research.spreadsb import ladder as LD
from ai_trader.research.spreadsb import stress as SR

OUT = LD.OUT / "streams"

README = """# SPREADSB daily return streams for phase C (portfolio)

Written by `python -m ai_trader.research.spreadsb.phasec` (agent SPREADSB, 2026-12-10). Research only.

## Files
- `phaseC_streams.parquet`: the streams phase C should combine. Columns:
  - `date` (UTC calendar day, naive), `strategy`, `variant`, `role` (primary = the phase-A rule; chosen = the best
    phase-B variant by out-of-sample realistic Sharpe, selected on the same folds, so it carries selection bias),
  - `seg`: `cv` = concatenated purged K-fold out-of-sample test blocks (exploratory for the post-cutoff Bybit pairs;
    llm_in_sample folds for GLD_XAU / CRACK321 / CRUSH / BZ_CL), `ho` = clean_holdout (>= 2026-07-01) of the model
    refitted on all llm_in_sample (long strategies only; read once),
  - `kind`: `realistic` (MT ii_taker for Bybit 5m: thin leg maker with fill probability 6 % and a 4 bp markout, else both
    legs taker one bar later; TT for cash legs), `MT_i` (every maker order fills: upper bound), `ii_miss` (unfilled
    entries skipped), `printed_only` (only trades whose thin-leg signal bar printed), `quote_haircut` (realistic, minus the
    1 s recorder-measured |last - L1 mid| on every thin-leg fill at a no-print bar; PAXG only, see the report),
  - `r`: simple daily return on account equity at gross leverage L = 1 (gross notional = equity; N_A = E / (1 + |h|)),
    zero on days without P&L. Dollar P&L = E0 x prod(1 + r) - E0 (E0 = $1,000); log returns g = log(1 + r).
- `<SID>.parquet`: every variant x segment x fill combo of the ladder (the full trial set behind the deflated Sharpe).

## Definitions
- Spreads are log ratios z = log P_A - beta log P_B; P&L is computed per leg with simple returns (dollars via exp()).
- Costs: Bybit VIP0 fees (crypto 2 / 5.5 bp maker / taker, TradFi 0 / 2.75 bp), taker slippage = max(1 bp, half the
  book-snapshot spread), maker adverse selection 2 bp (i) or 4 bp (ii); funding charged at settled rates; cash legs:
  commission / tax per fill and a dollar-volume-tier half-spread (spreads3).
- Variants: V0 base VECM, V1 Johansen beta, V2 Engle-Granger single-equation ECM, V3 VAR in log differences (no EC
  term), V4 cointegration-gated, V5 FAVECM (lagged rolling PCA, k by Bai-Ng IC_p2, VIF <= 5), V6 FAVECM k = 1, V7
  threshold VECM (band = MT round trip), V8 2-state Markov-switching VECM; E1 band up, E2 stops x 2, E3 stops / 2,
  E4 high-vol abstention, E5 TT-cost threshold; E = rule E (EWMA mean z-band; EWY_KODEX200's phase-A rule).
- Every number is an upper bound for thin Bybit legs until re-marked at recorded quotes (see the report's quote section).
- Deflated Sharpe: cumulative N = 1,080 (phase A) + every phase-B strategy x variant x 9 cells.
"""


def chosen(sid: str, summ: dict) -> str:
    rows = [r for r in summ["rows"] if r["sid"] == sid]
    best = max(rows, key=lambda r: (r["sharpe"] if r["sharpe"] is not None else -9))
    return best["var"]


def run() -> dict:
    summ = json.loads((LD.OUT / "summary.json").read_text(encoding="utf-8"))
    qj = json.loads((LD.OUT / "quotes" / "quotes.json").read_text(encoding="utf-8"))
    hc = {pid: d.get("stale_haircut_bp") for pid, d in qj.get("pairs", {}).items()}
    frames, picks = [], {}
    for sid in LD.STRATS:
        p = LD.OUT / "streams" / f"{sid}.parquet"
        if not p.is_file():
            continue
        st = pd.read_parquet(p)
        lad = json.loads((LD.OUT / "ladder" / f"{sid}.json").read_text(encoding="utf-8"))
        real = f"{lad['real'][0]}_{lad['real'][1]}"
        prim = SR.primary(sid)
        ch = chosen(sid, summ)
        picks[sid] = {"primary": prim, "chosen": ch}
        for role, v in (("primary", prim), ("chosen", ch)):
            for combo, kind in ((real, "realistic"), ("MT_i", "MT_i"), ("MT_ii_miss", "ii_miss"), ("po", "printed_only")):
                x = st[(st.variant == v) & (st.combo == combo)]
                if len(x):
                    frames.append(x.assign(role=role, kind=kind)[["date", "strategy", "variant", "role", "seg", "kind", "r"]])
            if hc.get(sid) is not None:
                S = LD.build(sid)
                parts = SR.folds_trades(S, f"cv_{v}")
                base = [SR.per_trade(S, tr, te) for tr, te in parts]
                st_ = S.P.stale_thin
                pp = []
                for (tr, te), b in zip(parts, base):
                    I, X = tr[:, 0].astype(int), tr[:, 1].astype(int)
                    w = 1.0 if S.P.p.thin == "a" else np.abs(tr[:, 3])
                    pen = hc[sid] * w * (st_[I + 1].astype(float) + st_[X].astype(float))
                    net = b["net"].copy()
                    np.subtract.at(net, np.searchsorted(b["days"], S.P.p.day[I + 1]), pen)
                    pp.append({"days": b["days"], "net": net})
                r = SR.stream_from(S, pp)
                days = np.concatenate([x["days"] for x in pp])
                d0 = S.P.p.idx[0].normalize().tz_localize(None)
                dates = d0 + pd.to_timedelta(np.arange(days.min(), days.max() + 1), unit="D")
                frames.append(pd.DataFrame({"date": dates, "strategy": sid, "variant": v, "role": role, "seg": "cv",
                                            "kind": "quote_haircut", "r": r}))
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "strategy", "variant", "role", "seg", "kind"])
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "phaseC_streams.parquet", compression="zstd")
    (OUT / "README.md").write_text(README + "\n## Picks\n\n" + json.dumps(picks, indent=1) + "\n", encoding="utf-8")
    return picks


if __name__ == "__main__":
    print(run())
