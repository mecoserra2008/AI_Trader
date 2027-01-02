"""SIDEH run (frozen at the premise commit): the registered statistics of MEC-SPECA-SIDEH-BN, DIR-SPECA-RESID-BN and
OVL-SPECA-LONGONLY-BN on EDGE20's cached Binance universe-L stream, read against the premise's stored null t samples, plus the arms
(no verdict weight).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.sideh.run

Refuses to start unless the SIDEH premise gate passes (RB-1; trades / returns / features shas unchanged). Writes
data/research/sideh/res.json.

MEC   per cell (IS = E1-E3 pooled; E1, E2, E3; HO): non-BTC closed trades with finite hR; D = mean hR (shorts) - mean hR (longs);
      CR1 se over 30-day entry blocks from each era's start (common.diff2); t = D / se; lines and p values from the premise's
      real-noise families (placebo-hedge worlds excluded: premise fix 1); common.side_verdicts.
DIR   per cell: mean hR of the same trades (common.mean1); lines from the whole-block bootstrap (both skews); common.resid_verdicts.
OVL   the two-sided and long-only 3-slot books (premise.sub_book, sector clause); per cell D = R per day (long-only - two-sided),
      every 30-day block of the era(s), edge20.common.t_stat; common.book_verdicts.
"""

from __future__ import annotations

import numpy as np

from . import common as C
from . import premise as P


def _strat(y: np.ndarray, f: np.ndarray, a: np.ndarray, blk: np.ndarray) -> float | None:
    from ai_trader.research.specliq.run import _strat as S

    return S(y, f, a, blk)


def _cell2(y, f, a, blk, thr, tn) -> dict:
    d = C.diff2(y, f, a, blk)
    ph, pl = C.pvals(d["t"], tn)
    return {**d, "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": pl, "mF": float(y[f].mean()), "mA": float(y[a].mean())}


def _plain2(y, f, a, blk) -> dict:
    if f.sum() < 2 or a.sum() < 2:
        return {"nF": int(f.sum()), "nA": int(a.sum())}
    d = C.diff2(y, f, a, blk)
    return {**d, "mF": float(y[f].mean()), "mA": float(y[a].mean())}


def mec_dir(T: dict, F: dict, pr: dict) -> tuple[dict, dict]:
    from ai_trader.agent.trend_sleeves import _costs
    from ai_trader.research.specliq import common as SQ

    tn = C.load("premise_nulls_t.json")
    mec, dr = {"cells": {}, "arms": {}}, {"cells": {}, "arms": {}}
    costs = _costs()
    for k, c in enumerate(C.CELLS):
        dz = P._design(T, F, c)
        ix = dz["ix"]
        sd, blk = dz["side"], dz["blk"]
        h, R = F["hR"][ix], T["net_r"][ix]
        s_, l_ = sd == -1, sd == 1
        mec["cells"][c] = _cell2(h, s_, l_, blk, pr["registered"]["mec_lines"][c], tn["MEC"][c])
        a = {"raw_net_R": _plain2(R, s_, l_, blk), "btc_hedge": _plain2(F["hR_btc"][ix], s_, l_, blk), "beta_hedge": _plain2(F["hR_beta"][ix], s_, l_, blk),
             "within_block_D": _strat(h, s_, l_, blk), "median_hR": {"short": float(np.median(h[s_])), "long": float(np.median(h[l_]))},
             "share_pos_hR": {"short": float(np.mean(h[s_] > 0)), "long": float(np.mean(h[l_] > 0))}}
        cl = F["cluster"][ix].astype(str)
        a["by_class"] = {g: _plain2(h, s_ & np.char.startswith(cl, g), l_ & np.char.startswith(cl, g), blk) for g in ("btc_beta", "clus:", "none")}
        vt = F["vol_tercile"][ix]
        a["by_vol_tercile"] = {str(t): _plain2(h, s_ & (vt == t), l_ & (vt == t), blk) for t in (0, 1, 2)}
        a["by_vol_tercile_raw"] = {str(t): _plain2(R, s_ & (vt == t), l_ & (vt == t), blk) for t in (0, 1, 2)}
        # placebo-hedge arm: the real hedged D against the UNCENTRED placebo-hedge D distribution (does the real hedge matter?)
        rng = np.random.default_rng(C.SEED + 900 + k)
        Ds = []
        B = C.onehot(blk)
        for done in range(0, 1000, C.CHUNK):
            mv = P.placebo_moves(F["m_all"], dz["h0"], dz["h1"], rng, C.CHUNK)
            for yy in R[None, :] - sd[None, :] * mv / dz["s"][None, :]:
                D, _, _ = SQ.wdiff(yy, s_[None, :], l_[None, :], None, B)
                Ds.append(float(D[0]))
        Ds = np.asarray(Ds)
        a["placebo_hedge"] = {"q05": float(np.percentile(Ds, 5)), "q50": float(np.median(Ds)), "q95": float(np.percentile(Ds, 95)),
                              "share_le_real": float(np.mean(Ds <= mec["cells"][c]["D"]))}
        mec["arms"][c] = a
        # ---- DIR
        m1 = C.mean1(h, blk)
        ph, pl = C.pvals(m1["t"], tn["DIR"][c])
        thr = pr["registered"]["dir_lines"][c]
        dr["cells"][c] = {**m1, "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": pl}
        gR = SQ.gross_r(R, sd.astype(float), T["entry"][ix], T["stop"][ix], costs)
        gh = C.hedged_r(gR, sd.astype(float), T["entry"][ix], T["stop"][ix], F["move"][ix])
        dr["arms"][c] = {"longs": C.mean1(h[l_], blk[l_]), "shorts": C.mean1(h[s_], blk[s_]), "btc_hedge": C.mean1(F["hR_btc"][ix], blk),
                         "beta_hedge": C.mean1(F["hR_beta"][ix], blk), "gross_hedged": C.mean1(gh, blk), "raw_net_R": C.mean1(R, blk),
                         "median_hR": float(np.median(h)), "share_pos_hR": float(np.mean(h > 0))}
        C.log(f"[run] {c}: MEC {mec['cells'][c]}; DIR {dr['cells'][c]}")
    # BTC trades (hedged with the 19-alt basket) and 2020 trades: arms only
    closed = T["exit_ms"] < C.INF
    for name, m in (("btc_trades_IS", C.cell_mask(T["entry_ms"], "IS") & closed & (T["symbol"] == C.BTC)),
                    ("trades_2020", (T["entry_ms"] < C.ERAS["E1"][0]) & closed & (T["symbol"] != C.BTC))):
        ix = np.flatnonzero(m & np.isfinite(F["hR"]))
        e = T["entry_ms"][ix]
        blk = (e // C.DAY - int(e.min()) // C.DAY) // C.BLOCK_D if len(ix) else np.zeros(0, np.int64)
        sd = T["side"][ix]
        mec["arms"][name] = {"hR": _plain2(F["hR"][ix], sd == -1, sd == 1, blk), "raw_net_R": _plain2(T["net_r"][ix], sd == -1, sd == 1, blk)}
    mec["verdicts"] = C.side_verdicts(mec["cells"])
    dr["verdicts"] = C.resid_verdicts(dr["cells"])
    mec["decisive_p"] = mec["cells"]["IS"]["p_lo"]                  # H1 is D < 0
    mec["p_contra"] = mec["cells"]["IS"]["p_hi"]
    dr["decisive_p"] = dr["cells"]["IS"]["p_hi"]
    dr["p_contra"] = dr["cells"]["IS"]["p_lo"]
    return mec, dr


def book(pr: dict) -> dict:
    bs = P.book_setup()
    cd = bs["cd"]
    tn = C.load("premise_book_t.json")
    pb = C.load("premise_book.json")
    out = {"cells": {}, "arms": {}}
    for slots in (C.SLOTS, *C.SLOT_ARMS):
        both = P.sub_book(bs, np.ones(len(cd["sym"]), bool), slots)
        lng = P.sub_book(bs, cd["side"] == 1, slots)
        for c in C.CELLS:
            v = P.book_vec(bs, both, lng, c)
            D, t, se = P.book_t(v)
            m = C.cell_mask(cd["entry_ms"], c) & np.isfinite(cd["R"])
            days = float(v["w"].sum())
            extra = {"R_per_day_long": float(cd["R"][m & lng].sum() / days), "R_per_day_both": float(cd["R"][m & both].sum() / days),
                     "n_long": int((m & lng).sum()), "n_both": int((m & both).sum()), "days": days,
                     "mean_R_long_only_trades": float(cd["R"][m & lng & ~both].mean()) if (m & lng & ~both).any() else None,
                     "mean_R_both_only_trades": float(cd["R"][m & both & ~lng].mean()) if (m & both & ~lng).any() else None,
                     "n_long_only_trades": int((m & lng & ~both).sum()), "n_both_only_trades": int((m & both & ~lng).sum()),
                     "both_only_short_share": float(np.mean(cd["side"][m & both & ~lng] == -1)) if (m & both & ~lng).any() else None}
            if slots == C.SLOTS:
                ph, pl = C.pvals(t, tn[c])
                thr = pr["registered"]["book_lines"][c]
                out["cells"][c] = {"D": D, "t": t, "se": se, "hi": thr["hi"], "lo": thr["lo"], "p_hi": ph, "p_lo": pl, **extra}
            else:
                out["arms"].setdefault(f"slots_{slots}", {})[c] = {"D": D, "t": t, **extra, "lines_nominal": pb["arms"][str(slots)]["lines"][c]}
        C.log(f"[run] book {slots}: {out['cells'] if slots == C.SLOTS else out['arms'][f'slots_{slots}']}")
    out["verdicts"] = C.book_verdicts(out["cells"])
    out["decisive_p"] = out["cells"]["IS"]["p_hi"]
    out["p_contra"] = out["cells"]["IS"]["p_lo"]
    return out


def main() -> dict:
    pr = C.gate()
    T, F = P.trades(), C.load_npz("features.npz")
    mec, dr = mec_dir(T, F, pr)
    out = {"MEC-SPECA-SIDEH-BN": mec, "DIR-SPECA-RESID-BN": dr, "OVL-SPECA-LONGONLY-BN": book(pr), "premise_sha": pr["sha256"]}
    C.save("res.json", out)
    C.log({k: v["verdicts"] for k, v in out.items() if isinstance(v, dict) and "verdicts" in v})
    return out


if __name__ == "__main__":
    main()
