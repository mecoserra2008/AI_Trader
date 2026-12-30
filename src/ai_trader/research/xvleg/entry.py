"""MEC-XV-ENTRY and MON-XV-NOCHASE (XVLEG): do decisions that start inside an adverse cross-venue spike pay more, measured
against the other venues, and does deferring them until the gap halves save it?

Spikes and windows: REP-RV4-XV7's frozen spikes on the six XV7 venues (data/research/microrep/xv_events.parquet; b = 1e4
ln(mid_venue / mid_Bybit-perp) on the 1-minute tape, |b_s - med_s| >= 3 MAD and >= 5 bp). A spike's window opens at its
minute i_s and closes at the first later minute where sign(exc) x (b_u - med_s) < 0.5 x max(3 MAD_s, 5 bp), at most 60
minutes (common.window_end; a missing b keeps it open). A buy is adverse when the Bybit perp is rich against the spiking
venue (exc < 0), a sell when exc > 0.

Decisions: COSTAUD's frozen taker decision times (data/research/costaud/meas/full/taker; a 15-minute grid on each symbol, two
sides at every time) on the xvenue coins with a taker file, base minute bm = the tape minute of the last poll before t
(minute stamp t - 60 s; tape minutes are journal poll times floored to the minute), bm + 60 inside the tape window
[2026-11-15, 2026-12-29 20:00 UTC). Classes: adverse (an adverse window of that side open at bm), aligned (only windows of
the other direction open), outside (no window open). Part A < 2026-12-08 <= B by t (REP-RV4-XV7's split).

Markout (consensus-relative): y_h = side x (m_bm - m_bm+h), m = the median of b_k over the venues k in {Binance, OKX,
Coinbase, Hyperliquid, Upbit, Deribit} valid at both minutes (>= 3): the Bybit perp's log move relative to the consensus's,
in bp (positive = good for the decision). MEC-XV-ENTRY's cost c = -(y_60 - mean y_60 over the outside decisions of the same
coin-day); per part, coin-day cluster bootstrap and CR1 (seg_test, h0 = 0.5 bp, material = 1.5 bp): a part passes iff
p(mean c > 0.5) < 0.05 and mean c >= 1.5 bp; contradicts iff p(mean c < 1.5) < 0.05.

MON-XV-NOCHASE: an adverse decision is deferred to t_d = min(the latest end of the adverse windows open at bm, bm + 15) and
then taken; saving = side x (m_td - m_bm) (the consensus-relative entry price change avoided; the taker fee is paid either
way). Per part, coin-day cluster bootstrap and CR1 (h0 = 0, material = 1 bp): a part passes iff p(mean saving > 0) < 0.05
and mean >= 1 bp; contradicts iff p(mean saving < 1 bp) < 0.05. The all-decision saving (deferred saving / all decisions;
non-deferred decisions save 0) is reported and must be >= 0.
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl

from ai_trader.research.xvleg import common as C


def grids() -> tuple[int, int, dict[str, dict[str, np.ndarray]]]:
    from ai_trader.research.xvbasis.legs import grids as G

    return G()


def windows(t0: int, n: int, G: dict) -> tuple[pl.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Every XV7 spike's window and, per coin, arrays over the tape minutes: end of the latest adverse window open for a
    buy / sell (0 = none), and open flags by side and reference class (passing / failing venues) for the arms."""
    E = pl.read_parquet(C.MREP / "xv_events.parquet").filter(pl.col("venue").is_in(list(C.VENUES_XV7)))
    rows = []
    W: dict[str, dict[str, np.ndarray]] = {}
    for coin in C.COINS:
        W[coin] = {k: np.zeros(n, np.int64) for k in ("end_buy", "end_sell")} | {
            k: np.zeros(n, bool) for k in ("buy_pass", "buy_fail", "sell_pass", "sell_fail")} | {
            k: np.full(n, -1, np.int64) for k in ("last_buy", "last_sell")}
    for r in E.iter_rows(named=True):
        i = int((r["ms"] - t0) // C.MIN)
        if i < 0 or i >= n:
            continue
        b = G[r["coin"]][r["venue"]]
        e = C.window_end(i, r["exc_bp"], r["mad_bp"], b)
        side = "buy" if r["exc_bp"] < 0 else "sell"      # the adverse side
        w = W[r["coin"]]
        hi = min(e, n)
        w[f"end_{side}"][i:hi] = np.maximum(w[f"end_{side}"][i:hi], e)
        cls = "pass" if r["venue"] in C.REF_PASS else "fail"
        w[f"{side}_{cls}"][i:hi] = True
        w[f"last_{side}"][i] = i
        rows.append({"venue": r["venue"], "coin": r["coin"], "ms": r["ms"], "i_s": i, "end": e, "len": e - i, "exc_bp": r["exc_bp"],
                     "capped": e == i + C.WIN_CAP, "part": r["part"]})
    for coin in C.COINS:                                   # latest adverse spike minute at or before each minute (-1 = none)
        for side in ("buy", "sell"):
            W[coin][f"last_{side}"] = np.maximum.accumulate(W[coin][f"last_{side}"])
    return pl.DataFrame(rows), W


def decisions(t0: int, n: int) -> pl.DataFrame:
    """COSTAUD taker decision times on the tape coins, two sides each, with the base minute and part."""
    out = []
    for coin in C.COINS:
        f = C.TAKER / f"{coin}USDT.parquet"
        if not f.is_file():
            continue
        t = pl.read_parquet(f, columns=["t"])["t"].unique().sort().to_numpy().astype(np.int64)
        bm = (t - C.MIN - t0) // C.MIN
        ok = (bm >= 0) & (bm + 60 < n)
        t, bm = t[ok], bm[ok]
        for side in (1, -1):
            out.append(pl.DataFrame({"coin": [coin] * len(t), "t": t, "bm": bm, "side": np.full(len(t), side, np.int64)}))
    D = pl.concat(out)
    return D.with_columns(pl.Series("part", C.part_of(D["t"].to_numpy(), C.XV_SPLIT)), (pl.col("t") // C.DAY).alias("day"))


def classify(D: pl.DataFrame, W: dict) -> pl.DataFrame:
    adv, ali, end, ap, af, since = [], [], [], [], [], []
    for coin, side, bm in zip(D["coin"].to_list(), D["side"].to_list(), D["bm"].to_list(), strict=True):
        w = W[coin]
        a, o = ("buy", "sell") if side > 0 else ("sell", "buy")
        la = int(w[f"last_{a}"][bm])
        since.append(bm - la if la >= 0 else 10**6)
        ea, eo = int(w[f"end_{a}"][bm]), int(w[f"end_{o}"][bm])
        adv.append(ea > 0)
        ali.append(ea == 0 and eo > 0)
        end.append(ea)
        ap.append(bool(w[f"{a}_pass"][bm]))
        af.append(bool(w[f"{a}_fail"][bm]))
    cls = np.where(np.array(adv), "adverse", np.where(np.array(ali), "aligned", "outside"))
    return D.with_columns(pl.Series("cls", cls), pl.Series("end_adv", np.array(end, np.int64)), pl.Series("adv_pass", ap), pl.Series("adv_fail", af),
                          pl.Series("since_adv", np.array(since, np.int64)))


SINCE_BUCKETS = {"0": (0, 0), "1-4": (1, 4), "5-14": (5, 14), "15-59": (15, 59), "0-59": (0, 59)}


def since_arm(M: pl.DataFrame, seed: int) -> dict:
    """Descriptive arm (added before registration after IDEATION-12's D-XV-COINC used a 60-minute window): the cost of every
    decision by the minutes since the latest adverse spike of its side (whether or not that spike's window is still open),
    c = -(y_60 - mean y_60 over the outside decisions of the coin-day), same rule thresholds."""
    out_mean = M.filter((pl.col("cls") == "outside") & pl.col("y_60").is_finite()).group_by(["coin", "day"]).agg(pl.col("y_60").mean().alias("ybar"))
    X = M.join(out_mean, on=["coin", "day"], how="left").with_columns((-(pl.col("y_60") - pl.col("ybar"))).alias("c"),
                                                                     (pl.col("coin") + "_" + pl.col("day").cast(pl.Utf8)).alias("cd"))
    res = {}
    for k, (name, (lo, hi)) in enumerate(SINCE_BUCKETS.items()):
        res[name] = _rule(X.filter((pl.col("since_adv") >= lo) & (pl.col("since_adv") <= hi)), "c", C.H0_ENTRY, C.MAT_ENTRY, seed + k)
    res["share_0_59"] = {p: float(M.filter(pl.col("part") == p).select((pl.col("since_adv") <= 59).mean()).item()) for p in ("A", "B")}
    return res


def _B(G: dict, coin: str, idx: np.ndarray) -> np.ndarray:
    g = G[coin]
    return np.column_stack([g[k][idx] for k in C.CONSENSUS_VENUES])


def markouts(D: pl.DataFrame, G: dict, shift: int = 0, defer_len: np.ndarray | None = None) -> pl.DataFrame:
    """y_h (h = 5 / 15 / 60), the raw Bybit markout at 60 and the deferral saving, at base minute bm + shift (shift < 0 =
    placebo anchors; defer_len then gives each row's deferral length)."""
    cols = {f"y_{h}": np.full(D.height, np.nan) for h in C.ENTRY_H} | {"y_raw_60": np.full(D.height, np.nan), "saving": np.full(D.height, np.nan),
                                                                         "defer_min": np.full(D.height, np.nan)}
    coins = np.array(D["coin"].to_list())
    side = D["side"].to_numpy()
    bm = D["bm"].to_numpy() + shift
    endv = D["end_adv"].to_numpy() if "end_adv" in D.columns else np.zeros(D.height, np.int64)
    for coin in np.unique(coins):
        k = np.flatnonzero(coins == coin)
        n = len(G[coin]["mid_by"])
        b0 = bm[k]
        okb = (b0 >= 0) & (b0 + 60 < n)
        k, b0 = k[okb], b0[okb]
        B0 = _B(G, coin, b0)
        for h in C.ENTRY_H:
            d, _ = C.cons_diff(B0, _B(G, coin, b0 + h))
            cols[f"y_{h}"][k] = side[k] * d
        mb = G[coin]["mid_by"]
        with np.errstate(invalid="ignore", divide="ignore"):
            cols["y_raw_60"][k] = side[k] * 1e4 * np.log(mb[b0 + 60] / mb[b0])
        if defer_len is not None:
            L = defer_len[k]
        else:
            L = np.where(endv[k] > 0, np.minimum(endv[k], D["bm"].to_numpy()[k] + C.DEFER_MAX) - D["bm"].to_numpy()[k], 0)
        has = L > 0
        if has.any():
            kk, bb, LL = k[has], b0[has], L[has].astype(np.int64)
            d, _ = C.cons_diff(_B(G, coin, bb + LL), B0[has])          # m_td - m_bm
            cols["saving"][kk] = side[kk] * d
            cols["defer_min"][kk] = LL
    return D.with_columns([pl.Series(c, v) for c, v in cols.items()])


def entry_cost(M: pl.DataFrame, col: str = "y_60", mask: pl.Expr | None = None) -> pl.DataFrame:
    """Adverse rows with c = -(y - mean y over the outside decisions of the same coin-day) (coin-days without an outside mean
    are dropped)."""
    out_mean = M.filter((pl.col("cls") == "outside") & pl.col(col).is_finite()).group_by(["coin", "day"]).agg(pl.col(col).mean().alias("ybar"))
    A = M.filter(pl.col("cls") == "adverse")
    if mask is not None:
        A = A.filter(mask)
    A = A.join(out_mean, on=["coin", "day"], how="left")
    return A.with_columns((-(pl.col(col) - pl.col("ybar"))).alias("c"), (pl.col("coin") + "_" + pl.col("day").cast(pl.Utf8)).alias("cd"))


def _rule(A: pl.DataFrame, col: str, h0: float, mat: float, seed: int) -> dict:
    out = {}
    for k, p in enumerate(("A", "B")):
        s = A.filter((pl.col("part") == p) & pl.col(col).is_finite())
        r = C.seg_rule(s[col].to_numpy(), s["cd"].to_numpy(), h0, mat, seed + k)
        r["median_bp"] = float(s[col].median()) if s.height else None
        r["sd_bp"] = float(s[col].std()) if s.height > 1 else None
        out[p] = r
    v, seg = C.overall(out)
    out.update(verdict=v, segment_verdicts=seg, pass_=all(out[p]["pass"] for p in ("A", "B")), contra=any(out[p]["contra"] for p in ("A", "B")),
               decisive_p=max((out[p]["p_gt"] if out[p].get("p_gt") is not None else 1.0) for p in ("A", "B")),
               decisive_p_analytic=max((out[p]["p_gt_analytic"] if out[p].get("p_gt_analytic") is not None else 1.0) for p in ("A", "B")))
    return out


def build(save: bool = True) -> tuple[pl.DataFrame, pl.DataFrame]:
    t0, n, G = grids()
    Wdf, W = windows(t0, n, G)
    D = classify(decisions(t0, n), W)
    M = markouts(D, G)
    if save:
        M.write_parquet(C.guard(C.OUT / "entry_decisions.parquet"))
        Wdf.write_parquet(C.guard(C.OUT / "xv_windows.parquet"))
    return M, Wdf


def run() -> dict:
    C.gate()
    M, Wdf = build()
    A = entry_cost(M)
    primary = _rule(A, "c", C.H0_ENTRY, C.MAT_ENTRY, C.SEED + 1000)
    arms = {
        "ref_pass_venues": _rule(entry_cost(M, mask=pl.col("adv_pass")), "c", C.H0_ENTRY, C.MAT_ENTRY, C.SEED + 1010),
        "ref_fail_venues_only": _rule(entry_cost(M, mask=~pl.col("adv_pass") & pl.col("adv_fail")), "c", C.H0_ENTRY, C.MAT_ENTRY, C.SEED + 1020),
        "horizons": {h: _rule(entry_cost(M, col=f"y_{h}"), "c", C.H0_ENTRY, C.MAT_ENTRY, C.SEED + 1030 + h) for h in (5, 15)},
        "raw_markout": _rule(entry_cost(M, col="y_raw_60"), "c", C.H0_ENTRY, C.MAT_ENTRY, C.SEED + 1100),
    }
    al = M.filter(pl.col("cls") == "aligned")
    out_mean = M.filter((pl.col("cls") == "outside") & pl.col("y_60").is_finite()).group_by(["coin", "day"]).agg(pl.col("y_60").mean().alias("ybar"))
    al = al.join(out_mean, on=["coin", "day"], how="left").with_columns((-(pl.col("y_60") - pl.col("ybar"))).alias("c"),
                                                                       (pl.col("coin") + "_" + pl.col("day").cast(pl.Utf8)).alias("cd"))
    arms["aligned"] = _rule(al, "c", C.H0_ENTRY, C.MAT_ENTRY, C.SEED + 1200)
    arms["since_adverse_spike"] = since_arm(M, C.SEED + 1300)
    # MON-XV-NOCHASE
    Ad = M.filter(pl.col("cls") == "adverse").with_columns((pl.col("coin") + "_" + pl.col("day").cast(pl.Utf8)).alias("cd"))
    mon = _rule(Ad, "saving", C.H0_NOCHASE, C.MAT_NOCHASE, C.SEED + 2000)
    alld = {}
    for p in ("A", "B"):
        tot = M.filter(pl.col("part") == p)
        sv = Ad.filter((pl.col("part") == p) & pl.col("saving").is_finite())
        n_all = tot.filter(pl.col("y_60").is_finite()).height
        alld[p] = {"decisions": n_all, "deferred_with_saving": sv.height, "all_decision_saving_bp": float(sv["saving"].sum() / n_all) if n_all else None,
                   "defer_min_median": float(sv["defer_min"].median()) if sv.height else None,
                   "share_capped_15": float((sv["defer_min"] >= C.DEFER_MAX).mean()) if sv.height else None}
    mon["all_decisions"] = alld
    mon["pass_all_decision"] = all((alld[p]["all_decision_saving_bp"] or -1) >= 0 for p in ("A", "B"))
    if mon["pass_"] and not mon["pass_all_decision"]:
        mon["pass_"] = False
        mon["verdict"] = "inconclusive"
    mon_arms = {"ref_pass_venues": _rule(Ad.filter(pl.col("adv_pass")), "saving", C.H0_NOCHASE, C.MAT_NOCHASE, C.SEED + 2010)}
    counts = {p: {c: int(M.filter((pl.col("part") == p) & (pl.col("cls") == c)).height) for c in ("adverse", "aligned", "outside")} for p in ("A", "B")}
    res = {"MEC-XV-ENTRY": {k: primary[k] for k in ("verdict", "segment_verdicts", "pass_", "contra", "decisive_p", "decisive_p_analytic")}
           | {"primary": primary, "arms": arms, "counts": counts},
           "MON-XV-NOCHASE": {k: mon[k] for k in ("verdict", "segment_verdicts", "pass_", "contra", "decisive_p", "decisive_p_analytic")}
           | {"primary": mon, "arms": mon_arms},
           "windows": {"n": Wdf.height, "median_len_min": float(Wdf["len"].median()), "share_capped": float(Wdf["capped"].mean())}}
    C.save("res_entry.json", res)
    return res


if __name__ == "__main__":
    r = run()
    print(json.dumps(C.jsonable({h: {"verdict": r[h]["verdict"], "A": {k: r[h]["primary"]["A"].get(k) for k in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "events")},
                                     "B": {k: r[h]["primary"]["B"].get(k) for k in ("mean", "lb95", "ub95", "p_gt", "p_gt_analytic", "events")}}
                                 for h in ("MEC-XV-ENTRY", "MON-XV-NOCHASE")}), indent=1))
