# Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m ai_trader.research.wkdgap.posthoc  -> data/research/wkdgap/posthoc_overlap.json
"""Post hoc arm (after the registered run, no verdict weight): WKLEARN with the windows' matched-day overlap removed.
y(w)'s matched days (Tue-Thu of weeks w-1, w, w+1) are shared with r(w-2 .. w+2)'s matched days; midweek implied follows
midweek realised, so the shared denominators can favour b_back mechanically. Arm: xb over w-13 .. w-3, xf over w+3 .. w+13
(>= 6 of 11), lines from the same three families with the same windows."""
import numpy as np
from ai_trader.research.wkdgap import common as C, stats as S

orig = S.windows


def windows_gap(R, ho, win=C.WIN, minw=C.MIN_WIN, gap=2):
    R = np.atleast_2d(R)
    k, n = R.shape
    xb = np.full((k, n), np.nan)
    xf = np.full((k, n), np.nan)
    last_is = int(np.sum(~ho))
    for w in range(n):
        a0, a1 = max(0, w - win), w - gap
        if a1 > a0:
            seg = R[:, a0:a1]
            c = np.isfinite(seg).sum(1)
            ok = c >= 6
            xb[ok, w] = np.nanmean(seg[ok], 1)
        lim = last_is if not ho[w] else n
        b0, b1 = w + 1 + gap, min(w + 1 + win, lim)
        if b1 > b0:
            seg = R[:, b0:b1]
            c = np.isfinite(seg).sum(1)
            ok = c >= 6
            xf[ok, w] = np.nanmean(seg[ok], 1)
    return xb, xf


b = C.base()
wk = S.weekly(b)
y, r, ho = wk["y"], wk["r"], wk["ho"]
out = {}
for name, fn in (("registered_windows", orig), ("no_overlap_gap2", windows_gap)):
    S.windows = fn
    st = S.learn_stat(y, r, ho, ~ho)
    ln = S.learn_null(y, r, ho, ~ho, C.N_SURR, np.random.default_rng(C.SEED + 30))
    d = ln["_draws"]
    out[name] = {"stat": st, "lo": ln["lo"], "hi": ln["hi"], "families": ln["families"],
                 "p_high": max(S.p_high(v[np.isfinite(v)], st["D"]) for v in d.values()),
                 "pass_rule": bool(st["D"] > ln["hi"] and st["b_back"] > 0)}
    print(name, {k: round(v, 4) for k, v in st.items()}, round(ln["lo"], 3), round(ln["hi"], 3), out[name]["p_high"], out[name]["pass_rule"])
S.windows = orig
# midweek implied-follows-realised check (the mechanism of the overlap): corr of ln w1 on Wed with ln RV_08 of the prior vs next Tue-Thu days
C.save("posthoc_overlap.json", out)
