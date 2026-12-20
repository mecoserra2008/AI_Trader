"""XSX reference implementation (pure Python / numpy) of the atx-xsx replay for ONE spec, used to cross-check the Rust
engine (tests and the run log) and to document the null exactly.

    from ai_trader.research import xsx_ref as R
    g, f, c = R.simulate(features, spec_row, perm=0, seed=20261220)
"""

from __future__ import annotations

import numpy as np

MASK = (1 << 64) - 1


def splitmix(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def perm_key(seed: int, p: int, b: int, tok: int) -> int:
    return splitmix(splitmix(splitmix(seed ^ ((p * 0x00000100000001B3) & MASK)) ^ b) ^ tok)


def permute_within(vals: np.ndarray, keys: list[int]) -> np.ndarray:
    """vals aligned with the eligible names in slot order; the j-th value goes to the j-th name in key order."""
    order = sorted(range(len(vals)), key=lambda j: (keys[j], j))
    out = np.empty(len(vals))
    for j, dst in enumerate(order):
        out[dst] = vals[j]
    return out


def scores_bar(sig: np.ndarray, slots: np.ndarray, labels: np.ndarray | None, perm: int, seed: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """(score, eligible) for one bar; labels None = no neutrality."""
    K = len(sig)
    sc = np.full(K, np.nan)
    el = (slots >= 0) & np.isfinite(sig)
    E = np.flatnonzero(el)
    n = len(E)
    if n < 2:
        return sc, np.zeros(K, bool) if n < 2 else el
    vals = sig[E].astype(float)
    if perm > 0:
        vals = permute_within(vals, [perm_key(seed, perm, b, int(slots[j])) for j in E])
    order = sorted(range(n), key=lambda i: (vals[i], i))
    u = np.full(K, np.nan)
    for r, i in enumerate(order):
        u[E[i]] = r / (n - 1)
    if labels is None:
        sc[E] = u[E] - 0.5
    else:
        for j in E:
            same = E[labels[E] == labels[j]]
            if len(same) >= 2:
                tot = 0.0
                for i in same:                    # sequential sum in slot order, as the engine (identical tie-breaks)
                    tot += u[i]
                sc[j] = u[j] - tot / len(same)
    return sc, el


def weights_bar(sc: np.ndarray, el: np.ndarray, slots: np.ndarray, sigma: np.ndarray, beta: np.ndarray, book: int, iv: bool,
                rev: bool, btc: int, n_tok: int, min_names: int = 10) -> np.ndarray:
    w = np.zeros(n_tok)
    s = -sc if rev else sc
    T = [j for j in range(len(sc)) if np.isfinite(s[j])]
    if len(T) < min_names:
        return w
    if book in (0, 1):
        q = len(T) // 5
        if q == 0:
            return w
        T.sort(key=lambda j: (-s[j], j))

        def leg(js: list[int]) -> np.ndarray:
            x = np.array([1.0 / sigma[j] for j in js]) if iv else np.ones(len(js))
            return x / x.sum()

        top = T[:q]
        wt = leg(top)
        for j, x in zip(top, wt, strict=True):
            w[slots[j]] += x
        if book == 0:
            bot = T[-q:]
            wb = leg(bot)
            for j, x in zip(bot, wb, strict=True):
                w[slots[j]] -= x
            w[btc] += -(float(np.dot(wt, beta[top])) - float(np.dot(wb, beta[bot])))
        else:
            E = np.flatnonzero(el)
            for j in E:
                w[slots[j]] -= 1.0 / len(E)
    else:
        r = np.array([s[j] / sigma[j] if iv else s[j] for j in T])
        p, m = r[r > 0].sum(), r[r < 0].sum()
        if p <= 0 or m >= 0:
            return w
        for j, x in zip(T, r, strict=True):
            if x > 0:
                w[slots[j]] += x / p
            elif x < 0:
                w[slots[j]] += x / -m
    return w


def simulate(z: dict, row: np.ndarray, perm: int = 0, seed: int = 20261220) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily gross / funding / cost of spec `row` (spec_table columns) from the features dict `z`."""
    _r, _lk, _sk, book, wt, reb, neut, sign, sigdef = (int(x) for x in row)
    SIG, sel, SG, BE = z["SIG"][sigdef], z["sel"], z["SG"], z["BE"]
    lab = None if neut == 0 else (z["SEC"] if neut == 1 else z["CLU"])
    Rb, Fb, Cb, day = z["Rb"], z["Fb"], z["Cb"], z["day_b"]
    is1d, is7d = z["is1d"], z["is7d"]
    nb, n_tok = Rb.shape
    nd = int(day[-1]) + 1
    g, f, c = np.zeros(nd), np.zeros(nd), np.zeros(nd)
    w = np.zeros(n_tok)
    btc = int(z["btc"])
    for b in range(nb):
        do = reb == 0 or (reb == 1 and is1d[b]) or (reb == 2 and is7d[b])
        if do:
            sc, el = scores_bar(SIG[b], sel[b], None if lab is None else lab[b], perm, seed, b)
            wn = weights_bar(sc, el, sel[b], SG[b], BE[b], book, bool(wt), bool(sign), btc, n_tok)
            c[day[b]] += float(np.abs(wn - w) @ Cb[b])
            w = wn
        g[day[b]] += float(w @ Rb[b])
        f[day[b]] -= float(w @ Fb[b])
    return g, f, c
