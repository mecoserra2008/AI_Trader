"""D-LZONE-P step z: the side-free zone series per symbol on its Binance 1h history (EDGE20's bars), built once before any R72 and
cached with their sha256 in the premise (the zone series hold no outcome).

    PYTHONIOENCODING=utf-8 $G .venv/Scripts/python.exe -W ignore -m ai_trader.research.chrest.zonebuild [SYM ...]

Per symbol: stopbn.data.bn_bars_1h (the frozen screened bn1h reader EDGE20's stream uses), sigma / v0 from common.sigma_series (robust_bc
on the same bars), common.zone_walk emitting at every 4h close (00 / 04 / .. UTC) of the 1h history, with the zone card's hold model
(data/models/srz/card_v1.json, read-only) for the first hit zone. Output data/research/chrest/zones/<SYM>.npz (compressed; int8 / float32).
"""

from __future__ import annotations

import sys
import time

import numpy as np

from . import common as C

KEEP = {"z_up": np.int8, "z_dn": np.int8, "n_hit_up": np.int8, "n_hit_dn": np.int8, "c_hit_up": np.int8, "c_hit_dn": np.int8,
        "d_hit_up": np.float32, "d_hit_dn": np.float32, "w_hit_up": np.float32, "w_hit_dn": np.float32, "ph_hit_up": np.float32,
        "ph_hit_dn": np.float32, "pn_hit_up": np.float32, "pn_hit_dn": np.float32, "d_near1_up": np.float32, "d_near1_dn": np.float32,
        "c_near1_up": np.int8, "c_near1_dn": np.int8, "s1": np.float32}


def symbols() -> list[str]:
    from ai_trader.agent import trend_sleeves as TS

    return [s for s in TS.UNIVERSE_L if (C.ROOT / "data" / "research" / "casclong" / "bn1h" / f"{s}.parquet").exists()]


def build(sym: str) -> dict:
    from ai_trader.research.srz.card import load_model
    from ai_trader.research.stopbn import common as SC
    from ai_trader.research.stopbn.data import bn_bars_1h

    t = time.time()
    b1, _ = bn_bars_1h(sym)
    cm, s, v = C.sigma_series(b1, SC.AS_OF, sym=sym)
    ts = b1["ts"].to_numpy().astype(np.int64)
    H4 = 4 * C.H1_MS
    cl = np.arange((int(ts.min()) // H4 + 1) * H4, int(ts.max()) + C.H1_MS + 1, H4, dtype=np.int64)
    z = C.zone_walk(b1, cl, cm, s, v, load_model())
    out = {"close_ms": cl, **{k: z[k].astype(tp) for k, tp in KEEP.items()}}
    p = C.guard(C.OUT / "zones" / f"{sym}.npz")
    np.savez_compressed(p, **out)
    C.log(f"[zones] {sym}: {len(cl)} closes, scored {float(np.mean(z['z_up'] >= 0)):.3f}, on up / dn {float(np.mean(z['z_up'] == 1)):.3f} / "
          f"{float(np.mean(z['z_dn'] == 1)):.3f}, {time.time() - t:.0f} s")
    return out


def load(sym: str) -> dict:
    with np.load(C.OUT / "zones" / f"{sym}.npz") as f:
        return {k: f[k] for k in f.files}


if __name__ == "__main__":
    for s in sys.argv[1:] or symbols():
        if (C.OUT / "zones" / f"{s}.npz").exists():
            C.log(f"[zones] {s}: cached")
            continue
        build(s)
