"""OILMM stage controller for config/mm_oil_short.yaml (user 2026-12-10: oil drifts ~-15 USD per 40 days toward ~77 on CL,
slow then fast then decelerating; around 77 take profits and cut exposure limits; BZ mirrors CL with a +6 USD offset).

    .venv/Scripts/python.exe scripts/oilmm_stage.py [--config config/mm_oil_short.yaml] [--write] [--cl 79.2 --bz 85.6]

Reads the public CLUSDT / BZUSDT mids (or --cl / --bz), picks each symbol's stage and prints the stage keys. With --write it
rewrites ONLY the stage keys of that symbol's bias line (sigma, target_usd, max_short_usd, no_add) in the YAML and logs the
change; the running quoter picks it up at its next restart (restart + --adopt, e.g. scripts/mm_run.sh restarts adopt the
book). It never sends orders, never touches stop_above / off_below / loss limits, and never loosens a stage by itself:
a stage only moves DOWN the ladder (S1 -> S4) unless --allow-up is given (a person's decision).

Stages by mid (CL thresholds; BZ = CL + 6):
  S1  mid > 80       full caps and bias           sigma -0.15, target -80, max_short 180, adds on
  S2  78 < mid <= 80 the 'fast' phase             sigma -0.25, target -80, max_short 180, adds on
  S3  77 < mid <= 78 decelerating near 77         sigma  0.00, target -40, max_short 180, adds on
  S4  mid <= 77      take profit                  sigma  0.00, target   0, max_short  90, no_add (covers only)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "oilmm_stage.log"
OFFSET = {"CLUSDT": 0.0, "BZUSDT": 6.0}
STAGES = [  # (name, lower bound on CL-equivalent mid (exclusive), keys)
    ("S1", 80.0, {"sigma": -0.15, "target_usd": -80, "max_short_usd": 180, "no_add": False}),
    ("S2", 78.0, {"sigma": -0.25, "target_usd": -80, "max_short_usd": 180, "no_add": False}),
    ("S3", 77.0, {"sigma": 0.0, "target_usd": -40, "max_short_usd": 180, "no_add": False}),
    ("S4", float("-inf"), {"sigma": 0.0, "target_usd": 0, "max_short_usd": 90, "no_add": True}),
]
ORDER = [s[0] for s in STAGES]


def stage_for(symbol: str, mid: float) -> tuple[str, dict]:
    x = mid - OFFSET[symbol]
    for name, lo, keys in STAGES:
        if x > lo:
            return name, keys
    return STAGES[-1][0], STAGES[-1][2]


def current_stage(line: str) -> str | None:
    m = re.search(r"stage (S\d)", line)
    return m.group(1) if m else None


def _num(x: float) -> str:
    return f"{x:g}" if isinstance(x, float) else str(x)


def rewrite_line(line: str, stage: str, keys: dict) -> str:
    """Replace the stage keys inside one flow-style bias entry; the other keys are left exactly as they are."""
    out = line
    for k, v in keys.items():
        val = ("true" if v else "false") if isinstance(v, bool) else _num(v)
        pat = re.compile(rf"(\b{k}:\s*)([^,}}]+)")
        if pat.search(out):
            out = pat.sub(lambda m: m.group(1) + val, out, count=1)
        else:
            out = out.replace("{", "{" + f"{k}: {val}, ", 1)
    out = re.sub(r"stage S\d", f"stage {stage}", out)
    return out


def bias_block(text: str, symbol: str) -> tuple[int, int]:
    """(start, end) character span of `  SYMBOL: {...}` (may span lines) inside the bias mapping."""
    i = text.index(f"\n  {symbol}:")
    j = text.index("}", i)
    return i + 1, j + 1


def mid_of(symbol: str) -> float:
    url = f"https://api.bybit.com/v5/market/tickers?category=linear&symbol={symbol}"
    with urllib.request.urlopen(url, timeout=10) as r:
        x = json.loads(r.read())["result"]["list"][0]
    return 0.5 * (float(x["bid1Price"]) + float(x["ask1Price"]))


def plan(text: str, mids: dict[str, float], allow_up: bool = False) -> tuple[str, list[dict]]:
    changes = []
    for sym, mid in mids.items():
        a, b = bias_block(text, sym)
        block = text[a:b]
        cur = current_stage(block)
        new, keys = stage_for(sym, mid)
        if cur and not allow_up and ORDER.index(new) < ORDER.index(cur):
            new, keys = cur, dict(STAGES[ORDER.index(cur)][2])  # never loosen by itself
        nb = rewrite_line(block, new, keys)
        changes.append({"symbol": sym, "mid": mid, "from": cur, "to": new, "keys": keys, "changed": nb != block})
        text = text[:a] + nb + text[b:]
    return text, changes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/mm_oil_short.yaml")
    ap.add_argument("--write", action="store_true", help="rewrite the stage keys in the YAML (takes effect at the next restart)")
    ap.add_argument("--allow-up", action="store_true", help="allow moving back up the ladder (a person's decision)")
    ap.add_argument("--cl", type=float)
    ap.add_argument("--bz", type=float)
    a = ap.parse_args(argv)
    path = ROOT / a.config
    text = path.read_text(encoding="utf-8")
    mids = {"CLUSDT": a.cl if a.cl is not None else mid_of("CLUSDT"), "BZUSDT": a.bz if a.bz is not None else mid_of("BZUSDT")}
    new, changes = plan(text, mids, a.allow_up)
    print(json.dumps(changes, indent=1))
    if a.write and new != text:
        import yaml

        yaml.safe_load(new)  # must still parse
        path.write_text(new, encoding="utf-8")
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ} {json.dumps(changes)}\n")
        print(f"wrote {path.relative_to(ROOT)}; restart the quoter with --adopt to apply")
    return 0


if __name__ == "__main__":
    sys.exit(main())
