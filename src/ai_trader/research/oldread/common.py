"""OLDREAD shared pieces (IDEATION-7 2026-12-29g section 6.7 / 6.14 / 6.15 / 6.19, charter v3).

Ids: AUD-WKM (primary), OLD-VOL1-NW, REP-XS2-BN, OLD-VOL3-HL (secondaries, Holm), D-OLDREAD-0 (reproductions and PIT checks),
plus IP-1 later reads. Premise step D-OLDREAD-P is committed before the registration. REP-PX10-BN, filed under OLDREAD by
the ideation, runs in SIGREP (the desk's PIPELINE scope); REP-PX4-BN is dropped at the premise step (no reproducible source
number for its registered statistic).

Measurement only. Inputs are read-only: RULELIVE's Binance 1h cache (data/research/rulelive/bn/, REPL-2's filler rule), the
lake (market_frame / Lake.read_asof: Bybit last 1h), XS-v3's stored panel (data/models/xs_v3/cache/panel_2026-11-15.npz),
desk session cards, and the source code of H-W1 (research.calendar / studies / verdicts), H-XS1 (xs_network_study, ml.xs_net)
and H-S4 (studies.post_jump_vol / jump_half_life), imported. Derived data go to data/research/oldread/ (guarded). Nothing is
downloaded or deleted; config/, the lake, rules.yaml, playbook.py, the packet, desk code, crates and desk loops are not
written. Pinned functions (regimes.label, research.biases, risk.sigma_shadow.realised, scripts/meta_study.py) are never edited.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai_trader.research.repl2b.common import (  # noqa: F401  (shared, unit-tested helpers)
    binom_sf, holm, jsonable, norm_sf, overall, p_ge_boot, p_le_boot, sidak, two_seg,
)

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "research" / "oldread"
BN = ROOT / "data" / "research" / "rulelive" / "bn"       # RULELIVE's Binance 1h cache (read-only here)
H1 = 3_600_000
H4 = 4 * H1
DAY = 86_400_000
SEED = 20261229
N_BOOT = 2000
VERSION = "oldread.v1"


def ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(datetime(y, m, d, h, tzinfo=UTC).timestamp() * 1000)


def utc(y: int, m: int, d: int, h: int = 0) -> datetime:
    return datetime(y, m, d, h, tzinfo=UTC)


def iso(t_ms) -> str | None:
    return None if t_ms is None else datetime.fromtimestamp(int(t_ms) / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


CUT = ms(2026, 7, 1)                      # research.knowledge_cutoff
BN_IS_START = ms(2022, 1, 1)              # Binance IS (2021 = premise pilot for the HOD / REG ids, excluded from their tests)
PILOT = (ms(2021, 1, 1), ms(2022, 1, 1))  # Binance pilot window (PS-1e)
BN_END = ms(2026, 12, 20)                 # the cache ends 2026-12-19 23:00 (last hour open); first hour not on disk
BYBIT_AS_OF = utc(2026, 12, 29, 12)       # fixed lake read time of every Bybit arm (reproducible)
BY_IS_START = ms(2021, 7, 1)              # MRA-SIG-2's IS start (AUD-HOD-4H Bybit arm)
REG_IS_START = ms(2022, 1, 1)             # MRA-REG-2's IS start
PX10_POST = ms(2026, 11, 28)              # R-PX-10's last evidence (D7F merge 2026-11-28): the Bybit post-evidence arm
SEG_NAMES = {"IS": "llm_in_sample", "HO": "clean_holdout"}

UNIVERSE_L = ("BTCUSDT ETHUSDT SOLUSDT XRPUSDT DOGEUSDT ADAUSDT LINKUSDT LTCUSDT BCHUSDT AVAXUSDT DOTUSDT BNBUSDT "
              "TRXUSDT NEARUSDT ATOMUSDT ETCUSDT FILUSDT UNIUSDT AAVEUSDT XLMUSDT SUIUSDT ENAUSDT HYPEUSDT").split()
# Bybit TradFi perps with history from 2026-03..06 (H-BO1's universe T without the two gold tokens PAXG / XAUT, which are
# crypto tokens trading 24/7). SPYUSDT is refused everywhere in the repo.
TRADFI = ("XAUUSDT XAGUSDT CLUSDT BZUSDT TSLAUSDT INTCUSDT GOOGLUSDT AAPLUSDT MSTRUSDT NVDAUSDT MUUSDT QQQUSDT "
          "SOXLUSDT SPCXUSDT").split()
# TradFi-type perps that entered the lake on 2026-11-05 (excluded from the crypto post-evidence arm of REP-PX10-BN)
TRADFI_NOV = ("XLEUSDT CRWVUSDT EURUSDUSDT GDXUSDT HOODUSDT IBITUSDT IRENUSDT IWMUSDT MARAUSDT METAUSDT MSFTUSDT "
              "CORZUSDT COINUSDT ORCLUSDT SMHUSDT AVGOUSDT SPYUSDT TLTUSDT TSMUSDT USDJPYUSDT UVXYUSDT AMDSTOCKUSDT "
              "CRCLUSDT").split()
GOLD_TOKENS = ("PAXGUSDT", "XAUTUSDT")


def seg_of_ms(t_ms: int) -> str:
    return "IS" if int(t_ms) < CUT else "HO"


def guard(p: Path) -> Path:
    p = Path(p).resolve()
    if OUT.resolve() not in p.parents and p != OUT.resolve():
        raise SystemExit(f"OLDREAD refuses to write {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def out(name: str) -> Path:
    return guard(OUT / name)


def save(name: str, obj) -> Path:
    p = out(name)
    p.write_text(json.dumps(jsonable(obj), indent=1, default=str), encoding="utf-8", newline="\n")
    return p


def load(name: str):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def exists(name: str) -> bool:
    return (OUT / name).exists()


def log(*a) -> None:
    print(*a, flush=True)


def bn_symbols() -> list[str]:
    return sorted(p.stem for p in BN.glob("*.parquet") if not p.stem.endswith("_oi4h"))


def bybit_crypto_symbols() -> list[str]:
    """The lake's Bybit 1h symbols minus TradFi-type perps and gold tokens (REP-PX10-BN post-evidence arm)."""
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=1; SET memory_limit='400MB'")
    g = str(ROOT / "data" / "lake" / "bars" / "venue=bybit" / "price_type=last" / "freq=1h" / "*" / "*.parquet").replace("\\", "/")
    syms = [r[0] for r in con.execute(f"select distinct symbol from read_parquet('{g}', hive_partitioning=1)").fetchall()]
    drop = set(TRADFI) | set(TRADFI_NOV) | set(GOLD_TOKENS)
    return sorted(s for s in syms if s not in drop)


# ============================================================================ shared-file appends (captured, staged as LF)
CAP = OUT / "append"


def _capture(path: Path, s0: int, name: str) -> None:
    with path.open("rb") as f:
        f.seek(s0)
        b = f.read()
    with guard(CAP / name).open("ab") as g:
        g.write(b.replace(b"\r\n", b"\n"))


def diary(kind: str, title: str, body: str, hyps=(), tags=("OLDREAD",)) -> dict:
    from ai_trader.core.time import now
    from ai_trader.research import diary as D

    d = ROOT / "research" / "diary"
    md = d / f"{now():%Y-%m-%d}.md"
    ix = d / "index.jsonl"
    s_md = md.stat().st_size if md.exists() else 0
    s_ix = ix.stat().st_size if ix.exists() else 0
    row = D.entry(kind, title, body, tags=list(tags), hypotheses=list(hyps))
    _capture(md, s_md, f"{md.name}.append")
    _capture(ix, s_ix, "index.jsonl.append")
    return row


def _block_ids() -> dict:
    import yaml

    txt = (ROOT / "research" / "hypotheses_pending" / "OLDREAD.yaml").read_text(encoding="utf-8")
    return yaml.safe_load("hypotheses:" + chr(10) + txt)["hypotheses"]


def record(hid: str, segment: str, verdict: str, metrics: dict, note: str, data: str = "") -> dict:
    from ai_trader.research import hypotheses as H

    p = ROOT / "research" / "hypotheses_results.jsonl"
    s0 = p.stat().st_size
    m = jsonable(metrics)
    m.setdefault("tier3a", False)
    m.setdefault("tier3a_eligible", False)
    m.setdefault("run", True)
    m.setdefault("programme", "OLDREAD")
    m.setdefault("version", VERSION)
    orig = H.registry
    mine = _block_ids()
    H.registry = lambda: {**orig(), **mine}          # the working-tree registry may lag origin; the block is registered there
    try:
        row = H.record(hid, segment, verdict, m, note=note, data=data)
    finally:
        H.registry = orig
    _capture(p, s0, "results.append")
    return row


_ = np
