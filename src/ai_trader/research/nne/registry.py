"""NNE trial registry: every trial (including failures and pilots) as one JSON line.

Fields: trial_id, generation, kind ('pilot' | 'trial' | 'confirm'), arch, config, config_hash, data_hash, seed, folds
(per-fold scores: n_test, qs_model, qs_ref per reference, diff), cv summary (mean relative difference, NW t over the
fold-day series when given), params, wall_s, peak_mb, status ('ok' | 'failed' | 'aborted'), note, ts.

The trial count used for deflation (validity.deflated_t) is the number of 'trial' rows of the generation and all earlier
generations (pilots are counted separately and never selected from). The registry lives in the repo
(research/programs/nne/trials.jsonl) so the count is auditable; it holds no outcome on clean_holdout.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from ai_trader.research.nne.validity import config_hash

ROOT = Path(__file__).resolve().parents[4]
DEFAULT = ROOT / "research" / "programs" / "nne" / "trials.jsonl"
KINDS = ("pilot", "trial", "confirm", "reference")
STATUSES = ("ok", "failed", "aborted")


class Registry:
    def __init__(self, path: Path = DEFAULT) -> None:
        self.path = Path(path)

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def log(self, *, generation: int, kind: str, arch: str, config: dict, data_hash: str, seed: int, folds: list[dict],
            status: str = "ok", params: int | None = None, wall_s: float | None = None, peak_mb: float | None = None,
            cv: dict | None = None, note: str = "") -> dict:
        if kind not in KINDS:
            raise ValueError(kind)
        if status not in STATUSES:
            raise ValueError(status)
        if kind == "trial" and any(f.get("segment", "llm_in_sample") != "llm_in_sample" for f in folds):
            raise ValueError("trial folds must be llm_in_sample (holdout answers go through Thresholdout)")
        row = {"trial_id": uuid.uuid4().hex[:12], "generation": int(generation), "kind": kind, "arch": arch,
               "config": config, "config_hash": config_hash({"arch": arch, **config}), "data_hash": data_hash,
               "seed": int(seed), "folds": folds, "cv": cv or {}, "params": params, "wall_s": wall_s, "peak_mb": peak_mb,
               "status": status, "note": note, "ts": datetime.now(UTC).isoformat(timespec="seconds")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, default=_js) + "\n")
        return row

    def n_trials(self, up_to_generation: int) -> int:
        """Trials that count for deflation: every 'trial' row (any status) of generations <= up_to_generation."""
        return sum(1 for r in self.rows() if r["kind"] == "trial" and r["generation"] <= up_to_generation)

    def t_stats(self, up_to_generation: int, key: str = "t") -> list[float]:
        return [float(r["cv"][key]) for r in self.rows()
                if r["kind"] == "trial" and r["generation"] <= up_to_generation and key in r.get("cv", {})]


def _js(o):
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(o)
