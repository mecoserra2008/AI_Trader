"""AI_Trader Python layer: point-in-time lake access, statistical fitting, research tools and
(later) LLM orchestration. The hot path (ingestion, filters, risk, execution) is in the Rust crates."""

__version__ = "0.1.0"

import os as _os

if _os.environ.get("AT_NO_POWER_THROTTLE") == "1":  # set by scripts/ops/governor.py for its jobs
    try:
        from ai_trader._proc import no_power_throttling as _npt

        _npt()
    except Exception:
        pass
