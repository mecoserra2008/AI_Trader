"""FOMCBASE: baselines from the Chair's previous FOMC press conferences (text, acoustic, market reaction).

Feeds the live pipeline (``ai_trader.research.fomc_live``) with per-feature mean / sd / n so live 30 s windows can
be expressed as z-scores against the same speaker. Descriptive only: the LLM layer is never backtested here.
"""
