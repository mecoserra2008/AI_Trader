"""SENT: deterministic, point-in-time sentiment / attention features from the user's STOCK SCANNER GDELT tables (read-only).

gdelt     own readers (pyarrow, month by month, column projection) + daily feature build -> data/research/sent/
tuples    the interface for structured (actor, action, target, polarity, magnitude, novelty, certainty) event tuples:
          a deterministic CAMEO adapter today, an LLM extractor later (a new tool version with its own forward record)
study     H-SENT-1..5 (research/hypotheses.yaml, block SENT) with ECON gate cards
llm       SENT-LLM extractor (claude-haiku-4-5-20251001, prompt sent-llm-v1): LLMTupleExtractor, stub, budget, raw call log
headlines desk RSS + STOCK SCANNER live_news / news_stories readers (read-only) and the first-seen ledger (point in time)
llm_run   idempotent extraction pass (scripts/ops/sent_llm_hourly.py); llm_forward: H-SENTLLM-1..3 forward scorer;
          llm_quality: held-out sample, hand labels, CAMEO comparison
"""
