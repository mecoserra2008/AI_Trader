"""SENT: deterministic, point-in-time sentiment / attention features from the user's STOCK SCANNER GDELT tables (read-only).

gdelt     own readers (pyarrow, month by month, column projection) + daily feature build -> data/research/sent/
tuples    the interface for structured (actor, action, target, polarity, magnitude, novelty, certainty) event tuples:
          a deterministic CAMEO adapter today, an LLM extractor later (a new tool version with its own forward record)
study     H-SENT-1..5 (research/hypotheses.yaml, block SENT) with ECON gate cards
"""
