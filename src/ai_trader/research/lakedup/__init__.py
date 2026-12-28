"""LAKE-DUP (2026-12-28): read-only audit of ambiguous primary keys in the Parquet lake.

An ambiguous key is a primary key whose rows at the greatest known_ts (the rows Lake.read_asof chooses between)
carry different values. read_asof orders by known_ts DESC, filename DESC, so two such rows in one file are an
arbitrary pick (DuckDB's row_number gives no order among peers); across files Python takes the later file name and
the Rust reader (crates/atx/src/lake_read.rs) keeps the first file it reads, so they can disagree.
Fixed by LAKE-TIEBREAK (2026-12-28): every reader now orders by known_ts, completeness, content (storage.pit_order),
the same in Rust; the audit still counts ties, which remain in the data.

    audit.py    scan every lake table, write counts and the ambiguous rows to scratchpad/lakedup/ (never the lake)
    compare.py  characterise the two copies of each ambiguous key; reference implementation of the proposed tie-break
"""
