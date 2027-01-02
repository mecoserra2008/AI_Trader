"""BOOKRES (IDEATION-27 2027-01-02f programme 4): book refill and price permanence after forced flow vs matched voluntary shocks.

Memory (--mb 600 is a commit cap): pyarrow's mimalloc pool and polars' per-file scans keep ~7-10 MB per parquet file read, so
the programme reads every file with pyarrow on the system allocator (common.read_pq). Set before pyarrow is imported.
"""

import os

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
os.environ.setdefault("MIMALLOC_ARENA_EAGER_COMMIT", "0")
