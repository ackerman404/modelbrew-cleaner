"""
Embedding-based semantic near-duplicate detection.

Catches paraphrases and semantic duplicates that MinHash/LSH (n-gram based)
misses. Runs after the regex/MinHash dedup pass in validators.

Algorithm: embed all rows, use cosine similarity (dot product on normalized
vectors) with an LSH-style blocking step for large N. For N <= 2000, a full
pairwise matrix is cheap enough. For larger N, we use an approximate
nearest-neighbors index (FAISS IVF if available, else chunked matmul).
"""
from __future__ import annotations

import numpy as np
from typing import List, Tuple

from modelbrew_cleaner.schemas import Issue, Severity
from modelbrew_cleaner import embeddings


def detect_semantic_duplicates(rows, threshold: float = 0.97) -> int:
    """Flag semantic duplicates. Returns count of rows flagged.

    Rows that already have `duplicate_exact` or `duplicate_near` are skipped
    (we don't want to double-count). The first occurrence in a cluster is
    considered the original and is not flagged.
    """
    if not embeddings.is_available() or len(rows) < 2:
        return 0

    try:
        vecs = embeddings.embed_rows(rows)
    except Exception:
        return 0

    if vecs.shape[0] != len(rows):
        return 0

    pairs = _find_pairs(vecs, threshold)
    if not pairs:
        return 0

    already_flagged = {
        r.row_index for r in rows
        if any(i.code in ("duplicate_exact", "duplicate_near") for i in r.issues)
    }

    # Build clusters via union-find so we flag everything except the first occurrence.
    parent = {i: i for i in range(len(rows))}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i, j, _ in pairs:
        union(i, j)

    clusters: dict[int, list[int]] = {}
    for i in range(len(rows)):
        root = find(i)
        clusters.setdefault(root, []).append(i)

    flagged = 0
    for root, members in clusters.items():
        if len(members) < 2:
            continue
        members.sort()
        # First member is kept; the rest are flagged unless already flagged structurally.
        for idx in members[1:]:
            row = rows[idx]
            if row.row_index in already_flagged:
                continue
            row.issues.append(Issue(
                code="duplicate_semantic",
                severity=Severity.warning,
                message=f"Semantic duplicate of row {rows[root].row_index}",
                row_index=row.row_index,
                auto_fixable=True,
            ))
            flagged += 1
    return flagged


def _find_pairs(vecs: np.ndarray, threshold: float) -> List[Tuple[int, int, float]]:
    """Return list of (i, j, sim) pairs with cosine >= threshold."""
    n = vecs.shape[0]
    if n == 0:
        return []
    pairs: List[Tuple[int, int, float]] = []

    # Chunked matmul — memory-safe at 10k rows (100M floats @ chunk=1000 is 4MB).
    chunk = 1000
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sim_block = vecs[start:end] @ vecs.T  # (chunk, N)
        # Upper-triangular per block
        for local_i in range(sim_block.shape[0]):
            global_i = start + local_i
            js = np.where(sim_block[local_i] >= threshold)[0]
            for j in js:
                if int(j) > global_i:  # avoid duplicates and self-comparison
                    pairs.append((global_i, int(j), float(sim_block[local_i, j])))
    return pairs
