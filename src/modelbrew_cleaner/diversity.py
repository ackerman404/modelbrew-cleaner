"""
Diversity subset selection via greedy facility location over embeddings.

Given a target N, pick N rows that maximally cover the embedding space —
useful when the user has too much data and wants a representative training
set. The algorithm is O(N_total * N_subset) in similarity computations which
is fine for datasets up to ~10k rows.

Approach: start empty, at each step add the row whose minimum distance to
the already-selected set is largest ("farthest-point sampling" — a classic
facility-location approximation).
"""
from __future__ import annotations

from typing import List

from modelbrew_cleaner import embeddings


def select_diverse_subset(rows, n: int) -> List[int]:
    """Return a list of row_index values forming a diverse subset of size n.

    Returns [] if embeddings unavailable or n >= len(rows).
    """
    if not rows or n <= 0:
        return []
    if n >= len(rows):
        return [r.row_index for r in rows]
    if not embeddings.is_available():
        return []

    import numpy as np
    try:
        vecs = embeddings.embed_rows(rows)
    except Exception:
        return []

    if vecs.shape[0] != len(rows):
        return []

    total = len(rows)
    # Start with the row closest to the global centroid (a stable anchor).
    centroid = vecs.mean(axis=0)
    dists_to_centroid = np.linalg.norm(vecs - centroid, axis=1)
    first = int(np.argmin(dists_to_centroid))
    selected_mask = np.zeros(total, dtype=bool)
    selected_mask[first] = True

    # min_dist[i] = distance from row i to the nearest already-selected row
    min_dist = np.linalg.norm(vecs - vecs[first], axis=1)
    min_dist[first] = -1.0  # mark as selected

    order = [first]
    for _ in range(n - 1):
        # Pick row whose min_dist is maximal (farthest from current subset).
        next_i = int(np.argmax(min_dist))
        if min_dist[next_i] < 0:
            break
        order.append(next_i)
        selected_mask[next_i] = True
        # Update min_dist for remaining rows: each must track its closest selected row.
        new_dists = np.linalg.norm(vecs - vecs[next_i], axis=1)
        # Mask out already-selected so they stay at -1
        old = min_dist.copy()
        min_dist = np.minimum(old, new_dists)
        min_dist[selected_mask] = -1.0

    return [rows[i].row_index for i in order]
