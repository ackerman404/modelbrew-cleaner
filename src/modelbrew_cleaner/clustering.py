"""
Topic discovery via embeddings + HDBSCAN clustering (with K-means fallback).

HDBSCAN + UMAP is the 2024-25 semantic-clustering standard (BERTopic). Unlike
K-means it handles variable-density clusters and marks outliers (cluster_id=-1)
instead of force-assigning noise to a nearest centroid. K-means remains as a
fallback when UMAP/HDBSCAN aren't installed.

For each scan (opt-in), we embed rows, cluster them, and return:
  - cluster_id per row (stored on CanonicalRow.cluster_id; -1 = noise)
  - top-K representative rows per cluster
  - suggested human label (the most frequent meaningful tokens in the cluster)
  - share (fraction of dataset)
"""
from __future__ import annotations

import math
import os
from collections import Counter
from typing import List

from modelbrew_cleaner.schemas import Cluster
from modelbrew_cleaner.text_utils import extract_instruction
from modelbrew_cleaner import embeddings

# Above this row count, skip UMAP+HDBSCAN and use MiniBatchKMeans directly on
# raw embeddings. Context: 2026-04-24 SQL-7238 Clean-with-AI run — clustering
# stage alone took 486s on 7,238 rows, dominated by UMAP fit_transform. On that
# dataset size MiniBatchKMeans over 384-dim MiniLM vectors runs in ~5s and
# produces usable topic groupings (slightly worse cluster boundaries than
# HDBSCAN, but the stage is only used for UI-side topic summaries). Overridable
# via env so we can tune without a redeploy.
_FAST_CLUSTER_ROW_THRESHOLD = int(os.environ.get("CLEANER_CLUSTER_MAX_ROWS", "3000"))

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "i", "you", "we", "they", "he", "she", "it", "this", "that", "these", "those",
    "and", "or", "but", "if", "then", "else", "of", "on", "in", "for", "to", "with",
    "at", "by", "from", "as", "so", "do", "does", "did", "can", "could", "should",
    "would", "will", "shall", "may", "might", "have", "has", "had", "not", "no",
    "what", "which", "who", "whom", "where", "when", "why", "how", "my", "your",
    "our", "their", "its", "his", "her", "about", "into", "over", "under",
    "also", "more", "most", "other", "some", "such", "only", "very", "too", "much",
}


def cluster_rows(rows, cluster_count: int = 0) -> List[Cluster]:
    """Cluster rows. Returns list of Cluster metadata. Mutates rows in place
    (sets row.cluster_id). Returns [] if embeddings unavailable or <5 rows.
    """
    if len(rows) < 5 or not embeddings.is_available():
        return []

    import numpy as np

    k_hint = cluster_count if cluster_count > 0 else _suggest_k(len(rows))
    k_hint = max(2, min(k_hint, len(rows) // 2))

    labels = None
    method = "hdbscan"
    centroids = None
    vecs = None
    # Map row idx → its embedding (only populated for sampled rows on the
    # subsample fast path). Used to pick representative rows by centroid
    # distance without embedding the full dataset.
    sampled_vecs_by_idx = None

    # Large-dataset fast path: subsample-then-assign. The MiniLM embed pass on
    # 7k×384-dim vectors dominated runtime (~200s of 208s post-MiniBatchKMeans
    # on SQL-7238 2026-04-24). Embed only a random ~_FAST_CLUSTER_ROW_THRESHOLD
    # rows, fit centroids, then assign the rest by cheap keyword overlap so we
    # skip the embedding cost on the long tail. UI contract preserved: every
    # row still gets a cluster_id.
    if len(rows) > _FAST_CLUSTER_ROW_THRESHOLD:
        try:
            sample_n = _FAST_CLUSTER_ROW_THRESHOLD
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(len(rows), size=sample_n, replace=False)
            sample_idx_set = set(int(i) for i in sample_idx)
            sampled_rows = [rows[i] for i in sample_idx]
            sample_vecs = embeddings.embed_rows(sampled_rows)
            if sample_vecs.shape[0] != len(sampled_rows):
                raise RuntimeError("sample embed size mismatch")
            from sklearn.cluster import MiniBatchKMeans
            mbk = MiniBatchKMeans(
                n_clusters=k_hint,
                batch_size=1024,
                n_init=3,
                max_iter=100,
                random_state=42,
            )
            sample_labels = mbk.fit_predict(sample_vecs)
            centroids = mbk.cluster_centers_

            # Build per-cluster keyword sets from sampled rows for textual assign.
            cluster_keywords = _cluster_keyword_sets(sampled_rows, sample_labels)

            labels_full = np.empty(len(rows), dtype=np.int64)
            sampled_vecs_by_idx = {}
            # Map sample label slots back into the full label array.
            for slot, src_i in enumerate(sample_idx):
                labels_full[int(src_i)] = int(sample_labels[slot])
                sampled_vecs_by_idx[int(src_i)] = sample_vecs[slot]
            # Assign unsampled rows by keyword overlap; ties → cluster 0.
            for i in range(len(rows)):
                if i in sample_idx_set:
                    continue
                labels_full[i] = _assign_by_keywords(rows[i], cluster_keywords)
            labels = labels_full
            method = "minibatch_kmeans_subsample"
        except Exception:
            labels = None
            centroids = None
            sampled_vecs_by_idx = None

    # Fallback / small-dataset path: embed everything.
    if labels is None:
        try:
            vecs = embeddings.embed_rows(rows)
        except Exception:
            return []
        if vecs.shape[0] != len(rows):
            return []

        # Above-threshold MiniBatchKMeans fallback (when subsample path failed).
        if len(rows) > _FAST_CLUSTER_ROW_THRESHOLD:
            try:
                from sklearn.cluster import MiniBatchKMeans
                mbk = MiniBatchKMeans(
                    n_clusters=k_hint,
                    batch_size=1024,
                    n_init=3,
                    max_iter=100,
                    random_state=42,
                )
                labels = mbk.fit_predict(vecs)
                centroids = mbk.cluster_centers_
                method = "minibatch_kmeans"
            except Exception:
                labels = None

    # T5: Prefer HDBSCAN + UMAP; fall back to K-means if unavailable.
    if labels is None:
        labels = _cluster_hdbscan(vecs, k_hint)
    if labels is None:
        try:
            from sklearn.cluster import KMeans
        except ImportError:
            return []
        try:
            km = KMeans(n_clusters=k_hint, n_init=5, random_state=42)
            labels = km.fit_predict(vecs)
            centroids = km.cluster_centers_
            method = "kmeans"
        except Exception:
            return []

    for row, lbl in zip(rows, labels):
        row.cluster_id = int(lbl)

    # Build cluster metadata — skip the noise label (-1) from HDBSCAN.
    unique_ids = sorted(set(int(lbl) for lbl in labels) - {-1})
    clusters: List[Cluster] = []
    for cid in unique_ids:
        member_indices = [i for i, lbl in enumerate(labels) if int(lbl) == cid]
        if not member_indices:
            continue
        size = len(member_indices)
        # On the subsample path only sampled rows have embeddings — pick reps
        # from those. Falls back to first-3 members if the sample missed this
        # cluster entirely (rare, but possible for small clusters).
        if sampled_vecs_by_idx is not None:
            scored_idx = [i for i in member_indices if i in sampled_vecs_by_idx]
            if scored_idx:
                centroid = centroids[cid]
                dists = [(i, float(np.linalg.norm(sampled_vecs_by_idx[i] - centroid))) for i in scored_idx]
                dists.sort(key=lambda x: x[1])
                rep_indices = [rows[i].row_index for i, _ in dists[:3]]
            else:
                rep_indices = [rows[i].row_index for i in member_indices[:3]]
        else:
            # Representative rows = closest to cluster centroid (K-means) or medoid (HDBSCAN)
            if centroids is not None:
                centroid = centroids[cid]
            else:
                centroid = np.mean(vecs[member_indices], axis=0)
            dists = [(i, float(np.linalg.norm(vecs[i] - centroid))) for i in member_indices]
            dists.sort(key=lambda x: x[1])
            rep_indices = [rows[i].row_index for i, _ in dists[:3]]
        label = _label_cluster([rows[i] for i in member_indices])
        clusters.append(Cluster(
            cluster_id=cid,
            size=size,
            label=label,
            representative_row_indices=rep_indices,
            share=round(size / len(rows), 3),
        ))
    clusters.sort(key=lambda c: -c.size)

    # Stash the method on the first cluster so UI can tell users which ran.
    # Use __dict__ to avoid Pydantic strict-attr rejection on the model.
    if clusters:
        clusters[0].__dict__["_method"] = method
    return clusters


def _cluster_hdbscan(vecs, k_hint: int):
    """Run UMAP-reduced HDBSCAN on the embedding matrix.

    Returns an array of int labels (-1 = noise) or None if libs missing.
    min_cluster_size is derived from k_hint — larger k_hint = smaller clusters.
    """
    try:
        import hdbscan
    except ImportError:
        return None

    n = vecs.shape[0]
    # Expected cluster size — use k_hint as a soft target.
    min_cluster_size = max(3, min(50, n // max(k_hint, 2)))

    reduced = vecs
    try:
        import umap
        # UMAP to ~10 dims before HDBSCAN — HDBSCAN's distance metric struggles
        # above ~30 dims (curse of dimensionality). 384-dim MiniLM → 10-dim UMAP.
        target_dim = min(10, max(2, vecs.shape[1]))
        if vecs.shape[1] > target_dim and n > 15:
            try:
                reducer = umap.UMAP(
                    n_components=target_dim,
                    n_neighbors=min(15, max(2, n - 1)),
                    min_dist=0.0,
                    metric="cosine",
                    random_state=42,
                )
                reduced = reducer.fit_transform(vecs)
            except Exception:
                reduced = vecs
    except ImportError:
        # UMAP is the usual companion but HDBSCAN works without it; carry on.
        pass

    try:
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=max(2, min_cluster_size // 2),
            metric="euclidean",
            cluster_selection_method="eom",
        )
        labels = clusterer.fit_predict(reduced)
    except Exception:
        return None

    # Guard against pathological "everything is noise" outcomes where HDBSCAN
    # returns no real clusters. Fall back in that case.
    if len(set(int(x) for x in labels) - {-1}) == 0:
        return None
    return labels


def _suggest_k(n: int) -> int:
    # Rule of thumb: sqrt(n/2), clamped to [3, 20]
    return max(3, min(20, int(math.sqrt(max(n, 1) / 2))))


def _label_cluster(rows) -> str:
    """Pick the most distinctive short label for a cluster — top tokens from instructions."""
    tokens: Counter[str] = Counter()
    for r in rows:
        text = (extract_instruction(r) or "").lower()
        for tok in text.split():
            tok = "".join(c for c in tok if c.isalnum())
            if len(tok) >= 4 and tok not in STOPWORDS:
                tokens[tok] += 1
    if not tokens:
        return "unlabeled"
    top = [t for t, _ in tokens.most_common(3)]
    return " / ".join(top)


def _row_tokens(row) -> set:
    text = (extract_instruction(row) or "").lower()
    out = set()
    for tok in text.split():
        tok = "".join(c for c in tok if c.isalnum())
        if len(tok) >= 4 and tok not in STOPWORDS:
            out.add(tok)
    return out


def _cluster_keyword_sets(sampled_rows, sample_labels) -> dict:
    """Per-cluster top-TF token sets, used for keyword-based assignment of
    unsampled rows on the subsample fast path."""
    by_cluster: dict = {}
    for row, lbl in zip(sampled_rows, sample_labels):
        by_cluster.setdefault(int(lbl), []).append(row)
    out = {}
    for cid, members in by_cluster.items():
        counter: Counter[str] = Counter()
        for r in members:
            counter.update(_row_tokens(r))
        out[cid] = set(t for t, _ in counter.most_common(20))
    return out


def _assign_by_keywords(row, cluster_keywords: dict) -> int:
    """Assign a row to whichever cluster's keyword set has the most overlap.
    Ties (including zero overlap) → smallest cluster id."""
    toks = _row_tokens(row)
    best_cid = min(cluster_keywords.keys()) if cluster_keywords else 0
    best_overlap = -1
    for cid, kws in cluster_keywords.items():
        overlap = len(toks & kws)
        if overlap > best_overlap:
            best_overlap = overlap
            best_cid = cid
    return int(best_cid)
