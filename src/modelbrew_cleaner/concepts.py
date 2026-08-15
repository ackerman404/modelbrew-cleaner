"""
Taught-concept scoring (Lilac-style).

A "concept" is a user-defined pattern, taught by providing positive and negative
example texts. We train a simple logistic regression over embeddings and then
score every row in the dataset. The UI can surface high-score / low-score rows
and the user can use concepts as filters (e.g. "remove rows scoring > 0.8 on
'off-brand tone'").

Concepts persist per-scan in memory; persistence to disk lives in storage.py
for a future turn.
"""
from __future__ import annotations

from typing import Dict, List

from modelbrew_cleaner import embeddings


class Concept:
    __slots__ = ("name", "clf")

    def __init__(self, name: str, clf):
        self.name = name
        self.clf = clf


def train_concept(name: str, positives: List[str], negatives: List[str]):
    """Train a binary classifier over embeddings. Returns a Concept or None on failure.

    Needs at least 3 examples on each side for meaningful separation.
    """
    if not embeddings.is_available():
        return None
    if len(positives) < 3 or len(negatives) < 3:
        return None
    try:
        from sklearn.linear_model import LogisticRegression
    except ImportError:
        return None

    try:
        vecs = embeddings.embed_texts(positives + negatives)
    except Exception:
        return None

    y = [1] * len(positives) + [0] * len(negatives)
    try:
        clf = LogisticRegression(max_iter=500, C=1.0, class_weight="balanced")
        clf.fit(vecs, y)
    except Exception:
        return None
    return Concept(name, clf)


def score_rows_with_concept(rows, concept: Concept) -> Dict[int, float]:
    """Score every row on the concept. Returns {row_index: probability}.

    Also mutates rows to store concept score in row.concept_scores[concept.name].
    """
    if concept is None or not embeddings.is_available() or not rows:
        return {}
    try:
        vecs = embeddings.embed_rows(rows)
        probs = concept.clf.predict_proba(vecs)[:, 1]
    except Exception:
        return {}

    out: Dict[int, float] = {}
    for row, p in zip(rows, probs):
        score = float(p)
        row.concept_scores[concept.name] = score
        out[row.row_index] = score
    return out
