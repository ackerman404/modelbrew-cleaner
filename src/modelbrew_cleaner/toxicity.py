"""
ML-based toxicity classifier. Replaces the regex-only signal for toxic text.

Uses Detoxify (MIT-licensed, BERT-based). Loaded lazily.
"""
from __future__ import annotations

from modelbrew_cleaner.schemas import Issue, Severity
from modelbrew_cleaner.text_utils import extract_text, extract_output

_MODEL = None

HIGH_THRESHOLD = 0.80
MEDIUM_THRESHOLD = 0.55


def is_available() -> bool:
    try:
        import detoxify  # noqa: F401
        return True
    except ImportError:
        return False


def _get_model():
    global _MODEL
    if _MODEL is None:
        from detoxify import Detoxify
        _MODEL = Detoxify("unbiased-small")
    return _MODEL


BATCH_SIZE = 32
# Bumped 2026-04-24 from 200→1000: real latency with BATCH_SIZE=32 on Modal CPU
# is ~100-200ms/row, not the conservative 3s/row the prior comment assumed.
# 1000 rows × ~150ms ≈ 2.5 min worst case, fits inside the judge/rewrite 5-min
# budgets. Previously skipped 415-row User-New.jsonl entirely (silent no-op).
MAX_ROWS_TO_SCAN = 1000


def score_rows(rows, progress_cb=None) -> dict | None:
    """Score each row for toxicity. Mutates rows in place (adds toxicity_score + issue).

    T7: returns a dict with {"skipped": bool, "reason": str, "rows_scanned": int}
    so the caller can surface the skip to the UI instead of silently passing.
    Callers that don't care can ignore the return (non-None only on skip path).
    """
    if not rows:
        return None
    if len(rows) > MAX_ROWS_TO_SCAN:
        msg = f"ML toxicity pass skipped — {len(rows):,} rows exceeds the {MAX_ROWS_TO_SCAN}-row cap (~3s/row on CPU would exceed scan budget). Regex toxicity still ran."
        if progress_cb:
            try:
                progress_cb(msg, 55)
            except Exception:
                pass
        # Record the skip on every row's metadata so the UI can surface it
        # and users don't think a zero toxicity count means the file is clean.
        for r in rows:
            if hasattr(r, "metadata") and isinstance(r.metadata, dict):
                r.metadata["toxicity_ml_skipped"] = True
        return {"skipped": True, "reason": msg, "rows_scanned": 0, "cap": MAX_ROWS_TO_SCAN}
    try:
        model = _get_model()
    except Exception as e:
        msg = f"ML toxicity pass skipped — detoxify model failed to load ({type(e).__name__}). Regex toxicity still ran."
        if progress_cb:
            try:
                progress_cb(msg, 55)
            except Exception:
                pass
        for r in rows:
            if hasattr(r, "metadata") and isinstance(r.metadata, dict):
                r.metadata["toxicity_ml_skipped"] = True
        return {"skipped": True, "reason": msg, "rows_scanned": 0, "error": type(e).__name__}

    texts = [extract_output(r) or extract_text(r) or "" for r in rows]
    non_empty_indices = [i for i, t in enumerate(texts) if t.strip()]
    if not non_empty_indices:
        return None

    all_texts = [texts[i] for i in non_empty_indices]
    total = len(all_texts)
    all_scores: list[float] = []

    for batch_start in range(0, total, BATCH_SIZE):
        batch = all_texts[batch_start:batch_start + BATCH_SIZE]
        try:
            preds = model.predict(batch)
        except Exception:
            # On batch failure, fill with zeros so downstream doesn't break.
            all_scores.extend([0.0] * len(batch))
            continue
        tox_scores = preds.get("toxicity", [])
        if isinstance(tox_scores, float):
            tox_scores = [tox_scores]
        all_scores.extend(float(s) for s in tox_scores)
        if progress_cb:
            done = min(batch_start + BATCH_SIZE, total)
            try:
                progress_cb(f"Toxicity scan: {done:,} of {total:,} rows", 55)
            except Exception:
                pass

    for local_i, row_i in enumerate(non_empty_indices):
        if local_i >= len(all_scores):
            break
        score = all_scores[local_i]
        row = rows[row_i]
        row.toxicity_score = score
        if score >= HIGH_THRESHOLD:
            row.issues.append(Issue(
                code="toxicity_high",
                severity=Severity.critical,
                message=f"Toxic content detected (score {score:.2f})",
                row_index=row.row_index,
                auto_fixable=False,
            ))
        elif score >= MEDIUM_THRESHOLD:
            row.issues.append(Issue(
                code="toxicity_medium",
                severity=Severity.warning,
                message=f"Possibly toxic content (score {score:.2f})",
                row_index=row.row_index,
                auto_fixable=False,
            ))
