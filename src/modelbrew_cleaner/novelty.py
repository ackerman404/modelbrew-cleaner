import hashlib
from rapidfuzz import fuzz


def _md5(text):
    return hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()


def compare_against_baseline(new_rows, baseline_rows, threshold=90):
    """Compare new dataset rows against a baseline training set."""

    baseline_hashes = set()
    baseline_texts = []
    for row in baseline_rows:
        text = _extract_text(row)
        baseline_hashes.add(_md5(text))
        baseline_texts.append(text)

    results = []
    for row in new_rows:
        text = _extract_text(row)
        h = _md5(text)

        if h in baseline_hashes:
            status = "duplicate_of_baseline"
        elif _is_near_match(text, baseline_texts, threshold):
            status = "likely_redundant"
        else:
            status = "novel"

        results.append({
            "row_index": row.row_index,
            "status": status,
        })

    novel = sum(1 for r in results if r["status"] == "novel")
    redundant = sum(1 for r in results if r["status"] == "likely_redundant")
    duplicate = sum(1 for r in results if r["status"] == "duplicate_of_baseline")

    return {
        "total_rows": len(results),
        "novel": novel,
        "likely_redundant": redundant,
        "duplicate_of_baseline": duplicate,
        "novelty_pct": round(novel / max(len(results), 1) * 100, 1),
        "rows": results,
    }


def _extract_text(row):
    parts = []
    if hasattr(row, "messages") and row.messages:
        parts = [f"{m.role}: {m.content}" for m in row.messages]
    else:
        for attr in ["instruction", "prompt", "input", "output", "completion", "text"]:
            val = getattr(row, attr, None)
            if val:
                parts.append(val)
    return " ".join(parts).lower().strip()[:2000]


def _is_near_match(text, baseline_texts, threshold):
    if not text:
        return False
    for bt in baseline_texts:
        if fuzz.ratio(text, bt) >= threshold:
            return True
    return False
