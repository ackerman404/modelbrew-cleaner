from collections import Counter


def analyze_slices(rows):
    if not rows:
        return []

    slices = []

    # 1. Length buckets
    short = [r for r in rows if (r.token_estimate or 0) < 30]
    medium = [r for r in rows if 30 <= (r.token_estimate or 0) <= 200]
    long = [r for r in rows if (r.token_estimate or 0) > 200]
    for label, bucket in [("Short responses (<30 tokens)", short), ("Medium responses (30-200 tokens)", medium), ("Long responses (>200 tokens)", long)]:
        if len(bucket) >= 3:
            slices.append(_make_slice(label, bucket, rows))

    # 2. Issue-based slices
    issue_groups = {}
    for row in rows:
        for issue in row.issues:
            issue_groups.setdefault(issue.code, []).append(row)
    ISSUE_LABELS = {
        "gpt_slop": "GPT slop responses",
        "duplicate_near": "Near-duplicate rows",
        "duplicate_exact": "Exact duplicate rows",
        "placeholder_answer": "Placeholder answers",
        "too_short": "Very short responses",
        "html_noise": "Rows with HTML noise",
        "pii_email": "Rows with email addresses",
        "unfinished_response": "Unfinished responses",
        "duplicate_boilerplate": "Boilerplate responses",
    }
    for code, label in ISSUE_LABELS.items():
        group = issue_groups.get(code, [])
        if len(group) >= 2:
            slices.append(_make_slice(label, group, rows))

    # 3. Rows needing review
    review_rows = [r for r in rows if r.metadata.get("needs_review")]
    if review_rows:
        slices.append(_make_slice("Needs manual review", review_rows, rows))

    # 4. Low quality slice
    low_q = [r for r in rows if (r.quality_score or 100) < 50]
    if len(low_q) >= 2:
        slices.append(_make_slice("Low quality rows (score <50)", low_q, rows))

    # Sort by row count descending, take top 10
    slices.sort(key=lambda s: s["row_count"], reverse=True)
    return slices[:10]


def _make_slice(name, bucket, all_rows):
    scores = [r.quality_score for r in bucket if r.quality_score is not None]
    issue_codes = Counter(i.code for r in bucket for i in r.issues)
    top_issues = [code for code, _ in issue_codes.most_common(3)]
    return {
        "slice_name": name,
        "row_count": len(bucket),
        "pct_of_dataset": round(len(bucket) / max(len(all_rows), 1) * 100, 1),
        "avg_quality_score": round(sum(scores) / max(len(scores), 1), 1) if scores else None,
        "dominant_issues": top_issues,
    }
