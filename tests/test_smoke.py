"""End-to-end smoke: parse a deliberately dirty JSONL, validate, export.

The sample dataset plants: an exact dupe (rows 0/1), a near-dupe (row 2),
PII (row 3: SSN + email), an empty instruction (row 4), an empty output
(row 5), a prompt-injection string (row 7), and a truncated output (row 10).
"""
from pathlib import Path

from modelbrew_cleaner import Severity, clean_file, export_clean, issue_summary

SAMPLE = Path(__file__).parent / "sample_data" / "sample.jsonl"


def validated_rows():
    return clean_file(str(SAMPLE))


def test_finds_planted_issues():
    rows = validated_rows()
    codes = {i.code for r in rows for i in r.issues}
    assert codes, "cleaner found nothing on a deliberately dirty dataset"
    assert any("dup" in c for c in codes), f"no duplicate issue in {codes}"
    summary = issue_summary(rows)
    assert summary["critical"] > 0, f"no critical issues: {summary}"


def test_empty_fields_are_critical():
    rows = validated_rows()
    for idx in (4, 5):  # empty instruction / empty output
        sevs = [i.severity for i in rows[idx].issues]
        assert Severity.critical in sevs, f"row {idx} not flagged critical: {rows[idx].issues}"


def test_pii_row_flagged():
    rows = validated_rows()
    hits = [
        i for i in rows[3].issues
        if any(k in (i.code + i.message).lower() for k in ("pii", "ssn", "email", "social"))
    ]
    assert hits, f"PII row not flagged; issues: {[i.code for i in rows[3].issues]}"


def test_export_drops_critical_rows():
    rows = validated_rows()
    critical_idx = {r.row_index for r in rows if any(i.severity == Severity.critical for i in r.issues)}
    assert critical_idx, "expected at least one critical row in the sample"
    exported = export_clean(rows)
    text = exported if isinstance(exported, str) else str(exported)
    # the empty-instruction row (critical) must not survive export
    assert "apple a day" not in text


def test_clean_rows_have_no_critical():
    rows = validated_rows()
    for idx in (8, 11):  # Paris fact, list-vs-tuple — clean rows
        sevs = [i.severity for i in rows[idx].issues]
        assert Severity.critical not in sevs, f"clean row {idx} flagged critical: {rows[idx].issues}"
