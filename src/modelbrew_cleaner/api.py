"""Public convenience API: parse → normalize → validate → export in one call.

The hosted ModelBrew service wires these stages through its own job layer;
this module is the standalone equivalent for library users.
"""
from __future__ import annotations

from modelbrew_cleaner.exporters import export_rows
from modelbrew_cleaner.normalizer import detect_task_type, normalize_rows
from modelbrew_cleaner.parser import parse_csv, parse_json, parse_jsonl
from modelbrew_cleaner.schemas import Severity, SourceFormat
from modelbrew_cleaner.validators import run_validations

_PARSERS = {
    ".jsonl": (parse_jsonl, SourceFormat.jsonl),
    ".json": (parse_json, SourceFormat.json),
    ".csv": (parse_csv, SourceFormat.csv),
}


def clean_rows(raw_rows, source_format=SourceFormat.jsonl, target_profile="modelbrew", options=None):
    """Validate a list of raw dict rows. Returns annotated CanonicalRow list."""
    task_type = detect_task_type(raw_rows)
    rows = normalize_rows(raw_rows, source_format, task_type)
    return run_validations(rows, target_profile, options=options)


def clean_file(path: str, target_profile: str = "modelbrew", options=None):
    """Parse and validate a .jsonl/.json/.csv dataset file.

    Returns annotated CanonicalRow list; each row carries `.issues`
    (code, severity, message, suggested_fix).
    """
    suffix = "." + str(path).rsplit(".", 1)[-1].lower()
    if suffix not in _PARSERS:
        raise ValueError(f"unsupported file type {suffix!r}; expected one of {sorted(_PARSERS)}")
    parser, source_format = _PARSERS[suffix]
    return clean_rows(parser(str(path)), source_format, target_profile, options)


def issue_summary(rows):
    """Count issues by severity across annotated rows."""
    counts = {Severity.critical: 0, Severity.warning: 0, Severity.suggestion: 0}
    for row in rows:
        for issue in row.issues:
            counts[issue.severity] = counts.get(issue.severity, 0) + 1
    return {sev.value: n for sev, n in counts.items()}


def export_clean(rows, target_profile: str = "modelbrew", drop_critical_rows: bool = True):
    """Export validated rows, dropping critical-severity rows by default.

    Returns the exported file content as a string (JSONL for most profiles).
    """
    payload, _filename, _mime = export_rows(rows, target_profile, drop_critical_rows=drop_critical_rows)
    return payload.decode("utf-8-sig") if payload[:3] == b"\xef\xbb\xbf" else payload.decode("utf-8")
