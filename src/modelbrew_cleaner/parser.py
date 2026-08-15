import csv
import io
import json
from pathlib import Path
from modelbrew_cleaner.schemas import SourceFormat

BOM = "\ufeff"
MAX_LINE_BYTES = 1_048_576  # 1MB max per JSONL line
MAX_CSV_COLUMNS = 500


def parse_uploaded_file(path: str, filename: str):
    ext = Path(filename).suffix.lower()

    if ext == ".jsonl":
        return parse_jsonl(path), SourceFormat.jsonl
    if ext == ".json":
        return parse_json(path), SourceFormat.json
    if ext == ".csv":
        return parse_csv(path), SourceFormat.csv

    raise ValueError("Unsupported file type")


def parse_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read().lstrip(BOM).strip()

    # Detect JSON array mislabeled as .jsonl
    if content.startswith("["):
        try:
            parsed = json.loads(content)
            if isinstance(parsed, list):
                for i, obj in enumerate(parsed):
                    if isinstance(obj, dict):
                        obj["__line__"] = i + 1
                        obj["__was_json_array__"] = True
                    rows.append(obj if isinstance(obj, dict) else {"__line__": i + 1, "__raw__": str(obj), "__parse_error__": "invalid_jsonl"})
                return rows
        except json.JSONDecodeError:
            pass  # Fall through to line-by-line parsing

    for line_no, line in enumerate(content.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        if len(line) > MAX_LINE_BYTES:
            rows.append({"__line__": line_no, "__raw__": line[:500], "__parse_error__": "invalid_jsonl"})
            continue
        try:
            obj = json.loads(line)
            obj["__line__"] = line_no
            rows.append(obj)
        except Exception:
            rows.append({"__line__": line_no, "__raw__": line[:500], "__parse_error__": "invalid_jsonl"})
    return rows


def parse_json(path: str):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read().lstrip(BOM)
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, RecursionError):
        return [{"__line__": 1, "__raw__": content[:200], "__parse_error__": "invalid_jsonl"}]
    if isinstance(data, list):
        for i, obj in enumerate(data):
            if isinstance(obj, dict):
                obj["__line__"] = i + 1
        return data
    if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
        for i, obj in enumerate(data["data"]):
            if isinstance(obj, dict):
                obj["__line__"] = i + 1
        return data["data"]
    if isinstance(data, dict):
        data["__line__"] = 1
        return [data]
    # Scalar JSON (string, number, null, bool) — wrap as parse error
    return [{"__line__": 1, "__raw__": str(data)[:500], "__parse_error__": "invalid_jsonl"}]


def parse_csv(path: str):
    # Read content once, strip BOM
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as f:
        raw_content = f.read().lstrip(BOM)

    # Try comma first, fall back to semicolon, then tab
    # Only return multi-column results; single-column means wrong delimiter
    best = None
    for delimiter in [",", ";", "\t"]:
        try:
            sample = raw_content[:4096]
            if delimiter not in sample and delimiter != ",":
                continue
            reader = csv.DictReader(io.StringIO(raw_content), delimiter=delimiter)
            if reader.fieldnames and len(reader.fieldnames) > MAX_CSV_COLUMNS:
                return [{"__line__": 1, "__raw__": "", "__parse_error__": "invalid_jsonl"}]
            rows = [dict(row, __line__=i + 2) for i, row in enumerate(reader)]
            data_cols = [k for k in rows[0] if k != "__line__"] if rows else []
            if rows and len(data_cols) > 1:
                return rows
            if rows and best is None:
                best = rows  # Keep as fallback
        except Exception:
            continue

    if best is not None:
        return best

    # Final fallback with comma
    reader = csv.DictReader(io.StringIO(raw_content))
    return [dict(row, __line__=i + 2) for i, row in enumerate(reader)]
