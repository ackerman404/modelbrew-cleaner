"""Validate tool-call / function-calling SFT rows.

Agentic-SFT datasets encode tool use as messages with role 'tool' and JSON
content, or assistant messages with tool_calls arrays. Common failure modes:
  1. Malformed JSON in tool content
  2. Missing required arguments vs the declared tool schema
  3. Wrong-type arguments (string when int expected, etc.)
  4. Tool name that doesn't match any declared tool
  5. Call/response pairing broken — tool response with no preceding call
  6. Arguments reference undefined variables ($undefined.x style)

No LLM calls — pure Python JSON + schema validation. Free tier.

Public API:
    validate_tool_call_row(row, tool_schemas=None) -> list[ToolCallIssue]
    validate_rows(rows, tool_schemas=None) -> mutates rows (appends issues)

Tool schemas are optional. Passing None still catches malformed JSON, missing
'name' fields, and orphan tool responses — everything schema-independent.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class ToolCallIssue:
    code: str          # malformed_tool_json | missing_tool_name | unknown_tool | missing_required_arg |
                       # wrong_arg_type | orphan_tool_response | undefined_variable_ref
    message: str
    where: str         # "messages[2].tool_calls[0]" style pointer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_tool_calls(assistant_msg) -> list[dict]:
    """Extract tool_calls from an assistant message. Handles both OpenAI-style
    (tool_calls: [{function: {name, arguments_json}}]) and the simpler
    Anthropic-style (tool_use blocks). Returns list of {name, arguments}."""
    raw_calls = getattr(assistant_msg, "tool_calls", None) or []
    out: list[dict] = []
    for call in raw_calls:
        # OpenAI-style nested
        if isinstance(call, dict):
            fn = call.get("function") or {}
            name = fn.get("name") or call.get("name")
            args_raw = fn.get("arguments") or call.get("arguments")
        else:
            # Anthropic-style dataclass / object
            name = getattr(call, "name", None)
            args_raw = getattr(call, "arguments", None) or getattr(call, "input", None)
        if isinstance(args_raw, str):
            try:
                args = json.loads(args_raw)
            except Exception:
                args = {"__parse_error__": args_raw[:200]}
        else:
            args = args_raw or {}
        out.append({"name": name, "arguments": args})
    return out


def _check_arg_types(args: dict, schema: dict, pointer: str) -> list[ToolCallIssue]:
    """Shallow JSON-schema-style arg validation. Supports the common subset
    (type, required). Does not implement full JSON Schema draft compliance —
    enough to catch the 80% of real tool-call errors cheaply."""
    issues: list[ToolCallIssue] = []
    properties = schema.get("properties") or {}
    required = schema.get("required") or []

    for req_key in required:
        if req_key not in args:
            issues.append(ToolCallIssue(
                code="missing_required_arg",
                message=f"Tool call missing required argument '{req_key}'",
                where=pointer,
            ))

    for key, value in args.items():
        if key not in properties:
            continue
        expected = properties[key].get("type")
        if not expected:
            continue
        if not _type_matches(value, expected):
            issues.append(ToolCallIssue(
                code="wrong_arg_type",
                message=f"Arg '{key}' has value {value!r}; expected {expected}",
                where=pointer,
            ))
    return issues


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    # Unknown type — don't false-positive.
    return True


_UNDEFINED_REF_MARKERS = ("$undefined", "{{undefined", "{undefined")


def _has_undefined_variable_ref(value: Any) -> bool:
    if isinstance(value, str):
        lc = value.lower()
        return any(marker in lc for marker in _UNDEFINED_REF_MARKERS)
    if isinstance(value, dict):
        return any(_has_undefined_variable_ref(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_undefined_variable_ref(v) for v in value)
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_tool_call_row(
    row,
    tool_schemas: Optional[Dict[str, dict]] = None,
) -> List[ToolCallIssue]:
    """Return a list of tool-call issues for one row. If the row isn't a chat
    row, or has no tool-call messages, returns [] (silent no-op).

    `tool_schemas` is an optional {tool_name: {type: object, properties, required}}
    map. Without it we still catch malformed JSON, missing names, and orphan
    responses."""
    issues: List[ToolCallIssue] = []

    messages = getattr(row, "messages", None)
    if not messages:
        return issues

    # Track last assistant-message tool_call names so we can pair tool responses.
    last_call_names: set[str] = set()

    for i, m in enumerate(messages):
        role = getattr(m, "role", None)
        if role == "assistant":
            calls = _parse_tool_calls(m)
            if not calls:
                continue
            current_call_names: set[str] = set()
            for j, call in enumerate(calls):
                pointer = f"messages[{i}].tool_calls[{j}]"
                name = call.get("name")
                args = call.get("arguments") or {}

                if not name:
                    issues.append(ToolCallIssue(
                        code="missing_tool_name",
                        message="Tool call has no name",
                        where=pointer,
                    ))
                else:
                    current_call_names.add(name)

                if isinstance(args, dict) and "__parse_error__" in args:
                    issues.append(ToolCallIssue(
                        code="malformed_tool_json",
                        message=f"Tool arguments are not valid JSON: {args['__parse_error__'][:120]}",
                        where=pointer,
                    ))
                    continue

                if _has_undefined_variable_ref(args):
                    issues.append(ToolCallIssue(
                        code="undefined_variable_ref",
                        message="Tool call arguments reference an undefined variable (e.g. $undefined.*)",
                        where=pointer,
                    ))

                if tool_schemas is not None and name:
                    if name not in tool_schemas:
                        issues.append(ToolCallIssue(
                            code="unknown_tool",
                            message=f"Tool '{name}' is not declared in the provided schema",
                            where=pointer,
                        ))
                    else:
                        issues.extend(_check_arg_types(args, tool_schemas[name], pointer))

            last_call_names |= current_call_names

        elif role == "tool":
            # Tool responses must follow an assistant tool_call.
            pointer = f"messages[{i}]"
            if not last_call_names:
                issues.append(ToolCallIssue(
                    code="orphan_tool_response",
                    message="Tool response has no preceding assistant tool_call",
                    where=pointer,
                ))

            # Tool content should be valid JSON when it starts with { or [.
            content = (getattr(m, "content", "") or "").strip()
            if content and content[0] in "{[":
                try:
                    json.loads(content)
                except Exception:
                    issues.append(ToolCallIssue(
                        code="malformed_tool_json",
                        message="Tool response content looks like JSON but does not parse",
                        where=pointer,
                    ))

    return issues


def validate_rows(rows, tool_schemas: Optional[Dict[str, dict]] = None) -> Dict[int, int]:
    """Run validate_tool_call_row across a list of rows; mutate each row to
    append issues; return {row_index: issue_count} for the caller (useful in
    progress reporting).

    Maps ToolCallIssue -> modelbrew_cleaner.schemas.Issue with code 'tool_call_*'
    (prefixed so existing issue-code aggregators bucket them together).
    """
    from modelbrew_cleaner.schemas import Issue, Severity

    severity_by_code = {
        "malformed_tool_json": Severity.critical,
        "missing_tool_name": Severity.critical,
        "unknown_tool": Severity.warning,
        "missing_required_arg": Severity.critical,
        "wrong_arg_type": Severity.critical,  # wrong type breaks the call as hard as a missing arg
        "orphan_tool_response": Severity.warning,
        "undefined_variable_ref": Severity.warning,
    }

    counts: Dict[int, int] = {}
    for row in rows:
        row_issues = validate_tool_call_row(row, tool_schemas=tool_schemas)
        counts[row.row_index] = len(row_issues)
        for ti in row_issues:
            row.issues.append(Issue(
                code=f"tool_call_{ti.code}",
                severity=severity_by_code.get(ti.code, Severity.warning),
                message=f"{ti.message} ({ti.where})",
                row_index=row.row_index,
                auto_fixable=False,
            ))
    return counts
