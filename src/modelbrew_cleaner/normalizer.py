import uuid
from difflib import SequenceMatcher
from modelbrew_cleaner.schemas import CanonicalRow, Message, TaskType
from modelbrew_cleaner.text_utils import extract_text as _extract_text_shared
# Preference-pair recogniser (DPO / SimPO). Imported here so the SFT-shaped
# detect_task_type / normalize_row stop tagging valid preference rows as
# `unrecognized_schema` (RT validation 2026-05-01: every D1 row hit that
# false positive). preference_pairs.py does not import normalizer, so there
# is no circular dependency.
from modelbrew_cleaner.preference_pairs import _extract_pair_fields

# Column alias map — the single most differentiated feature
# `q` and `a` are gated below in `_single_letter_qa_active` so they only fire
# when the row's only non-meta keys are exactly {q, a} (and optionally a few
# benign extras like `mode`). This prevents false positives on rows that
# happen to carry a `q:` field alongside canonical instruction/output.
INSTRUCTION_ALIASES = {"prompt", "question", "query", "input_text", "user_input", "human", "user", "text", "source", "request", "q"}
OUTPUT_ALIASES = {"response", "answer", "completion", "assistant", "model_output", "target", "reply", "generated", "result", "a"}
INPUT_ALIASES = {"context", "background", "document", "passage", "additional_info"}
MESSAGES_ALIASES = {"conversation", "conversations", "dialog", "dialogue", "turns", "chat"}
# Phase 5 — gold/reference answer columns. Kept distinct from INPUT_ALIASES so
# "reference" here means "ideal response", not "context document". "reference"
# was removed from INPUT_ALIASES for the same reason.
REFERENCE_ALIASES = {
    "reference", "reference_output", "reference_answer", "reference_response",
    "gold", "gold_answer", "gold_output", "ideal", "ideal_output",
    "expected_output", "expected_answer", "expected_response", "ground_truth",
}

# Internal keys to never fuzzy-match against
_SKIP_KEYS = {"__line__", "__raw__", "__parse_error__", "__was_json_array__", "id", "row_id", "index", "idx"}

# Single-letter aliases (`q`/`a`) only fire when the row is unambiguously
# a Q/A pair — otherwise rows that carry incidental `q:` fields would mis-map.
# Allowed companion keys are common metadata fields shipped by OS1 vault
# datasets (mode, source, type, ...).
_QA_BENIGN_COMPANIONS = {
    "mode", "source", "type", "category", "tags", "tag", "topic", "id",
    "row_id", "index", "idx", "metadata", "split", "language", "lang",
}
_SINGLE_LETTER_ALIASES = {"q", "a"}


def _single_letter_qa_active(row_keys) -> bool:
    """Return True if the row's only non-meta data keys are exactly {q, a}
    (with optional benign companions). Used to gate the single-letter q/a
    aliases so they don't false-positive on rows that happen to carry a
    `q:` field alongside canonical instruction/output."""
    data_keys = {
        k.lower() for k in row_keys
        if isinstance(k, str) and not k.startswith("__")
    }
    if not data_keys:
        return False
    # If any canonical instruction/output field is present, single-letter
    # aliases are explicitly DISABLED — the canonical fields win.
    canonical_blockers = {"instruction", "output", "prompt", "completion", "messages"}
    if data_keys & canonical_blockers:
        return False
    # Strip benign companions and require {q, a} as the remaining set.
    leftover = data_keys - _QA_BENIGN_COMPANIONS
    return leftover == {"q", "a"}


def _find_alias(row_keys, canonical_name, aliases):
    """Find a matching alias in the row keys, case-insensitive.

    Single-letter aliases (`q`, `a`) only fire when the row is unambiguously
    a Q/A pair (gated by `_single_letter_qa_active`).
    """
    lower_keys = {k.lower(): k for k in row_keys if k is not None}
    if canonical_name in lower_keys:
        return lower_keys[canonical_name]
    qa_active = _single_letter_qa_active(row_keys)
    for alias in aliases:
        if alias in _SINGLE_LETTER_ALIASES and not qa_active:
            continue
        if alias in lower_keys:
            return lower_keys[alias]
    return None


def _fuzzy_find_alias(row_keys, canonical_name, aliases):
    """Fuzzy-match column names when exact alias fails. Returns (original_key, matched_alias) or None."""
    # Single-letter aliases excluded from fuzzy matching — too short for
    # SequenceMatcher to discriminate (e.g. `qa` vs `q` would score 0.67,
    # but `qq` vs `q` would score 0.67 too; both noise).
    all_targets = ({canonical_name} | aliases) - _SINGLE_LETTER_ALIASES
    best_score = 0
    best_key = None
    for key in row_keys:
        if key is None or key.lower() in _SKIP_KEYS:
            continue
        k = key.lower().strip()
        for target in all_targets:
            score = SequenceMatcher(None, k, target).ratio()
            if score > best_score:
                best_score = score
                best_key = key
    if best_score >= 0.75:
        return best_key
    return None


def detect_task_type(rows) -> TaskType:
    # Sample up to 50 rows spread evenly across the file for better detection
    if len(rows) <= 50:
        sample = rows
    else:
        step = max(1, len(rows) // 50)
        sample = [rows[i] for i in range(0, len(rows), step)][:50]
    for row in sample:
        if not isinstance(row, dict):
            continue
        # Preference-pair detection runs FIRST. The pair recogniser handles 6
        # key variants (chosen/rejected, preferred/dispreferred, win/lose,
        # output_chosen/output_rejected, response_a/response_b, chosen_response
        # /rejected_response) so this catches DPO datasets regardless of which
        # convention the dataset uses. Must precede prompt+completion check —
        # some preference datasets carry both `prompt` and `completion` columns
        # alongside chosen/rejected, and we want the pair shape to win.
        if _extract_pair_fields(row) is not None:
            return TaskType.preference_pair
        lower_keys = {k.lower() for k in row.keys()}
        if "messages" in lower_keys or "conversations" in lower_keys:
            return TaskType.chat
        if any(a in lower_keys for a in MESSAGES_ALIASES):
            return TaskType.chat
        if "prompt" in lower_keys and "completion" in lower_keys:
            return TaskType.prompt_completion
        if "instruction" in lower_keys and "output" in lower_keys:
            return TaskType.instruction
        # Check aliases for instruction/output
        has_instruction = any(a in lower_keys for a in INSTRUCTION_ALIASES | {"instruction"})
        has_output = any(a in lower_keys for a in OUTPUT_ALIASES | {"output"})
        if has_instruction and has_output:
            return TaskType.instruction
        # Check nested single-key wrapper
        data_keys = [k for k in row if not k.startswith("__")]
        if len(data_keys) == 1 and isinstance(row[data_keys[0]], dict):
            inner_keys = {k.lower() for k in row[data_keys[0]]}
            if "messages" in inner_keys:
                return TaskType.chat
            inner_instr = any(a in inner_keys for a in INSTRUCTION_ALIASES | {"instruction"})
            inner_out = any(a in inner_keys for a in OUTPUT_ALIASES | {"output"})
            if inner_instr and inner_out:
                return TaskType.instruction
        # Fuzzy match as last resort at file level
        row_keys = set(row.keys())
        fuzzy_instr = _fuzzy_find_alias(row_keys, "instruction", INSTRUCTION_ALIASES)
        fuzzy_out = _fuzzy_find_alias(row_keys, "output", OUTPUT_ALIASES)
        if fuzzy_instr and fuzzy_out:
            return TaskType.instruction
    return TaskType.unknown


_TIKTOKEN_ENC = None


def _get_tiktoken_encoding():
    """Lazy-load cl100k_base encoding (GPT-4 / GPT-3.5 tokenizer). Returns None
    if tiktoken isn't installed; the word-count heuristic then takes over.
    cl100k_base is a reasonable default — the 7 target profiles we export to
    all use BPE with similar char/token ratios."""
    global _TIKTOKEN_ENC
    if _TIKTOKEN_ENC is not None:
        return _TIKTOKEN_ENC
    try:
        import tiktoken
        _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
        return _TIKTOKEN_ENC
    except Exception:
        # Leave _TIKTOKEN_ENC as None so future calls don't re-try.
        _TIKTOKEN_ENC = False
        return None


def estimate_tokens(text: str) -> int:
    """T10: tiktoken-accurate token count with graceful fallback.

    Prior word-count heuristic (len * 1.3) was off by 15-25% on dense prose
    and even more on code/jargon. Real tiktoken fixes length-budget warnings
    (schemas.MODELBREW_INSTRUCTION_MAX_CHARS, context_window checks)."""
    if not text:
        return 0
    enc = _get_tiktoken_encoding()
    if enc is not None and enc is not False:
        try:
            return len(enc.encode(text, disallowed_special=()))
        except Exception:
            pass
    # Fallback: word-count heuristic
    return int(len(text.split()) * 1.3)


def normalize_rows(rows, source_format, task_type, reference_column=None):
    return [
        normalize_row(row, idx, source_format, task_type, reference_column=reference_column)
        for idx, row in enumerate(rows)
    ]


def normalize_row(row, idx, source_format, task_type, reference_column=None):
    if not isinstance(row, dict):
        row = {"__raw__": str(row), "__parse_error__": "invalid_jsonl"}

    canonical = CanonicalRow(
        id=f"row_{uuid.uuid4().hex[:10]}",
        row_index=idx,
        source_format=source_format,
        task_type=task_type,
        raw=_clean_raw(row),
    )

    # Resolve the reference/gold column once, regardless of which normalization
    # path fires below. User-provided hint wins; falls back to alias match.
    ref_val = _resolve_reference(row, reference_column)
    if ref_val:
        canonical.reference_output = ref_val

    # Preserve parser metadata in metadata dict (raw gets cleaned)
    if row.get("__parse_error__"):
        canonical.metadata["parse_error"] = row["__parse_error__"]
    if row.get("__was_json_array__"):
        canonical.metadata["was_json_array"] = True

    row_keys = set(row.keys())

    # Preference-pair (DPO / SimPO) — must run BEFORE the prompt/completion
    # branch since the pair shape often carries `prompt` alongside `chosen`
    # and `rejected`. Stringifies any non-string values (TRL messages-array
    # chosen/rejected) the same way `_coerce_str` does so downstream string-
    # only validators don't crash. The 6-variant recogniser in
    # preference_pairs._extract_pair_fields means non-canonical column names
    # (preferred/dispreferred, win/lose, …) all land here instead of falling
    # through to `unrecognized_schema`.
    pair_fields = _extract_pair_fields(row)
    if pair_fields is not None:
        prompt_val, chosen_val, rejected_val, _ck, _rk = pair_fields
        canonical.prompt = _pair_to_str(prompt_val) if prompt_val else None
        canonical.chosen = _pair_to_str(chosen_val)
        canonical.rejected = _pair_to_str(rejected_val)
        # TRL messages-array shape (chosen/rejected as List[Message]) is
        # canonical for HH-RLHF and many TRL-native datasets. Mark it so the
        # /preferences endpoint can pick the right joiner, and skip the
        # `wrong_type` flag (RT validation 2026-05-01 D2 saw 200 false-
        # positive `wrong_type` warnings dragging format_score to 20).
        if isinstance(chosen_val, list) or isinstance(rejected_val, list):
            canonical.metadata["preference_pair_format"] = "trl_messages"
        canonical.task_type = TaskType.preference_pair
        _estimate_row_tokens(canonical)
        return canonical

    # Chat: messages array
    messages_key = _find_alias(row_keys, "messages", MESSAGES_ALIASES)
    if messages_key and isinstance(row.get(messages_key), list):
        # Flag if row has both messages and instruction/output keys
        lower_row = {k.lower() for k in row if k is not None}
        has_instruction = bool(lower_row & ({"instruction", "output"} | INSTRUCTION_ALIASES | OUTPUT_ALIASES))
        has_prompt = "prompt" in lower_row or "completion" in lower_row
        if has_instruction or has_prompt:
            canonical.metadata["dual_format"] = True

        msgs = row[messages_key]
        # Detect OpenAI-style (role/content) vs ShareGPT-style (from/value)
        if msgs and isinstance(msgs[0], dict):
            if "from" in msgs[0] or "value" in msgs[0]:
                # ShareGPT format
                canonical.messages = [
                    Message(
                        role=_map_sharegpt_role(m.get("from", "")),
                        content=m.get("value", ""),
                    )
                    for m in msgs if isinstance(m, dict)
                ]
                canonical.metadata["sharegpt_format"] = True
                canonical.task_type = TaskType.chat
            else:
                # Standard messages format
                canonical.messages = [
                    Message(role=m.get("role", ""), content=m.get("content", ""))
                    for m in msgs if isinstance(m, dict)
                ]
                canonical.task_type = TaskType.chat
        else:
            # Empty or non-dict messages — don't mark as chat
            canonical.task_type = TaskType.unknown
        _estimate_row_tokens(canonical)
        return canonical

    # Prompt/completion (both present directly)
    if "prompt" in row and "completion" in row:
        canonical.prompt = _coerce_str(row.get("prompt"), "prompt", canonical)
        canonical.completion = _coerce_str(row.get("completion"), "completion", canonical)
        canonical.task_type = TaskType.prompt_completion
        _estimate_row_tokens(canonical)
        return canonical

    # Instruction/output (direct keys — only if BOTH present, or fill via alias)
    if "instruction" in row and "output" in row:
        canonical.instruction = _coerce_str(row.get("instruction"), "instruction", canonical)
        canonical.input = _coerce_str(row.get("input"), "input", canonical)
        canonical.output = _coerce_str(row.get("output"), "output", canonical)
        canonical.task_type = TaskType.instruction
        _estimate_row_tokens(canonical)
        return canonical
    if "instruction" in row:
        out_key = _find_alias(row_keys, "output", OUTPUT_ALIASES)
        if out_key:
            input_key = _find_alias(row_keys, "input", INPUT_ALIASES)
            canonical.instruction = _coerce_str(row.get("instruction"), "instruction", canonical)
            canonical.output = _coerce_str(row.get(out_key), "output", canonical)
            canonical.input = _coerce_str(row.get(input_key), "input", canonical) if input_key else None
            canonical.task_type = TaskType.instruction
            _estimate_row_tokens(canonical)
            return canonical
    if "output" in row:
        instr_key = _find_alias(row_keys, "instruction", INSTRUCTION_ALIASES)
        if instr_key:
            input_key = _find_alias(row_keys, "input", INPUT_ALIASES)
            canonical.instruction = _coerce_str(row.get(instr_key), "instruction", canonical)
            canonical.output = _coerce_str(row.get("output"), "output", canonical)
            canonical.input = _coerce_str(row.get(input_key), "input", canonical) if input_key else None
            canonical.task_type = TaskType.instruction
            _estimate_row_tokens(canonical)
            return canonical

    # Column alias mapping for CSV/unknown columns
    instr_key = _find_alias(row_keys, "instruction", INSTRUCTION_ALIASES)
    out_key = _find_alias(row_keys, "output", OUTPUT_ALIASES)

    if instr_key and out_key:
        input_key = _find_alias(row_keys, "input", INPUT_ALIASES)
        canonical.instruction = _coerce_str(row.get(instr_key), "instruction", canonical)
        canonical.output = _coerce_str(row.get(out_key), "output", canonical)
        canonical.input = _coerce_str(row.get(input_key), "input", canonical) if input_key else None
        canonical.task_type = TaskType.instruction
        _estimate_row_tokens(canonical)
        return canonical

    # Check if it looks like prompt/completion via aliases
    prompt_key = _find_alias(row_keys, "prompt", INSTRUCTION_ALIASES)
    completion_key = _find_alias(row_keys, "completion", OUTPUT_ALIASES)
    if prompt_key and completion_key:
        canonical.prompt = _coerce_str(row.get(prompt_key), "prompt", canonical)
        canonical.completion = _coerce_str(row.get(completion_key), "completion", canonical)
        canonical.task_type = TaskType.prompt_completion
        _estimate_row_tokens(canonical)
        return canonical

    # Fuzzy column matching — rescue rows with near-miss column names
    fuzzy_instr = _fuzzy_find_alias(row_keys, "instruction", INSTRUCTION_ALIASES)
    fuzzy_out = _fuzzy_find_alias(row_keys, "output", OUTPUT_ALIASES)
    if fuzzy_instr and fuzzy_out:
        fuzzy_input = _fuzzy_find_alias(row_keys, "input", INPUT_ALIASES)
        canonical.instruction = _coerce_str(row.get(fuzzy_instr), "instruction", canonical)
        canonical.output = _coerce_str(row.get(fuzzy_out), "output", canonical)
        canonical.input = _coerce_str(row.get(fuzzy_input), "input", canonical) if fuzzy_input else None
        canonical.task_type = TaskType.instruction
        canonical.metadata["fuzzy_matched_columns"] = {fuzzy_instr: "instruction", fuzzy_out: "output"}
        _estimate_row_tokens(canonical)
        return canonical

    # Nested object unwrapping — {"data": {"instruction": ..., "output": ...}}
    unwrapped = _try_unwrap_nested(row)
    if unwrapped:
        return normalize_row(unwrapped, idx, source_format, task_type)

    # Single-field rescue — rows with one text field used as instruction
    single_val = _try_single_field(row)
    if single_val:
        canonical.instruction = single_val
        canonical.output = ""
        canonical.task_type = TaskType.instruction
        canonical.metadata["single_field_rescue"] = True
        _estimate_row_tokens(canonical)
        return canonical

    # Unrecognized schema — validator will emit the issue (normalizer issues get wiped by scan)
    canonical.task_type = TaskType.unknown
    _estimate_row_tokens(canonical)
    return canonical


def _estimate_row_tokens(row):
    text = _extract_text_shared(row)
    row.token_estimate = estimate_tokens(text)


def _try_single_field(row):
    """Rescue rows with a single usable text field (e.g., {"text": "..."})."""
    data_keys = [k for k in row if k is not None and not k.startswith("__")]
    if len(data_keys) != 1:
        return None
    val = row[data_keys[0]]
    if isinstance(val, str) and len(val.strip()) >= 10:
        return val.strip()
    return None


def _pair_to_str(value):
    """Stringify a preference-pair value (prompt / chosen / rejected) WITHOUT
    flagging `wrong_type`. TRL preference datasets often carry chosen/rejected
    as List[{role, content}] messages-arrays — that's a canonical format, not
    a type bug. Joins with role boundaries preserved so downstream length /
    judge passes still see the assistant content."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        # TRL messages-array: each item has role + content. Fall back to
        # generic stringify if the items aren't dicts (e.g. list of strings).
        parts = []
        for item in value:
            if isinstance(item, dict):
                role = item.get("role") or item.get("from") or ""
                content = item.get("content") or item.get("value") or ""
                parts.append(f"[{role}] {content}" if role else str(content))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    if isinstance(value, dict):
        import json as _json
        return _json.dumps(value, ensure_ascii=False)
    return str(value)


def _coerce_str(value, field_name, canonical):
    """Coerce non-string values to string, flagging in metadata for validator."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    # Serialize complex types (lists/dicts) to readable text
    if isinstance(value, list):
        canonical.metadata.setdefault("wrong_type_fields", []).append(field_name)
        return " ".join(str(item) for item in value)
    if isinstance(value, dict):
        import json
        canonical.metadata.setdefault("wrong_type_fields", []).append(field_name)
        return json.dumps(value, ensure_ascii=False)
    canonical.metadata.setdefault("wrong_type_fields", []).append(field_name)
    return str(value)


def _clean_raw(row):
    """Remove internal parser metadata keys from raw storage."""
    return {k: v for k, v in row.items() if k is not None and not k.startswith("__")}


def _resolve_reference(row, user_hint=None):
    """Find the gold/reference answer for this row. User hint (column name from
    the wizard) wins; otherwise fall back to REFERENCE_ALIASES. Returns a
    non-empty string or None. Nested rows are unwrapped the same way normalize_row
    unwraps them so a wrapped {"data": {"reference": ...}} still resolves."""
    if not isinstance(row, dict):
        return None
    # Unwrap single-key wrappers so reference columns inside {"data": {...}} work.
    data_keys = [k for k in row if k is not None and not k.startswith("__")]
    if len(data_keys) == 1 and isinstance(row[data_keys[0]], dict):
        inner = row[data_keys[0]]
        return _resolve_reference(inner, user_hint)

    row_keys = set(row.keys())
    # User-supplied column name wins (case-insensitive match).
    if user_hint:
        hint_low = user_hint.strip().lower()
        for key in row_keys:
            if isinstance(key, str) and key.lower() == hint_low:
                val = row.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    # Fall back to alias match.
    ref_key = _find_alias(row_keys, "reference_output", REFERENCE_ALIASES)
    if ref_key:
        val = row.get(ref_key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _try_unwrap_nested(row):
    """Unwrap single-key wrapper objects like {"data": {"instruction": ..., "output": ...}}."""
    data_keys = [k for k in row if k is not None and not k.startswith("__")]
    if len(data_keys) != 1:
        return None
    inner = row[data_keys[0]]
    if not isinstance(inner, dict):
        return None
    # Preserve parser metadata
    result = dict(inner)
    for k, v in row.items():
        if k is not None and k.startswith("__"):
            result[k] = v
    return result


def _map_sharegpt_role(value: str) -> str:
    value = (value or "").strip().lower()
    mapping = {
        "human": "user",
        "user": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "system": "system",
        "tool": "tool",
    }
    return mapping.get(value, value)
