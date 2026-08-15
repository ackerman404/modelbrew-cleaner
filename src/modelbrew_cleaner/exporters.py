import json


DUPLICATE_CODES = {"duplicate_exact", "duplicate_near", "duplicate_semantic"}

# B2: severity rank — higher number = more severe. The threshold semantics
# is "drop if max issue severity >= threshold". So a "warning" floor (rank 2)
# drops both critical AND warning rows; a "critical" floor (rank 3) drops
# only critical rows (today's behavior).
_SEVERITY_RANK = {"critical": 3, "warning": 2, "suggestion": 1}

# WAVE1 S2.2 P1-3: fail-CLOSED rank for any severity value the gate doesn't
# recognize. Pre-fix the per-issue lookup defaulted to 0, which guaranteed
# the row's max-rank stayed below any threshold — a future detector emitting
# `severity="info"` (or a forged scan blob loaded from libsql with a stale
# severity vocabulary) would slip every floor. 99 is above any legitimate
# threshold so unknown severities DROP rather than slip through.
_UNKNOWN_SEVERITY_RANK = 99


def export_rows(rows, target_profile, drop_critical_rows=True, drop_duplicate_rows=False, deleted_row_indices=None, include_bom=False, min_severity=None):
    deleted = set(deleted_row_indices or [])
    profile = target_profile if isinstance(target_profile, str) else target_profile.value

    # WAVE1 S2.2 P1-8 (Expert Cleaner P2-1): the severity filter used to be
    # gated entirely on `drop_critical_rows`, which made `min_severity`
    # silently no-op when the user passed `drop_critical_rows=False,
    # min_severity="warning"` expecting a warning floor. Naming surprise —
    # `min_severity` semantically means "drop rows at or above this
    # severity" and shouldn't depend on the master switch.
    #
    # Decoupled semantics:
    #   - explicit user min_severity → filter ALWAYS fires (regardless of
    #     drop_critical_rows). This is the new correct behavior.
    #   - drop_critical_rows=True → filter fires using the effective
    #     threshold (explicit user value, or shape-aware default).
    #   - drop_critical_rows=False AND user min_severity is None → filter
    #     no-ops (preserves the explicit "I don't want filtering" intent
    #     and the existing test contract for that combination).
    user_min_severity = min_severity
    # B2 shape-aware default for the drop_critical_rows=True path. RT D2
    # HH-RLHF P0: critical-only filter shipped 160/200 judge-flagged "bad"
    # pair rows. Pair shapes are extra sensitive — a single warning-severity
    # row (polarity_uncertain, likely_mislabeled, etc.) poisons DPO/SimPO.
    # SFT profiles keep today's critical-only behavior to avoid gutting
    # corpora (RT verdict).
    if min_severity is None:
        min_severity = "warning" if profile == "preference_pair" else "critical"
    threshold = _SEVERITY_RANK.get(min_severity, 3)
    severity_filter_active = drop_critical_rows or (user_min_severity is not None)

    filtered = []
    for row in rows:
        if row.row_index in deleted:
            continue
        if severity_filter_active:
            max_sev = max(
                (_SEVERITY_RANK.get(getattr(i.severity, "value", i.severity), _UNKNOWN_SEVERITY_RANK)
                 for i in row.issues),
                default=0,
            )
            if max_sev >= threshold:
                continue
        if drop_duplicate_rows and any(i.code in DUPLICATE_CODES for i in row.issues):
            continue
        filtered.append(row)

    if not filtered:
        return b"", "empty_export.jsonl", "application/x-ndjson"

    def _encode(text):
        return text.encode("utf-8-sig") if include_bom else text.encode("utf-8")

    if profile == "modelbrew":
        lines = _export_as_modelbrew(filtered)
        return _encode("\n".join(lines)), "cleaned_modelbrew.jsonl", "application/x-ndjson"

    if profile == "openai_chat":
        lines = _export_as_chat(filtered)
        return _encode("\n".join(lines)), "cleaned_openai_chat.jsonl", "application/x-ndjson"

    if profile == "azure_openai_chat":
        lines = _export_as_chat(filtered)
        return _encode("\n".join(lines)), "cleaned_azure_openai_chat.jsonl", "application/x-ndjson"

    if profile == "prompt_completion":
        lines = _export_as_prompt_completion(filtered)
        return _encode("\n".join(lines)), "cleaned_prompt_completion.jsonl", "application/x-ndjson"

    if profile == "alpaca":
        lines = _export_as_alpaca(filtered)
        return _encode("\n".join(lines)), "cleaned_alpaca.jsonl", "application/x-ndjson"

    if profile == "hf_messages":
        lines = _export_as_hf_messages(filtered)
        return _encode("\n".join(lines)), "cleaned_hf_messages.jsonl", "application/x-ndjson"

    if profile == "hf_text":
        lines = _export_as_hf_text(filtered)
        return _encode("\n".join(lines)), "cleaned_hf_text.jsonl", "application/x-ndjson"

    if profile == "preference_pair":
        lines = _export_as_preference_pair(filtered)
        return _encode("\n".join(lines)), "cleaned_preference_pair.jsonl", "application/x-ndjson"

    raise ValueError(f"Unsupported export target: {profile}")


def _export_as_preference_pair(rows):
    """Emit {prompt, chosen, rejected} JSONL — preserves preference-pair
    shape for SimPO / DPO consumers.

    Rows that lack a usable preference triple (no prompt+chosen+rejected and
    no messages-array equivalent) are skipped silently rather than flattened.
    The route surface defaults to this profile for scans whose
    `detected_task_type=preference_pair`, so a user uploading {prompt,
    chosen, rejected} gets {prompt, chosen, rejected} back, not the
    SFT-flattened {instruction, output} the modelbrew profile produces."""
    lines = []
    for row in rows:
        prompt = (row.prompt or "").strip()
        chosen = (getattr(row, "chosen", None) or "").strip()
        rejected = (getattr(row, "rejected", None) or "").strip()

        # Messages-array preference rows: pull last user as prompt and
        # the chosen/rejected siblings if present (TRL-style storage).
        if not (prompt and chosen and rejected) and row.messages:
            users = [m.content for m in row.messages if m.role == "user" and (m.content or "").strip()]
            if users and not prompt:
                prompt = users[-1]

        if not (prompt and chosen and rejected):
            continue
        lines.append(json.dumps(
            {"prompt": prompt, "chosen": chosen, "rejected": rejected},
            ensure_ascii=False,
        ))
    return lines


# ── Conversion helpers ──────────────────────────────────

def _row_to_messages(row):
    """Convert any row format to messages array using conversion matrix."""
    if row.messages:
        return [{"role": m.role, "content": m.content or ""} for m in row.messages if (m.content or "").strip() or m.role == "system"]

    messages = []
    if row.task_type == "prompt_completion" or (row.prompt and row.completion):
        messages.append({"role": "user", "content": row.prompt or ""})
        messages.append({"role": "assistant", "content": row.completion or ""})
    elif row.task_type == "instruction" or (row.instruction and row.output):
        if row.input:
            messages.append({"role": "system", "content": row.input})
        messages.append({"role": "user", "content": row.instruction or ""})
        messages.append({"role": "assistant", "content": row.output or ""})
    elif row.task_type == "preference_pair" or getattr(row, "chosen", None) is not None:
        # Preference rows: collapse to SFT shape using `chosen` as the
        # assistant turn for non-DPO targets (modelbrew / openai_chat / hf).
        # SFT-trained on the chosen response is the standard fallback when
        # the export target doesn't carry preference shape natively.
        messages.append({"role": "user", "content": row.prompt or ""})
        messages.append({"role": "assistant", "content": getattr(row, "chosen", None) or ""})
    return messages


def _row_to_prompt_completion(row):
    """Convert any row format to prompt/completion pair."""
    if row.prompt is not None and row.completion is not None:
        return row.prompt, row.completion
    if row.instruction is not None and row.output is not None:
        return row.instruction, row.output
    if row.messages:
        user_parts = [m.content or "" for m in row.messages if m.role == "user"]
        assistant_parts = [m.content or "" for m in row.messages if m.role == "assistant"]
        prompt = user_parts[-1] if user_parts else ""
        completion = assistant_parts[-1] if assistant_parts else ""
        return prompt, completion
    # Preference rows export to non-DPO targets as (prompt, chosen).
    chosen = getattr(row, "chosen", None)
    if row.prompt is not None and chosen is not None:
        return row.prompt, chosen
    return "", ""


def _row_to_alpaca(row):
    """Convert any row format to instruction/input/output."""
    if row.instruction is not None and row.output is not None:
        return row.instruction, row.input or "", row.output
    if row.prompt is not None and row.completion is not None:
        return row.prompt, "", row.completion
    if row.messages:
        user_parts = [m.content or "" for m in row.messages if m.role == "user"]
        assistant_parts = [m.content or "" for m in row.messages if m.role == "assistant"]
        system_parts = [m.content or "" for m in row.messages if m.role == "system"]
        instruction = user_parts[-1] if user_parts else ""
        input_text = system_parts[0] if system_parts else ""
        output = assistant_parts[-1] if assistant_parts else ""
        return instruction, input_text, output
    chosen = getattr(row, "chosen", None)
    if row.prompt is not None and chosen is not None:
        return row.prompt, "", chosen
    return "", "", ""


# ── Export functions ─────────────────────────────────────

def _to_modelbrew_pair(row):
    """Convert any row to ModelBrew's instruction/output pair."""
    if row.messages:
        users = [m.content for m in row.messages if m.role == "user" and (m.content or "").strip()]
        assists = [m.content for m in row.messages if m.role == "assistant" and (m.content or "").strip()]
        if users and assists:
            return {"instruction": users[-1], "output": assists[-1]}
        # Rescue: assistant-only message (e.g., knowledge base entry)
        if assists:
            return {"instruction": "", "output": assists[-1]}
        return None

    # Preference rows (DPO/SimPO) flatten to SFT on `chosen` for the
    # modelbrew profile. Checked BEFORE the partial-prompt rescue so a
    # preference row with prompt+chosen but no completion doesn't fall
    # into the {"instruction": prompt, "output": ""} branch and ship empty.
    chosen = getattr(row, "chosen", None)
    if row.prompt and chosen:
        return {"instruction": row.prompt, "output": chosen}

    if row.prompt and row.completion:
        return {"instruction": row.prompt, "output": row.completion}
    # Rescue partial prompt/completion
    if row.prompt and not row.completion:
        return {"instruction": row.prompt, "output": ""}
    if row.completion and not row.prompt:
        return {"instruction": "", "output": row.completion}

    if row.instruction and row.output:
        instruction = row.instruction
        if row.input and row.input.strip():
            instruction = f"{instruction}\n\nInput:\n{row.input}"
        return {"instruction": instruction, "output": row.output}
    # Rescue partial instruction/output
    if row.instruction and not row.output:
        return {"instruction": row.instruction, "output": ""}
    if row.output and not row.instruction:
        return {"instruction": "", "output": row.output}

    return None


def _export_as_modelbrew(rows):
    """Export as ModelBrew training format: {"instruction": "...", "output": "..."}"""
    lines = []
    for row in rows:
        pair = _to_modelbrew_pair(row)
        if not pair:
            continue
        pair["instruction"] = pair["instruction"][:4096]
        pair["output"] = pair["output"][:8192]
        lines.append(json.dumps(pair, ensure_ascii=False))
    return lines


def _export_as_chat(rows):
    lines = []
    for row in rows:
        messages = _row_to_messages(row)
        if messages:
            lines.append(json.dumps({"messages": messages}, ensure_ascii=False))
    return lines


def _export_as_prompt_completion(rows):
    lines = []
    for row in rows:
        prompt, completion = _row_to_prompt_completion(row)
        if prompt or completion:
            lines.append(json.dumps({"prompt": prompt, "completion": completion}, ensure_ascii=False))
    return lines


def _export_as_alpaca(rows):
    lines = []
    for row in rows:
        instruction, input_text, output = _row_to_alpaca(row)
        if instruction or output:
            lines.append(json.dumps({
                "instruction": instruction,
                "input": input_text,
                "output": output,
            }, ensure_ascii=False))
    return lines


_export_as_hf_messages = _export_as_chat


def _export_as_hf_text(rows):
    lines = []
    for row in rows:
        if row.messages:
            flat = [f"{m.role.capitalize()}: {m.content or ''}" for m in row.messages]
            text = "\n".join(flat)
        elif row.prompt and row.completion:
            text = f"User: {row.prompt}\nAssistant: {row.completion}"
        elif row.instruction and row.output:
            parts = []
            if row.input:
                parts.append(f"System: {row.input}")
            parts.append(f"User: {row.instruction}")
            parts.append(f"Assistant: {row.output}")
            text = "\n".join(parts)
        elif row.text:
            text = row.text
        else:
            text = ""

        if text.strip():
            lines.append(json.dumps({"text": text}, ensure_ascii=False))
    return lines
