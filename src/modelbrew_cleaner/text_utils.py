"""Shared text extraction utilities for the cleaner pipeline."""


def extract_text(row):
    """Extract all text from a canonical row for comparison/hashing."""
    if row.messages:
        return "\n".join(f"{m.role}: {m.content or ''}" for m in row.messages)
    return " ".join(filter(None, [
        row.prompt, row.completion, row.instruction, row.input, row.output, row.text,
        # Preference-pair fields — folded in so dedup hashing, weak-supervision
        # passes, and length stats see the full payload on DPO rows.
        getattr(row, "chosen", None), getattr(row, "rejected", None),
    ]))


def extract_output(row):
    """Extract the output/assistant text from a canonical row."""
    if row.messages:
        return "\n".join(m.content or "" for m in row.messages if m.role == "assistant")
    # On preference rows the "output" the model is supposed to produce is the
    # `chosen` response. Falling back through completion/output keeps SFT
    # rows working unchanged.
    return row.completion or row.output or getattr(row, "chosen", None) or ""


def extract_instruction(row):
    """Extract the instruction/user text from a canonical row."""
    if row.messages:
        user_msgs = [m.content for m in row.messages if m.role == "user" and m.content]
        return user_msgs[-1] if user_msgs else ""
    return row.instruction or row.prompt or ""


def extract_reference(row):
    """Extract the gold/reference answer from a canonical row. Returns '' if
    the row was uploaded without a reference column — callers must check
    before invoking reference-based scoring (G-Eval)."""
    return row.reference_output or ""
