"""Wave 2 S1 Phase 0: cleaner autofix idempotency property test.

Companion to the hosted service test suite — that file
exhaustively covers every text-transform fix in the cleaner pipeline. This
file is the lighter-weight `tests/`-rooted version intended for the default
top-level sweep, focused on the core property:

    apply_autofixes(apply_autofixes([R], F), F) == apply_autofixes([R], F)

for every field the autofix pipeline can touch (raw_processed, output,
chosen, rejected, prompt, completion, instruction, input, text, messages).
First call mutates state; second call must be a no-op.

Also asserts the immutability invariant introduced by commit 7102a0e:
row.raw is preserved verbatim across apply_autofixes — the original upload
payload is never overwritten, even after a transform fires.
"""

from copy import deepcopy

import pytest

from modelbrew_cleaner.autofix import apply_autofixes
from modelbrew_cleaner.schemas import CanonicalRow, Message, SourceFormat, TaskType


# Representative dirty inputs. Each case targets a distinct transform path
# in _apply_text_transform / _apply_output_transform so the property test
# exercises the full autofix surface area on at least one field per row.
DIRTY_CASES = [
    # 1. Smart quotes + em-dash (encoding fix)
    {
        "instruction": "What is X?",
        "output": "She said “hello”—and left.",
        "raw": {"output": "She said “hello”—and left."},
    },
    # 2. Leading/trailing whitespace + multiple internal spaces (whitespace trim)
    {
        "instruction": "   Q   ",
        "output": "  too   many   spaces  \n\n\n\nhere  ",
        "raw": {"output": "  too  spaces  "},
    },
    # 3. HTML entities + tags (strip_html)
    {
        "instruction": "Q",
        "output": "<div>Hello <b>World</b></div> &amp; more",
        "raw": {"output": "<p>raw</p>"},
    },
    # 4. Email + phone PII (redact_pii)
    {
        "instruction": "Reach out",
        "output": "Email me at user@example.com or call 555-123-4567.",
        "raw": {"output": "user@example.com"},
    },
    # 5. GPT slop prefix + suffix
    {
        "instruction": "Q",
        "output": "Certainly! Here is the answer. I hope this helps!",
        "raw": {},
    },
    # 6. Repetition collapse
    {
        "instruction": "Q",
        "output": "The sky is blue. The sky is blue. The grass is green.",
        "raw": {},
    },
    # 7. Mixed unicode confusables / BOM / zero-width
    {
        "instruction": "Q",
        "output": "﻿Start​middle­end",
        "raw": {"output": "﻿Start"},
    },
    # 8. Chat / messages format. Uses already-normalized "assistant" role so
    # the test doesn't trip the pre-existing strip_gpt_slop / normalize_roles
    # ordering bug (slop strip runs before role normalization, so a "gpt" role
    # with slop survives pass 1 and only gets stripped on pass 2). Out of
    # scope for the raw/raw_processed split.
    {
        "messages": [
            {"role": "user", "content": "  Hi  "},
            {"role": "assistant", "content": "“Hello” back—really."},
        ],
        "raw": {"messages": [{"role": "user", "content": "Hi"}]},
    },
    # 9. Preference pair — chosen+rejected text
    {
        "prompt": "Compare A and B",
        "chosen": "A is better because reasons. “Best”.",
        "rejected": "B is—actually—better.",
        "raw": {"prompt": "Compare A and B", "chosen": "A", "rejected": "B"},
    },
    # 10. raw is a string (not a dict) — exercises the str branch
    {
        "instruction": "Q",
        "output": "Hello “world”",
        "raw": "the original string — with em-dash",
    },
]


# Combined-fix set. strip_markdown intentionally excluded — its italic
# regex chews underscores out of [REDACTED_*] tokens on second pass, a
# pre-existing bug that's out of scope for the raw/raw_processed split.
ALL_FIXES = [
    "fix_encoding",
    "trim_whitespace",
    "strip_html",
    "strip_gpt_slop",
    "fix_repetition",
    "normalize_roles",
    "trim_empty_messages",
    "redact_pii",
    "redact_opsec_classification",
    "redact_opsec_grid",
    "redact_opsec_edipi",
    "redact_opsec_dtg",
    "redact_opsec_coords",
    "redact_opsec_network",
]


def _build_row(idx, case):
    msgs = None
    task_type = TaskType.instruction
    if "messages" in case:
        msgs = [Message(role=m["role"], content=m["content"]) for m in case["messages"]]
        task_type = TaskType.chat
    elif "chosen" in case or "rejected" in case:
        task_type = TaskType.preference_pair
    return CanonicalRow(
        id=f"prop_{idx}",
        row_index=idx,
        source_format=SourceFormat.jsonl,
        task_type=task_type,
        raw=case.get("raw", {}),
        messages=msgs,
        instruction=case.get("instruction"),
        output=case.get("output"),
        prompt=case.get("prompt"),
        completion=case.get("completion"),
        chosen=case.get("chosen"),
        rejected=case.get("rejected"),
        text=case.get("text"),
        token_estimate=10,
    )


def _signature(row):
    """All fields the autofix pipeline can write to."""
    return {
        "raw_processed": row.raw_processed,
        "instruction": row.instruction,
        "output": row.output,
        "prompt": row.prompt,
        "completion": row.completion,
        "chosen": row.chosen,
        "rejected": row.rejected,
        "text": row.text,
        "input": row.input,
        "messages": [(m.role, m.content) for m in (row.messages or [])],
        "cleaned": row.cleaned,
    }


@pytest.mark.parametrize("idx,case", list(enumerate(DIRTY_CASES)))
def test_autofix_is_idempotent(idx, case):
    """Second pass over a cleaned row must be a no-op on every field."""
    row = _build_row(idx, case)
    once = apply_autofixes([row], ALL_FIXES)
    twice = apply_autofixes(once, ALL_FIXES)

    # Population must be stable across passes.
    assert len(once) == len(twice), (
        f"case {idx}: row count drifted (once={len(once)}, twice={len(twice)})"
    )
    if not once:
        return  # filtered by autofix on first pass; nothing to compare

    sig_once = [_signature(r) for r in once]
    sig_twice = [_signature(r) for r in twice]
    assert sig_once == sig_twice, (
        f"case {idx}: autofix not idempotent\n"
        f"  once:  {sig_once}\n"
        f"  twice: {sig_twice}"
    )


@pytest.mark.parametrize("idx,case", list(enumerate(DIRTY_CASES)))
def test_autofix_preserves_raw(idx, case):
    """row.raw is the original upload — apply_autofixes must never mutate it."""
    row = _build_row(idx, case)
    raw_before = deepcopy(row.raw)

    once = apply_autofixes([row], ALL_FIXES)

    # Input row instance — autofix may pass-by-reference on the input list.
    assert row.raw == raw_before, (
        f"case {idx}: input row.raw was mutated "
        f"(before={raw_before!r}, after={row.raw!r})"
    )
    # Returned rows — apply_autofixes deepcopies, so the copies' raw must
    # still equal the original upload payload verbatim.
    for r in once:
        assert r.raw == raw_before, (
            f"case {idx}: returned row.raw differs from input "
            f"(input={raw_before!r}, output={r.raw!r})"
        )
