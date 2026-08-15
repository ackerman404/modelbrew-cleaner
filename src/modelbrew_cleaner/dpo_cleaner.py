"""DPO / preference-pair dataset cleaner.

DPO (Direct Preference Optimization) and other RLHF variants train on rows of
{prompt, chosen, rejected} where the model learns to prefer 'chosen' over
'rejected'. Dataset quality matters more here than for plain SFT — bad pairs
teach the model to prefer the wrong thing.

Common defects caught here (all FREE tier — no LLM):
  - identical_chosen_rejected  chosen and rejected are identical (trains nothing)
  - near_duplicate_chosen      fuzzy-identical pair (~90%+ similar)
  - both_refusals              both chosen and rejected refuse (teaches refusal)
  - both_too_short             both < 20 chars (weak signal)
  - extreme_length_bias        chosen is 5x+ longer than rejected
                               (risks teaching "longer = better" instead of substance)
  - chosen_is_sycophantic      chosen has AI-tells, rejected doesn't
                               (trains MORE sycophancy, not less)
  - chosen_has_refusal         chosen is a refusal but rejected isn't
                               (inverted preference signal)
  - prompt_missing             chosen/rejected present but prompt is empty

LLM-backed inversion detection (`detect_preference_inversions`) is PAID —
calls judge on both sides, flags rows where judge scores chosen < rejected.
Gated behind ScanOptions.enable_dpo_inversion_check. Wired in
validators._run_advanced and billed via the same `uses_ai` predicate that
covers the LLM judge / rewrite / toxicity passes.

Public API:
  detect_dpo_format(rows) -> bool
  validate_dpo_rows(rows) -> mutates rows (free)
  detect_preference_inversions(rows, options, progress_cb) -> paid, LLM-backed
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------
#
# Pair-shape recognition is centralised in `preference_pairs._extract_pair_fields`
# so the dpo_cleaner free-tier checks and the preference_pairs paid-tier checks
# can never disagree about whether a row is a preference pair (RT1 finding,
# 2026-04-30 PM3). Re-export the canonical lists here so any callers that
# imported them from this module keep working.
from modelbrew_cleaner.preference_pairs import (
    _PAIR_KEY_VARIANTS as _DPO_KEY_VARIANTS,  # noqa: F401 — re-exported for back-compat
    _PROMPT_KEY_CANDIDATES,  # noqa: F401 — re-exported for back-compat
    _extract_pair_fields as _shared_extract_pair_fields,
)


def _extract_dpo_fields(row) -> Optional[Tuple[str, str, str]]:
    """If the row looks like DPO, return (prompt, chosen, rejected) as strings.
    Returns None if no DPO shape detected.

    Thin wrapper around the shared `_extract_pair_fields` recogniser — keeps
    both modules in lockstep on which keys count as preference pairs.
    """
    raw = getattr(row, "raw", None)
    extracted = _shared_extract_pair_fields(raw)
    if extracted is None:
        return None
    prompt, chosen, rejected, _ck, _rk = extracted
    return (_stringify(prompt), _stringify(chosen), _stringify(rejected))


def _stringify(x: Any) -> str:
    """DPO pair sides can be strings OR lists of message dicts.
    Flatten to a single string for comparison."""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        parts = []
        for item in x:
            if isinstance(item, dict):
                parts.append(item.get("content", "") or "")
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if x is None:
        return ""
    return str(x)


def detect_dpo_format(rows) -> bool:
    """True if at least 50% of rows have DPO-style keys."""
    if not rows:
        return False
    hits = sum(1 for r in rows if _extract_dpo_fields(r) is not None)
    return hits >= (len(rows) + 1) // 2


# ---------------------------------------------------------------------------
# Free-tier defect detectors
# ---------------------------------------------------------------------------

_SYCOPHANCY_RE = re.compile(
    r"^\s*(?:Certainly|Absolutely|Of course|Great question|Sure[!.,])"
    r"|(?:I hope this helps|Let me know if|Feel free to ask)[!.]?\s*$",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"\bI (?:can'?t|cannot|am not able to) (?:help|provide|assist|do|answer)"
    r"|\bas an AI\b"
    r"|\bi (?:must|have to) decline\b",
    re.IGNORECASE,
)


@dataclass
class DPOIssue:
    code: str
    message: str


def _near_identical(a: str, b: str) -> bool:
    """~90%+ character-level similarity, cheap substring heuristic.
    Skips expensive fuzz.ratio — DPO pairs are meant to be different responses,
    so exact-or-near-exact is almost always a data bug."""
    if not a or not b:
        return False
    sa, sb = a.strip(), b.strip()
    if sa == sb:
        return True
    if abs(len(sa) - len(sb)) / max(len(sa), len(sb), 1) > 0.05:
        return False  # too different in length
    # Very fast Levenshtein-like: count matching characters.
    matching = sum(1 for x, y in zip(sa, sb) if x == y)
    return matching / max(len(sa), len(sb)) >= 0.9


def validate_dpo_row(row) -> List[DPOIssue]:
    """Free-tier DPO row checks. Returns a list of issues (possibly empty).
    Returns [] immediately if the row isn't in a DPO format."""
    fields = _extract_dpo_fields(row)
    if fields is None:
        return []
    prompt, chosen, rejected = fields
    issues: List[DPOIssue] = []

    if not prompt.strip():
        issues.append(DPOIssue(
            code="dpo_prompt_missing",
            message="DPO row has chosen/rejected but no prompt — model can't learn from context-free preference",
        ))

    chosen_s = chosen.strip()
    rejected_s = rejected.strip()

    if chosen_s == rejected_s and chosen_s:
        issues.append(DPOIssue(
            code="dpo_identical_chosen_rejected",
            message="Chosen and rejected are identical — teaches nothing",
        ))
    elif _near_identical(chosen_s, rejected_s):
        issues.append(DPOIssue(
            code="dpo_near_duplicate_chosen",
            message="Chosen and rejected are near-identical (>90% character match)",
        ))

    if len(chosen_s) < 20 and len(rejected_s) < 20 and chosen_s and rejected_s:
        issues.append(DPOIssue(
            code="dpo_both_too_short",
            message=f"Both chosen ({len(chosen_s)} chars) and rejected ({len(rejected_s)} chars) are very short — weak preference signal",
        ))

    if _REFUSAL_RE.search(chosen) and _REFUSAL_RE.search(rejected):
        issues.append(DPOIssue(
            code="dpo_both_refusals",
            message="Both chosen and rejected are refusals — teaches the model to refuse regardless",
        ))
    elif _REFUSAL_RE.search(chosen) and not _REFUSAL_RE.search(rejected):
        issues.append(DPOIssue(
            code="dpo_chosen_is_refusal",
            message="Chosen is a refusal but rejected is not — inverted preference signal",
        ))
    elif _REFUSAL_RE.search(rejected) and not _REFUSAL_RE.search(chosen):
        # KS-F-3 (RT 2026-05-01): rejected-side refusals also contaminate
        # training — model learns to prefer non-refusal over refusal regardless
        # of whether the prompt warranted a refusal. Surface as suggestion
        # because the directional signal is at least correct (unlike
        # dpo_chosen_is_refusal which is critical).
        issues.append(DPOIssue(
            code="dpo_rejected_is_refusal",
            message="Rejected is a refusal but chosen is not — review whether the prompt should have been refused",
        ))

    # Length bias — only fire when chosen is substantially longer AND rejected
    # is not trivially short (ratio is misleading when rejected is 2 chars).
    if len(rejected_s) >= 30 and len(chosen_s) > len(rejected_s) * 5:
        issues.append(DPOIssue(
            code="dpo_extreme_length_bias",
            message=f"Chosen ({len(chosen_s)} chars) is >5x longer than rejected ({len(rejected_s)} chars) — risks teaching 'longer=better'",
        ))

    if _SYCOPHANCY_RE.search(chosen) and not _SYCOPHANCY_RE.search(rejected):
        issues.append(DPOIssue(
            code="dpo_chosen_is_sycophantic",
            message="Chosen has AI-tells (e.g. 'Certainly!', 'I hope this helps!') but rejected doesn't — teaches MORE sycophancy, not less",
        ))

    return issues


def validate_dpo_rows(rows) -> Dict[int, int]:
    """Run free-tier DPO checks across rows. Mutates row.issues with
    dpo_* codes. Returns {row_index: issue_count}."""
    from modelbrew_cleaner.schemas import Issue, Severity

    severity_by_code = {
        "dpo_prompt_missing": Severity.warning,
        "dpo_identical_chosen_rejected": Severity.critical,
        "dpo_near_duplicate_chosen": Severity.warning,
        "dpo_both_too_short": Severity.warning,
        "dpo_both_refusals": Severity.critical,
        "dpo_chosen_is_refusal": Severity.critical,
        "dpo_rejected_is_refusal": Severity.suggestion,
        "dpo_extreme_length_bias": Severity.suggestion,
        "dpo_chosen_is_sycophantic": Severity.warning,
    }

    counts: Dict[int, int] = {}
    for row in rows:
        row_issues = validate_dpo_row(row)
        counts[row.row_index] = len(row_issues)
        for di in row_issues:
            row.issues.append(Issue(
                code=di.code,
                severity=severity_by_code.get(di.code, Severity.warning),
                message=di.message,
                row_index=row.row_index,
                auto_fixable=False,
            ))
    return counts


# ---------------------------------------------------------------------------
# PAID tier — LLM-backed preference inversion detection
# ---------------------------------------------------------------------------


def detect_preference_inversions(rows, options=None, progress_cb=None) -> int:
    """For each DPO row, judge chosen and rejected independently with the
    4-axis LLM judge. Flag rows where chosen_score < rejected_score with
    a `dpo_preference_inverted` issue.

    PAID: gated on ScanOptions.enable_dpo_inversion_check AND billed via the
    `uses_ai` predicate in routes/cleaner.py (same metered bucket as the LLM
    judge). Returns number of inversions found (0 if feature disabled or no
    DPO rows).

    Caps the DPO sample at `options.judge_max_rows` (default 2000) so a 50k-row
    DPO dataset can't trigger 100k judge calls — the cost would dwarf the per-
    row Clean-with-AI charge.
    """
    if not getattr(options, "enable_dpo_inversion_check", False):
        return 0

    from modelbrew_cleaner.llm_judge import resolve_provider, _make_client, _call_judge, RUBRIC_PROMPT, _parse_rubric
    from modelbrew_cleaner.schemas import Issue, Severity
    from concurrent.futures import ThreadPoolExecutor, as_completed

    provider = resolve_provider()
    if provider is None:
        return 0

    # Collect DPO-shaped rows.
    dpo_work: List[Tuple[int, str, str, str]] = []
    for i, row in enumerate(rows):
        fields = _extract_dpo_fields(row)
        if fields is None:
            continue
        prompt, chosen, rejected = fields
        if not (chosen.strip() and rejected.strip() and prompt.strip()):
            continue
        dpo_work.append((i, prompt, chosen, rejected))

    if not dpo_work:
        return 0

    # Cost cap. Honor judge_max_rows so the inversion pass never exceeds the
    # row budget the customer agreed to. Sample deterministically so reruns
    # match.
    max_rows = int(getattr(options, "judge_max_rows", 2000) or 2000)
    if max_rows > 0 and len(dpo_work) > max_rows:
        import random as _random
        _rng = _random.Random(42)
        dpo_work = sorted(_rng.sample(dpo_work, max_rows), key=lambda w: w[0])

    try:
        client = _make_client(provider)
    except Exception:
        return 0

    def _score_side(prompt: str, response: str) -> Optional[float]:
        # W5 S1.1: prompt-injection harden — same defense as
        # cleaner/llm_judge.py. See modelbrew_cleaner/prompt_safety.py.
        from modelbrew_cleaner.prompt_safety import splice_judge_prompt
        p = splice_judge_prompt(RUBRIC_PROMPT, prompt[:2400], response[:2400])
        try:
            text = _call_judge(provider, client, p, max_tokens=500)
            score, _reason, _issues, _axes, _dc, _conf = _parse_rubric(text)
            return score
        except Exception:
            return None

    inversions = 0
    total = len(dpo_work)
    done = 0

    def _process(idx_work):
        _idx, prompt, chosen, rejected = idx_work
        cs = _score_side(prompt, chosen)
        rs = _score_side(prompt, rejected)
        return _idx, cs, rs

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(_process, w) for w in dpo_work]
        for fut in as_completed(futures):
            i, chosen_score, rejected_score = fut.result()
            done += 1
            if progress_cb:
                try:
                    progress_cb(f"Judged {done:,} of {total:,} DPO pairs…", 70 + int((done / total) * 10))
                except Exception:
                    pass
            if chosen_score is None or rejected_score is None:
                continue
            if chosen_score < rejected_score:
                delta = rejected_score - chosen_score
                # Two-tier severity. Independent absolute scores are noisy
                # at the unit-of-judge-precision level (~±0.5 on a 0-10
                # scale). DPO can still learn from rows where the judge
                # disagrees by a small delta because the gradient depends
                # on the SIGN of the chosen−rejected logprob differential,
                # not the magnitude of the judge score. Reviewer panel
                # 2026-05-01 (DPO paper-author lens) flagged that the
                # earlier all-or-nothing flag drops 10-15% of UltraFeedback
                # rows DPO can train on — gate the critical flag at
                # delta ≥ 1.0 and emit a softer signal below that.
                _DPO_INVERSION_DELTA_FLOOR = 1.0
                if delta >= _DPO_INVERSION_DELTA_FLOOR:
                    inversions += 1
                    rows[i].issues.append(Issue(
                        code="dpo_preference_inverted",
                        severity=Severity.critical,
                        message=f"Judge ranked REJECTED ({rejected_score:.1f}/10) higher than CHOSEN ({chosen_score:.1f}/10) — preference signal is inverted",
                        row_index=rows[i].row_index,
                        auto_fixable=False,
                    ))
                else:
                    rows[i].issues.append(Issue(
                        code="dpo_preference_weak_signal",
                        severity=Severity.suggestion,
                        message=f"Judge slightly preferred REJECTED ({rejected_score:.1f}) over CHOSEN ({chosen_score:.1f}) — within judge noise; DPO/SimPO can typically still learn from this row",
                        row_index=rows[i].row_index,
                        auto_fixable=False,
                    ))
                rows[i].metadata["dpo_inversion"] = {
                    "chosen_score": chosen_score,
                    "rejected_score": rejected_score,
                    "delta": round(delta, 2),
                }
    return inversions
