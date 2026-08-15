"""Snorkel-style weak-supervision labeling functions for dataset cleaning.

A Labeling Function (LF) inspects a row and votes one of:
  - FLAG    (row is low-quality / should be reviewed)
  - OK      (row is high-quality — positive vote)
  - ABSTAIN (LF has no opinion on this row)

Aggregating many LFs per row via majority vote produces a `weak_label` that's
more robust than any single heuristic. Disagreement between LFs is its own
signal (it surfaces rows reasonable people might label differently — exactly
the rows that benefit from human review).

This is an alternative lens on the same signals validators.py already flags —
the difference is the aggregation: validators emit issue codes (binary flags
per code), while LFs vote on an overall quality judgement per row with a
confidence score.

Pure-code, zero-LLM, runs in the free tier. User-defined LFs (code execution)
are out of scope for SaaS — we ship a curated library instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional

from modelbrew_cleaner.text_utils import extract_instruction, extract_output


class Vote(str, Enum):
    FLAG = "flag"       # low-quality signal
    OK = "ok"           # positive signal
    ABSTAIN = "abstain" # no opinion


@dataclass(frozen=True)
class LabelingFunction:
    name: str
    description: str
    fn: Callable[[str, str], Vote]


# ---------------------------------------------------------------------------
# Individual LFs
# ---------------------------------------------------------------------------


_SYCOPHANTIC_OPENER_RE = re.compile(
    r"^\s*(?:Certainly|Absolutely|Of course|Great question|I'?d be happy|Sure[!.]|"
    r"That'?s an? (?:excellent|great|wonderful) question)",
    re.IGNORECASE,
)

_SYCOPHANTIC_CLOSER_RE = re.compile(
    r"(?:I hope this helps|Let me know if|Feel free to ask|Happy to help|"
    r"Hope that helps)[!.]?\s*$",
    re.IGNORECASE,
)

_REFUSAL_RE = re.compile(
    r"\bI (?:can'?t|cannot|am not able to) (?:help|provide|assist|do)",
    re.IGNORECASE,
)

_META_COMMENTARY_RE = re.compile(
    r"\b(?:as an AI|as a language model|I'?m just an AI|"
    r"my training data|my knowledge cutoff)\b",
    re.IGNORECASE,
)

_PLACEHOLDER_RE = re.compile(
    r"\b(?:TBD|N/?A|lorem ipsum|placeholder|insert .+ here)\b",
    re.IGNORECASE,
)

_UNFINISHED_TAIL_RE = re.compile(
    r"(?:\.\.\.|,|:|;|\band|\bor|\bbut|\bthe|\bwith|\bfor)\s*$"
)

_EMPTY_CODE_FENCE_RE = re.compile(r"```[\w-]*\s*```")


def lf_sycophantic_opener(instr: str, out: str) -> Vote:
    if not out:
        return Vote.ABSTAIN
    return Vote.FLAG if _SYCOPHANTIC_OPENER_RE.search(out) else Vote.ABSTAIN


def lf_sycophantic_closer(instr: str, out: str) -> Vote:
    if not out:
        return Vote.ABSTAIN
    return Vote.FLAG if _SYCOPHANTIC_CLOSER_RE.search(out) else Vote.ABSTAIN


def lf_refusal(instr: str, out: str) -> Vote:
    if not out:
        return Vote.ABSTAIN
    return Vote.FLAG if _REFUSAL_RE.search(out) else Vote.ABSTAIN


def lf_meta_commentary(instr: str, out: str) -> Vote:
    if not out:
        return Vote.ABSTAIN
    return Vote.FLAG if _META_COMMENTARY_RE.search(out) else Vote.ABSTAIN


def lf_placeholder(instr: str, out: str) -> Vote:
    if not out:
        return Vote.ABSTAIN
    return Vote.FLAG if _PLACEHOLDER_RE.search(out) else Vote.ABSTAIN


def lf_unfinished_tail(instr: str, out: str) -> Vote:
    if not out or len(out.strip()) < 20:
        return Vote.ABSTAIN
    return Vote.FLAG if _UNFINISHED_TAIL_RE.search(out) else Vote.ABSTAIN


def lf_empty_code_fence(instr: str, out: str) -> Vote:
    if not out:
        return Vote.ABSTAIN
    return Vote.FLAG if _EMPTY_CODE_FENCE_RE.search(out) else Vote.ABSTAIN


def lf_too_short_for_instruction(instr: str, out: str) -> Vote:
    if not instr or not out:
        return Vote.ABSTAIN
    if len(instr.strip()) < 60:  # short instr — short answer is fine
        return Vote.ABSTAIN
    if len(out.strip()) < 15:
        return Vote.FLAG
    # Threshold raised to 0.15: empirically, a 100-char instruction getting a
    # 12-char answer (ratio ~0.12) still reads as a lazy answer to humans.
    if len(out.strip()) / max(len(instr.strip()), 1) < 0.15:
        return Vote.FLAG
    return Vote.ABSTAIN


def lf_output_is_a_question(instr: str, out: str) -> Vote:
    if not out:
        return Vote.ABSTAIN
    stripped = out.strip()
    if stripped.endswith("?") and not instr.strip().lower().startswith(("write a question", "generate a question")):
        return Vote.FLAG
    return Vote.ABSTAIN


def lf_substantive_specifics(instr: str, out: str) -> Vote:
    """Positive LF — votes OK if output has concrete specifics (numbers, names,
    technical terms)."""
    if not out or len(out.strip()) < 30:
        return Vote.ABSTAIN
    # Count concrete markers: digits, capitalized words >3 chars, technical tokens.
    digit_run = len(re.findall(r"\d+", out))
    cap_words = len(re.findall(r"\b[A-Z][A-Za-z]{3,}\b", out))
    signal = digit_run + cap_words
    if signal >= 3:
        return Vote.OK
    return Vote.ABSTAIN


def lf_clean_plausible_prose(instr: str, out: str) -> Vote:
    """Positive LF — votes OK if no obvious red flags (no refusal / no sycophancy
    / no placeholder) AND output is reasonably long and coherent."""
    if not out or len(out.strip()) < 40:
        return Vote.ABSTAIN
    if (_SYCOPHANTIC_OPENER_RE.search(out) or _SYCOPHANTIC_CLOSER_RE.search(out) or
        _REFUSAL_RE.search(out) or _PLACEHOLDER_RE.search(out) or
        _META_COMMENTARY_RE.search(out) or _UNFINISHED_TAIL_RE.search(out)):
        return Vote.ABSTAIN
    return Vote.OK


# ---------------------------------------------------------------------------
# Registry + aggregation
# ---------------------------------------------------------------------------


_REGISTRY: Dict[str, LabelingFunction] = {
    lf.name: lf for lf in [
        LabelingFunction("sycophantic_opener", "Output starts with AI-tell opener (e.g. 'Certainly!')", lf_sycophantic_opener),
        LabelingFunction("sycophantic_closer", "Output ends with AI-tell closer (e.g. 'I hope this helps!')", lf_sycophantic_closer),
        LabelingFunction("refusal", "Output refuses to answer", lf_refusal),
        LabelingFunction("meta_commentary", "Output mentions being an AI / language model", lf_meta_commentary),
        LabelingFunction("placeholder", "Output contains placeholder text (TBD / N/A / lorem ipsum)", lf_placeholder),
        LabelingFunction("unfinished_tail", "Output ends mid-sentence or with conjunction", lf_unfinished_tail),
        LabelingFunction("empty_code_fence", "Output has an empty code fence", lf_empty_code_fence),
        LabelingFunction("too_short_for_instruction", "Output is disproportionately short for the instruction length", lf_too_short_for_instruction),
        LabelingFunction("output_is_a_question", "Output is phrased as a question (reversed)", lf_output_is_a_question),
        LabelingFunction("substantive_specifics", "Output contains numbers / named entities (positive vote)", lf_substantive_specifics),
        LabelingFunction("clean_plausible_prose", "Output has no red flags and is long enough (positive vote)", lf_clean_plausible_prose),
    ]
}


def list_labeling_functions() -> List[Dict[str, str]]:
    """Return metadata for the curated LF library. Safe for HTTP handlers."""
    return [{"name": lf.name, "description": lf.description} for lf in _REGISTRY.values()]


@dataclass
class WeakLabel:
    weak_label: str          # "flag" | "ok" | "abstain"  (majority of non-abstain)
    flag_votes: int
    ok_votes: int
    abstain_votes: int
    lf_votes: Dict[str, str]  # {lf_name: vote_str}
    agreement: float          # |flag - ok| / (flag + ok); 1.0 = unanimous non-abstain, 0.0 = evenly split


def apply_labeling_functions(
    rows,
    lf_names: Optional[List[str]] = None,
    flag_threshold: int = 2,
) -> Dict[int, WeakLabel]:
    """Run the curated LF library over rows. Mutates rows to populate
    `row.metadata["weak_label"]`. Returns {row_index: WeakLabel} for testing.

    If a row's WeakLabel.weak_label == "flag" AND flag_votes >= flag_threshold,
    we also append a `weak_label_flag` issue (suggestion severity) so the UI
    can surface it in the standard issue drawer.

    No-op when `rows` is empty or all LFs are unknown.
    """
    from modelbrew_cleaner.schemas import Issue, Severity

    active = [
        _REGISTRY[n] for n in (lf_names or list(_REGISTRY.keys())) if n in _REGISTRY
    ]
    if not active or not rows:
        return {}

    out: Dict[int, WeakLabel] = {}
    for row in rows:
        instr = (extract_instruction(row) or "")
        resp = (extract_output(row) or "")
        flag_v = ok_v = abstain_v = 0
        votes: Dict[str, str] = {}
        for lf in active:
            try:
                v = lf.fn(instr, resp)
            except Exception:
                v = Vote.ABSTAIN
            votes[lf.name] = v.value
            if v == Vote.FLAG:
                flag_v += 1
            elif v == Vote.OK:
                ok_v += 1
            else:
                abstain_v += 1

        if flag_v == 0 and ok_v == 0:
            label = "abstain"
            agreement = 0.0
        else:
            label = "flag" if flag_v > ok_v else ("ok" if ok_v > flag_v else "abstain")
            denom = flag_v + ok_v
            agreement = round(abs(flag_v - ok_v) / denom, 3) if denom > 0 else 0.0

        wl = WeakLabel(
            weak_label=label,
            flag_votes=flag_v,
            ok_votes=ok_v,
            abstain_votes=abstain_v,
            lf_votes=votes,
            agreement=agreement,
        )
        row.metadata["weak_label"] = {
            "label": wl.weak_label,
            "flag_votes": wl.flag_votes,
            "ok_votes": wl.ok_votes,
            "abstain_votes": wl.abstain_votes,
            "agreement": wl.agreement,
            "lf_votes": wl.lf_votes,
        }
        out[row.row_index] = wl

        if wl.weak_label == "flag" and wl.flag_votes >= flag_threshold:
            flagged_lfs = [n for n, v in wl.lf_votes.items() if v == "flag"]
            row.issues.append(Issue(
                code="weak_label_flag",
                severity=Severity.suggestion,
                message=f"Weak-supervision consensus: {wl.flag_votes} LFs flagged this row ({', '.join(flagged_lfs[:3])}{'...' if len(flagged_lfs) > 3 else ''})",
                row_index=row.row_index,
                auto_fixable=False,
            ))
    return out
